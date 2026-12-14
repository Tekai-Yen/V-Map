"""Custom local-video QA with fixed native Video-R1 policies; no historical manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

POLICIES = {
    "full": {"name": "full", "gate": "none", "mode": "full"},
    "vmap": {"name": "V-MAP075", "gate": "none", "mode": "confidence", "score": "margin", "threshold": .75},
    "fixed32": {"name": "fixed32", "gate": "none", "mode": "fixed", "budget": 32},
}
CHECKPOINTS = [0, 8, 16, 32, 64, 128, 256, 512]


def local_path(value, base):
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def load_input(path):
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("Input JSON must be an object.")
    for key in ("video_path", "question"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise ValueError(f"Input requires a nonempty string: {key}")
    choices = source.get("choices")
    if not isinstance(choices, dict) or not 2 <= len(choices) <= 10:
        raise ValueError("choices must contain 2–10 options.")
    if sorted(choices) != list("ABCDEFGHIJ"[:len(choices)]):
        raise ValueError("Choice labels must be contiguous uppercase A–J starting at A.")
    if any(not isinstance(v, str) or not v.strip() for v in choices.values()):
        raise ValueError("Each choice must be a nonempty string.")
    video = local_path(source["video_path"], path.parent)
    fingerprint = str(video)
    if video.is_file():
        stat = video.stat()
        fingerprint += f":{stat.st_size}:{stat.st_mtime_ns}"
    identity = hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
    # Whitelist fields: caller-supplied gold, answer, predictions, or metadata never enter the runner.
    return {"id": "custom_" + identity, "video_id": identity, "source_group": identity,
            "subject": "Custom", "dataset": "custom", "split": "demo", "answer": "",
            "video_path": str(video), "question": source["question"],
            "choices": {k: choices[k] for k in sorted(choices)}}


def missing_assets(model, processor):
    required = [model / "config.json", processor / "preprocessor_config.json",
                processor / "tokenizer_config.json"]
    index = model / "model.safetensors.index.json"
    if index.is_file():
        shards = json.loads(index.read_text())["weight_map"].values()
        for shard in set(shards):
            if Path(shard).is_absolute() or ".." in Path(shard).parts:
                raise ValueError("Model shard index contains an unsafe path.")
            required.append(model / shard)
    else:
        required.append(model / "model.safetensors")
    return [str(path) for path in required if not path.is_file()]


def admission(gpu, minimum):
    observations = []
    for index in range(2):
        if index:
            print("GPU admission: waiting 20 seconds for the second observation.", file=sys.stderr, flush=True)
            time.sleep(20)
        listing = subprocess.check_output([
            "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True).strip()
        free, utilization = [int(part.strip()) for part in listing.split(",")]
        if free < minimum:
            raise ValueError(f"GPU {gpu}: {free} MiB free, below required {minimum} MiB.")
        observations.append({"physical_gpu": gpu, "free_mib": free,
                             "utilization_percent": utilization, "at": time.time()})
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Video-R1-7B weight directory")
    parser.add_argument("--processor-dir", type=Path, required=True, help="Local compatible processor/tokenizer directory")
    parser.add_argument("--policy", choices=POLICIES, default="vmap")
    parser.add_argument("--gpu", type=int, help="Explicit physical GPU index; required with --run")
    parser.add_argument("--storage-root", type=Path, default=Path("/tmp/vmap"))
    parser.add_argument("--min-free-mib", type=int, default=28000, help="Explicit admission threshold; default 28000 MiB")
    parser.add_argument("--max-gpu-memory-fraction", type=float, default=.24)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Validate input/config using stdlib only; missing local assets are reported")
    mode.add_argument("--run", action="store_true", help="Explicitly load the model and run GPU inference")
    args = parser.parse_args()
    if args.min_free_mib < 1 or not 0 < args.max_gpu_memory_fraction <= 1:
        parser.error("Resource limits require min-free-mib > 0 and 0 < memory fraction <= 1.")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be a nonnegative physical GPU index.")
    if args.run and args.gpu is None:
        parser.error("--run requires an explicit --gpu.")
    row = load_input(args.input_json.expanduser().resolve())
    model = args.model_dir.expanduser().resolve()
    processor = args.processor_dir.expanduser().resolve()
    storage = args.storage_root.expanduser().resolve()
    absent = missing_assets(model, processor)
    if not Path(row["video_path"]).is_file():
        absent.append(row["video_path"])
    cfg = {"storage": str(storage), "model_path": str(model), "processor_path": str(processor),
           "frames": 32, "max_pixels": 100352, "min_pixels": 12544, "max_new_tokens": 2048,
           "checkpoints": CHECKPOINTS, "initial_threshold": .97, "answer_format": "answer_tag",
           "max_gpu_memory_fraction": args.max_gpu_memory_fraction}
    report = {"status": "dry_run_valid", "policy": POLICIES[args.policy], "config": cfg,
              "input_id": row["id"], "choice_labels": list(row["choices"]),
              "model_input_gold_redacted": True, "assets_ready": not absent, "missing_assets": absent,
              "resource_policy": {"min_free_mib": args.min_free_mib,
                                  "observations": 2, "interval_seconds": 20,
                                  "max_gpu_memory_fraction": args.max_gpu_memory_fraction},
              "scope": "Custom-video demonstration; timings are not a benchmark comparison."}
    if args.dry_run:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if absent:
        raise ValueError("Missing local assets; run --dry-run for the complete list. No model loaded.")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for key, suffix in (("HF_HOME", "hf"), ("HF_HUB_CACHE", "hf/hub"),
                        ("XDG_CACHE_HOME", "cache"), ("MPLCONFIGDIR", "cache/matplotlib")):
        os.environ[key] = str(storage / suffix)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    snapshots = admission(args.gpu, args.min_free_mib)
    (storage / "frames").mkdir(parents=True, exist_ok=True)
    # CUDA visibility and all bulk paths are configured before importing torch/model code.
    from review4_runtime import DenseRunner
    from review4_common import semantic_answer
    started = time.perf_counter()
    runner = DenseRunner(cfg)
    load_seconds = time.perf_counter() - started
    result = runner.collect(row, policy=POLICIES[args.policy], collect_probes=args.policy != "full")
    answer = result["final_answer"]
    if result.get("exit_stage") not in {"initial", "intermediate"}:
        answer = semantic_answer(result["text"], row["choices"])
    report.update(status="demo_complete", physical_gpu=args.gpu, admission=snapshots,
                  answer=answer, model_load_seconds=load_seconds,
                  run={key: result[key] for key in (
                      "diagnostic_wall_seconds", "online_decode_tokens_including_probes",
                      "online_probe_input_tokens", "online_probe_calls", "exit_stage") if key in result},
                  timing_boundary="Single request; includes uncached frame decode when needed, video prefill and online decode/probes; excludes model loading and admission. No warmup or paired baseline.")
    target = storage / "results" / f"{row['id']}_{args.policy}_{time.time_ns()}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({**report, "output": str(target)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as error:
        print(f"run_video_qa: {error}", file=sys.stderr)
        raise SystemExit(1)
