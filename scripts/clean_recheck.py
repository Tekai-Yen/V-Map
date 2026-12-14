"""Finite opportunistic clean-GPU recheck; never evicts another GPU process."""
import argparse
import json
import os
import subprocess
import time

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail

OUT = ROOT / "results/round2"


def idle_gpu(eligible):
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    busy = {line.split(",")[0].strip() for line in processes.splitlines() if line.strip()}
    available = {int(line.split(",")[0]) for line in listing.splitlines() if line.split(",")[1].strip() not in busy}
    return next((gpu for gpu in eligible if gpu in available), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preferred-gpu", type=int)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/clean_recheck.json").read_text())
    if args.preferred_gpu is not None:
        config["eligible_gpus"] = [args.preferred_gpu] + [g for g in config["eligible_gpus"] if g != args.preferred_gpu]
    deadline = time.time() + config["max_idle_wait_hours"] * 3600
    gpu = None
    while time.time() < deadline:
        gpu = idle_gpu(config["eligible_gpus"])
        if gpu is not None:
            break
        atomic_json(OUT / "clean_recheck_status.json", {"stage": "waiting_for_idle_gpu", "updated_at": time.time()})
        time.sleep(30)
    if gpu is None:
        atomic_json(OUT / "clean_recheck_status.json", {"stage": "no_idle_gpu_within_finite_budget", "updated_at": time.time()})
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Set visibility before importing/loading any CUDA model.
    import gc
    import torch
    from round2_runtime import DenseRunner
    from round2_timing import execute_block, summarize, gpu_audit
    from round2_worker import runtime_config
    from run_round1 import get_frames, sync_time
    from run_initial_routing import execute_initial_route, route
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]
    safe = json.loads((OUT / "frozen_safe_selection.json").read_text())["selection"]
    rows = manifest["mmvu_holdout"][:12] + manifest["tempcompass_holdout"][:12]
    profiles = {p["name"]: p for p in c2["profiles"]}
    profiles.update({p["name"]: p for p in json.loads((ROOT / "configs/spatiotemporal_budget.json").read_text())["profiles"]})
    needed_ids = {r["id"] for r in rows}
    auto_names = [name for name in config["profiles"] if profiles[name]["model"] == "videoauto"
                  and needed_ids <= {r["id"] for r in read_jsonl(OUT / f"{name}__holdout.jsonl")}]
    cfgs = {name: runtime_config(c2, profiles[name]) for name in auto_names}
    refs = {name: {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")} for name in auto_names}
    runner = DenseRunner(cfgs[auto_names[0]])
    for name in auto_names:
        runner.cfg = cfgs[name]
        for row in rows:
            get_frames(row, runner.cfg)
        for row in manifest["development"][:2]:
            runner.collect(permute(row, 0), policy={"name": "full", "gate": "none", "mode": "full"})
    path = OUT / "timing_recheck.jsonl"
    repair_incomplete_tail(path)
    entries = auto_names + ["initial8to32"]
    for i, row in enumerate(rows):
        order = entries[i % len(entries):] + entries[:i % len(entries)]
        for slot, name in enumerate(order):
            if name == "initial8to32":
                if any(r["id"] == row["id"] and r["profile"] == name for r in read_jsonl(path)):
                    continue
                before = gpu_audit()
                started = sync_time()
                chosen, values, calls = execute_initial_route(runner, row, cfgs["auto_f8"], cfgs["auto_f32"], frozen["auto_f32"]["policy"])
                seconds = sync_time() - started
                after = gpu_audit()
                expected, expected_calls = route(refs["auto_f8"][row["id"]], refs["auto_f32"][row["id"]], frozen["auto_f8"]["policy"], frozen["auto_f32"]["policy"], "initial_confidence", .99)
                record = {"id": row["id"], "dataset": row["dataset"], "source_group": row["source_group"],
                          "profile": name, "online_policy": "initial_confidence", "repeat": 0,
                          "full_correct": chosen["final_answer"] == row["answer"], "answer": chosen["final_answer"],
                          "diagnostic_wall_seconds": seconds, "preprocess_seconds": sum(v["preprocess_seconds"] for v in values),
                          "prefill_seconds": sum(v["prefill_seconds"] for v in values),
                          "online_decode_tokens_including_probes": sum(v["online_decode_tokens_including_probes"] for v in values),
                          "online_probe_input_tokens": sum(v["online_probe_input_tokens"] for v in values),
                          "gpu_clean_observed": before["clean_observed"] and after["clean_observed"],
                          "replay_agrees": chosen["final_answer"] == expected["answer"] and calls == expected_calls,
                          "encoded_frames": sum(v["frames"] for v in values), "actual_view_chain": calls}
                with path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                continue
            runner.cfg = cfgs[name]
            selected = frozen.get(name, frozen["auto_f32"])["policy"]
            policies = [{"name": "full", "gate": "none", "mode": "full"}, selected,
                        {"name": "auto", "gate": "box", "mode": "full"},
                        {"name": "prefix_hybrid64", "gate": "label", "mode": "fixed", "budget": 64}]
            shift = (i + slot) % len(policies)
            policies = policies[shift:] + policies[:shift]
            execute_block(runner, name, [row], policies, "recheck", repeats=1, references=refs[name], warmup=False)
    runner = None
    gc.collect()
    torch.cuda.empty_cache()
    name = "videor1_f32"
    runner = DenseRunner(runtime_config(c2, profiles[name]))
    policies = [{"name": "full", "gate": "none", "mode": "full"}, frozen[name]["policy"], safe[name]["policy"],
                {"name": "fixed128", "gate": "none", "mode": "fixed", "budget": 128},
                {"name": "deer64_raw095", "gate": "none", "mode": "confidence", "threshold": .95, "allowed_checkpoints": [64,128,256,512]},
                {"name": "deer64_normalized095", "gate": "none", "mode": "confidence", "threshold": .95, "score": "normalized", "allowed_checkpoints": [64,128,256,512]},
                {"name": "deer_dense_normalized095", "gate": "none", "mode": "confidence", "threshold": .95, "score": "normalized"}]
    references = {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")}
    execute_block(runner, name, rows, policies, "recheck", repeats=1, references=references)
    summarize()
    atomic_json(OUT / "clean_recheck_status.json", {"stage": "complete", "gpu": gpu, "updated_at": time.time(),
                "note": "Per-request audits still determine whether the GPU remained clean. A newly arriving process cannot be prevented."})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
