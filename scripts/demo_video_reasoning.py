"""Local video-QA demo using frozen policies and explicitly redacted model-side gold."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from common import ROOT, atomic_json, permute, stable_hash


def choose_gpu():
    listing=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    busy={line.split(",")[0].strip() for line in processes.splitlines() if line.strip()}
    candidates=[]
    for line in listing.splitlines():
        index,uuid,free,util=[part.strip() for part in line.split(",")]
        if int(free)>=24576:
            candidates.append((uuid not in busy,-int(util),int(free),-int(index)))
    if not candidates:
        raise RuntimeError("No GPU currently has 24 GiB free for the local demo.")
    return -max(candidates)[-1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    data=parser.add_mutually_exclusive_group()
    data.add_argument("--sample-id",help="ID from the frozen manifest; defaults to its first MMVU holdout row.")
    data.add_argument("--input-json",type=Path,help="Custom row with video_path, question and choices (A-E).")
    parser.add_argument("--backbone",choices=["native","videoauto"],default="native")
    parser.add_argument("--frames",type=int,choices=[8,16,32,64])
    parser.add_argument("--gpu",default="auto",help="Physical GPU index, or auto.")
    parser.add_argument("--methods",nargs="+",default=["full","selected"],choices=["full","selected","fixed128","normalized95","auto","prefix_hybrid64"])
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--show-gold",action="store_true",help="Show the external evaluation label; it is always redacted before model inference.")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error("--repeats must be positive")
    frames=args.frames or (32 if args.backbone=="native" else 16)
    if args.backbone=="native" and frames!=32:
        parser.error("The frozen native controller was evaluated at 32 frames; use --frames 32.")
    manifest=json.loads((ROOT/"configs/round2_manifest.json").read_text())
    if args.input_json:
        row=json.loads(args.input_json.read_text())
        for key in ["video_path","question","choices"]:
            if key not in row:
                parser.error(f"Custom input is missing {key}")
        video=Path(row["video_path"]).resolve();stat=video.stat()
        fingerprint=stable_hash(f"{video}:{stat.st_size}:{stat.st_mtime_ns}")[:20]
        row={"id":"custom_demo","video_id":fingerprint,"source_group":fingerprint,"subject":"Custom","dataset":"custom","split":"demo","answer":"",**row,"video_path":str(video)}
    else:
        rows=manifest["development"]+manifest["mmvu_holdout"]+manifest["tempcompass_holdout"]
        sample=args.sample_id or manifest["mmvu_holdout"][0]["id"]
        row=next((r for r in rows if r["id"]==sample),None)
        if row is None:
            parser.error(f"Unknown sample ID: {sample}")
    if not 2<=len(row["choices"])<=5 or sorted(row["choices"])!=list("ABCDE"[:len(row["choices"])]):
        parser.error("Use 2-5 choices labeled contiguously A, B, C, D, E.")
    reference=row.get("answer")
    inference_row={**row,"answer":""}  # Never supply the external gold to the runner.
    gpu=choose_gpu() if args.gpu=="auto" else int(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu)
    store=Path("/tmp/tekai324_deer")
    for key,value in {"HF_HOME":store/"hf","HF_HUB_CACHE":store/"hf/hub","XDG_CACHE_HOME":store/"cache","MPLCONFIGDIR":store/"cache/matplotlib"}.items():
        os.environ.setdefault(key,str(value))
    os.environ.setdefault("OMP_NUM_THREADS","4");os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    # Visibility is set before importing or initializing any CUDA model.
    from round2_runtime import DenseRunner
    from round2_worker import runtime_config
    from round2_timing import gpu_audit
    from run_round1 import get_frames
    c=json.loads((ROOT/"configs/round2.json").read_text())
    profile="videor1_f32" if args.backbone=="native" else f"auto_f{frames}"
    cfg=runtime_config(c,next(p for p in c["profiles"] if p["name"]==profile))
    policies={"full":{"name":"full","mode":"full","gate":"none"},
              "fixed128":{"name":"fixed128","mode":"fixed","gate":"none","budget":128},
              "normalized95":{"name":"normalized95","mode":"confidence","gate":"none","score":"normalized","threshold":.95,"allowed_checkpoints":[64,128,256,512]}}
    if args.backbone=="native":
        policies["selected"]=json.loads((ROOT/"results/round2/frozen_safe_selection.json").read_text())["selection"][profile]["policy"]
    else:
        policies["selected"]=json.loads((ROOT/"results/round2/frozen_joint_selection.json").read_text())["selection"][profile]["policy"]
        policies["auto"]={"name":"auto","mode":"full","gate":"box"}
        policies["prefix_hybrid64"]={"name":"prefix_hybrid64","mode":"fixed","gate":"label","budget":64}
    if any(method not in policies for method in args.methods):
        parser.error("An answer-first method was requested for the native backbone.")
    started=time.perf_counter();runner=DenseRunner(cfg);model_load_seconds=time.perf_counter()-started
    started=time.perf_counter();get_frames(inference_row,cfg);cache_prepare_seconds=time.perf_counter()-started
    warm={**manifest["development"][0],"answer":""}
    runner.collect(warm,policy=policies["selected"])
    outputs=[]
    for repeat in range(args.repeats):
        order=args.methods[repeat%len(args.methods):]+args.methods[:repeat%len(args.methods)]
        for method in order:
            before=gpu_audit();result=runner.collect(inference_row,policy=policies[method]);after=gpu_audit()
            outputs.append({"method":method,"repeat":repeat,"answer":result["final_answer"],
                            "seconds":result["diagnostic_wall_seconds"],"generated_tokens_including_probe_readouts":result["online_decode_tokens_including_probes"],
                            "probe_prefix_input_tokens":result["online_probe_input_tokens"],"probe_calls":result["online_probe_calls"],
                            "exit_stage":result["exit_stage"],"gpu_clean_observed":before["clean_observed"] and after["clean_observed"]})
    report={"sample_id":row["id"],"backbone":args.backbone,"frames":frames,"physical_gpu":gpu,
            "question":row["question"],"choices":row["choices"],"video_path":row["video_path"],
            "selected_frozen_policy":policies["selected"],"model_input_gold_redacted":True,
            "model_load_seconds":model_load_seconds,"frame_cache_prepare_seconds":cache_prepare_seconds,"runs":outputs,
            "timing_boundary":"Per-run seconds include cached-frame processing, video prefill and actual online decoding/probes. Model loading, warmup, raw decoding/cache preparation and GPU audits are separate."}
    if args.show_gold:report["external_reference_answer"]=reference
    if args.output:atomic_json(args.output,report)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
