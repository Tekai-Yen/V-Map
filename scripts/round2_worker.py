"""Resumable profile collection; prospective evaluation waits for frozen dev selection."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from common import ROOT, atomic_json, config, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner

ASSIGNMENTS = {0: ["auto_f32", "auto_f16"], 1: ["auto_f8", "auto_f64"],
               2: ["videor1_f32"], 3: ["auto_f32_highres"]}


def runtime_config(c2, profile):
    model = c2["models"][profile["model"]]
    return {**config(), "model_path": model["path"], "model_id": model["id"],
            "processor_path": model.get("processor_path", model["path"]),
            "answer_format": model["answer_format"], "frames": profile["frames"],
            "max_pixels": profile["max_pixels"], "checkpoints": c2["checkpoints"],
            "max_new_tokens": c2["max_new_tokens"], "max_gpu_memory_fraction": .42}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--stage", choices=["both", "development", "holdout"], default="both")
    args = parser.parse_args()
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    profiles = {p["name"]: p for p in c2["profiles"]}
    runner = None
    model_path = None
    deadline = time.time() + c2["max_hours"] * 3600
    stages = ["development", "holdout"] if args.stage == "both" else [args.stage]
    for stage in stages:
        if stage == "holdout":
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            while not (ROOT / "results/round2/frozen_selection.json").exists():
                if time.time() > deadline:
                    return
                atomic_json(ROOT / f"results/round2/worker{args.worker}_status.json", {
                    "stage": "waiting_for_dev_freeze", "updated_at": time.time()})
                time.sleep(15)
            model_path = None
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        for name in ASSIGNMENTS[args.worker]:
            profile = profiles[name]
            path = ROOT / f"results/round2/{name}__{stage}.jsonl"
            repair_incomplete_tail(path)
            done = {r["id"] for r in read_jsonl(path)}
            if len(done) == len(rows):
                continue
            cfg = runtime_config(c2, profile)
            if runner is None or model_path != cfg["model_path"]:
                runner = None
                gc.collect()
                torch.cuda.empty_cache()
                runner = DenseRunner(cfg)
                model_path = cfg["model_path"]
            runner.cfg = cfg
            for row in rows:
                if row["id"] in done:
                    continue
                if time.time() > deadline:
                    raise RuntimeError("Collection reached finite 36-hour budget")
                result = runner.collect(permute(row, 0))
                result["profile"] = name
                result["model_id"] = c2["models"][profile["model"]]["id"]
                result["model_revision"] = c2["models"][profile["model"]]["revision"]
                result["physical_gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
                with path.open("a") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done.add(row["id"])
                atomic_json(ROOT / f"results/round2/worker{args.worker}_status.json", {
                    "stage": stage, "profile": name, "completed": len(done), "expected": len(rows),
                    "updated_at": time.time(), "last_id": row["id"]})
                print(f"ROUND2 {name} {stage} {len(done)}/{len(rows)} {row['id']} answer={result['final_answer']} "
                      f"tokens={result['full_tokens']} probes={len(result['checkpoints'])}", flush=True)
    atomic_json(ROOT / f"results/round2/worker{args.worker}_status.json", {"stage": "complete", "completed_scope": args.stage, "updated_at": time.time()})


if __name__ == "__main__":
    main()
