"""Fixed-policy timing follow-up: include the simpler Hybrid absent from round 1."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, atomic_json, config, read_jsonl


def main():
    cfg = config()
    store = Path(cfg["storage"])
    workers = []
    for worker, gpu in enumerate([2, 5]):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(store / "hf"),
                   HF_HUB_CACHE=str(store / "hf/hub"), XDG_CACHE_HOME=str(store / "cache"),
                   OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
        args = [sys.executable, "-u", "scripts/run_online.py", "--worker", str(worker), "--workers", "2",
                "--questions", "96", "--policies", "full,auto,hybrid,hybrid_rival", "--output-prefix", "hybrid_timing"]
        log = open(store / f"logs/hybrid_timing_worker{worker}.log", "a")
        proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        workers.append({"worker": worker, "gpu": gpu, "pid": proc.pid, "proc": proc})
    deadline = time.time() + 12 * 3600
    while time.time() < deadline:
        rows = [r for p in (ROOT / "results").glob("hybrid_timing_worker*.jsonl") for r in read_jsonl(p)]
        atomic_json(ROOT / "results/hybrid_timing_status.json", {
            "stage": "running", "completed": len(rows), "expected": 384,
            "workers": [{k: v for k, v in w.items() if k != "proc"} for w in workers],
            "updated_at": time.time(), "scope": "96 prespecified confirmation questions; fixed existing dev thresholds; no accuracy retuning"})
        if all(w["proc"].poll() is not None for w in workers):
            import statistics
            table = []
            for policy in ["full", "auto", "hybrid", "hybrid_rival"]:
                a = [r for r in rows if r["online_policy"] == policy]
                if a:
                    table.append({"policy": policy, "n": len(a),
                                  "accuracy": statistics.mean(r["full_correct"] for r in a),
                                  "mean_wall_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in a),
                                  "median_wall_seconds": statistics.median(r["diagnostic_wall_seconds"] for r in a),
                                  "replay_disagreements": sum(not r["replay_agrees"] for r in a)})
            atomic_json(ROOT / "results/hybrid_timing_summary.json", {
                "complete": len(rows) == 384, "table": table,
                "limitation": "Shared-GPU measurement; no controlled speedup claim. Same questions for all policies; rotate policy order; thresholds fixed before timing."})
            atomic_json(ROOT / "results/hybrid_timing_status.json", {"stage": "complete" if len(rows) == 384 else "incomplete",
                        "completed": len(rows), "expected": 384, "updated_at": time.time()})
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
