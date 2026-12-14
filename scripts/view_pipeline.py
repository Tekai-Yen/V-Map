"""Unattended supplementary perception experiment without interfering with main timing."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, atomic_json

OUT = ROOT / "results/round2"
STORE = Path("/tmp/tekai324_deer")


def execute(script, gpu, log_name):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(STORE / "hf"),
               HF_HUB_CACHE=str(STORE / "hf/hub"), XDG_CACHE_HOME=str(STORE / "cache"),
               MPLCONFIGDIR=str(STORE / "cache/matplotlib"), OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    for attempt in range(3):
        with (STORE / f"round2/logs/{log_name}.log").open("a") as log:
            p = subprocess.Popen([sys.executable, "-u", script], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        atomic_json(OUT / "view_pipeline_status.json", {"stage": script, "pid": p.pid, "gpu": gpu, "attempt": attempt, "updated_at": time.time()})
        while p.poll() is None:
            time.sleep(30)
        if p.returncode == 0:
            return True
        time.sleep(15)
    return False


def main():
    if not execute("scripts/run_view_study.py", 4, "view_collection"):
        atomic_json(OUT / "view_pipeline_status.json", {"stage": "collection_failed", "updated_at": time.time()})
        return
    deadline = time.time() + 30 * 3600
    while time.time() < deadline:
        path = OUT / "timing_status.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        if status.get("stage") == "complete":
            break
        atomic_json(OUT / "view_pipeline_status.json", {"stage": "awaiting_primary_timing", "updated_at": time.time()})
        time.sleep(30)
    else:
        raise RuntimeError("Primary timing did not finish within finite budget")
    if execute("scripts/time_view_routing.py", 1, "view_timing"):
        from round2_report import build
        build()
        atomic_json(OUT / "view_pipeline_status.json", {"stage": "complete", "updated_at": time.time()})
    else:
        atomic_json(OUT / "view_pipeline_status.json", {"stage": "timing_failed", "updated_at": time.time()})


if __name__ == "__main__":
    main()
