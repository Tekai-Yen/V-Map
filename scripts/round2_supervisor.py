"""Persistent finite research queue with development-only selection and health checks."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil
from common import ROOT, atomic_json, read_jsonl
from analyze_round2 import analyze
from round2_worker import ASSIGNMENTS

OUT = ROOT / "results/round2"
STORE = Path("/tmp/tekai324_deer")


def live(pid):
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE and "tekai324_deer" in " ".join(process.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def complete(worker):
    scope = worker.get("stage", "both")
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    ndev = len(manifest["development"])
    nholdout = len(manifest["mmvu_holdout"]) + len(manifest["tempcompass_holdout"])
    for name in ASSIGNMENTS[worker["worker"]]:
        if scope in {"development", "both"} and len(read_jsonl(OUT / f"{name}__development.jsonl")) != ndev:
            return False
        if scope in {"holdout", "both"} and len(read_jsonl(OUT / f"{name}__holdout.jsonl")) != nholdout:
            return False
    return True


def launch(entry):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(entry["gpu"]), HF_HOME=str(STORE / "hf"),
               HF_HUB_CACHE=str(STORE / "hf/hub"), XDG_CACHE_HOME=str(STORE / "cache"),
               MPLCONFIGDIR=str(STORE / "cache/matplotlib"), OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    args = [sys.executable, "-u"]
    if entry["worker"] == "timing":
        args += ["scripts/round2_timing.py"]
    else:
        args += ["scripts/round2_worker.py", "--worker", str(entry["worker"]), "--stage", entry.get("stage", "both")]
    with open(entry["log"], "a") as log:
        p = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {**entry, "pid": p.pid, "restarts": entry.get("restarts", 0) + 1}


def main():
    lock = open(STORE / "round2/supervisor.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads((OUT / "launched.json").read_text())
    deadline = time.time() + 36 * 3600
    last_report = 0
    while time.time() < deadline:
        try:
            summary = analyze()
            failures = []
            for i, worker in enumerate(state["workers"]):
                if worker["worker"] == 2 and worker.get("stage") == "development" and complete(worker):
                    # Borrow the quiet timing GPU only after development calibration.
                    # Timing releases its model while awaiting prospective traces.
                    if (OUT / "deployment_choice.json").exists() and not live(worker["pid"]):
                        state["workers"][i] = launch({**worker, "gpu": 1, "stage": "holdout", "restarts": -1})
                    continue
                if complete(worker) or live(worker["pid"]):
                    continue
                if worker.get("restarts", 0) >= 2:
                    failures.append(worker)
                else:
                    state["workers"][i] = launch(worker)
            timing = state["timing"]
            timing_status = json.loads((OUT / "timing_status.json").read_text()) if (OUT / "timing_status.json").exists() else {}
            if not live(timing["pid"]) and timing_status.get("stage") != "complete":
                if timing.get("restarts", 0) >= 2:
                    failures.append(timing)
                else:
                    state["timing"] = launch(timing)
            atomic_json(OUT / "launched.json", state)
            atomic_json(OUT / "supervisor_status.json", {
                "stage": "running" if not failures else "partial_failure", "workers": state["workers"],
                "timing": state["timing"], "progress": summary["progress"],
                "failures": failures, "updated_at": time.time(),
                "native_gpu_loan": "Native holdout began on GPU 1 after development timing and later resumed on GPU 0 when its original collector and formatting pilot ended. Timing sleeps until trace collection is complete."})
            if time.time() - last_report > 300:
                from round2_report import build
                build()
                last_report = time.time()
            if summary["complete"] and timing_status.get("stage") == "complete":
                analyze(make_figures=True)
                from round2_report import build
                build()
                atomic_json(OUT / "supervisor_status.json", {"stage": "complete", "updated_at": time.time(),
                            "conclusion": "Finite tested profile/budget search complete. Inspect accuracy, clean timing, harm bounds and Pareto front; no global optimality claim."})
                return
        except Exception:
            traceback.print_exc()
        time.sleep(30)
    atomic_json(OUT / "supervisor_status.json", {"stage": "time_budget_reached", "updated_at": time.time()})


if __name__ == "__main__":
    main()
