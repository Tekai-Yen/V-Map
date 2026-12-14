"""Detached monitor: update summaries, detect failed workers, then run online validation."""
import json
import fcntl
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil
from analyze_round1 import analyze
from common import ROOT, atomic_json, config, read_jsonl


def live(pid):
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE and "deer" in " ".join(proc.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def launch(worker, gpu, script, extra):
    cfg = config()
    storage = Path(cfg["storage"])
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(storage / "hf"),
               HF_HUB_CACHE=str(storage / "hf/hub"), XDG_CACHE_HOME=str(storage / "cache"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    log_path = storage / "logs" / f"{Path(script).stem}_worker{worker}.log"
    with log_path.open("a") as log:
        proc = subprocess.Popen([sys.executable, "-u", script, "--worker", str(worker), "--workers", "2", *extra],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {"worker": worker, "gpu": gpu, "pid": proc.pid, "log": str(log_path)}


def online_summary():
    import statistics
    import numpy as np
    rows = [r for p in (ROOT / "results").glob("online_worker*.jsonl") for r in read_jsonl(p)]
    policies = sorted({r["online_policy"] for r in rows})
    report = []
    for policy in policies:
        entries = [r for r in rows if r["online_policy"] == policy]
        report.append({"policy": policy, "n": len(entries),
                       "accuracy": statistics.mean(r["full_correct"] for r in entries),
                       "mean_wall_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in entries),
                       "median_wall_seconds": statistics.median(r["diagnostic_wall_seconds"] for r in entries),
                       "p95_wall_seconds": float(np.quantile([r["diagnostic_wall_seconds"] for r in entries], .95)),
                       "mean_probe_calls": statistics.mean(r["online_probe_calls"] for r in entries),
                       "replay_disagreements": sum(not r["replay_agrees"] for r in entries)})
    atomic_json(ROOT / "results/online_summary.json", {
        "table": report, "completed_records": len(rows), "expected_records": 24 * 6,
        "limitation": "Actual online execution on shared, busy GPUs; not a controlled hardware speed benchmark. Original order only; no accuracy significance claim from this small subset.",
    })
    return len(rows)


def keep_followups_running():
    path = ROOT / "results/followup_pid.json"
    if not path.exists():
        return
    info = json.loads(path.read_text())
    status_path = ROOT / "results/followup_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    if status.get("stage") in {"complete", "partial_complete"} or live(info["pid"]):
        return
    attempts = info.get("restarts", 0)
    if attempts >= 2:
        atomic_json(status_path, {"stage": "failed", "reason": "Two follow-up restarts exhausted; inspect logs."})
        return
    cfg = config()
    store = Path(cfg["storage"])
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(info["gpu"]), HF_HOME=str(store / "hf"),
               HF_HUB_CACHE=str(store / "hf/hub"), XDG_CACHE_HOME=str(store / "cache"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", MPLCONFIGDIR=str(store / "cache/matplotlib"))
    with (store / "logs/followups.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_followups.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(path, {"pid": p.pid, "gpu": info["gpu"], "restarts": attempts + 1, "started_at": time.time()})


def research_decision(summary):
    path = ROOT / "results/research_decision.json"
    if path.exists() or not (ROOT / "results/frozen_thresholds.json").exists():
        return
    diag = summary["development_diagnostics"]
    remaining = diag["headroom_after_initial_gate"]
    recovery = remaining["any_earlier_wrong_and_final_correct"] / max(1, remaining["n"])
    high = diag["wrong_high_confidence_checkpoints"] / max(1, diag["high_confidence_checkpoints"])
    if recovery < .05:
        focus = "Prioritize cross-checkpoint and visual-evidence diagnostics: continued reasoning rarely repairs the early error after initial gating in development. Do not presume that delaying every exit will improve accuracy."
    else:
        focus = "Prioritize stopping reliability: development contains recoverable early mistakes. Compare candidate-aware probing against repeated probing and minimum-length controls on frozen confirmation data."
    atomic_json(path, {"based_on": "development only", "recoverable_fraction_after_initial_gate": recovery,
                "wrong_fraction_at_high_confidence_checkpoints": high, "focus": focus,
                "next_experiments_already_queued": ["TempCompass transfer", "no-video and eight-frame ablations", "base checkpoint control"],
                "caveat": "This is a rule-based research triage decision, not a significant efficacy claim."})


def main():
    cfg = config()
    lock = open(Path(cfg["storage"]) / "monitor.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A monitor is already active")
    launched = json.loads((ROOT / "results/launched.json").read_text())
    workers = launched["workers"]
    attempts = {w["worker"]: launched.get("restarts", {}).get(str(w["worker"]), 0) for w in workers}
    deadline = time.time() + 40 * 3600
    while time.time() < deadline:
        try:
            summary = analyze()
            research_decision(summary)
            keep_followups_running()
            if summary["complete"]:
                analyze(make_figures=True)
                break
            for i, worker in enumerate(workers):
                if live(worker["pid"]):
                    continue
                progress = ROOT / f"results/progress_worker{worker['worker']}.json"
                status = json.loads(progress.read_text()) if progress.exists() else {}
                if status.get("completed_total") == status.get("expected") and status:
                    continue
                if attempts[worker["worker"]] >= 2:
                    atomic_json(ROOT / "results/monitor_status.json", {"stage": "worker_failed", "worker": worker,
                                "reason": "Two restarts exhausted; inspect worker logs. No success claim."})
                    return
                attempts[worker["worker"]] += 1
                workers[i] = launch(worker["worker"], worker["gpu"], "scripts/run_round1.py", [])
            atomic_json(ROOT / "results/monitor_status.json", {"stage": "collecting", "workers": workers,
                        "restarts": attempts, "updated_at": time.time(), "progress": summary["progress"]})
        except Exception:
            traceback.print_exc()
        time.sleep(30)
    else:
        atomic_json(ROOT / "results/monitor_status.json", {"stage": "time_budget_reached", "updated_at": time.time()})
        return
    online = [launch(w["worker"], w["gpu"], "scripts/run_online.py", []) for w in workers]
    online_attempts = {w["worker"]: 0 for w in online}
    while time.time() < deadline:
        n = online_summary()
        keep_followups_running()
        for i, worker in enumerate(online):
            if live(worker["pid"]):
                continue
            completed = len(read_jsonl(ROOT / f"results/online_worker{worker['worker']}.jsonl"))
            if completed == 72 or online_attempts[worker["worker"]] >= 2:
                continue
            online_attempts[worker["worker"]] += 1
            online[i] = launch(worker["worker"], worker["gpu"], "scripts/run_online.py", [])
        if not any(live(w["pid"]) for w in online):
            if n != 144:
                atomic_json(ROOT / "results/monitor_status.json", {"stage": "online_incomplete",
                            "online_workers": online, "updated_at": time.time(), "online_records": n})
                return
            follow_path = ROOT / "results/followup_status.json"
            follow = json.loads(follow_path.read_text()) if follow_path.exists() else {}
            if follow.get("stage") in {"complete", "partial_complete", "failed", "time_budget_reached"}:
                from summarize_followups import summarize
                summarize()
                analyze(make_figures=True)
                from build_research_report import build
                build()
                atomic_json(ROOT / "results/monitor_status.json", {"stage": "complete" if follow["stage"] == "complete" else "partial_complete",
                            "online_workers": online, "updated_at": time.time(), "online_records": n,
                            "followup_stage": follow["stage"]})
                return
        atomic_json(ROOT / "results/monitor_status.json", {"stage": "online_validation", "online_workers": online,
                    "updated_at": time.time(), "online_records": n})
        time.sleep(30)


if __name__ == "__main__":
    main()
