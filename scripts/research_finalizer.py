"""Monitor supplementary work, refresh evidence, and archive finite final artifacts."""
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import psutil

from common import ROOT, atomic_json, read_jsonl

OUT = ROOT / "results/round2"
STORE = Path("/tmp/tekai324_deer")


def status(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else {}


def live(pid, script="scripts/run_prefix_prefill.py"):
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and script in p.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def start_prefix(attempt):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="2", HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/prefix_prefill.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_prefix_prefill.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "prefix_prefill_pid.json", {"pid": p.pid, "gpu": 2, "restarts": attempt, "started_at": time.time()})


def start_anchor(attempt):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="3", HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/anchor.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_anchor_study.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "anchor_pid.json", {"pid": p.pid, "gpu": 3, "restarts": attempt, "started_at": time.time()})


def start_native_format(attempt):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/native_format.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_native_format_study.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "native_format_pid.json", {"pid": p.pid, "gpu": 0, "restarts": attempt, "started_at": time.time()})


def start_spatiotemporal(attempt):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="4", HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/spatiotemporal_budget.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_spatiotemporal_budget.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "spatiotemporal_budget_pid.json", {"pid": p.pid, "gpu": 4, "restarts": attempt, "started_at": time.time()})


def start_history_guard(attempt):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="2", HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/history_guard.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/run_history_guard.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "history_guard_pid.json", {"pid": p.pid, "gpu": 2, "restarts": attempt, "started_at": time.time()})


def start_extra(script, stem, gpu, attempt, extra_args=None):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / f"round2/logs/{stem}.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", script] + (extra_args or []), cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / f"{stem}_pid.json", {"pid": p.pid, "gpu": gpu, "restarts": attempt, "started_at": time.time()})


def archive():
    from write_project_findings import write
    write()
    from compare_released_baselines import build as released_comparison
    released_comparison()
    files = sorted([p for folder in ["scripts", "configs", "tests"] for p in (ROOT / folder).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts] + [ROOT / name for name in
                    ["README.md", "ROUND2_PROTOCOL.md", "EXTERNAL_PROTOCOL.md", "DEMO.md", "POSTER_BRIEF.zh.md", "requirements.txt"]]
                   + list(OUT.glob("frozen_*.json")) + [OUT / "deployment_choice.json", OUT / "processor_compatibility.json"])
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    atomic_json(OUT / "final_source_hashes.json", manifest)
    with tarfile.open(OUT / "round2_source.tar.gz", "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(ROOT)))
    from verify_source_archive import verify
    verify()
    external_audit=ROOT/'results/external/audit.json'
    if external_audit.exists() and json.loads(external_audit.read_text()).get('completed_scope_required'):
        from package_evidence import package
        package()


def start_recheck(attempt=0):
    env = os.environ.copy()
    env.update(HF_HOME=str(STORE / "hf"), HF_HUB_CACHE=str(STORE / "hf/hub"),
               XDG_CACHE_HOME=str(STORE / "cache"), MPLCONFIGDIR=str(STORE / "cache/matplotlib"),
               OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    with (STORE / "round2/logs/clean_recheck.log").open("a") as log:
        p = subprocess.Popen([sys.executable, "-u", "scripts/clean_recheck.py"], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "clean_recheck_pid.json", {"pid": p.pid, "started_at": time.time(), "restarts": attempt})


def supersede_shared_timing_if_ready():
    """Close a slower duplicate queue only after its clean replacement succeeds."""
    if status("timing_status.json").get("stage") == "complete":
        return
    if status("clean_recheck_status.json").get("stage") != "complete" or status("native_matched_status.json").get("stage") != "complete":
        return
    table = status("timing_summary.json").get("stages", {}).get("recheck", {}).get("table", [])
    if len(table) < 36 or any(r["clean_n"] < 20 or r["replay_mismatches"] for r in table):
        return
    state = status("launched.json")
    timing = state.get("timing", {})
    if not live(timing.get("pid", -1), "scripts/round2_timing.py"):
        return
    coordinator = status("supervisor_pid.json")
    if live(coordinator.get("pid", -1), "scripts/round2_supervisor.py"):
        p = psutil.Process(coordinator["pid"])
        p.terminate()
        p.wait(timeout=15)
    old_status = status("timing_status.json")
    p = psutil.Process(timing["pid"])
    p.terminate()
    p.wait(timeout=15)
    atomic_json(OUT / "timing_scope_amendment.json", {"updated_at": time.time(), "previous_status": old_status,
        "remaining_shared_requests_cancelled": True,
        "reason": "All 36 replacement profile/policy groups have at least 20 clean requests and zero replay mismatches; the separate 48-source native benchmark also completed. Preserve completed shared records and close the redundant contended queue.",
        "replacement": "timing_recheck.jsonl and timing_native_matched.jsonl"})
    atomic_json(OUT / "timing_status.json", {"stage": "complete", "completion_mode": "superseded_by_completed_clean_benchmarks", "updated_at": time.time()})
    env = os.environ.copy()
    env.update(MPLCONFIGDIR=str(STORE / "cache/matplotlib"))
    with (STORE / "round2/logs/supervisor.log").open("a") as log:
        child = subprocess.Popen([sys.executable, "-u", "scripts/round2_supervisor.py"], cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(OUT / "supervisor_pid.json", {"pid": child.pid, "started_at": time.time()})


def main():
    deadline = time.time() + 36 * 3600
    while time.time() < deadline:
        prefix = status("prefix_prefill_pid.json")
        prefix_done = status("prefix_prefill_status.json").get("stage") == "complete"
        if not prefix_done and not live(prefix.get("pid", -1)):
            attempt = prefix.get("restarts", 0) + 1
            if attempt <= 2:
                start_prefix(attempt)
        anchor = status("anchor_pid.json")
        anchor_stage = status("anchor_status.json").get("stage")
        anchor_done = anchor_stage in {"complete", "closed_after_development_pilot"}
        if not anchor_done and not live(anchor.get("pid", -1), "scripts/run_anchor_study.py"):
            attempt = anchor.get("restarts", 0) + 1
            if attempt <= 2:
                start_anchor(attempt)
        native_format = status("native_format_pid.json")
        native_format_stage = status("native_format_status.json").get("stage")
        native_format_done = native_format_stage in {"complete", "closed_after_development_pilot"}
        if not native_format_done and not live(native_format.get("pid", -1), "scripts/run_native_format_study.py"):
            attempt = native_format.get("restarts", -1) + 1
            if attempt <= 2:
                start_native_format(attempt)
        spatial = status("spatiotemporal_budget_pid.json")
        spatial_stage = status("spatiotemporal_budget_status.json").get("stage")
        spatial_done = spatial_stage == "complete"
        if not spatial_done and not live(spatial.get("pid", -1), "scripts/run_spatiotemporal_budget.py"):
            attempt = spatial.get("restarts", 0) + 1
            if attempt <= 2:
                start_spatiotemporal(attempt)
        guard = status("history_guard_pid.json")
        guard_stage = status("history_guard_status.json").get("stage")
        guard_done = guard_stage in {"complete", "closed_after_development_pilot"}
        if not guard_done and not live(guard.get("pid", -1), "scripts/run_history_guard.py"):
            attempt = guard.get("restarts", 0) + 1
            if attempt <= 2:
                start_history_guard(attempt)
        extras_done = True
        extra_stages = {}
        for stem, script, args in [("initial_routing", "scripts/run_initial_routing.py", []),
                                  ("probability_components", "scripts/collect_probability_components.py", []),
                                  ("anchor_deferred", "scripts/run_anchor_study.py", ["--deferred-policy-only"]),
                                  ("native_matched", "scripts/native_matched_latency.py", [])]:
            entry = status(f"{stem}_pid.json")
            stage = status(f"{stem}_status.json").get("stage")
            done = stage in {"complete", "closed_after_development_pilot"}
            extras_done &= done
            extra_stages[stem] = stage
            if not done and not live(entry.get("pid", -1), script):
                attempt = entry.get("restarts", 0) + 1
                if attempt <= 2:
                    start_extra(script, stem, 2, attempt, args)
        core = status("supervisor_status.json").get("stage")
        views = status("view_pipeline_status.json").get("stage")
        progress = {"core": core, "views": views,
                    "anchor": anchor_stage,
                    "native_format": native_format_stage,
                    "spatiotemporal_budget": spatial_stage,
                    "history_guard": guard_stage,
                    **extra_stages,
                    "prefix": status("prefix_prefill_status.json").get("stage", "development_fidelity"),
                    "prefix_dev_fidelity": len(read_jsonl(OUT / "prefix_prefill_dev_fidelity.jsonl")),
                    "prefix_timing": len(read_jsonl(OUT / "prefix_prefill_timing.jsonl")),
                    "prefix_prospective": len(read_jsonl(OUT / "prefix_prefill_prospective.jsonl")),
                    "updated_at": time.time()}
        atomic_json(OUT / "finalizer_status.json", progress)
        try:
            # Recompute with latest analysis code, including p95 and source grouping.
            import round2_timing
            import round2_report
            import analyze_mechanisms
            importlib.reload(analyze_mechanisms)
            importlib.reload(round2_timing).summarize()
            importlib.reload(round2_report).build()
        except Exception as exc:
            print(f"REPORT_REFRESH_ERROR {exc!r}", flush=True)
        all_queues_done = core == "complete" and views == "complete" and prefix_done and anchor_done and native_format_done and spatial_done and guard_done and extras_done
        c2 = json.loads((ROOT / "configs/round2.json").read_text())
        spatial_config = json.loads((ROOT / "configs/spatiotemporal_budget.json").read_text())
        recheck_profiles = c2["profiles"] + spatial_config["profiles"]
        manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
        needed_ids = {r["id"] for r in manifest["mmvu_holdout"][:12] + manifest["tempcompass_holdout"][:12]}
        ready_for_clean_benchmark = all(needed_ids <= {r["id"] for r in read_jsonl(OUT / f"{p['name']}__holdout.jsonl")} for p in recheck_profiles)
        if ready_for_clean_benchmark and not (OUT / "clean_recheck_pid.json").exists():
            start_recheck()
        recheck = status("clean_recheck_status.json").get("stage")
        supersede_shared_timing_if_ready()
        recheck_pid = status("clean_recheck_pid.json")
        if recheck_pid and recheck not in {"complete", "no_idle_gpu_within_finite_budget", "failed_after_retries"} and not live(recheck_pid["pid"], "scripts/clean_recheck.py"):
            attempt = recheck_pid.get("restarts", 0) + 1
            if attempt <= 2:
                start_recheck(attempt)
            else:
                atomic_json(OUT / "clean_recheck_status.json", {"stage": "failed_after_retries", "updated_at": time.time()})
        if all_queues_done and recheck in {"complete", "no_idle_gpu_within_finite_budget", "failed_after_retries"}:
            import analyze_round2
            import round2_report
            importlib.reload(analyze_round2).analyze()
            importlib.reload(round2_report).build()
            archive()
            atomic_json(OUT / "finalizer_status.json", {**progress, "stage": "complete", "source_archive": "round2_source.tar.gz"})
            return
        if core in {"time_budget_reached", "partial_failure"}:
            progress["requires_inspection"] = True
            atomic_json(OUT / "finalizer_status.json", progress)
        time.sleep(120)
    archive()
    atomic_json(OUT / "finalizer_status.json", {"stage": "finite_budget_reached", "updated_at": time.time()})


if __name__ == "__main__":
    main()
