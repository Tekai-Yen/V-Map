"""GPU-audited paired timing, first on known data then on frozen new holdouts."""
import gc
import json
import os
import statistics
import subprocess
import time

import torch
from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from run_round1 import get_frames

OUT = ROOT / "results/round2"


def gpu_audit():
    physical = int(os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0])
    try:
        listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        uuid = next(line.split(",")[1].strip() for line in listing.splitlines() if int(line.split(",")[0]) == physical)
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
        others = [int(line.split(",")[1]) for line in processes.splitlines()
                  if line.split(",")[0].strip() == uuid and int(line.split(",")[1]) != os.getpid()]
        return {"physical_gpu": physical, "other_compute_pids": others, "clean_observed": not others, "time": time.time()}
    except Exception as e:
        return {"physical_gpu": physical, "clean_observed": False, "audit_error": str(e), "time": time.time()}


def summarize():
    report = {}
    for stage in ["initial", "calibration", "selected", "recheck", "native_matched"]:
        rows = read_jsonl(OUT / f"timing_{stage}.jsonl")
        grouped = {}
        for r in rows:
            key = (r["profile"], r["online_policy"])
            grouped.setdefault(key, []).append(r)
        tables = []
        for (profile, policy), group in grouped.items():
            clean = [r for r in group if r["gpu_clean_observed"]]
            tables.append({"profile": profile, "policy": policy, "n": len(group), "clean_n": len(clean),
                "accuracy": statistics.mean(r["full_correct"] for r in group),
                "mean_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in group),
                "median_seconds": statistics.median(r["diagnostic_wall_seconds"] for r in group),
                "p95_seconds": float(__import__("numpy").quantile([r["diagnostic_wall_seconds"] for r in group], .95)),
                "clean_mean_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in clean) if clean else None,
                "clean_p95_seconds": float(__import__("numpy").quantile([r["diagnostic_wall_seconds"] for r in clean], .95)) if clean else None,
                "mean_decode_tokens": statistics.mean(r["online_decode_tokens_including_probes"] for r in group),
                "mean_probe_input_tokens": statistics.mean(r["online_probe_input_tokens"] for r in group),
                "replay_mismatches": sum(r.get("replay_agrees") is False for r in group)})
        report[stage] = {"records": len(rows), "table": tables}
    atomic_json(OUT / "timing_summary.json", {"stages": report,
        "measurement": "BF16 greedy same backend. Frames cached in advance, includes processor + video prefill + actual online decoding/probes. Does not include download or first-time raw-video decoding.",
        "gpu_audit": "Other compute PIDs checked before and after every request. Clean means no competing compute process observed at these audit points, not an OS-level exclusivity guarantee."})


def execute_block(runner, profile, rows, policies, stage, repeats, references=None, warmup=True):
    path = OUT / f"timing_{stage}.jsonl"
    repair_incomplete_tail(path)
    done = {(r["profile"], r["id"], r["online_policy"], r["repeat"]) for r in read_jsonl(path)}
    for row in rows:
        get_frames(row, runner.cfg)
    # Warm up separate development videos; excluded from timing output.
    warm = json.loads((ROOT / "configs/round2_manifest.json").read_text())["development"][:2]
    if warmup:
        for row in warm:
            runner.collect(permute(row, 0), policy={"name": "full", "gate": "none", "mode": "full"})
    for i, row in enumerate(rows):
        for repeat in range(repeats):
            shift = (i + repeat) % len(policies)
            order = policies[shift:] + policies[:shift]
            for policy in order:
                key = (profile, row["id"], policy["name"], repeat)
                if key in done:
                    continue
                before = gpu_audit()
                record = runner.collect(permute(row, 0), policy=policy)
                after = gpu_audit()
                record.update(profile=profile, repeat=repeat, timing_stage=stage,
                              gpu_audit_before=before, gpu_audit_after=after,
                              gpu_clean_observed=before["clean_observed"] and after["clean_observed"])
                if references and row["id"] in references:
                    predicted = replay_dense(references[row["id"]], policy)
                    record["replay_agrees"] = (record["final_answer"] == predicted["answer"] and
                                               record["online_decode_tokens_including_probes"] == predicted["tokens"])
                with path.open("a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done.add(key)
                status_name = {"recheck": "clean_recheck_status.json", "native_matched": "native_matched_status.json"}.get(stage, "timing_status.json")
                atomic_json(OUT / status_name, {"stage": stage, "profile": profile,
                    "last_id": row["id"], "completed_stage_records": sum(r[0] == profile for r in done),
                    "updated_at": time.time(), "last_gpu_clean": record["gpu_clean_observed"]})
                print(f"TIMING {stage} {profile} {row['id']} {policy['name']} repeat={repeat} "
                      f"seconds={record['diagnostic_wall_seconds']:.3f} clean={record['gpu_clean_observed']}", flush=True)
        summarize()


def main():
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    profiles = {p["name"]: p for p in c2["profiles"]}
    cfg = runtime_config(c2, profiles["auto_f32"])
    runner = DenseRunner(cfg)
    old = json.loads((ROOT / "configs/round1_manifest.json").read_text())["rows"]
    rows = [r for r in old if r["split"] == "confirmation"][:96]
    policies = [
        {"name": "full", "gate": "none", "mode": "full"},
        {"name": "auto", "gate": "box", "mode": "full"},
        {"name": "prefix_auto", "gate": "label", "mode": "full"},
        {"name": "hybrid64", "gate": "box", "mode": "fixed", "budget": 64},
        {"name": "prefix_hybrid64", "gate": "label", "mode": "fixed", "budget": 64},
    ]
    execute_block(runner, "auto_f32", rows, policies, "initial", repeats=2)
    runner = None
    gc.collect()
    torch.cuda.empty_cache()
    deadline = time.time() + c2["max_hours"] * 3600
    while time.time() < deadline:
        if (OUT / "frozen_joint_selection.json").exists():
            break
        atomic_json(OUT / "timing_status.json", {"stage": "waiting_for_dev_selection", "updated_at": time.time()})
        time.sleep(30)
    else:
        raise RuntimeError("Timed out waiting for dev selection")
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    loaded = None
    for name, profile in profiles.items():
        cfg = runtime_config(c2, profile)
        if runner is None or loaded != cfg["model_path"]:
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            runner = DenseRunner(cfg)
            loaded = cfg["model_path"]
        runner.cfg = cfg
        selected = frozen["selection"][name]["policy"]
        refs = {r["id"]: r for r in read_jsonl(OUT / f"{name}__development.jsonl")}
        execute_block(runner, name, manifest["development"][:12], [selected], "calibration", repeats=2, references=refs)
    # Select a visual budget using development quality and same-GPU development
    # timing only. This happens before prospective accuracy tables are opened.
    calibration = read_jsonl(OUT / "timing_calibration.jsonl")
    floor = frozen["selection"]["auto_f32"]["full_development_accuracy"] - c2["accuracy_tolerance"]
    eligible = []
    for name, profile in profiles.items():
        if profile["model"] != "videoauto":
            continue
        quality = frozen["selection"][name]["development_metrics"]["accuracy"]
        clean = [r for r in calibration if r["profile"] == name and r["gpu_clean_observed"]]
        if quality >= floor and len(clean) >= 12 and not any(r.get("replay_agrees") is False for r in clean):
            eligible.append({"profile": name, "policy": frozen["selection"][name]["policy"],
                             "development_accuracy": quality, "clean_calibration_n": len(clean),
                             "clean_mean_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in clean)})
    best = min(eligible, key=lambda r: r["clean_mean_seconds"]) if eligible else None
    choice = {
        "frozen_at": time.time(), "selected": best, "eligible": eligible,
        "accuracy_floor": floor, "uses_prospective_outcomes": False,
        "limitation": "Best among tested profiles according to 66-question dev quality and 12-question repeated clean GPU calibration, not a proof of global optimality."}
    if not (OUT / "deployment_choice.json").exists():
        atomic_json(OUT / "deployment_choice.json", choice)
    else:
        previous = json.loads((OUT / "deployment_choice.json").read_text())
        assert previous["selected"] == best, "A resumed timing job must not change the frozen deployment choice"
        atomic_json(OUT / "deployment_choice_resume_audit.json", {"selected_unchanged": True, "original_frozen_at": previous["frozen_at"]})
    runner = None
    gc.collect()
    torch.cuda.empty_cache()
    while time.time() < deadline:
        frozen_file = OUT / "frozen_joint_selection.json"
        expected_holdout = len(manifest["mmvu_holdout"]) + len(manifest["tempcompass_holdout"])
        if frozen_file.exists() and all(len(read_jsonl(OUT / f"{p['name']}__holdout.jsonl")) == expected_holdout for p in c2["profiles"]):
            break
        atomic_json(OUT / "timing_status.json", {"stage": "waiting_for_prospective_traces", "updated_at": time.time()})
        time.sleep(30)
    else:
        raise RuntimeError("Timed out waiting for prospective traces")
    frozen = json.loads(frozen_file.read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    rows = manifest["mmvu_holdout"][:24] + manifest["tempcompass_holdout"][:24]
    loaded = None
    for name, profile in profiles.items():
        cfg = runtime_config(c2, profile)
        if runner is None or loaded != cfg["model_path"]:
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            runner = DenseRunner(cfg)
            loaded = cfg["model_path"]
        runner.cfg = cfg
        selected = frozen["selection"][name]["policy"]
        policies = [{"name": "full", "gate": "none", "mode": "full"}]
        if profile["model"] == "videoauto":
            policies += [{"name": "auto", "gate": "box", "mode": "full"},
                         {"name": "hybrid64", "gate": "box", "mode": "fixed", "budget": 64}]
        if selected["name"] not in {p["name"] for p in policies}:
            policies.append(selected)
        if (OUT / "frozen_safe_selection.json").exists():
            safe = json.loads((OUT / "frozen_safe_selection.json").read_text())["selection"][name]["policy"]
            if safe["name"] not in {p["name"] for p in policies}:
                policies.append(safe)
        if profile["model"] == "videor1":
            policies.append({"name": "deer64_raw095", "gate": "none", "mode": "confidence",
                             "threshold": .95, "allowed_checkpoints": [64,128,256,512]})
        references = {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")}
        execute_block(runner, name, rows, policies, "selected", repeats=1, references=references)
    summarize()
    atomic_json(OUT / "timing_status.json", {"stage": "complete", "updated_at": time.time()})


if __name__ == "__main__":
    main()
