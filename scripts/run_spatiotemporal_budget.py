"""Fixed matched-budget input profiles: temporal coverage versus spatial grids."""
import argparse
import fcntl
import hashlib
import json
import os
import time

import numpy as np

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from round2_policy import replay_dense
from analyze_mechanisms import paired_stats, records
from analyze_round2 import evaluate

OUT = ROOT / "results/round2"


def visual_tokens(row):
    return int(sum(np.prod(grid) for grid in row["video_grid_thw"]) // 4)


def summarize(protocol, shared_policy):
    result = {"purpose": protocol["purpose"], "profiles": {},
              "budget_definition": "video_grid_thw product / 4, since the checkpoint's spatial_merge_size is 2. Counts image/video input tokens, not attention FLOPs.",
              "limitations": "Exploratory follow-up after baseline outcomes were known; approximately matched token counts do not imply exactly equal runtime, temporal information, spatial detail, or attention cost."}
    for profile in protocol["profiles"]:
        name, reference = profile["name"], profile["reference"]
        policies = [{"name": "full", "mode": "full", "gate": "none"},
                    {"name": "prefix_hybrid64", "mode": "fixed", "gate": "label", "budget": 64}, shared_policy]
        result["profiles"][name] = {"reference": reference, "stages": {}}
        for stage in ["development", "holdout"]:
            rows = read_jsonl(OUT / f"{name}__{stage}.jsonl")
            refs = {r["id"]: r for r in read_jsonl(OUT / f"{reference}__{stage}.jsonl")}
            if not rows:
                continue
            datasets = ["mmvu"] if stage == "development" else ["mmvu", "tempcompass", "pooled"]
            result["profiles"][name]["stages"][stage] = {}
            for dataset in datasets:
                a = [r for r in rows if r["id"] in refs and (dataset == "pooled" or r["dataset"] == dataset)]
                if not a:
                    continue
                b = [refs[r["id"]] for r in a]
                ratios = np.array([visual_tokens(x)/visual_tokens(y) for x,y in zip(a,b)])
                matched_a = [r for r, ratio in zip(a, ratios) if .85 <= ratio <= 1.15]
                matched_b = [refs[r["id"]] for r in matched_a]
                table = []
                for policy in policies:
                    score = evaluate(a, policy, uncertainty=stage == "holdout")
                    score["paired_vs_reference_same_policy"] = paired_stats(records(a, policy), records(b, policy))
                    score["matched_budget_sensitivity"] = paired_stats(records(matched_a, policy), records(matched_b, policy))
                    table.append(score)
                result["profiles"][name]["stages"][stage][dataset] = {
                    "n": len(a), "expected": 66 if stage == "development" else {"mmvu":180,"tempcompass":120,"pooled":300}[dataset],
                    "mean_visual_tokens": float(np.mean([visual_tokens(r) for r in a])),
                    "reference_mean_visual_tokens": float(np.mean([visual_tokens(r) for r in b])),
                    "per_question_ratio_range": [float(ratios.min()), float(ratios.max())],
                    "matched_budget_n": len(matched_a), "table": table}
    atomic_json(OUT / "spatiotemporal_budget_summary.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-profile", choices=["auto_f8_highres", "auto_f16_highres"])
    parser.add_argument("--wait-for-native", action="store_true")
    args = parser.parse_args()
    path = ROOT / "configs/spatiotemporal_budget.json"
    protocol = json.loads(path.read_text())
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    policy = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]["auto_f32"]["policy"]
    freeze = OUT / "frozen_spatiotemporal_budget.json"
    if not freeze.exists():
        atomic_json(freeze, {"frozen_at": time.time(), "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "shared_policy": policy, "new_threshold_fitting": False})
    else:
        assert json.loads(freeze.read_text())["protocol_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    deadline = time.time() + protocol["max_hours"] * 3600
    status_name = "spatiotemporal_budget_secondary_status.json" if args.only_profile else "spatiotemporal_budget_status.json"
    if args.wait_for_native:
        while time.time() < deadline:
            status_path = OUT / "worker2_status.json"
            if status_path.exists() and json.loads(status_path.read_text()).get("stage") == "complete":
                break
            atomic_json(OUT / status_name, {"stage": "waiting_for_native_gpu0", "updated_at": time.time()})
            time.sleep(30)
        else:
            raise RuntimeError("Budget worker timed out awaiting native collector")
    runner = None
    selected_profiles = [p for p in protocol["profiles"] if args.only_profile is None or p["name"] == args.only_profile]
    for stage in ["development", "holdout"]:
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        for profile in selected_profiles:
            lock_path = "/tmp/tekai324_deer/round2/budget_" + profile["name"] + "_" + stage + ".lock"
            with open(lock_path, "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = OUT / f"{profile['name']}__{stage}.jsonl"
                repair_incomplete_tail(path)
                done = {r["id"] for r in read_jsonl(path)}
                if len(done) == len(rows):
                    continue
                cfg = runtime_config(c2, profile)
                if runner is None:
                    runner = DenseRunner(cfg)
                    assert runner.processor.video_processor.merge_size == 2
                runner.cfg = cfg
                for row in rows:
                    if row["id"] in done:
                        continue
                    if time.time() > deadline:
                        raise RuntimeError("Spatiotemporal budget study reached its finite runtime budget")
                    value = runner.collect(permute(row, 0))
                    value.update(profile=profile["name"], physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), actual_visual_tokens=visual_tokens(value))
                    with path.open("a") as f:
                        f.write(json.dumps(value, ensure_ascii=False) + "\n")
                    done.add(row["id"])
                    atomic_json(OUT / status_name, {"stage": stage, "profile": profile["name"],
                                "completed": len(done), "expected": len(rows), "updated_at": time.time()})
                    print(f"ST_BUDGET {stage} {profile['name']} {len(done)}/{len(rows)} {row['id']} visual_tokens={value['actual_visual_tokens']}", flush=True)
            summarize(protocol, policy)
    summarize(protocol, policy)
    atomic_json(OUT / status_name, {"stage": "complete", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
