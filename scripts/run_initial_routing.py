"""Reuse existing traces to compare pre-answer versus post-exit confidence routing."""
import json
import statistics
import time

import numpy as np

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from view_routing import exit_confidence
from analyze_mechanisms import paired_stats

OUT = ROOT / "results/round2"


def route(a, c, policy8, policy32, family, threshold):
    if family == "always32_joint":
        return replay_dense(c, policy32), ["c"]
    if family == "initial_confidence":
        initial = a.get("prefix_answer")
        if initial and initial["answer"] and initial["confidence"] >= threshold:
            return {"answer": initial["answer"], "tokens": initial["tokens"]}, ["a"]
    else:
        answer = replay_dense(a, policy8)
        if family == "always8_joint" or exit_confidence(a, answer, policy8) >= threshold:
            return answer, ["a"]
    return replay_dense(c, policy32), ["a", "c"]


def evaluate_route(rows, a, c, policy8, policy32, family, threshold):
    candidate, reference = {}, {}
    frame_counts, token_counts = [], []
    branches = []
    for row in rows:
        result, calls = route(a[row["id"]], c[row["id"]], policy8, policy32, family, threshold)
        baseline = replay_dense(c[row["id"]], policy32)
        candidate[row["id"]] = {"correct": int(result["answer"] == row["answer"]), "source_group": row["source_group"]}
        reference[row["id"]] = {"correct": int(baseline["answer"] == row["answer"]), "source_group": row["source_group"]}
        records = {"a": a[row["id"]], "c": c[row["id"]]}
        frame_counts.append(sum(records[key]["frames"] for key in calls))
        token_counts.append(sum(sum(np.prod(grid) for grid in records[key]["video_grid_thw"]) / 4 for key in calls))
        branches.append("+".join(calls))
    from collections import Counter
    return {"family": family, **paired_stats(candidate, reference), "mean_encoded_frames": statistics.mean(frame_counts),
            "mean_video_tokens_across_actual_views": statistics.mean(token_counts), "routes": dict(Counter(branches))}


def online_confidence(record):
    if record["exit_stage"] == "initial":
        key = "prefix_answer" if record["policy_config"]["gate"] == "label" else "initial"
        return (record.get(key) or {}).get("confidence", 0)
    if record["exit_stage"] == "intermediate":
        return record["checkpoints"][-1]["neutral"]["raw_confidence"]
    return 0.


def execute_initial_route(runner, row, cfg8, cfg32, policy32, threshold=.99):
    """Shared production path for the later matched, clean-GPU comparison."""
    runner.cfg = cfg8
    sparse = runner.collect(permute(row, 0), policy={"name": "read_first_label", "gate": "label", "gate_threshold": 0., "mode": "full"})
    if online_confidence(sparse) >= threshold:
        return sparse, [sparse], ["a"]
    runner.cfg = cfg32
    full_view = runner.collect(permute(row, 0), policy=policy32)
    return full_view, [sparse, full_view], ["a", "c"]


def main():
    protocol = json.loads((ROOT / "configs/initial_confidence_routing.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]
    policy8, policy32 = frozen["auto_f8"]["policy"], frozen["auto_f32"]["policy"]
    tables = {}
    a = {r["id"]: r for r in read_jsonl(OUT / "auto_f8__development.jsonl")}
    c = {r["id"]: r for r in read_jsonl(OUT / "auto_f32__development.jsonl")}
    table = [evaluate_route(manifest["development"], a, c, policy8, policy32, family, protocol["threshold"]) for family in protocol["policies"]]
    initial = next(r for r in table if r["family"] == "initial_confidence")
    target = OUT / "frozen_initial_routing.json"
    if not target.exists():
        atomic_json(target, {"frozen_at": time.time(), "expand": initial["harms"] == 0 and initial["mean_encoded_frames"] < 32,
                            "threshold": protocol["threshold"], "development_table": table, "uses_routing_holdout": False})
    decision = json.loads(target.read_text())
    if not decision["expand"]:
        atomic_json(OUT / "initial_routing_summary.json", {"decision": decision})
        atomic_json(OUT / "initial_routing_status.json", {"stage": "closed_after_development_pilot", "updated_at": time.time()})
        return
    a = {r["id"]: r for r in read_jsonl(OUT / "auto_f8__holdout.jsonl")}
    c = {r["id"]: r for r in read_jsonl(OUT / "auto_f32__holdout.jsonl")}
    for dataset, rows in [("mmvu", manifest["mmvu_holdout"]), ("tempcompass", manifest["tempcompass_holdout"]),
                          ("pooled", manifest["mmvu_holdout"] + manifest["tempcompass_holdout"])]:
        tables[dataset] = [evaluate_route(rows, a, c, policy8, policy32, family, protocol["threshold"]) for family in protocol["policies"]]
    atomic_json(OUT / "initial_routing_summary.json", {"decision": decision, "holdouts": tables,
                "scope": "Exploratory follow-up using existing traces; actual online validation follows. Video-token counts are workloads, not runtime or FLOPs."})
    # Actual execution: stop the sparse model at its first label, then decide.
    from round2_runtime import DenseRunner
    from round2_worker import runtime_config
    from round2_timing import gpu_audit
    from run_round1 import get_frames, sync_time
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    configs = {key: runtime_config(c2, next(p for p in c2["profiles"] if p["name"] == name)) for key, name in [("a", "auto_f8"), ("c", "auto_f32")]}
    runner = DenseRunner(configs["a"])
    label_only = {"name": "read_first_label", "gate": "label", "gate_threshold": 0., "mode": "full"}
    rows = manifest["mmvu_holdout"][:18] + manifest["tempcompass_holdout"][:18]
    for row in rows:
        for cfg in configs.values():
            get_frames(row, cfg)
    for key in configs:
        runner.cfg = configs[key]
        runner.collect(permute(manifest["development"][0], 0), policy=policy32 if key == "c" else label_only)
    path = OUT / "initial_routing_timing.jsonl"
    repair_incomplete_tail(path)
    done = {(r["id"], r["family"]) for r in read_jsonl(path)}
    families = protocol["policies"]
    for i, row in enumerate(rows):
        for family in families[i % len(families):] + families[:i % len(families)]:
            if (row["id"], family) in done:
                continue
            before = gpu_audit()
            started = sync_time()
            calls, values = [], []
            def run(key, rule):
                runner.cfg = configs[key]
                value = runner.collect(permute(row, 0), policy=rule)
                calls.append(key)
                values.append(value)
                return value
            if family == "always32_joint":
                chosen = run("c", policy32)
            else:
                sparse = run("a", label_only if family == "initial_confidence" else policy8)
                if family == "always8_joint" or online_confidence(sparse) >= protocol["threshold"]:
                    chosen = sparse
                else:
                    chosen = run("c", policy32)
            seconds = sync_time() - started
            after = gpu_audit()
            expected, expected_calls = route(a[row["id"]], c[row["id"]], policy8, policy32, family, protocol["threshold"])
            value = {"id": row["id"], "dataset": row["dataset"], "source_group": row["source_group"], "family": family,
                     "answer": chosen["final_answer"], "correct": chosen["final_answer"] == row["answer"], "calls": calls,
                     "wall_seconds": seconds, "gpu_clean_observed": before["clean_observed"] and after["clean_observed"],
                     "encoded_frames": sum(v["frames"] for v in values), "decode_tokens": sum(v["online_decode_tokens_including_probes"] for v in values),
                     "replay_agrees": chosen["final_answer"] == expected["answer"] and calls == expected_calls}
            with path.open("a") as f:
                f.write(json.dumps(value) + "\n")
            done.add((row["id"], family))
            atomic_json(OUT / "initial_routing_status.json", {"stage": "online_timing", "completed": len(done), "expected": len(rows)*len(families), "updated_at": time.time()})
    records = read_jsonl(path)
    timing = []
    for family in families:
        group = [r for r in records if r["family"] == family]
        clean = [r for r in group if r["gpu_clean_observed"]]
        timing.append({"family": family, "n": len(group), "clean_n": len(clean), "accuracy": statistics.mean(r["correct"] for r in group),
                       "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in group),
                       "clean_mean_seconds": statistics.mean(r["wall_seconds"] for r in clean) if clean else None,
                       "replay_mismatches": sum(not r["replay_agrees"] for r in group),
                       "mean_encoded_frames": statistics.mean(r["encoded_frames"] for r in group)})
    atomic_json(OUT / "initial_routing_timing_summary.json", {"table": timing,
                "limitation": "36 matched videos. Main accuracy uses 300 videos. Shared-GPU times are not clean latency claims; inspect per-request audits."})
    atomic_json(OUT / "initial_routing_status.json", {"stage": "complete", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
