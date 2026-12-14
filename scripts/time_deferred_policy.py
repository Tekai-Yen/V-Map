"""Only benchmark deferred production when its fixed policy meets the quality floor."""
import json
import statistics
import time

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from round2_worker import runtime_config
from round2_timing import gpu_audit
from run_round1 import get_frames, sync_time

OUT = ROOT / "results/round2"


def run_if_eligible(runner):
    c = json.loads((ROOT / "configs/round2.json").read_text())
    cfg = runtime_config(c, next(p for p in c["profiles"] if p["name"] == "auto_f32"))
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    original = {r["id"]: r for r in read_jsonl(OUT / "auto_f32__holdout.jsonl")}
    full_diagnostic = {r["id"]: r for r in read_jsonl(OUT / "anchor_deferred_initial__holdout.jsonl")}
    joint = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]["auto_f32"]["policy"]
    selected = json.loads((OUT / "frozen_anchor_decision.json").read_text())["deferred_policy"]
    prefix = "\\boxed{Let's analyze the problem step by step.}"
    actual_path = OUT / "deferred_policy__holdout.jsonl"
    repair_incomplete_tail(actual_path)
    done = {r["id"] for r in read_jsonl(actual_path)}
    runner.cfg = {**cfg, "prefill_prefix_text": prefix}
    for row in manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]:
        if row["id"] in done:
            continue
        result = runner.collect(permute(row, 0), policy=selected)
        if row["id"] in full_diagnostic:
            expected = replay_dense(full_diagnostic[row["id"]], selected)
            result["replay_agrees_with_available_full_diagnostic"] = result["final_answer"] == expected["answer"]
        with actual_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
        done.add(row["id"])
        atomic_json(OUT / "anchor_deferred_status.json", {"stage": "validating_selected_policy", "completed": len(done), "expected": 300, "updated_at": time.time()})
        print(f"DEFERRED_ONLINE {len(done)}/300 {row['id']} answer={result['final_answer']}", flush=True)
    deferred = {r["id"]: r for r in read_jsonl(actual_path)}
    from analyze_mechanisms import paired_stats
    table = {}
    for dataset in ["mmvu", "tempcompass", "pooled"]:
        keys = [k for k,r in deferred.items() if dataset == "pooled" or r["dataset"] == dataset]
        candidate = {k: {"correct": int(deferred[k]["full_correct"]), "source_group": deferred[k]["source_group"]} for k in keys}
        reference = {k: {"correct": int(replay_dense(original[k], joint)["answer"] == original[k]["gold"]), "source_group": deferred[k]["source_group"]} for k in keys}
        table[dataset] = {**paired_stats(candidate, reference),
                          "mean_decode_tokens": statistics.mean(deferred[k]["online_decode_tokens_including_probes"] for k in keys),
                          "mean_forced_prefix_input_tokens": statistics.mean(deferred[k]["forced_prefix_tokens"] for k in keys)}
    atomic_json(OUT / "deferred_policy_summary.json", {"policy": selected, "actual_online_n": len(deferred), "datasets": table,
                "full_deferred_mechanism_subset_is_separate": True,
                "scope": "Actual fixed stopping policy on all 300 sources. Full deferred continuations are a smaller runtime-limited mechanism subset; no threshold refitting."})
    a = list(deferred.values())
    b = [replay_dense(original[k], joint) for k in deferred]
    accuracy = statistics.mean(r["full_correct"] for r in a)
    reference_accuracy = statistics.mean(p["answer"] == original[k]["gold"] for k,p in zip(deferred,b))
    eligible = len(deferred) == 300 and accuracy >= reference_accuracy - .01 and statistics.mean(r["online_decode_tokens_including_probes"] for r in a) < statistics.mean(p["tokens"] for p in b)
    atomic_json(OUT / "deferred_online_decision.json", {"benchmark": eligible, "accuracy": accuracy,
                "reference_joint_accuracy": reference_accuracy, "thresholds_refitted": False,
                "note": "Conditional workload benchmark after exploratory accuracy evaluation, not another fitted policy or independent confirmation."})
    if not eligible:
        return
    methods = [("full", False, {"name":"full","gate":"none","mode":"full"}),
               ("auto", False, {"name":"auto","gate":"box","mode":"full"}),
               ("joint", False, joint), ("deferred_selected", True, selected)]
    rows = manifest["mmvu_holdout"][:18] + manifest["tempcompass_holdout"][:18]
    for row in rows:
        get_frames(row, cfg)
    for _, forced, rule in methods:
        runner.cfg = {**cfg, "prefill_prefix_text": prefix} if forced else cfg
        runner.collect(permute(manifest["development"][0], 0), policy=rule)
    path = OUT / "deferred_online_timing.jsonl"
    repair_incomplete_tail(path)
    done = {(r["id"], r["method"]) for r in read_jsonl(path)}
    for i, row in enumerate(rows):
        for method, forced, rule in methods[i%len(methods):] + methods[:i%len(methods)]:
            if (row["id"], method) in done:
                continue
            runner.cfg = {**cfg, "prefill_prefix_text": prefix} if forced else cfg
            before = gpu_audit()
            result = runner.collect(permute(row,0), policy=rule)
            after = gpu_audit()
            expected = {"answer": deferred[row["id"]]["final_answer"], "tokens": deferred[row["id"]]["online_decode_tokens_including_probes"]} if forced else replay_dense(original[row["id"]], rule)
            result.update(method=method, gpu_clean_observed=before["clean_observed"] and after["clean_observed"],
                          replay_agrees=result["final_answer"] == expected["answer"],
                          token_count_agrees=result["online_decode_tokens_including_probes"] == expected["tokens"])
            with path.open("a") as f:
                f.write(json.dumps(result) + "\n")
            done.add((row["id"], method))
    records = read_jsonl(path)
    table = []
    for method, _, _ in methods:
        group = [r for r in records if r["method"] == method]
        clean = [r for r in group if r["gpu_clean_observed"]]
        table.append({"method": method, "n": len(group), "clean_n": len(clean),
                      "accuracy": statistics.mean(r["full_correct"] for r in group),
                      "mean_wall_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in group),
                      "clean_mean_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in clean) if clean else None,
                      "replay_mismatches": sum(not r["replay_agrees"] for r in group)})
    atomic_json(OUT / "deferred_online_summary.json", {"table": table, "scope": "36 matched videos; inspect GPU audits before making latency claims."})
