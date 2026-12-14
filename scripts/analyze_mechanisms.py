"""Descriptive analyses only: never refit any frozen controller on holdout data."""
import json
import math
import statistics
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense
from view_routing import exit_confidence

OUT = ROOT / "results/round2"


def paired_stats(candidate, reference):
    """Cluster paired observations by original source, including development repeats."""
    keys = sorted(set(candidate) & set(reference))
    if not keys:
        return None
    groups = defaultdict(lambda: [0, 0, 0])
    harms = gains = 0
    for key in keys:
        a, b = candidate[key], reference[key]
        group = groups[a["source_group"]]
        group[0] += a["correct"]
        group[1] += b["correct"]
        group[2] += 1
        harms += b["correct"] and not a["correct"]
        gains += a["correct"] and not b["correct"]
    values = np.array(list(groups.values()), dtype=float)
    rng = np.random.default_rng(20261212)
    samples = values[rng.integers(0, len(values), size=(4000, len(values)))].sum(axis=1)
    delta = (samples[:, 0] - samples[:, 1]) / samples[:, 2]
    discordant = harms + gains
    exact_p = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(harms, gains) + 1)) / 2 ** discordant) if discordant else 1.
    return {"n": len(keys), "original_sources": len(groups),
            "candidate_accuracy": sum(candidate[k]["correct"] for k in keys) / len(keys),
            "reference_accuracy": sum(reference[k]["correct"] for k in keys) / len(keys),
            "accuracy_delta": sum(candidate[k]["correct"] - reference[k]["correct"] for k in keys) / len(keys),
            "harms": int(harms), "gains": int(gains),
            "source_cluster_bootstrap_delta_95ci": np.quantile(delta, [.025, .975]).tolist(),
            "mcnemar_exact_p_descriptive": exact_p,
            "note": "Exploratory multiple comparisons, without multiplicity correction. McNemar assumes independent pairs; development questions share sources, so use clustered intervals there."}


def records(rows, policy):
    source_path = ROOT / "configs/round2_source_groups.json"
    source_by_id = json.loads(source_path.read_text()) if source_path.exists() else {}
    return {r["id"]: {"correct": int(replay_dense(r, policy)["answer"] == r["gold"]),
                       "source_group": r.get("source_group", source_by_id.get(r["id"], r["video_id"]))} for r in rows}


def main():
    if not (OUT / "deployment_choice.json").exists():
        return
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]
    config = json.loads((ROOT / "configs/round2.json").read_text())
    comparisons, calibration, trajectories, errors, cost = [], [], [], [], []
    full = {"name": "full", "gate": "none", "mode": "full"}
    for stage in ["development", "holdout"]:
        reference = read_jsonl(OUT / f"auto_f32__{stage}.jsonl")
        for profile in config["profiles"]:
            name = profile["name"]
            rows = read_jsonl(OUT / f"{name}__{stage}.jsonl")
            policy = frozen[name]["policy"]
            datasets = ["mmvu"] if stage == "development" else ["mmvu", "tempcompass", "pooled"]
            for dataset in datasets:
                a = [r for r in rows if dataset == "pooled" or r["dataset"] == dataset]
                b = [r for r in reference if dataset == "pooled" or r["dataset"] == dataset]
                if not a:
                    continue
                expected = 66 if stage == "development" else {"mmvu": 180, "tempcompass": 120, "pooled": 300}[dataset]
                for cp, rp, label in [(policy, full, "selected_vs_full32"), (full, full, "full_vs_full32")]:
                    stats = paired_stats(records(a, cp), records(b, rp))
                    if stats:
                        comparisons.append({"profile": name, "stage": stage, "dataset": dataset,
                                            "comparison": label, "complete": len(a) == expected, **stats})
                bins = defaultdict(list)
                for r in a:
                    result = replay_dense(r, policy)
                    confidence = exit_confidence(r, result, policy)
                    # A final answer has no comparable confidence in this trace schema.
                    if result["stage"] == "final":
                        label = "final_without_exit_confidence"
                    else:
                        label = next((label for lo, hi, label in [(0, .9, "below.9"), (.9, .95, ".9-.95"),
                                     (.95, .99, ".95-.99"), (.99, .995, ".99-.995"),
                                     (.995, .999, ".995-.999"), (.999, 1.000001, ".999-1")]
                                      if lo <= confidence < hi), "outside_range")
                    bins[label].append((confidence, result["answer"] == r["gold"]))
                    if result["answer"] != r["gold"] and name in {"auto_f8", "auto_f32", "videor1_f32"}:
                        errors.append({"id": r["id"], "dataset": dataset, "stage": stage, "profile": name,
                                       "subject": r["subject"], "gold": r["gold"], "selected_answer": result["answer"],
                                       "full_answer": r["final_answer"], "exit_stage": result["stage"],
                                       "exit_confidence": confidence if result["stage"] != "final" else None,
                                       "tokens": result["tokens"], "source_group": r.get("source_group")})
                for label, vals in bins.items():
                    calibration.append({"profile": name, "stage": stage, "dataset": dataset,
                                        "complete": len(a) == expected, "confidence_bin": label,
                                        "n": len(vals), "accuracy": statistics.mean(y for _, y in vals),
                                        "mean_confidence": statistics.mean(x for x, _ in vals) if label != "final_without_exit_confidence" else None})
                initial_answered = [r for r in a if (r.get("initial") or {}).get("answer")]
                item = {"profile": name, "stage": stage, "dataset": dataset, "n": len(a),
                        "complete": len(a) == expected, "initial_answered_n": len(initial_answered),
                        "initial_final_disagreements": sum(r["initial"]["answer"] != r["final_answer"] for r in initial_answered),
                        "initial_wrong_final_correct": sum(r["initial"]["answer"] != r["gold"] and r["full_correct"] for r in initial_answered),
                        "initial_correct_final_wrong": sum(r["initial"]["answer"] == r["gold"] and not r["full_correct"] for r in initial_answered),
                        "full_truncations": sum(r["truncated"] for r in a), "budgets": []}
                first_probes = [next((p["neutral"] for p in r["checkpoints"] if p["thought_tokens"] == 0), None) for r in a]
                first_probes = [p for p in first_probes if p is not None]
                if first_probes:
                    item["zero_thought_probability_components"] = {
                        "n": len(first_probes), "valid_option_top_token_rate": statistics.mean(p["valid"] for p in first_probes),
                        "mean_option_mass": statistics.mean(p["option_mass"] for p in first_probes),
                        "mean_raw_best_option_probability": statistics.mean(p["raw_confidence"] for p in first_probes),
                        "mean_conditional_best_option_probability": statistics.mean(max(p["normalized_option_probs"]) for p in first_probes)}
                for budget in config["checkpoints"]:
                    rule = {"name": f"fixed{budget}", "gate": "none", "mode": "fixed", "budget": budget}
                    predictions = [(r, replay_dense(r, rule)) for r in a]
                    actual = [(r, p) for r, p in predictions if p["stage"] == "intermediate"]
                    item["budgets"].append({"budget": budget, "all_rows_accuracy": statistics.mean(p["answer"] == r["gold"] for r, p in predictions),
                                            "actual_probe_n": len(actual),
                                            "actual_probe_wrong_final_correct": sum(p["answer"] != r["gold"] and r["full_correct"] for r, p in actual),
                                            "actual_probe_correct_final_wrong": sum(p["answer"] == r["gold"] and not r["full_correct"] for r, p in actual)})
                trajectories.append(item)
    for stage in ["initial", "calibration", "selected"]:
        groups = defaultdict(list)
        for row in read_jsonl(OUT / f"timing_{stage}.jsonl"):
            if row["gpu_clean_observed"]:
                groups[(row["profile"], row["online_policy"])].append(row)
        for (profile, policy), vals in groups.items():
            mean = statistics.mean(r["diagnostic_wall_seconds"] for r in vals)
            pre = statistics.mean(r["preprocess_seconds"] + r["prefill_seconds"] for r in vals)
            cost.append({"stage": stage, "profile": profile, "policy": policy, "clean_n": len(vals),
                         "mean_total_seconds": mean, "mean_processor_plus_prefill_seconds": pre,
                         "mean_residual_seconds": mean - pre, "prefill_share": pre / mean,
                         "mean_decode_tokens": statistics.mean(r["online_decode_tokens_including_probes"] for r in vals)})
    atomic_json(OUT / "mechanism_analysis.json", {"frame_and_backbone_comparisons": comparisons,
                "exit_calibration": calibration, "correctness_trajectories": trajectories,
                "clean_latency_decomposition": cost, "errors": errors,
                "purpose": "Descriptive mechanism/error analysis; these results never change frozen selections. Native-vs-auto comparisons change both checkpoint and native prompt, so are not causal training ablations."})
    lines = ["Round 2 descriptive mechanism analysis", "", "Completed new-source cohorts: selected policy versus 32-frame full baseline"]
    for row in comparisons:
        if row["stage"] == "holdout" and row["complete"] and row["comparison"] == "selected_vs_full32":
            lines.append(f"{row['profile']} {row['dataset']} n={row['n']}: {100*row['candidate_accuracy']:.2f}% vs {100*row['reference_accuracy']:.2f}%; delta={100*row['accuracy_delta']:+.2f}pp; harms={row['harms']} gains={row['gains']}; CI={row['source_cluster_bootstrap_delta_95ci']}")
    lines += ["", "No thresholds were fitted on these cohorts. Partial comparisons are available in JSON and explicitly flagged.",
              "An answer-first model can process the entire video/question in prefill even if it emits zero explicit thought tokens.",
              "A zero accuracy difference in this sample does not establish a zero population harm rate."]
    (OUT / "mechanism_analysis.txt").write_text("\n".join(lines) + "\n")
    print("MECHANISM_ANALYSIS_UPDATED", flush=True)


if __name__ == "__main__":
    main()
