"""Matched-budget harms, exact paired tests, and a post-hoc shuffled-depth control."""
import csv
import json
import math
from collections import Counter

import numpy as np

from common import ROOT, atomic_json, read_jsonl
from analyze_round2 import evaluate
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


def score_auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    positive, negative = scores[labels], scores[~labels]
    if not len(positive) or not len(negative):
        return None
    difference = positive[:,None] - negative[None,:]
    return float(np.mean((difference > 0) + .5*(difference == 0)))


def scheduled_readout(record, budget):
    calls = inputs = 0
    for checkpoint in record["checkpoints"]:
        if budget is not None and checkpoint["thought_tokens"] > budget:
            break
        calls += 1
        inputs += checkpoint["neutral"]["input_tokens"]
        if budget is not None and checkpoint["thought_tokens"] == budget:
            if checkpoint["neutral"]["valid"]:
                return checkpoint["neutral"]["answer"], checkpoint["total_tokens"] + calls, inputs
            break
    return record["final_answer"], record["full_tokens"] + calls, inputs


def main():
    rows = read_jsonl(OUT / "videor1_f32__holdout.jsonl")
    if len(rows) != 300:
        return
    safe = json.loads((OUT / "frozen_safe_selection.json").read_text())["selection"]["videor1_f32"]["policy"]
    full = {"name": "full", "mode": "full", "gate": "none"}
    rules = [full] + [{"name": f"fixed{b}", "mode": "fixed", "gate": "none", "budget": b} for b in [0,8,16,32,64,128,256]]
    rules += [safe, {"name": "first_valid", "mode": "confidence", "gate": "none", "threshold": 0.},
              {"name": "dense_raw095", "mode": "confidence", "gate": "none", "threshold": .95},
              {"name": "periodic_raw095", "mode": "confidence", "gate": "none", "threshold": .95, "allowed_checkpoints": [64,128,256,512]},
              {"name": "dense_normalized095", "mode": "confidence", "gate": "none", "threshold": .95, "score": "normalized"},
              {"name": "periodic_normalized095", "mode": "confidence", "gate": "none", "threshold": .95, "score": "normalized", "allowed_checkpoints": [64,128,256,512]}]
    table = [evaluate(rows, rule, uncertainty=True) for rule in rules]
    adaptive = [replay_dense(r,safe) for r in rows]
    fixed = [replay_dense(r,{"name":"fixed128","mode":"fixed","gate":"none","budget":128}) for r in rows]
    adaptive_harms = np.array([r["full_correct"] and p["answer"] != r["gold"] for r,p in zip(rows,adaptive)])
    fixed_harms = np.array([r["full_correct"] and p["answer"] != r["gold"] for r,p in zip(rows,fixed)])
    rescued = int((fixed_harms & ~adaptive_harms).sum())
    introduced = int((adaptive_harms & ~fixed_harms).sum())
    d = rescued + introduced
    p = min(1.,2*sum(math.comb(d,k) for k in range(min(rescued,introduced)+1))/2**d) if d else 1.
    rng = np.random.default_rng(20261212)
    indexes = rng.integers(0,300,size=(4000,300))
    difference = adaptive_harms.astype(float) - fixed_harms.astype(float)
    harm_comparison = {"adaptive_policy":safe, "reference_policy":"fixed128", "n":300,
        "adaptive_harms_vs_full":int(adaptive_harms.sum()), "fixed_harms_vs_full":int(fixed_harms.sum()),
        "full_correct_questions":sum(r["full_correct"] for r in rows),
        "harm_rate_delta":float(difference.mean()), "paired_source_bootstrap_95ci":np.quantile(difference[indexes].mean(axis=1),[.025,.975]).tolist(),
        "exact_p_for_introduced_harm_indicator":p,
        "interpretation":"This tests baseline-correct decision preservation, not overall accuracy. The fixed rule also corrects more baseline-wrong answers; report gains and overall accuracy alongside harms."}
    codes = [p["checkpoint"] if p["stage"] == "intermediate" else None for p in adaptive]
    by_dataset = {dataset:[i for i,r in enumerate(rows) if r["dataset"] == dataset] for dataset in ["mmvu","tempcompass"]}
    shuffle_results = []
    for trial in range(200):
        assigned = [None]*len(rows)
        for group in by_dataset.values():
            shift = int(rng.integers(1,len(group)))
            for j,target in enumerate(group):
                assigned[target] = codes[group[(j+shift)%len(group)]]
        predictions = [scheduled_readout(r,budget) for r,budget in zip(rows,assigned)]
        shuffle_results.append({"trial":trial,
            "accuracy":float(np.mean([answer == r["gold"] for r,(answer,_,_) in zip(rows,predictions)])),
            "harms":sum(r["full_correct"] and answer != r["gold"] for r,(answer,_,_) in zip(rows,predictions)),
            "gains":sum(not r["full_correct"] and answer == r["gold"] for r,(answer,_,_) in zip(rows,predictions)),
            "mean_decode_tokens":float(np.mean([tokens for _,tokens,_ in predictions])),
            "mean_probe_input_tokens":float(np.mean([inputs for _,_,inputs in predictions]))})
    ranking = []
    for budget in [0,64,128]:
        eligible = [(r,next((c["neutral"] for c in r["checkpoints"] if c["thought_tokens"] == budget),None)) for r in rows]
        eligible = [(r,p) for r,p in eligible if p is not None and p["valid"]]
        labels = [p["answer"] == r["gold"] for r,p in eligible]
        raw = np.array([p["raw_confidence"] for _,p in eligible])
        normalized = np.array([max(p["normalized_option_probs"]) for _,p in eligible])
        truth = np.array(labels)
        deltas = []
        for _ in range(1000):
            sample = rng.integers(0,len(eligible),size=len(eligible))
            a, b = score_auc(truth[sample],normalized[sample]), score_auc(truth[sample],raw[sample])
            if a is not None and b is not None:
                deltas.append(a-b)
        ranking.append({"thought_budget":budget,"valid_probe_n":len(eligible),
                        "raw_confidence_auc":score_auc(labels,raw),
                        "normalized_confidence_auc":score_auc(labels,normalized),
                        "margin_auc":score_auc(labels,[p["margin"] for _,p in eligible]),
                        "paired_source_bootstrap_normalized_minus_raw_auc_95ci":np.quantile(deltas,[.025,.975]).tolist()})
    atomic_json(OUT / "native_adaptivity_analysis.json", {"table":table,"harm_comparison":harm_comparison,
        "score_correctness_ranking":ranking,"adaptive_depth_distribution":dict(Counter(str(code) for code in codes)),
        "shuffled_depth_control":shuffle_results,
        "shuffle_protocol":"Post-hoc counterfactual: cyclically permute the frozen adaptive policy's stopping depths within each dataset, using nonzero shifts. Assignment never consults correctness or the target video's stopping state. Preserve depth counts and charge the same prefix probes; invalid assigned probes fall back to full decoding.",
        "limitations":"The shuffled-depth analysis uses completed policy trajectories and is not an independently selected deployable method or measured latency. Equal generated-token budgets need not mean equal runtime: all probe-input costs are reported. Exact accuracy tests and conservative intervals address rare discordances."})
    with (OUT / "native_policy_ablation.csv").open("w",newline="") as f:
        fields = ["policy","accuracy","mean_decode_tokens","mean_probe_input_tokens","mean_probe_calls","harms_vs_full","gains_vs_full","mcnemar_exact_two_sided_p","paired_accuracy_delta_conservative_95ci"]
        writer = csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows({key:r[key]["name"] if key == "policy" else r[key] for key in fields} for r in table)


if __name__ == "__main__":
    main()
