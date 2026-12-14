"""CPU-only, frozen finite policy replay; evaluation is post-hoc descriptive.

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_review3_policies.py
Only configs/review3_policies.json and results/review3/policy* are owned here.
"""
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from round2_policy import replay_dense

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/review3"


def read(path):
    return [json.loads(s) for s in (ROOT / path).read_text().splitlines() if s.strip()]


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def observe(row):
    """Strict online view: no gold, correctness, source, text or future answers."""
    return {"final_answer": row["final_answer"], "full_tokens": row["full_tokens"],
            "checkpoints": [{"thought_tokens": c["thought_tokens"], "total_tokens": c["total_tokens"],
                             "neutral": {k: c["neutral"][k] for k in
                                         ["valid", "answer", "raw_confidence", "margin", "option_mass",
                                          "normalized_option_probs", "input_tokens"]}}
                            for c in row["checkpoints"]]}


def score(p, family):
    if family == "raw":
        return p["raw_confidence"]
    if family == "normalized":
        return max(p["normalized_option_probs"])
    return p["margin"]


def replay(obs, policy, learned_scores=None, forced_checkpoint=None):
    calls = inputs = 0
    for c in obs["checkpoints"]:
        t = c["thought_tokens"]
        if policy["mode"] == "full":
            continue
        if policy["mode"] == "fixed" and t != policy["budget"]:
            continue
        if policy.get("schedule") is not None and t not in policy["schedule"]:
            continue
        p = c["neutral"]
        calls += 1
        inputs += p["input_tokens"]
        if policy["mode"] == "forced":
            stop = t == forced_checkpoint
        elif policy["mode"] == "fixed":
            stop = True
        elif policy["mode"] == "learned":
            value = learned_scores[t]
            stop = value >= policy["threshold"] if policy["target"] == "current_correct" else value <= policy["threshold"]
        else:
            stop = score(p, policy["family"]) >= policy["threshold"]
        if p["valid"] and stop:
            return {"answer": p["answer"], "output": c["total_tokens"] + calls,
                    "probe_input": inputs, "probe_calls": calls, "checkpoint": t, "exit": True}
    return {"answer": obs["final_answer"], "output": obs["full_tokens"] + calls,
            "probe_input": inputs, "probe_calls": calls, "checkpoint": None, "exit": False}


def metrics(rows, predictions):
    n = len(rows)
    correct = np.array([p["answer"] == r["gold"] for r, p in zip(rows, predictions)])
    full = np.array([r["full_correct"] for r in rows], bool)
    h, g = int(np.sum(full & ~correct)), int(np.sum(~full & correct))
    d = h + g
    return {"n": n, "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "harms": h, "gains": g, "delta_vs_full": (g-h)/n,
            "mean_output_tokens": float(np.mean([p["output"] for p in predictions])),
            "mean_probe_input_tokens": float(np.mean([p["probe_input"] for p in predictions])),
            "mean_probe_calls": float(np.mean([p["probe_calls"] for p in predictions])),
            "exit_count": sum(p["exit"] for p in predictions),
            "exit_histogram": dict(Counter(str(p["checkpoint"]) for p in predictions)),
            "mcnemar_exact_p": min(1., 2*sum(math.comb(d, k) for k in range(min(h, g)+1))/2**d) if d else 1.}


def tables(rows, predictions, policy, split):
    out = []
    for dataset in ["pooled"] + sorted({r["dataset"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if dataset == "pooled" or r["dataset"] == dataset]
        out.append({"split": split, "dataset": dataset, "policy": policy,
                    **metrics([rows[i] for i in ids], [predictions[i] for i in ids])})
    return out


def oracle(rows):
    counts = Counter()
    benefit_groups = set()
    repair_groups = set()
    checkpoint_counts = {}
    for r in rows:
        valid = [c for c in r["checkpoints"] if c["neutral"]["valid"]]
        current_correct = [c["neutral"]["answer"] == r["gold"] for c in valid]
        full = bool(r["full_correct"])
        counts["full_correct"] += full
        counts["any_valid_probe_correct"] += any(current_correct)
        counts["oracle_probe_or_full_correct"] += full or any(current_correct)
        counts["full_wrong_repairable_by_any_valid_probe"] += not full and any(current_correct)
        if not full and any(current_correct):
            repair_groups.add(r["source_group"])
        t0 = next((c for c in valid if c["thought_tokens"] == 0), None)
        if t0:
            good = t0["neutral"]["answer"] == r["gold"]
            counts["t0_valid"] += 1
            counts["t0_correct"] += good
            counts["t0_wrong_final_correct"] += not good and full
            counts["t0_correct_final_wrong"] += good and not full
        for c, good in zip(valid, current_correct):
            b = not good and full
            cc = checkpoint_counts.setdefault(str(c["thought_tokens"]), Counter())
            cc["valid"] += 1
            cc["current_correct"] += good
            cc["continuation_to_full_benefit_positive"] += b
            counts["valid_checkpoints"] += 1
            counts["current_correct_positive_checkpoints"] += good
            counts["benefit_positive_checkpoints"] += b
            if b:
                benefit_groups.add(r["source_group"])
    return {"n": len(rows), "source_groups": len({r["source_group"] for r in rows}),
            **dict(counts), "benefit_positive_source_groups": len(benefit_groups),
            "repairable_full_wrong_source_groups": len(repair_groups),
            "per_checkpoint": checkpoint_counts,
            "note": "Label-informed ceiling only, not a deployable oracle. Benefit target = current valid answer wrong and full final answer correct."}


def features(obs):
    result = {}
    previous = 0.
    for c in obs["checkpoints"]:
        p = c["neutral"]
        q = np.asarray(p["normalized_option_probs"], float)
        entropy = -float(np.sum(q*np.log(np.maximum(q, 1e-30)))) / math.log(len(q))
        result[c["thought_tokens"]] = [p["margin"], entropy, p["option_mass"],
                                      p["margin"]-previous, c["thought_tokens"]/512]
        previous = p["margin"]
    return result


def learn(dev_rows, dev_obs, cfg, oracle_dev):
    """This function has no evaluation rows or evaluation labels argument."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    all_features = [features(o) for o in dev_obs]
    instances, xx, groups, targets = [], [], [], {"current_correct": [], "continuation_benefit": []}
    for i, r in enumerate(dev_rows):
        for c in r["checkpoints"]:
            if not c["neutral"]["valid"]:
                continue
            good = c["neutral"]["answer"] == r["gold"]
            instances.append((i, c["thought_tokens"]))
            xx.append(all_features[i][c["thought_tokens"]])
            groups.append(r["source_group"])
            targets["current_correct"].append(int(good))
            targets["continuation_benefit"].append(int(not good and r["full_correct"]))
    xx, groups = np.asarray(xx), np.asarray(groups)
    output, models = {}, {}
    for target, yy in targets.items():
        yy = np.asarray(yy)
        positive_groups = len(set(groups[yy == 1]))
        negative_groups = len(set(groups[yy == 0]))
        if min(positive_groups, negative_groups) < cfg["rare_positive_min_source_groups"]:
            output[target] = {"status": "closed_rare_class", "positive_source_groups": positive_groups,
                              "negative_source_groups": negative_groups}
            continue
        def fit(x, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=0))
            model.fit(x, y)
            return model
        oof = np.empty(len(xx))
        for group in sorted(set(groups)):
            train, test = groups != group, groups == group
            assert not set(groups[train]) & set(groups[test])
            assert len(set(yy[train])) == 2
            oof[test] = fit(xx[train], yy[train]).predict_proba(xx[test])[:, 1]
        probabilities = [{t: 0. for t in f} for f in all_features]
        for (i, t), prob in zip(instances, oof):
            probabilities[i][t] = float(prob)
        candidates = []
        for threshold in cfg["stop_probability_grid"]:
            policy = {"name": f"learned_{target}_{threshold:g}", "mode": "learned", "target": target,
                      "threshold": threshold}
            preds = [replay(o, policy, learned_scores=p) for o, p in zip(dev_obs, probabilities)]
            candidates.append({"policy": policy, **metrics(dev_rows, preds)})
        eligible = [v for v in candidates if v["harms"] == 0]
        best = min(eligible, key=lambda v: (v["mean_output_tokens"], v["mean_probe_input_tokens"], -v["policy"]["threshold"])) if eligible else None
        useful = best is not None and best["exit_count"] > 0
        output[target] = {"status": "trained" if useful else "closed_no_zero_harm_exit",
                          "positive_source_groups": positive_groups, "negative_source_groups": negative_groups,
                          "positive_checkpoints": int(yy.sum()), "total_valid_checkpoints": len(yy),
                          "oof_candidates": candidates, "selected": best,
                          "training_question_ids": [r["id"] for r in dev_rows],
                          "validation": "40 leave-one-source-group-out folds. Threshold selected on pooled OOF predictions; this is not nested unbiased policy validation. Repeated checkpoints are correlated; 66 questions is very small."}
        if useful:
            models[target] = fit(xx, yy)
    return output, models


def shuffled_null(rows, observations, reference, seeds):
    """Dataset-exact exit matching uses reference decisions, never labels."""
    output = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shuffled = [{} for _ in rows]
        force = [None] * len(rows)
        for dataset in sorted({r["dataset"] for r in rows}):
            indexes = [i for i, r in enumerate(rows) if r["dataset"] == dataset]
            for t in [0, 8, 16, 32, 64, 128, 256, 512]:
                candidates = [(i, c["neutral"]["margin"]) for i in indexes for c in observations[i]["checkpoints"]
                              if c["thought_tokens"] == t and c["neutral"]["valid"]]
                values = rng.permutation([v for _, v in candidates])
                for (i, _), value in zip(candidates, values):
                    shuffled[i][t] = float(value)
            k = sum(reference[i]["exit"] for i in indexes)
            valid = [i for i in indexes if shuffled[i]]
            assert len(valid) >= k
            # Max-score rank yields exactly k exits. Random tie keys do not use labels.
            rank = sorted(valid, key=lambda i: (max(shuffled[i].values()), rng.random()), reverse=True)
            cutoff = max(shuffled[rank[k-1]].values()) if k else float("inf")
            for i in rank[:k]:
                force[i] = min(t for t, value in shuffled[i].items() if value >= cutoff)
            assert sum(force[i] is not None for i in indexes) == k
        policy = {"name": "confidence_shuffle_exit_matched", "mode": "forced", "seed": seed}
        preds = [replay(o, policy, forced_checkpoint=t) for o, t in zip(observations, force)]
        result = tables(rows, preds, policy, "evaluation_posthoc")
        for v in result:
            indexes = [i for i, r in enumerate(rows) if v["dataset"] == "pooled" or r["dataset"] == v["dataset"]]
            ref = metrics([rows[i] for i in indexes], [reference[i] for i in indexes])
            v["paired_accuracy_delta_vs_vmap"] = v["accuracy"] - ref["accuracy"]
            v["paired_harms_delta_vs_vmap"] = v["harms"] - ref["harms"]
            v["paired_output_delta_vs_vmap"] = v["mean_output_tokens"] - ref["mean_output_tokens"]
        output.extend(result)
    summaries = {}
    for dataset in sorted({r["dataset"] for r in output}):
        vals = [r for r in output if r["dataset"] == dataset]
        summaries[dataset] = {key: {"mean": float(np.mean([r[key] for r in vals])),
                                              "seed_2.5_97.5_percentiles": np.quantile([r[key] for r in vals], [.025, .975]).tolist()}
                              for key in ["accuracy", "harms", "gains", "mean_output_tokens", "mean_probe_input_tokens", "exit_count",
                                          "paired_accuracy_delta_vs_vmap", "paired_harms_delta_vs_vmap", "paired_output_delta_vs_vmap"]}
        summaries[dataset]["fraction_seeds_at_least_vmap_accuracy"] = float(np.mean([v["paired_accuracy_delta_vs_vmap"] >= 0 for v in vals]))
        summaries[dataset]["fraction_seeds_at_most_vmap_harms"] = float(np.mean([v["paired_harms_delta_vs_vmap"] <= 0 for v in vals]))
    return output, summaries


def main():
    start = time.perf_counter()
    cfgpath = ROOT / "configs/review3_policies.json"
    cfg = json.loads(cfgpath.read_text())
    input_paths = [cfg["development"]["path"]] + cfg["evaluation"]["paths"]
    input_hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in input_paths}
    manifest = json.loads((ROOT / cfg["development"]["manifest"]).read_text())
    dev = read(cfg["development"]["path"])
    by_id = {r["id"]: r for r in manifest["development"]}
    assert len(dev) == 66 and {r["id"] for r in dev} == set(by_id)
    for r in dev:
        r["source_group"] = by_id[r["id"]]["source_group"]
        assert r["gold"] == by_id[r["id"]]["answer"]
    assert len({r["source_group"] for r in dev}) == 40
    evaluation = sum((read(p) for p in cfg["evaluation"]["paths"]), [])
    assert len(evaluation) == 480 and len({(r["dataset"], r["id"]) for r in evaluation}) == 480
    assert len({r["source_group"] for r in evaluation}) == 480
    assert dict(Counter(r["dataset"] for r in evaluation)) == cfg["evaluation"]["datasets"]
    assert not {r["source_group"] for r in dev} & {r["source_group"] for r in evaluation}
    assert not {r["id"] for r in dev} & {r["id"] for r in evaluation}
    dev_obs, eval_obs = [observe(r) for r in dev], [observe(r) for r in evaluation]
    for r in dev + evaluation:
        assert r["full_correct"] == (r["final_answer"] == r["gold"])
        assert [c["thought_tokens"] for c in r["checkpoints"]] == sorted(c["thought_tokens"] for c in r["checkpoints"])
        assert all(c["neutral"]["input_tokens"] == 7 for c in r["checkpoints"])
        assert all(c["neutral"]["generated_tokens"] == 1 for c in r["checkpoints"])
        assert all(c["thought_tokens"] in cfg["schedule"] for c in r["checkpoints"])
        changed = {**r, "gold": "POISON", "full_correct": not r["full_correct"], "source_group": "POISON"}
        assert observe(changed) == observe(r)
    full = {"name": "full", "mode": "full"}
    vmap = {"name": "vmap_margin075", "mode": "confidence", "family": "margin", "threshold": .75}
    policies = [full, vmap, {**vmap, "name": "t0_margin075", "schedule": [0]}]
    policies += [{"name": f"fixed{b}", "mode": "fixed", "budget": b} for b in cfg["fixed_budgets"]]
    policies += [{"name": f"{f}_{t:g}", "mode": "confidence", "family": f, "threshold": t}
                 for f in cfg["families"] for t in cfg["thresholds"]]
    dev_table, eval_table, selected = [], [], {}
    for p in policies:
        predictions = [replay(o, p) for o in dev_obs]
        dev_table.extend(tables(dev, predictions, p, "development"))
    for family in cfg["families"]:
        eligible = [v for v in dev_table if v["dataset"] == "pooled" and v["policy"].get("family") == family
                    and v["policy"]["name"] not in {"vmap_margin075", "t0_margin075"} and v["harms"] == 0]
        best = min(eligible, key=lambda v: (v["mean_output_tokens"], v["mean_probe_input_tokens"], -v["policy"]["threshold"])) if eligible else None
        selected[family] = best if best else {"policy": full, "reason": "no_zero_harm_threshold"}
    # Selection is written before evaluation metrics are computed.
    save("policy_selection.json", {"config_sha256": hashlib.sha256(cfgpath.read_bytes()).hexdigest(),
                                   "selection_data": "development only", "selected": selected})
    oracles = {"development": oracle(dev), "evaluation_posthoc": oracle(evaluation)}
    save("policy_oracle.json", oracles)
    learned, models = learn(dev, dev_obs, cfg["learner"], oracles["development"])
    save("policy_learned_gate.json", learned)
    predictions_by_name = {}
    for p in policies:
        preds = [replay(o, p) for o in eval_obs]
        predictions_by_name[p["name"]] = preds
        eval_table.extend(tables(evaluation, preds, p, "evaluation_posthoc"))
        # Exact agreement with prior implementation, including t0 and invalid readout charging.
        prior = {"name": p["name"], "gate": "none", "mode": p["mode"]}
        if p["mode"] == "fixed":
            prior["budget"] = p["budget"]
        elif p["mode"] == "confidence":
            prior.update(threshold=p["threshold"], score=p["family"])
            if "schedule" in p:
                prior["allowed_checkpoints"] = p["schedule"]
        for r, pred in zip(evaluation, preds):
            old = replay_dense(r, prior)
            assert (old["answer"], old["tokens"], old["probe_input_tokens"], old["probe_calls"]) == (
                pred["answer"], pred["output"], pred["probe_input"], pred["probe_calls"])
    for target, model in models.items():
        p = learned[target]["selected"]["policy"]
        probabilities = []
        for o in eval_obs:
            fs = features(o)
            ts = list(fs)
            values = model.predict_proba(np.asarray([fs[t] for t in ts]))[:, 1] if ts else []
            probabilities.append(dict(zip(ts, values)))
        preds = [replay(o, p, learned_scores=s) for o, s in zip(eval_obs, probabilities)]
        predictions_by_name[p["name"]] = preds
        eval_table.extend(tables(evaluation, preds, p, "evaluation_posthoc"))
        learned[target]["coefficients_standardized"] = model[-1].coef_[0].tolist()
        learned[target]["intercept"] = float(model[-1].intercept_[0])
        learned[target]["scaler_mean"] = model[0].mean_.tolist()
        learned[target]["scaler_scale"] = model[0].scale_.tolist()
    save("policy_learned_gate.json", learned)
    reference = [replay(o, vmap) for o in eval_obs]
    null, null_summary = shuffled_null(evaluation, eval_obs, reference, cfg["null"]["seeds"])
    save("policy_null_seeds.json", {"design": cfg["null"], "table": null, "summary": null_summary,
                                   "note": "Seed percentiles measure randomization variability, not population confidence intervals; all source IDs and labels paired throughout."})
    table = dev_table + eval_table
    save("policy_curves.json", {"status": cfg["status"], "table": table})
    fields = ["split", "dataset", "policy_name", "mode", "family", "threshold", "n", "correct", "accuracy",
              "harms", "gains", "delta_vs_full", "mean_output_tokens", "mean_probe_input_tokens", "mean_probe_calls", "exit_count", "mcnemar_exact_p"]
    with (OUT / "policy_curves.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for v in table:
            p = v["policy"]
            writer.writerow({k: p.get("name") if k == "policy_name" else p.get(k) if k in {"mode", "family", "threshold"} else v.get(k) for k in fields})
    anchors = {"full", "vmap_margin075", "t0_margin075"} | {f"fixed{b}" for b in cfg["fixed_budgets"]}
    anchors |= {v["policy"]["name"] for v in selected.values()}
    anchors |= {v["selected"]["policy"]["name"] for v in learned.values() if v.get("status") == "trained"}
    compact = [v for v in eval_table if v["policy"]["name"] in anchors]
    with (OUT / "policy_paired_predictions.jsonl").open("w") as f:
        for i, r in enumerate(evaluation):
            f.write(json.dumps({"id": r["id"], "source_group": r["source_group"], "dataset": r["dataset"],
                                "gold": r["gold"], "full_answer": r["final_answer"],
                                "predictions": {name: predictions_by_name[name][i] for name in sorted(anchors)}}) + "\n")
    save("policy_comparison.json", {"status": cfg["status"], "selected": selected, "table": compact,
                                   "null_summary": null_summary, "oracle": oracles,
                                   "limitations": ["Development has 66 questions, 40 source groups, only 5 t0-wrong/final-correct questions; no new evaluation cohort.",
                                                   "All new evaluation curves are post-hoc descriptive, no target-best operating point selected.",
                                                   "Token replay is not latency/FLOPs. Null cohort exit matching is not an inference policy.",
                                                   "Learner selection uses pooled group-OOF predictions, not nested validation; rare continuation positives prevent strong success claims."]})
    with (OUT / "policy_main.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for v in compact:
            p = v["policy"]
            writer.writerow({k: p.get("name") if k == "policy_name" else p.get(k) if k in {"mode", "family", "threshold"} else v.get(k) for k in fields})
    transfer = {"frozen_from": "MMVU development 66 questions / 40 source groups only",
                "status": cfg["status"], "no_refit_or_target_threshold_tuning": True,
                "grid": {"regular_step": .025, "regular_range_inclusive": [0, 1], "additional_thresholds": [.97, .99, .995, .999],
                         "note": "This review3 grid differs from the older .01 grid supplement."},
                "schedule": cfg["schedule"], "validity": "Unrestricted vocabulary argmax must be an available option token",
                "frozen_comparison_policies": {p["name"]: p for p in policies if p["name"] in anchors},
                "dev_selected_family_policy_names": {family: v["policy"]["name"] for family, v in selected.items()},
                "round2_replay_policy_configs": {}, "learned_gates": {}}
    for name, p in transfer["frozen_comparison_policies"].items():
        q = {"name": name, "gate": "none", "mode": p["mode"]}
        if p["mode"] == "fixed":
            q["budget"] = p["budget"]
        if p["mode"] == "confidence":
            q.update(threshold=p["threshold"], score=p["family"])
        if "schedule" in p:
            q["allowed_checkpoints"] = p["schedule"]
        transfer["round2_replay_policy_configs"][name] = q
    for target, model in models.items():
        value = learned[target]
        transfer["learned_gates"][target] = {
            "policy": value["selected"]["policy"], "feature_order": cfg["learner"]["features"],
            "features_definition": "margin; -sum(q*log(q))/log(number_options); option_mass; margin minus previous scheduled probe margin (0 before first); thought_tokens/512. Previous includes invalid probes, as they were executed.",
            "probability_formula": "sigmoid(dot((features-scaler_mean)/scaler_scale,coefficients_standardized)+intercept)",
            **{key: value[key] for key in ["scaler_mean", "scaler_scale", "coefficients_standardized", "intercept"]},
            "training_questions": value["training_question_ids"],
            "note": "Final fit on all 66 development questions after threshold selection from source-LOO out-of-fold predictions. All preprocessing fold-local during LOO. No claim of population safety or unbiased nested validation."}
    save("policy_frozen_for_transfer.json", transfer)
    for value in transfer["learned_gates"].values():
        policy = value["policy"]
        for i, obs in enumerate(eval_obs):
            fs = features(obs)
            probs = {}
            for t, x in fs.items():
                z = np.dot((np.asarray(x)-value["scaler_mean"])/value["scaler_scale"], value["coefficients_standardized"]) + value["intercept"]
                probs[t] = float(1/(1+np.exp(-np.clip(z, -700, 700))))
            assert replay(obs, policy, learned_scores=probs) == predictions_by_name[policy["name"]][i]
    audit = {"passed": True, "development_questions": len(dev), "development_sources": 40,
             "evaluation_questions_and_sources": 480, "source_disjoint": True,
             "policy_observation_has_no_labels_or_correctness": True,
             "gold_poisoning_observation_invariance_asserted_all_rows": True,
             "replay_dense_equality_asserted_all_480_rows_all_standard_policies": len(policies),
             "all_probe_suffix_inputs_seven_readout_outputs_one": True,
             "learners_train_only_development_and_group_disjoint_folds": True,
             "frozen_learned_coefficients_roundtrip_equal_all_480_predictions": True,
             "input_sha256": input_hashes, "config_sha256": hashlib.sha256(cfgpath.read_bytes()).hexdigest(),
             "elapsed_seconds": time.perf_counter()-start,
             "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_review3_policies.py"}
    assert input_hashes == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in input_paths}
    save("policy_audit.json", audit)
    for v in compact:
        if v["dataset"] == "pooled":
            print(v["policy"]["name"], f"acc={v['accuracy']:.5f}", f"H/G={v['harms']}/{v['gains']}",
                  f"out={v['mean_output_tokens']:.3f}", f"probein={v['mean_probe_input_tokens']:.3f}", f"exit={v['exit_count']}")
    print("AUDIT", json.dumps(audit))


def assignment_view(rows):
    """Complete allowed input to matching. Deliberately excludes all scores/labels/costs."""
    return [{"id": r["id"], "source_group": r["source_group"], "dataset": r["dataset"],
             "valid_available_checkpoint_stages": sorted(c["thought_tokens"] for c in r["checkpoints"] if c["neutral"]["valid"])}
            for r in rows]


def stage_histograms(views, assigned):
    output = {}
    for dataset in sorted({v["dataset"] for v in views}):
        output[dataset] = dict(sorted(Counter("full" if assigned[i] is None else str(assigned[i])
                                            for i, v in enumerate(views) if v["dataset"] == dataset).items()))
    return output


def assign_histogram(views, desired_histograms, seed):
    """No confidence, gold, predictions, or output costs are accepted as inputs."""
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(seed)
    assigned = [None] * len(views)
    for dataset in sorted(desired_histograms):
        indexes = sorted((i for i, v in enumerate(views) if v["dataset"] == dataset),
                         key=lambda i: (views[i]["source_group"], views[i]["id"]))
        slots = []
        for stage, count in sorted(desired_histograms[dataset].items(), key=lambda kv: 100000 if kv[0] == "full" else int(kv[0])):
            slots.extend([None if stage == "full" else int(stage)] * count)
        assert len(slots) == len(indexes)
        allowed = np.asarray([[t is None or t in views[i]["valid_available_checkpoint_stages"] for t in slots] for i in indexes])
        costs = rng.random(allowed.shape)
        costs[~allowed] = 1000000.
        source_rows, stage_columns = linear_sum_assignment(costs)
        assert allowed[source_rows, stage_columns].all(), "Reference assignment makes each matching feasible"
        for row_index, col in zip(source_rows, stage_columns):
            assigned[indexes[row_index]] = slots[col]
    assert stage_histograms(views, assigned) == desired_histograms
    return assigned


def histogram_null_only():
    start = time.perf_counter()
    amend_path = ROOT / "configs/review3_policies_histogram_amendment.json"
    amend = json.loads(amend_path.read_text())
    cfgpath = ROOT / amend["original_config"]
    cfg = json.loads(cfgpath.read_text())
    protected_paths = [cfgpath] + [p for p in OUT.glob("policy*") if not p.name.startswith("policy_histogram_")]
    protected = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_paths}
    inputs = cfg["evaluation"]["paths"]
    input_hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs}
    rows = sum((read(p) for p in inputs), [])
    assert len(rows) == 480 and len({r["source_group"] for r in rows}) == 480
    assert dict(Counter(r["dataset"] for r in rows)) == cfg["evaluation"]["datasets"]
    observations = [observe(r) for r in rows]
    reference = [replay(o, amend["reference_policy"]) for o in observations]
    views = assignment_view(rows)
    reference_assignment = [p["checkpoint"] for p in reference]
    targets = stage_histograms(views, reference_assignment)
    assert all(t is None or t in v["valid_available_checkpoint_stages"] for v, t in zip(views, reference_assignment))
    # Poison every label and confidence while preserving only validity/availability/ID.
    poisoned = json.loads(json.dumps(rows))
    for r in poisoned:
        r["gold"], r["full_correct"], r["full_tokens"], r["final_answer"] = "POISON", "POISON", -1, "POISON"
        for c in r["checkpoints"]:
            for k in ["margin", "raw_confidence", "option_mass", "normalized_option_probs", "answer"]:
                c["neutral"][k] = "POISON"
    assert assignment_view(poisoned) == views
    source_order = [{"id": v["id"], "dataset": v["dataset"], "source_group": v["source_group"]} for v in views]
    reference_table = tables(rows, reference, amend["reference_policy"], "evaluation_posthoc")
    ref_metrics = {v["dataset"]: v for v in reference_table}
    all_metrics, all_assignments = [], []
    for seed in amend["seeds"]:
        assigned = assign_histogram(views, targets, seed)
        assert assign_histogram(assignment_view(poisoned), targets, seed) == assigned
        policy = {"name": "random_validity_matched_stop_histogram", "mode": "forced", "seed": seed}
        preds = [replay(o, policy, forced_checkpoint=t) for o, t in zip(observations, assigned)]
        assert stage_histograms(views, [p["checkpoint"] for p in preds]) == targets
        assert all(p["exit"] == (t is not None) for p, t in zip(preds, assigned))
        table = tables(rows, preds, policy, "evaluation_posthoc")
        for v in table:
            base = ref_metrics[v["dataset"]]
            for key in ["accuracy", "harms", "gains", "mean_output_tokens", "mean_probe_input_tokens", "mean_probe_calls"]:
                v["paired_" + key + "_delta_vs_vmap"] = v[key] - base[key]
        all_metrics.extend(table)
        all_assignments.append({"seed": seed, "stage_by_source_order": ["full" if t is None else t for t in assigned]})
    summaries = {}
    for dataset in sorted(ref_metrics):
        vals = [v for v in all_metrics if v["dataset"] == dataset]
        keys = ["accuracy", "harms", "gains", "mean_output_tokens", "mean_probe_input_tokens", "mean_probe_calls", "exit_count"]
        keys += ["paired_" + k + "_delta_vs_vmap" for k in ["accuracy", "harms", "gains", "mean_output_tokens", "mean_probe_input_tokens", "mean_probe_calls"]]
        summaries[dataset] = {key: {"mean": float(np.mean([v[key] for v in vals])),
                                  "min_max": [float(min(v[key] for v in vals)), float(max(v[key] for v in vals))],
                                  "seed_2.5_97.5_percentiles": np.quantile([v[key] for v in vals], [.025, .975]).tolist()} for key in keys}
        summaries[dataset]["fraction_seeds_at_least_vmap_accuracy"] = float(np.mean([v["accuracy"] >= ref_metrics[dataset]["accuracy"] for v in vals]))
        summaries[dataset]["fraction_seeds_at_most_vmap_harms"] = float(np.mean([v["harms"] <= ref_metrics[dataset]["harms"] for v in vals]))
    save("policy_histogram_null.json", {"amendment": amend, "target_stage_histograms": targets,
                                      "reference_table": reference_table, "table": all_metrics, "summary": summaries,
                                      "source_order": source_order, "assignments": all_assignments,
                                      "interpretation": "Exact per-dataset STOP-TIME histogram, not exactly iso-cost. Full-fallback sources and checkpoint availability differ. Random-cost feasible matching, not uniform sampling over feasible assignments. Seed intervals are null variability, not population confidence intervals."})
    assert protected == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in protected}
    assert input_hashes == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs}
    audit = {"passed": True, "elapsed_seconds": time.perf_counter()-start, "cpu_only": True,
             "n_unique_sources": 480, "seeds": len(amend["seeds"]),
             "per_dataset_all_checkpoint_and_full_counts_identical_all_seeds": True,
             "original_reference_assignment_feasibility_asserted": True,
             "all_assigned_exit_stages_valid_and_available": True,
             "assignment_inputs_only_id_source_dataset_validity_availability": True,
             "all_labels_confidence_answers_and_output_lengths_poisoned_assignment_invariance_every_seed": True,
             "original_config_and_policy_outputs_unchanged_sha256": protected,
             "raw_inputs_unchanged_sha256": input_hashes,
             "amendment_sha256": hashlib.sha256(amend_path.read_bytes()).hexdigest(),
             "command": amend["command"]}
    save("policy_histogram_null_audit.json", audit)
    print(json.dumps({"target_stage_histograms": targets, "pooled": summaries["pooled"],
                      "audit_passed": True, "elapsed_seconds": audit["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histogram-null-only", action="store_true", help="Run the post-hoc matched STOP-TIME null amendment without changing original results")
    args = parser.parse_args()
    histogram_null_only() if args.histogram_null_only else main()
