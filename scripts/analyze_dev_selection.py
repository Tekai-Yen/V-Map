"""Source-grouped leave-one-source-out policy calibration, using development only."""
import json
from collections import Counter

import numpy as np

from common import ROOT, atomic_json, read_jsonl
from round2_policy import candidate_policies, replay_dense

OUT = ROOT / "results/round2"


def main():
    config = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    source_by_id = {r["id"]: r["source_group"] for r in manifest["development"]}
    results = {}
    for profile in config["profiles"]:
        name = profile["name"]
        rows = read_jsonl(OUT / f"{name}__development.jsonl")
        if len(rows) != 66:
            continue
        rules = candidate_policies(config["checkpoints"], native=profile["model"] == "videor1",
                                   thresholds=config["confidence_thresholds"], gate_thresholds=config["gate_thresholds"])
        if any(r.get("prefix_matches_complete_initial") is False for r in rows):
            rules = [p for p in rules if p.get("gate") != "label"]
        answers, tokens, inputs = [], [], []
        for rule in rules:
            predictions = [replay_dense(r, rule) for r in rows]
            answers.append([p["answer"] == r["gold"] for r, p in zip(rows, predictions)])
            tokens.append([p["tokens"] for p in predictions])
            inputs.append([p["probe_input_tokens"] for p in predictions])
        correct = np.asarray(answers, dtype=float)
        tokens = np.asarray(tokens, dtype=float)
        inputs = np.asarray(inputs, dtype=float)
        full = np.array([r["full_correct"] for r in rows], dtype=float)
        sources = np.array([source_by_id[r["id"]] for r in rows])
        predictions = np.zeros(len(rows))
        output_tokens = np.zeros(len(rows))
        choices = Counter()
        folds = []
        conservative_predictions = np.zeros(len(rows))
        conservative_tokens = np.zeros(len(rows))
        conservative_choices = Counter()
        for source in sorted(set(sources)):
            test = sources == source
            train = ~test
            accuracy = correct[:, train].mean(axis=1)
            mean_tokens = tokens[:, train].mean(axis=1)
            mean_inputs = inputs[:, train].mean(axis=1)
            eligible = np.flatnonzero(accuracy >= full[train].mean() - config["accuracy_tolerance"])
            best = min(eligible, key=lambda k: (mean_tokens[k], mean_inputs[k], -accuracy[k]))
            predictions[test] = correct[best, test]
            output_tokens[test] = tokens[best, test]
            choices[rules[best]["name"]] += 1
            safe_eligible = [k for k in eligible if np.all(correct[k, train] >= full[train])]
            safe_best = min(safe_eligible, key=lambda k: (mean_tokens[k], mean_inputs[k], -accuracy[k]))
            conservative_predictions[test] = correct[safe_best, test]
            conservative_tokens[test] = tokens[safe_best, test]
            conservative_choices[rules[safe_best]["name"]] += 1
            folds.append({"heldout_source": source, "train_n": int(train.sum()), "test_n": int(test.sum()),
                          "selected_policy": rules[best], "train_accuracy": float(accuracy[best]),
                          "heldout_accuracy": float(correct[best, test].mean()),
                          "heldout_full_accuracy": float(full[test].mean())})
        results[name] = {"n_questions": len(rows), "n_original_sources": len(set(sources)),
                         "full_accuracy": float(full.mean()), "out_of_fold_selected_accuracy": float(predictions.mean()),
                         "out_of_fold_delta": float((predictions-full).mean()),
                         "out_of_fold_harms": int(((predictions == 0) & (full == 1)).sum()),
                         "out_of_fold_gains": int(((predictions == 1) & (full == 0)).sum()),
                         "out_of_fold_mean_decode_tokens": float(output_tokens.mean()),
                         "conservative_selector": {"rule": "No observed training-fold harms plus the same token-minimizing objective; no prospective labels used.",
                             "out_of_fold_accuracy": float(conservative_predictions.mean()),
                             "out_of_fold_harms": int(((conservative_predictions == 0) & (full == 1)).sum()),
                             "out_of_fold_gains": int(((conservative_predictions == 1) & (full == 0)).sum()),
                             "out_of_fold_mean_decode_tokens": float(conservative_tokens.mean()),
                             "selection_counts_by_heldout_source": dict(conservative_choices)},
                         "selection_counts_by_heldout_source": dict(choices), "folds": folds}
    atomic_json(OUT / "development_source_cv.json", {"profiles": results,
                "protocol": "Leave each original source out of the 66 development questions. Refit the entire predeclared per-profile token-minimizing selector on the remaining sources. Score only the held-out source.",
                "limitations": "This is an internal development calibration diagnostic, not an independent benchmark or a new fitted prospective method. It does not select a frame profile using hypothetical latency for unmeasured policies. All original frozen prospective controllers remain unchanged."})
    print("DEVELOPMENT_SOURCE_CV_UPDATED", flush=True)


if __name__ == "__main__":
    main()
