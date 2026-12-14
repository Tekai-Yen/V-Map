"""Paired uncertainty and candidate-history controls; no policy or threshold fitting."""
import json

import numpy as np

from common import ROOT, atomic_json, read_jsonl

OUT = ROOT / "results/round2"


def main():
    result = {"profiles": {}, "interpretation": [
        "Same-candidate versus rival-candidate changes one label token in an otherwise identical forced history; video, question, and subsequent readout format stay fixed.",
        "Initial versus post-history probes also change the readout context/format. Do not attribute that entire difference solely to the prior answer.",
        "All probes contain zero generated thought tokens. Candidate values come from model predictions, not gold labels.",
        "Conditional answer-token probability is not a calibrated probability of correctness. These controls diagnose sensitivity, not absence of visual grounding."]}
    for name in ["auto_f8", "auto_f32"]:
        rows = read_jsonl(OUT / f"probability_components__{name}.jsonl")
        if not rows:
            continue
        strata = {}
        for stratum in ["all", "initial_correct", "initial_wrong"]:
            subset = [r for r in rows if stratum == "all" or (r["probes"]["initial"]["answer"] == r["gold"]) == (stratum == "initial_correct")]
            if not subset:
                continue
            probabilities, raw, labels, mass = {}, {}, {}, {}
            for condition in ["initial", "same_candidate", "deferred", "rival_candidate"]:
                indexes = [ord(r["probes"]["initial"]["answer"]) - ord("A") for r in subset]
                probes = [r["probes"][condition] for r in subset]
                probabilities[condition] = np.array([p["normalized_option_probs"][i] for p,i in zip(probes,indexes)])
                raw[condition] = np.array([p["option_probs"][i] for p,i in zip(probes,indexes)])
                labels[condition] = [p["answer"] for p in probes]
                mass[condition] = np.array([p["option_mass"] for p in probes])
            rng = np.random.default_rng(20261212)
            indexes = rng.integers(0, len(subset), size=(4000,len(subset)))
            pairs = []
            for reference in ["initial", "deferred", "rival_candidate"]:
                difference = probabilities["same_candidate"] - probabilities[reference]
                pairs.append({"candidate_condition": "same_candidate", "reference_condition": reference,
                              "conditional_initial_candidate_probability_delta": float(difference.mean()),
                              "paired_source_bootstrap_95ci": np.quantile(difference[indexes].mean(axis=1), [.025,.975]).tolist(),
                              "argmax_answer_disagreements": sum(a != b for a,b in zip(labels["same_candidate"], labels[reference]))})
            strata[stratum] = {"n": len(subset), "conditions": {condition: {
                "mean_probability_of_initial_candidate": float(probabilities[condition].mean()),
                "mean_probability_source_bootstrap_95ci": np.quantile(probabilities[condition][indexes].mean(axis=1), [.025,.975]).tolist(),
                "mean_raw_probability_of_initial_candidate": float(raw[condition].mean()),
                "mean_option_mass": float(mass[condition].mean()),
                "raw_initial_candidate_probability_at_least_099": int((raw[condition] >= .99).sum()),
                "conditional_initial_candidate_probability_at_least_099": int((probabilities[condition] >= .99).sum())}
                for condition in probabilities}, "paired_comparisons": pairs}
        original = {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")}
        mismatches = [r["id"] for r in rows if r["probes"]["initial"]["answer"] != original[r["id"]]["prefix_answer"]["answer"]]
        result["profiles"][name] = {"n": len(rows), "expected": 300, "strata": strata,
            "initial_short_branch_vs_original_sequential_readout_mismatches": mismatches,
            "fidelity_note": "Mechanism strata use the branch's own initial choice. Different BF16 forward shapes can change a near-tied label; the sequential initial-routing experiment uses original trajectories and has separate actual-online checks."}
    atomic_json(OUT / "probability_components_analysis.json", result)


if __name__ == "__main__":
    main()
