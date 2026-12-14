"""Freeze stopping policies from development only, then summarize new holdouts."""
import json
import math
import statistics
import time
from collections import Counter

import numpy as np
from common import ROOT, atomic_json, read_jsonl
from round2_policy import candidate_policies, replay_dense

OUT = ROOT / "results/round2"


def evaluate(rows, policy, uncertainty=False):
    pairs = [(r, replay_dense(r, policy)) for r in rows]
    n = len(pairs)
    if not n:
        return {}
    correct = np.array([p["answer"] == r["gold"] for r, p in pairs], dtype=float)
    full = np.array([r["full_correct"] for r, p in pairs], dtype=float)
    harms = int(np.sum((full == 1) & (correct == 0)))
    gains = int(np.sum((full == 0) & (correct == 1)))
    completed_full = np.array([r["final_answer"] is not None and not r["truncated"] for r, _ in pairs])
    value = {"policy": policy, "n": n, "accuracy": float(correct.mean()),
             "mean_decode_tokens": statistics.mean(p["tokens"] for _, p in pairs),
             "mean_probe_input_tokens": statistics.mean(p["probe_input_tokens"] for _, p in pairs),
             "mean_probe_calls": statistics.mean(p["probe_calls"] for _, p in pairs),
             "estimated_mean_seconds": statistics.mean(p["estimated_seconds"] for _, p in pairs),
             "harms_vs_full": harms, "gains_vs_full": gains,
             "accuracy_delta_vs_full": float((correct - full).mean()),
             "completed_full_n": int(completed_full.sum()),
             "accuracy_delta_on_completed_full": float((correct - full)[completed_full].mean()) if completed_full.any() else None,
             "exit_stages": dict(Counter(p["stage"] for _, p in pairs))}
    if uncertainty:
        # One question per new holdout video. Bootstrap units are independent videos.
        rng = np.random.default_rng(20261212)
        indexes = rng.integers(0, n, size=(3000, n))
        delta = (correct - full)[indexes].mean(axis=1)
        value["paired_bootstrap_delta_95ci"] = np.quantile(delta, [.025, .975]).tolist()
        value["zero_harm_one_sided_95_upper"] = float(1 - .05 ** (1 / n)) if harms == 0 else None
        discordant = harms + gains
        value["mcnemar_exact_two_sided_p"] = min(1., 2*sum(math.comb(discordant,k) for k in range(min(harms,gains)+1))/2**discordant) if discordant else 1.
        # Simultaneous marginal Clopper-Pearson bounds via four Bonferroni tails.
        # This conservative interval remains meaningful with rare discordances,
        # where percentile bootstrap intervals can be overoptimistic.
        from scipy.stats import beta
        def bounds(count):
            return (float(beta.ppf(.05/4,count,n-count+1)) if count else 0.,
                    float(beta.ppf(1-.05/4,count+1,n-count)) if count < n else 1.)
        gain_lo, gain_hi = bounds(gains)
        harm_lo, harm_hi = bounds(harms)
        value["paired_accuracy_delta_conservative_95ci"] = [gain_lo-harm_hi, gain_hi-harm_lo]
        value["uncertainty_note"] = "Zero bootstrap intervals do not prove zero risk. With few discordant pairs, percentile bootstrap can also exclude zero despite a nonsignificant exact paired test; inspect exact p and conservative simultaneous gain/harm bounds."
    return value


def analyze(make_figures=False):
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    ndev = len(manifest["development"])
    progress, development = {}, {}
    all_dev_complete = True
    for profile in c2["profiles"]:
        name = profile["name"]
        rows = read_jsonl(OUT / f"{name}__development.jsonl")
        progress[name] = {"development": [len(rows), ndev]}
        all_dev_complete &= len(rows) == ndev
        if not rows:
            continue
        policies = candidate_policies(c2["checkpoints"], native=profile["model"] == "videor1", thresholds=c2["confidence_thresholds"], gate_thresholds=c2["gate_thresholds"])
        mismatch = sum(r.get("prefix_matches_complete_initial") is False for r in rows)
        if mismatch:
            policies = [p for p in policies if p.get("gate") != "label"]
        results = [evaluate(rows, p) for p in policies]
        development[name] = {"results": results, "prefix_mismatches": mismatch,
                             "prefix_observed": sum(r.get("prefix_answer") is not None for r in rows),
                             "format_failures": sum(r["final_answer"] is None for r in rows),
                             "truncations": sum(r["truncated"] for r in rows)}
    freeze_path = OUT / "frozen_selection.json"
    if all_dev_complete and not freeze_path.exists():
        selected = {}
        for name, dev in development.items():
            base = next(r for r in dev["results"] if r["policy"]["name"] == "full")
            eligible = [r for r in dev["results"] if r["accuracy"] >= base["accuracy"] - c2["accuracy_tolerance"]]
            best = min(eligible, key=lambda r: (r["mean_decode_tokens"], r["mean_probe_input_tokens"], -r["accuracy"]))
            selected[name] = {"policy": best["policy"], "development_metrics": best,
                              "full_development_accuracy": base["accuracy"]}
        atomic_json(freeze_path, {"frozen_at": time.time(), "selection": selected,
                    "selection_uses_prospective_holdout": False, "rule": c2["policy_selection"]})
    safe_path = OUT / "frozen_safe_selection.json"
    joint_path = OUT / "frozen_joint_selection.json"
    if all_dev_complete and not joint_path.exists():
        assert not (OUT / "deployment_choice.json").exists(), "Joint search must be frozen before prospective tables open"
        joint = {}
        for name, dev in development.items():
            full = next(r for r in dev["results"] if r["policy"]["name"] == "full")
            eligible = [r for r in dev["results"] if r["accuracy"] >= full["accuracy"] - c2["accuracy_tolerance"]]
            best = min(eligible, key=lambda r: (r["mean_decode_tokens"], r["mean_probe_input_tokens"], -r["accuracy"]))
            joint[name] = {"policy": best["policy"], "development_metrics": best, "full_development_accuracy": full["accuracy"]}
        atomic_json(joint_path, {"frozen_at": time.time(), "selection": joint,
                    "uses_prospective_outcomes": False, "amendment": c2["joint_search_amendment"]})
    if all_dev_complete and not safe_path.exists():
        safe = {}
        for name, dev in development.items():
            full = next(r for r in dev["results"] if r["policy"]["name"] == "full")
            eligible = [r for r in dev["results"] if r["harms_vs_full"] == 0 and r["accuracy"] >= full["accuracy"] - c2["accuracy_tolerance"]]
            best = min(eligible, key=lambda r: (r["mean_decode_tokens"], r["mean_probe_input_tokens"], -r["accuracy"]))
            safe[name] = {"policy": best["policy"], "development_metrics": best}
        atomic_json(safe_path, {"frozen_at": time.time(), "selection": safe,
                    "uses_prospective_outcomes": False, "rule": "Secondary operating point: no observed development harms vs full; not a population safety guarantee."})
    holdouts = {}
    if freeze_path.exists():
        frozen = json.loads((joint_path if joint_path.exists() else freeze_path).read_text())
        for profile in c2["profiles"]:
            name = profile["name"]
            rows = read_jsonl(OUT / f"{name}__holdout.jsonl")
            progress[name]["holdout"] = [len(rows), len(manifest["mmvu_holdout"]) + len(manifest["tempcompass_holdout"])]
            if not rows or not (OUT / "deployment_choice.json").exists():
                continue
            selected = frozen["selection"][name]["policy"]
            all_policies = candidate_policies(c2["checkpoints"], native=profile["model"] == "videor1", thresholds=c2["confidence_thresholds"], gate_thresholds=c2["gate_thresholds"])
            # Prespecified controls plus a single dev-selected policy. Other rules
            # are not selected after inspecting new holdout accuracy.
            names = {"full", "auto", "prefix_auto", "hybrid64", "prefix_hybrid64",
                     "none_fixed0", "none_fixed64", "box_fixed0", "box_fixed8", "box_fixed16", "box_fixed32", "box_fixed64",
                     "deer64_raw095", "deer_dense_raw095", "deer64_normalized095"}
            controls = [p for p in all_policies if p["name"] in names]
            if selected["name"] not in {p["name"] for p in controls}:
                controls.append(selected)
            original = json.loads(freeze_path.read_text())["selection"][name]["policy"]
            if original["name"] not in {p["name"] for p in controls}:
                controls.append(original)
            if safe_path.exists():
                safe = json.loads(safe_path.read_text())["selection"][name]["policy"]
                if safe["name"] not in {p["name"] for p in controls}:
                    controls.append(safe)
            per_dataset = {}
            for dataset in ["mmvu", "tempcompass"]:
                data = [r for r in rows if r["dataset"] == dataset]
                expected = len(manifest["mmvu_holdout" if dataset == "mmvu" else "tempcompass_holdout"])
                per_dataset[dataset] = {
                    "completed": len(data), "expected": expected,
                    "table": [evaluate(data, p, uncertainty=len(data) == expected) for p in controls] if data else [],
                    "prefix_mismatches": sum(r.get("prefix_matches_complete_initial") is False for r in data),
                    "format_failures": sum(r["final_answer"] is None for r in data),
                    "truncations": sum(r["truncated"] for r in data)}
            holdouts[name] = {"selected_policy": selected, "datasets": per_dataset}
    expected_holdout = len(manifest["mmvu_holdout"]) + len(manifest["tempcompass_holdout"])
    complete = bool(holdouts) and all(progress[p["name"]].get("holdout", [0])[0] == expected_holdout for p in c2["profiles"])
    report = {"updated_at": time.time(), "complete": complete, "progress": progress,
              "development": development, "prospective_holdouts": holdouts,
              "limitation": "Development token optimization is not a proof of highest runtime efficiency. Confirm using controlled online measurements and quality tradeoffs."}
    atomic_json(OUT / "summary.json", report)
    if make_figures and holdouts:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for dataset in ["mmvu", "tempcompass"]:
            fig, ax = plt.subplots(figsize=(9, 5))
            for name, data in holdouts.items():
                table = data["datasets"][dataset]["table"]
                if not table:
                    continue
                chosen = next(r for r in table if r["policy"]["name"] == data["selected_policy"]["name"])
                ax.scatter(chosen["mean_decode_tokens"], chosen["accuracy"] * 100)
                ax.annotate(name, (chosen["mean_decode_tokens"], chosen["accuracy"] * 100), fontsize=8)
            ax.set(xlabel="Decode tokens incl. probe outputs (not total compute)", ylabel="Accuracy (%)",
                   title=f"Prospective {dataset}: dev-selected policies / visual budgets")
            fig.tight_layout()
            fig.savefig(OUT / f"{dataset}_quality_tokens.png", dpi=180)
            fig.savefig(OUT / f"{dataset}_quality_tokens.pdf")
            plt.close(fig)
    print("ROUND2_PROGRESS", json.dumps(progress), flush=True)
    return report


if __name__ == "__main__":
    analyze(make_figures=True)
