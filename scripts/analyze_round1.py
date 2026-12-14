"""Monitor progress, freeze development-selected thresholds, and generate poster figures."""
import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict

from common import ROOT, atomic_json, config, read_jsonl, replay

POLICIES = ["full", "auto", "deer", "min128", "fixed128", "repeat", "rival", "hybrid", "hybrid_rival"]


def metrics(records, policy, threshold, cfg):
    pairs = [(r, replay(r, policy, threshold, cfg["initial_threshold"])) for r in records]
    n = len(pairs)
    if not n:
        return {}
    exited = [(r, p) for r, p in pairs if p["exit"]]
    initial_remaining = [r for r, p in pairs if not ((r.get("initial") or {}).get("answer") and
                         (r.get("initial") or {}).get("confidence", -1) >= cfg["initial_threshold"])]
    qgroups = defaultdict(list)
    for r, p in pairs:
        qgroups[r["id"]].append((r, p))
    complete = [v for v in qgroups.values() if len(v) == len(cfg["permutations"])]
    instability = [len({r["label_to_original"].get(p["answer"], "INVALID") for r, p in v}) > 1
                   for v in complete]
    return {
        "policy": policy, "threshold": threshold, "n_variants": n,
        "n_questions": len(qgroups), "n_videos": len({r["video_id"] for r in records}),
        "accuracy": sum(p["answer"] == r["gold"] for r, p in pairs) / n,
        "mean_decode_tokens_including_probes": statistics.mean(p["tokens"] for _, p in pairs),
        "mean_probe_input_tokens": statistics.mean(p["extra_input_tokens"] for _, p in pairs),
        "mean_probe_calls": statistics.mean(p["probes"] for _, p in pairs),
        "exit_rate": len(exited) / n,
        "recoverable_errors_per_all": sum(p["answer"] != r["gold"] and r["full_correct"] for r, p in exited) / n,
        "recoverable_errors_per_exit": (sum(p["answer"] != r["gold"] and r["full_correct"] for r, p in exited) / len(exited)) if exited else None,
        "early_corrections_per_all": sum(p["answer"] == r["gold"] and not r["full_correct"] for r, p in exited) / n,
        "order_instability_complete_questions": statistics.mean(instability) if instability else None,
        "n_complete_order_questions": len(complete),
        "remaining_after_initial_gate": len(initial_remaining),
    }


def paired_bootstrap(records, policy, threshold, cfg, repeats=1000):
    import numpy as np
    by_video = defaultdict(lambda: [0, 0])
    for r in records:
        pred = replay(r, policy, threshold, cfg["initial_threshold"])["answer"]
        by_video[r["video_id"]][0] += int(pred == r["gold"]) - int(r["full_correct"])
        by_video[r["video_id"]][1] += 1
    a = np.array(list(by_video.values()), dtype=float)
    rng = np.random.default_rng(cfg["seed"])
    samples = rng.integers(0, len(a), size=(repeats, len(a)))
    counts = a[samples].sum(axis=1)
    delta = counts[:, 0] / counts[:, 1]
    return {"accuracy_delta_vs_full": a[:, 0].sum() / a[:, 1].sum(),
            "video_cluster_bootstrap_95ci": np.quantile(delta, [.025, .975]).tolist()}


def diagnostic(records, cfg):
    cps = [(r, p) for r in records for p in r["checkpoints"]]
    high = [(r, p) for r, p in cps if p["neutral"]["valid"] and p["neutral"]["raw_confidence"] >= .95]
    remaining = [r for r in records if not ((r.get("initial") or {}).get("answer") and
                 (r.get("initial") or {}).get("confidence", -1) >= cfg["initial_threshold"])]
    def headroom(rows):
        return {
            "n": len(rows),
            "any_earlier_correct": sum(any(p["neutral"]["valid"] and p["neutral"]["answer"] == r["gold"] for p in r["checkpoints"]) for r in rows),
            "any_earlier_correct_and_final_correct": sum(r["full_correct"] and any(p["neutral"]["valid"] and p["neutral"]["answer"] == r["gold"] for p in r["checkpoints"]) for r in rows),
            "any_earlier_wrong_and_final_correct": sum(r["full_correct"] and any(p["neutral"]["valid"] and p["neutral"]["answer"] != r["gold"] for p in r["checkpoints"]) for r in rows),
        }
    return {
        "headroom_all": headroom(records), "headroom_after_initial_gate": headroom(remaining),
        "high_confidence_checkpoints": len(high),
        "wrong_high_confidence_checkpoints": sum(p["neutral"]["answer"] != r["gold"] for r, p in high),
        "format_failures": sum(r["final_answer"] is None for r in records),
        "response_template_failures": sum(not r.get("response_template_compliant", True) for r in records),
        "truncations": sum(r["truncated"] for r in records),
        "no_checkpoints": sum(not r["checkpoints"] for r in records),
        "mean_diagnostic_wall_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in records) if records else None,
        "note": "Oracle headroom is descriptive only. Diagnostic wall time includes all three probe types at every checkpoint; it is NOT online early-exit latency.",
    }


def figures(records, table, cfg, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = ROOT / "results/figures"
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for policy in ["deer", "repeat", "rival", "hybrid", "hybrid_rival"]:
        vals = [v for v in table if v["policy"] == policy]
        axes[0].plot([v["mean_decode_tokens_including_probes"] for v in vals],
                     [v["accuracy"] * 100 for v in vals], "o-", label=policy)
    full = next(v for v in table if v["policy"] == "full")
    axes[0].scatter([full["mean_decode_tokens_including_probes"]], [full["accuracy"] * 100], marker="*", s=130, label="full")
    axes[0].set(xlabel="Decode tokens incl. probes (not total compute)", ylabel="Accuracy (%)",
                title=f"{label}: accuracy / decode length")
    axes[0].legend(fontsize=8)
    bins = [.0, .5, .8, .9, .95, .99, 1.00001]
    xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        entries = [(r, cp["neutral"]) for r in records for cp in r["checkpoints"]
                   if cp["neutral"]["valid"] and lo <= cp["neutral"]["raw_confidence"] < hi]
        if entries:
            xs.append(statistics.mean(p["raw_confidence"] for _, p in entries))
            ys.append(statistics.mean(p["answer"] == r["gold"] for r, p in entries))
            ns.append(len(entries))
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].scatter(xs, ys, s=[min(200, 20 + math.sqrt(n) * 5) for n in ns])
    axes[1].set(xlabel="Trial-answer raw token confidence", ylabel="Empirical correctness",
                title="Checkpoint reliability (correlated observations)", xlim=(0, 1.02), ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(out / f"{label}_diagnostics.png", dpi=180)
    fig.savefig(out / f"{label}_diagnostics.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for policy in ["full", "auto", "deer", "rival"]:
        ys = []
        for letter in "ABCDE":
            subset = [r for r in records if r["gold"] == letter]
            ys.append(100 * statistics.mean(replay(r, policy, cfg["reference_threshold"],
                cfg["initial_threshold"])["answer"] == r["gold"] for r in subset) if subset else float("nan"))
        ax.plot(list("ABCDE"), ys, "o-", label=policy)
    ax.set(xlabel="Position of the correct semantic option", ylabel="Accuracy (%)",
           title=f"{label}: sensitivity to option position")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{label}_option_position.png", dpi=180)
    fig.savefig(out / f"{label}_option_position.pdf")
    plt.close(fig)


def cases(records, cfg):
    manifest = json.loads((ROOT / "configs/round1_manifest.json").read_text())
    questions = {r["id"]: {k: r[k] for k in ["question", "choices", "subject", "video_path"]} for r in manifest["rows"]}
    output = defaultdict(list)
    totals = defaultdict(int)
    for r in sorted(records, key=lambda r: (r["id"], r["shift"])):
        d = replay(r, "deer", cfg["reference_threshold"], cfg["initial_threshold"])
        v = replay(r, "rival", cfg["reference_threshold"], cfg["initial_threshold"])
        categories = []
        if d["exit"] and d["answer"] != r["gold"] and r["full_correct"]:
            categories.append("recoverable_early_error")
        if d["answer"] != r["gold"] and v["answer"] == r["gold"]:
            categories.append("comparison_repairs_deer")
        if d["answer"] == r["gold"] and v["answer"] != r["gold"]:
            categories.append("comparison_harms_deer")
        if d["exit"] and d["answer"] != r["gold"] and not r["full_correct"]:
            categories.append("confident_wrong_even_after_full_reasoning")
        if d["exit"] and d["answer"] == r["gold"] and r["full_correct"]:
            categories.append("safe_early_answer")
        for category in categories:
            totals[category] += 1
            if len(output[category]) < 3:
                output[category].append({"id": r["id"], "shift": r["shift"], "gold": r["gold"],
                    "full_answer": r["final_answer"], "deer": d, "rival": v,
                    "full_text": r["text"], "question_original_order": questions[r["id"]],
                    "label_to_original": r["label_to_original"], "checkpoints": r["checkpoints"]})
    atomic_json(ROOT / "results/development_cases.json", {
        "selection": "First three by question ID and shift within each descriptive category; development only.",
        "category_counts": dict(totals), "cases": dict(output),
    })


def analyze(make_figures=False):
    cfg = config()
    manifest = json.loads((ROOT / "configs/round1_manifest.json").read_text())
    records = []
    seen = set()
    for path in sorted((ROOT / "results").glob("round1_worker*.jsonl")):
        for r in read_jsonl(path):
            key = (r["id"], r["shift"])
            if key in seen:
                raise ValueError(f"Duplicate inference result {key}")
            seen.add(key)
            records.append(r)
    dev = [r for r in records if r["split"] == "development"]
    confirmation = [r for r in records if r["split"] == "confirmation"]
    expected_dev = manifest["counts"]["development"] * len(cfg["permutations"])
    expected_confirm = manifest["counts"]["confirmation"] * len(cfg["permutations"])
    complete = len(records) == expected_dev + expected_confirm
    tables = {}
    devtable = []
    if dev:
        for policy in POLICIES:
            thresholds = [cfg["reference_threshold"]] if policy in {"full", "auto", "fixed128"} else cfg["thresholds"]
            devtable.extend(metrics(dev, policy, t, cfg) for t in thresholds)
        tables["development"] = devtable
    freeze_path = ROOT / "results/frozen_thresholds.json"
    if len(dev) == expected_dev and not freeze_path.exists():
        full_accuracy = next(v["accuracy"] for v in devtable if v["policy"] == "full")
        selected = {}
        for policy in POLICIES:
            eligible = [v for v in devtable if v["policy"] == policy and v["accuracy"] >= full_accuracy - .01]
            best = min(eligible, key=lambda v: (v["mean_decode_tokens_including_probes"], -v["accuracy"])) if eligible else None
            selected[policy] = best["threshold"] if best else None
        atomic_json(freeze_path, {
            "frozen_at": time.time(), "development_variants": expected_dev,
            "selection_rule": "Within each predeclared policy: minimize decode tokens incl. probes subject to dev accuracy >= full - 1 percentage point. This is not latency optimization.",
            "thresholds": selected, "confirmation_used_for_selection": False,
        })
    # Never inspect confirmation metrics before development settings are frozen.
    if freeze_path.exists() and confirmation:
        freeze = json.loads(freeze_path.read_text())
        ct = []
        for policy in POLICIES:
            threshold = freeze["thresholds"][policy]
            if threshold is not None:
                m = metrics(confirmation, policy, threshold, cfg)
                if complete:
                    m.update(paired_bootstrap(confirmation, policy, threshold, cfg))
                ct.append(m)
        tables["confirmation_frozen"] = ct
        tables["confirmation_reference_threshold"] = [metrics(confirmation, p, cfg["reference_threshold"], cfg) for p in POLICIES]
    summary = {
        "updated_at": time.time(), "complete": complete,
        "progress": {"development": [len(dev), expected_dev], "confirmation": [len(confirmation), expected_confirm],
                     "total": [len(records), expected_dev + expected_confirm]},
        "development_diagnostics": diagnostic(dev, cfg), "tables": tables,
        "interpretation": "First-round diagnostic evidence, not a claim of method novelty, significant accuracy improvement, or end-to-end speedup.",
        "scoring_version": "v2_last_box_task_answer; think-tag compliance reported separately; raw inference files unchanged",
    }
    if freeze_path.exists() and confirmation:
        summary["confirmation_diagnostics"] = diagnostic(confirmation, cfg)
    atomic_json(ROOT / "results/summary.json", summary)
    with (ROOT / "results/policy_metrics.csv").open("w", newline="") as f:
        entries = [{"split": split, **row} for split, rows in tables.items() for row in rows]
        if entries:
            fields = list(dict.fromkeys(k for row in entries for k in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(entries)
    if make_figures and dev:
        figures(dev, devtable, cfg, "development")
        cases(dev, cfg)
    print(json.dumps(summary["progress"]), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--figures", action="store_true")
    args = p.parse_args()
    analyze(args.figures)
