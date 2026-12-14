"""Finite CPU-only probe-schedule correction, developed on the old 660.

No Holmes records are read by development. A separately invoked evaluation is
allowed only after the exported policy is frozen. This is a late outcome-blind
freeze, not a pre-generation design or a new margin estimator.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from common import ROOT, atomic_json

OUT = ROOT / "results/review4/improvement"
BULK = Path("/tmp/tekai324_deer/review4/improvement")
CONFIG = ROOT / "configs/review4_improved_policy.json"
INPUTS = ["results/round2/videor1_f32__holdout.jsonl", "results/external/videor1_f32.jsonl",
          "results/review3/nextqa_native.jsonl"]
BASE = {"name": "fixed32", "stages": [32], "early_margin": .75}
# Three hypotheses declared before aggregate development results were read.
# .75 is the original V-MAP threshold, reused without a new grid search.
CANDIDATES = [
    {"name": "one16", "stages": [16], "early_margin": .75},
    {"name": "sparse8_32", "stages": [8, 32], "early_margin": .75},
    {"name": "sparse16_32", "stages": [16, 32], "early_margin": .75},
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def decision(prefix, policy):
    """The online API receives only called probes, with no outcome/identity.

    At an early declared stage, reuse the original .75 valid-margin gate. At
    the final stage, return any valid readout as Fixed32 does. Thus difficult
    items never keep paying repeated probes through 512 thought tokens.
    """
    allowed = policy["stages"]
    called = [c for c in prefix if c["thought_tokens"] in allowed]
    for c in called:
        p = c["neutral"]
        if p["valid"] and (c["thought_tokens"] == allowed[-1] or p["margin"] >= policy["early_margin"]):
            return p["answer"]
    return None


def replay(record, policy):
    prefix, calls, inputs = [], 0, 0
    for c in record["checkpoints"]:
        if c["thought_tokens"] not in policy["stages"]:
            continue
        calls += 1
        inputs += c["neutral"]["input_tokens"]
        prefix.append({"thought_tokens": c["thought_tokens"], "neutral":
                       {k: c["neutral"][k] for k in ["valid", "answer", "margin"]}})
        answer = decision(prefix, policy)
        if answer is not None:
            return {"answer": answer, "output": c["total_tokens"] + calls,
                    "probe_input": inputs, "probe_calls": calls, "checkpoint": c["thought_tokens"]}
    return {"answer": record["final_answer"], "output": record["full_tokens"] + calls,
            "probe_input": inputs, "probe_calls": calls, "checkpoint": None}


def metrics(rows, pred, base=None):
    correct = np.array([r["gold"] == p["answer"] for r, p in zip(rows, pred)])
    baseline = np.array([r["full_correct"] for r in rows]) if base is None else np.array(
        [r["gold"] == p["answer"] for r, p in zip(rows, base)])
    return {"n": len(rows), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "delta_vs_reference": float(np.mean(correct.astype(int) - baseline.astype(int))),
            "harms": int(sum(baseline & ~correct)), "gains": int(sum(~baseline & correct)),
            "mean_output": float(np.mean([p["output"] for p in pred])),
            "mean_probe_input": float(np.mean([p["probe_input"] for p in pred])),
            "mean_probe_calls": float(np.mean([p["probe_calls"] for p in pred])),
            "exits": dict(Counter(str(p["checkpoint"]) for p in pred))}


def choose(rows, predictions):
    """Fixed finite selection: <=1pp loss vs Fixed32, then minimum output.

    This is an operational development allowance, never an equivalence claim.
    Fixed32 participates as the safe fallback; no thresholds or models fit.
    """
    table = [{"policy": p, **metrics(rows, predictions[p["name"]], predictions["fixed32"])}
             for p in [BASE] + CANDIDATES]
    eligible = [m for m in table if m["delta_vs_reference"] >= -.01 - 1e-12]
    return min(eligible, key=lambda m: (m["mean_output"], m["mean_probe_input"], m["policy"]["name"]))["policy"]


def develop():
    assert not CONFIG.exists(), "Never overwrite frozen design/policy"
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    BULK.mkdir(parents=True, exist_ok=True)
    design = {"created_at": time.time(), "hypotheses": CANDIDATES, "baseline": BASE,
              "source_sha256": sha(__file__), "input_sha256": {p: sha(ROOT / p) for p in INPUTS},
              "source_scope": "Old660 explicitly reused as development; no old660 confirmation claim.",
              "late_freeze": "Holmes generation completed before this new branch. No Holmes outputs/summaries read by developer before policy freeze; later evaluation is exploratory transfer, not primary confirmation.",
              "new_target_inputs_read": [], "learning": False, "threshold_search": False,
              "selection": "min output among finite candidates and Fixed32 with training accuracy >= Fixed32 minus .01; ties input/name",
              "cold_checks": ["leave_dataset_out", "source5fold"],
              "cost": "Every reached readout costs 1 output plus actual recorded suffix input; visual prefill unchanged, no extra prefill. Output tokens do not imply measured latency.",
              "novelty": "Schedule correction/simple control only; no new margin, utility, or early-exit estimator."}
    atomic_json(OUT / "design.json", design)
    rows = sum([read(ROOT / p) for p in INPUTS], [])
    assert len(rows) == len({r["id"] for r in rows}) == len({r["source_group"] for r in rows}) == 660
    policies = [BASE] + CANDIDATES
    predictions = {p["name"]: [replay(r, p) for r in rows] for p in policies}
    table = []
    for group in ["pooled"] + sorted({r["dataset"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if group == "pooled" or r["dataset"] == group]
        rr = [rows[i] for i in ids]
        for p in policies:
            table.append({"group": group, "policy": p["name"],
                          **metrics(rr, [predictions[p["name"]][i] for i in ids],
                                    [predictions["fixed32"][i] for i in ids])})
    folds_table = []
    for split in design["cold_checks"]:
        folds = [r["dataset"] if split == "leave_dataset_out" else
                 int(hashlib.sha256(r["source_group"].encode()).hexdigest(), 16) % 5 for r in rows]
        out = [None] * len(rows)
        selections = []
        for fold in sorted(set(folds)):
            train_ids = [i for i, f in enumerate(folds) if f != fold]
            test_ids = [i for i, f in enumerate(folds) if f == fold]
            chosen = choose([rows[i] for i in train_ids],
                            {p["name"]: [predictions[p["name"]][i] for i in train_ids] for p in policies})
            for i in test_ids:
                out[i] = predictions[chosen["name"]][i]
            selections.append({"heldout": fold, "policy": chosen["name"], "training_n": len(train_ids),
                               "test": metrics([rows[i] for i in test_ids], [out[i] for i in test_ids],
                                               [predictions["fixed32"][i] for i in test_ids])})
        folds_table.append({"split": split, "scope": "Development diagnostic only; cold choice excludes held-out source/dataset labels.",
                            "selections": selections, **metrics(rows, out, predictions["fixed32"])})
    audit = Counter()
    from round2_policy import replay_dense
    for r in rows:
        standard = replay_dense(r, {"mode": "fixed", "gate": "none", "budget": 32})
        current = replay(r, BASE)
        assert (current["answer"], current["output"], current["probe_input"], current["probe_calls"]) == (
            standard["answer"], standard["tokens"], standard["probe_input_tokens"], standard["probe_calls"])
        audit["fixed32_exact_replay"] += 1
        for p in policies:
            changed = {**r, "gold": "POISON", "full_correct": "POISON", "id": "POISON",
                       "source_group": "POISON", "dataset": "POISON", "subject": "POISON", "text": "POISON"}
            assert replay(changed, p) == replay(r, p)
            prefix = [{"thought_tokens": c["thought_tokens"], "neutral": {k: c["neutral"][k]
                       for k in ["valid", "answer", "margin"]}} for c in r["checkpoints"] if c["thought_tokens"] <= p["stages"][-1]]
            d = decision(prefix, p)
            assert decision(prefix + [{"thought_tokens": 512, "neutral": {"answer": "POISON", "valid": True, "margin": 100}}], p) == d
            assert decision(prefix, p) == decision([*prefix], p)
            audit["label_identity_future_poison"] += 1
            assert current["probe_calls"] <= 1
            assert predictions[p["name"]][rows.index(r)]["probe_calls"] <= len(p["stages"])
            audit["probe_call_bound"] += 1
    chosen = choose(rows, predictions)
    cfg = {"design": design, "selected": chosen, "frozen_at": time.time(), "training_n": 660,
           "policy_api": "review4_improved_policy.decision(prefix, policy)",
           "replay_api": "review4_improved_policy.replay(record, policy)",
           "closed_rule": "No retuning after export. Evaluate frozen export only; require new unseen confirmation and actual online latency before replacing method.",
           "all_hypotheses_preserved": True}
    atomic_json(CONFIG, cfg)
    summary = {"development_only": True, "target_outcomes_read": False, "selected": chosen,
               "config_sha256": sha(CONFIG), "table": table, "cold_checks": folds_table,
               "audit": dict(audit), "cpu_seconds": time.perf_counter() - start,
               "actual_latency_measured": False}
    atomic_json(OUT / "development_diagnostics.json", summary)
    with (BULK / "development_predictions.jsonl").open("w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "dataset": r["dataset"], "source_group": r["source_group"],
                                "gold": r["gold"], "predictions": {p["name"]: predictions[p["name"]][i] for p in policies}}) + "\n")
    print(json.dumps({k: summary[k] for k in ["selected", "config_sha256", "cold_checks", "audit", "cpu_seconds"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--develop", action="store_true")
    args = parser.parse_args()
    develop() if args.develop else parser.error("Choose --develop")
