"""Candidate-history intervention with a development pilot and an explicit stop rule."""
import argparse
import fcntl
import json
import os
import time

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import candidate_policies
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from analyze_round2 import evaluate

OUT = ROOT / "results/round2"


def condition_prefix(row, reference, condition):
    if condition == "deferred_initial":
        return "\\boxed{Let's analyze the problem step by step.}"
    answer = (reference.get("initial") or {}).get("answer")
    if not answer:
        return None
    if condition == "alternative_initial":
        letters = sorted(row["choices"])
        answer = letters[(letters.index(answer) + 1) % len(letters)]
    return "\\boxed{" + answer + "}"


def collect_condition(runner, cfg, rows, refs, condition, stage, deadline, status_name):
    lock_path = "/tmp/tekai324_deer/round2/anchor_" + stage + "_" + condition + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = OUT / f"anchor_{condition}__{stage}.jsonl"
        repair_incomplete_tail(path)
        done = {r["id"] for r in read_jsonl(path)}
        for row in rows:
            if row["id"] in done:
                continue
            prefix = condition_prefix(row, refs[row["id"]], condition)
            if prefix is None:
                continue
            if time.time() > deadline:
                raise RuntimeError("Anchor study reached finite runtime budget")
            runner.cfg = {**cfg, "prefill_prefix_text": prefix}
            record = runner.collect(permute(row, 0))
            record.update(condition=condition, original_initial_answer=(refs[row["id"]].get("initial") or {}).get("answer"),
                          original_full_answer=refs[row["id"]]["final_answer"], intervention_prefix=prefix,
                          physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
            assert not record.get("initial") or record["initial"]["confidence"] == -1
            with path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done.add(row["id"])
            atomic_json(OUT / status_name, {"stage": stage, "condition": condition,
                        "completed": len(done), "expected_at_most": len(rows), "updated_at": time.time()})
            print(f"ANCHOR {stage} {condition} {len(done)}/{len(rows)} {row['id']} answer={record['final_answer']}", flush=True)


def summarize(protocol, manifest, frozen):
    result = {"experiment": protocol["purpose"], "development_decision": frozen, "stages": {}}
    full = {"name": "full", "gate": "none", "mode": "full"}
    for stage in ["development", "holdout"]:
        refs = {r["id"]: r for r in read_jsonl(OUT / f"auto_f32__{stage}.jsonl")}
        traces = {c: read_jsonl(OUT / f"anchor_{c}__{stage}.jsonl") for c in protocol["conditions"]}
        if not any(traces.values()):
            continue
        datasets = ["mmvu"] if stage == "development" else ["mmvu", "tempcompass", "pooled"]
        result["stages"][stage] = {}
        for dataset in datasets:
            table = []
            maps = {c: {r["id"]: r for r in rows if dataset == "pooled" or r["dataset"] == dataset} for c, rows in traces.items()}
            for condition, mapping in maps.items():
                rows = list(mapping.values())
                if not rows:
                    continue
                score = evaluate(rows, full, uncertainty=stage == "holdout")
                score.update(condition=condition,
                             original_full_accuracy_on_same_questions=sum(refs[r["id"]]["full_correct"] for r in rows) / len(rows),
                             full_answer_changes_vs_original=sum(r["final_answer"] != refs[r["id"]]["final_answer"] for r in rows),
                             harms_vs_original_full=sum(refs[r["id"]]["full_correct"] and not r["full_correct"] for r in rows),
                             gains_vs_original_full=sum(not refs[r["id"]]["full_correct"] and r["full_correct"] for r in rows),
                             initial_label_forced=True if condition != "deferred_initial" else False)
                table.append(score)
                if condition == "deferred_initial":
                    selected = evaluate(rows, frozen["deferred_policy"], uncertainty=stage == "holdout")
                    selected["condition"] = "deferred_selected_on_full_diagnostic_subset"
                    table.append(selected)
            a, b = maps["canonical_initial"], maps["alternative_initial"]
            shared = sorted(set(a) & set(b))
            result["stages"][stage][dataset] = {"table": table, "canonical_alternative_n": len(shared),
                "canonical_alternative_full_answer_disagreements": sum(a[k]["final_answer"] != b[k]["final_answer"] for k in shared),
                "canonical_alternative_zero_thought_disagreements": sum(
                    next((p["neutral"]["answer"] for p in a[k]["checkpoints"] if p["thought_tokens"] == 0), None) !=
                    next((p["neutral"]["answer"] for p in b[k]["checkpoints"] if p["thought_tokens"] == 0), None) for k in shared)}
    atomic_json(OUT / "anchor_summary.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deferred-holdout-only", "--deferred-policy-only", dest="deferred_policy_only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "configs/anchor_intervention.json").read_text())
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    cfg = runtime_config(c2, next(p for p in c2["profiles"] if p["name"] == protocol["model_profile"]))
    deadline = time.time() + protocol["max_hours"] * 3600
    runner = DenseRunner(cfg)
    if args.deferred_policy_only:
        frozen = json.loads((OUT / "frozen_anchor_decision.json").read_text())
        assert frozen["expand"]
        from time_deferred_policy import run_if_eligible
        run_if_eligible(runner)
        atomic_json(OUT / "anchor_deferred_status.json", {"stage": "complete", "updated_at": time.time()})
        from round2_report import build
        build()
        return
    frozen = None
    for stage in ["development", "holdout"]:
        if stage == "holdout" and not frozen["expand"]:
            break
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        refs = {r["id"]: r for r in read_jsonl(OUT / f"auto_f32__{stage}.jsonl")}
        for condition in protocol["conditions"]:
            condition_rows = rows
            if stage == "holdout" and condition == "deferred_initial" and protocol.get("deferred_full_holdout_subset"):
                subset = protocol["deferred_full_holdout_subset"]
                condition_rows = manifest["mmvu_holdout"][:subset["mmvu"]] + manifest["tempcompass_holdout"][:subset["tempcompass"]]
            collect_condition(runner, cfg, condition_rows, refs, condition, stage, deadline, "anchor_status.json")
        if stage == "development":
            maps = {c: {r["id"]: r for r in read_jsonl(OUT / f"anchor_{c}__development.jsonl")} for c in protocol["conditions"]}
            keys = sorted(set(maps["canonical_initial"]) & set(maps["alternative_initial"]))
            disagreement = sum(maps["canonical_initial"][k]["final_answer"] != maps["alternative_initial"][k]["final_answer"] for k in keys) / len(keys) if keys else 0.
            deferred = list(maps["deferred_initial"].values())
            full = {"name": "full", "gate": "none", "mode": "full"}
            baseline = evaluate(deferred, full)
            original_accuracy = sum(refs[r["id"]]["full_correct"] for r in deferred) / len(deferred)
            policies = [p for p in candidate_policies(c2["checkpoints"], native=True, thresholds=c2["confidence_thresholds"]) if p["gate"] == "none"]
            metrics = [evaluate(deferred, p) for p in policies]
            eligible = [m for m in metrics if m["accuracy"] >= baseline["accuracy"] - c2["accuracy_tolerance"]]
            best = min(eligible, key=lambda m: (m["mean_decode_tokens"], m["mean_probe_input_tokens"], -m["accuracy"]))
            proposed = {"frozen_at": time.time(), "expand": disagreement >= .1 or baseline["accuracy"] >= original_accuracy + .01,
                        "canonical_alternative_disagreement": disagreement, "deferred_full_accuracy": baseline["accuracy"],
                        "original_full_accuracy": original_accuracy, "deferred_policy": best["policy"],
                        "deferred_development_metrics": best, "uses_intervention_holdout": False}
            frozen_path = OUT / "frozen_anchor_decision.json"
            if not frozen_path.exists():
                atomic_json(frozen_path, proposed)
            frozen = json.loads(frozen_path.read_text())
            summarize(protocol, manifest, frozen)
    summarize(protocol, manifest, frozen)
    atomic_json(OUT / "anchor_status.json", {"stage": "complete" if frozen["expand"] else "closed_after_development_pilot",
                "updated_at": time.time(), "expanded": frozen["expand"]})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
