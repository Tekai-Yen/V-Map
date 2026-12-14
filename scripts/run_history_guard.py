"""Small fixed-rule pilot; close unless history sensitivity beats confidence routing."""
import json
import statistics
import time

import torch

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


@torch.inference_mode()
def inspect(runner, row, cfg):
    runner.cfg = cfg
    runner.n_options = len(row["choices"])
    inputs, meta = runner.prepare_inputs(permute(row, 0))
    cache = runner.model(**inputs, use_cache=True, logits_to_keep=1).past_key_values
    base = runner.branch(cache, "\\boxed{")
    rival = runner.branch(cache, "\\boxed{" + base["rival"] + "}<think>\n</think>\nThe answer is \\boxed{")
    deferred = runner.branch(cache, "\\boxed{Let's analyze the problem step by step.}<think>\n</think>\nThe answer is \\boxed{")
    return {"id": row["id"], "dataset": row["dataset"], "source_group": row["source_group"], "gold": row["answer"],
            "base": base, "rival": rival, "deferred": deferred, "frames": meta["frames"]}


def accept(record, family, threshold):
    if family == "always32_joint":
        return False
    if family == "always8_fast":
        return True
    base = record["base"]
    if not base["valid"] or base["raw_confidence"] < threshold:
        return False
    keys = {"confidence": [], "rival_guard": ["rival"], "deferred_guard": ["deferred"], "both_guards": ["rival", "deferred"]}[family]
    return all(record[k]["valid"] and record[k]["answer"] == base["answer"] for k in keys)


def summarize(protocol, stage, policy32):
    data = read_jsonl(OUT / f"history_guard__{stage}.jsonl")
    refs = {r["id"]: r for r in read_jsonl(OUT / f"auto_f32__{stage}.jsonl")}
    result = {}
    for dataset in (["mmvu"] if stage == "development" else ["mmvu", "tempcompass", "pooled"]):
        rows = [r for r in data if dataset == "pooled" or r["dataset"] == dataset]
        if not rows:
            continue
        table = []
        for family in protocol["families"]:
            correct, frames = [], []
            harms = gains = fallback_n = 0
            for row in rows:
                fallback = replay_dense(refs[row["id"]], policy32)
                baseline_correct = fallback["answer"] == row["gold"]
                take8 = accept(row, family, protocol["confidence_threshold"])
                answer = row["base"]["answer"] if take8 else fallback["answer"]
                ok = answer == row["gold"]
                correct.append(ok)
                frames.append(0 if family == "always32_joint" else row["frames"])
                if not take8:
                    frames[-1] += refs[row["id"]]["frames"]
                    fallback_n += 1
                harms += baseline_correct and not ok
                gains += not baseline_correct and ok
            table.append({"family": family, "n": len(rows), "accuracy": statistics.mean(correct),
                          "harms_vs_joint32": harms, "gains_vs_joint32": gains, "mean_encoded_frames": statistics.mean(frames),
                          "fallback_n": fallback_n})
        result[dataset] = table
    return result


def main():
    protocol = json.loads((ROOT / "configs/history_guard.json").read_text())
    deadline = time.time() + protocol["max_hours"] * 3600
    while time.time() < deadline:
        path = OUT / "prefix_prefill_status.json"
        if path.exists() and json.loads(path.read_text()).get("stage") == "complete":
            break
        time.sleep(30)
    else:
        raise RuntimeError("History guard timed out awaiting GPU 2")
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    cfg = runtime_config(c2, next(p for p in c2["profiles"] if p["name"] == "auto_f8"))
    policy32 = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]["auto_f32"]["policy"]
    runner = DenseRunner(cfg)
    decision = None
    summaries = {}
    for stage in ["development", "holdout"]:
        if stage == "holdout" and not decision["expand"]:
            break
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        path = OUT / f"history_guard__{stage}.jsonl"
        repair_incomplete_tail(path)
        done = {r["id"] for r in read_jsonl(path)}
        for row in rows:
            if row["id"] in done:
                continue
            if time.time() > deadline:
                raise RuntimeError("History guard reached finite runtime budget")
            record = inspect(runner, row, cfg)
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            done.add(row["id"])
            atomic_json(OUT / "history_guard_status.json", {"stage": stage, "completed": len(done), "expected": len(rows), "updated_at": time.time()})
            print(f"HISTORY_GUARD {stage} {len(done)}/{len(rows)} {row['id']}", flush=True)
        summaries[stage] = summarize(protocol, stage, policy32)
        if stage == "development":
            table = summaries[stage]["mmvu"]
            baseline = next(r for r in table if r["family"] == "always32_joint")
            confidence = next(r for r in table if r["family"] == "confidence")
            eligible = [r for r in table if r["family"] in {"rival_guard", "deferred_guard", "both_guards"}
                        and r["harms_vs_joint32"] < confidence["harms_vs_joint32"]
                        and r["accuracy"] >= baseline["accuracy"] - .01 and r["mean_encoded_frames"] < 32]
            proposed = {"frozen_at": time.time(), "expand": bool(eligible), "eligible_families": [r["family"] for r in eligible],
                        "development_table": table, "no_threshold_fitting": True, "uses_guard_holdout": False}
            target = OUT / "frozen_history_guard.json"
            if not target.exists():
                atomic_json(target, proposed)
            decision = json.loads(target.read_text())
        atomic_json(OUT / "history_guard_summary.json", {"decision": decision, "stages": summaries,
                    "runtime": "Diagnostic collection executes every guard. It is not online runtime; do not infer a latency speedup from its wall time or mean encoded frames."})
    atomic_json(OUT / "history_guard_status.json", {"stage": "complete" if decision["expand"] else "closed_after_development_pilot", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
