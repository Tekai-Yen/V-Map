"""Collect the second sparse view, freeze routing on development, and summarize."""
import gc
import json
import os
import statistics
import time
from collections import Counter

import torch
from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from view_routing import candidates, route

OUT = ROOT / "results/round2"


def coefficients():
    rows = read_jsonl(OUT / "timing_calibration.jsonl")
    result = {}
    for name in ["auto_f8", "auto_f32"]:
        a = [r for r in rows if r["profile"] == name and r["gpu_clean_observed"]]
        if len(a) < 12:
            raise RuntimeError(f"Insufficient clean development timing for {name}")
        branch_times = [p["neutral"]["seconds"] for r in a for p in r["checkpoints"]]
        result[name] = {
            "base": statistics.mean(r["preprocess_seconds"] + r["prefill_seconds"] for r in a),
            "decode_per_token": sum(r["main_decode_seconds"] for r in a) / max(1, sum(r["full_tokens"] for r in a)),
            "probe_per_call": statistics.mean(branch_times) if branch_times else .02,
            "n": len(a)}
    return result


def cost(pred, profile, coeff):
    c = coeff[profile]
    return c["base"] + c["decode_per_token"] * (pred["tokens"] - pred["probe_calls"]) + c["probe_per_call"] * pred["probe_calls"]


def evaluate(joined, policy8, policy32, route_policy, coeff):
    values = []
    paths = Counter()
    for a, b, c in joined:
        pred, calls = route(a, b, c, policy8, policy32, route_policy)
        records = {"a": a, "b": b, "c": c}
        work = sum(cost(replay_dense(records[k], policy32 if k == "c" else policy8),
                        "auto_f32" if k == "c" else "auto_f8", coeff) for k in calls)
        correct = pred["answer"] == c["gold"]
        values.append((correct, work, c["full_correct"]))
        paths["+".join(calls)] += 1
    return {"route": route_policy, "n": len(values),
            "accuracy": statistics.mean(x[0] for x in values),
            "development_calibrated_latency_proxy": statistics.mean(x[1] for x in values),
            "harms_vs_full32": sum(x[2] and not x[0] for x in values),
            "gains_vs_full32": sum(not x[2] and x[0] for x in values), "routes": dict(paths)}


def joined_rows(stage):
    a = {r["id"]: r for r in read_jsonl(OUT / f"auto_f8__{stage}.jsonl")}
    b = {r["id"]: r for r in read_jsonl(OUT / f"auto_f8_shifted__{stage}.jsonl")}
    c = {r["id"]: r for r in read_jsonl(OUT / f"auto_f32__{stage}.jsonl")}
    return [(a[k], b[k], c[k]) for k in sorted(a.keys() & b.keys() & c.keys())]


def main():
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    protocol = json.loads((ROOT / "configs/view_routing.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    profile = next(p for p in c2["profiles"] if p["name"] == "auto_f8")
    cfg = runtime_config(c2, profile)
    cfg["sampling_view"] = "midpoint"
    runner = DenseRunner(cfg)
    deadline = time.time() + protocol["max_hours"] * 3600
    for stage in ["development", "holdout"]:
        path = OUT / f"auto_f8_shifted__{stage}.jsonl"
        repair_incomplete_tail(path)
        done = {r["id"] for r in read_jsonl(path)}
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        for row in rows:
            if row["id"] in done:
                continue
            record = runner.collect(permute(row, 0))
            record["profile"] = "auto_f8_shifted"
            with path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            done.add(row["id"])
            atomic_json(OUT / "view_status.json", {"stage": stage, "completed": len(done), "expected": len(rows), "updated_at": time.time()})
            print(f"VIEW {stage} {len(done)}/{len(rows)} {row['id']}", flush=True)
        if stage == "development":
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            while not (OUT / "deployment_choice.json").exists():
                if time.time() > deadline:
                    raise RuntimeError("View study timed out awaiting clean dev calibration")
                time.sleep(30)
            frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())
            p8, p32 = frozen["selection"]["auto_f8"]["policy"], frozen["selection"]["auto_f32"]["policy"]
            coeff = coefficients()
            data = joined_rows("development")
            assert len(data) == len(manifest["development"])
            table = [evaluate(data, p8, p32, p, coeff) for p in candidates(protocol)]
            floor = statistics.mean(c["full_correct"] for a, b, c in data) - .01
            selected = {}
            for family in ["always32", "always8", "confidence", "agreement", "conditional"]:
                good = [r for r in table if r["route"]["family"] == family and r["accuracy"] >= floor]
                selected[family] = min(good, key=lambda r: r["development_calibrated_latency_proxy"])["route"] if good else None
            if not (OUT / "frozen_view_routing.json").exists():
                atomic_json(OUT / "frozen_view_routing.json", {"frozen_at": time.time(), "policies": selected,
                            "policy8": p8, "policy32": p32, "coefficients": coeff, "development_table": table,
                            "uses_shifted_holdout_outcomes": False, "quality_floor": floor})
            runner = DenseRunner(cfg)
    runner = None
    gc.collect()
    torch.cuda.empty_cache()
    while time.time() < deadline:
        joined = joined_rows("holdout")
        expected = len(manifest["mmvu_holdout"]) + len(manifest["tempcompass_holdout"])
        if len(joined) == expected:
            break
        time.sleep(30)
    else:
        raise RuntimeError("View study timed out awaiting matching A/C traces")
    f = json.loads((OUT / "frozen_view_routing.json").read_text())
    report = {}
    for dataset in ["mmvu", "tempcompass"]:
        data = [x for x in joined if x[2]["dataset"] == dataset]
        report[dataset] = [evaluate(data, f["policy8"], f["policy32"], p, f["coefficients"])
                           for p in f["policies"].values() if p is not None]
    atomic_json(OUT / "view_routing_summary.json", {
        "datasets": report, "limitation": "Latency values here are development-calibrated proxies, not measured routing speed. Agreement is not proof of correct grounding. Actual timing follows separately."})
    atomic_json(OUT / "view_status.json", {"stage": "complete", "updated_at": time.time()})
    print("VIEW_ROUTING_COLLECTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
