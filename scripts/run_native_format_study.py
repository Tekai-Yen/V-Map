"""Gold-free probe-format pilot, with fast prefix reconstruction and online checks."""
import gc
import json
import os
import statistics
import time

import torch

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from round2_policy import replay_dense
from round2_timing import gpu_audit
from analyze_round2 import evaluate

OUT = ROOT / "results/round2"


@torch.inference_mode()
def reconstruct(runner, row, reference, suffixes):
    runner.n_options = len(row["choices"])
    inputs, meta = runner.prepare_inputs(permute(row, 0))
    cache = runner.model(**inputs, use_cache=True, logits_to_keep=1).past_key_values
    previous = 0
    variants = {name: [] for name in suffixes}
    for checkpoint in reference["checkpoints"]:
        end = checkpoint["total_tokens"]
        # Every supplied token belongs to the prefix ending at this checkpoint.
        assert previous <= end <= len(reference["token_ids"])
        if end > previous:
            runner.forward_tokens(reference["token_ids"][previous:end], cache)
        previous = end
        for name, suffix in suffixes.items():
            probe = runner.branch(cache, suffix)
            variants[name].append({**checkpoint, "neutral": probe})
    original = variants["original"]
    return {"id": row["id"], "variants": variants,
            "max_original_probability_drift": max((abs(a["neutral"]["raw_confidence"] - b["neutral"]["raw_confidence"]) for a, b in zip(original, reference["checkpoints"])), default=0.),
            "original_answer_mismatches": sum(a["neutral"]["answer"] != b["neutral"]["answer"] for a, b in zip(original, reference["checkpoints"])),
            "original_validity_mismatches": sum(a["neutral"]["valid"] != b["neutral"]["valid"] for a, b in zip(original, reference["checkpoints"]))}


def expanded(reference, reconstructed, name):
    return {**reference, "checkpoints": reconstructed["variants"][name]}


def policy(normalized=False):
    value = {"name": "normalized095" if normalized else "raw095", "gate": "none", "mode": "confidence",
             "threshold": .95, "allowed_checkpoints": [64,128,256,512]}
    if normalized:
        value["score"] = "normalized"
    return value


def summarize(protocol, frozen):
    result = {"pilot": frozen, "stages": {}, "reconstruction": {}}
    for stage in ["development", "holdout"]:
        refs = {r["id"]: r for r in read_jsonl(OUT / f"videor1_f32__{stage}.jsonl")}
        reconstructed = read_jsonl(OUT / f"native_format__{stage}.jsonl")
        if not reconstructed:
            continue
        result["reconstruction"][stage] = {"n": len(reconstructed),
            "answer_mismatches": sum(r["original_answer_mismatches"] for r in reconstructed),
            "validity_mismatches": sum(r["original_validity_mismatches"] for r in reconstructed),
            "max_probability_drift": max(r["max_original_probability_drift"] for r in reconstructed)}
        result["stages"][stage] = {}
        for dataset in (["mmvu"] if stage == "development" else ["mmvu", "tempcompass", "pooled"]):
            rows = [r for r in reconstructed if dataset == "pooled" or refs[r["id"]]["dataset"] == dataset]
            table = []
            for name in protocol["suffixes"]:
                traces = [expanded(refs[r["id"]], r, name) for r in rows]
                if not traces:
                    continue
                for rule in [policy(), policy(True)]:
                    score = evaluate(traces, rule, uncertainty=stage == "holdout")
                    score["suffix"] = name
                    score["selected_suffix"] = name == frozen["selected_suffix"]
                    table.append(score)
            result["stages"][stage][dataset] = table
    atomic_json(OUT / "native_format_summary.json", result)


def main():
    protocol = json.loads((ROOT / "configs/native_probe_format.json").read_text())
    deadline = time.time() + protocol["max_hours"] * 3600
    while time.time() < deadline:
        path = OUT / "worker1_status.json"
        if path.exists() and json.loads(path.read_text()).get("stage") == "complete":
            break
        atomic_json(OUT / "native_format_status.json", {"stage": "waiting_for_gpu0_collector", "updated_at": time.time()})
        time.sleep(30)
    else:
        raise RuntimeError("Native format study timed out awaiting GPU 0")
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    cfg = runtime_config(c2, next(p for p in c2["profiles"] if p["name"] == "videor1_f32"))
    runner = None
    frozen = None
    for stage in ["development", "holdout"]:
        if stage == "holdout" and not frozen["expand"]:
            break
        rows = manifest["development"] if stage == "development" else manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
        while len(read_jsonl(OUT / f"videor1_f32__{stage}.jsonl")) < len(rows):
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            if time.time() > deadline:
                raise RuntimeError("Native format study timed out awaiting original traces")
            atomic_json(OUT / "native_format_status.json", {"stage": f"awaiting_{stage}_traces", "updated_at": time.time()})
            time.sleep(30)
        refs = {r["id"]: r for r in read_jsonl(OUT / f"videor1_f32__{stage}.jsonl")}
        if runner is None:
            runner = DenseRunner(cfg)
        path = OUT / f"native_format__{stage}.jsonl"
        repair_incomplete_tail(path)
        done = {r["id"] for r in read_jsonl(path)}
        for row in rows:
            if row["id"] in done:
                continue
            if time.time() > deadline:
                raise RuntimeError("Native format study reached finite runtime budget")
            result = reconstruct(runner, row, refs[row["id"]], protocol["suffixes"])
            with path.open("a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            done.add(row["id"])
            atomic_json(OUT / "native_format_status.json", {"stage": stage, "completed": len(done), "expected": len(rows), "updated_at": time.time()})
            print(f"NATIVE_FORMAT {stage} {len(done)}/{len(rows)} {row['id']} drift={result['max_original_probability_drift']:.6f}", flush=True)
        if stage == "development":
            records = read_jsonl(path)
            table = []
            for name in protocol["suffixes"]:
                first = [r["variants"][name][0]["neutral"] for r in records if r["variants"][name]]
                table.append({"suffix": name, "n": len(first), "mean_option_mass": statistics.mean(p["option_mass"] for p in first),
                              "valid_rate": statistics.mean(p["valid"] for p in first)})
            base = next(r for r in table if r["suffix"] == "original")
            best = max((r for r in table if r["valid_rate"] >= base["valid_rate"]), key=lambda r: r["mean_option_mass"])
            checkpoint_n = sum(len(r["variants"]["original"]) for r in records)
            mismatch_n = sum(r["original_answer_mismatches"] + r["original_validity_mismatches"] for r in records)
            proposed = {"frozen_at": time.time(), "selected_suffix": best["suffix"], "development_table": table,
                        "expand": best["mean_option_mass"] >= base["mean_option_mass"] + .10 and mismatch_n <= .01 * checkpoint_n,
                        "development_reconstruction_checkpoint_n": checkpoint_n,
                        "development_reconstruction_categorical_mismatches": mismatch_n,
                        "uses_gold_or_holdout_for_selection": False}
            target = OUT / "frozen_native_format.json"
            if not target.exists():
                atomic_json(target, proposed)
            frozen = json.loads(target.read_text())
            summarize(protocol, frozen)
    summarize(protocol, frozen)
    if frozen["expand"]:
        # Matched actual execution catches numerical replay drift or costly probes.
        path = OUT / "native_format_timing.jsonl"
        repair_incomplete_tail(path)
        done = {(r["id"], r["method"]) for r in read_jsonl(path)}
        refs = {r["id"]: r for r in read_jsonl(OUT / "videor1_f32__holdout.jsonl")}
        reconstructed = {r["id"]: r for r in read_jsonl(OUT / "native_format__holdout.jsonl")}
        methods = [("original_raw095", "original", policy()), ("original_normalized095", "original", policy(True)),
                   ("format_raw095", frozen["selected_suffix"], policy())]
        rows = manifest["mmvu_holdout"][:12] + manifest["tempcompass_holdout"][:12]
        for i, row in enumerate(rows):
            for method, suffix_name, rule in methods[i % len(methods):] + methods[:i % len(methods)]:
                if (row["id"], method) in done:
                    continue
                runner.cfg = {**cfg, "probe_suffix": protocol["suffixes"][suffix_name]}
                before = gpu_audit()
                record = runner.collect(permute(row, 0), policy=rule)
                after = gpu_audit()
                expected = replay_dense(expanded(refs[row["id"]], reconstructed[row["id"]], suffix_name), rule)
                record.update(method=method, suffix_name=suffix_name, gpu_clean_observed=before["clean_observed"] and after["clean_observed"],
                              replay_agrees=record["final_answer"] == expected["answer"],
                              compute_accounting_agrees=record["online_decode_tokens_including_probes"] == expected["tokens"])
                with path.open("a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                done.add((row["id"], method))
                atomic_json(OUT / "native_format_status.json", {"stage": "online_validation", "completed": len(done), "expected": len(rows)*len(methods), "updated_at": time.time()})
    atomic_json(OUT / "native_format_status.json", {"stage": "complete" if frozen["expand"] else "closed_after_development_pilot", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
