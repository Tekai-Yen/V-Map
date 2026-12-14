"""Backend optimization after GPU 2's original collection: no new controller fitting."""
import json
import statistics
import time

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from round2_runtime import DenseRunner
from round2_timing import gpu_audit
from round2_worker import runtime_config
from run_round1 import get_frames

OUT = ROOT / "results/round2"


def main():
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    deadline = time.time() + 24 * 3600
    while time.time() < deadline:
        status_path = OUT / "worker0_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get("stage") == "complete" and (OUT / "frozen_joint_selection.json").exists():
            break
        atomic_json(OUT / "prefix_prefill_status.json", {"stage": "waiting_for_gpu2_collector", "updated_at": time.time()})
        time.sleep(30)
    else:
        raise RuntimeError("Prefix optimization timed out awaiting GPU 2")
    profile = next(p for p in c2["profiles"] if p["name"] == "auto_f32")
    cfg = runtime_config(c2, profile)
    runner = DenseRunner(cfg)
    refs_dev = {r["id"]: r for r in read_jsonl(OUT / "auto_f32__development.jsonl")}
    fidelity_path = OUT / "prefix_prefill_dev_fidelity.jsonl"
    repair_incomplete_tail(fidelity_path)
    done = {r["id"] for r in read_jsonl(fidelity_path)}
    runner.cfg = {**cfg, "prefill_answer_prefix": True}
    for row in manifest["development"]:
        if row["id"] in done:
            continue
        result = runner.collect(permute(row, 0), collect_probes=False)
        reference = refs_dev[row["id"]]
        result["complete_tokens_identical"] = result["token_ids"] == reference["token_ids"]
        result["task_answer_identical"] = result["final_answer"] == reference["final_answer"]
        with fidelity_path.open("a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"PREFIX_FIDELITY {row['id']} token_match={result['complete_tokens_identical']} answer_match={result['task_answer_identical']}", flush=True)
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]["auto_f32"]["policy"]
    methods = [
        ("auto", False, {"name": "auto", "gate": "box", "mode": "full"}),
        ("prefix_auto", False, {"name": "prefix_auto", "gate": "label", "mode": "full"}),
        ("joint", False, frozen),
        ("forced_auto", True, {"name": "auto", "gate": "box", "mode": "full"}),
        ("forced_prefix_auto", True, {"name": "prefix_auto", "gate": "label", "mode": "full"}),
        ("forced_joint", True, frozen),
    ]
    old = json.loads((ROOT / "configs/round1_manifest.json").read_text())["rows"]
    timing_rows = [r for r in old if r["split"] == "confirmation"][:96]
    for row in timing_rows:
        get_frames(row, cfg)
    for forced in [False, True]:
        runner.cfg = {**cfg, "prefill_answer_prefix": forced}
        for row in manifest["development"][:2]:
            runner.collect(permute(row, 0), policy=frozen)
    timing_path = OUT / "prefix_prefill_timing.jsonl"
    repair_incomplete_tail(timing_path)
    done = {(r["id"], r["method"]) for r in read_jsonl(timing_path)}
    for i, row in enumerate(timing_rows):
        for method, forced, policy in methods[i % len(methods):] + methods[:i % len(methods)]:
            if (row["id"], method) in done:
                continue
            runner.cfg = {**cfg, "prefill_answer_prefix": forced}
            before = gpu_audit()
            r = runner.collect(permute(row, 0), policy=policy)
            after = gpu_audit()
            r["method"] = method
            r["gpu_clean_observed"] = before["clean_observed"] and after["clean_observed"]
            with timing_path.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done.add((row["id"], method))
            atomic_json(OUT / "prefix_prefill_status.json", {"stage": "paired_timing", "completed": len(done), "expected": 576, "updated_at": time.time()})
            print(f"PREFIX_TIMING {row['id']} {method} seconds={r['diagnostic_wall_seconds']:.3f}", flush=True)
    refs = {r["id"]: r for r in read_jsonl(OUT / "auto_f32__holdout.jsonl")}
    path = OUT / "prefix_prefill_prospective.jsonl"
    repair_incomplete_tail(path)
    done = {r["id"] for r in read_jsonl(path)}
    runner.cfg = {**cfg, "prefill_answer_prefix": True}
    for row in manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]:
        if row["id"] in done:
            continue
        r = runner.collect(permute(row, 0), policy=frozen)
        expected = replay_dense(refs[row["id"]], frozen)
        r["unforced_answer"] = expected["answer"]
        r["answer_identical"] = r["final_answer"] == expected["answer"]
        r["compute_tokens_match_expected"] = r["online_decode_tokens_including_probes"] == expected["tokens"] - r["forced_prefix_tokens"]
        with path.open("a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done.add(row["id"])
        atomic_json(OUT / "prefix_prefill_status.json", {"stage": "prospective_fidelity", "completed": len(done), "expected": 300, "updated_at": time.time()})
    rows = read_jsonl(timing_path)
    table = []
    for method, _, _ in methods:
        a = [r for r in rows if r["method"] == method]
        clean = [r for r in a if r["gpu_clean_observed"]]
        table.append({"method": method, "n": len(a), "clean_n": len(clean),
                      "accuracy": statistics.mean(r["full_correct"] for r in a),
                      "clean_mean_seconds": statistics.mean(r["diagnostic_wall_seconds"] for r in clean) if clean else None,
                      "clean_median_seconds": statistics.median(r["diagnostic_wall_seconds"] for r in clean) if clean else None})
    dev = read_jsonl(fidelity_path)
    prospective = read_jsonl(path)
    atomic_json(OUT / "prefix_prefill_summary.json", {"timing_table": table,
                "development_n": len(dev), "development_token_mismatches": sum(not r["complete_tokens_identical"] for r in dev),
                "development_answer_mismatches": sum(not r["task_answer_identical"] for r in dev),
                "prospective_n": len(prospective), "prospective_answer_mismatches": sum(not r["answer_identical"] for r in prospective),
                "prospective_token_accounting_mismatches": sum(not r["compute_tokens_match_expected"] for r in prospective),
                "limitation": "Structural backend optimization, not a new learned reasoner. Equality is empirically tested; floating-point parallel prefill need not be bitwise identical to sequential decoding."})
    atomic_json(OUT / "prefix_prefill_status.json", {"stage": "complete", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
