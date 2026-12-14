"""Actually execute answer / second-look / full-view decisions on matched videos."""
import json
import os
import statistics
import time

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_timing import gpu_audit
from round2_worker import runtime_config
from run_round1 import get_frames, sync_time
from view_routing import route

OUT = ROOT / "results/round2"


def confidence(record):
    if record["exit_stage"] == "initial":
        field = "prefix_answer" if record["policy_config"].get("gate") == "label" else "initial"
        return (record.get(field) or {}).get("confidence", 0)
    if record["exit_stage"] == "intermediate":
        return record["checkpoints"][-1]["neutral"]["raw_confidence"]
    return 0.0


def main():
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    frozen = json.loads((OUT / "frozen_view_routing.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    profiles = {p["name"]: p for p in c2["profiles"]}
    a_cfg = runtime_config(c2, profiles["auto_f8"])
    b_cfg = {**a_cfg, "sampling_view": "midpoint"}
    c_cfg = runtime_config(c2, profiles["auto_f32"])
    configs = {"a": a_cfg, "b": b_cfg, "c": c_cfg}
    runner = DenseRunner(a_cfg)
    rows = manifest["mmvu_holdout"][:18] + manifest["tempcompass_holdout"][:18]
    for row in rows:
        for cfg in configs.values():
            get_frames(row, cfg)
    for cfg in [a_cfg, c_cfg]:
        runner.cfg = cfg
        runner.collect(permute(manifest["development"][0], 0), policy=frozen["policy8"] if cfg is a_cfg else frozen["policy32"])
    refs = {}
    for key, filename in [("a", "auto_f8"), ("b", "auto_f8_shifted"), ("c", "auto_f32")]:
        refs[key] = {r["id"]: r for r in read_jsonl(OUT / f"{filename}__holdout.jsonl")}
    path = OUT / "view_timing.jsonl"
    repair_incomplete_tail(path)
    done = {(r["id"], r["family"]) for r in read_jsonl(path)}
    policies = [p for p in frozen["policies"].values() if p is not None]
    for i, row in enumerate(rows):
        order = policies[i % len(policies):] + policies[:i % len(policies)]
        for policy in order:
            if (row["id"], policy["family"]) in done:
                continue
            before = gpu_audit()
            started = sync_time()
            calls, values = [], {}
            def run(key):
                runner.cfg = configs[key]
                values[key] = runner.collect(permute(row, 0), policy=frozen["policy32"] if key == "c" else frozen["policy8"])
                calls.append(key)
                return values[key]
            family = policy["family"]
            if family == "always32":
                chosen = run("c")
            else:
                a = run("a")
                if family == "always8" or (family in {"confidence", "conditional"} and confidence(a) >= policy["high"]):
                    chosen = a
                elif family == "confidence":
                    chosen = run("c")
                else:
                    b = run("b")
                    if a["final_answer"] and a["final_answer"] == b["final_answer"] and min(confidence(a), confidence(b)) >= policy["low"]:
                        chosen = a
                    else:
                        chosen = run("c")
            seconds = sync_time() - started
            after = gpu_audit()
            expected, expected_calls = route(refs["a"][row["id"]], refs["b"][row["id"]], refs["c"][row["id"]],
                                              frozen["policy8"], frozen["policy32"], policy)
            value = {"id": row["id"], "dataset": row["dataset"], "source_group": row["source_group"],
                     "family": family, "route_policy": policy, "calls": calls,
                     "answer": chosen["final_answer"], "correct": chosen["final_answer"] == row["answer"],
                     "wall_seconds": seconds,
                     "encoded_frames": sum(r["frames"] for r in values.values()),
                     "decode_tokens": sum(r["online_decode_tokens_including_probes"] for r in values.values()),
                     "gpu_clean_observed": before["clean_observed"] and after["clean_observed"],
                     "gpu_audit_before": before, "gpu_audit_after": after,
                     "replay_agrees": chosen["final_answer"] == expected["answer"] and calls == expected_calls}
            with path.open("a") as f:
                f.write(json.dumps(value, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            done.add((row["id"], family))
            atomic_json(OUT / "view_timing_status.json", {"stage": "running", "completed": len(done),
                        "expected": len(rows) * len(policies), "updated_at": time.time()})
            print(f"VIEW_TIMING {row['id']} {family} calls={calls} seconds={seconds:.3f}", flush=True)
    records = read_jsonl(path)
    table = []
    for family in frozen["policies"]:
        group = [r for r in records if r["family"] == family]
        clean = [r for r in group if r["gpu_clean_observed"]]
        if group:
            table.append({"family": family, "n": len(group), "clean_n": len(clean),
                "accuracy": statistics.mean(r["correct"] for r in group),
                "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in group),
                "clean_mean_seconds": statistics.mean(r["wall_seconds"] for r in clean) if clean else None,
                "mean_encoded_frames": statistics.mean(r["encoded_frames"] for r in group),
                "replay_mismatches": sum(not r["replay_agrees"] for r in group)})
    atomic_json(OUT / "view_timing_summary.json", {"table": table,
        "limitation": "36 paired prospective videos; clean GPU observations are audits, not exclusive locking. Low sample size cannot establish accuracy equivalence."})
    atomic_json(OUT / "view_timing_status.json", {"stage": "complete", "updated_at": time.time()})


if __name__ == "__main__":
    main()
