"""Actual online execution after dev thresholds freeze; compare with diagnostic replay."""
import argparse
import json
import os
import time
from pathlib import Path

from common import ROOT, atomic_json, config, permute, read_jsonl, repair_incomplete_tail, replay
from run_round1 import Runner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--questions", type=int, default=24)
    p.add_argument("--policies", default="full,auto,deer,repeat,rival,hybrid_rival")
    p.add_argument("--output-prefix", default="online")
    args = p.parse_args()
    cfg = config()
    frozen = json.loads((ROOT / "results/frozen_thresholds.json").read_text())
    manifest = json.loads((ROOT / "configs/round1_manifest.json").read_text())
    # The first confirmation questions are fixed by the original manifest, not outcomes.
    rows = [r for r in manifest["rows"] if r["split"] == "confirmation"][:args.questions]
    rows = [r for i, r in enumerate(rows) if i % args.workers == args.worker]
    source = {r["id"]: r for f in sorted((ROOT / "results").glob("round1_worker*.jsonl"))
              for r in read_jsonl(f) if r["shift"] == 0}
    dest = ROOT / f"results/{args.output_prefix}_worker{args.worker}.jsonl"
    repair_incomplete_tail(dest)
    done = {(r["id"], r["online_policy"]) for r in read_jsonl(dest)}
    runner = Runner(cfg)
    # Warm up model and allocations; this result is excluded from timing tables.
    runner.run(permute(rows[0], 0), collect_probes=False, online_policy="full")
    policies = args.policies.split(",")
    for i, row in enumerate(rows):
        # Rotate evaluation order to reduce systematic warmup/competition bias.
        order = policies[i % len(policies):] + policies[:i % len(policies)]
        for policy in order:
            if (row["id"], policy) in done:
                continue
            threshold = frozen["thresholds"].get(policy)
            if threshold is None:
                threshold = cfg["reference_threshold"]
            result = runner.run(permute(row, 0), online_policy=policy, threshold=threshold)
            expected = replay(source[row["id"]], policy, threshold, cfg["initial_threshold"])
            result["threshold"] = threshold
            result["replay_answer"] = expected["answer"]
            result["replay_agrees"] = result["final_answer"] == expected["answer"]
            result["measured_at"] = time.time()
            with dest.open("a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"ONLINE {row['id']} {policy} answer={result['final_answer']} "
                  f"wall={result['diagnostic_wall_seconds']:.2f} replay={result['replay_agrees']}", flush=True)
    print("ONLINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
