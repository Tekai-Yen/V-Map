"""One prefill, four short probes: no complete reasoning regeneration or fitting."""
import json
import statistics
import time

import numpy as np
import torch

from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_worker import runtime_config

OUT = ROOT / "results/round2"


@torch.inference_mode()
def collect(runner, row):
    runner.n_options = len(row["choices"])
    inputs, meta = runner.prepare_inputs(permute(row, 0))
    cache = runner.model(**inputs, use_cache=True, logits_to_keep=1).past_key_values
    first = runner.branch(cache, "\\boxed{")
    probes = {"initial": first}
    for name, candidate in [("same_candidate", first["answer"]), ("rival_candidate", first["rival"]),
                             ("deferred", "Let's analyze the problem step by step.")]:
        probes[name] = runner.branch(cache, "\\boxed{" + candidate + "}<think>\n</think>\nThe answer is \\boxed{")
    return {"id": row["id"], "source_group": row["source_group"], "dataset": row["dataset"], "gold": row["answer"],
            "probes": probes, "frames": meta["frames"], "video_grid_thw": meta["video_grid_thw"]}


def summarize(protocol):
    result = {"purpose": protocol["purpose"], "profiles": {},
              "interpretation": protocol["control"]}
    for profile in protocol["profiles"]:
        rows = read_jsonl(OUT / f"probability_components__{profile}.jsonl")
        references = {r["id"]: r for r in read_jsonl(OUT / f"{profile}__holdout.jsonl")}
        if not rows:
            continue
        table = []
        for dataset in ["mmvu", "tempcompass", "pooled"]:
            for stratum in ["all", "initial_correct", "initial_wrong"]:
                selected = [r for r in rows if (dataset == "pooled" or r["dataset"] == dataset)
                            and (stratum == "all" or (r["probes"]["initial"]["answer"] == r["gold"]) == (stratum == "initial_correct"))]
                if not selected:
                    continue
                for condition in protocol["conditions"]:
                    probes = [r["probes"][condition] for r in selected]
                    indexes = [ord(r["probes"]["initial"]["answer"]) - ord("A") for r in selected]
                    table.append({"dataset": dataset, "stratum": stratum, "condition": condition, "n": len(selected),
                                  "mean_option_mass": statistics.mean(p["option_mass"] for p in probes),
                                  "mean_raw_initial_candidate_probability": statistics.mean(p["option_probs"][i] for p,i in zip(probes,indexes)),
                                  "mean_conditional_initial_candidate_probability": statistics.mean(p["normalized_option_probs"][i] for p,i in zip(probes,indexes)),
                                  "mean_conditional_entropy": statistics.mean(float(-np.sum(np.array(p["normalized_option_probs"])*np.log(np.clip(p["normalized_option_probs"],1e-30,1)))) for p in probes),
                                  "valid_rate": statistics.mean(p["valid"] for p in probes),
                                  "answer_changed_from_initial": sum(p["answer"] != r["probes"]["initial"]["answer"] for r,p in zip(selected,probes))})
        result["profiles"][profile] = {"n": len(rows), "expected": 300, "table": table,
            "initial_label_disagreements_with_original_sequential_readout": sum(r["probes"]["initial"]["answer"] != references[r["id"]]["prefix_answer"]["answer"] for r in rows)}
    atomic_json(OUT / "probability_components_summary.json", result)


def main():
    protocol = json.loads((ROOT / "configs/probability_components.json").read_text())
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    rows = manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
    runner = None
    deadline = time.time() + protocol["max_hours"] * 3600
    for name in protocol["profiles"]:
        cfg = runtime_config(c2, next(p for p in c2["profiles"] if p["name"] == name))
        path = OUT / f"probability_components__{name}.jsonl"
        repair_incomplete_tail(path)
        done = {r["id"] for r in read_jsonl(path)}
        if runner is None:
            runner = DenseRunner(cfg)
        runner.cfg = cfg
        for row in rows:
            if row["id"] in done:
                continue
            if time.time() > deadline:
                raise RuntimeError("Probability-component collection reached finite runtime budget")
            result = collect(runner, row)
            with path.open("a") as f:
                f.write(json.dumps(result) + "\n")
            done.add(row["id"])
            atomic_json(OUT / "probability_components_status.json", {"stage": "collecting", "profile": name,
                        "completed": len(done), "expected": 300, "updated_at": time.time()})
            print(f"PROBABILITY_COMPONENTS {name} {len(done)}/300 {row['id']}", flush=True)
        summarize(protocol)
    summarize(protocol)
    atomic_json(OUT / "probability_components_status.json", {"stage": "complete", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
