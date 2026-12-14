"""Compare identical question/card cohorts instead of unmatched per-method clean means."""
import json
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, atomic_json, read_jsonl

OUT = ROOT / "results/round2"


def paired_table(rows, conditions, reference, fallback_gpu=None):
    blocks = defaultdict(dict)
    for row in rows:
        gpu = row.get("gpu_audit_before", {}).get("physical_gpu", fallback_gpu)
        blocks[(row["id"], row.get("repeat",0), gpu)][(row["profile"],row["online_policy"])]=row
    usable=[block for block in blocks.values() if all(key in block and block[key]["gpu_clean_observed"] for key in conditions)]
    if not usable:
        return {"matched_clean_n":0,"table":[]}
    times=np.array([[block[key]["diagnostic_wall_seconds"] for key in conditions] for block in usable])
    datasets=[block[reference]["dataset"] for block in usable]
    rng=np.random.default_rng(20261212)
    pieces=[]
    for dataset in sorted(set(datasets)):
        indexes=np.flatnonzero(np.array(datasets)==dataset)
        pieces.append(indexes[rng.integers(0,len(indexes),size=(4000,len(indexes)))])
    sampled=times[np.concatenate(pieces,axis=1)].mean(axis=1)
    reference_index=conditions.index(reference)
    table=[]
    for i,key in enumerate(conditions):
        values=[block[key] for block in usable]
        reductions=1-sampled[:,i]/sampled[:,reference_index]
        table.append({"profile":key[0],"policy":key[1],"n":len(values),
                      "mean_seconds":float(times[:,i].mean()),"median_seconds":float(np.median(times[:,i])),
                      "p95_seconds":float(np.quantile(times[:,i],.95)),
                      "mean_seconds_bootstrap_95ci":np.quantile(sampled[:,i],[.025,.975]).tolist(),
                      "relative_mean_latency_reduction_vs_reference":float(1-times[:,i].sum()/times[:,reference_index].sum()),
                      "paired_reduction_bootstrap_95ci":np.quantile(reductions,[.025,.975]).tolist(),
                      "mean_generated_tokens":float(np.mean([v["online_decode_tokens_including_probes"] for v in values])),
                      "mean_probe_input_tokens":float(np.mean([v["online_probe_input_tokens"] for v in values])),
                      "accuracy_in_timing_subset":float(np.mean([v["full_correct"] for v in values])),
                      "replay_mismatches":sum(v.get("replay_agrees") is False for v in values)})
    return {"matched_clean_n":len(usable),"reference":list(reference),"dataset_counts":dict(Counter(datasets)),"table":table,
            "sampling":"Source/video bootstrap stratified by dataset, preserving the observed clean subset composition. One request per question and policy in these studies.",
            "limits":"Clean denotes no competitor observed at the two audit points. Timing subsets need not have the same output-length distribution as the main 300-video accuracy cohort."}


def main():
    native_keys=[("videor1_f32",name) for name in ["full","fixed128","none_margin_0.75","deer64_raw095","deer64_normalized095","deer_dense_normalized095"]]
    native=paired_table(read_jsonl(OUT/"timing_native_matched.jsonl"),native_keys,native_keys[0])
    native["budget_comparison_scope"]="The main 300-video means are 135 vs 142 output tokens for margin vs fixed128. On the clean timing subset, margin uses fewer tokens; do not describe the latency comparison as iso-token."
    frozen=json.loads((OUT/"frozen_joint_selection.json").read_text())["selection"]
    keys=[("auto_f16",frozen["auto_f16"]["policy"]["name"]),("auto_f32",frozen["auto_f32"]["policy"]["name"]),("initial8to32","initial_confidence")]
    recheck_status=json.loads((OUT/"clean_recheck_status.json").read_text()) if (OUT/"clean_recheck_status.json").exists() else {}
    budget=paired_table(read_jsonl(OUT/"timing_recheck.jsonl"),keys,keys[1],fallback_gpu=recheck_status.get("gpu"))
    budget["audit_note"]="Initial-route aggregate records retain the observed-clean flag; their card is taken from the uninterrupted benchmark metadata. Ordinary profile records also retain full per-request audit objects."
    atomic_json(OUT/"paired_latency_analysis.json",{"native":native,"fixed_vs_adaptive_visual_budget":budget})


if __name__=="__main__":
    main()
