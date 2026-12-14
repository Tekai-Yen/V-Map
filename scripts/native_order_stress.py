"""Finite native-model order perturbations with semantic scoring and source clustering."""
import json
import time
from collections import defaultdict

import numpy as np

from common import ROOT, atomic_json, label_dependent, permute, read_jsonl, repair_incomplete_tail
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


def summarize(protocol, selected):
    original = {r["id"]: r for r in read_jsonl(OUT / "videor1_f32__holdout.jsonl")}
    variants = [original[row["id"]] for row in selected] + read_jsonl(OUT / "native_order_stress.jsonl")
    safe = json.loads((OUT / "frozen_safe_selection.json").read_text())["selection"]["videor1_f32"]["policy"]
    rules = [{"name":"full","mode":"full","gate":"none"}, safe,
             {"name":"normalized095_periodic","mode":"confidence","gate":"none","score":"normalized","threshold":.95,"allowed_checkpoints":[64,128,256,512]},
             {"name":"fixed128","mode":"fixed","gate":"none","budget":128},
             {"name":"first_valid","mode":"confidence","gate":"none","threshold":0.}]
    expected = {r["id"]: len(r["choices"]) for r in selected}
    tables = {}
    for dataset in ["mmvu","tempcompass","pooled"]:
        rows = [r for r in variants if dataset == "pooled" or r["dataset"] == dataset]
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["id"]].append(row)
        completed = {k:v for k,v in grouped.items() if len({r.get('shift',0) for r in v}) == expected[k]}
        table = []
        for rule in rules:
            values = []
            new_harms=new_gains=0
            for key,traces in completed.items():
                predictions = [replay_dense(r,rule) for r in traces]
                correct = [p["answer"] == r["gold"] for r,p in zip(traces,predictions)]
                full_correct = [r["full_correct"] for r in traces]
                new_harms+=sum(r.get("shift",0)>0 and baseline and not current for r,current,baseline in zip(traces,correct,full_correct))
                new_gains+=sum(r.get("shift",0)>0 and current and not baseline for r,current,baseline in zip(traces,correct,full_correct))
                semantics = [r["label_to_original"].get(p["answer"]) for r,p in zip(traces,predictions)]
                full_semantics = [r["label_to_original"].get(r["final_answer"]) for r in traces]
                values.append([np.mean(correct),np.mean(full_correct),
                               np.mean([b and not a for a,b in zip(correct,full_correct)]),
                               np.mean([a and not b for a,b in zip(correct,full_correct)]),
                               len(set(semantics))>1,len(set(full_semantics))>1,
                               np.mean([p["tokens"] for p in predictions])])
            if not values:
                continue
            values=np.array(values,dtype=float)
            rng=np.random.default_rng(20261212)
            sampled=values[rng.integers(0,len(values),size=(4000,len(values)))].mean(axis=1)
            table.append({"policy":rule,"completed_original_sources":len(values),"n_variants":sum(len(v) for v in completed.values()),
                          "source_mean_accuracy":float(values[:,0].mean()),"source_mean_full_accuracy":float(values[:,1].mean()),
                          "source_mean_accuracy_delta":float((values[:,0]-values[:,1]).mean()),
                          "source_bootstrap_accuracy_delta_95ci":np.quantile(sampled[:,0]-sampled[:,1],[.025,.975]).tolist(),
                          "source_mean_harm_rate":float(values[:,2].mean()),"source_mean_gain_rate":float(values[:,3].mean()),
                          "additional_rotation_harms":new_harms,"additional_rotation_gains":new_gains,
                          "semantic_order_instability_sources":int(values[:,4].sum()),"full_semantic_instability_sources":int(values[:,5].sum()),
                          "source_mean_decode_tokens":float(values[:,6].mean())})
        tables[dataset] = table
    atomic_json(OUT / "native_order_stress_summary.json", {"sources":len(selected),"expected_total_variants":sum(expected.values()),
                "collected_total_variants":len(variants),"tables":tables,"protocol":protocol,
                "limitation":"Only sources with every cyclic order completed enter accuracy/instability tables. Sources, not variants, are independent units. No reordered outcome is used to refit the frozen policy."})


def main():
    protocol=json.loads((ROOT / "configs/native_order_stress.json").read_text())
    manifest=json.loads((ROOT / "configs/round2_manifest.json").read_text())
    selected=[]
    for dataset in ["mmvu","tempcompass"]:
        eligible=[r for r in manifest[dataset+"_holdout"] if not label_dependent(r)]
        selected.extend(eligible[:protocol["sources_per_dataset"]])
    atomic_json(OUT / "native_order_stress_manifest.json", {"rows":selected,"selection_uses_predictions":False})
    c=json.loads((ROOT / "configs/round2.json").read_text())
    cfg=runtime_config(c,next(p for p in c["profiles"] if p["name"] == "videor1_f32"))
    path=OUT / "native_order_stress.jsonl"
    repair_incomplete_tail(path)
    done={(r["id"],r["shift"]) for r in read_jsonl(path)}
    expected=sum(len(r["choices"])-1 for r in selected)
    runner=DenseRunner(cfg)
    deadline=time.time()+protocol["max_hours"]*3600
    for row in selected:
        for shift in range(1,len(row["choices"])):
            if (row["id"],shift) in done:
                continue
            if time.time()>deadline:
                raise RuntimeError("Native order stress test reached its finite runtime budget")
            record=runner.collect(permute(row,shift))
            with path.open("a") as f:
                f.write(json.dumps(record)+"\n")
            done.add((row["id"],shift))
            atomic_json(OUT / "native_order_stress_status.json", {"stage":"collecting","completed":len(done),"expected":expected,"updated_at":time.time()})
            print(f"NATIVE_ORDER {len(done)}/{expected} {row['id']} shift={shift}",flush=True)
        summarize(protocol,selected)
    summarize(protocol,selected)
    atomic_json(OUT / "native_order_stress_status.json", {"stage":"complete","updated_at":time.time()})
    from round2_report import build
    build()


if __name__=="__main__":
    main()
