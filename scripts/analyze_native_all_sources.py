"""Descriptive pooled 480-source native evaluation; retain dataset-wise failures."""
import json
from collections import Counter

import numpy as np
from analyze_native_adaptivity import score_auc
from analyze_round2 import evaluate
from common import ROOT, atomic_json, read_jsonl


def build():
    target=ROOT/'results/external/native_all480.json'
    rows=read_jsonl(ROOT/'results/round2/videor1_f32__holdout.jsonl')+read_jsonl(ROOT/'results/external/videor1_f32.jsonl')
    if len(rows)!=480:
        return None
    assert len({r['id'] for r in rows})==len({r['source_group'] for r in rows})==480
    original=json.loads((ROOT/'results/round2/native_adaptivity_analysis.json').read_text())
    rules=[r['policy'] for r in original['table']]
    families=json.loads((ROOT/'configs/external_score_family_controls.json').read_text())['families']
    rules += [r['policy'] for r in families.values()]
    table=[evaluate(rows,p,uncertainty=True) for p in rules]
    ranking=[]
    for budget in [0,64,128]:
        valid=[]
        for row in rows:
            probe=next((c['neutral'] for c in row['checkpoints'] if c['thought_tokens']==budget),None)
            if probe and probe['valid']:
                valid.append((row,probe))
        truth=np.array([p['answer']==r['gold'] for r,p in valid])
        raw=np.array([p['raw_confidence'] for _,p in valid]);norm=np.array([max(p['normalized_option_probs']) for _,p in valid])
        datasets=np.array([r['dataset'] for r,_ in valid]);rng=np.random.default_rng(20261212);deltas=[]
        for _ in range(1000):
            pieces=[]
            for dataset in sorted(set(datasets)):
                ix=np.flatnonzero(datasets==dataset);pieces.extend(ix[rng.integers(0,len(ix),size=len(ix))])
            ix=np.array(pieces)
            a,b=score_auc(truth[ix],norm[ix]),score_auc(truth[ix],raw[ix])
            if a is not None and b is not None:deltas.append(a-b)
        ranking.append({'thought_budget':budget,'valid_probe_n':len(valid),'raw_confidence_auc':score_auc(truth,raw),
                        'normalized_confidence_auc':score_auc(truth,norm),'margin_auc':score_auc(truth,[p['margin'] for _,p in valid]),
                        'paired_source_bootstrap_normalized_minus_raw_auc_95ci':np.quantile(deltas,[.025,.975]).tolist(),
                        'dataset_counts':dict(Counter(datasets.tolist()))})
    result={'n':480,'dataset_counts':dict(Counter(r['dataset'] for r in rows)),
            'table':table,'score_correctness_ranking':ranking,
            'scope':'Descriptive pooled view of original300 + independent Video-MME180, unchanged primary policies; dataset-specific results remain authoritative for transfer failure. No new threshold selection. Original35-source clean latency is separate.'}
    atomic_json(target,result)
    return result


if __name__=='__main__':
    build()
