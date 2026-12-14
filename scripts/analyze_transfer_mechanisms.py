"""Dataset-conditioned score rankings and paired prompt/visual-budget effects.

Descriptive analyses only. No result is used to change a frozen rule.
"""
import json
import math
import time
from collections import Counter

import numpy as np
from analyze_external import controls
from analyze_native_adaptivity import score_auc
from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense
from run_external import load_profile

OUT = ROOT / 'results/external'


def compare(left, right, left_policy, right_policy):
    a = {r['id']: r for r in left}
    b = {r['id']: r for r in right}
    assert set(a) == set(b)
    ids = sorted(a)
    pa = [replay_dense(a[k], left_policy) for k in ids]
    pb = [replay_dense(b[k], right_policy) for k in ids]
    ca = np.array([p['answer'] == a[k]['gold'] for k,p in zip(ids,pa)])
    cb = np.array([p['answer'] == b[k]['gold'] for k,p in zip(ids,pb)])
    harm, gain = int((cb & ~ca).sum()), int((ca & ~cb).sum())
    d = harm + gain
    rng = np.random.default_rng(20261212)
    delta = ca.astype(float) - cb.astype(float)
    indexes = rng.integers(0,len(ids),size=(4000,len(ids)))
    return {'n': len(ids), 'candidate_accuracy': float(ca.mean()), 'reference_accuracy': float(cb.mean()),
            'accuracy_delta': float(delta.mean()), 'paired_source_bootstrap_95ci': np.quantile(delta[indexes].mean(axis=1),[.025,.975]).tolist(),
            'harms': harm, 'gains': gain, 'exact_p': min(1.,2*sum(math.comb(d,k) for k in range(min(harm,gain)+1))/2**d) if d else 1.,
            'candidate_mean_tokens': float(np.mean([p['tokens'] for p in pa])),
            'reference_mean_tokens': float(np.mean([p['tokens'] for p in pb])),
            'limits': 'Matched public sources; differences may reflect protocol/prompt differences as stated. Bootstrap intervals with few discordances are descriptive; use exact p for significance.'}


def analyze():
    cfg = json.loads((ROOT / 'configs/external_validation.json').read_text())
    old = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    target_ids = {'mmvu': {r['id'] for r in old['mmvu_holdout']},
                  'tempcompass': {r['id'] for r in old['tempcompass_holdout']},
                  'videomme': {r['id'] for r in cfg['rows']}}
    data = {}
    for profile in cfg['profiles']:
        name = profile['name']
        rows = load_profile(name)
        if not name.startswith('base_'):
            rows += read_jsonl(ROOT / f'results/round2/{name}__holdout.jsonl')
        for dataset, ids in target_ids.items():
            subset = [r for r in rows if r['id'] in ids]
            if {r['id'] for r in subset} == ids:
                assert len(subset) == len(ids)
                data[name,dataset] = subset
    rankings, exits, paired = [], [], []
    for (name,dataset), rows in data.items():
        if name == 'base_default_f32':
            continue
        selected = next(p for p in controls(cfg,name) if p['name']=='selected')
        predictions = [replay_dense(r, selected) for r in rows]
        for group in ['all'] + (['short','medium','long'] if dataset=='videomme' else []):
            pairs = [(r,p) for r,p in zip(rows,predictions) if group=='all' or r['duration_group']==group]
            exit_counts = Counter('final' if p['stage']=='final' else 'initial' if p['stage']=='initial' else str(p['checkpoint']) for _,p in pairs)
            exits.append({'profile':name,'dataset':dataset,'duration_group':group,'n':len(pairs),
                          'exit_depths':dict(exit_counts),'mean_tokens':float(np.mean([p['tokens'] for _,p in pairs])),
                          'mean_full_tokens':float(np.mean([r['full_tokens'] for r,_ in pairs])),
                          'harms':sum(r['full_correct'] and p['answer']!=r['gold'] for r,p in pairs),
                          'gains':sum(not r['full_correct'] and p['answer']==r['gold'] for r,p in pairs)})
        if name not in {'videor1_f32','base_cot_f32'}:
            continue
        for budget in [0,64,128]:
            probes = [(r,next((c['neutral'] for c in r['checkpoints'] if c['thought_tokens']==budget),None)) for r in rows]
            valid = [(r,p) for r,p in probes if p is not None and p['valid']]
            if not valid:
                continue
            truth = np.array([p['answer']==r['gold'] for r,p in valid])
            raw = np.array([p['raw_confidence'] for _,p in valid])
            norm = np.array([max(p['normalized_option_probs']) for _,p in valid])
            rng = np.random.default_rng(20261212)
            deltas=[]
            for _ in range(1000):
                idx=rng.integers(0,len(valid),size=len(valid))
                a,b=score_auc(truth[idx],norm[idx]),score_auc(truth[idx],raw[idx])
                if a is not None and b is not None:
                    deltas.append(a-b)
            rankings.append({'profile':name,'dataset':dataset,'thought_budget':budget,'source_n':len(rows),
                             'available_probe_n':sum(p is not None for _,p in probes),'valid_probe_n':len(valid),
                             'raw_auc':score_auc(truth,raw),'normalized_auc':score_auc(truth,norm),
                             'margin_auc':score_auc(truth,[p['margin'] for _,p in valid]),
                             'mean_option_mass':float(np.mean([p['option_mass'] for _,p in valid])),
                             'paired_normalized_minus_raw_auc_95ci':np.quantile(deltas,[.025,.975]).tolist() if deltas else None})
    full={'name':'full','gate':'none','mode':'full'}
    for dataset in target_ids:
        specifications=[('auto_f16','auto_f32','selected','selected','16 versus 32 frames, same trained checkpoint, frozen per-profile joint rules'),
                        ('base_cot_f32','base_default_f32','full','full','Same base weights and frames, CoT prompting versus ordinary MCQ prompting; includes markup compliance differences'),
                        ('videor1_f32','base_cot_f32','full','full','Trained Video-R1 versus original Qwen base weights, same CoT instruction and frames'),
                        ('auto_f32','base_default_f32','selected','full','Practical trained adaptive pipeline versus ordinary base prompt; combines weight/prompt/stopping differences')]
        for left,right,lpol,rpol,description in specifications:
            if (left,dataset) not in data or (right,dataset) not in data:
                continue
            def policy(name,key):
                return full if key=='full' else next(p for p in controls(cfg,name) if p['name']==key)
            result=compare(data[left,dataset],data[right,dataset],policy(left,lpol),policy(right,rpol))
            result.update(dataset=dataset,candidate=left,reference=right,description=description)
            paired.append(result)
    atomic_json(OUT/'transfer_analysis.json',{'updated_at':time.time(),'rankings':rankings,
                'selected_exit_depths':exits,'paired_comparisons':paired,'retunes_thresholds':False})
    return paired


if __name__=='__main__':
    print(json.dumps(analyze()))
