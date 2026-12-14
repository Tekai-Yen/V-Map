#!/usr/bin/env python3
"""CPU-only independent audit. Never imports the collector or changes frozen data.

Requires Python 3.10+, numpy and pyarrow. Raw data default to the local research
store; --runtime and --metadata allow an authorized local copy. Outputs contain
hashes/aggregates, not question text. No model, CUDA, network or refitting.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review4/see_or_think'
SEED = 20261214
ACTIONS = ['direct32', 'fixed32', 'direct64', 'full', 'vmap075']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for k in a:
            close(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            close(x, y)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), (a, b)
    else:
        assert a == b, (a, b)


def read_rows(paths):
    rows = []
    for p in paths:
        text = p.read_text()
        assert text.endswith('\n'), f'incomplete JSONL tail: {p}'
        rows += [json.loads(x) for x in text.splitlines() if x]
    assert len(rows) == len({r['id'] for r in rows}), 'duplicate ids'
    return rows


def replay(n, method):
    """Independent no-gate dense replay, including accumulated probe costs."""
    overhead = n['preprocess_seconds'] + n['prefill_seconds']
    sec, calls = 0., 0
    if method != 'full':
        for cp in n['checkpoints']:
            if method == 'fixed32' and cp['thought_tokens'] != 32:
                continue
            p = cp['neutral']
            calls += 1
            sec += p['seconds']
            if p['valid'] and (method == 'fixed32' or p['margin'] >= .75):
                return p['answer'], cp['total_tokens'] + calls, overhead + cp['main_decode_seconds'] + sec
    return n['final_answer'], n['full_tokens'] + calls, overhead + n['main_decode_seconds'] + sec


def entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)


def derive(r):
    d32, d64, n = r['direct32'], r['direct64'], r['native32']
    answers = {'direct32': d32['final_answer'], 'direct64': d64['final_answer']}
    costs = {'direct32': sum(d32[k] for k in ('preprocess_seconds', 'prefill_seconds', 'decode_seconds')),
             'direct64': sum(d64[k] for k in ('preprocess_seconds', 'prefill_seconds', 'main_decode_seconds'))}
    tokens = {'direct32': d32['tokens'], 'direct64': d64['full_tokens']}
    for a in ('fixed32', 'full', 'vmap075'):
        answers[a], tokens[a], costs[a] = replay(n, a)
    # Independently parse all generation finals from answer tags or boxed answers.
    for block in (d32, d64, n):
        tags = re.findall(r'<answer>\s*([A-F])\s*</answer>', block['text'], re.I)
        if not tags:
            tags = re.findall(r'\\boxed\{\s*([A-F])\s*\}', block['text'])
        if not tags:
            tags = re.findall(r'^\s*([A-F])\s*(?:<\|im_end\|>)?\s*$', block['text'])
        assert tags and tags[-1].upper() == block['final_answer']
    views = [r['readouts'][k]['normalized_option_probs'] for k in ('even16', 'odd16')]
    avg = [(a + b) / 2 for a, b in zip(*views)]
    total, alea = entropy(avg), statistics.mean(entropy(p) for p in views)
    f = {'perceptual_mi': max(0., total - alea), 'aleatoric': alea, 'total': total}
    for k, v in f.items():
        close(v, r['features'][k])
    full = r['readouts']['full']['normalized_option_probs']
    text = r['readouts']['text']['normalized_option_probs']
    avg3 = [(a+b+c)/3 for a,b,c in zip(*views, full)]
    diagnostic = {'perceptual_mi_with_full': max(0., entropy(avg3) - statistics.mean(entropy(p) for p in views+[full])),
                  'full_entropy': entropy(full), 'full_margin': sorted(full)[-1] - sorted(full)[-2],
                  'visual_reliance_kl': sum(a*(math.log(a)-math.log(max(b,1e-12))) for a,b in zip(full,text) if a > 0),
                  'view_answer_agreement': sum(r['readouts'][k]['answer'] == r['readouts']['full']['answer'] for k in ('even16','odd16'))/2}
    close(diagnostic, {k:r['features'][k] for k in diagnostic})
    probe = sum(r['readouts'][k]['seconds'] for k in ('full', 'even16', 'odd16'))
    close(probe, r['probe_seconds_total'])
    close(r['text_probe_seconds'], r['readouts']['text']['seconds'])
    assert r['probe_meta']['cache_restored_exact']
    assert r['probe_meta']['views_frame_indices'] == {'even16': list(range(0,32,2)), 'odd16': list(range(1,32,2))}
    assert d32['frames'] == n['frames'] == 32 and d64['frames'] == 64
    assert r['readouts']['even16']['frames'] == r['readouts']['odd16']['frames'] == 16
    return {'id': r['id'], 'subject': r['subject'], 'f': f, 'answers': answers,
            'correct': {k:v == r['gold'] for k,v in answers.items()}, 'cost': costs, 'tokens': tokens,
            'base': d32['preprocess_seconds'] + d32['prefill_seconds'], 'probe': probe}


def route(d, p):
    t = p['tau_see']
    if t is not None and d['f'][p['see_feature']] > (-math.inf if t == '-inf' else t):
        a = 'direct64'
    else:
        t = p['tau_think']
        a = p['think_action'] if t is not None and d['f'][p['think_feature']] > (-math.inf if t == '-inf' else t) else 'direct32'
    return d['correct'][a], d['cost'][a] + d['probe'] + (0 if a == 'direct32' else d['base']), d['tokens'][a] + 3, a


def qtile(x, q):
    if q is None:
        return None
    if q == 0:
        return '-inf'
    s = sorted(x)
    pos = q*(len(s)-1)
    lo = int(pos)
    return s[lo]+(s[min(lo+1,len(s)-1)]-s[lo])*(pos-lo)


def capital_p(x):
    # Reimplementation of the frozen predictable plug-in hedged capital path.
    capital = maximum = 1.
    mu, var, cumulative, residual = .5, .25, 0., 0.
    for t, value in enumerate(x, 1):
        bet = min(math.sqrt(2*math.log(10)/(len(x)*var)), .75/(1-.515))
        capital *= 1+bet*(.515-value)
        maximum = max(maximum, capital)
        residual += (value-mu)**2
        cumulative += value
        mu = (.5+cumulative)/(t+1)
        var = (.25+residual)/(t+1)
    return min(1., 1/maximum)


def calibration(ds, sf, tf, B, grid):
    order = sorted(range(len(ds)), key=lambda i: hashlib.sha256(ds[i]['id'].encode()).hexdigest())
    rows = []
    for qs in grid['see_quantiles']:
        for qt in grid['think_quantiles']:
            for a in grid['think_actions']:
                p = {'see_feature':sf, 'think_feature':tf, 'see_quantile':qs, 'think_quantile':qt,
                     'tau_see':qtile([d['f'][sf] for d in ds],qs), 'tau_think':qtile([d['f'][tf] for d in ds],qt), 'think_action':a}
                outs = [route(d,p) for d in ds]
                loss = [((not outs[i][0])-(not ds[i]['correct'][B])+1)/2 for i in order]
                rows.append({'key':f'see{qs}_think{qt}_{a}', 'policy':p, 'dev_accuracy':statistics.mean(o[0] for o in outs),
                             'dev_mean_seconds':statistics.mean(o[1] for o in outs), 'dev_mean_tokens':statistics.mean(o[2] for o in outs),
                             'deviation_from_B':statistics.mean(o[3]!=B for o in outs), 'actions':dict(Counter(o[3] for o in outs)),
                             'empirical_loss':statistics.mean(2*l-1 for l in loss), 'p_value':capital_p(loss)})
    rows.sort(key=lambda r:(r['deviation_from_B'],r['key']))
    stopped = False
    for row in rows:
        row['valid'] = None if stopped else row['p_value'] <= .10
        if row['valid'] is False:
            stopped = True
    valid = [r for r in rows if r['valid']]
    chosen = min(valid,key=lambda r:(r['dev_mean_seconds'],-r['dev_accuracy']))
    return rows, chosen


def boot_means(values, reps=10000):
    # Exact frozen Python-random resampling order, vectorized statistics.
    rng = random.Random(SEED)
    n = len(values)
    arr = np.asarray(values, dtype=float)
    samples = np.empty(reps)
    for j in range(reps):
        samples[j] = arr[[rng.randrange(n) for _ in range(n)]].mean()
    samples.sort()
    return [float(samples[int(.025*reps)]),float(samples[int(.975*reps)])]


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels,dtype=bool)
    p, n = scores[labels], scores[~labels]
    if not len(p) or not len(n):
        return None
    return float(((p[:,None]>n).sum()+.5*(p[:,None]==n).sum())/(len(p)*len(n)))


def boot_auc(scores, labels):
    rng = random.Random(SEED)
    vals = []
    for _ in range(2000):
        idx = [rng.randrange(len(labels)) for _ in labels]
        value = auc([scores[i] for i in idx],[labels[i] for i in idx])
        if value is not None:
            vals.append(value)
    vals.sort()
    return [vals[int(.025*len(vals))],vals[int(.975*len(vals))]]


def methods(ds, frozen):
    result = {a:[(d['correct'][a],d['cost'][a],d['tokens'][a],a) for d in ds] for a in ACTIONS}
    for name,key in (('see_or_think','policy'),('ablation_total_only','ablation_total_only_policy')):
        result[name] = [route(d,frozen[key]) for d in ds]
    for k,actions in (('oracle3',ACTIONS[:3]),('oracle4',ACTIONS[:4])):
        result[k] = [(any(d['correct'][a] for a in actions),None,None,None) for d in ds]
    return result


def table(methods, counts=False):
    out = {}
    for a,rows in methods.items():
        out[a] = {'accuracy':statistics.mean(r[0] for r in rows),
                  'mean_seconds':statistics.mean(r[1] for r in rows) if rows[0][1] is not None else None,
                  'mean_tokens':statistics.mean(r[2] for r in rows) if rows[0][2] is not None else None}
        if a in ('see_or_think','ablation_total_only'):
            out[a]['actions'] = dict(Counter(r[3] for r in rows))
        if counts:
            out[a]['correct'] = sum(r[0] for r in rows)
    return out


def selection(annotations, members, excluded, per_type, types):
    groups = defaultdict(lambda:defaultdict(list))
    for r in annotations:
        vid, t = str(r['video ID']),r['Question Type']
        if t in types and vid in members and vid not in excluded:
            groups[t][vid].append(r)
    digest = lambda x:hashlib.sha256(x.encode()).hexdigest()
    buckets = {t:sorted([(vid,min(rs,key=lambda r:digest(f'holmes:question:{SEED}:{vid}:{r["Question ID"]}'))) for vid,rs in groups[t].items()],key=lambda pair:digest(f'holmes:source:{SEED}:{pair[0]}')) for t in types}
    selected, used, cursors, counts = [],set(),Counter(),Counter()
    while any(counts[t]<per_type for t in types):
        for t in types:
            if counts[t] == per_type:
                continue
            while buckets[t][cursors[t]][0] in used:
                cursors[t] += 1
            vid,r = buckets[t][cursors[t]]
            cursors[t] += 1
            selected.append(r)
            used.add(vid)
            counts[t] += 1
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,default=Path('/tmp/tekai324_deer/review4/see_or_think/runtime'))
    parser.add_argument('--metadata',type=Path,default=Path('/tmp/tekai324_deer/review4/holmes'))
    args = parser.parse_args()
    cfgpath = ROOT/'configs/review4_see_or_think.json'
    manifestpath = ROOT/'configs/review4_see_or_think_manifest.json'
    cfg,m,frozen,published = load(cfgpath),load(manifestpath),load(OUT/'frozen_policy.json'),load(OUT/'summary.json')
    assert cfg['protocol_version'] == 2 and cfg['analysis']['ltt']['epsilon'] == .03 and cfg['analysis']['ltt']['delta'] == .10
    for path,digest in cfg['source_sha256'].items():
        assert sha(ROOT/path) == digest, path
    assert sha(manifestpath) == cfg['manifest_sha256']
    assert sha(cfgpath) == frozen['protocol_sha256']
    assert sha(ROOT/'scripts/review4_see_or_think_analysis.py') == frozen['analysis_sha256']
    policysha = sha(OUT/'frozen_policy.json')
    assert policysha == load(OUT/'frozen_policy.sha256.json')['sha256'] == published['frozen_policy_sha256']
    files = {s:sorted(args.runtime.glob(f'{s}__shard[01].jsonl')) for s in ('dev','test')}
    raw = {s:read_rows(files[s]) for s in files}
    for s,n in (('dev',210),('test',126)):
        assert len(files[s]) == 2 and len(raw[s]) == n
        expected = {r['id']:r for r in m['rows'] if r['split'] == s}
        assert set(expected) == {r['id'] for r in raw[s]}
        assert len({r['source_group'] for r in raw[s]}) == n
        assert Counter(r['subject'] for r in raw[s]) == {t:n//7 for t in m['types']}
        for i,p in enumerate(files[s]):
            want = sorted(expected)[i::2]
            assert {r['id'] for r in read_rows([p])} == set(want)
        for r in raw[s]:
            row = expected[r['id']]
            assert all(r[k] == row[k] for k in ('split','source_group','subject'))
            assert r['gold'] == row['answer'] and r['model_input_gold_redacted']
            assert r['protocol_sha256'] == sha(cfgpath) and r['manifest_sha256'] == sha(manifestpath)
            assert r['model_revision'] == cfg['model']['revision'] and r['model_id'] == cfg['model']['id']
            assert r['frozen_policy_sha256'] == (policysha if s == 'test' else None)
            assert m['frozen_at'] < cfg['frozen_at'] < r['started_at'] < r['finished_at']
    assert max(r['finished_at'] for r in raw['dev']) < frozen['frozen_at'] < min(r['started_at'] for r in raw['test'])
    assert max(r['finished_at'] for r in raw['test']) < published['evaluated_at']
    for expected in frozen['dev_record_files']+published['test_record_files']:
        actual = args.runtime/Path(expected['path']).name
        assert sha(actual) == expected['sha256']
    # Verify original annotation split membership, exact outcome-blind sampling,
    # and recorded original-source exclusions, without invoking frozen helpers.
    import pyarrow.parquet as pq
    exclusions = set()
    for origin in m['source_exclusion_inputs']:
        p = Path(origin['path'])
        assert sha(p) == origin['sha256']
        if p.suffix == '.parquet':
            found = {str(r['videoID']) for r in pq.read_table(p).to_pylist()}
        elif 'mmvu' in p.name:
            found = {parse_qs(urlparse(r.get('youtube_url','')).query).get('v',[''])[0] for r in load(p)}-{''}
        else:
            found = {r.get('youtube_id','') for r in load(p)['rows']}
            found |= {r['source_group'].split(':',1)[1] for r in load(p)['rows'] if r.get('source_group','').startswith('youtube:')}
            found.discard('')
        assert len(found) == origin['sources']
        exclusions |= found
    assert len(exclusions) == m['excluded_original_youtube_ids']
    old = {r['youtube_id'] for r in load(ROOT/'configs/review4_holmes_manifest.json')['rows']}
    assert len(old) == m['existing_review4_holmes_sources_excluded'] == 140
    index = args.metadata/'zip_indexes/videos.zip.json'
    assert sha(index) == m['zip_index_sha256']
    members = {Path(r['filename']).stem for r in load(index)}
    sources = {}
    for s,annname in (('dev','train'),('test','test')):
        p = args.metadata/f'metadata/{annname}_Video-Holmes.json'
        assert sha(p) == m[f'{annname}_annotation_sha256']
        ann = load(p)
        annindex = {(str(r['video ID']),str(r['Question ID'])):r for r in ann}
        selected = selection(ann,members,exclusions|old,30 if s=='dev' else 18,m['types'])
        blind = [{k:v for k,v in r.items() if k not in ('Answer','Explanation')} for r in ann]
        selected_blind = selection(blind,members,exclusions|old,30 if s=='dev' else 18,m['types'])
        ids = lambda rs:[(str(r['video ID']),str(r['Question ID'])) for r in rs]
        assert ids(selected) == ids(selected_blind)
        manifestrows = [r for r in m['rows'] if r['split'] == s]
        assert ids(selected) == [(r['youtube_id'],r['id'].rsplit('_',1)[1]) for r in manifestrows]
        sources[s] = {r['youtube_id'] for r in manifestrows}
        for r in manifestrows:
            annrow = annindex[r['youtube_id'],r['id'].rsplit('_',1)[1]]
            assert r['answer'] == annrow['Answer'] and r['choices'] == annrow['Options'] and r['question'] == annrow['Question']
    assert not sources['dev'] & sources['test']
    assert not (sources['dev']|sources['test']) & (old|exclusions)
    ds = {s:[derive(r) for r in raw[s]] for s in raw}
    dev = ds['dev']
    B = max(ACTIONS[:3],key=lambda a:(statistics.mean(d['correct'][a] for d in dev),-statistics.mean(d['cost'][a] for d in dev)))
    assert B == frozen['reference_B'] == 'direct64'
    cal = load(OUT/'dev_calibration_table.json')
    calibration_audit = {}
    for family,sf,tf,pkey in (('main','perceptual_mi','aleatoric','policy'),('ablation_total_only','total','total','ablation_total_only_policy')):
        rows, chosen = calibration(dev,sf,tf,B,cfg['analysis']['grid'])
        close(rows,cal[family])
        close(chosen['policy'],frozen[pkey])
        firstfail = next(r for r in rows if r['valid'] is False)
        calibration_audit[family] = {'grid_size':len(rows),'valid_configs':sum(r['valid'] is True for r in rows),
                                   'first_nonrejection':firstfail,'selected':chosen}
    assert frozen['policy']['tau_see'] == '-inf'
    signals = {}
    for s,items in ds.items():
        signals[s] = {}
        for feature,action in (('perceptual_mi','direct64'),('total','direct64'),('aleatoric','fixed32')):
            label = [d['correct'][action] and not d['correct']['direct32'] for d in items]
            scores = [d['f'][feature] for d in items]
            signals[s][feature] = {'definition':f'{feature} ranks 1[{action} correct and direct32 wrong] versus all other sources',
                                  'n':len(items),'positive':sum(label),'negative':len(label)-sum(label),
                                  'auroc':auc(scores,label),'ci95':boot_auc(scores,label)}
    close(signals['dev']['perceptual_mi']['auroc'],frozen['dev_summary']['auroc_mi_direct64_beats_direct32'])
    close(signals['dev']['perceptual_mi']['ci95'],frozen['dev_summary']['auroc_ci95'])
    close(signals['dev']['total']['auroc'],frozen['dev_summary']['auroc_total_direct64_beats_direct32'])
    close(signals['dev']['aleatoric']['auroc'],frozen['dev_summary']['auroc_aleatoric_fixed32_beats_direct32'])
    meth = methods(ds['test'],frozen)
    close(table(meth),published['table'])
    comparisons = {}
    for key,expected in published['comparisons'].items():
        left,right = key.split('_vs_')
        a,b = meth[left],meth[right]
        diff = [x[0]-y[0] for x,y in zip(a,b)]
        sec = [x[1]-y[1] for x,y in zip(a,b)]
        actual = {'acc_diff':statistics.mean(diff),'acc_diff_ci95':boot_means(diff),
                  'seconds_diff':statistics.mean(sec),'seconds_diff_ci95':boot_means(sec,2000)}
        close(actual,expected)
        comparisons[key] = actual
    for typ,expected in published['per_type'].items():
        sub = [d for d in ds['test'] if d['subject'] == typ]
        actual = table(methods(sub,frozen))
        for row in actual.values():
            row.pop('actions',None)
        close(actual,expected)
    assert meth['see_or_think'] and all(row[3]=='direct64' for row in meth['see_or_think'])
    assert published['success'] is False
    extra_comps = {}
    for right in ('direct32','fixed32','full'):
        a,b = meth['direct64'],meth[right]
        diffs = [x[0]-y[0] for x,y in zip(a,b)]
        extra_comps[f'direct64_vs_{right}'] = {'acc_diff':statistics.mean(diffs),'acc_diff_ci95':boot_means(diffs),
                                              'gain':sum(x==1 for x in diffs),'harm':sum(x==-1 for x in diffs)}
    status = load(OUT/'status.json')
    assert status['stage'] == 'complete'
    assert sum(e['msg']=='policy frozen' for e in status['events']) == 1
    assert sum(e['msg']=='finished' for e in status['events']) == 1
    assert all(len(status['jobs'][s+str(i)]['launches']) == 1 for s in ('dev','test') for i in (0,1))
    smoke = load(OUT/'smoke_gpu.json')
    assert smoke['passed'] and smoke['protocol_sha256'] == sha(cfgpath)
    v1 = load(OUT/'smoke_gpu_attempt3_kvmask.json')
    assert not v1['passed'] and not v1['gates']['text_only_readout_differs']
    result = {'status':'pass_with_scientific_limitations','audit_script_sha256':sha(__file__),
              'scope':'Independent CPU recomputation; no new generations, fitting, policy changes or frozen-file writes.',
              'provenance':{'protocol_sha256':sha(cfgpath),'manifest_sha256':sha(manifestpath),'policy_sha256':policysha,
                            'frozen_source_hashes':cfg['source_sha256'],
                            'raw_files':[{'path':str(p),'sha256':sha(p)} for ps in files.values() for p in ps]},
              'checks':{'complete_exact_ids':True,'source_disjoint':True,'original_annotation_membership':True,
                        'outcome_blind_sampling_reproduced':True,'all_frozen_source_hashes':True,'raw_gold_final_parser_features_recomputed':True,
                        'before_test_freeze':True,'one_record_per_source':True,'ltt_full_tables_reproduced':True,
                        'all_published_test_tables_and_paired_CIs_reproduced':True,'v2_smoke_passed_v1_failed_preserved':True},
              'temporal':{'last_dev_finished':max(r['finished_at'] for r in raw['dev']),'policy_frozen_at':frozen['frozen_at'],
                          'first_test_started':min(r['started_at'] for r in raw['test']),'test_evaluated_at':published['evaluated_at'],
                          'one_evaluation_evidence':'One launch per test shard, unique complete raw IDs, one frozen-policy event/finished event and one published summary. This is artifact evidence, not proof that no unlogged inspection occurred.'},
              'split_counts':{s:{'n':len(rows),'types':dict(Counter(r['subject'] for r in rows))} for s,rows in raw.items()},
              'calibration':calibration_audit,'signals':signals,'test_primary':table(meth,True),
              'test_comparisons':comparisons,'test_direct64_side_comparisons':extra_comps,
              'dev_descriptive':table(methods(dev,frozen),True),
              'pooled336_descriptive':table(methods(dev+ds['test'],frozen),True),
              'router_test_overhead':{'direct32_base_seconds':statistics.mean(d['base'] for d in ds['test']),
                                      'full_and_two_view_probe_seconds':statistics.mean(d['probe'] for d in ds['test'])},
              'v1_negative':{'all_video_mask_max_abs_probability_differences':[r['text_readout_diff'] for r in v1['items']],
                             'interpretation':'This masking implementation did not remove visual evidence; not a general impossibility theorem for cache interventions.'},
              'limitations':['Frozen main policy always selects direct64; its equality with that baseline is deterministic, not learned uncertainty decomposition success.',
                             'Shared-GPU per-component composed seconds; fixed32 and V-MAP costs are offline replay estimates, not direct online latency measurements.',
                             'Generated token metric excludes most input/prefill work; router adds three readout tokens, not all extra FLOPs.',
                             'Test126 is primary; dev210+test126 pooling is descriptive and cannot be treated as independent prospective confirmation.',
                             'Each source supplies one question; per-type test n=18. No equivalence claim or general more-frames guarantee.',
                             'AUROC positive means only action-correct/direct32-wrong; negatives include both-correct and both-wrong. It does not measure net action utility or mutually exclusive perceptual/reasoning causes.',
                             'LTT implementation is reproduced; this audit does not establish all formal population-risk assumptions for same-dev feature thresholds, reference-baseline selection and ordering.',
                             'One-test-evaluation claim is supported by retained artifacts and launcher logic; unlogged past reads cannot be disproved.']}
    (OUT/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines = ['# See-or-Think 獨立 CPU 審核','','狀態：通過資料／重算一致性檢查；方法成功判準未達成。',
             '',f'- protocol `{sha(cfgpath)}`',f'- manifest `{sha(manifestpath)}`',f'- frozen policy `{policysha}`',
             '- dev210＋test126：無缺漏、無重複、來源互斥；重現官方 split、去重排除與移除答案後相同的抽樣結果。',
             '- 凍結 source hashes、raw hashes、gold／final parser、三個 routing features／diagnostics、成本及所有 test 表／配對 CI 均獨立重算一致。',
             '- 兩個 LTT family 各96設定，全表 p值與順序一致；main僅12設定通過，選定 tau_see=-inf，全部 direct64。',
             '- 政策凍結在最後 dev 完成後、第一 test 開始前；test raw均綁相同policy SHA。一次評估僅能依留存工件佐證。',
             '- 詳細數字／限制：`independent_audit.json`；對外摘要：`docs/SEE_OR_THINK_RESULTS.md`。','','所有限制與來源列於 JSON；沒有執行GPU、模型或重新選參。']
    (OUT/'independent_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':result['status'],'n_dev':len(dev),'n_test':len(ds['test']),
                      'direct64':result['test_primary']['direct64'],'router':result['test_primary']['see_or_think'],
                      'signals':signals,'side_comparisons':extra_comps},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
