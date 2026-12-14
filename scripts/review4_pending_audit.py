"""Independent CPU audit for the three finite pending GPU experiment groups.

No model generation, fitting, policy selection, or partial-quality publication.
Recomputes frozen readout decisions, exact online trunk fidelity and reported
score/cost/time tables before the report updater may snapshot new evidence.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import numpy as np

from common import ROOT, atomic_json
from review4_common import semantic_answer

OUT = ROOT / 'results/review4/pending_audit.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    data = Path(path).read_bytes()
    assert not data or data.endswith(b'\n'), 'Incomplete raw file cannot pass complete audit'
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def near(a, b):
    assert np.allclose(a, b, rtol=1e-10, atol=1e-11), (a, b)


def check_sources(cfg):
    for path, digest in cfg.get('source_sha256', {}).items():
        assert sha(ROOT / path) == digest, path


def dense(reference, policy):
    calls = inputs = 0
    mode = policy['mode']
    for cp in reference['checkpoints']:
        t = cp['thought_tokens']
        if mode == 'full' or (mode == 'fixed' and t != policy['budget']):
            continue
        if policy.get('allowed_checkpoints') is not None and t not in policy['allowed_checkpoints']:
            continue
        p = cp['neutral']
        calls += 1
        inputs += p['input_tokens']
        q = sorted(p['normalized_option_probs'], reverse=True)
        assert abs(sum(q) - 1) < 1e-5, 'Stored float32 option probabilities do not normalize'
        near(p['margin'], q[0] - q[1])
        index = 'ABCDEFGHIJ'.index(p['answer'])
        assert 0 <= index < len(q)
        assert p['normalized_option_probs'][index] >= q[0] - 1e-7, 'Readout contradicts stored float32 options'
        family = policy.get('score', 'raw')
        confidence = q[0] if family == 'normalized' else q[0] - q[1] if family == 'margin' else p['raw_confidence']
        stop = bool(p['valid']) and (mode == 'fixed' or confidence >= policy['threshold'])
        if stop:
            return {'answer': p['answer'], 'tokens': cp['total_tokens'] + calls,
                    'probe_input_tokens': inputs, 'probe_calls': calls}
    return {'answer': reference['final_answer'], 'tokens': reference['full_tokens'] + calls,
            'probe_input_tokens': inputs, 'probe_calls': calls}


def sparse(reference, policy):
    calls = inputs = 0
    for cp in reference['checkpoints']:
        if cp['thought_tokens'] not in policy['stages']:
            continue
        p = cp['neutral']
        calls += 1
        inputs += p['input_tokens']
        if p['valid'] and (cp['thought_tokens'] == policy['stages'][-1] or p['margin'] >= policy['early_margin']):
            return {'answer': p['answer'], 'tokens': cp['total_tokens'] + calls,
                    'probe_input_tokens': inputs, 'probe_calls': calls}
    return {'answer': reference['final_answer'], 'tokens': reference['full_tokens'] + calls,
            'probe_input_tokens': inputs, 'probe_calls': calls}


def online(record, reference, predicted):
    assert record['final_answer'] == predicted['answer']
    assert record['online_decode_tokens_including_probes'] == predicted['tokens']
    assert record['online_probe_input_tokens'] == predicted['probe_input_tokens']
    assert record['online_probe_calls'] == predicted['probe_calls']
    trunk_n = predicted['tokens'] - predicted['probe_calls']
    assert record.get('forced_prefix_tokens', 0) == 0
    assert len(record['token_ids']) == record['full_tokens'] == trunk_n
    assert record['token_ids'] == reference['token_ids'][:trunk_n]
    for name in ['frames', 'timestamps', 'frame_shape', 'video_grid_thw']:
        assert record[name] == reference[name], name
    assert record['model_input_gold_redacted']
    assert record['full_correct'] == (record['final_answer'] == record['gold'])
    assert record['elapsed_seconds'] > 0


def group_meta(summary_path, protocol_path, raw_path, n):
    return {'complete': True, 'audit_passed': True, 'summary_agreement_verified': True,
            'summary_path': summary_path, 'summary_sha256': sha(ROOT / summary_path),
            'protocol_path': protocol_path, 'protocol_sha256': sha(ROOT / protocol_path),
            'raw_files': [{'path': str(raw_path), 'sha256': sha(raw_path)}], 'n': n}


def audit_latency():
    sp = 'results/review4/hard_latency/summary.json'
    pp = 'configs/review4_holmes_latency.json'
    summary, cfg = load(ROOT / sp), load(ROOT / pp)
    assert summary['complete'] and summary['completed'] == summary['expected'] == 112
    assert summary['audit_passed'] and not summary['fidelity_failures']
    check_sources(cfg)
    raw = Path(summary['raw_path'])
    rows = read(raw)
    assert sha(raw) == summary['raw_sha256']
    key = lambda r: (r['id'], r['repeat'], r['method'])
    assert len(rows) == len({key(r) for r in rows}) == 112
    assert {key(r) for r in rows} == {key(r) for r in cfg['schedule']}
    native = sum([read(Path('/tmp/tekai324_deer/review4/holmes/runtime') / f'native32__shard{s}.jsonl') for s in [0, 1]], [])
    assert len(native) == len({r['id'] for r in native}) == 140
    refs = {r['id']: r for r in native}
    methods = {p['name']: p for p in cfg['methods']}
    assert len(summary['table']) == len(methods) == 4
    assert {r['method'] for r in summary['table']} == set(methods)
    assert summary['source_clusters'] == 14 and summary['repeats_per_source'] == 2
    by = {key(r): r for r in rows}
    for r in rows:
        assert r['config_sha256'] == sha(ROOT / pp)
        ref = refs[r['id']]
        assert r['gold'] == ref['gold'] and r['fidelity']['agrees']
        assert r['fidelity']['exact_generated_trunk_prefix_agrees']
        online(r, ref, dense(ref, methods[r['method']]))
    ids = [r['id'] for r in cfg['rows']]
    subjects = [r['subject'] for r in cfg['rows']]
    matrix = {m: np.asarray([[by[i, repeat, m]['elapsed_seconds'] for repeat in range(2)] for i in ids]) for m in methods}
    for i in ids:
        assert len({by[i, repeat, m]['physical_gpu'] for repeat in range(2) for m in methods}) == 1, 'Paired source moved across cards'
    rng = np.random.default_rng(cfg['seed'])
    pieces = []
    for typ in sorted(set(subjects)):
        ix = np.asarray([i for i, t in enumerate(subjects) if t == typ])
        pieces.append(ix[rng.integers(0, len(ix), (5000, len(ix)))])
    draws = np.concatenate(pieces, axis=1)
    full = matrix['full'].mean(axis=1)
    for reported in summary['table']:
        assert reported['sources'] == 14 and reported['repeats'] == 2 and reported['requests'] == 28
        values = matrix[reported['method']]
        near(reported['mean_seconds'], values.mean())
        near(reported['median_request_seconds'], np.median(values))
        near(reported['full_over_method_ratio'], full.mean() / values.mean())
        ratios = full[draws].mean(axis=1) / values.mean(axis=1)[draws].mean(axis=1)
        near(reported['source_type_stratified_ratio_95ci'], np.quantile(ratios, [.025, .975]))
    out = group_meta(sp, pp, raw, 112)
    out.update(sources=14, paired_repeats=2, exact_online_trunk_checks=112,
               bootstrap='5000 draws over14 source clusters within seven types; no request-level resampling')
    return out


def audit_eva():
    sp = 'results/review4/eva/summary.json'
    pp = 'configs/review4_holmes_eva.json'
    summary, cfg = load(ROOT / sp), load(ROOT / pp)
    check_sources(cfg)
    assert summary['complete'] and summary['completed'] == summary['expected'] == 140
    manifest = load(ROOT / 'configs/review4_holmes_manifest.json')
    assert sha(ROOT / 'configs/review4_holmes_manifest.json') == cfg['manifest_sha256']
    meta = {r['id']: r for r in manifest['rows']}
    expected_types = {'pooled'} | {r['subject'] for r in manifest['rows']}
    assert len(summary['table']) == len(expected_types) == 8
    assert {r['type'] for r in summary['table']} == expected_types
    raw = Path(summary['raw_path'])
    rows = read(raw)
    assert sha(raw) == summary['raw_sha256']
    assert len(rows) == len({r['id'] for r in rows}) == 140 and {r['id'] for r in rows} == set(meta)
    native = sum([read(Path('/tmp/tekai324_deer/review4/holmes/runtime') / f'native32__shard{s}.jsonl') for s in [0, 1]], [])
    native = {r['id']: r for r in native}
    for r in rows:
        src = meta[r['id']]
        assert r['gold'] == src['answer'] and r['protocol_sha256'] == sha(ROOT / pp)
        assert r['model_revision'] == cfg['revision'] and r['model_id'] == cfg['model_id']
        assert r['final_answer'] == semantic_answer(r['text'], src['choices'])
        assert r['full_correct'] == (r['final_answer'] == src['answer'])
        assert r['model_input_gold_redacted'] and r['temporal_prompt_verified'] and r['frames'] == 32
        assert r['timestamps'] == native[r['id']]['timestamps']
        assert r['cached_frames_sha256'] == native[r['id']]['cached_frames_sha256']
        assert len(r['token_ids']) == r['full_tokens']
        mode = bool(re.match(r'^\s*(?:<answer>|\\boxed\{|(?:\*\*)?(?:\([A-F]\)|[A-F](?=[.)/:\s]|$)))', r['text']))
        assert mode == r['native_direct']
    for tab in summary['table']:
        rr = [r for r in rows if tab['type'] == 'pooled' or meta[r['id']]['subject'] == tab['type']]
        assert len(rr) == tab['n']
        assert sum(r['full_correct'] for r in rr) == tab['correct']
        near(tab['accuracy'], tab['correct'] / len(rr))
        near(tab['output_tokens'], statistics.mean(r['full_tokens'] for r in rr))
        near(tab['prompt_tokens'], statistics.mean(r['prompt_tokens'] for r in rr))
        near(tab['native_direct_rate'], statistics.mean(r['native_direct'] for r in rr))
        assert tab['invalid_answers'] == sum(r['final_answer'] is None for r in rr)
        assert tab['truncated_n'] == sum(r['truncated'] for r in rr)
    out = group_meta(sp, pp, raw, 140)
    out.update(sources=140, frozen_collector_unchanged=True, actual_latency_claim=False)
    return out


def audit_mvp():
    sp = 'results/review4/mvp/summary.json'
    pp = 'configs/review4_mvp_runtime.json'
    summary, cfg = load(ROOT / sp), load(ROOT / pp)
    assert summary['complete'] and summary['completed'] == summary['expected'] == 192
    assert summary['audit_passed'] and summary['timing_complete'] and not summary['fidelity_failures']
    check_sources(cfg)
    manifest = load(ROOT / 'configs/review4_mvp_manifest.json')
    assert sha(ROOT / 'configs/review4_mvp_manifest.json') == cfg['manifest_sha256']
    meta = {r['id']: r for r in manifest['rows']}
    assert len(meta) == len({r['source_group'] for r in meta.values()}) == 48
    pair_ids = sorted({r['pair_group'] for r in meta.values()})
    assert len(pair_ids) == 24
    for pair in pair_ids:
        two = [r for r in meta.values() if r['pair_group'] == pair]
        assert len(two) == 2 and two[0]['question'] == two[1]['question'] and two[0]['choices'] == two[1]['choices']
        assert {r['answer'] for r in two} == {'A', 'B'}
    raw = Path(summary['raw_path'])
    rows = read(raw)
    assert sha(raw) == summary['raw_sha256']
    key = lambda r: (r['id'], r['profile'])
    assert len(rows) == len({key(r) for r in rows}) == 192
    assert {key(r) for r in rows} == {key(r) for r in cfg['schedule']}
    by = {key(r): r for r in rows}
    ids = sorted(meta)
    native = [by[i, 'native'] for i in ids]
    for r in rows:
        src = meta[r['id']]
        assert r['protocol_sha256'] == sha(ROOT / pp) and r['manifest_sha256'] == cfg['manifest_sha256']
        assert r['gold'] == src['answer'] and r['pair_group'] == src['pair_group']
        assert r['model_input_gold_redacted'] and r['frames'] == 32
        assert len(r['token_ids']) == r['full_tokens']
        if r['profile'].startswith('online'):
            pred = sparse(by[r['id'], 'native'], cfg['sparse_policy']) if r['profile'] == 'online_sparse8_32' else dense(by[r['id'], 'native'], {'mode': 'fixed', 'budget': 32})
            online(r, by[r['id'], 'native'], pred)
            assert r['fidelity']['agrees']
            assert r['timing_source'] == 'unchanged_DenseRunner_collect_synchronized_wall'
            near(r['elapsed_seconds'], r['diagnostic_wall_seconds'])
            assert r['outer_collect_seconds'] >= r['elapsed_seconds']
        else:
            assert r['final_answer'] == semantic_answer(r['text'], src['choices'])
        assert r['full_correct'] == (r['final_answer'] == src['answer'])
    predictions = {p['name']: [dense(r, p) for r in native] for p in cfg['policies']}
    predictions['dev_route_margin05'] = [dense(r, {'mode': 'confidence', 'score': 'margin', 'threshold': cfg['dev_route']['threshold'], 'allowed_checkpoints': [32]}) for r in native]
    predictions['sparse8_32'] = [sparse(r, cfg['sparse_policy']) for r in native]
    predictions['direct'] = [{'answer': by[i, 'direct']['final_answer'], 'tokens': by[i, 'direct']['full_tokens'], 'probe_input_tokens': 0} for i in ids]
    assert len(summary['table']) == len(predictions)
    assert {r['policy'] for r in summary['table']} == set(predictions)
    expected_differences = {(name, baseline) for name in predictions for baseline in ['full', 'fixed32', 'direct']}
    assert len(summary['paired_differences']) == len(expected_differences)
    assert {(r['policy'], r['reference']) for r in summary['paired_differences']} == expected_differences
    assert summary['profile_counts'] == {'native': 48, 'direct': 48, 'online_fixed32': 48, 'online_sparse8_32': 48}
    indices = [[j for j, i in enumerate(ids) if meta[i]['pair_group'] == pair] for pair in pair_ids]
    rng = np.random.default_rng(cfg['seed'])
    draws = rng.integers(0, 24, (5000, 24))
    correctness, joints = {}, {}
    for tab in summary['table']:
        assert tab['n'] == 48
        pred = predictions[tab['policy']]
        cc = np.asarray([p['answer'] == r['gold'] for p, r in zip(pred, native)], int)
        jj = np.asarray([int(cc[ix].all()) for ix in indices])
        correctness[tab['policy']], joints[tab['policy']] = cc, jj
        assert tab['correct'] == int(cc.sum()) and tab['both_correct_pairs'] == int(jj.sum())
        near(tab['accuracy'], cc.mean()); near(tab['pair_accuracy'], jj.mean())
        near(tab['mean_output'], statistics.mean(p['tokens'] for p in pred))
        near(tab['mean_probe_input'], statistics.mean(p['probe_input_tokens'] for p in pred))
        for reported, values in [(tab['member_accuracy_interval'], np.asarray([cc[ix].mean() for ix in indices])),
                                 (tab['joint_accuracy_interval'], jj)]:
            near(reported['mean'], values.mean())
            near(reported['pair_cluster_bootstrap95'], np.quantile(values[draws].mean(axis=1), [.025, .975]))
    for d in summary['paired_differences']:
        delta = correctness[d['policy']] - correctness[d['reference']]
        assert d['member_gains'] == int((delta > 0).sum()) and d['member_harms'] == int((delta < 0).sum())
        for reported, values in [(d['member_delta'], np.asarray([delta[ix].mean() for ix in indices])),
                                 (d['joint_delta'], joints[d['policy']] - joints[d['reference']])]:
            near(reported['mean'], values.mean())
            near(reported['pair_cluster_bootstrap95'], np.quantile(values[draws].mean(axis=1), [.025, .975]))
    for i in ids:
        assert by[i, 'online_fixed32']['physical_gpu'] == by[i, 'online_sparse8_32']['physical_gpu']
    times = {profile: np.asarray([np.mean([by[ids[j], profile]['elapsed_seconds'] for j in ix]) for ix in indices])
             for profile in ['online_fixed32', 'online_sparse8_32']}
    fixed, adapted = times['online_fixed32'], times['online_sparse8_32']
    timing = summary['timing']
    assert timing['pair_clusters'] == 24 and timing['members'] == 48 and timing['repeats'] == 1
    near(timing['fixed_mean_seconds'], fixed.mean()); near(timing['sparse_mean_seconds'], adapted.mean())
    near(timing['fixed_over_sparse_ratio'], fixed.mean() / adapted.mean())
    ratios = fixed[draws].mean(axis=1) / adapted[draws].mean(axis=1)
    near(timing['pair_cluster_ratio_bootstrap95'], np.quantile(ratios, [.025, .975]))
    out = group_meta(sp, pp, raw, 192)
    out.update(pair_clusters=24, members=48, exact_online_trunk_checks=96,
               paired_bootstrap='Both members resampled together,5000 draws over24 clusters')
    return out


def main():
    groups = {}
    for name, summary, audit in [('holmes_latency', 'hard_latency', audit_latency), ('eva', 'eva', audit_eva), ('mvp', 'mvp', audit_mvp)]:
        path = ROOT / 'results/review4' / summary / 'summary.json'
        if not path.exists() or not load(path).get('complete'):
            continue
        try:
            groups[name] = audit()
        except Exception as exc:
            groups[name] = {'complete': True, 'audit_passed': False, 'summary_agreement_verified': False,
                            'error': repr(exc), 'summary_path': str(path.relative_to(ROOT)), 'summary_sha256': sha(path)}
    value = {'version': 'review4_pending_v1', 'script_sha256': sha(__file__), 'updated_at': time.time(), 'groups': groups,
             'partial_quality_published': False, 'model_generation': False, 'policy_refitting': False}
    atomic_json(OUT, value)
    print(json.dumps(value, indent=2), flush=True)


if __name__ == '__main__':
    main()
