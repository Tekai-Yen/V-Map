"""Finite post-hoc answer-first simplification check; separate from frozen main timing."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import random
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path

from common import ROOT, atomic_json, config, regrade_mcq, repair_incomplete_tail
from round2_policy import replay_dense
from run_review3_latency import admission, append, cpu_online_smoke, fidelity, model_row, objsha, raw_lines, sha, unique

CFG = ROOT / 'configs/review3_auto_simple_latency.json'
OUT = ROOT / 'results/review3'
WORK = Path('/tmp/tekai324_deer/review3/latency/auto_simple')
STATUS = OUT / 'auto_simple_latency_status.json'
SUMMARY = OUT / 'auto_simple_latency_summary.json'
SEED = 2026121307
REFPATHS = ['results/round2/auto_f32__holdout.jsonl', 'results/external/auto_f32.jsonl', 'results/review3/nextqa_auto.jsonl']
SOURCES = ['scripts/run_review3_auto_simple_latency.py', 'scripts/run_review3_latency.py', 'scripts/round2_runtime.py',
           'scripts/run_round1.py', 'scripts/round2_policy.py', 'scripts/common.py', 'configs/round1.json', 'configs/round2.json',
           'configs/review3_direct.json', 'configs/review3_nextqa.json', 'results/round2/frozen_joint_selection.json'] + REFPATHS


def load(path):
    return json.loads(Path(path).read_text())


def refs():
    return unique([r for p in REFPATHS for r in raw_lines(ROOT / p)])


def cache_path(row):
    key = hashlib.sha256(f"{row['video_id']}:32:100352:12544".encode()).hexdigest()[:24]
    return Path('/tmp/tekai324_deer/frames') / (key + '.npz')


def key(row):
    return row['id'], row['repeat'], row['method']


def freeze():
    assert not CFG.exists(), 'Refusing to replace frozen post-hoc design'
    direct = load(ROOT / 'configs/review3_direct.json')
    candidates = [r for r in direct['rows'] if r['id'] not in direct['groups']['mmvu_development']]
    candidates += load(ROOT / 'configs/review3_nextqa.json')['rows']
    assert len(candidates) == len(unique(candidates)) == len(refs()) == 660
    rows = []
    for dataset in ['mmvu', 'tempcompass', 'videomme', 'nextqa']:
        rows += sorted([r for r in candidates if r['dataset'] == dataset],
            key=lambda r: hashlib.sha256(f"review3-auto-simple-posthoc-v1:{dataset}:{r['id']}".encode()).hexdigest())[:3]
    assert len({r['source_group'] for r in rows}) == 12
    ours = copy.deepcopy(load(ROOT / 'results/round2/frozen_joint_selection.json')['selection']['auto_f32']['policy'])
    ours['name'] = 'frozen_conditional_prefix'
    methods = [{'name': 'closed_box097', 'gate': 'box', 'mode': 'full', 'gate_threshold': .97}, ours,
               {'name': 'box0', 'gate': 'box', 'mode': 'full', 'gate_threshold': 0.},
               {'name': 'label0', 'gate': 'label', 'mode': 'full', 'gate_threshold': 0.}]
    schedule = []
    for row in rows:
        seed = int(hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()[:16], 16)
        order = [p['name'] for p in methods]
        random.Random(seed).shuffle(order)
        for repeat in range(2):
            rotated = order[repeat:] + order[:repeat]
            schedule += [{'id': row['id'], 'repeat': repeat, 'method': name, 'order_seed': seed, 'order_position': j} for j, name in enumerate(rotated)]
    warm = next(r for r in direct['rows'] if r['id'] in direct['groups']['mmvu_development'])
    atomic_json(CFG, {'frozen_at': time.time(), 'scope': 'NEW post-hoc descriptive actual online check after existing four-dataset outcomes and simpler-control replay were inspected; not prospective and not a new primary.',
        'sampling': 'First 3 per dataset ranked only by SHA256(review3-auto-simple-posthoc-v1:dataset:id); no outcome/cost based sample selection.',
        'rows': rows, 'warmup_row': warm, 'methods': methods, 'schedule': schedule, 'repeats': 2, 'expected_requests': 96,
        'max_seconds': 1800, 'max_attempts_per_row': 2, 'seed': SEED,
        'model': load(ROOT / 'configs/round2.json')['models']['videoauto'],
        'frames': 32, 'max_pixels': 100352, 'min_pixels': 12544, 'max_new_tokens': 2048,
        'checkpoints': [0, 8, 16, 32, 64, 128, 256, 512], 'max_gpu_memory_fraction': .24, 'shared_min_free_mib': 40960,
        'sources_sha256': {p: sha(ROOT / p) for p in SOURCES},
        'cached_frames': {r['id']: {'path': str(cache_path(r)), 'sha256': sha(cache_path(r))} for r in rows + [warm]},
        'timing': 'Existing cached-frame read + processor/H2D + prefill + actual online decode + only required probes; excludes model load, downloads, warmup, raw-video first decode, GPU audits and writes.',
        'execution': 'Predeclared source-paired shared-deployment measurement. Shared observations cannot establish isolated intrinsic speedup. Observed-clean endpoint audits reported separately.',
        'publication_gate': 'All 12 distinct sources x 2 repeats x 4 methods on one physical card, exactly once.',
        'bootstrap': '4000 source-cluster resamples stratified by 4 datasets; retain both repeats/all methods; reference closed_box097.'})
    print('FROZEN', sha(CFG))


def verify(cfg):
    assert cfg['expected_requests'] == len(cfg['schedule']) == 96
    assert len(cfg['rows']) == len(unique(cfg['rows'])) == len({r['source_group'] for r in cfg['rows']}) == 12
    assert Counter(r['dataset'] for r in cfg['rows']) == {'mmvu': 3, 'tempcompass': 3, 'videomme': 3, 'nextqa': 3}
    for p, digest in cfg['sources_sha256'].items():
        assert sha(ROOT / p) == digest, f'Frozen source drift: {p}'
    for ident, cache in cfg['cached_frames'].items():
        assert sha(cache['path']) == cache['sha256'], ident


def cpu_audit():
    import numpy as np
    cfg = load(CFG)
    verify(cfg)
    allrefs = refs()
    assert len(allrefs) == 660
    tables = []
    for policy in cfg['methods']:
        predictions = [(replay_dense(regrade_mcq(r), policy), regrade_mcq(r)) for r in allrefs.values()]
        tables.append({'method': policy['name'], 'n': 660,
            'accuracy': sum(p['answer'] == r['gold'] for p, r in predictions) / 660,
            'mean_output_tokens_including_probes': sum(p['tokens'] for p, r in predictions) / 660,
            'harms_vs_full': sum(r['full_correct'] and p['answer'] != r['gold'] for p, r in predictions),
            'gains_vs_full': sum(not r['full_correct'] and p['answer'] == r['gold'] for p, r in predictions)})
    for row in cfg['rows']:
        ref = allrefs[row['id']]
        with np.load(cfg['cached_frames'][row['id']]['path']) as cache:
            assert list(cache['frames'].shape) == ref['frame_shape']
            assert cache['timestamps'].tolist() == ref['timestamps']
            assert float(cache['fps']) == ref['fps']
        assert model_row(row) == model_row({**row, 'answer': 'POISON', 'original_answer': 'POISON', 'gold': 'POISON'})
        for policy in cfg['methods']:
            a = replay_dense(regrade_mcq(ref), policy)
            b = replay_dense({**regrade_mcq(ref), 'gold': 'POISON', 'full_correct': 'POISON'}, policy)
            assert a == b
    unique(cfg['schedule'], key)
    smoke = cpu_online_smoke()
    result = {'passed': True, 'updated_at': time.time(), 'gpu_execution': False, 'config_sha256': sha(CFG),
        'script_sha256': sha(__file__), 'cached_sources_checked': 12, 'gold_poison_invariant': True,
        'existing_660_posthoc_replay': tables, 'unchanged_online_decoder_cpu_smoke': smoke,
        'actual_measured_fidelity': 'pending GPU execution'}
    atomic_json(OUT / 'auto_simple_latency_cpu_audit.json', result)
    atomic_json(OUT / 'auto_simple_latency_ready.json', {'ready': True, 'script_sha256': sha(__file__), 'config_sha256': sha(CFG),
        'cpu_audit_sha256': sha(OUT / 'auto_simple_latency_cpu_audit.json'), 'expected_requests': 96,
        'command': '/tmp/tekai324_deer/env/bin/python scripts/run_review3_auto_simple_latency.py --gpu N',
        'max_seconds': 1800, 'scope': cfg['scope'], 'raw_directory': str(WORK)})
    print(json.dumps(result))


def checked_records(cfg):
    rows = raw_lines(WORK / 'records.jsonl')
    found = unique(rows, key)
    expected = {key(s) for s in cfg['schedule']}
    assert set(found) <= expected
    assert len({r['physical_gpu'] for r in rows}) <= 1
    for r in rows:
        assert r['config_sha256'] == sha(CFG) and r['script_sha256'] == sha(__file__)
        assert r['elapsed_seconds'] > 0
        assert r['gpu_audit_before']['physical_gpu'] == r['gpu_audit_after']['physical_gpu'] == r['physical_gpu']
    return found, expected


def cohort(cfg, bykey, ids):
    import numpy as np
    if not ids:
        return {'source_clusters': 0, 'requests_per_method': 0, 'table': []}
    methods = cfg['methods']
    vals = np.array([[[bykey[(i, rep, p['name'])]['elapsed_seconds'] for p in methods] for rep in range(2)] for i in ids])
    meta = unique(cfg['rows'])
    strata = [[j for j, i in enumerate(ids) if meta[i]['dataset'] == ds] for ds in ['mmvu', 'tempcompass', 'videomme', 'nextqa']]
    drawstats = []
    if all(len(s) >= 2 for s in strata):
        rng = np.random.default_rng(SEED)
        for _ in range(4000):
            ix = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
            x = vals[ix].reshape(-1, len(methods))
            mean = x.mean(0)
            drawstats.append(np.stack([mean, np.median(x, axis=0), np.quantile(x, .95, axis=0), mean[0] / mean]))
        drawstats = np.array(drawstats)
    flat = vals.reshape(-1, len(methods))
    table = []
    for j, policy in enumerate(methods):
        rr = [bykey[(i, rep, policy['name'])] for i in ids for rep in range(2)]
        result = {'method': policy['name'], 'source_clusters': len(ids), 'requests': len(rr),
            'mean_seconds': float(flat[:, j].mean()), 'median_seconds': float(np.median(flat[:, j])), 'p95_seconds': float(np.quantile(flat[:, j], .95)),
            'speed_ratio_closed_box097_over_method': float(flat[:, 0].mean() / flat[:, j].mean()),
            'accuracy_in_timing_subset': sum(r['full_correct'] for r in rr) / len(rr),
            'mean_output_tokens_including_probes': sum(r['online_decode_tokens_including_probes'] for r in rr) / len(rr),
            'mean_probe_input_tokens': sum(r['online_probe_input_tokens'] for r in rr) / len(rr),
            'mean_probe_calls': sum(r['online_probe_calls'] for r in rr) / len(rr)}
        if len(drawstats):
            for k, label in enumerate(['mean_seconds', 'median_seconds', 'p95_seconds', 'speed_ratio_closed_box097_over_method']):
                result[label + '_cluster_bootstrap_95ci'] = np.quantile(drawstats[:, k, j], [.025, .975]).tolist()
        table.append(result)
    return {'source_clusters': len(ids), 'requests_per_method': len(ids) * 2, 'table': table}


def summarize():
    cfg = load(CFG)
    verify(cfg)
    bykey, expected = checked_records(cfg)
    result = {'complete': set(bykey) == expected, 'completed': len(bykey), 'expected': 96, 'config_sha256': sha(CFG),
              'script_sha256': sha(__file__), 'updated_at': time.time(), 'scope': cfg['scope'], 'measurement': cfg['timing'],
              'execution': cfg['execution'], 'raw_records': str(WORK / 'records.jsonl')}
    if result['complete']:
        ids = [r['id'] for r in cfg['rows']]
        clean = [i for i in ids if all(bykey[(i, rep, p['name'])]['gpu_clean_observed'] for rep in range(2) for p in cfg['methods'])]
        result['all_matched_shared_deployment_cohort'] = cohort(cfg, bykey, ids)
        result['all_observed_clean_cohort'] = cohort(cfg, bykey, clean)
        result['fidelity'] = {'checked': len(bykey), 'mismatches': sum(not r['replay_fidelity']['agrees'] for r in bykey.values()), 'pending': 0}
        result['audit_passed'] = result['fidelity']['mismatches'] == 0
        result['scoring_versions'] = sorted({r['scoring_version'] for r in bykey.values()})
        result['physical_gpu'] = next(iter(bykey.values()))['physical_gpu']
    atomic_json(SUMMARY, result)
    return result


def run(gpu):
    cfg = load(CFG)
    verify(cfg)
    ready = load(OUT / 'auto_simple_latency_ready.json')
    assert ready['ready'] and ready['script_sha256'] == sha(__file__) and ready['config_sha256'] == sha(CFG)
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / 'runner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    repair_incomplete_tail(WORK / 'records.jsonl')
    bykey, expected = checked_records(cfg)
    if set(bykey) == expected:
        return summarize()
    if bykey:
        assert {r['physical_gpu'] for r in bykey.values()} == {int(gpu)}
    admit = admission(gpu, cfg)
    session = WORK / 'session.json'
    if not session.exists():
        atomic_json(session, {'deadline': time.time() + 1800, 'physical_gpu': int(gpu), 'config_sha256': sha(CFG)})
    deadline = load(session)['deadline']
    assert time.time() < deadline and load(session)['physical_gpu'] == int(gpu)
    atomic_json(STATUS, {'stage': 'loading_model', 'pid': os.getpid(), 'physical_gpu': int(gpu), 'completed': len(bykey), 'expected': 96, 'admission': admit, 'updated_at': time.time()})
    (WORK / 'frames').mkdir(exist_ok=True)
    for cache in cfg['cached_frames'].values():
        src = Path(cache['path'])
        link = WORK / 'frames' / src.name
        if not link.exists():
            link.symlink_to(src)
        assert link.resolve() == src.resolve()
    from round2_runtime import DenseRunner
    from round2_timing import gpu_audit
    from run_round1 import sync_time
    model = cfg['model']
    rcfg = {**config(), 'model_id': model['id'], 'model_path': model['path'], 'processor_path': model.get('processor_path', model['path']),
            'storage': str(WORK), 'frames': 32, 'max_pixels': 100352, 'min_pixels': 12544, 'answer_format': 'boxed',
            'max_new_tokens': 2048, 'checkpoints': cfg['checkpoints'], 'max_gpu_memory_fraction': .24}
    runner = DenseRunner(rcfg)
    for policy in cfg['methods']:
        assert time.time() < deadline
        runner.collect(model_row(cfg['warmup_row']), policy=policy, collect_probes=policy['mode'] != 'full')
    allrefs = refs()
    rows = unique(cfg['rows'])
    methods = unique(cfg['methods'], lambda p: p['name'])
    errors_path = WORK / 'errors.jsonl'
    repair_incomplete_tail(errors_path)
    attempts = Counter()
    for err in raw_lines(errors_path):
        attempts[key(err)] = max(attempts[key(err)], err['attempt'])
    for step in cfg['schedule']:
        k = key(step)
        if k in bykey:
            continue
        policy = methods[step['method']]
        while k not in bykey and attempts[k] < 2:
            assert time.time() < deadline, 'Finite 30min budget exhausted'
            try:
                before = gpu_audit()
                start = sync_time()
                rec = runner.collect(model_row(rows[step['id']]), policy=policy, collect_probes=policy['mode'] != 'full')
                elapsed = sync_time() - start
                after = gpu_audit()
                rec.update(gold=rows[step['id']]['answer'], full_correct=rec['final_answer'] == rows[step['id']]['answer'])
                rec = regrade_mcq(rec)
                ref = {**regrade_mcq(allrefs[step['id']]), '_raw_reference_sha256': objsha(allrefs[step['id']])}
                for f in ['frames', 'frame_shape', 'timestamps', 'video_grid_thw']:
                    assert rec[f] == ref[f], (step['id'], f)
                rec.update({**step, 'elapsed_seconds': elapsed, 'physical_gpu': int(gpu), 'config_sha256': sha(CFG), 'script_sha256': sha(__file__),
                    'model_id': model['id'], 'model_revision': model['revision'], 'model_input_gold_redacted': True,
                    'gpu_audit_before': before, 'gpu_audit_after': after, 'gpu_clean_observed': bool(before['clean_observed'] and after['clean_observed']),
                    'scope': cfg['scope'], 'ProbeIO': {'calls': rec['online_probe_calls'], 'forwarded_input_tokens': rec['online_probe_input_tokens'], 'readout_output_tokens': rec['online_probe_calls']}})
                assert before['physical_gpu'] == after['physical_gpu'] == int(gpu)
                assert policy['mode'] != 'full' or rec['online_probe_calls'] == 0
                rec['replay_fidelity'] = fidelity(rec, ref, policy)
                append(WORK / 'records.jsonl', rec)
                bykey[k] = rec
                atomic_json(STATUS, {'stage': 'collecting', 'pid': os.getpid(), 'physical_gpu': int(gpu), 'completed': len(bykey), 'expected': 96, 'updated_at': time.time(), 'last_id': step['id'], 'method': step['method']})
                print(len(bykey), '/96', step['id'], step['method'], elapsed, flush=True)
            except Exception as exc:
                attempts[k] += 1
                append(errors_path, {**step, 'attempt': attempts[k], 'error': repr(exc), 'traceback': traceback.format_exc(), 'time': time.time()})
        assert k in bykey, f'Two-attempt limit exhausted: {k}'
    result = summarize()
    assert result['complete']
    atomic_json(STATUS, {'stage': 'complete', 'pid': os.getpid(), 'physical_gpu': int(gpu), 'completed': 96, 'expected': 96, 'updated_at': time.time()})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--cpu-audit', action='store_true')
    p.add_argument('--summarize', action='store_true')
    p.add_argument('--gpu', choices=['0', '1', '2', '3', '4', '5'])
    args = p.parse_args()
    if args.freeze:
        freeze()
    elif args.cpu_audit:
        cpu_audit()
    elif args.summarize:
        print(json.dumps(summarize()))
    else:
        assert args.gpu
        assert os.environ.get('CUDA_VISIBLE_DEVICES', args.gpu) == args.gpu
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
        try:
            print(json.dumps(run(args.gpu)))
        except BaseException as exc:
            atomic_json(STATUS, {'stage': 'failed', 'pid': os.getpid(), 'physical_gpu': int(args.gpu), 'error': repr(exc), 'updated_at': time.time()})
            raise
