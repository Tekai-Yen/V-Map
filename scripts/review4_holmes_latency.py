"""Frozen 14-source paired actual-online Holmes timing and replay fidelity.

Never launches from another script. Root allocates an admitted physical GPU.
All raw responses/logs/cache live under /tmp; only complete audited timing is
published. Repeats are not independent sources. Shared deployment is explicit.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review4/hard_latency'
WORK = Path('/tmp/tekai324_deer/review4/holmes_latency')
CFG = ROOT / 'configs/review4_holmes_latency.json'
DESIGN = OUT / 'design_frozen.json'
MANIFEST = ROOT / 'configs/review4_holmes_manifest.json'
MAIN_PROTOCOL = ROOT / 'configs/review4_holmes_runtime.json'
SOURCES = ['scripts/review4_holmes_latency.py', 'scripts/review4_runtime.py',
           'scripts/review4_common.py', 'scripts/review4_headroom.py',
           'scripts/run_round1.py', 'scripts/common.py', 'scripts/round2_policy.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith('\n'):
        text = text.rsplit('\n', 1)[0] if '\n' in text else ''
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def frame_path(row):
    signature = f'{row["video_id"]}:32:100352:12544'
    return Path('/tmp/tekai324_deer/frames') / (hashlib.sha256(signature.encode()).hexdigest()[:24] + '.npz')


def freeze():
    if CFG.exists():
        return verify()
    assert not (WORK / 'records.jsonl').exists()
    design, main, manifest = load(DESIGN), load(MAIN_PROTOCOL), load(MANIFEST)
    by_id = {r['id']: r for r in manifest['rows']}
    assert design['manifest_sha256'] == sha(MANIFEST) == main['manifest_sha256']
    assert design['source_n'] == len(design['source_ids']) == len(set(design['source_ids'])) == 14
    assert Counter(by_id[i]['subject'] for i in design['source_ids']) == {t: 2 for t in manifest['types']}
    assert design['warmup_id'] not in design['source_ids']
    route = load(ROOT / 'results/review4/headroom/route_frozen.json')['selected']['policy']
    assert route == {'name': 'route_margin0.5', 'mode': 'route32', 'threshold': .5,
                     'probe_t0': False, 'continue_on_disagreement': False}
    methods = [{'name': 'full', 'gate': 'none', 'mode': 'full'},
               {'name': 'fixed32', 'gate': 'none', 'mode': 'fixed', 'budget': 32},
               {'name': 'V-MAP075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75},
               {'name': 'route_margin0.5', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .5, 'allowed_checkpoints': [32]}]
    caches = {}
    for id in design['source_ids'] + [design['warmup_id']]:
        row = by_id[id]
        marker = load(Path('/tmp/tekai324_deer/review4/holmes/ready') / (id + '.json'))
        view = marker['cached_frames']['32']
        assert marker['manifest_sha256'] == sha(MANIFEST) and marker['archive_crc_verified']
        assert Path(view['path']) == frame_path(row) and sha(view['path']) == view['sha256']
        caches[id] = view
    cfg = {'frozen_at': time.time(), 'design_sha256': sha(DESIGN), 'main_protocol_sha256': sha(MAIN_PROTOCOL),
           'manifest_sha256': sha(MANIFEST), 'route_frozen_sha256': main['route_frozen_sha256'],
           'source_sha256': {p: sha(ROOT / p) for p in SOURCES}, 'methods': methods,
           'rows': [by_id[id] for id in design['source_ids']], 'warmup_row': by_id[design['warmup_id']],
           'schedule': design['schedule'], 'repeats': 2, 'expected_requests': 112,
           'cached_frames': caches, 'model': main['models']['videor1'],
           'checkpoints': main['checkpoints'], 'max_new_tokens': main['max_new_tokens'],
           'max_pixels': main['max_pixels'], 'min_pixels': main['min_pixels'], 'frames': 32,
           'max_gpu_memory_fraction': .24, 'min_free_mib': 40960, 'max_seconds': 2700,
           'max_attempts': 2, 'seed': design['seed'],
           'scope': 'Actual online source-paired randomized method order, shared deployment; selection is outcome-blind. Not a new quality subset or isolated hardware speed guarantee.',
           'measurement': 'Cached-frame load + processor/H2D + visual prefill + trunk decode + only required probes. Excludes model load, raw-video decoding, downloads, warmup, GPU audits and writes.',
           'repeat_unit': '14 source clusters, two repeats per source/method; source-type-stratified bootstrap, not112 independent sources.',
           'complete_gate': '112 exact unique request keys; all full/direct readout/tokens/probe costs match completed native32 reference; no mismatched outputs discarded.',
           'reference_requirement': 'All140 native32 rows must exist before GPU loading; never partial-reference comparison.'}
    save(CFG, cfg)
    return cfg


def verify():
    cfg = load(CFG)
    for path, digest in cfg['source_sha256'].items():
        assert sha(ROOT / path) == digest, f'Latency frozen source drift: {path}'
    assert sha(DESIGN) == cfg['design_sha256']
    assert sha(MANIFEST) == cfg['manifest_sha256'] and sha(MAIN_PROTOCOL) == cfg['main_protocol_sha256']
    for view in cfg['cached_frames'].values():
        assert sha(view['path']) == view['sha256']
    return cfg


def key(row):
    return row['id'], int(row['repeat']), row['method']


def references(cfg):
    store = Path('/tmp/tekai324_deer/review4/holmes/runtime')
    rows = sum([read(store / f'native32__shard{s}.jsonl') for s in range(2)], [])
    assert len(rows) == len({r['id'] for r in rows}) == 140, 'Wait for complete native32 reference'
    by_id = {r['id']: r for r in rows}
    assert set(by_id) == {r['id'] for r in load(MANIFEST)['rows']}
    assert all(r['protocol_sha256'] == cfg['main_protocol_sha256'] for r in rows)
    return by_id


def fidelity(record, reference, policy):
    from round2_policy import replay_dense
    expected = replay_dense(reference, policy)
    observed = [record['final_answer'], record['online_decode_tokens_including_probes'],
                record['online_probe_input_tokens'], record['online_probe_calls']]
    target = [expected['answer'], expected['tokens'], expected['probe_input_tokens'], expected['probe_calls']]
    # Native readout tokens are not appended to the trunk. Every actually
    # generated trunk token must match the diagnostic reference prefix, not
    # merely its final answer and length. This directly checks cache rollback.
    expected_trunk_n = expected['tokens'] - expected['probe_calls']
    actual_trunk = record['token_ids']
    reference_prefix = reference['token_ids'][:expected_trunk_n]
    trunk_agrees = len(actual_trunk) == expected_trunk_n and actual_trunk == reference_prefix
    token_sha = lambda ids: hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    return {'agrees': observed == target and trunk_agrees, 'observed': observed, 'reference': target,
            'exact_generated_trunk_prefix_agrees': trunk_agrees,
            'observed_trunk_sha256': token_sha(actual_trunk), 'reference_prefix_sha256': token_sha(reference_prefix)}


def cpu_audit():
    cfg = verify()
    from review4_headroom import replay_route
    from round2_policy import replay_dense
    expected = {(r['id'], repeat, m['name']) for r in cfg['rows'] for repeat in range(2) for m in cfg['methods']}
    assert len(cfg['schedule']) == len({key(r) for r in cfg['schedule']}) == len(expected) == 112
    assert {key(r) for r in cfg['schedule']} == expected
    assert set(Counter(r['method'] for r in cfg['schedule']).values()) == {28}
    route_policy = next(m for m in cfg['methods'] if m['name'] == 'route_margin0.5')
    route = load(ROOT / 'results/review4/headroom/route_frozen.json')['selected']['policy']
    paths = ['results/round2/videor1_f32__development.jsonl', 'results/round2/videor1_f32__holdout.jsonl',
             'results/external/videor1_f32.jsonl', 'results/review3/nextqa_native.jsonl']
    rows = sum([read(ROOT / p) for p in paths], [])
    checks = 0
    for row in rows:
        a, b = replay_dense(row, route_policy), replay_route(row, route)
        assert (a['answer'], a['tokens'], a['probe_input_tokens'], a['probe_calls']) == (b['answer'], b['output'], b['probe_input'], b['probe_calls'])
        # Scheduled online behavior never sees future checkpoints: policy only
        # permits a t32 branch; full consumes zero probes.
        assert route_policy['allowed_checkpoints'] == [32]
        checks += 1
    result = {'passed': True, 'gpu_launched': False, 'config_sha256': sha(CFG),
              'script_sha256': sha(__file__), 'source_schedule_complete_and_unique': True,
              'sources': 14, 'repeats': 2, 'methods': 4, 'requests': 112,
              'route_standard_policy_equivalence_examples': checks,
              'model_gold_redaction': 'Model row blanks answer; gold restored only after collect.',
              'command': '/tmp/tekai324_deer/env/bin/python scripts/review4_holmes_latency.py --gpu N',
              'launch_constraint': 'Root must explicitly release/admit GPU first; no background launch here.'}
    save(OUT / 'cpu_audit.json', result)
    save(OUT / 'ready.json', {**result, 'ready': True, 'native32_reference_must_be_complete': True})
    return result


def gpu_audit(gpu):
    text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    uuid, free, util = [x.strip() for x in text.strip().split(',')]
    processes, unknown = [], False
    try:
        text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits'], text=True)
        for line in text.splitlines():
            cells = [x.strip() for x in line.split(',')]
            if len(cells) >= 4 and cells[0] == uuid:
                processes.append({'pid': int(cells[1]), 'name': cells[2], 'used_mib': cells[3]})
    except Exception:
        unknown = True
    return {'physical_gpu': gpu, 'uuid': uuid, 'free_mib': int(free), 'utilization': int(util),
            'processes': processes, 'process_query_unknown': unknown,
            'observed_clean': not unknown and all(p['pid'] == os.getpid() for p in processes), 'at': time.time()}


def run(gpu):
    import fcntl
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = verify()
    refs = references(cfg)  # require complete offline reference before model load
    methods = {p['name']: p for p in cfg['methods']}
    expected = {key(r) for r in cfg['schedule']}
    raw_path, error_path = WORK / 'records.jsonl', WORK / 'errors.jsonl'
    from common import config, repair_incomplete_tail
    repair_incomplete_tail(raw_path)
    repair_incomplete_tail(error_path)
    existing = read(raw_path)
    assert len(existing) == len({key(r) for r in existing})
    done = {key(r) for r in existing}
    assert done <= expected
    deadline = time.time() + cfg['max_seconds']
    def state(stage, **extra):
        save(OUT / 'status.json', {'stage': stage, 'pid': os.getpid(), 'gpu': gpu,
              'config_sha256': sha(CFG), 'completed': len(done), 'expected': 112,
              'deadline': deadline, 'updated_at': time.time(), **extra})
    state('admission')
    policy = load(ROOT / 'configs/review3_resource_policy.json')
    assert gpu in policy['allowed_physical_gpus'] and gpu not in policy['forbidden_physical_gpus']
    observations = []
    for i in range(2):
        if i:
            time.sleep(20)
        a = gpu_audit(gpu)
        assert a['free_mib'] >= cfg['min_free_mib'], 'Insufficient admitted free memory'
        observations.append(a)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    from review4_runtime import DenseRunner
    from review4_common import regrade
    from run_round1 import sync_time
    model = cfg['model']
    rcfg = {**config(), 'storage': '/tmp/tekai324_deer', 'model_id': model['id'], 'model_path': model['path'],
            'processor_path': model.get('processor_path', model['path']), 'frames': 32,
            'max_pixels': cfg['max_pixels'], 'min_pixels': cfg['min_pixels'], 'max_new_tokens': cfg['max_new_tokens'],
            'checkpoints': cfg['checkpoints'], 'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction'],
            'answer_format': 'answer_tag', 'prompt_mode': None}
    state('loading_model', admission=observations)
    runner = DenseRunner(rcfg)
    def model_row(row):
        value = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
        value.update(answer='', split='frozen_review4_transfer')
        return value
    warmup_rows = []
    for p in cfg['methods']:
        assert time.time() < deadline, 'Deadline in warmup'
        record = runner.collect(model_row(cfg['warmup_row']), policy=p, collect_probes=p['mode'] != 'full')
        warmup_rows.append({'method': p['name'], 'id': cfg['warmup_row']['id'], 'tokens': record['full_tokens'], 'at': time.time()})
    save(WORK / 'warmup.json', {'excluded_from_timing': True, 'requests': warmup_rows})
    rows = {r['id']: r for r in cfg['rows']}
    attempts = Counter()
    for error in read(error_path):
        attempts[key(error)] += 1
    for step in cfg['schedule']:
        request_key = key(step)
        if request_key in done:
            continue
        assert time.time() < deadline, 'Bounded45min elapsed; partial raw preserved'
        p, row = methods[step['method']], rows[step['id']]
        state('collecting', current=step)
        while request_key not in done:
            assert attempts[request_key] < cfg['max_attempts'], 'Finite retry budget exhausted'
            try:
                before = gpu_audit(gpu)
                started = sync_time()
                record = runner.collect(model_row(row), policy=p, collect_probes=p['mode'] != 'full')
                elapsed = sync_time() - started
                after = gpu_audit(gpu)
                record.update(gold=row['answer'])
                record = regrade(record, row['choices'])
                record.update({**step, 'physical_gpu': gpu, 'model_input_gold_redacted': True,
                       'config_sha256': sha(CFG), 'elapsed_seconds': elapsed,
                       'gpu_audit_before': before, 'gpu_audit_after': after,
                       'observed_clean': before['observed_clean'] and after['observed_clean'],
                       'measurement': cfg['measurement'], 'measured_at': time.time(),
                       'model_id': model['id'], 'model_revision': model['revision']})
                for field in ['frames', 'timestamps', 'frame_shape', 'video_grid_thw']:
                    assert record[field] == refs[row['id']][field], f'Input mismatch {field}'
                record['fidelity'] = fidelity(record, refs[row['id']], p)
                # Preserve every successful response, including fidelity failure.
                # Do not retry mismatches until a matching answer appears.
                with raw_path.open('a') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush(); os.fsync(stream.fileno())
                done.add(request_key)
                print('HOLMES_LATENCY', len(done), '/112', step, 'seconds', elapsed, 'fidelity', record['fidelity']['agrees'], flush=True)
            except Exception as error:
                attempts[request_key] += 1
                with error_path.open('a') as stream:
                    stream.write(json.dumps({**step, 'attempt': attempts[request_key], 'error': repr(error), 'traceback': traceback.format_exc(), 'at': time.time()}) + '\n')
                torch.cuda.empty_cache()
                if attempts[request_key] >= cfg['max_attempts']:
                    raise
    state('complete')
    return summarize()


def summarize():
    cfg = verify()
    rows = read(WORK / 'records.jsonl')
    expected = {key(r) for r in cfg['schedule']}
    assert len(rows) == len({key(r) for r in rows}) and {key(r) for r in rows} <= expected
    result = {'complete': len(rows) == 112, 'completed': len(rows), 'expected': 112,
              'config_sha256': sha(CFG), 'scope': cfg['scope'], 'measurement': cfg['measurement'],
              'raw_path': str(WORK / 'records.jsonl'), 'updated_at': time.time()}
    if not result['complete']:
        save(OUT / 'summary.json', result)
        return result
    refs = references(cfg)
    methods = {p['name']: p for p in cfg['methods']}
    failures = []
    for row in rows:
        assert row['config_sha256'] == sha(CFG)
        actual = fidelity(row, refs[row['id']], methods[row['method']])
        assert row['fidelity'] == actual
        if not actual['agrees']:
            failures.append({'id': row['id'], 'repeat': row['repeat'], 'method': row['method'], **actual})
    result.update(audit_passed=not failures, fidelity_failures=failures, raw_sha256=sha(WORK / 'records.jsonl'))
    if failures:
        save(OUT / 'summary.json', result)
        return result
    source_ids = [r['id'] for r in cfg['rows']]
    subjects = [r['subject'] for r in cfg['rows']]
    by_key = {key(r): r for r in rows}
    matrix = {name: np.array([[by_key[id, repeat, name]['elapsed_seconds'] for repeat in range(2)] for id in source_ids])
              for name in methods}
    rng = np.random.default_rng(cfg['seed'])
    pieces = []
    for subject in sorted(set(subjects)):
        ix = np.array([i for i, s in enumerate(subjects) if s == subject])
        pieces.append(ix[rng.integers(0, len(ix), (5000, len(ix)))])
    source_draws = np.concatenate(pieces, axis=1)
    full = matrix['full'].mean(axis=1)
    table = []
    for name, values in matrix.items():
        means = values.mean(axis=1)
        ratios = full[source_draws].mean(axis=1) / means[source_draws].mean(axis=1)
        table.append({'method': name, 'sources': 14, 'repeats': 2, 'requests': 28,
                      'mean_seconds': float(values.mean()), 'median_request_seconds': float(np.median(values)),
                      'full_over_method_ratio': float(full.mean()/means.mean()),
                      'source_type_stratified_ratio_95ci': np.quantile(ratios, [.025, .975]).tolist()})
    clean_ids = [id for id in source_ids if all(by_key[id, repeat, name]['observed_clean'] for repeat in range(2) for name in methods)]
    result.update(table=table, source_clusters=14, repeats_per_source=2,
                  all_observed_clean_sources=len(clean_ids), all_observed_clean_ids=clean_ids,
                  clean_scope='Endpoint process observations only; no OS isolation guarantee. Main table shared deployment, no repeat-level bootstrap.')
    save(OUT / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--cpu-audit', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--gpu', type=int, choices=range(6))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        result = freeze()
    elif args.cpu_audit:
        result = cpu_audit()
    elif args.summarize:
        result = summarize()
    else:
        assert args.gpu is not None
        result = run(args.gpu)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
