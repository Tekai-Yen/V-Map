"""Prospective harder-video transfer with frozen cheap-readout controls.

All raw/model/cache/log data stay in /tmp. Main groups publish only when complete.
Native trajectories are diagnostic replay inputs, never actual latency claims.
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

from common import ROOT, atomic_json, config, repair_incomplete_tail
from review4_common import parser_selfcheck, regrade

OUT = ROOT / 'results/review4'
WORK = Path('/tmp/tekai324_deer/review4/holmes')
MANIFEST = ROOT / 'configs/review4_holmes_manifest.json'
PROTOCOL = ROOT / 'configs/review4_holmes_runtime.json'
ROUTE = OUT / 'headroom/route_frozen.json'
SOURCES = ['scripts/review4_hard_transfer.py', 'scripts/review4_runtime.py',
           'scripts/review4_common.py', 'scripts/review4_headroom.py',
           'scripts/common.py', 'scripts/run_round1.py', 'scripts/round2_runtime.py',
           'scripts/round2_policy.py']
PROFILES = ['native32', 'direct32', 'auto32', 'native64', 'direct64']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def raw_rows(path):
    if not Path(path).exists():
        return []
    text = Path(path).read_text()
    if text and not text.endswith('\n'):
        text = text.rsplit('\n', 1)[0] if '\n' in text else ''
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def frame_path(row, frames):
    key = hashlib.sha256(f"{row['video_id']}:{frames}:100352:12544".encode()).hexdigest()[:24]
    return Path('/tmp/tekai324_deer/frames') / (key + '.npz')


def freeze():
    if PROTOCOL.exists():
        return verify()[0]
    assert not any(p.stat().st_size for p in (WORK / 'runtime').glob('*.jsonl'))
    manifest = load(MANIFEST)
    rows = manifest['rows']
    assert len(rows) == len({r['id'] for r in rows}) == len({r['source_group'] for r in rows}) == 140
    assert len(set(r['subject'] for r in rows)) == 7
    assert set(Counter(r['subject'] for r in rows).values()) == {20}
    assert all(set(r['choices']) == set('ABCDEF') for r in rows)
    route = load(ROUTE)
    assert sha(ROOT / 'scripts/review4_headroom.py') == route['script_sha256']
    old = load(ROOT / 'configs/round2.json')
    subset = manifest['nested64']['ids']
    assert len(subset) == len(set(subset)) == 28
    assert set(subset) <= {r['id'] for r in rows}
    assert set(Counter(r['subject'] for r in rows if r['id'] in subset).values()) == {4}
    policies = [{'name': 'full', 'gate': 'none', 'mode': 'full'},
                {'name': 'V-MAP075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75},
                {'name': 'normalized090', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .90},
                {'name': 't0_margin075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75, 'allowed_checkpoints': [0]}]
    policies += [{'name': f'fixed{b}', 'gate': 'none', 'mode': 'fixed', 'budget': b} for b in [0, 8, 16, 32, 64, 128, 256, 512]]
    cfg = {'frozen_at': time.time(), 'manifest_sha256': sha(MANIFEST), 'route_frozen_sha256': sha(ROUTE),
           'source_sha256': {p: sha(ROOT / p) for p in SOURCES}, 'models': old['models'],
           'profiles': PROFILES, 'main_n': 140, 'nested64_ids': subset, 'frames': {'main': 32, 'nested': 64},
           'max_pixels': 100352, 'min_pixels': 12544, 'max_new_tokens': 2048,
           'checkpoints': [0, 8, 16, 32, 64, 128, 256, 512], 'policies': policies,
           'auto_policy': load(ROOT / 'results/round2/frozen_joint_selection.json')['selection']['auto_f32']['policy'],
           'max_gpu_memory_fraction': .24, 'min_free_mib': 40960, 'max_hours_per_worker': 3,
           'max_attempts_per_item': 2, 'shards': 2, 'shard_rule': 'sorted id index modulo two; no outcomes',
           'target_tuning': False, 'audio': False, 'external_subtitles': False,
           'scientific_scope': 'Prospective frozen transfer to seven-type, source-separated Video-Holmes subset; not official full score. 64-frame nested diagnostic predeclared.',
           'questions': ['Does fixed32 remain competitive on harder multi-clue inference?',
                         'Does prefix uncertainty identify net continuation value rather than just current errors?',
                         'Does a doubled visual budget change short/full reasoning tradeoffs on the same fixed sources?'],
           'compatibility_amendment': 'New isolated A--J parser/branch extension for six-option Holmes; existing frozen sources unmodified. Native instruction lists F; same greedy BF16/SDPA/cache decoder.',
           'scoring': 'review4_v1_available_A_to_J_explicit_markers; parser is gold-independent',
           'timing': 'Full diagnostic trajectories include unused probes; no online-speed claim. New simple timing has separate protocol.',
           'no_selective_reporting': 'Retain all sampled IDs and methods; failed items cannot be replaced. Publish only complete fixed profile groups.'}
    atomic_json(PROTOCOL, cfg)
    return cfg


def verify():
    cfg = load(PROTOCOL)
    assert sha(MANIFEST) == cfg['manifest_sha256']
    assert sha(ROUTE) == cfg['route_frozen_sha256']
    for path, digest in cfg['source_sha256'].items():
        assert sha(ROOT / path) == digest, f'Frozen source drift: {path}'
    return cfg, load(MANIFEST)


def profile_rows(cfg, manifest, profile, shard=None):
    rows = manifest['rows']
    if profile.endswith('64'):
        rows = [r for r in rows if r['id'] in cfg['nested64_ids']]
    rows = sorted(rows, key=lambda r: r['id'])
    return rows if shard is None else [r for i, r in enumerate(rows) if i % cfg['shards'] == shard]


def all_records(profile):
    result = []
    for path in sorted((WORK / 'runtime').glob(profile + '__*.jsonl')):
        if path.stem.endswith('_errors'):
            continue
        result.extend(raw_rows(path))
    assert len(result) == len({r['id'] for r in result}), 'Duplicate profile records'
    return result


def metrics(rows, predictions):
    n = len(rows)
    return {'n': n, 'correct': sum(p['answer'] == r['gold'] for r, p in zip(rows, predictions)),
            'accuracy': sum(p['answer'] == r['gold'] for r, p in zip(rows, predictions)) / n,
            'harms': sum(r['full_correct'] and p['answer'] != r['gold'] for r, p in zip(rows, predictions)),
            'gains': sum(not r['full_correct'] and p['answer'] == r['gold'] for r, p in zip(rows, predictions)),
            'mean_output_tokens': statistics.mean(p['tokens'] for p in predictions),
            'mean_probe_input_tokens': statistics.mean(p.get('probe_input_tokens', 0) for p in predictions)}


def summarize(profile):
    from round2_policy import replay_dense
    from review4_headroom import replay_route
    cfg, manifest = verify()
    expected = {r['id'] for r in profile_rows(cfg, manifest, profile)}
    records = all_records(profile)
    assert {r['id'] for r in records} <= expected
    out = {'profile': profile, 'completed': len(records), 'expected': len(expected), 'complete': len(records) == len(expected),
           'protocol_sha256': sha(PROTOCOL), 'manifest_sha256': sha(MANIFEST), 'updated_at': time.time(),
           'scope': cfg['scientific_scope'], 'timing': cfg['timing']}
    if not out['complete']:
        atomic_json(OUT / f'{profile}_summary.json', out)
        return out
    raw_gold = {r['id']: r for r in manifest['rows']}
    errors = []
    for r in records:
        row = raw_gold[r['id']]
        assert r['gold'] == row['answer'] and r['model_input_gold_redacted']
        assert r['protocol_sha256'] == sha(PROTOCOL)
        assert r['scoring_version'] == cfg['scoring'].split(';')[0]
        assert r['final_answer'] in list(row['choices']) + [None]
        assert r['cached_frames_sha256'] == sha(frame_path(row, 64 if profile.endswith('64') else 32))
        if profile.startswith('native') or profile == 'auto32':
            for cp in r['checkpoints']:
                p = cp['neutral']
                assert len(p['normalized_option_probs']) == len(row['choices']) == 6
                assert abs(sum(p['normalized_option_probs']) - 1) < 1e-5
                assert p['answer'] in row['choices']
                assert cp['thought_tokens'] in cfg['checkpoints']
        if r['final_answer'] is None:
            errors.append(r['id'])
    policy_specs = cfg['policies'] if profile.startswith('native') else ([{'name': 'full', 'gate': 'none', 'mode': 'full'}, cfg['auto_policy'],
                    {'name': 'closed_first_box097', 'gate': 'box', 'mode': 'full', 'gate_threshold': .97},
                    {'name': 'label0', 'gate': 'label', 'mode': 'full', 'gate_threshold': 0.0}] if profile == 'auto32' else [{'name': 'direct', 'gate': 'none', 'mode': 'full'}])
    table = []
    groups = ['pooled'] + sorted({r['subject'] for r in records})
    for group in groups:
        rows = [r for r in records if group == 'pooled' or r['subject'] == group]
        for policy in policy_specs:
            table.append({'subject': group, 'policy': policy, **metrics(rows, [replay_dense(r, policy) for r in rows])})
        if profile.startswith('native'):
            policy = load(ROUTE)['selected']['policy']
            route = [replay_route(r, policy) for r in rows]
            preds = [{'answer': p['answer'], 'tokens': p['output'], 'probe_input_tokens': p['probe_input']} for p in route]
            table.append({'subject': group, 'policy': policy, **metrics(rows, preds)})
    out.update({'table': table, 'audit_passed': True, 'extraction_failures': errors,
                'truncated_n': sum(r['truncated'] for r in records), 'source_groups': len({r['source_group'] for r in records}),
                'raw_files': [{'path': str(p), 'sha256': sha(p)} for p in sorted((WORK / 'runtime').glob(profile + '__*.jsonl')) if not p.stem.endswith('_errors')],
                'all_outcomes_preserved': True})
    atomic_json(OUT / f'{profile}_summary.json', out)
    return out


def cpu_audit():
    import numpy as np
    from transformers import AutoProcessor
    cfg, manifest = verify()
    cases = parser_selfcheck()
    model = cfg['models']['videor1']
    processor = AutoProcessor.from_pretrained(model.get('processor_path', model['path']), local_files_only=True)
    label_ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in 'ABCDEFGHIJ']
    assert all(len(x) == 1 for x in label_ids)
    cached = Counter()
    for row in manifest['rows']:
        for frames in ([32, 64] if row['id'] in cfg['nested64_ids'] else [32]):
            path = frame_path(row, frames)
            if not path.exists():
                continue
            with np.load(path) as data:
                assert len(data['frames']) == len(data['timestamps']) == frames
                assert all(b >= a for a, b in zip(data['timestamps'], data['timestamps'][1:]))
            cached[str(frames)] += 1
    result = {'passed': True, 'gpu_execution': False, 'protocol_sha256': sha(PROTOCOL),
              'parser_cases': cases, 'single_token_options_A_to_J': label_ids,
              'ready_cached_views': dict(cached), 'new_frozen_route': cfg['route_frozen_sha256'], 'updated_at': time.time()}
    atomic_json(OUT / 'hard_transfer_cpu_audit.json', result)
    print(json.dumps(result), flush=True)


def admission(gpu, cfg):
    policy = load(ROOT / 'configs/review3_resource_policy.json')
    assert gpu in policy['allowed_physical_gpus'] and gpu not in policy['forbidden_physical_gpus']
    snapshots = []
    for i in range(2):
        if i:
            time.sleep(20)
        text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        free, util = map(int, text.strip().split(','))
        assert free >= cfg['min_free_mib'], f'GPU{gpu} free{free} < {cfg["min_free_mib"]}'
        snapshots.append({'physical_gpu': gpu, 'free_mib': free, 'utilization': util, 'at': time.time()})
    return snapshots


def run(gpu, shard, profiles):
    import fcntl
    assert str(gpu) == os.environ.get('CUDA_VISIBLE_DEVICES', str(gpu))
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cfg, manifest = verify()
    runtime = WORK / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    locks = []
    for profile in profiles:
        lock = (runtime / f'{profile}__shard{shard}.lock').open('w')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    assert not ('auto32' in profiles and len(profiles) > 1), 'Separate model worker required'
    state_path = OUT / f'worker_{"_".join(profiles)}_shard{shard}_status.json'
    deadline = time.time() + cfg['max_hours_per_worker'] * 3600
    def state(stage, **extra):
        atomic_json(state_path, {'stage': stage, 'pid': os.getpid(), 'physical_gpu': gpu, 'profiles': profiles,
                    'shard': shard, 'deadline': deadline, 'updated_at': time.time(), **extra})
    state('admission')
    snapshots = admission(gpu, cfg)
    state('loading_model', admission=snapshots)
    import torch
    from review4_runtime import DenseRunner, VIDEO_R1_INSTRUCTION
    from review4_common import prompt_for
    from run_round1 import get_frames
    class HardRunner(DenseRunner):
        def prepare_inputs(self, row):
            if self.cfg.get('prompt_mode') != 'direct_tag':
                return super().prepare_inputs(row)
            started = time.perf_counter()
            frames, fps, timestamps = get_frames(row, self.cfg)
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '')
            text += '\nPlease provide only the single option letter (A, B, C, D, E, or F) within the <answer> </answer> tags.'
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)],
                                    fps=fps, do_resize=False, return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': len(frames), 'fps': fps,
                            'timestamps': timestamps, 'frame_shape': list(frames.shape), 'prompt_tokens': inputs.input_ids.shape[-1],
                            'video_grid_thw': inputs.video_grid_thw.tolist()}
    model = cfg['models']['videoauto' if profiles == ['auto32'] else 'videor1']
    def rcfg(profile):
        return {**config(), 'storage': '/tmp/tekai324_deer', 'model_id': model['id'], 'model_path': model['path'],
                'processor_path': model.get('processor_path', model['path']), 'frames': 64 if profile.endswith('64') else 32,
                'max_pixels': cfg['max_pixels'], 'min_pixels': cfg['min_pixels'], 'max_new_tokens': cfg['max_new_tokens'],
                'checkpoints': cfg['checkpoints'], 'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction'],
                'answer_format': 'boxed' if profile == 'auto32' else 'answer_tag',
                'prompt_mode': 'direct_tag' if profile.startswith('direct') else None}
    runner = HardRunner(rcfg(profiles[0]))
    counts = {}
    for profile in profiles:
        runner.cfg = rcfg(profile)
        rows = profile_rows(cfg, manifest, profile, shard)
        target = runtime / f'{profile}__shard{shard}.jsonl'
        errors = runtime / f'{profile}__shard{shard}_errors.jsonl'
        repair_incomplete_tail(target)
        done = {r['id'] for r in raw_rows(target)}
        attempts = Counter()
        for e in raw_rows(errors):
            attempts[e['id']] = max(attempts[e['id']], e['attempt'])
        for row in rows:
            if row['id'] in done:
                continue
            if time.time() >= deadline:
                raise TimeoutError('Bounded worker deadline; partial raw preserved')
            frames = runner.cfg['frames']
            path = frame_path(row, frames)
            if not path.exists():
                state('waiting_for_media', profile=profile, completed=len(done), expected=len(rows), current_id=row['id'])
                while not path.exists() and time.time() < deadline:
                    time.sleep(5)
            assert path.exists(), 'Media preparation not complete by deadline'
            while row['id'] not in done:
                assert attempts[row['id']] < cfg['max_attempts_per_item'], f'Finite retries exhausted {row["id"]}'
                try:
                    state('collecting', profile=profile, completed=len(done), expected=len(rows), current_id=row['id'])
                    model_row = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
                    model_row.update(answer='', split='frozen_review4_transfer')
                    record = runner.collect(model_row, collect_probes=not profile.startswith('direct'))
                    record.update(gold=row['answer'], profile=profile, model_id=model['id'], model_revision=model['revision'],
                                  model_input_gold_redacted=True, physical_gpu=gpu, protocol_sha256=sha(PROTOCOL),
                                  manifest_sha256=sha(MANIFEST), cached_frames_sha256=sha(path),
                                  execution_condition='shared_diagnostic_uncontrolled_not_latency')
                    record = regrade(record, row['choices'])
                    with target.open('a') as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                        stream.flush(); os.fsync(stream.fileno())
                    done.add(row['id'])
                    print('REVIEW4', profile, shard, len(done), '/', len(rows), row['id'], 'tokens', record['full_tokens'], flush=True)
                except Exception as exc:
                    attempts[row['id']] += 1
                    with errors.open('a') as stream:
                        stream.write(json.dumps({'id': row['id'], 'attempt': attempts[row['id']], 'error': repr(exc), 'traceback': traceback.format_exc(), 'at': time.time()}) + '\n')
                    print('ERROR', row['id'], repr(exc), flush=True)
                    torch.cuda.empty_cache()
        counts[profile] = len(done)
    state('complete', counts=counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--cpu-audit', action='store_true')
    parser.add_argument('--summarize', choices=PROFILES)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES)
    parser.add_argument('--gpu', type=int, choices=range(6))
    parser.add_argument('--shard', type=int, choices=[0, 1])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        print(json.dumps(freeze(), indent=2))
    elif args.cpu_audit:
        cpu_audit()
    elif args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
    else:
        assert args.profiles and args.gpu is not None and args.shard is not None
        try:
            run(args.gpu, args.shard, args.profiles)
        except BaseException as exc:
            atomic_json(OUT / f'worker_{"_".join(args.profiles)}_shard{args.shard}_failure.json',
                        {'pid': os.getpid(), 'gpu': args.gpu, 'profiles': args.profiles, 'shard': args.shard,
                         'updated_at': time.time(), 'error': repr(exc), 'traceback': traceback.format_exc(),
                         'partial_raw_preserved': True})
            raise
