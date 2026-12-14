"""Frozen source-paired ONLINE deployment benchmark. GPU launch belongs to root queue.

CPU: --freeze, --cpu-audit, --summarize, --amend-selector
GPU: --profile auto|native --gpu N (8h, resume, flock, bounded retries).
Raw outputs and logs remain under /tmp/tekai324_deer/review3/latency.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path

from common import ROOT, atomic_json, config, prompt_for, read_jsonl, regrade_mcq, repair_incomplete_tail
from round2_policy import replay_dense, wants_checkpoint

OUT = ROOT / 'results/review3'
CFG = ROOT / 'configs/review3_latency.json'
WORK = Path('/tmp/tekai324_deer/review3/latency')
RESOURCE = ROOT / 'configs/review3_resource_policy.json'
SELECTOR = OUT / 'latency_selector_amendment.json'
SEED = 2026121301
INPUTS = ['configs/round1.json', 'configs/round2.json', 'configs/round2_manifest.json',
          'configs/external_validation.json', 'configs/review3_direct.json',
          'results/round2/frozen_joint_selection.json', 'scripts/common.py',
          'scripts/run_round1.py', 'scripts/round2_runtime.py', 'scripts/round2_policy.py',
          'scripts/run_external.py', 'scripts/run_review3_direct.py', 'scripts/round2_timing.py']
REFS = {'auto': ['results/round2/auto_f32__holdout.jsonl', 'results/external/auto_f32.jsonl'],
        'native': ['results/round2/videor1_f32__holdout.jsonl', 'results/external/videor1_f32.jsonl'],
        'direct_boxed': ['results/review3/direct_videor1_f32.jsonl'],
        'direct_tag': ['results/review3/direct_tag_videor1_f32.jsonl']}
MODEL_KEYS = ['id', 'video_id', 'dataset', 'source_group', 'subject', 'split', 'question',
              'choices', 'video_path', 'shift', 'label_to_original']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def objsha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def raw_lines(path):
    """Read without parser mutation; tolerate only an unfinished live final line."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_text()
    if raw and not raw.endswith('\n'):
        raw = raw[:raw.rfind('\n') + 1]
    return [json.loads(s) for s in raw.splitlines() if s.strip()]


def unique(rows, key=lambda r: r['id']):
    found = {}
    for row in rows:
        ident = key(row)
        assert ident not in found, f'Duplicate record: {ident}'
        found[ident] = row
    return found


def references(kind):
    return unique([r for p in REFS[kind] for r in raw_lines(ROOT / p)])


def selected_refs(cfg, kind, required=True):
    refs = references(kind)
    ids = {r['id'] for r in cfg['rows']}
    missing = sorted(ids - refs.keys())
    assert not required or not missing, f'Missing {kind} references: {missing}'
    return {i: {**regrade_mcq(refs[i]), '_raw_reference_sha256': objsha(refs[i])} for i in ids & refs.keys()}, missing


def model_row(row):
    value = {k: copy.deepcopy(row[k]) for k in MODEL_KEYS if k in row}
    # DenseRunner returns the field for bookkeeping; its prompt only sees q/options.
    value['answer'] = ''
    assert not ({'gold', 'original_answer', 'full_correct', 'correct'} & value.keys())
    assert value['answer'] == ''
    return value


def schedule(rows, policies):
    result = []
    names = [p['name'] for p in policies]
    for row in rows:
        order = list(names)
        seed = int(hashlib.sha256(f"{SEED}:{row['dataset']}:{row['id']}".encode()).hexdigest()[:16], 16)
        random.Random(seed).shuffle(order)
        for repeat in range(3):
            shift = repeat % len(order)
            rotated = order[shift:] + order[:shift]
            for position, name in enumerate(rotated):
                result.append({'id': row['id'], 'repeat': repeat, 'method': name,
                               'order_position': position, 'order_seed': seed})
    return result


def freeze():
    assert not CFG.exists(), 'Refusing to overwrite frozen latency design'
    direct = load(ROOT / 'configs/review3_direct.json')
    c2 = load(ROOT / 'configs/round2.json')
    rows = [r for r in direct['rows'] if r['id'] not in direct['groups']['mmvu_development']]
    assert len(rows) == len(unique(rows)) == 480
    assert len({r['source_group'] for r in rows}) == 480
    chosen = []
    for dataset in ['mmvu', 'tempcompass', 'videomme']:
        group = sorted([r for r in rows if r['dataset'] == dataset],
                       key=lambda r: hashlib.sha256(f"review3-online-latency-v1:{dataset}:{r['id']}".encode()).hexdigest())
        chosen += group[:12]
    full = {'name': 'full', 'gate': 'none', 'mode': 'full'}
    ours = copy.deepcopy(load(ROOT / 'results/round2/frozen_joint_selection.json')['selection']['auto_f32']['policy'])
    assert ours == {'name': 'label_confidence_0.97_g0.99', 'gate': 'label', 'mode': 'confidence', 'threshold': .97, 'gate_threshold': .99}
    profiles = {
        'auto': {'model': 'videoauto', 'methods': [full, {'name': 'closed_first_box097', 'gate': 'box', 'mode': 'full', 'gate_threshold': .97}, ours]},
        'native': {'model': 'videor1', 'methods': [full,
             {'name': 'vmap_margin075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75},
             {'name': 'normalized090', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .90},
             {'name': 'direct_boxed', 'gate': 'none', 'mode': 'full', 'prompt_mode': 'base_default'},
             {'name': 'direct_tag', 'gate': 'none', 'mode': 'full', 'prompt_mode': 'direct_tag'}]}}
    frozen = {'version': 1, 'frozen_at': time.time(), 'experiment': 'randomized_source_paired_online_deployment',
        'seed': SEED, 'rows': chosen, 'sources_per_dataset': 12, 'repeats': 3,
        'selection': 'SHA256(review3-online-latency-v1:dataset:id), first 12 per dataset; ID/source only, no scores, tokens, outputs or gold used to rank',
        'models': c2['models'], 'profiles': profiles, 'frames': 32, 'max_pixels': 100352, 'min_pixels': 12544,
        'max_new_tokens': 2048, 'checkpoints': c2['checkpoints'], 'max_hours': 8, 'max_attempts_per_row': 2,
        'max_gpu_memory_fraction': .24, 'shared_min_free_mib': 40960,
        'direct_tag_instruction': direct['direct_tag_instruction'],
        'cached_frames': {r['id']: direct['cached_frames'][r['id']] for r in chosen},
        'warmup_rows': [r for r in direct['rows'] if r['id'] in direct['groups']['mmvu_development']][:1],
        'source_sha256': {p: sha(ROOT / p) for p in INPUTS},
        'raw_reference_paths': REFS,
        'reference_sha256': {kind: {r['id']: objsha(refmap[r['id']]) for r in chosen} for kind, refmap in [(k, references(k)) for k in ['auto', 'native']]},
        'measurement': 'Includes cached npz read + CPU processor/H2D + video prefill + actual greedy online decode + only policy-required probes. Excludes model load, download, warmup, raw-video first decode, GPU audit and JSON IO.',
        'deployment': 'Predeclared paired shared-deployment benchmark allowed. All-matched shared cohort and all-observed-clean source cohort analyzed separately; shared observations never establish intrinsic isolated speedup.',
        'completion_gate': 'Publish summary only after all 36 sources x 3 repeats x all effective methods are present exactly once on one physical card for a profile.',
        'bootstrap': {'draws': 4000, 'seed': SEED, 'unit': 'source cluster, all 3 repeats and all methods retained', 'strata': 'dataset', 'statistics': ['mean', 'median', 'p95', 'full/policy ratio of means']},
        'selector_status': 'Pending separate exact dev-only selection amendment; no timing-based policy selection is allowed.'}
    for name, profile in profiles.items():
        profile['schedule'] = schedule(chosen, profile['methods'])
    atomic_json(CFG, frozen)
    print('FROZEN', sha(CFG))


def effective(cfg, profile):
    value = copy.deepcopy(cfg['profiles'][profile])
    value['amendment_sha256'] = None
    if profile == 'native' and SELECTOR.exists():
        amendment = load(SELECTOR)
        assert amendment['latency_config_sha256'] == sha(CFG)
        assert amendment['selection_sha256'] == sha(ROOT / amendment['selection_path'])
        value['methods'].extend(amendment['runtime_policies'])
        value['schedule'] = schedule(cfg['rows'], value['methods'])
        value['amendment_sha256'] = sha(SELECTOR)
    return value


def verify(cfg):
    assert len(cfg['rows']) == len(unique(cfg['rows'])) == 36
    assert len({r['source_group'] for r in cfg['rows']}) == 36
    assert Counter(r['dataset'] for r in cfg['rows']) == {'mmvu': 12, 'tempcompass': 12, 'videomme': 12}
    for path, expected in cfg['source_sha256'].items():
        assert sha(ROOT / path) == expected, f'Frozen source drift requires explicit amendment: {path}'
    for kind in ['auto', 'native']:
        refs = references(kind)
        for row in cfg['rows']:
            ident = row['id']
            assert ident in refs, f'Missing reference {kind}/{ident}'
            assert objsha(refs[ident]) == cfg['reference_sha256'][kind][ident], f'Raw reference drift: {kind}/{ident}'
    for row in cfg['rows']:
        cache = cfg['cached_frames'][row['id']]
        assert Path(cache['path']).is_file(), f'Missing cached frames {row["id"]}'
        assert sha(cache['path']) == cache['sha256'], f'Cached frame drift {row["id"]}'


def fidelity(record, reference, policy):
    expected = replay_dense(reference, policy)
    fields = {'answer': (record['final_answer'], expected['answer']),
              'output_tokens_including_probes': (record['online_decode_tokens_including_probes'], expected['tokens']),
              'probe_calls': (record['online_probe_calls'], expected['probe_calls']),
              'probe_input_tokens': (record['online_probe_input_tokens'], expected['probe_input_tokens'])}
    # Token IDs of stopped trunk should be the same prefix of frozen trajectory.
    token_prefix = record.get('token_ids') == reference.get('token_ids', [])[:len(record.get('token_ids', []))]
    return {'status': 'checked', 'agrees': all(a == b for a, b in fields.values()) and token_prefix,
            'fields': {k: {'actual': a, 'expected': b, 'agrees': a == b} for k, (a, b) in fields.items()},
            'trunk_token_ids_equal_prefix': token_prefix, 'raw_reference_sha256': reference.get('_raw_reference_sha256', objsha(reference))}


def record_key(row):
    return row['id'], row['repeat'], row['method']


def validate_records(cfg, profile, rows):
    eff = effective(cfg, profile)
    expected = {(s['id'], s['repeat'], s['method']) for s in eff['schedule']}
    by_key = unique(rows, record_key)
    assert set(by_key) <= expected, 'Unexpected id/repeat/method in latency output'
    cards = set()
    for key, record in by_key.items():
        assert record['latency_config_sha256'] == sha(CFG), 'Mismatched resumed config'
        assert record.get('selector_amendment_sha256') == eff['amendment_sha256'], 'Mismatched selector amendment'
        assert record['runner_sha256'] == sha(__file__), 'Runner drift; frozen benchmark must not mix implementations'
        assert record['profile'] == profile
        assert record['gpu_audit_before']['physical_gpu'] == record['gpu_audit_after']['physical_gpu'] == record['physical_gpu']
        cards.add(record['physical_gpu'])
        assert record['elapsed_seconds'] > 0
    assert len(cards) <= 1, 'A paired profile must use one common physical card'
    return by_key, expected


def runtime_config(cfg, profile, policy):
    model = cfg['models'][cfg['profiles'][profile]['model']]
    mode = policy.get('prompt_mode')
    return {**config(), 'model_id': model['id'], 'model_path': model['path'],
            'processor_path': model.get('processor_path', model['path']),
            'frames': cfg['frames'], 'min_pixels': cfg['min_pixels'], 'max_pixels': cfg['max_pixels'],
            'storage': str(WORK), 'answer_format': 'boxed' if mode == 'base_default' else model['answer_format'],
            'prompt_mode': mode, 'checkpoints': cfg['checkpoints'], 'max_new_tokens': cfg['max_new_tokens'],
            'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction']}


def cpu_prompt_audit(cfg):
    from transformers import AutoProcessor
    from common import SYSTEM_PROMPT
    from round2_runtime import VIDEO_R1_INSTRUCTION
    examples = []
    for name in ['auto', 'native']:
        model = cfg['models'][cfg['profiles'][name]['model']]
        processor = AutoProcessor.from_pretrained(model.get('processor_path', model['path']), local_files_only=True)
        for policy in effective(cfg, name)['methods']:
            row = model_row(cfg['rows'][0])
            text = prompt_for(row)
            mode = policy.get('prompt_mode')
            if mode == 'direct_tag':
                text = text.replace('Put your final answer in \\boxed{}.', '') + '\n' + cfg['direct_tag_instruction']
            elif name == 'native' and mode != 'base_default':
                text = text.replace('Put your final answer in \\boxed{}.', '') + '\n' + VIDEO_R1_INSTRUCTION
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
            if name == 'auto':
                messages.insert(0, {'role': 'system', 'content': SYSTEM_PROMPT})
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if mode in ['base_default', 'direct_tag']:
                assert '<think>' not in rendered and '</think>' not in rendered
                assert model['id'] == 'Video-R1/Video-R1-7B', 'Direct must use same released Video-R1 weights'
            if mode == 'direct_tag':
                assert cfg['direct_tag_instruction'] in rendered and 'Put your final answer in' not in rendered
            elif mode == 'base_default':
                assert 'Put your final answer in \\boxed{}.' in rendered
            examples.append({'profile': name, 'method': policy['name'], 'prompt_sha256': objsha(rendered), 'prompt_characters': len(rendered)})
    return {'passed': True, 'templates_checked': len(examples), 'model_load': False, 'examples': examples}


def cpu_online_smoke():
    """Run the unchanged DenseRunner online loop with CPU scripted logits/cache.

    No model load/CUDA calls: validates gate timing, required probes and valid fallback.
    """
    import torch
    from types import SimpleNamespace
    import round2_runtime as module
    saved_sync = module.sync_time
    module.sync_time = time.perf_counter
    pieces = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 10: '\\boxed{', 11: '}',
              12: '<think>', 13: 'x', 14: '</think>', 15: '<eos>'}
    trace = [10, 0, 11, 12] + [13] * 520 + [14, 10, 1, 11, 15]

    class CPUTraceRunner(module.DenseRunner):
        def __init__(self, valid=True):
            self.cfg = {'answer_format': 'boxed', 'max_new_tokens': 1024,
                        'initial_threshold': .97, 'checkpoints': [0, 8, 16, 32, 64, 128, 256, 512]}
            self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: ''.join(pieces[i] for i in ids))
            self.label_ids = torch.tensor([0, 1, 2, 3, 4])
            self.eos = {15}
            self.position = 0
            self.calls = 0
            self.valid = valid
            self.model = lambda **kw: self.output()

        def output(self):
            logits = torch.full((1, 1, 16), -30.)
            logits[0, 0, trace[self.position]] = 30.
            return SimpleNamespace(logits=logits, past_key_values=object())

        def prepare_inputs(self, row):
            self.position = self.calls = 0
            return {}, {'frames': 32}

        def forward_tokens(self, ids, cache):
            self.position += 1
            return self.output()

        def branch(self, cache, suffix):
            self.calls += 1
            return {'answer': 'A', 'valid': self.valid, 'raw_confidence': .99,
                    'normalized_option_probs': [.99, .0025, .0025, .0025, .0025],
                    'margin': .9875, 'input_tokens': 10, 'generated_tokens': 1, 'seconds': 0.}

    fixture = {'id': 'cpu', 'video_id': 'cpu', 'dataset': 'cpu', 'subject': 'cpu', 'split': 'cpu',
               'answer': '', 'choices': {k: k for k in 'ABCDE'}}
    full = {'name': 'full', 'gate': 'none', 'mode': 'full'}
    checks = []
    try:
        dense = CPUTraceRunner().collect(fixture, collect_probes=True)
        assert len(dense['checkpoints']) == 8
        cases = [full, {'name': 'closed', 'gate': 'box', 'gate_threshold': .97, 'mode': 'full'},
                 {'name': 'prefix', 'gate': 'label', 'gate_threshold': .99, 'mode': 'confidence', 'threshold': .97},
                 {'name': 'margin', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75},
                 {'name': 'normalized', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .9},
                 {'name': 'fixed32', 'gate': 'none', 'mode': 'fixed', 'budget': 32},
                 {'name': 'fixed256', 'gate': 'none', 'mode': 'fixed', 'budget': 256}]
        for policy in cases:
            runner = CPUTraceRunner()
            result = runner.collect(fixture, policy=policy, collect_probes=policy['mode'] != 'full')
            audit = fidelity(result, dense, policy)
            assert audit['agrees'], (policy, audit)
            assert result['online_probe_calls'] == runner.calls
            checks.append({'policy': policy['name'], 'exit_stage': result['exit_stage'], 'probe_calls': runner.calls,
                           'output_tokens': result['online_decode_tokens_including_probes'], 'replay_agrees': True})
        invalid = CPUTraceRunner(valid=False)
        invalid_result = invalid.collect(fixture, policy=cases[3], collect_probes=True)
        assert invalid_result['exit_stage'] == 'final' and invalid_result['online_probe_calls'] == 8
        assert invalid_result['online_probe_input_tokens'] == 80
        assert invalid_result['online_decode_tokens_including_probes'] == len(trace) + 8
        assert invalid_result['final_answer'] == 'B'
        return {'passed': True, 'cuda_calls': 0, 'model_load': False, 'unchanged_DenseRunner_collect': True,
                'cases': checks, 'invalid_probe_charged_fallback_full': True}
    finally:
        module.sync_time = saved_sync


def cpu_audit():
    import numpy as np
    cfg = load(CFG)
    verify(cfg)
    checks = []
    all_refs = {kind: selected_refs(cfg, kind, required=kind in ['auto', 'native']) for kind in REFS}
    for name in cfg['profiles']:
        eff = effective(cfg, name)
        assert len(unique(eff['methods'], lambda p: p['name'])) == len(eff['methods'])
        assert eff['schedule'] == schedule(cfg['rows'], eff['methods'])
        refs, missing = selected_refs(cfg, name)
        for row in cfg['rows']:
            redacted = model_row(row)
            poisoned = {**row, 'answer': 'POISON_GOLD', 'gold': 'POISON_GOLD', 'original_answer': 'POISON_GOLD', 'full_correct': 'POISON_GOLD'}
            assert model_row(poisoned) == redacted
            assert prompt_for(model_row(poisoned)) == prompt_for(redacted)
            assert 'POISON_GOLD' not in prompt_for(model_row(poisoned))
            cache = cfg['cached_frames'][row['id']]
            with np.load(cache['path']) as data:
                ref = refs[row['id']]
                assert list(data['frames'].shape) == ref['frame_shape']
                assert data['timestamps'].tolist() == ref['timestamps']
                assert float(data['fps']) == ref['fps']
            for method in eff['methods']:
                kind = method['name'] if method['name'] in ['direct_boxed', 'direct_tag'] else name
                rr, pending = all_refs[kind]
                if row['id'] not in rr:
                    continue
                p = {k: v for k, v in method.items() if k != 'prompt_mode'}
                pred = replay_dense(rr[row['id']], p)
                assert pred['tokens'] >= pred['probe_calls']
                assert pred['probe_input_tokens'] >= pred['probe_calls']
                if p['mode'] == 'full':
                    assert pred['probe_calls'] == 0
                # Gold and correctness never affect the actual policy replay.
                poison_ref = {**rr[row['id']], 'gold': 'POISON_GOLD', 'full_correct': 'POISON_GOLD'}
                assert replay_dense(poison_ref, p) == pred
        checks.append({'profile': name, 'requests': len(eff['schedule']), 'methods': [p['name'] for p in eff['methods']], 'required_missing_references': missing})
    # Guard behavior is executable, including missing refs and duplicates.
    rejected = []
    for label, action in [('duplicate', lambda: unique([{'id': 'x'}, {'id': 'x'}])),
                          ('missing_reference', lambda: selected_refs({**cfg, 'rows': [{'id': 'MISSING_REF'}]}, 'auto'))]:
        try:
            action()
        except AssertionError:
            rejected.append(label)
        else:
            raise AssertionError(f'Guard failed to reject {label}')
    online = cpu_online_smoke()
    templates = cpu_prompt_audit(cfg)
    direct_status = {k: {'available': 36 - len(selected_refs(cfg, k, False)[1]), 'pending_ids': selected_refs(cfg, k, False)[1]} for k in ['direct_boxed', 'direct_tag']}
    audit = {'passed': True, 'updated_at': time.time(), 'gpu_execution': False,
             'config_sha256': sha(CFG), 'runner_sha256': sha(__file__), 'profiles': checks,
             'online_decoder_cpu_smoke': online, 'actual_processor_template_audit': templates,
             'cached_views_checked': 72, 'gold_poison_invariant': True, 'rejected': rejected,
             'direct_fidelity_references': direct_status, 'actual_online_fidelity': 'pending GPU execution; CPU replay is not measured fidelity'}
    atomic_json(OUT / 'latency_cpu_audit.json', audit)
    ready = {'ready': True, 'updated_at': time.time(), 'script': 'scripts/run_review3_latency.py', 'script_sha256': sha(__file__),
             'config': str(CFG.relative_to(ROOT)), 'config_sha256': sha(CFG), 'cpu_audit_sha256': sha(OUT / 'latency_cpu_audit.json'),
             'gpu_launch_performed': False, 'root_queue_only': True,
             'commands': {name: f'/tmp/tekai324_deer/env/bin/python scripts/run_review3_latency.py --profile {name} --gpu GPU' for name in cfg['profiles']},
             'expected_requests': {name: len(effective(cfg, name)['schedule']) for name in cfg['profiles']},
             'status_paths': {name: f'results/review3/latency_{name}_status.json' for name in cfg['profiles']},
             'native_wait': 'Wait until direct_boxed/direct_tag references for all selected IDs are complete and selector amendment installed. Direct fidelity may be refreshed later by --summarize.',
             'raw_directory': str(WORK), 'max_hours_per_profile': cfg['max_hours']}
    atomic_json(OUT / 'latency_runner_ready.json', ready)
    print(json.dumps(audit, ensure_ascii=False))


def append(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def admission(gpu, cfg):
    assert gpu in {'0', '1', '2', '3', '4', '5'}, 'Exactly one physical GPU required'
    resource = load(RESOURCE)
    assert int(gpu) in resource['allowed_physical_gpus']
    assert int(gpu) not in resource['forbidden_physical_gpus']
    if gpu == '4':
        assert os.environ.get('REVIEW3_GPU4_AUTHORIZED') == '1' and resource.get('gpu4_authorized_by_user'), 'GPU4 requires explicit user authorization and live policy'
    used, utilization, total = map(int, subprocess.check_output(['nvidia-smi', '-i', gpu,
        '--query-gpu=memory.used,utilization.gpu,memory.total', '--format=csv,noheader,nounits'], text=True).strip().split(','))
    assert total - used >= max(cfg['shared_min_free_mib'], resource['min_free_mib']), 'Insufficient free GPU memory'
    assert utilization <= resource['max_utilization_percent']
    assert cfg['max_gpu_memory_fraction'] <= resource['per_process_memory_fraction']
    return {'physical_gpu': int(gpu), 'memory_used_mib': used, 'memory_total_mib': total, 'utilization_percent': utilization,
            'resource_policy_sha256': sha(RESOURCE), 'observed_at': time.time()}


def run(profile, gpu):
    cfg = load(CFG)
    verify(cfg)
    ready = load(OUT / 'latency_runner_ready.json')
    assert ready['ready'] and ready['script_sha256'] == sha(__file__) and ready['config_sha256'] == sha(CFG)
    WORK.mkdir(parents=True, exist_ok=True)
    # One worker for this benchmark, even across profiles; never inspect/kill others.
    lock = (WORK / 'runner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = WORK / f'{profile}.jsonl'
    repair_incomplete_tail(path)
    by_key, expected = validate_records(cfg, profile, raw_lines(path))
    if by_key:
        assert {r['physical_gpu'] for r in by_key.values()} == {int(gpu)}, 'Resume must retain paired physical card'
    if set(by_key) == expected:
        summarize(profile)
        return
    launch = admission(gpu, cfg)
    meta_path = OUT / f'latency_{profile}_status.json'
    deadline = time.time() + cfg['max_hours'] * 3600
    # 8h budget persists across resumes, excluding any deliberate wait before first launch.
    session = WORK / f'{profile}_session.json'
    if session.exists():
        data = load(session)
        assert data['config_sha256'] == sha(CFG)
        assert data['physical_gpu'] == int(gpu)
        deadline = data['deadline']
    else:
        atomic_json(session, {'pid': os.getpid(), 'started_at': time.time(), 'deadline': deadline,
                             'physical_gpu': int(gpu), 'config_sha256': sha(CFG)})
    assert time.time() < deadline, 'Finite 8h benchmark budget exhausted'
    eff = effective(cfg, profile)
    methods = unique(eff['methods'], lambda p: p['name'])
    rows = unique(cfg['rows'])
    errors_path = WORK / f'{profile}_errors.jsonl'
    repair_incomplete_tail(errors_path)
    attempts = Counter()
    for error in raw_lines(errors_path):
        attempts[record_key(error)] = max(attempts[record_key(error)], error['attempt'])
    atomic_json(meta_path, {'stage': 'loading_model', 'pid': os.getpid(), 'profile': profile, 'physical_gpu': int(gpu), 'admission': launch, 'updated_at': time.time()})
    (WORK / 'frames').mkdir(exist_ok=True)
    # Refuse raw-video decoding, including warmup, by checking links before model load.
    direct = load(ROOT / 'configs/review3_direct.json')
    for row in cfg['rows'] + cfg['warmup_rows']:
        cache = cfg['cached_frames'].get(row['id'], direct['cached_frames'][row['id']])
        src = Path(cache['path'])
        assert sha(src) == cache['sha256']
        link = WORK / 'frames' / src.name
        if not link.exists():
            link.symlink_to(src)
        assert link.resolve() == src.resolve()
    from round2_runtime import DenseRunner
    from round2_timing import gpu_audit
    from run_round1 import get_frames, sync_time
    import torch

    class OnlineRunner(DenseRunner):
        # Identical direct_tag prompt construction to run_review3_direct.py.
        def prepare_inputs(self, row):
            if self.cfg.get('prompt_mode') != 'direct_tag':
                return super().prepare_inputs(row)
            started = time.perf_counter()
            frames, fps, timestamps = get_frames(row, self.cfg)
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '') + '\n' + cfg['direct_tag_instruction']
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            video = torch.from_numpy(frames).permute(0, 3, 1, 2)
            inputs = self.processor(text=[prompt], videos=[video], fps=fps, do_resize=False, return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': len(frames), 'fps': fps,
                            'timestamps': timestamps, 'frame_shape': list(frames.shape), 'prompt_tokens': inputs.input_ids.shape[-1],
                            'video_grid_thw': inputs.video_grid_thw.tolist()}

    runner = OnlineRunner(runtime_config(cfg, profile, methods['full']))
    # Warmup all methods before measurement; no gold goes into any invocation.
    for policy in eff['methods']:
        assert time.time() < deadline, '8h deadline reached in warmup'
        runner.cfg = runtime_config(cfg, profile, policy)
        runner.collect(model_row(cfg['warmup_rows'][0]), policy={k: v for k, v in policy.items() if k != 'prompt_mode'}, collect_probes=policy['mode'] != 'full')
    refs = {kind: selected_refs(cfg, kind, required=kind in ['auto', 'native'])[0] for kind in [profile, 'direct_boxed', 'direct_tag']}
    for step in eff['schedule']:
        key = step['id'], step['repeat'], step['method']
        if key in by_key:
            continue
        if time.time() >= deadline:
            raise TimeoutError('Finite 8h benchmark budget reached; partial raw retained, no partial results published')
        policy = methods[step['method']]
        runner.cfg = runtime_config(cfg, profile, policy)
        online_policy = {k: v for k, v in policy.items() if k != 'prompt_mode'}
        while key not in by_key and attempts[key] < cfg['max_attempts_per_row']:
            try:
                before = gpu_audit()
                started = sync_time()
                record = runner.collect(model_row(rows[step['id']]), policy=online_policy, collect_probes=policy['mode'] != 'full')
                elapsed = sync_time() - started
                after = gpu_audit()
                assert before['physical_gpu'] == after['physical_gpu'] == int(gpu)
                record.update({'gold': rows[step['id']]['answer'], 'full_correct': record['final_answer'] == rows[step['id']]['answer']})
                record = regrade_mcq(record)
                record.update({**step, 'profile': profile, 'method': policy['name'], 'physical_gpu': int(gpu),
                               'latency_config_sha256': sha(CFG), 'runner_sha256': sha(__file__),
                               'selector_amendment_sha256': eff['amendment_sha256'], 'model_input_gold_redacted': True,
                               'model_id': runner.cfg['model_id'], 'model_revision': cfg['models'][eff['model']]['revision'],
                               'elapsed_seconds': elapsed, 'gpu_audit_before': before, 'gpu_audit_after': after,
                               'gpu_clean_observed': bool(before['clean_observed'] and after['clean_observed']),
                               'execution_condition': 'predeclared_randomized_paired_shared_deployment',
                               'measured_at': time.time(), 'ProbeIO': {'calls': record['online_probe_calls'],
                                   'forwarded_input_tokens': record['online_probe_input_tokens'], 'readout_output_tokens': record['online_probe_calls']}})
                assert policy['mode'] != 'full' or (not record['checkpoints'] and record['online_probe_calls'] == 0)
                assert len(record['checkpoints']) == record['online_probe_calls']
                kind = policy['name'] if policy['name'] in ['direct_boxed', 'direct_tag'] else profile
                ref = refs[kind].get(step['id'])
                base_ref = refs[profile][step['id']]
                for field in ['frames', 'frame_shape', 'timestamps', 'video_grid_thw']:
                    assert record[field] == base_ref[field], (step['id'], field)
                record['replay_fidelity'] = fidelity(record, ref, online_policy) if ref else {'status': 'pending_reference', 'agrees': None}
                append(path, record)
                by_key[key] = record
                atomic_json(meta_path, {'stage': 'collecting', 'pid': os.getpid(), 'profile': profile, 'physical_gpu': int(gpu),
                    'completed': len(by_key), 'expected': len(expected), 'last_id': step['id'], 'last_method': policy['name'],
                    'config_sha256': sha(CFG), 'updated_at': time.time(), 'deadline': deadline})
                print(profile, len(by_key), '/', len(expected), step['id'], policy['name'], 'repeat', step['repeat'], 'seconds', round(elapsed, 3), 'clean', record['gpu_clean_observed'], flush=True)
            except Exception as exc:
                attempts[key] += 1
                append(errors_path, {**step, 'attempt': attempts[key], 'time': time.time(), 'error': repr(exc), 'traceback': traceback.format_exc()})
                torch.cuda.empty_cache()
        if key not in by_key:
            raise RuntimeError(f'Finite two-attempt limit exhausted for {key}; raw results retained')
    result = summarize(profile)
    assert result['complete']
    atomic_json(meta_path, {'stage': 'complete', 'pid': os.getpid(), 'profile': profile, 'physical_gpu': int(gpu), 'completed': len(by_key), 'expected': len(expected), 'updated_at': time.time()})


def cohort_table(cfg, profile, by_key, ids, policies):
    import numpy as np
    if not ids:
        return {'source_clusters': 0, 'requests_per_method': 0, 'table': []}
    # Source is the first axis; never bootstrap the 108 repeated requests independently.
    values = np.array([[[by_key[(i, repeat, p['name'])]['elapsed_seconds'] for p in policies] for repeat in range(3)] for i in ids])
    meta = unique(cfg['rows'])
    rng = np.random.default_rng(cfg['bootstrap']['seed'])
    strata = [[j for j, i in enumerate(ids) if meta[i]['dataset'] == ds] for ds in ['mmvu', 'tempcompass', 'videomme']]
    enough = all(len(s) >= 2 for s in strata)
    draws = []
    if enough:
        for _ in range(cfg['bootstrap']['draws']):
            indexes = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
            sampled = values[indexes].reshape(-1, len(policies))
            means = sampled.mean(axis=0)
            draws.append(np.stack([means, np.median(sampled, axis=0), np.quantile(sampled, .95, axis=0), means[0] / means]))
        draws = np.array(draws)
    flat = values.reshape(-1, len(policies))
    table = []
    for j, policy in enumerate(policies):
        records = [by_key[(i, repeat, policy['name'])] for i in ids for repeat in range(3)]
        fulls = [by_key[(i, repeat, 'full')] for i in ids for repeat in range(3)]
        row = {'method': policy['name'], 'source_clusters': len(ids), 'requests': len(records),
               'mean_seconds': float(flat[:, j].mean()), 'median_seconds': float(np.median(flat[:, j])),
               'p95_seconds': float(np.quantile(flat[:, j], .95)), 'speed_ratio_full_over_method': float(flat[:, 0].mean() / flat[:, j].mean()),
               'accuracy_in_timing_subset': statistics.mean(r['full_correct'] for r in records),
               'harms_vs_full_requests': sum(f['full_correct'] and not r['full_correct'] for r, f in zip(records, fulls)),
               'gains_vs_full_requests': sum(r['full_correct'] and not f['full_correct'] for r, f in zip(records, fulls)),
               'mean_trunk_output_tokens': statistics.mean(r['full_tokens'] for r in records),
               'mean_output_tokens_including_probes': statistics.mean(r['online_decode_tokens_including_probes'] for r in records),
               'mean_probe_forwarded_input_tokens': statistics.mean(r['online_probe_input_tokens'] for r in records),
               'mean_probe_calls': statistics.mean(r['online_probe_calls'] for r in records),
               'repeated_answer_disagreement_sources': sum(len({by_key[(i, rep, policy['name'])]['final_answer'] for rep in range(3)}) > 1 for i in ids)}
        if enough:
            for k, label in enumerate(['mean_seconds', 'median_seconds', 'p95_seconds', 'speed_ratio_full_over_method']):
                row[label + '_cluster_bootstrap_95ci'] = np.quantile(draws[:, k, j], [.025, .975]).tolist()
        table.append(row)
    return {'source_clusters': len(ids), 'requests_per_method': len(ids) * 3,
            'dataset_source_counts': dict(Counter(meta[i]['dataset'] for i in ids)), 'table': table,
            'bootstrap': '4000 paired source-cluster resamples stratified by dataset, preserving all repeats' if enough else 'No CI: fewer than two complete source clusters in at least one dataset stratum'}


def summarize(profile):
    cfg = load(CFG)
    verify(cfg)
    rows = raw_lines(WORK / f'{profile}.jsonl')
    by_key, expected = validate_records(cfg, profile, rows)
    eff = effective(cfg, profile)
    result = {'profile': profile, 'updated_at': time.time(), 'config_sha256': sha(CFG),
              'selector_amendment_sha256': eff['amendment_sha256'], 'completed': len(by_key), 'expected': len(expected),
              'complete': set(by_key) == expected, 'raw_outputs': str(WORK / f'{profile}.jsonl'),
              'measurement': cfg['measurement'], 'deployment': cfg['deployment'],
              'publication_gate': cfg['completion_gate']}
    if result['complete']:
        ids = [r['id'] for r in cfg['rows']]
        clean = [i for i in ids if all(by_key[(i, rep, p['name'])]['gpu_clean_observed'] for rep in range(3) for p in eff['methods'])]
        result['all_matched_shared_deployment_cohort'] = cohort_table(cfg, profile, by_key, ids, eff['methods'])
        result['all_observed_clean_cohort'] = cohort_table(cfg, profile, by_key, clean, eff['methods'])
        result['observed_clean_note'] = 'No competitor observed before/after every method and repeat of each included source; audit endpoints are not an exclusivity guarantee. No clean/isolation claim for shared cohort.'
        fidelities = []
        refs = {k: selected_refs(cfg, k, k in ['auto', 'native'])[0] for k in [profile, 'direct_boxed', 'direct_tag']}
        for record in rows:
            policy = next(p for p in eff['methods'] if p['name'] == record['method'])
            kind = record['method'] if record['method'] in ['direct_boxed', 'direct_tag'] else profile
            ref = refs[kind].get(record['id'])
            fidelities.append({'id': record['id'], 'repeat': record['repeat'], 'method': record['method'],
                **(fidelity(record, ref, policy) if ref else {'status': 'pending_reference', 'agrees': None})})
        atomic_json(OUT / f'latency_{profile}_fidelity.json', {'updated_at': time.time(), 'records': fidelities})
        result['fidelity'] = {'checked': sum(f['status'] == 'checked' for f in fidelities),
                              'pending': sum(f['status'] == 'pending_reference' for f in fidelities),
                              'mismatches': sum(f['agrees'] is False for f in fidelities),
                              'audit_path': f'results/review3/latency_{profile}_fidelity.json'}
        result['physical_gpu'] = rows[0]['physical_gpu']
        result['audit_passed'] = bool(load(OUT / 'latency_cpu_audit.json')['passed'])
        result['scoring_versions'] = sorted({r['scoring_version'] for r in rows})
        result['replay_audit_complete'] = result['fidelity']['pending'] == 0
        result['replay_audit_passed'] = result['replay_audit_complete'] and result['fidelity']['mismatches'] == 0
        result['quality_scope'] = 'Timing subset only; repeat requests are not independent accuracy sources. Full benchmark policy quality/cost is reported separately by its original datasets.'
    # Partial summaries contain counts only, never partial performance.
    atomic_json(OUT / f'latency_{profile}_summary.json', result)
    return result


def amend_selector():
    """Install exact dev global winner, before any native timing. No target/timing search."""
    assert not SELECTOR.exists(), 'Refusing to replace frozen selector amendment'
    assert not raw_lines(WORK / 'native.jsonl'), 'Selector amendment must precede native timing'
    path = OUT / 'accuracy_cost_selected.json'
    data = load(path)
    assert data['target_outcomes_opened'] is False
    assert data['design_sha256'] == sha(ROOT / 'configs/review3_accuracy_cost.json')
    selected = data['native_policies']
    # Finite parent-authorized list, copied from development-only selection.
    assert selected['global'] == selected['raw']
    policies = [copy.deepcopy(selected[k]) for k in ['global', 'normalized', 'margin', 'fixed-budget']]
    assert [(p.get('score'), p.get('threshold'), p.get('budget')) for p in policies] == [
        ('raw', .325, None), ('normalized', .7, None), ('margin', .4, None), (None, None, 256)]
    policies.append({'name': 'fixed32', 'gate': 'none', 'mode': 'fixed', 'budget': 32})
    assert all(p['mode'] in ['full', 'fixed', 'confidence'] for p in policies)
    atomic_json(SELECTOR, {'created_at': time.time(), 'latency_config_sha256': sha(CFG),
        'selection_path': str(path.relative_to(ROOT)), 'selection_sha256': sha(path),
        'selector_design_sha256': sha(ROOT / 'configs/review3_accuracy_cost.json'),
        'runtime_policies': policies,
        'selection_fields': ['native_policies.global', 'native_policies.normalized', 'native_policies.margin', 'native_policies.fixed-budget'],
        'fixed32_reason': 'User-authorized short fixed-budget diagnostic control; fixed before timing; not a dev-floor winner.',
        'no_native_timing_existed': True, 'timing_used_for_selection': False,
        'labels': {'raw_0.325': 'Accuracy-floor raw .325 (dev global)', 'normalized_0.7': 'Accuracy-floor normalized .70',
                   'margin_0.4': 'Accuracy-floor margin .40', 'fixed256': 'Accuracy-floor fixed256', 'fixed32': 'Short fixed32 diagnostic'},
        'reason': 'Separate user objective: dev minimum output cost at full accuracy minus 1pp; exact dev global and family policies plus fixed short diagnostic copied without target/timing optimization.'})
    print('AMENDED', sha(SELECTOR))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--cpu-audit', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--amend-selector', action='store_true')
    parser.add_argument('--profile', choices=['auto', 'native'])
    parser.add_argument('--gpu', choices=['0', '1', '2', '3', '4', '5'])
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.cpu_audit:
        cpu_audit()
    elif args.amend_selector:
        amend_selector()
    elif args.summarize:
        for profile in ([args.profile] if args.profile else ['auto', 'native']):
            print(json.dumps(summarize(profile), ensure_ascii=False))
    else:
        assert args.profile and args.gpu, 'GPU run requires --profile and --gpu'
        assert os.environ.get('CUDA_VISIBLE_DEVICES', args.gpu) == args.gpu, 'CUDA_VISIBLE_DEVICES conflict'
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
        try:
            run(args.profile, args.gpu)
        except BaseException as exc:
            atomic_json(OUT / f'latency_{args.profile}_status.json', {'stage': 'failed', 'pid': os.getpid(),
                'physical_gpu': int(args.gpu), 'updated_at': time.time(), 'error': repr(exc), 'traceback': traceback.format_exc()})
            raise
