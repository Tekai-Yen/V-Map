"""Frozen fourth-dataset collection; GPU4 requires renewed resource authorization.

One process/profile, with shared diagnostic execution allowed only explicitly.
No partial-dataset quality aggregates are emitted. Existing decoders are reused.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path

from common import ROOT, atomic_json, config, permute, prompt_for, read_jsonl, regrade_mcq, repair_incomplete_tail

OUT = ROOT / 'results/review3'
WORK = Path('/tmp/tekai324_deer/review3/nextqa/runtime')
MANIFEST = ROOT / 'configs/review3_nextqa.json'
PROTOCOL = ROOT / 'configs/review3_nextqa_runtime.json'
AMENDMENT = ROOT / 'configs/review3_scoring_amendment.json'
RESOURCE_POLICY = ROOT / 'configs/review3_resource_policy.json'
PROFILES = ['native', 'direct_boxed', 'direct_tag', 'auto', 'eva']
TAG_INSTRUCTION = 'Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.'
SOURCES = ['scripts/run_review3_nextqa.py', 'scripts/common.py', 'scripts/run_round1.py',
           'scripts/round2_runtime.py', 'scripts/round2_policy.py', 'scripts/run_external.py',
           'scripts/evathink_baseline.py', 'configs/round1.json', 'configs/round2.json',
           'results/round2/frozen_joint_selection.json', 'configs/external_score_family_controls.json']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_sources(cfg):
    """Accept only exact old/new hashes from the explicit scoring amendment."""
    expected = cfg['sources_sha256']
    changed = {p: (old, sha(ROOT / p)) for p, old in expected.items()
               if sha(ROOT / p) != old}
    if not changed:
        return None
    amendment = json.loads(AMENDMENT.read_text())
    allowed = {'scripts/common.py', 'scripts/run_review3_direct.py', 'scripts/run_review3_nextqa.py'}
    assert set(amendment['entries']) <= allowed, 'Amendment contains unauthorized source paths'
    cfg_key = str(PROTOCOL.relative_to(ROOT))
    assert amendment['frozen_configs'][cfg_key] == sha(PROTOCOL), 'Amendment frozen-config hash mismatch'
    for path, (old, current) in changed.items():
        assert path in allowed, f'Non-scoring frozen input drift: {path}'
        entry = amendment['entries'][path]
        assert entry['old_sha256'] == old and entry['new_sha256'] == current, f'Unmapped scoring drift: {path}'
    return sha(AMENDMENT)


def verify_gpu_admission(gpu):
    """GPU4 requires both explicit session authorization and current policy."""
    assert gpu in {'0', '1', '2', '3', '4', '5'}, 'Exactly one physical GPU is required'
    if gpu == '4':
        assert os.environ.get('REVIEW3_GPU4_AUTHORIZED') == '1', 'GPU4 requires explicit renewed user authorization'
        policy = json.loads(RESOURCE_POLICY.read_text())
        assert 4 in policy['allowed_physical_gpus'], 'Resource policy has not authorized GPU4'
        assert 4 not in policy['forbidden_physical_gpus'], 'Resource policy still forbids GPU4'


def cache_path(row):
    key = hashlib.sha256(f"{row['video_id']}:32:100352:12544".encode()).hexdigest()[:24]
    return Path('/tmp/tekai324_deer/frames') / (key + '.npz')


def freeze():
    if PROTOCOL.exists():
        return json.loads(PROTOCOL.read_text())
    from evathink_baseline import MODEL, REV
    manifest = json.loads(MANIFEST.read_text())
    old = json.loads((ROOT / 'configs/round2.json').read_text())
    joint = json.loads((ROOT / 'results/round2/frozen_joint_selection.json').read_text())
    assert len(manifest['rows']) == len({r['id'] for r in manifest['rows']}) == len({r['source_group'] for r in manifest['rows']}) == 180
    assert Counter(r['subject'] for r in manifest['rows']) == {'causal': 60, 'temporal': 60, 'descriptive': 60}
    models = dict(old['models'])
    models['eva'] = {'id': 'MaplesWCT/EVAThink', 'revision': REV, 'path': str(MODEL)}
    cfg = {'frozen_at': time.time(), 'manifest_sha256': sha(MANIFEST), 'profiles': PROFILES,
           'models': models, 'sources_sha256': {p: sha(ROOT / p) for p in SOURCES},
           'max_gpu_memory_fraction': .24, 'shared_min_free_mib': 40960,
           'max_hours': 36, 'max_attempts_per_row': 2, 'forbidden_gpu': 4,
           'direct_tag_instruction': TAG_INSTRUCTION, 'selection_uses_nextqa_outcomes': False,
           'native_policies': [
               {'name': 'full', 'gate': 'none', 'mode': 'full'}, manifest['native_policy'],
               {'name': 'normalized090', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .90},
               {'name': 't0_margin075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75, 'allowed_checkpoints': [0]},
               {'name': 'fixed128', 'gate': 'none', 'mode': 'fixed', 'budget': 128}],
           'auto_policy': joint['selection']['auto_f32']['policy'],
           'decoder': 'DenseRunner unchanged BF16 argmax/SDPA; native+auto collect full diagnostic probes; ordinary controls collect no probes',
           'eva_decoder': 'Existing evathink_baseline.predict unchanged HF generate semantics; Qwen3 factor32 resize/timestamps; plain question/options',
           'scoring': 'common.regrade_mcq', 'timing': 'All execution times are uncontrolled diagnostic measurements, never clean latency.'}
    atomic_json(PROTOCOL, cfg)
    return cfg


def load_frozen():
    cfg = json.loads(PROTOCOL.read_text())
    assert sha(MANIFEST) == cfg['manifest_sha256'], 'Frozen target manifest drift'
    verify_frozen_sources(cfg)
    return cfg, json.loads(MANIFEST.read_text())


def model_for(cfg, profile):
    return cfg['models']['eva' if profile == 'eva' else 'videoauto' if profile == 'auto' else 'videor1']


def selfcheck():
    import numpy as np
    from transformers import AutoProcessor
    freeze()
    cfg, manifest = load_frozen()
    templates = []
    revisions = {}
    for profile in PROFILES:
        model = model_for(cfg, profile)
        metadata = Path(model['path']) / '.cache/huggingface/download/config.json.metadata'
        assert metadata.read_text().splitlines()[0] == model['revision'], profile
        revisions[profile] = model['revision']
        processor = AutoProcessor.from_pretrained(model.get('processor_path', model['path']), local_files_only=True)
        row = manifest['rows'][0]
        if profile == 'eva':
            text = row['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in row['choices'].items())
        elif profile == 'direct_tag':
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '') + '\n' + TAG_INSTRUCTION
        elif profile == 'native':
            from round2_runtime import VIDEO_R1_INSTRUCTION
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '') + '\n' + VIDEO_R1_INSTRUCTION
        else:
            text = prompt_for(row)
        messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
        if profile == 'auto':
            from common import SYSTEM_PROMPT
            messages.insert(0, {'role': 'system', 'content': SYSTEM_PROMPT})
        template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if profile in {'direct_boxed', 'direct_tag', 'eva'}:
            assert '<think>' not in template and '</think>' not in template
        templates.append({'profile': profile, 'rendered_prompt': template})
    checked = 0
    for row in manifest['rows']:
        marker = WORK.parent / 'ready' / (row['id'] + '.json')
        if not marker.exists():
            continue
        assert Path(row['video_path']).exists() and cache_path(row).exists()
        with np.load(cache_path(row)) as data:
            assert len(data['frames']) == len(data['timestamps']) == 32
            assert all(b >= a for a, b in zip(data['timestamps'], data['timestamps'][1:]))
        checked += 1
    atomic_json(OUT / 'nextqa_cpu_audit.json', {'passed': True, 'updated_at': time.time(),
                'protocol_sha256': sha(PROTOCOL), 'manifest_sha256': sha(MANIFEST),
                'profiles_checked': PROFILES, 'model_revisions_verified': revisions,
                'ready_cached_views_checked': checked, 'expected': 180, 'templates': templates,
                'gpu_execution': False, 'scoring_amendment_sha256': verify_frozen_sources(cfg),
                'generation_smoke': 'pending'})
    print('CPU_SELFCHECK_PASSED', len(PROFILES), 'profiles;', checked, '/180 ready views', flush=True)


def summarize(profile):
    cfg, manifest = load_frozen()
    rows = [regrade_mcq(r) for r in read_jsonl(OUT / f'nextqa_{profile}.jsonl')]
    expected = {r['id'] for r in manifest['rows']}
    assert len(rows) == len({r['id'] for r in rows}) and {r['id'] for r in rows} <= expected
    complete = {r['id'] for r in rows} == expected
    result = {'profile': profile, 'n': len(rows), 'expected': 180, 'complete': complete,
              'updated_at': time.time(), 'manifest_sha256': sha(MANIFEST), 'protocol_sha256': sha(PROTOCOL),
              'scoring_amendment_sha256': verify_frozen_sources(cfg),
              'scoring_versions': sorted({r['scoring_version'] for r in rows}),
              'timing': 'Uncontrolled diagnostic runtime; no clean online latency or equal-FLOP claim.'}
    if complete:
        result.update(accuracy=statistics.mean(r['full_correct'] for r in rows),
                      correct=sum(r['full_correct'] for r in rows),
                      mean_output_tokens=statistics.mean(r['full_tokens'] for r in rows),
                      median_output_tokens=statistics.median(r['full_tokens'] for r in rows),
                      extraction_failures=sum(r['final_answer'] is None for r in rows),
                      truncations=sum(r['truncated'] for r in rows),
                      has_think=sum('<think>' in r['text'] for r in rows),
                      has_end_think=sum('</think>' in r['text'] for r in rows))
        if profile in {'native', 'auto'}:
            from analyze_round2 import evaluate
            policies = cfg['native_policies'] if profile == 'native' else [
                {'name': 'full', 'gate': 'none', 'mode': 'full'}, cfg['auto_policy']]
            result['replayed_policies'] = []
            for policy in policies:
                value = evaluate(rows, policy, uncertainty=True)
                value.pop('estimated_mean_seconds', None)
                result['replayed_policies'].append(value)
    atomic_json(OUT / f'nextqa_{profile}_summary.json', result)
    return result


def run(profile, gpu):
    import fcntl
    verify_gpu_admission(gpu)
    assert os.environ.get('CUDA_VISIBLE_DEVICES', gpu) == gpu, 'Conflicting CUDA_VISIBLE_DEVICES'
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    cfg, manifest = load_frozen()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'frames').mkdir(exist_ok=True)
    lock = (WORK / (profile + '.lock')).open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    target = OUT / f'nextqa_{profile}.jsonl'
    state_path = OUT / f'nextqa_{profile}_status.json'
    errors_path = OUT / f'nextqa_{profile}_errors.jsonl'
    repair_incomplete_tail(target)
    done = {r['id'] for r in read_jsonl(target)}
    assert done <= {r['id'] for r in manifest['rows']}
    attempts = {}
    for r in read_jsonl(errors_path):
        attempts[r['id']] = max(attempts.get(r['id'], 0), r['attempt'])
    def state(stage, **extra):
        atomic_json(state_path, {'stage': stage, 'profile': profile, 'pid': os.getpid(),
                    'physical_gpu': gpu, 'completed': len(done), 'expected': 180,
                    'manifest_sha256': sha(MANIFEST), 'protocol_sha256': sha(PROTOCOL),
                    'updated_at': time.time(), **extra})
    if len(done) == 180:
        summarize(profile)
        state('complete')
        return
    used, util, total = map(int, subprocess.check_output(['nvidia-smi', '-i', gpu,
        '--query-gpu=memory.used,utilization.gpu,memory.total', '--format=csv,noheader,nounits'], text=True).split(','))
    shared = os.environ.get('REVIEW3_ALLOW_SHARED_DIAGNOSTIC') == '1'
    if shared:
        assert total - used >= cfg['shared_min_free_mib'], 'Insufficient free memory for shared diagnostic job'
    else:
        apps = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
        assert used <= 1024 and util <= 5 and not apps, 'GPU occupancy changed; queue must reassess'
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(cfg['max_gpu_memory_fraction'], 0)
    model_cfg = model_for(cfg, profile)
    state('loading_model')
    runner = None
    model = processor = None
    if profile == 'eva':
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        import evathink_baseline as eva
        # Storage-only override: predict otherwise uses the original native protocol.
        eva.config = lambda: {**config(), 'storage': str(WORK)}
        processor = AutoProcessor.from_pretrained(model_cfg['path'], local_files_only=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_cfg['path'], dtype=torch.bfloat16,
                    device_map={'': 'cuda:0'}, attn_implementation='sdpa', local_files_only=True).eval()
    else:
        from round2_runtime import DenseRunner
        from run_round1 import get_frames
        class NextRunner(DenseRunner):
            def prepare_inputs(self, row):
                if self.cfg.get('prompt_mode') != 'direct_tag':
                    return super().prepare_inputs(row)
                start = time.perf_counter()
                frames, fps, timestamps = get_frames(row, self.cfg)
                text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '') + '\n' + TAG_INSTRUCTION
                messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
                prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)],
                            fps=fps, do_resize=False, return_tensors='pt').to('cuda')
                return inputs, {'preprocess_seconds': time.perf_counter() - start, 'frames': len(frames),
                    'fps': fps, 'timestamps': timestamps, 'frame_shape': list(frames.shape),
                    'prompt_tokens': inputs.input_ids.shape[-1], 'video_grid_thw': inputs.video_grid_thw.tolist()}
        rcfg = {**config(), **{k: manifest[k] for k in ['frames', 'max_pixels', 'min_pixels', 'max_new_tokens', 'checkpoints']},
                'model_path': model_cfg['path'], 'model_id': model_cfg['id'],
                'processor_path': model_cfg.get('processor_path', model_cfg['path']),
                'answer_format': 'boxed' if profile in {'auto', 'direct_boxed'} else 'answer_tag',
                'prompt_mode': 'base_default' if profile == 'direct_boxed' else 'direct_tag' if profile == 'direct_tag' else None,
                'storage': str(WORK), 'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction']}
        runner = NextRunner(rcfg)
    deadline = time.time() + cfg['max_hours'] * 3600
    while len(done) < 180 and time.time() < deadline:
        pending = [r for r in manifest['rows'] if r['id'] not in done]
        available = [r for r in pending if (WORK.parent / 'ready' / (r['id'] + '.json')).exists()]
        if not available:
            state('waiting_for_media')
            time.sleep(15)
            continue
        for row in available:
            ident = row['id']
            if time.time() > deadline:
                raise TimeoutError('Finite 36-hour budget reached')
            if attempts.get(ident, 0) >= cfg['max_attempts_per_row']:
                raise RuntimeError(f'Finite retry limit exhausted: {ident}')
            state('collecting', current_id=ident)
            try:
                src = cache_path(row)
                assert src.exists(), f'Ready marker without frame cache: {ident}'
                link = WORK / 'frames' / src.name
                if not link.exists():
                    link.symlink_to(src)
                assert link.resolve() == src.resolve()
                model_row = permute(row, 0)
                model_row['answer'] = ''
                model_row.pop('original_answer', None)
                if profile == 'eva':
                    record = eva.predict(model, processor, model_row,
                                {'model_id': model_cfg['id'], 'max_new_tokens': manifest['max_new_tokens']})
                    record['diagnostic_generate_seconds'] = record.pop('actual_online_seconds')
                    record['original_gpu_clean_observed'] = record.pop('gpu_clean_observed')
                    record['gpu_clean_observed'] = False
                else:
                    record = runner.collect(model_row, collect_probes=profile in {'native', 'auto'})
                record.update(gold=row['answer'], full_correct=record['final_answer'] == row['answer'],
                    profile=profile, model_id=model_cfg['id'], model_revision=model_cfg['revision'],
                    physical_gpu=gpu, model_input_gold_redacted=True, manifest_sha256=sha(MANIFEST),
                    protocol_sha256=sha(PROTOCOL), cached_frames_sha256=sha(src),
                    prompt_mode='plain_native_adaptive' if profile == 'eva' else rcfg['prompt_mode'],
                    execution_condition='shared_diagnostic_uncontrolled' if shared else 'uncontrolled_diagnostic')
                record = regrade_mcq(record)
                record['scoring_amendment_sha256'] = verify_frozen_sources(cfg)
                if record['scoring_amendment_sha256'] is not None:
                    assert record['scoring_version'].startswith('v4'), 'Scoring-only amendment requires v4 parser'
                with target.open('a') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                done.add(ident)
                print('NEXTQA', profile, len(done), '/180', ident, 'tokens', record['full_tokens'], flush=True)
                summarize(profile)
            except Exception as exc:
                attempts[ident] = attempts.get(ident, 0) + 1
                with errors_path.open('a') as stream:
                    stream.write(json.dumps({'id': ident, 'attempt': attempts[ident], 'error': repr(exc),
                                'traceback': traceback.format_exc(), 'time': time.time()}) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                print('ERROR', profile, ident, repr(exc), flush=True)
    if len(done) != 180:
        raise TimeoutError('Finite collection budget reached before all fixed sources completed')
    assert summarize(profile)['complete']
    state('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--gpu', choices=['0', '1', '2', '3', '4', '5'])
    parser.add_argument('--selfcheck', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.selfcheck:
        selfcheck()
    elif args.summarize:
        assert args.profile
        print(json.dumps(summarize(args.profile), indent=2))
    else:
        assert args.profile and args.gpu
        try:
            run(args.profile, args.gpu)
        except BaseException as exc:
            atomic_json(OUT / f'nextqa_{args.profile}_status.json', {'stage': 'failed',
                'profile': args.profile, 'pid': os.getpid(), 'updated_at': time.time(),
                'error': repr(exc), 'traceback': traceback.format_exc()})
            raise
