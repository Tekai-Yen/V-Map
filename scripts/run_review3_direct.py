"""Frozen, resumable same-checkpoint ordinary-prompt control.

Uses the existing DenseRunner decoder unchanged, without diagnostic probes.
Recorded collect times are diagnostic execution times, not controlled latency.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
import traceback
from pathlib import Path

from common import ROOT, atomic_json, permute, read_jsonl, regrade_mcq, repair_incomplete_tail

OUT = ROOT / 'results/review3'
WORK = Path('/tmp/tekai324_deer/review3')
CFG = ROOT / 'configs/review3_direct.json'
AMENDMENT = ROOT / 'configs/review3_scoring_amendment.json'
RESOURCE_POLICY = ROOT / 'configs/review3_resource_policy.json'
RESULT = OUT / 'direct_videor1_f32.jsonl'
STATUS = OUT / 'direct_status.json'
INPUTS = ['configs/round1.json', 'configs/round2_manifest.json',
          'configs/external_validation.json', 'scripts/common.py',
          'scripts/run_round1.py', 'scripts/round2_runtime.py', 'scripts/run_external.py',
          'scripts/run_review3_direct.py',
          'results/round2/videor1_f32__holdout.jsonl',
          'results/round2/videor1_f32__development.jsonl',
          'results/external/videor1_f32.jsonl']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_inputs(cfg):
    """Allow only explicitly mapped scoring/parser and amendment-guard changes."""
    expected = cfg['inputs_sha256']
    changed = {p: (old, digest(ROOT / p)) for p, old in expected.items()
               if digest(ROOT / p) != old}
    if not changed:
        return None
    amendment = json.loads(AMENDMENT.read_text())
    allowed = {'scripts/common.py', 'scripts/run_review3_direct.py', 'scripts/run_review3_nextqa.py'}
    assert set(amendment['entries']) <= allowed, 'Amendment contains unauthorized source paths'
    cfg_key = str(CFG.relative_to(ROOT))
    assert amendment['frozen_configs'][cfg_key] == digest(CFG), 'Amendment frozen-config hash mismatch'
    for path, (old, current) in changed.items():
        assert path in allowed, f'Non-scoring frozen input drift: {path}'
        entry = amendment['entries'][path]
        assert entry['old_sha256'] == old and entry['new_sha256'] == current, f'Unmapped scoring drift: {path}'
    return digest(AMENDMENT)


def verify_gpu_admission(gpu):
    """GPU4 requires both explicit session authorization and current policy."""
    assert gpu in {'0', '1', '2', '3', '4', '5'}, 'Exactly one physical GPU is required'
    if gpu == '4':
        assert os.environ.get('REVIEW3_GPU4_AUTHORIZED') == '1', 'GPU4 requires explicit renewed user authorization'
        policy = json.loads(RESOURCE_POLICY.read_text())
        assert 4 in policy['allowed_physical_gpus'], 'Resource policy has not authorized GPU4'
        assert 4 not in policy['forbidden_physical_gpus'], 'Resource policy still forbids GPU4'


def frame_path(row):
    key = hashlib.sha256(f"{row['video_id']}:32:100352:12544".encode()).hexdigest()[:24]
    return Path('/tmp/tekai324_deer/frames') / (key + '.npz')


def freeze():
    if CFG.exists():
        raise FileExistsError('Frozen configuration already exists; refusing to overwrite')
    old = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    ext = json.loads((ROOT / 'configs/external_validation.json').read_text())
    rows = old['mmvu_holdout'] + old['tempcompass_holdout'] + ext['rows'] + old['development']
    assert len(rows) == len({r['id'] for r in rows}) == 546
    assert all(frame_path(r).exists() for r in rows)
    groups = {'mmvu_holdout': old['mmvu_holdout'], 'tempcompass_holdout': old['tempcompass_holdout'],
              'videomme_external_holdout': ext['rows'], 'mmvu_development': old['development']}
    smoke = []
    for label, group in groups.items():
        smoke.extend(r['id'] for r in sorted(group, key=lambda r: hashlib.sha256(
            ('review3-direct-smoke:' + r['id']).encode()).hexdigest())[:3])
    profile = {'name': 'direct_videor1_f32', 'model': 'videor1', 'frames': 32, 'prompt_mode': 'base_default'}
    atomic_json(CFG, {
        'experiment': 'same_weight_ordinary_direct_control', 'frozen_at': time.time(),
        'models': {'videor1': ext['models']['videor1']}, 'profile': profile,
        'profiles': [profile, {'name': 'direct_tag_videor1_f32', 'model': 'videor1',
                              'frames': 32, 'prompt_mode': 'direct_tag'}],
        'direct_tag_instruction': 'Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.',
        'max_new_tokens': 2048, 'checkpoints': ext['checkpoints'], 'max_hours': 36,
        'authorized_gpu_candidates': [0, 1, 2, 3, 5], 'forbidden_gpu': 4, 'max_attempts_per_row': 2,
        'max_gpu_memory_fraction': .24, 'shared_min_free_mib': 40960, 'rows': rows,
        'groups': {label: [r['id'] for r in group] for label, group in groups.items()},
        'smoke_ids': smoke, 'expected_holdout': 480, 'expected_development': 66,
        'inputs_sha256': {p: digest(ROOT / p) for p in INPUTS},
        'cached_frames': {r['id']: {'path': str(frame_path(r)), 'bytes': frame_path(r).stat().st_size, 'sha256': digest(frame_path(r))}
                          for r in rows},
        'protocol': {'dtype': 'bfloat16', 'decoder': 'unchanged DenseRunner argmax greedy, EOS or 2048 cap',
                     'collect_probes': False, 'answer_format': 'boxed', 'scoring': 'common.regrade_mcq',
                     'prompt': 'DenseRunner prompt_mode=base_default; user question/options and final boxed instruction; no CoT instruction',
                     'model_input_gold_redacted': True, 'tuning': 'none; fixed sample and protocol',
                     'comparison': 'paired semantic-scored full trajectories from frozen inputs',
                     'timing': 'diagnostic collect wall times are not controlled online latency'}})
    print('FROZEN', CFG, digest(CFG), flush=True)



def cpu_audit():
    """Check the frozen sample, all cached views, and actual chat templates on CPU."""
    import numpy as np
    from transformers import AutoProcessor
    from common import prompt_for
    cfg = json.loads(CFG.read_text())
    amendment_hash = verify_frozen_inputs(cfg)
    full = {r['id']: r for p in INPUTS[-3:] for r in read_jsonl(ROOT / p)}
    assert len(full) == 546
    processor = AutoProcessor.from_pretrained(cfg['models']['videor1']['processor_path'], local_files_only=True)
    examples = []
    for row in cfg['rows']:
        ident = row['id']
        src = frame_path(row)
        assert digest(src) == cfg['cached_frames'][ident]['sha256']
        with np.load(src) as data:
            assert list(data['frames'].shape) == full[ident]['frame_shape'], ident
            assert data['timestamps'].tolist() == full[ident]['timestamps'], ident
            assert float(data['fps']) == full[ident]['fps'], ident
        if ident not in cfg['smoke_ids']:
            continue
        for profile in cfg['profiles']:
            text = prompt_for(row)
            if profile['prompt_mode'] == 'direct_tag':
                text = text.replace('Put your final answer in \\boxed{}.', '') + '\n' + cfg['direct_tag_instruction']
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'},
                                                     {'type': 'text', 'text': text}]}]
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            assert '<think>' not in rendered and '</think>' not in rendered
            assert cfg['direct_tag_instruction'] in rendered if profile['prompt_mode'] == 'direct_tag' else 'Put your final answer in \\boxed{}.' in rendered
            examples.append({'id': ident, 'profile': profile['name'], 'rendered_prompt': rendered})
    atomic_json(OUT / 'direct_cpu_audit.json', {'passed': True, 'config_sha256': digest(CFG),
        'updated_at': time.time(), 'cached_visual_views_checked': 546, 'prompt_templates_checked': len(examples),
        'examples': examples, 'gpu_execution': False, 'scoring_amendment_sha256': amendment_hash,
        'smoke_generation': 'pending; CPU checks do not establish generation behavior'})
    print('CPU_AUDIT_PASSED 546 cached views, 24 actual prompt templates; GPU smoke remains pending', flush=True)

def summary(cfg, profile=None):
    amendment_hash = verify_frozen_inputs(cfg)
    profile = profile or cfg['profile']
    target = OUT / (profile['name'] + '.jsonl')
    rows = [regrade_mcq(r) for r in read_jsonl(target)]
    full = {}
    for p in INPUTS[-3:]:
        for r in read_jsonl(ROOT / p):
            assert r['id'] not in full
            full[r['id']] = regrade_mcq(r)
    by_id = {r['id']: r for r in rows}
    assert len(rows) == len(by_id)
    groups = dict(cfg['groups'])
    groups['all_holdout'] = sum([ids for key, ids in cfg['groups'].items() if key != 'mmvu_development'], [])
    result = {'config_sha256': digest(CFG), 'updated_at': time.time(), 'completed': len(rows),
              'expected': 546, 'profile': profile['name'], 'complete': len(rows) == 546, 'groups': {},
              'scoring_amendment_sha256': amendment_hash,
              'scoring_versions': sorted({r['scoring_version'] for r in rows}),
              'timing_warning': 'Collect runtime is diagnostic execution time, not controlled online latency.'}
    for key, ids in groups.items():
        pairs = [(by_id[i], full[i]) for i in ids if i in by_id]
        if not pairs:
            continue
        a, b = zip(*pairs)
        tokens = [r['full_tokens'] for r in a]
        result['groups'][key] = {
            'expected': len(ids), 'n': len(pairs),
            'direct_correct': sum(r['full_correct'] for r in a),
            'full_correct': sum(r['full_correct'] for r in b),
            'direct_accuracy': sum(r['full_correct'] for r in a) / len(a),
            'full_accuracy': sum(r['full_correct'] for r in b) / len(b),
            'harms_vs_full': sum(f['full_correct'] and not d['full_correct'] for d, f in pairs),
            'gains_vs_full': sum(d['full_correct'] and not f['full_correct'] for d, f in pairs),
            'disagreements_vs_full': sum(d['final_answer'] != f['final_answer'] for d, f in pairs),
            'extraction_failures': sum(r['final_answer'] is None for r in a),
            'strict_box_extraction_failures': sum(r.get('raw_format_final_answer') is None for r in a),
            'has_think': sum(r['has_think'] for r in a), 'has_end_think': sum(r['has_end_think'] for r in a),
            'truncated': sum(r['truncated'] for r in a), 'output_tokens_sum': sum(tokens),
            'output_tokens_mean': statistics.mean(tokens), 'output_tokens_median': statistics.median(tokens),
            'output_tokens_min': min(tokens), 'output_tokens_max': max(tokens),
            'full_output_tokens_mean': statistics.mean(r['full_tokens'] for r in b),
            'harm_ids': [d['id'] for d, f in pairs if f['full_correct'] and not d['full_correct']],
            'gain_ids': [d['id'] for d, f in pairs if d['full_correct'] and not f['full_correct']],
            'extraction_failure_ids': [r['id'] for r in a if r['final_answer'] is None]}
    atomic_json(OUT / ('direct_tag_summary.json' if profile['prompt_mode'] == 'direct_tag' else 'direct_summary.json'), result)
    return result


def status(cfg, stage, **kwargs):
    atomic_json(STATUS, {'stage': stage, 'pid': os.getpid(), 'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                         'config_sha256': digest(CFG), 'updated_at': time.time(), **kwargs})


def run():
    cfg = json.loads(CFG.read_text())
    gpu_id = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    verify_gpu_admission(gpu_id)
    import fcntl
    WORK.mkdir(parents=True, exist_ok=True)
    lock_stream = (WORK / 'direct.lock').open('w')
    fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.time() + cfg['max_hours'] * 3600
    verify_frozen_inputs(cfg)
    # Before importing torch/loading a model, refuse to share a newly occupied GPU.
    gpu = subprocess.check_output(['nvidia-smi', '-i', gpu_id, '--query-gpu=memory.used,utilization.gpu,memory.total',
                                   '--format=csv,noheader,nounits'], text=True).strip()
    used, util, total = map(int, gpu.split(','))
    allow_shared = os.environ.get('REVIEW3_ALLOW_SHARED_DIAGNOSTIC') == '1'
    apps = subprocess.check_output(['nvidia-smi', '-i', gpu_id, '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    if allow_shared:
        if total - used < cfg['shared_min_free_mib']:
            raise RuntimeError(f'GPU{gpu_id} has insufficient free memory for authorized shared diagnostic collection: {total-used} MiB')
    elif used > 1024 or util > 5 or apps:
        raise RuntimeError(f'GPU{gpu_id} occupancy changed before launch: used={used}, utilization={util}, pids={apps}')
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'frames').mkdir(exist_ok=True)
    for row in cfg['rows']:
        src = frame_path(row)
        assert src.stat().st_size == cfg['cached_frames'][row['id']]['bytes']
        link = WORK / 'frames' / src.name
        if not link.exists():
            link.symlink_to(src)
        assert link.resolve() == src.resolve()
    from run_external import runtime
    from round2_runtime import DenseRunner
    from run_round1 import get_frames
    from common import prompt_for
    import torch

    class DirectRunner(DenseRunner):
        def prepare_inputs(self, row):
            if self.cfg.get('prompt_mode') != 'direct_tag':
                return super().prepare_inputs(row)
            started = time.perf_counter()
            frames, fps, timestamps = get_frames(row, self.cfg)
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '') + '\n' + cfg['direct_tag_instruction']
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'},
                                                     {'type': 'text', 'text': text}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            video = torch.from_numpy(frames).permute(0, 3, 1, 2)
            inputs = self.processor(text=[prompt], videos=[video], fps=fps, do_resize=False,
                                    return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': len(frames),
                            'fps': fps, 'timestamps': timestamps, 'frame_shape': list(frames.shape),
                            'prompt_tokens': inputs.input_ids.shape[-1], 'video_grid_thw': inputs.video_grid_thw.tolist()}

    rcfg = runtime(cfg, cfg['profile'])
    rcfg['storage'] = str(WORK)
    rcfg['max_gpu_memory_fraction'] = cfg['max_gpu_memory_fraction']
    status(cfg, 'loading_model', gpu_before_launch=gpu)
    runner = DirectRunner(rcfg)
    for profile in cfg['profiles']:
        rcfg = runtime(cfg, profile)
        rcfg['storage'] = str(WORK)
        rcfg['max_gpu_memory_fraction'] = cfg['max_gpu_memory_fraction']
        runner.cfg = rcfg
        run_collection(cfg, runner, profile, rcfg, deadline)
    status(cfg, 'complete', completed=1092, expected=1092, profiles=[p['name'] for p in cfg['profiles']])


def run_collection(cfg, runner, profile, rcfg, deadline):
    target = OUT / (profile['name'] + '.jsonl')
    repair_incomplete_tail(target)
    done = {r['id']: r for r in read_jsonl(target)}
    errors_path = OUT / (profile['name'] + '_errors.jsonl')
    attempts = {}
    for err in read_jsonl(errors_path):
        attempts[err['id']] = max(attempts.get(err['id'], 0), err['attempt'])
    full = {r['id']: r for p in INPUTS[-3:] for r in read_jsonl(ROOT / p)}
    ordered = {r['id']: r for r in cfg['rows']}
    ids = cfg['smoke_ids'] + [i for i in ordered if i not in cfg['smoke_ids']]
    started = time.time()
    smoke_verified = False
    for ident in ids:
        if ident in done:
            continue
        if time.time() > deadline:
            raise TimeoutError('Finite 36-hour collection budget reached')
        row = ordered[ident]
        while ident not in done and attempts.get(ident, 0) < cfg['max_attempts_per_row']:
            status(cfg, 'smoke' if ident in cfg['smoke_ids'] else 'collecting', completed=len(done),
                   expected=546, current_id=ident, started_at=started, profile=profile['name'])
            try:
                model_row = permute(row, 0)
                model_row['answer'] = ''
                # Redact any additional gold metadata before invocation as well.
                model_row.pop('original_answer', None)
                result = runner.collect(model_row, collect_probes=False)
                result.update({'gold': row['answer'], 'full_correct': result['final_answer'] == row['answer'],
                               'profile': profile['name'], **{k: rcfg[k] for k in ['model_id', 'prompt_mode']},
                               'model_revision': cfg['models']['videor1']['revision'], 'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                               'model_input_gold_redacted': True, 'review3_config_sha256': digest(CFG),
                               'paired_full_source_id': ident, 'review3_freeze_time': cfg['frozen_at'],
                               'execution_condition': 'shared_diagnostic_uncontrolled' if os.environ.get('REVIEW3_ALLOW_SHARED_DIAGNOSTIC') == '1' else 'uncontrolled_diagnostic',
                               'max_gpu_memory_fraction': rcfg['max_gpu_memory_fraction']})
                # Same cached visual tensors as the paired full trajectory.
                for field in ['frames', 'frame_shape', 'timestamps', 'video_grid_thw']:
                    assert result[field] == full[ident][field], (ident, field)
                assert not result['checkpoints'] and result['online_probe_calls'] == 0
                assert result['full_tokens'] > 0 and result['forced_prefix_tokens'] == 0
                result = regrade_mcq(result)
                result['scoring_amendment_sha256'] = verify_frozen_inputs(cfg)
                if result['scoring_amendment_sha256'] is not None:
                    assert result['scoring_version'].startswith('v4'), 'Scoring-only amendment requires v4 parser'
                with target.open('a') as stream:
                    stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                done[ident] = result
                print(profile['name'], len(done), '/546', ident, 'answer', result['final_answer'],
                      'tokens', result['full_tokens'], 'think', result['has_think'], flush=True)
                summary(cfg, profile)
            except Exception as exc:
                attempts[ident] = attempts.get(ident, 0) + 1
                with errors_path.open('a') as stream:
                    stream.write(json.dumps({'id': ident, 'attempt': attempts[ident], 'error': repr(exc),
                                             'traceback': traceback.format_exc(), 'time': time.time()}) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                print('ERROR', ident, repr(exc), flush=True)
        if ident not in done:
            raise RuntimeError(f'Finite retry limit exhausted for {ident}')
        if not smoke_verified and all(i in done for i in cfg['smoke_ids']):
            smoke_verified = True
            atomic_json(OUT / ('direct_tag_smoke.json' if profile['prompt_mode'] == 'direct_tag' else 'direct_smoke.json'), {'passed': True, 'n': 12, 'ids': cfg['smoke_ids'],
                'config_sha256': digest(CFG), 'updated_at': time.time(),
                'same_cached_visual_metadata': True, 'zero_probes': True,
                'gold_redacted': True, 'unforced_greedy': True,
                'semantic_extraction_failures': sum(done[i]['final_answer'] is None for i in cfg['smoke_ids']),
                'has_think': sum(done[i]['has_think'] for i in cfg['smoke_ids'])})
            print(profile['name'], 'SMOKE_PASSED 12; continuing frozen 546-row run', flush=True)
    final = summary(cfg, profile)
    assert final['complete']
    status(cfg, 'profile_complete', profile=profile['name'], completed=546, expected=546, started_at=started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--cpu-audit', action='store_true')
    parser.add_argument('--gpu', choices=['0', '1', '2', '3', '4', '5'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze()
    elif args.cpu_audit:
        cpu_audit()
    elif args.summarize:
        cfg = json.loads(CFG.read_text())
        for profile in cfg['profiles']:
            print(json.dumps(summary(cfg, profile), ensure_ascii=False, indent=2))
    else:
        try:
            if args.gpu is not None:
                assert os.environ.get('CUDA_VISIBLE_DEVICES', args.gpu) == args.gpu, 'CUDA_VISIBLE_DEVICES conflicts with --gpu'
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
            run()
        except BaseException as exc:
            atomic_json(STATUS, {'stage': 'failed', 'pid': os.getpid(), 'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                 'updated_at': time.time(), 'error': repr(exc),
                                 'traceback': traceback.format_exc()})
            raise
