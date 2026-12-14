"""Released EVAThink native adaptive generation on the frozen Holmes 140.

The original predict() is reused unchanged. Added A--F handling affects only
answer extraction/direct-mode accounting after generation, never model inputs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

from common import ROOT, atomic_json, repair_incomplete_tail, stable_hash
from review4_common import parser_selfcheck, regrade

OUT = ROOT / 'results/review4/eva'
WORK = Path('/tmp/tekai324_deer/review4/eva')
MANIFEST = ROOT / 'configs/review4_holmes_manifest.json'
PROTOCOL = ROOT / 'configs/review4_holmes_eva.json'
RESOURCE_POLICY = ROOT / 'configs/review3_resource_policy.json'
SOURCES = ['scripts/review4_holmes_eva.py', 'scripts/evathink_baseline.py',
           'scripts/review4_common.py', 'scripts/run_round1.py', 'scripts/common.py',
           'scripts/round2_timing.py']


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


def cache_path(row):
    key = stable_hash(f"{row['video_id']}:32:100352:12544")[:24]
    return Path('/tmp/tekai324_deer/frames') / (key + '.npz')


def safe_row(row):
    out = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
    out.update(answer='')
    return out


def direct_response_six(text):
    # Exact old mode regex with E extended to F; accounting only.
    return bool(re.match(r'^\s*(?:<answer>|\\boxed\{|(?:\*\*)?(?:\([A-F]\)|[A-F](?=[.)/:\s]|$)))', text))


def freeze():
    if PROTOCOL.exists():
        return verify()[0]
    assert not any(p.stat().st_size for p in WORK.glob('*.jsonl'))
    from evathink_baseline import MODEL, REV
    manifest = load(MANIFEST)
    ids = sorted(r['id'] for r in manifest['rows'])
    assert len(ids) == len(set(ids)) == 140
    cfg = {'frozen_at': time.time(), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
           'manifest_sha256': sha(MANIFEST), 'source_sha256': {p: sha(ROOT / p) for p in SOURCES},
           'selected_ids': ids, 'expected': 140, 'model_id': 'MaplesWCT/EVAThink',
           'revision': REV, 'model_path': str(MODEL), 'max_new_tokens': 2048,
           'frames': 32, 'max_pixels': 100352, 'min_pixels': 12544,
           'prompt': 'Unchanged evathink_baseline.predict: plain question and all six options, no forced thought/answer mode; no V-MAP.',
           'decoding': 'Unchanged native HF generate, greedy BF16 SDPA, KV cache enabled, repetition_penalty=1.0.',
           'video': 'Existing cached uniform32 timestamps; Qwen3 factor32 resize and pair-mean temporal metadata; original video metadata read only, no raw frame decode.',
           'scoring_amendment': 'Isolated review4_common supports A--F semantic answer extraction. native_direct is old direct_response regex with E extended to F, accounting only. Preserve original parser/mode fields.',
           'max_gpu_memory_fraction': .24, 'min_free_mib': 40960,
           'max_hours': 1, 'max_attempts_per_item': 2, 'gpu': 0,
           'release_requirement': 'Explicit root GPU0 release after main Auto jobs, and after text-only56 worker completion.',
           'target_tuning': False, 'outcome_blind_design': 'Preparer did not inspect new Holmes model scores before freezing; fixed 140 source IDs unchanged.',
           'scope': 'Released adaptive checkpoint comparison on an intact harder-video subset, not isolated controller benefit or matched FLOPs across Qwen2.5/Qwen3 backends.',
           'timing': 'Original runtime observations are diagnostic, not randomized cross-backend paired latency.',
           'publication_gate': 'All fixed140 sources must complete; preserve failed rows and no replacement samples.'}
    atomic_json(PROTOCOL, cfg)
    print('EVA_FROZEN', sha(PROTOCOL), flush=True)
    return cfg


def verify():
    cfg = load(PROTOCOL)
    assert sha(MANIFEST) == cfg['manifest_sha256']
    for path, expected in cfg['source_sha256'].items():
        assert sha(ROOT / path) == expected, 'Frozen source drift: ' + path
    manifest = load(MANIFEST)
    assert sorted(r['id'] for r in manifest['rows']) == cfg['selected_ids']
    return cfg, manifest


def cpu_audit():
    import av
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from run_round1 import get_frames
    from common import config
    from evathink_baseline import REV, direct_response
    cfg, manifest = verify()
    assert cfg['revision'] == REV
    revision_file = Path(cfg['model_path']) / '.cache/huggingface/download/config.json.metadata'
    assert revision_file.read_text().splitlines()[0] == REV
    processor = AutoProcessor.from_pretrained(cfg['model_path'], local_files_only=True)
    cases = parser_selfcheck()
    assert direct_response_six('F. friend') and not direct_response('F. friend')
    assert direct_response_six('Alright, reason') == direct_response('Alright, reason') == False
    cached = {}
    templates = []
    seen_types = set()
    for row in manifest['rows']:
        path = cache_path(row)
        marker = load(Path('/tmp/tekai324_deer/review4/holmes/ready') / (row['id'] + '.json'))
        assert sha(path) == marker['cached_frames']['32']['sha256']
        assert Path(row['video_path']).exists()
        cached[row['id']] = sha(path)
        if row['subject'] in seen_types:
            continue
        seen_types.add(row['subject'])
        safe = safe_row(row)
        frames, fps, timestamps = get_frames(safe, {**config(), 'frames': 32, 'max_pixels': 100352})
        assert len(frames) == len(timestamps) == 32
        h, w = smart_resize(frames.shape[1], frames.shape[2], factor=32, min_pixels=12544, max_pixels=100352)
        resized = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BICUBIC)) for f in frames])
        with av.open(row['video_path']) as video:
            stream = video.streams.video[0]
            nominal_fps = float(stream.average_rate or 25)
            total_frames = stream.frames or max(len(frames), int((timestamps[-1] + 1 / nominal_fps) * nominal_fps))
        metadata = VideoMetadata(total_num_frames=total_frames, fps=nominal_fps,
                     frames_indices=[float(t * nominal_fps) for t in timestamps], height=h, width=w)
        question = safe['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in safe['choices'].items())
        messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': question}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert '<think>' not in prompt and '</think>' not in prompt
        assert all(f'{k}. ' in question for k in 'ABCDEF')
        poisoned = safe_row(dict(row, answer='GOLD_SENTINEL', Explanation='RATIONALE_SENTINEL'))
        assert poisoned['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in poisoned['choices'].items()) == question
        inputs = processor(text=[prompt], videos=[torch.from_numpy(resized).permute(0, 3, 1, 2)],
                     video_metadata=[metadata], do_sample_frames=False, do_resize=False, return_tensors='pt')
        temporal = processor.tokenizer.decode(inputs.input_ids[0], skip_special_tokens=False)
        actual = re.findall(r'<[\d.]+ seconds>', temporal)
        expected = [f'<{sum(timestamps[i:i+2])/len(timestamps[i:i+2]):.1f} seconds>' for i in range(0, len(timestamps), 2)]
        assert actual == expected
        templates.append({'type': row['subject'], 'id': row['id'], 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                          'input_tokens': int(inputs.input_ids.shape[-1]), 'temporal_verified': True, 'frames': 32,
                          'frame_shape_qwen3': list(resized.shape)})
    assert len(templates) == 7 and len(cached) == 140
    result = {'passed': True, 'gpu_execution': False, 'protocol_sha256': sha(PROTOCOL),
              'model_revision_verified': REV, 'parser_cases': cases,
              'mode_accounting_F_extension_verified': True, 'cached32_views_verified': len(cached),
              'cache_sha256': cached, 'native_templates_and_temporal_metadata': templates,
              'raw_frame_decode_performed': False, 'gold_rationale_redacted': True, 'updated_at': time.time()}
    atomic_json(OUT / 'cpu_audit.json', result)
    atomic_json(OUT / 'ready.json', {'ready': True, 'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(__file__),
                'cpu_audit_sha256': sha(OUT / 'cpu_audit.json'), 'expected_requests': 140,
                'command_after_root_release_and_textonly_complete': 'REVIEW4_TEXTONLY_GPU0_RELEASED=1 /tmp/tekai324_deer/env/bin/python scripts/review4_holmes_eva.py --run --gpu 0',
                'launch_authorized_now': False, 'scope': cfg['scope']})
    print('EVA_CPU_READY', len(cached), flush=True)


def admission(gpu, cfg):
    assert gpu == 0 and os.environ.get('REVIEW4_TEXTONLY_GPU0_RELEASED') == '1'
    text_status = load(ROOT / 'results/review4/visual_budget/status.json')
    assert text_status['stage'] == 'complete' and text_status['completed'] == 56, 'Text-only worker must finish first'
    policy = load(RESOURCE_POLICY)
    assert gpu in policy['allowed_physical_gpus'] and gpu not in policy['forbidden_physical_gpus']
    snapshots = []
    for index in range(2):
        if index:
            time.sleep(20)
        output = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        free, util = map(int, output.strip().split(','))
        assert free >= cfg['min_free_mib'], f'GPU0 free {free} < {cfg["min_free_mib"]}'
        snapshots.append({'physical_gpu': gpu, 'free_mib': free, 'utilization': util, 'at': time.time()})
    return snapshots


def run(gpu):
    import fcntl
    cfg, manifest = verify()
    assert load(OUT / 'ready.json')['protocol_sha256'] == sha(PROTOCOL)
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.time() + cfg['max_hours'] * 3600
    def state(stage, **extra):
        atomic_json(OUT / 'status.json', {'stage': stage, 'pid': os.getpid(), 'physical_gpu': gpu,
                    'deadline': deadline, 'updated_at': time.time(), **extra})
    state('admission')
    snapshots = admission(gpu, cfg)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    state('loading_model', admission=snapshots)
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from evathink_baseline import predict
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(cfg['max_gpu_memory_fraction'], 0)
    processor = AutoProcessor.from_pretrained(cfg['model_path'], local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model_path'], dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa', local_files_only=True).eval()
    target, errors = WORK / 'records.jsonl', WORK / 'errors.jsonl'
    repair_incomplete_tail(target)
    repair_incomplete_tail(errors)
    records = raw_rows(target)
    assert len(records) == len({r['id'] for r in records})
    done = {r['id'] for r in records}
    attempts = Counter()
    for error in raw_rows(errors):
        attempts[error['id']] = max(attempts[error['id']], error['attempt'])
    cache_audit = load(OUT / 'cpu_audit.json')['cache_sha256']
    for row in sorted(manifest['rows'], key=lambda r: r['id']):
        if row['id'] in done:
            continue
        while row['id'] not in done:
            assert time.time() < deadline, 'Finite one-hour EVA budget exhausted'
            assert attempts[row['id']] < cfg['max_attempts_per_item'], 'Finite retries exhausted'
            try:
                state('collecting', completed=len(done), expected=140, current_id=row['id'])
                path = cache_path(row)
                assert sha(path) == cache_audit[row['id']], 'Refuse raw-frame decoding or stale cache'
                record = predict(model, processor, safe_row(row), cfg)
                record.update(gold=row['answer'], protocol_sha256=sha(PROTOCOL),
                              manifest_sha256=sha(MANIFEST), cached_frames_sha256=sha(path),
                              physical_gpu=gpu, native_direct_legacy=record['native_direct'])
                record['native_direct'] = direct_response_six(record['text'])
                record['native_mode_accounting'] = 'original_direct_regex_A_to_F_scoring_only'
                record = regrade(record, row['choices'])
                assert record['frames'] == 32 and record['temporal_prompt_verified']
                assert record['model_input_gold_redacted']
                with target.open('a') as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                done.add(row['id'])
                print('EVA_HOLMES', len(done), '/140', row['id'], 'tokens', record['full_tokens'], flush=True)
            except Exception as exc:
                attempts[row['id']] += 1
                with errors.open('a') as handle:
                    handle.write(json.dumps({'id': row['id'], 'attempt': attempts[row['id']],
                               'error': repr(exc), 'traceback': traceback.format_exc(), 'at': time.time()}) + '\n')
                print('ERROR', row['id'], repr(exc), flush=True)
                torch.cuda.empty_cache()
    state('complete', completed=len(done), expected=140)
    summarize()


def summarize():
    cfg, manifest = verify()
    expected = {r['id']: r for r in manifest['rows']}
    path = WORK / 'records.jsonl'
    records = raw_rows(path)
    assert len(records) == len({r['id'] for r in records})
    assert {r['id'] for r in records} <= set(expected)
    for r in records:
        assert r['protocol_sha256'] == sha(PROTOCOL) and r['manifest_sha256'] == sha(MANIFEST)
        assert r['gold'] == expected[r['id']]['answer'] and r['model_revision'] == cfg['revision']
        assert r['final_answer'] == regrade(r, expected[r['id']]['choices'])['final_answer']
    result = {'complete': len(records) == 140, 'completed': len(records), 'expected': 140,
              'protocol_sha256': sha(PROTOCOL), 'scope': cfg['scope'], 'updated_at': time.time()}
    if result['complete']:
        table = []
        for typ in ['pooled'] + sorted(manifest['types']):
            rows = [r for r in records if typ == 'pooled' or expected[r['id']]['subject'] == typ]
            n = len(rows)
            table.append({'type': typ, 'n': n, 'correct': sum(r['full_correct'] for r in rows),
                          'accuracy': sum(r['full_correct'] for r in rows) / n,
                          'output_tokens': sum(r['full_tokens'] for r in rows) / n,
                          'prompt_tokens': sum(r['prompt_tokens'] for r in rows) / n,
                          'native_direct_rate': sum(r['native_direct'] for r in rows) / n,
                          'invalid_answers': sum(r['final_answer'] is None for r in rows),
                          'truncated_n': sum(r['truncated'] for r in rows)})
        result.update(table=table, raw_path=str(path), raw_sha256=sha(path),
                      scoring_F_compatibility_changes=sum(r['raw_format_final_answer'] != r['final_answer'] for r in records),
                      direct_mode_F_compatibility_changes=sum(r['native_direct_legacy'] != r['native_direct'] for r in records),
                      source_groups=len({r['source_group'] for r in records}))
    atomic_json(OUT / 'summary.json', result)
    print('EVA_SUMMARY', result['complete'], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--cpu-audit', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--gpu', type=int, choices=[0])
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze()
    if args.cpu_audit:
        cpu_audit()
    if args.run:
        assert args.gpu is not None
        run(args.gpu)
    if args.summarize:
        summarize()
