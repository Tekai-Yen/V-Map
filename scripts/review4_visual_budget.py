"""Frozen question-only controls on the exact predeclared Holmes nested 28.

Reuses frozen inference/scoring code and changes only prepare_inputs: video is
omitted. Raw outputs/logs stay in /tmp. No target score selects IDs or policies.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from common import ROOT, atomic_json, config, repair_incomplete_tail
from review4_common import parser_selfcheck, prompt_for, regrade

OUT = ROOT / 'results/review4/visual_budget'
WORK = Path('/tmp/tekai324_deer/review4/visual_budget')
PROTOCOL = ROOT / 'configs/review4_holmes_textonly.json'
MANIFEST = ROOT / 'configs/review4_holmes_manifest.json'
MAIN_PROTOCOL = ROOT / 'configs/review4_holmes_runtime.json'
RESOURCE_POLICY = ROOT / 'configs/review3_resource_policy.json'
PROFILES = ['native_textonly', 'direct_textonly']
DIRECT_INSTRUCTION = 'Please provide only the single option letter (A, B, C, D, E, or F) within the <answer> </answer> tags.'
SOURCES = ['scripts/review4_visual_budget.py', 'scripts/review4_runtime.py',
           'scripts/review4_common.py', 'scripts/review4_hard_transfer.py',
           'scripts/round2_policy.py', 'scripts/run_round1.py', 'scripts/common.py']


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


def selected_rows(manifest):
    ids = manifest['nested64']['ids']
    rows = sorted([r for r in manifest['rows'] if r['id'] in ids], key=lambda r: r['id'])
    assert len(rows) == len(set(ids)) == 28
    assert Counter(r['subject'] for r in rows) == {t: 4 for t in manifest['types']}
    return rows


def freeze():
    if PROTOCOL.exists():
        return verify()[0]
    assert not any(p.stat().st_size for p in WORK.glob('*.jsonl'))
    manifest = load(MANIFEST)
    main = load(MAIN_PROTOCOL)
    assert sha(MANIFEST) == main['manifest_sha256']
    rows = selected_rows(manifest)
    assert set(r['id'] for r in rows) == set(main['nested64_ids'])
    cfg = {'frozen_at': time.time(), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
           'manifest_sha256': sha(MANIFEST), 'main_protocol_sha256': sha(MAIN_PROTOCOL),
           'source_sha256': {p: sha(ROOT / p) for p in SOURCES},
           'selected_ids': [r['id'] for r in rows], 'expected_sources': 28,
           'expected_requests': 56, 'profiles': PROFILES,
           'model': main['models']['videor1'], 'max_new_tokens': main['max_new_tokens'],
           'checkpoints': main['checkpoints'], 'policies': main['policies'],
           'direct_instruction': DIRECT_INSTRUCTION, 'answer_format': 'answer_tag',
           'visual_input': 'absent; user content retains text component and removes video component only',
           'selection': 'Exactly all 28 nested64 IDs from earlier frozen outcome-blind manifest, four/type; no new source selection.',
           'outcome_blind_design': 'Preparer did not inspect new Holmes model answers/scores before freeze; main generation may already be underway. All older project outcomes were previously inspected.',
           'no_target_tuning': True, 'explanations_in_model_input': False,
           'max_hours': 1, 'max_attempts_per_item': 2,
           'max_gpu_memory_fraction': .24, 'min_free_mib': 40960,
           'gpu0_release_required': True, 'gpu0_release_environment': 'REVIEW4_TEXTONLY_GPU0_RELEASED=1',
           'timing': 'Diagnostic full trajectories include unused probes, not online latency.',
           'scope': 'Question-only original-task accuracy versus identical-source intact video at 32/64 frames. Not altered-video robustness, new holdout, or a grounding guarantee.',
           'primary_questions': ['Does absent visual input account for reasoning-budget effects?',
                                 'On the same sources, does more video evidence or more decoding improve correctness?'],
           'publication_gate': 'Only complete profiles; paired comparison waits for complete matching main native32/direct32/native64/direct64 groups.'}
    assert cfg['max_new_tokens'] == 2048
    atomic_json(PROTOCOL, cfg)
    print('FROZEN', sha(PROTOCOL), flush=True)
    return cfg


def verify():
    cfg = load(PROTOCOL)
    assert sha(MANIFEST) == cfg['manifest_sha256']
    assert sha(MAIN_PROTOCOL) == cfg['main_protocol_sha256']
    for path, expected in cfg['source_sha256'].items():
        assert sha(ROOT / path) == expected, 'Frozen source drift: ' + path
    manifest = load(MANIFEST)
    assert [r['id'] for r in selected_rows(manifest)] == cfg['selected_ids']
    return cfg, manifest


def model_row(row):
    result = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
    result.update(answer='', split='frozen_review4_question_only')
    return result


def text_messages(row, profile):
    from review4_runtime import VIDEO_R1_INSTRUCTION
    text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '')
    text += '\n' + (DIRECT_INSTRUCTION if profile == 'direct_textonly' else VIDEO_R1_INSTRUCTION)
    return [{'role': 'user', 'content': [{'type': 'text', 'text': text}]}]


def prepare_text_inputs(processor, row, profile, device):
    started = time.perf_counter()
    messages = text_messages(row, profile)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], return_tensors='pt').to(device)
    assert not any(k.startswith(('pixel_values', 'video_grid', 'image_grid')) for k in inputs)
    return inputs, {'preprocess_seconds': time.perf_counter() - started,
                    'frames': 0, 'fps': None, 'timestamps': [], 'frame_shape': [],
                    'prompt_tokens': inputs.input_ids.shape[-1], 'video_grid_thw': [],
                    'visual_input': 'absent', 'text_only_prepare_inputs': True}


def cpu_audit():
    from transformers import AutoProcessor
    from review4_runtime import VIDEO_R1_INSTRUCTION
    cfg, manifest = verify()
    processor = AutoProcessor.from_pretrained(cfg['model'].get('processor_path', cfg['model']['path']), local_files_only=True)
    cases = parser_selfcheck()
    assert DIRECT_INSTRUCTION in (ROOT / 'scripts/review4_hard_transfer.py').read_text()
    counts = Counter()
    hashes = {}
    for row in selected_rows(manifest):
        for profile in PROFILES:
            safe = model_row(row)
            inputs, meta = prepare_text_inputs(processor, safe, profile, 'cpu')
            poisoned = dict(row, answer='GOLD_SENTINEL_DO_NOT_USE', Explanation='RATIONALE_SENTINEL_DO_NOT_USE')
            other, _ = prepare_text_inputs(processor, model_row(poisoned), profile, 'cpu')
            assert inputs.input_ids.equal(other.input_ids)
            assert meta['frames'] == 0 and meta['video_grid_thw'] == []
            expected_text = prompt_for(safe).replace('Put your final answer in \\boxed{}.', '')
            expected_text += '\n' + (DIRECT_INSTRUCTION if profile == 'direct_textonly' else VIDEO_R1_INSTRUCTION)
            main_messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': expected_text}]}]
            main_without_video = [{'role': m['role'], 'content': [x for x in m['content'] if x['type'] != 'video']} for m in main_messages]
            assert text_messages(safe, profile) == main_without_video
            decoded = processor.tokenizer.decode(inputs.input_ids[0])
            assert '<|video_pad|>' not in decoded and '<|image_pad|>' not in decoded
            assert 'GOLD_SENTINEL_DO_NOT_USE' not in decoded and 'RATIONALE_SENTINEL_DO_NOT_USE' not in decoded
            hashes[row['id'] + ':' + profile] = hashlib.sha256(inputs.input_ids.numpy().tobytes()).hexdigest()
            counts[profile] += 1
    result = {'passed': True, 'protocol_sha256': sha(PROTOCOL), 'gpu_execution': False,
              'parser_cases': cases, 'profiles_checked': dict(counts),
              'exact_main_user_text_retained': True, 'visual_placeholders_absent': True,
              'gold_and_rationale_mutation_invariance': True,
              'frame_cache_or_media_read_by_input_preparer': False,
              'input_ids_sha256': hashes, 'updated_at': time.time()}
    atomic_json(OUT / 'cpu_audit.json', result)
    atomic_json(OUT / 'ready.json', {'ready': True, 'protocol_sha256': sha(PROTOCOL),
               'script_sha256': sha(__file__), 'cpu_audit_sha256': sha(OUT / 'cpu_audit.json'),
               'expected_requests': 56, 'launch_authorized_now': False,
               'command_after_root_releases_gpu0': 'REVIEW4_TEXTONLY_GPU0_RELEASED=1 /tmp/tekai324_deer/env/bin/python scripts/review4_visual_budget.py --run --gpu 0',
               'scope': cfg['scope']})
    print('CPU_READY', dict(counts), flush=True)


def admission(gpu, cfg):
    policy = load(RESOURCE_POLICY)
    assert gpu == 0 and os.environ.get('REVIEW4_TEXTONLY_GPU0_RELEASED') == '1', 'Wait for explicit root GPU0 release'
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
    state_path = OUT / 'status.json'
    deadline = time.time() + cfg['max_hours'] * 3600
    def state(stage, **extra):
        atomic_json(state_path, {'stage': stage, 'pid': os.getpid(), 'physical_gpu': gpu,
                    'deadline': deadline, 'updated_at': time.time(), **extra})
    state('admission')
    snapshots = admission(gpu, cfg)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    state('loading_model', admission=snapshots)
    import torch
    from review4_runtime import DenseRunner
    class TextOnlyRunner(DenseRunner):
        def prepare_inputs(self, row):
            return prepare_text_inputs(self.processor, row, self.cfg['textonly_profile'], 'cuda')
    runtime_cfg = {**config(), 'model_id': cfg['model']['id'], 'model_path': cfg['model']['path'],
                   'processor_path': cfg['model'].get('processor_path', cfg['model']['path']),
                   'max_new_tokens': cfg['max_new_tokens'], 'checkpoints': cfg['checkpoints'],
                   'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction'],
                   'answer_format': 'answer_tag', 'textonly_profile': PROFILES[0]}
    runner = TextOnlyRunner(runtime_cfg)
    counts = {}
    for profile in PROFILES:
        runner.cfg['textonly_profile'] = profile
        target, error_path = WORK / (profile + '.jsonl'), WORK / (profile + '_errors.jsonl')
        repair_incomplete_tail(target)
        repair_incomplete_tail(error_path)
        done = {r['id'] for r in raw_rows(target)}
        attempts = Counter()
        for error in raw_rows(error_path):
            attempts[error['id']] = max(attempts[error['id']], error['attempt'])
        for row in selected_rows(manifest):
            if row['id'] in done:
                continue
            while row['id'] not in done:
                assert time.time() < deadline, 'Finite one-hour deadline exhausted'
                assert attempts[row['id']] < cfg['max_attempts_per_item'], 'Finite per-item retries exhausted'
                try:
                    state('collecting', profile=profile, completed=len(done), expected=28, current_id=row['id'])
                    record = runner.collect(model_row(row), collect_probes=profile == 'native_textonly')
                    assert record['frames'] == 0 and record['video_grid_thw'] == []
                    record.update(gold=row['answer'], profile=profile, model_id=cfg['model']['id'],
                                  model_revision=cfg['model']['revision'], model_input_gold_redacted=True,
                                  physical_gpu=gpu, protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                                  visual_input='absent', execution_condition='shared_diagnostic_not_online_latency')
                    record = regrade(record, row['choices'])
                    with target.open('a') as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                        handle.flush()
                        os.fsync(handle.fileno())
                    done.add(row['id'])
                    print('TEXTONLY', profile, len(done), '/28', row['id'], record['full_tokens'], flush=True)
                except Exception as exc:
                    attempts[row['id']] += 1
                    with error_path.open('a') as handle:
                        handle.write(json.dumps({'id': row['id'], 'attempt': attempts[row['id']],
                                     'error': repr(exc), 'traceback': traceback.format_exc(), 'at': time.time()}) + '\n')
                    print('ERROR', row['id'], repr(exc), flush=True)
                    torch.cuda.empty_cache()
        counts[profile] = len(done)
    state('complete', completed=sum(counts.values()), expected=56, counts=counts)
    summarize()


def summarize():
    from round2_policy import replay_dense
    cfg, manifest = verify()
    lookup = {r['id']: r for r in selected_rows(manifest)}
    output = {'protocol_sha256': sha(PROTOCOL), 'scope': cfg['scope'], 'profiles': {}, 'updated_at': time.time()}
    for profile in PROFILES:
        path = WORK / (profile + '.jsonl')
        records = raw_rows(path)
        assert len(records) == len({r['id'] for r in records})
        assert all(r['id'] in lookup and r['protocol_sha256'] == sha(PROTOCOL) for r in records)
        if len(records) != 28:
            output['profiles'][profile] = {'complete': False, 'completed': len(records), 'expected': 28}
            continue
        records.sort(key=lambda r: r['id'])
        policies = cfg['policies'] if profile == 'native_textonly' else [{'name': 'direct', 'gate': 'none', 'mode': 'full'}]
        table = []
        for policy in policies:
            predictions = [replay_dense(r, policy) for r in records]
            for typ in ['pooled'] + sorted(manifest['types']):
                indexes = [i for i, r in enumerate(records) if typ == 'pooled' or r['subject'] == typ]
                n = len(indexes)
                table.append({'policy': policy['name'], 'type': typ, 'n': n,
                              'accuracy': sum(predictions[i]['answer'] == records[i]['gold'] for i in indexes) / n,
                              'output_tokens': sum(predictions[i]['tokens'] for i in indexes) / n,
                              'probe_input_tokens': sum(predictions[i]['probe_input_tokens'] for i in indexes) / n,
                              'harms': sum(records[i]['full_correct'] and predictions[i]['answer'] != records[i]['gold'] for i in indexes),
                              'gains': sum(not records[i]['full_correct'] and predictions[i]['answer'] == records[i]['gold'] for i in indexes)})
        output['profiles'][profile] = {'complete': True, 'completed': 28, 'expected': 28,
                    'raw_path': str(path), 'raw_sha256': sha(path), 'table': table,
                    'truncated_n': sum(r['truncated'] for r in records),
                    'invalid_answers': sum(r['final_answer'] is None for r in records)}
    output['complete'] = all(x['complete'] for x in output['profiles'].values())
    atomic_json(OUT / 'summary.json', output)
    print('SUMMARY_COMPLETE', output['complete'], flush=True)
    return output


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
