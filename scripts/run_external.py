"""Frozen cross-dataset/model evaluation; streams prepared media and resumes safely.

Full trajectories include diagnostic probes; these wall times are NOT online latency.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from common import ROOT, atomic_json, config, permute, read_jsonl, repair_incomplete_tail, regrade_mcq
from round2_runtime import DenseRunner

OUT = ROOT / 'results/external'
ASSIGNMENTS = {'native': ['videor1_f32'], 'auto32': ['auto_f32'], 'auto16': ['auto_f16'],
               'base': ['base_cot_f32'], 'default': ['base_default_f32'],
               'base_mmvu': ['base_cot_f32'], 'base_temp': ['base_cot_f32'],
               'default_tail': ['base_default_f32'], 'default_temp': ['base_default_f32']}


def output_path(name, worker):
    suffix = '__mmvu' if worker == 'base_mmvu' else '__tempcompass' if worker == 'base_temp' else ''
    if worker == 'default_tail':
        suffix = '__mmvu_tail'
    elif worker == 'default_temp':
        suffix = '__tempcompass'
    return OUT / (name + suffix + '.jsonl')


def load_profile(name):
    rows = read_jsonl(OUT / (name + '.jsonl'))
    if name == 'base_cot_f32':
        rows += read_jsonl(OUT / (name + '__mmvu.jsonl'))
        rows += read_jsonl(OUT / (name + '__tempcompass.jsonl'))
    if name == 'base_default_f32':
        rows += read_jsonl(OUT / (name + '__mmvu_tail.jsonl'))
        rows += read_jsonl(OUT / (name + '__tempcompass.jsonl'))
    return [regrade_mcq(r) for r in rows]


def runtime(cfg, profile):
    model = cfg['models'][profile['model']]
    return {**config(), 'model_id': model['id'], 'model_path': model['path'],
            'processor_path': model.get('processor_path', model['path']), 'frames': profile['frames'],
            'max_pixels': 100352, 'answer_format': 'boxed' if profile.get('prompt_mode') == 'base_default' else model['answer_format'],
            'prompt_mode': profile.get('prompt_mode'), 'checkpoints': cfg['checkpoints'],
            'max_new_tokens': cfg['max_new_tokens'], 'max_gpu_memory_fraction': .42}


def run(worker):
    deadline = time.time() + 24 * 3600
    status_path = OUT / (worker + '_status.json')
    cfg_path = ROOT / 'configs/external_validation.json'
    while not cfg_path.exists():
        if time.time() > deadline:
            raise TimeoutError('No frozen manifest within 24h')
        atomic_json(status_path, {'stage': 'waiting_for_frozen_manifest', 'updated_at': time.time()})
        time.sleep(10)
    cfg = json.loads(cfg_path.read_text())
    profiles = {p['name']: p for p in cfg['profiles']}
    old = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    done = {}
    for name in ASSIGNMENTS[worker]:
        target = output_path(name, worker)
        repair_incomplete_tail(target)
        done[name] = {r['id'] for r in read_jsonl(target)}
    runner = None
    current_model = None
    failures = {}
    while time.time() < deadline:
        pending = []
        for name in ASSIGNMENTS[worker]:
            # Both base prompt protocols are run on all three held-out datasets.
            # Reusing MMVU dev is diagnostic only: no parameter selection here.
            rows = list(cfg['rows'])
            if worker == 'base':
                rows += old['development']
            elif worker == 'base_mmvu':
                rows = old['mmvu_holdout']
            elif worker == 'base_temp':
                rows = old['tempcompass_holdout']
            elif worker == 'default':
                rows += old['development'] + old['mmvu_holdout'][:90]
            elif worker == 'default_tail':
                rows = old['mmvu_holdout'][90:]
            elif worker == 'default_temp':
                rows = old['tempcompass_holdout']
            for row in rows:
                if row['id'] in done[name]:
                    continue
                ready = row['dataset'] != 'videomme' or (Path('/tmp/tekai324_deer/external/ready') / (row['id'] + '.json')).exists()
                pending.append((name, row, ready))
        if not pending:
            atomic_json(status_path, {'stage': 'complete', 'counts': {k: len(v) for k, v in done.items()}, 'updated_at': time.time()})
            return
        ready = [(name, row) for name, row, available in pending if available and failures.get((name, row['id']), 0) < 3]
        if not ready:
            if all(failures.get((n, r['id']), 0) >= 3 for n, r, _ in pending):
                raise RuntimeError('All remaining rows failed three times; inspect errors without changing sample')
            atomic_json(status_path, {'stage': 'waiting_for_media', 'remaining': len(pending), 'counts': {k: len(v) for k, v in done.items()}, 'updated_at': time.time()})
            time.sleep(15)
            continue
        # A batch per model avoids repeated weight loading while still prioritizing Video-MME.
        for name, row in ready[:30]:
            profile = profiles[name]
            rcfg = runtime(cfg, profile)
            try:
                if runner is None or current_model != rcfg['model_path']:
                    runner = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    runner = DenseRunner(rcfg)
                    current_model = rcfg['model_path']
                runner.cfg = rcfg
                # Redact gold before model invocation, restore only for offline grading.
                model_row = permute(row, 0)
                model_row['answer'] = ''
                result = runner.collect(model_row, collect_probes=profile.get('prompt_mode') != 'base_default')
                result['gold'] = row['answer']
                result['full_correct'] = result['final_answer'] == row['answer']
                result.update({'profile': name, 'model_id': cfg['models'][profile['model']]['id'],
                               'model_revision': cfg['models'][profile['model']]['revision'],
                               'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'model_input_gold_redacted': True,
                               'duration_group': row.get('duration_group'), 'external_freeze_time': cfg['frozen_at']})
                with output_path(name, worker).open('a') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                done[name].add(row['id'])
                atomic_json(status_path, {'stage': 'collecting', 'profile': name, 'last_id': row['id'],
                                         'counts': {k: len(v) for k, v in done.items()}, 'updated_at': time.time()})
                print(name, row['id'], 'tokens', result['full_tokens'], 'probes', len(result['checkpoints']), flush=True)
            except Exception as exc:
                key = (name, row['id'])
                failures[key] = failures.get(key, 0) + 1
                with (OUT / (worker + '_errors.jsonl')).open('a') as f:
                    f.write(json.dumps({'profile': name, 'id': row['id'], 'error': repr(exc), 'attempt': failures[key], 'time': time.time()}) + '\n')
                print('ERROR', key, repr(exc), flush=True)
                runner = None
                current_model = None
                gc.collect()
                torch.cuda.empty_cache()
    raise TimeoutError('Finite 24-hour external collection budget reached')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=list(ASSIGNMENTS), required=True)
    run(parser.parse_args().worker)
