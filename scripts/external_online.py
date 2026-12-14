"""Small balanced actual-online fidelity check on the third dataset, no retuning."""
import argparse
import json
import os
import time

from analyze_external import controls
from common import ROOT, atomic_json, permute, read_jsonl, repair_incomplete_tail
from round2_policy import replay_dense
from round2_runtime import DenseRunner
from round2_timing import gpu_audit
from run_external import runtime, load_profile

OUT = ROOT / 'results/external'


def plan():
    path = ROOT / 'configs/external_online.json'
    if path.exists():
        return json.loads(path.read_text())
    cfg = json.loads((ROOT / 'configs/external_validation.json').read_text())
    cells, rows = set(), []
    for row in cfg['rows']:
        cell = (row['subject'], row['duration_group'])
        if cell not in cells:
            rows.append(row['id'])
            cells.add(cell)
    assert len(rows) == 18
    result = {'frozen_at': time.time(), 'ids': rows, 'sampling': 'First frozen source in each of 18 domain-duration cells, independent of scores',
              'profiles': ['videor1_f32', 'auto_f32', 'auto_f16', 'base_cot_f32'],
              'native_and_base': ['full', 'fixed128', 'selected', 'devsafe_normalized'],
              'auto': ['full', 'auto', 'selected'], 'repeats': 1,
              'purpose': 'Verify real early-stop answers and complete output-token accounting against diagnostic replay. Timing claims require matched clean GPU cohorts.'}
    atomic_json(path, result)
    return result


def run(name):
    cfg = json.loads((ROOT / 'configs/external_validation.json').read_text())
    protocol = plan()
    profile = next(p for p in cfg['profiles'] if p['name'] == name)
    rows = [r for r in cfg['rows'] if r['id'] in protocol['ids']]
    refs = {r['id']: r for r in load_profile(name)}
    assert len(refs) >= 180 and all(r['id'] in refs for r in rows)
    policies = [p for p in controls(cfg, name) if p['name'] in protocol['auto' if name.startswith('auto_') else 'native_and_base']]
    target = OUT / (name + '_online.jsonl')
    status = OUT / (name + '_online_status.json')
    repair_incomplete_tail(target)
    done = {(r['id'], r['online_policy']) for r in read_jsonl(target)}
    runner = DenseRunner(runtime(cfg, profile))
    # Warmup from the old development sources, never included in online results.
    dev = json.loads((ROOT / 'configs/round2_manifest.json').read_text())['development'][0]
    warm = permute(dev, 0)
    warm['answer'] = ''
    runner.collect(warm, policy={'name': 'full', 'gate': 'none', 'mode': 'full'}, collect_probes=False)
    for i, row in enumerate(rows):
        order = policies[i % len(policies):] + policies[:i % len(policies)]
        for policy in order:
            key = (row['id'], policy['name'])
            if key in done:
                continue
            model_row = permute(row, 0)
            model_row['answer'] = ''
            before = gpu_audit()
            record = runner.collect(model_row, policy=policy)
            after = gpu_audit()
            predicted = replay_dense(refs[row['id']], policy)
            record.update(profile=name, gold=row['answer'], full_correct=record['final_answer'] == row['answer'],
                          repeat=0, physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          gpu_audit_before=before, gpu_audit_after=after,
                          gpu_clean_observed=before['clean_observed'] and after['clean_observed'],
                          replay_answer_agrees=record['final_answer'] == predicted['answer'],
                          replay_token_count_agrees=record['online_decode_tokens_including_probes'] == predicted['tokens'],
                          model_input_gold_redacted=True)
            record['replay_agrees'] = record['replay_answer_agrees'] and record['replay_token_count_agrees']
            with target.open('a') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            done.add(key)
            atomic_json(status, {'stage': 'running', 'completed': len(done), 'expected': len(rows)*len(policies), 'updated_at': time.time()})
            print(name, row['id'], policy['name'], 'replay', record['replay_agrees'], 'clean', record['gpu_clean_observed'], flush=True)
    atomic_json(status, {'stage': 'complete', 'completed': len(done), 'expected': len(rows)*len(policies), 'updated_at': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile')
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if args.freeze_only:
        plan()
    else:
        run(args.profile)
