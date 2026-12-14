"""Bounded CPU utility-learning stress test on the previously inspected 660.

Two fixed models, no parameter/threshold search. New target collection is
already underway: the late freeze is outcome-blind, not pre-generation.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from common import ROOT, atomic_json

OUT = ROOT / 'results/review4/utility_probe'
FROZEN = OUT / 'frozen_models.json'
INPUTS = ['results/round2/videor1_f32__holdout.jsonl', 'results/external/videor1_f32.jsonl', 'results/review3/nextqa_native.jsonl']
NAMES = ['margin32', 'normalized_entropy32', 'option_mass32', 'log_option_mass32', 'max_normalized32', 'log_raw32']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def features(record):
    cp = next((c for c in record['checkpoints'] if c['thought_tokens'] == 32), None)
    if cp is None or not cp['neutral']['valid']:
        return None
    p = cp['neutral']
    q = np.asarray(p['normalized_option_probs'], float)
    return [float(p['margin']), float(-sum(q * np.log(np.maximum(q, 1e-30))) / math.log(len(q))),
            float(p['option_mass']), math.log(max(p['option_mass'], 1e-30)), float(max(q)),
            math.log(max(p['raw_confidence'], 1e-30))]


def score(x, model):
    z = (np.asarray(x) - np.asarray(model['mean'])) / np.asarray(model['scale'])
    logits = np.asarray(model['coef']) @ z + np.asarray(model['intercept'])
    if model['kind'] == 'current_error':
        return float(1 / (1 + np.exp(-np.clip(logits[0], -700, 700))))
    probs = softmax(logits)
    return float(np.dot(probs, model['classes']))


def replay(record, model, supplied_score=None):
    cp = next((c for c in record['checkpoints'] if c['thought_tokens'] == 32), None)
    x = features(record)
    calls = int(cp is not None)
    value = score(x, model) if x is not None and supplied_score is None else supplied_score
    stop = x is not None and value <= model['threshold']
    return {'answer': cp['neutral']['answer'] if stop else record['final_answer'],
            'tokens': cp['total_tokens'] + calls if stop else record['full_tokens'] + calls,
            'probe_input_tokens': cp['neutral']['input_tokens'] if cp else 0,
            'continue_score': value, 'stop': bool(stop)}


def metric(rows, pred):
    return {'n': len(rows), 'correct': sum(p['answer'] == r['gold'] for r, p in zip(rows, pred)),
            'mean_output': float(np.mean([p['tokens'] for p in pred])),
            'harms': sum(r['full_correct'] and p['answer'] != r['gold'] for r, p in zip(rows, pred)),
            'gains': sum(not r['full_correct'] and p['answer'] == r['gold'] for r, p in zip(rows, pred))}


def fit_export(x, y, kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1, class_weight=None, max_iter=1000, solver='lbfgs').fit(scaler.transform(x), y)
    return {'kind': kind, 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
            'classes': model.classes_.tolist(), 'coef': model.coef_.tolist(), 'intercept': model.intercept_.tolist(),
            'threshold': .5 if kind == 'current_error' else .02}


def train():
    assert not FROZEN.exists(), 'Never overwrite frozen models'
    OUT.mkdir(parents=True, exist_ok=True)
    design = {'at': time.time(), 'features': NAMES, 'input_sha256': {p: sha(ROOT / p) for p in INPUTS},
              'models': ['current_error logistic threshold .5', 'signed continuation utility multinomial logistic threshold .02'],
              'C': 1, 'class_weight': None, 'hyperparameter_search': False, 'threshold_search': False,
              'source': 'Previously inspected660 now explicitly development data for this exploratory branch.',
              'late_freeze': 'New target generation already underway; no new-target raw records or scores read by this script. Not pre-generation confirmation.',
              'new_target_inputs_read': [], 'script_sha256': sha(__file__),
              'cost': 'Single t32 answer readout, one output + actual suffix tokens. No t0 or extra prefill. CPU decision latency not measured.'}
    atomic_json(OUT / 'design.json', design)
    rows = sum([read(ROOT / p) for p in INPUTS], [])
    assert len(rows) == len({r['id'] for r in rows}) == len({r['source_group'] for r in rows}) == 660
    valid = [i for i, r in enumerate(rows) if features(r) is not None]
    x = np.asarray([features(rows[i]) for i in valid])
    yutility, yerror = [], []
    for i in valid:
        r = rows[i]
        short = next(c for c in r['checkpoints'] if c['thought_tokens'] == 32)['neutral']['answer']
        correct = short == r['gold']
        yutility.append(int(r['full_correct']) - int(correct))
        yerror.append(int(not correct))
        poisoned = {**r, 'gold': 'POISON', 'full_correct': 'POISON', 'final_answer': 'POISON',
                    'text': 'POISON', 'source_group': 'POISON', 'subject': 'POISON',
                    'checkpoints': [c for c in r['checkpoints'] if c['thought_tokens'] <= 32]}
        assert features(r) == features(poisoned)
    yutility, yerror = np.asarray(yutility), np.asarray(yerror)
    final, evaluation = {}, []
    for kind, y in [('current_error', yerror), ('signed_utility', yutility)]:
        exported = fit_export(x, y, kind)
        final[kind] = exported
        # Deterministic source folds; this is development cross-fitting only.
        for split in ['source5fold', 'leave_dataset_out']:
            folds = [int(hashlib.sha256(rows[i]['source_group'].encode()).hexdigest(), 16) % 5 for i in valid] if split == 'source5fold' else [rows[i]['dataset'] for i in valid]
            predictions = [None] * len(valid)
            for fold in sorted(set(folds)):
                train_ids = [j for j, f in enumerate(folds) if f != fold]
                test_ids = [j for j, f in enumerate(folds) if f == fold]
                fitted = fit_export(x[train_ids], y[train_ids], kind)
                for j in test_ids:
                    predictions[j] = score(x[j], fitted)
            lookup = dict(zip(valid, predictions))
            replayed = [replay(r, exported, supplied_score=lookup.get(i)) for i, r in enumerate(rows)]
            evaluation.append({'kind': kind, 'split': split, 'scope': 'Development diagnostic, not untouched evaluation.', **metric(rows, replayed)})
    frozen = {'design': design, 'frozen_at': time.time(), 'models': final, 'features': NAMES, 'training_n': 660,
              'valid_t32': len(valid), 'utility_class_counts': dict(Counter(map(str, yutility))),
              'closed_rule': 'No further threshold/hyperparameter tuning. Preserve negative transfer and stop if simple controls cover frontier.',
              'source_hashes': {str(Path(__file__).relative_to(ROOT)): sha(__file__)}}
    atomic_json(FROZEN, frozen)
    atomic_json(OUT / 'development_diagnostics.json', {'table': evaluation, 'features_poison_checks': len(valid),
                'frozen_sha256': sha(FROZEN), 'target_outcomes_read': False})
    print(json.dumps({'frozen_sha256': sha(FROZEN), 'table': evaluation, 'utility_counts': frozen['utility_class_counts']}), flush=True)


def evaluate_target():
    from review4_hard_transfer import verify, all_records
    frozen = json.loads(FROZEN.read_text())
    assert sha(__file__) == frozen['design']['script_sha256']
    cfg, manifest = verify()
    rows = all_records('native32')
    assert len(rows) == len(manifest['rows']) == 140, 'No partial target evaluation'
    table = []
    for kind, model in frozen['models'].items():
        pred = [replay(r, model) for r in rows]
        table.append({'kind': kind, **metric(rows, pred)})
    result = {'complete': True, 'n': 140, 'table': table, 'frozen_sha256': sha(FROZEN),
              'scope': frozen['design']['late_freeze'], 'no_target_refit': True, 'primary_policy_replaced': False,
              'training_scope': 'Old660 reused as development; not old660 evaluation improvement.', 'updated_at': time.time()}
    atomic_json(OUT / 'holmes_transfer.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', action='store_true')
    p.add_argument('--evaluate-target', action='store_true')
    a = p.parse_args()
    train() if a.train else evaluate_target() if a.evaluate_target else p.error('Choose a mode')
