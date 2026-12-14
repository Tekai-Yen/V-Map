"""CPU dev-only accuracy-floor selection, followed by post-hoc 480-row replay.

Owns only configs/review3_accuracy_cost.json and results/review3/accuracy_cost*.
Selection is frozen to disk before evaluation raw is opened. No target raw is read.
"""
import copy
import datetime
import hashlib
import json
from pathlib import Path
from collections import Counter

from analyze_review3_policies import observe, replay, metrics, read
from round2_policy import replay_dense

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review3'


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def save(suffix, value):
    path = OUT / ('accuracy_cost' + suffix)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def candidates(cfg):
    vmap = {'name': 'vmap_margin075', 'mode': 'confidence', 'family': 'margin', 'threshold': .75}
    policies = [{'name': 'full', 'mode': 'full'}, vmap,
                {**vmap, 'name': 't0_margin075', 'schedule': [0]}]
    policies += [{'name': f'fixed{b}', 'mode': 'fixed', 'budget': b} for b in cfg['fixed_budgets']]
    policies += [{'name': f'{f}_{t:g}', 'mode': 'confidence', 'family': f, 'threshold': t}
                 for f in ['raw', 'normalized', 'margin'] for t in cfg['thresholds']]
    assert len(policies) == 146
    return policies


def exact(policy):
    result = {'name': policy['name'], 'gate': 'none', 'mode': policy['mode']}
    if 'family' in policy:
        result.update(score=policy['family'], threshold=policy['threshold'])
    if 'budget' in policy:
        result['budget'] = policy['budget']
    if 'schedule' in policy:
        result['allowed_checkpoints'] = policy['schedule']
    return result


def family_of(policy):
    if policy.get('schedule') == [0]:
        return 't0-only'
    if policy['mode'] == 'fixed':
        return 'fixed-budget'
    return policy.get('family', 'full')


def select(table, tolerance):
    baseline = next(v for v in table if v['policy']['name'] == 'full')
    floor = baseline['accuracy'] - tolerance
    chosen = {}
    for family in ['raw', 'normalized', 'margin', 'fixed-budget', 't0-only', 'global']:
        eligible = [v for v in table if (family == 'global' or family_of(v['policy']) == family)
                    and v['accuracy'] >= floor - 1e-12]
        best = min(eligible, key=lambda v: (v['mean_output_tokens'], v['mean_probe_input_tokens'],
                                           -v['accuracy'], v['policy']['name'])) if eligible else baseline
        chosen[family] = {'policy': exact(best['policy']), 'development_metrics': best,
                          'accuracy_floor': floor, 'eligible_count': len(eligible),
                          'fallback_full': not bool(eligible)}
    return chosen


def diagnostic(rows, preds, policy):
    result = metrics(rows, preds)
    invalid = 0
    for row, pred in zip(rows, preds):
        attempted = []
        for cp in row['checkpoints']:
            if policy['mode'] == 'full':
                continue
            if policy['mode'] == 'fixed' and cp['thought_tokens'] != policy['budget']:
                continue
            if policy.get('schedule') is not None and cp['thought_tokens'] not in policy['schedule']:
                continue
            attempted.append(cp)
            if len(attempted) == pred['probe_calls']:
                break
        assert len(attempted) == pred['probe_calls']
        invalid += sum(not cp['neutral']['valid'] for cp in attempted)
    full_correct = sum(bool(row['full_correct']) for row in rows)
    result.update(full_correct_count=full_correct,
                  introduced_harm_rate_among_full_correct=result['harms'] / full_correct if full_correct else None,
                  invalid_probe_attempts=invalid,
                  invalid_final_prediction_count=sum(pred['answer'] not in row['label_to_original'] for row, pred in zip(rows, preds)))
    return result


def main():
    cfgpath = 'configs/review3_accuracy_cost.json'
    cfg = json.loads((ROOT / cfgpath).read_text())
    assert digest(cfg['source_design']) == cfg['source_design_sha256']
    manifest = json.loads((ROOT / cfg['development']['manifest']).read_text())
    dev = read(cfg['development']['path'])
    by_id = {r['id']: r for r in manifest['development']}
    assert len(dev) == 66 and {r['id'] for r in dev} == set(by_id)
    for row in dev:
        row['source_group'] = by_id[row['id']]['source_group']
        assert row['gold'] == by_id[row['id']]['answer']
        assert row['full_correct'] == (row['final_answer'] == row['gold'])
    assert len({r['source_group'] for r in dev}) == 40
    policies = candidates(cfg)
    dev_obs = [observe(r) for r in dev]
    table = [{'policy': p, **metrics(dev, [replay(o, p) for o in dev_obs])} for p in policies]
    selected = select(table, cfg['primary_accuracy_tolerance'])
    legacy_path = 'results/round2/frozen_joint_selection.json'
    legacy = json.loads((ROOT / legacy_path).read_text())['selection']['videor1_f32']['policy']
    assert legacy == {'name': 'none_confidence_0.35', 'gate': 'none', 'mode': 'confidence', 'threshold': .35}
    # Count target records only; no target JSON is parsed, no labels/predictions inspected.
    target_counts = {}
    for profile in ['native', 'direct_boxed', 'direct_tag', 'auto', 'eva']:
        path = OUT / f'nextqa_{profile}.jsonl'
        target_counts[profile] = sum(bool(line.strip()) for line in path.open()) if path.exists() else 0
    freeze = {'selected_at_utc': now(), 'design_sha256': digest(cfgpath),
              'selection_inputs_sha256': {p: digest(p) for p in [cfg['development']['path'], cfg['development']['manifest']]},
              'source_sha256': {p: digest(p) for p in ['scripts/analyze_review3_accuracy_cost.py',
                                    'scripts/analyze_review3_policies.py', 'scripts/round2_policy.py', legacy_path]},
              'target_outcomes_opened': False, 'nextqa_record_counts_at_selection': target_counts,
              'selection': selected, 'sensitivity': {str(t): select(table, t) for t in cfg['sensitivity_tolerances']},
              'legacy_frozen_joint_native_policy': legacy,
              'native_policies': {f: v['policy'] for f, v in selected.items()},
              'replay_schema': 'round2_policy.replay_dense(record, native_policies[family]); no refit',
              'historical_primary': {'name': 'vmap_margin075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75},
              'warnings': ['1pp is an empirical development operating target, not equivalence or a statistical guarantee.',
                           'At n=66, 1 question=1.515pp; 0pp and 1pp permit the same integer correct count.',
                           'Original 480 evaluation is post-hoc; H/G is diagnostic, not a selection constraint.']}
    frozen_path = OUT / 'accuracy_cost_selected.json'
    if frozen_path.exists():
        existing = json.loads(frozen_path.read_text())
        assert existing['selection'] == selected
        assert existing['design_sha256'] == digest(cfgpath)
        assert existing['sensitivity'] == freeze['sensitivity']
        freeze = existing  # Never replace original pre-target selection/timestamp/hash.
    else:
        assert all(count == 0 for count in target_counts.values()), target_counts
        frozen_path = save('_selected.json', freeze)
    frozen_hash = digest(str(frozen_path.relative_to(ROOT)))
    save('_dev_grid.json', {'selected_sha256': frozen_hash, 'development_grid': table})
    # Evaluation is intentionally opened only after exact selected policy file exists.
    evaluation = sum((read(p) for p in cfg['evaluation']['paths']), [])
    assert len(evaluation) == 480
    assert dict(Counter(r['dataset'] for r in evaluation)) == cfg['evaluation']['datasets']
    assert len({r['source_group'] for r in evaluation}) == 480
    assert not {r['source_group'] for r in dev} & {r['source_group'] for r in evaluation}
    eqchecks = 0
    for row in dev + evaluation:
        assert row['full_correct'] == (row['final_answer'] == row['gold'])
        poisoned = {**row, 'gold': 'POISON', 'full_correct': not row['full_correct'], 'source_group': 'POISON'}
        assert observe(row) == observe(poisoned)
        for policy in policies:
            a = replay(observe(row), policy)
            b = replay_dense(row, exact(policy))
            assert (a['answer'], a['output'], a['probe_input'], a['probe_calls']) == (b['answer'], b['tokens'], b['probe_input_tokens'], b['probe_calls'])
            assert replay(observe(poisoned), policy) == a
            eqchecks += 1
    # Re-selecting on dev is unaffected by every evaluation gold being poisoned.
    poisoned_evaluation = [{**r, 'gold': 'POISON', 'full_correct': False} for r in evaluation]
    assert select(table, cfg['primary_accuracy_tolerance']) == selected
    assert all(observe(a) == observe(b) for a, b in zip(evaluation, poisoned_evaluation))
    named = {'full': policies[0], 'historical_vmap075': policies[1],
             'legacy_frozen_joint_raw035': {'name': 'none_confidence_0.35', 'mode': 'confidence', 'family': 'raw', 'threshold': .35}}
    for family, entry in selected.items():
        named['selected_' + family] = next(p for p in policies if p['name'] == entry['policy']['name'])
    result = []
    for label, policy in named.items():
        preds = [replay(observe(row), policy) for row in evaluation]
        for dataset in ['pooled'] + sorted({r['dataset'] for r in evaluation}):
            ids = [i for i, r in enumerate(evaluation) if dataset == 'pooled' or r['dataset'] == dataset]
            result.append({'comparison': label, 'dataset': dataset, 'policy': exact(policy),
                           **diagnostic([evaluation[i] for i in ids], [preds[i] for i in ids], policy)})
    save('_replay.json', {'status': 'post-hoc descriptive; complete 480 original evaluation', 'selected_sha256': frozen_hash,
                         'evaluation_inputs_sha256': {p: digest(p) for p in cfg['evaluation']['paths']}, 'table': result})
    save('_audit.json', {'passed': True, 'cpu_only': True, 'development_questions': 66, 'development_sources': 40,
                        'evaluation_questions': 480, 'candidate_count': 146, 'replay_dense_equality_checks': eqchecks,
                        'gold_poison_prediction_invariance_all_candidates_all_rows': True,
                        'evaluation_gold_poison_selection_invariance': True,
                        'selection_function_inputs': ['development metrics table', 'frozen tolerance'],
                        'selected_written_before_evaluation_open': True, 'nextqa_outcomes_opened': False,
                        'nextqa_all_zero_at_selection': all(v == 0 for v in target_counts.values()),
                        'selected_sha256': frozen_hash, 'config_sha256': digest(cfgpath),
                        'diagnostic_source_amendment': {
                            'reason': 'Fix invalid-output diagnostic to use raw label_to_original (raw has no choices field); add read-only complete-target helper. Frozen decisions unchanged.',
                            'frozen_script_sha256': freeze['source_sha256']['scripts/analyze_review3_accuracy_cost.py'],
                            'current_script_sha256': digest('scripts/analyze_review3_accuracy_cost.py')}})
    lines = ['# Accuracy / cost objective amendment', '',
             'Dev only: 66 questions / 40 sources. Select minimum output with accuracy >= full minus 1pp; H/G is diagnostic. '
             'Exactly the existing 146 policies; t0-only is the existing .75 singleton. Original 480 outcomes were previously inspected, '
             'so the following replay is post-hoc descriptive. Historical V-MAP .75 remains unchanged.', '',
             'All five NExTQA profiles had 0 raw records at design freeze and exact policy selection; no target outcomes were opened.', '',
             '| Family | Selected | Dev accuracy | Dev output | H/G |', '|---|---|---:|---:|---:|']
    for family, entry in selected.items():
        m = entry['development_metrics']
        lines.append(f"| {family} | {entry['policy']['name']} | {100*m['accuracy']:.3f}% | {m['mean_output_tokens']:.3f} | {m['harms']}/{m['gains']} |")
    lines += ['', '1pp at n=66 permits no loss of an integer correct answer; 0pp gives the same floor decisions. '
              'The 2pp sensitivity allows one fewer correct. Sensitivities are diagnostic and never choose the recommendation.', '',
              '| Comparison | Dataset | Accuracy | Output | Probe input | H/G | Invalid probes |', '|---|---|---:|---:|---:|---:|---:|']
    for m in result:
        lines.append(f"| {m['comparison']} | {m['dataset']} | {100*m['accuracy']:.3f}% | {m['mean_output_tokens']:.3f} | {m['mean_probe_input_tokens']:.3f} | {m['harms']}/{m['gains']} | {m['invalid_probe_attempts']} |")
    lines += ['', 'Output includes every attempted one-token readout; suffix inputs count separately, including invalid readouts. '
              'Invalid readouts never stop; absent checkpoints fall back to full. No actual online latency is inferred from tokens or replay time. '
              'A nonsignificant p-value does not establish equivalent accuracy.', '',
              'Exact transfer API: `round2_policy.replay_dense(record, selected["native_policies"][family])`, '
              'where selected is `results/review3/accuracy_cost_selected.json`. Preserve this frozen file; never refit on NExTQA.', '',
              'Latency priority: benchmark the frozen margin .40 family candidate (old480 output 73.169, accuracy 64.167%) '
              'alongside the dev-global raw .325 candidate, full, and same-weight direct once complete. Margin .40 is a '
              'post-hoc measurement priority, not a replacement global selector or a target-tuned recommendation. '
              'No adaptive necessity claim is supported until direct controls and measured end-to-end latency are available.', '',
              'Dataset caveat: the 1pp floor is development-pooled only. On old480 Video-MME, margin .40 is 57.778% '
              'versus full 60.000%; normalized .70 is 58.333%. Pooled proximity does not guarantee per-dataset proximity.', '',
              f'Frozen selected SHA256: `{frozen_hash}`. Equality and label-isolation audit: `{eqchecks}` policy-row checks.']
    (OUT / 'accuracy_cost_notes.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'selected_sha256': frozen_hash, 'selection': {k:v['policy'] for k,v in selected.items()},
                      'pooled': [r for r in result if r['dataset'] == 'pooled']}, indent=2))


def nextqa():
    selected_path = OUT / 'accuracy_cost_selected.json'
    frozen = json.loads(selected_path.read_text())
    target = OUT / 'nextqa_native.jsonl'
    rows = [json.loads(line) for line in target.read_text().splitlines() if line.strip()] if target.exists() else []
    # Never expose incomplete target scores. This mode has no selector call.
    if len(rows) != 180 or len({r['id'] for r in rows}) != 180:
        save('_nextqa.json', {'status': 'pending', 'completed': len(rows), 'expected': 180,
                             'selected_sha256': digest(str(selected_path.relative_to(ROOT))),
                             'policies_refit': False, 'scores_published': False})
        print(json.dumps({'status': 'pending', 'completed': len(rows), 'expected': 180}))
        return
    assert all(r['dataset'] == 'nextqa' for r in rows)
    assert len({r['source_group'] for r in rows}) == 180
    config = json.loads((ROOT / 'configs/review3_nextqa.json').read_text())
    assert {r['id'] for r in rows} == {r['id'] for r in config['rows']}
    by_id = {r['id']: r for r in config['rows']}
    for row in rows:
        assert row['gold'] == by_id[row['id']]['answer']
        assert row['full_correct'] == (row['final_answer'] == row['gold'])
    exact_policies = {'full': {'name': 'full', 'gate': 'none', 'mode': 'full'},
                      'historical_vmap075': frozen['historical_primary'],
                      'legacy_frozen_joint_raw035': frozen['legacy_frozen_joint_native_policy'],
                      **{'selected_' + k: v for k, v in frozen['native_policies'].items()}}
    result = []
    for label, q in exact_policies.items():
        p = {'name': q['name'], 'mode': q['mode']}
        if 'score' in q or 'threshold' in q:
            p.update(family=q.get('score', 'raw'), threshold=q['threshold'])
        if 'budget' in q:
            p['budget'] = q['budget']
        if 'allowed_checkpoints' in q:
            p['schedule'] = q['allowed_checkpoints']
        preds = [replay(observe(r), p) for r in rows]
        for r, a in zip(rows, preds):
            b = replay_dense(r, q)
            assert (a['answer'], a['output'], a['probe_input'], a['probe_calls']) == (b['answer'], b['tokens'], b['probe_input_tokens'], b['probe_calls'])
        for subject in ['pooled'] + sorted({r['subject'] for r in rows}):
            ids = [i for i, r in enumerate(rows) if subject == 'pooled' or r['subject'] == subject]
            result.append({'comparison': label, 'dataset': 'nextqa', 'subject': subject, 'policy': q,
                           **diagnostic([rows[i] for i in ids], [preds[i] for i in ids], p)})
    save('_nextqa.json', {'status': 'complete', 'scope': 'Frozen pre-target accuracy-cost transfer; no refit',
                         'completed': 180, 'expected': 180, 'policies_refit': False,
                         'selected_sha256': digest(str(selected_path.relative_to(ROOT))),
                         'raw_sha256': digest(str(target.relative_to(ROOT))), 'table': result,
                         'latency_claim': False})
    print(json.dumps({'status': 'complete', 'rows': len(result)}))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--nextqa', action='store_true', help='Replay immutable selected policies only after complete native180')
    args = parser.parse_args()
    nextqa() if args.nextqa else main()
