"""Read-only completed-study evidence audit, separate from scientific conclusions."""
import json
import time

from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense

OUT = ROOT / 'results/round2'


def audit():
    cfg = json.loads((ROOT / 'configs/round2.json').read_text())
    manifest = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    expected = {r['id']: r for r in manifest['development'] + manifest['mmvu_holdout'] + manifest['tempcompass_holdout']}
    hold = manifest['mmvu_holdout'] + manifest['tempcompass_holdout']
    assert len(hold) == len({r['source_group'] for r in hold}) == 300
    assert not {r['source_group'] for r in manifest['development']} & {r['source_group'] for r in hold}
    profiles = cfg['profiles'] + json.loads((ROOT / 'configs/spatiotemporal_budget.json').read_text())['profiles']
    counts = {}
    for profile in profiles:
        name = profile['name']
        for stage, expected_ids in [('development', {r['id'] for r in manifest['development']}),
                                    ('holdout', {r['id'] for r in hold})]:
            rows = read_jsonl(OUT / f'{name}__{stage}.jsonl')
            assert len(rows) == len({r['id'] for r in rows}) and {r['id'] for r in rows} == expected_ids, (name, stage)
            for row in rows:
                assert row['gold'] == expected[row['id']]['answer']
                assert row['video_id'] == expected[row['id']]['video_id']
                # Original dev traces predate the source-group metadata amendment.
                # Their source comes from the frozen id->clip->source manifest.
                if 'source_group' in row:
                    assert row['source_group'] == expected[row['id']]['source_group']
                else:
                    assert stage == 'development'
                assert row['full_correct'] == (row['final_answer'] == row['gold'])
            counts[name + ':' + stage] = len(rows)
    native = read_jsonl(OUT / 'videor1_f32__holdout.jsonl')
    policy = json.loads((OUT / 'frozen_safe_selection.json').read_text())['selection']['videor1_f32']['policy']
    assert policy.get('score') == 'margin' and policy['threshold'] == .75
    selected = [replay_dense(r, policy) for r in native]
    harms = sum(r['full_correct'] and p['answer'] != r['gold'] for r,p in zip(native, selected))
    gains = sum(not r['full_correct'] and p['answer'] == r['gold'] for r,p in zip(native, selected))
    assert harms == 0 and gains == 4
    actual = read_jsonl(OUT / 'timing_native_matched.jsonl')
    assert len(actual) == 288 and len({(r['id'], r['online_policy'], r['repeat']) for r in actual}) == 288
    assert all(r['replay_agrees'] for r in actual)
    latency = json.loads((OUT / 'paired_latency_analysis.json').read_text())['native']
    assert latency['matched_clean_n'] == 35 and latency['dataset_counts'] == {'mmvu': 24, 'tempcompass': 11}
    stress = json.loads((OUT / 'native_order_stress_summary.json').read_text())
    assert stress['collected_total_variants'] == stress['expected_total_variants'] == 204 and stress['sources'] == 48
    demo = json.loads((OUT / 'demo_verified.json').read_text())
    fast = json.loads((OUT / 'demo_fast_verified.json').read_text())
    assert demo['model_input_gold_redacted'] and fast['model_input_gold_redacted']
    assert [r['answer'] for r in demo['runs']] == ['C', 'E', 'C']
    assert [r['answer'] for r in fast['runs']] == ['B', 'B']
    result = {'passed': True, 'updated_at': time.time(), 'profile_counts': counts,
              'native_harms': harms, 'native_gains': gains, 'online_requests_verified': len(actual),
              'matched_clean_sources': 35, 'order_variants': 204, 'demo_verified': True,
              'limits': 'Checks stored traces and manifest contracts. It does not independently establish model training data provenance or universal safety.'}
    atomic_json(OUT / 'evidence_audit.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(audit()))
