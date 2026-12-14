"""Audit frozen sources, probability readouts, online replay and frame caches."""
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from common import ROOT, atomic_json, read_jsonl, stable_hash, regrade_mcq
from round2_policy import replay_dense
from run_external import load_profile

OUT = ROOT / 'results/external'


def snapshot():
    target = OUT / 'frozen_input_hashes.json'
    if target.exists():
        return json.loads(target.read_text())
    files = ['configs/external_validation.json', 'configs/external_score_family_controls.json',
             'configs/external_online.json', 'configs/round2_manifest.json',
             'results/round2/frozen_joint_selection.json', 'results/round2/frozen_safe_selection.json']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    atomic_json(target, hashes)
    return hashes


def audit(require_complete=False):
    hashes = snapshot()
    for name, digest in hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f'Frozen input changed: {name}'
    sensitivity_path = ROOT / 'configs/external_grid_sensitivity.json'
    sensitivity_hash_path = OUT / 'frozen_supplement_hashes.json'
    if sensitivity_path.exists():
        digest = hashlib.sha256(sensitivity_path.read_bytes()).hexdigest()
        if not sensitivity_hash_path.exists():
            atomic_json(sensitivity_hash_path, {'configs/external_grid_sensitivity.json': digest})
        assert json.loads(sensitivity_hash_path.read_text())['configs/external_grid_sensitivity.json'] == digest
    cfg = json.loads((ROOT / 'configs/external_validation.json').read_text())
    old = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    expected = {r['id']: r for r in cfg['rows'] + old['development'] + old['mmvu_holdout'] + old['tempcompass_holdout']}
    assert len(cfg['rows']) == 180 and len({r['source_group'] for r in cfg['rows']}) == 180
    assert set(Counter((r['subject'], r['duration_group']) for r in cfg['rows']).values()) == {10}
    assert cfg['new_target_calibration'] is False and cfg['audio'] is False and cfg['subtitles'] is False
    stats = {}
    for profile in cfg['profiles']:
        name = profile['name']
        rows = load_profile(name)
        assert len(rows) == len({r['id'] for r in rows}), name
        target_count = 546 if name.startswith('base_') else 180
        if require_complete:
            assert len(rows) == target_count, (name, len(rows), target_count)
        probes = 0
        for row in rows:
            ref = expected[row['id']]
            assert row['gold'] == ref['answer'] and row['source_group'] == ref['source_group']
            assert row['model_input_gold_redacted'] is True
            assert row['frames'] == profile['frames']
            assert row['full_correct'] == (row['final_answer'] == row['gold'])
            assert row['model_revision'] == cfg['models'][profile['model']]['revision']
            for cp in row['checkpoints']:
                probe = cp['neutral']
                probs = probe['normalized_option_probs']
                assert len(probs) == len(ref['choices'])
                assert math.isclose(sum(probs), 1, abs_tol=2e-6)
                ordered = sorted(probs, reverse=True)
                assert math.isclose(probe['margin'], ordered[0]-ordered[1], abs_tol=2e-6)
                assert math.isclose(probe['option_mass'], sum(probe['option_probs']), abs_tol=1e-6)
                assert probe['answer'] in ref['choices']
                probes += 1
        online = [regrade_mcq(r) for r in read_jsonl(OUT / (name + '_online.jsonl'))]
        assert len(online) == len({(r['id'], r['online_policy']) for r in online})
        if require_complete and name != 'base_default_f32':
            assert len(online) == (54 if name.startswith('auto_') else 72)
        reference={r['id']:r for r in rows}
        mismatches=[]
        for record in online:
            predicted=replay_dense(reference[record['id']],record['policy_config'])
            if record['final_answer']!=predicted['answer'] or record['online_decode_tokens_including_probes']!=predicted['tokens']:
                mismatches.append(record['id']+':'+record['online_policy'])
        # Numerical sensitivity is reported, not discarded; investigate nonzero lists.
        stats[name] = {'collected': len(rows), 'expected': target_count, 'probes_checked': probes,
                       'online_requests': len(online), 'online_replay_mismatches': mismatches,
                       'parse_failures': sum(r['final_answer'] is None for r in rows),
                       'think_template_rate': sum(r['has_think'] and r['has_end_think'] for r in rows)/len(rows) if rows else None}
    ready = list(Path('/tmp/tekai324_deer/external/ready').glob('*.json'))
    if require_complete:
        import numpy as np
        assert len(ready) == 180
        for row in cfg['rows']:
            for count in [16,32]:
                key = stable_hash(f"{row['video_id']}:{count}:100352:12544")[:24]
                with np.load(Path('/tmp/tekai324_deer/frames') / (key + '.npz')) as cache:
                    frames, timestamps = cache['frames'], cache['timestamps']
                    assert frames.shape[0] == count and frames.shape[-1] == 3
                    assert frames.shape[1] * frames.shape[2] <= 100352
                    assert np.all(np.diff(timestamps) >= 0) and timestamps[-1] > timestamps[0]
                    assert math.isfinite(float(cache['fps']))
    result = {'updated_at': time.time(), 'completed_scope_required': require_complete,
              'passed': True, 'ready_videos': len(ready), 'profiles': stats,
              'frames_checked': require_complete, 'frozen_inputs_unchanged': True,
              'limits': 'Declared model revisions are checked, not cryptographic identity against remote weights. Nonzero online replay mismatches remain visible and require interpretation.'}
    atomic_json(OUT / 'audit.json', result)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    audit(parser.parse_args().require_complete)
