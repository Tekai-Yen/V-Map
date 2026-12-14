"""Same-development, same-zero-observed-harm calibration for each score family."""
import json
import time

from analyze_round2 import evaluate
from common import ROOT, atomic_json, read_jsonl
from round2_policy import candidate_policies


def freeze():
    path = ROOT / 'configs/external_score_family_controls.json'
    if path.exists():
        return json.loads(path.read_text())
    cfg = json.loads((ROOT / 'configs/round2.json').read_text())
    dev = read_jsonl(ROOT / 'results/round2/videor1_f32__development.jsonl')
    assert len(dev) == 66
    policies = candidate_policies(cfg['checkpoints'], native=True, thresholds=cfg['confidence_thresholds'])
    selected = {}
    for score in ['raw', 'normalized', 'margin']:
        family = [p for p in policies if p.get('mode') == 'confidence' and p.get('score', 'raw') == score and not p.get('allowed_checkpoints')]
        table = [evaluate(dev, p) for p in family]
        eligible = [r for r in table if r['harms_vs_full'] == 0]
        best = min(eligible, key=lambda r: (r['mean_decode_tokens'], r['mean_probe_input_tokens'], -r['accuracy'])) if eligible else None
        selected[score] = {'policy': dict(best['policy'], name='devsafe_' + score) if best else
                          {'name': 'devsafe_' + score, 'gate': 'none', 'mode': 'full'},
                          'development_metrics': best, 'grid': [p['threshold'] for p in family]}
    result = {'frozen_at': time.time(), 'development_source': 'Original 66 MMVU dev questions / 40 sources; Video-R1 only',
              'rule': 'Minimum output tokens with zero observed dev harms in each score family; no target fitting',
              'timing_scope': 'Fairness supplement after original 300-video analysis, before any completed Video-MME aggregate. Original 300 evaluations of these newly separated controls are post-hoc. Primary frozen policy remains unchanged.',
              'base_transfer': 'Use same Video-R1 thresholds without base-specific tuning', 'families': selected}
    atomic_json(path, result)
    return result


if __name__ == '__main__':
    freeze()
