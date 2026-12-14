"""Equal-resolution dev-only threshold-grid sensitivity, not a new primary method."""
import json
import time

from analyze_round2 import evaluate
from common import ROOT, atomic_json, read_jsonl


def freeze():
    path = ROOT / 'configs/external_grid_sensitivity.json'
    if path.exists():
        return json.loads(path.read_text())
    dev = read_jsonl(ROOT / 'results/round2/videor1_f32__development.jsonl')
    assert len(dev) == 66
    selected = {}
    for score in ['raw','normalized','margin']:
        table = []
        for k in range(101):
            policy = {'name': 'fine_devsafe_' + score, 'gate': 'none', 'mode': 'confidence',
                      'threshold': k/100, **({'score': score} if score != 'raw' else {})}
            table.append(evaluate(dev, policy))
        eligible = [r for r in table if r['harms_vs_full'] == 0]
        best = min(eligible, key=lambda r: (r['mean_decode_tokens'], r['mean_probe_input_tokens'], -r['accuracy'], r['policy']['threshold']))
        selected[score] = {'policy': best['policy'], 'development_metrics': best}
    result = {'frozen_at': time.time(), 'families': selected, 'grid': '0.00 to 1.00 inclusive, step 0.01 for every score',
              'development': 'Original66 MMVU dev only, zero observed dev harms, minimum output tokens; no target fitting',
              'scope': 'Sensitivity supplement declared before any completed Video-MME aggregate; old300 evaluation is post-hoc. Primary margin0.75 and all previous freezes remain unchanged.'}
    atomic_json(path, result)
    return result


if __name__ == '__main__':
    value = freeze()
    print({k: {'policy': v['policy'], 'tokens': v['development_metrics']['mean_decode_tokens']} for k,v in value['families'].items()})
