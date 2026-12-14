"""Resource-only adapter: unchanged frozen EVA collector on any admitted card.

The original collector hardcoded a GPU0 reservation for the former concurrent
queue. Those workers have finished. User explicitly permits all physical GPUs.
Only admission is replaced; the frozen model/prompt/decoder/scoring stay intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from common import ROOT, atomic_json

OUT = ROOT / 'results/review4/eva'
AMENDMENT = OUT / 'resource_authorization_amendment.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    import review4_holmes_eva as eva
    cfg, _ = eva.verify()
    value = {'created_at': time.time(), 'scope': 'Resource-only explicit amendment; no model/science/scoring changes.',
             'user_authorization': 'All GPUs explicitly authorized; continue experiments without stopping unrelated jobs.',
             'old_reservation': 'Frozen EVA collector reserved physical GPU0 after text-only worker.',
             'new_reservation': 'Root/supervisor may assign any currently allowed physical GPU, one review4 worker per card.',
             'protocol_sha256': sha(eva.PROTOCOL), 'frozen_collector_sha256': sha(ROOT / 'scripts/review4_holmes_eva.py'),
             'adapter_sha256': sha(__file__), 'replaced_callable': 'review4_holmes_eva.admission ONLY',
             'preserved': ['all140 source IDs', 'model revision', 'native prompt', 'HF generate parameters', '32 cached timestamps',
                           'six-option scoring', 'memory fraction .24', 'two admission observations 20s apart', 'minimum free40960MiB',
                           'text-only56 complete dependency', 'one-hour deadline', 'two attempts/item', 'complete-only publication'],
             'target_records_at_declaration': 0}
    assert not (eva.WORK / 'records.jsonl').exists() or (eva.WORK / 'records.jsonl').stat().st_size == 0
    if AMENDMENT.exists():
        prior = json.loads(AMENDMENT.read_text())
        assert prior['adapter_sha256'] == value['adapter_sha256'] and prior['protocol_sha256'] == value['protocol_sha256']
        return prior
    atomic_json(AMENDMENT, value)
    return value


def verify():
    value = json.loads(AMENDMENT.read_text())
    assert value['adapter_sha256'] == sha(__file__)
    assert value['frozen_collector_sha256'] == sha(ROOT / 'scripts/review4_holmes_eva.py')
    assert value['protocol_sha256'] == sha(ROOT / 'configs/review4_holmes_eva.json')
    return value


def admission(gpu, cfg):
    assert os.environ.get('REVIEW4_ASSIGNED_GPU_RELEASED') == str(gpu), 'Explicit assigned-card handoff required'
    policy = json.loads((ROOT / 'configs/review3_resource_policy.json').read_text())
    assert gpu in policy['allowed_physical_gpus'] and gpu not in policy['forbidden_physical_gpus']
    completed = json.loads((ROOT / 'results/review4/visual_budget/status.json').read_text())
    assert completed['stage'] == 'complete' and completed['completed'] == 56
    snapshots = []
    for observation in range(2):
        if observation:
            time.sleep(20)
        output = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free,utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True)
        free, util = map(int, output.strip().split(','))
        assert free >= max(cfg['min_free_mib'], policy['min_free_mib'])
        snapshots.append({'physical_gpu': gpu, 'free_mib': free, 'utilization': util, 'at': time.time(),
                          'resource_amendment_sha256': sha(AMENDMENT)})
    return snapshots


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--gpu', type=int, choices=range(6))
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(), indent=2))
    else:
        assert args.gpu is not None
        verify()
        import review4_holmes_eva as eva
        eva.admission = admission
        eva.run(args.gpu)
