"""Resource-only admission override for frozen MVP / contrastive collectors.

User decision 2026-12-13: lower GPU admission to >=28000 MiB free for queued
review4 jobs, accepting shared-card OOM risk. The frozen collectors (and the
SHA-bound review4_hard_transfer.admission they import) stay byte-identical.
This wrapper replaces ONLY review4_hard_transfer.admission in-process, then
executes the unchanged collector's own __main__ with its original arguments.
Model inputs, decoding, scoring, manifests, raw formats and deadlines are untouched.
Still enforced: allowed/forbidden GPUs, two observations 20 s apart,
per-process memory fraction .24 (from the frozen config), one worker per card.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

from common import ROOT

AMENDMENT = ROOT / 'results/review4/resource_amendment_28000.json'
ENV = 'REVIEW4_MIN_FREE_MIB_OVERRIDE'
TARGETS = {'mvp': 'scripts/review4_mvp.py', 'contrastive': 'scripts/review4_contrastive.py'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    value = json.loads(AMENDMENT.read_text())
    policy = json.loads((ROOT / 'configs/review3_resource_policy.json').read_text())
    threshold = int(value['new_min_free_mib'])
    assert os.environ.get(ENV) == str(threshold), f'{ENV} must equal amended threshold {threshold}'
    assert policy['min_free_mib'] == threshold and policy['per_process_memory_fraction'] == .24
    for path, digest in value['frozen_unchanged_sha256'].items():
        assert sha(ROOT / path) == digest, f'Frozen file changed: {path}'
    return value, policy, threshold


def make_admission(threshold, amendment_sha):
    def admission(gpu, cfg):
        policy = json.loads((ROOT / 'configs/review3_resource_policy.json').read_text())
        assert gpu in policy['allowed_physical_gpus'] and gpu not in policy['forbidden_physical_gpus']
        assert cfg['max_gpu_memory_fraction'] == .24, 'Memory cap must stay frozen'
        snapshots = []
        for i in range(2):
            if i:
                time.sleep(20)
            text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free,utilization.gpu',
                                            '--format=csv,noheader,nounits'], text=True)
            free, util = map(int, text.strip().split(','))
            assert free >= threshold, f'GPU{gpu} free{free} < {threshold} (amended)'
            snapshots.append({'physical_gpu': gpu, 'free_mib': free, 'utilization': util, 'at': time.time(),
                              'frozen_config_min_free_mib': cfg['min_free_mib'], 'amended_min_free_mib': threshold,
                              'resource_amendment_sha256': amendment_sha})
        return snapshots
    return admission


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', choices=sorted(TARGETS), required=True)
    parser.add_argument('--gpu', type=int, choices=range(6), required=True)
    args = parser.parse_args()
    _, _, threshold = verify()
    import review4_hard_transfer
    review4_hard_transfer.admission = make_admission(threshold, sha(AMENDMENT))
    target = str(ROOT / TARGETS[args.job])
    sys.argv = [TARGETS[args.job], '--run', '--gpu', str(args.gpu)]
    runpy.run_path(target, run_name='__main__')
