"""Finite detached queue: collect, retry crashed own jobs, online-check, summarize."""
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from common import ROOT, atomic_json

OUT = ROOT / 'results/external'
STORE = Path('/tmp/tekai324_deer/external')
JOBS = [('native', 4, 'videor1_f32'), ('auto32', 2, 'auto_f32'), ('auto16', 1, 'auto_f16'),
        ('base', 3, 'base_cot_f32'), ('default', 0, 'base_default_f32'),
        ('base_mmvu', 1, 'base_cot_f32'), ('base_temp', 2, 'base_cot_f32'),
        ('default_tail', 3, 'base_default_f32'), ('default_temp', 2, 'base_default_f32')]


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def live(job, script):
    try:
        p = psutil.Process(job.get('pid', -1))
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and script in p.cmdline()
    except (psutil.Error, ValueError):
        return False


def start(script, stem, gpu=None, args=None, retries=0):
    env = {**os.environ, 'HF_HOME': '/tmp/tekai324_deer/hf', 'HF_HUB_CACHE': '/tmp/tekai324_deer/hf/hub',
           'XDG_CACHE_HOME': '/tmp/tekai324_deer/cache', 'MPLCONFIGDIR': '/tmp/tekai324_deer/cache/matplotlib',
           'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'}
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with (STORE / 'logs' / (stem + '.log')).open('a') as log:
        child = subprocess.Popen([sys.executable, '-u', script] + (args or []), cwd=ROOT, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {'pid': child.pid, 'retries': retries, 'started_at': time.time(), 'gpu': gpu}


def main():
    state_path = OUT / 'supervisor_jobs.json'
    state = read(state_path)
    if not state:
        launched = read(OUT / 'launched.json')
        state = {j['worker']: j for j in launched['jobs']}
        # PID recorded by root after verified detached launch.
        state['prepare'] = read(OUT / 'prepare_pid.json')
        atomic_json(state_path, state)
    deadline = time.time() + 24 * 3600
    while time.time() < deadline:
        data = read(OUT / 'data_preparation.json')
        if not data.get('complete') and not live(state.get('prepare', {}), 'scripts/prepare_external.py'):
            retries = state.get('prepare', {}).get('retries', 0) + 1
            if retries <= 2:
                state['prepare'] = start('scripts/prepare_external.py', 'prepare', args=['--workers','6'], retries=retries)
        progress, all_done = {}, bool(data.get('complete'))
        for worker, gpu, profile in JOBS:
            current = read(OUT / (worker + '_status.json'))
            complete = current.get('stage') == 'complete'
            dependency = {'base_mmvu':'auto_f16_online', 'base_temp':'auto_f32_online',
                          'default_tail':'base_cot_f32_online', 'default_temp':'base_temp'}.get(worker)
            dependency_done = not dependency or read(OUT / (dependency + '_status.json')).get('stage') == 'complete'
            if dependency_done and not complete and not live(state.get(worker, {}), 'scripts/run_external.py'):
                retries = state.get(worker, {}).get('retries', 0) + 1
                if retries <= 2:
                    state[worker] = start('scripts/run_external.py', worker, gpu, ['--worker', worker], retries)
            progress[worker] = current
            if worker not in {'default', 'base_mmvu', 'base_temp', 'default_tail', 'default_temp'}:
                stem = profile + '_online'
                online = read(OUT / (stem + '_status.json'))
                if complete and online.get('stage') != 'complete' and not live(state.get(stem, {}), 'scripts/external_online.py'):
                    retries = state.get(stem, {}).get('retries', -1) + 1
                    if retries <= 2:
                        state[stem] = start('scripts/external_online.py', stem, gpu, ['--profile', profile], retries)
                progress[stem] = online
                complete = complete and online.get('stage') == 'complete'
            all_done &= complete
        atomic_json(state_path, state)
        atomic_json(OUT / 'supervisor_status.json', {'stage': 'validating' if all_done else 'running',
                     'data': data, 'jobs': progress, 'updated_at': time.time(), 'deadline': deadline})
        try:
            import analyze_external
            importlib.reload(analyze_external).summarize()
            from audit_external import audit
            audit(require_complete=all_done)
            if all_done:
                from research_finalizer import archive
                archive()
                atomic_json(OUT / 'supervisor_status.json', {'stage':'complete','updated_at':time.time(),
                            'data':data,'jobs':progress,'archive_verified':True})
                return
        except Exception as exc:
            print('ANALYSIS_ERROR', repr(exc), flush=True)
            if all_done:
                raise
        time.sleep(45)
    atomic_json(OUT / 'supervisor_status.json', {'stage': 'budget_reached', 'updated_at': time.time(), 'jobs': state})


if __name__ == '__main__':
    main()
