"""Finite, admission-guarded continuation queue. Never stops unrelated jobs.

Only three explicitly authorized pending experiments; no automatic expansion,
no policy search and no partial-quality publication. Child runners own science
hashes, per-item retry limits, admission checks, raw outputs, and deadlines.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from common import ROOT, atomic_json

OUT = ROOT / 'results/review4'
WORK = Path('/tmp/tekai324_deer/review4/pending_queue')
PYTHON = '/tmp/tekai324_deer/env/bin/python'
# MVP/contrastive run via resource-only admission wrapper (frozen collectors byte-identical).
JOBS = [
    {'name': 'holmes_latency112', 'ready': 'results/review4/hard_latency/ready.json',
     'summary': 'results/review4/hard_latency/summary.json', 'max_seconds': 2700,
     'command': [PYTHON, 'scripts/review4_holmes_latency.py', '--gpu', '{gpu}']},
    {'name': 'holmes_eva140', 'ready': 'results/review4/eva/ready.json',
     'summary': 'results/review4/eva/summary.json', 'max_seconds': 3600,
     'command': [PYTHON, 'scripts/review4_eva_resource_adapter.py', '--gpu', '{gpu}']},
    {'name': 'mvp_clevrer192', 'ready': 'results/review4/mvp/ready.json',
     'summary': 'results/review4/mvp/summary.json', 'max_seconds': 3600,
     'command': [PYTHON, 'scripts/review4_resource_override.py', '--job', 'mvp', '--gpu', '{gpu}']},
    {'name': 'mvp_contrastive48', 'ready': 'results/review4/contrastive/overnight_ready.json',
     'summary': 'results/review4/contrastive/summary.json', 'max_seconds': 1200,
     'depends_on': 'mvp_clevrer192', 'publication_review_tomorrow': True,
     'command': [PYTHON, 'scripts/review4_resource_override.py', '--job', 'contrastive', '--gpu', '{gpu}']},
]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def live(item):
    pid = item.get('pid')
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        p = psutil.Process(pid)
        if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
            return False
        return abs(p.create_time() - item['process_create_time']) < .1 and p.cmdline() == item['command']
    except (psutil.Error, KeyError):
        return False


def resources():
    response = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
    result = []
    for line in response.splitlines():
        index, free, util = map(int, line.split(','))
        result.append({'physical_gpu': index, 'free_mib': free, 'utilization_percent': util})
    return result


def postprocess(jobs):
    ready_path = OUT / 'pending_postprocess_ready.json'
    path = OUT / 'pending_postprocess_status.json'
    summaries = {j['name']: sha(ROOT / j['summary']) for j in JOBS
                 if jobs.get(j['name'], {}).get('stage') == 'complete'}
    if not summaries:
        return {'stage': 'no_complete_groups'}
    if not ready_path.exists() or not load(ready_path).get('ready'):
        return {'stage': 'waiting_for_auditor_readiness'}
    ready = load(ready_path)
    for source, digest in ready['source_sha256'].items():
        if sha(ROOT / source) != digest:
            return {'stage': 'auditor_or_updater_source_changed_revalidation_required', 'source': source}
    signature = hashlib.sha256(json.dumps({'summaries': summaries, 'ready_sha256': sha(ready_path)}, sort_keys=True).encode()).hexdigest()
    state = load(path) if path.exists() else {}
    if state.get('signature') == signature and state.get('stage') in {'updated', 'updated_with_failed_groups_withheld', 'closed_after_finite_postprocess_failures'}:
        return state
    attempts = state.get('attempts', 0) if state.get('signature') == signature else 0
    if attempts >= 3:
        state.update(stage='closed_after_finite_postprocess_failures', signature=signature, updated_at=time.time())
        atomic_json(path, state)
        return state
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    log_path = WORK / 'postprocess.log'
    state = {'stage': 'auditing', 'signature': signature, 'attempts': attempts + 1,
             'updated_at': time.time(), 'complete_summary_sha256': summaries}
    atomic_json(path, state)
    try:
        audit = subprocess.run([PYTHON, 'scripts/review4_pending_audit.py'], cwd=ROOT, env=env,
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        with log_path.open('a') as log:
            log.write(audit.stdout + '\n')
        assert audit.returncode == 0, 'Independent audit command failed'
        result = load(OUT / 'pending_audit.json')
        failed = [name for name, group in result['groups'].items() if not group.get('audit_passed')]
        build = subprocess.run([PYTHON, 'scripts/update_review3_report.py'], cwd=ROOT, env=env,
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        with log_path.open('a') as log:
            log.write(build.stdout + '\n')
        assert build.returncode == 0, 'Report update/rebuild failed'
        if '"status": "busy"' in build.stdout:
            state.update(stage='report_lock_busy_retry_later', attempts=attempts)
        else:
            state.update(stage='updated_with_failed_groups_withheld' if failed else 'updated',
                         failed_groups_withheld=failed, pending_audit_sha256=sha(OUT / 'pending_audit.json'),
                         report_ready_sha256=sha(OUT / 'report_updater_ready.json') if (OUT / 'report_updater_ready.json').exists()
                         else sha(ROOT / 'results/review3/report_updater_ready.json'))
    except Exception as exc:
        state.update(stage='postprocess_failed', error=repr(exc))
    state['updated_at'] = time.time()
    atomic_json(path, state)
    return state


def run(hours):
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = OUT / 'pending_queue_jobs.json'
    jobs = load(path) if path.exists() else {}
    launch = OUT / 'pending_supervisor_launch.json'
    previous = load(launch) if launch.exists() else {}
    night = OUT / 'overnight_plan.json'
    deadline = load(night)['deadline'] if night.exists() else previous['deadline'] if previous.get('deadline', 0) > time.time() else time.time() + hours * 3600
    assert deadline > time.time(), 'Authorized overnight deadline has passed; do not silently restart another night'
    atomic_json(launch, {'pid': os.getpid(), 'process_create_time': psutil.Process().create_time(),
                        'started_at': time.time(), 'deadline': deadline,
                        'previous_supervisor_pid': previous.get('pid'),
                        'script_sha256': sha(__file__), 'scope': 'Finite authorized jobs only; no killing unrelated processes.'})
    started = {}
    while time.time() < deadline:
        policy = load(ROOT / 'configs/review3_resource_policy.json')
        observations = resources()
        occupied = set()
        for spec in JOBS:
            item = jobs.setdefault(spec['name'], {'stage': 'pending', 'launch_attempts': 0})
            if live(item):
                occupied.add(item['gpu'])
                item['stage'] = 'running'
                continue
            child = started.pop(spec['name'], None)
            if child is not None:
                item['exit_code'] = child.poll()
            summary = ROOT / spec['summary']
            if summary.exists() and load(summary).get('complete'):
                item['stage'] = 'complete'
                item['summary_sha256'] = sha(summary)
                item['publication_review_tomorrow'] = spec.get('publication_review_tomorrow', False)
                continue
            if item.get('stage') == 'running':
                item['stage'] = 'exited_incomplete'
                item['last_exit_at'] = time.time()
            if item['launch_attempts'] >= 3:
                item['stage'] = 'closed_after_finite_launch_limit'
        for spec in JOBS:
            item = jobs[spec['name']]
            if item['stage'] in {'running', 'complete', 'closed_after_finite_launch_limit'}:
                continue
            if spec.get('depends_on') and jobs.get(spec['depends_on'], {}).get('stage') != 'complete':
                item['stage'] = 'waiting_for_dependency'
                continue
            ready = ROOT / spec['ready']
            if not ready.exists() or not load(ready).get('ready'):
                item['stage'] = 'waiting_for_cpu_ready'
                continue
            if time.time() - item.get('last_exit_at', 0) < 60:
                continue
            if time.time() + spec['max_seconds'] + 120 > deadline:
                item['stage'] = 'not_launched_insufficient_deadline'
                continue
            allowed = [r for r in observations if r['physical_gpu'] in policy['allowed_physical_gpus']
                       and r['physical_gpu'] not in policy['forbidden_physical_gpus']
                       and r['physical_gpu'] not in occupied
                       and r['free_mib'] >= policy['min_free_mib']]  # amended 28000: results/review4/resource_amendment_28000.json
            if not allowed:
                item['stage'] = 'waiting_for_gpu_memory'
                continue
            resource = max(allowed, key=lambda r: r['free_mib'])
            gpu = resource['physical_gpu']
            command = [part.replace('{gpu}', str(gpu)) for part in spec['command']]
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), REVIEW4_ASSIGNED_GPU_RELEASED=str(gpu),
                       REVIEW3_GPU4_AUTHORIZED='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                       REVIEW4_MIN_FREE_MIB_OVERRIDE=str(policy['min_free_mib']))
            log = WORK / (spec['name'] + '.log')
            with log.open('a') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            item.update(stage='running', pid=child.pid, process_create_time=psutil.Process(child.pid).create_time(),
                        command=command, gpu=gpu, started_at=time.time(), log=str(log),
                        launch_attempts=item['launch_attempts'] + 1, ready_sha256=sha(ready),
                        resource_at_schedule=resource)
            started[spec['name']] = child
            occupied.add(gpu)
            print('LAUNCH', spec['name'], child.pid, gpu, flush=True)
        atomic_json(path, jobs)
        complete = all(jobs[j['name']]['stage'] == 'complete' for j in JOBS)
        post = postprocess(jobs)
        atomic_json(OUT / 'pending_supervisor_status.json',
                    {'stage': 'complete' if complete else 'waiting_or_running', 'pid': os.getpid(),
                     'deadline': deadline, 'updated_at': time.time(), 'gpu_observations': observations,
                     'jobs': jobs, 'postprocess': post, 'no_unrelated_jobs_stopped': True, 'bulk_storage': str(WORK)})
        if complete and post.get('stage') in {'updated', 'updated_with_failed_groups_withheld', 'closed_after_finite_postprocess_failures'}:
            return
        time.sleep(30)
    atomic_json(path, jobs)
    atomic_json(OUT / 'pending_supervisor_status.json',
                {'stage': 'finite_deadline_reached', 'pid': os.getpid(), 'deadline': deadline,
                 'updated_at': time.time(), 'jobs': jobs, 'partial_results_preserved': True,
                 'no_unrelated_jobs_stopped': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=3)
    args = parser.parse_args()
    assert 1 <= args.hours <= 12
    run(args.hours)
