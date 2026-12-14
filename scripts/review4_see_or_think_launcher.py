"""Bounded, resumable, detached launcher for See-or-Think.

Stages: media prep -> GPU smoke gate (fail closed) -> dev shards -> dev calibration
(frozen_policy.json) -> test shards -> test evaluation. Only stops processes it
started itself. Admission: protocol min_free_mib (user-authorized 28000 MiB),
two observations 20 s apart, one own worker per GPU, memory fraction .24.
A launch counts toward the 3-per-shard cap once the worker passes its own
admission; pure admission races are logged separately (cap 30 per job).
"""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import atomic_json  # noqa: E402

PY = '/tmp/tekai324_deer/env/bin/python'
OUT = ROOT / 'results/review4/see_or_think'
WORK = Path('/tmp/tekai324_deer/review4/see_or_think')
LOGS = WORK / 'logs'
PROTOCOL = ROOT / 'configs/review4_see_or_think.json'
POLICY = ROOT / 'configs/review3_resource_policy.json'
DEADLINE = datetime.fromisoformat('2026-12-15T12:00:00+08:00').timestamp()
MAX_LAUNCH = 3
MAX_ADMISSION_REJECT = 30
SCRIPT = str(ROOT / 'scripts/review4_see_or_think.py')

state = {'stage': 'starting', 'pid': os.getpid(), 'deadline': '2026-12-15T12:00:00+08:00', 'jobs': {}, 'events': []}
children = {}


def load(p):
    return json.loads(Path(p).read_text())


def save():
    state['updated_at'] = time.time()
    state['updated_at_local'] = datetime.now().isoformat(timespec='seconds')
    for split in ('dev', 'test'):
        for shard in (0, 1):
            path = WORK / 'runtime' / f'{split}__shard{shard}.jsonl'
            n = sum(1 for _ in path.open()) if path.exists() else 0
            state['jobs'].setdefault(f'{split}{shard}', {})['records'] = n
    try:
        prep = load(OUT / 'prep_status.json')
        state['prep'] = {k: prep[k] for k in ('stage', 'completed', 'expected')} | {'errors': len(prep['errors'])}
    except Exception:
        pass
    atomic_json(OUT / 'status.json', state)


def event(msg, **kw):
    state['events'] = (state['events'] + [{'at': datetime.now().isoformat(timespec='seconds'), 'msg': msg, **kw}])[-60:]
    print(datetime.now().isoformat(timespec='seconds'), msg, kw, flush=True)
    save()


def free_mib():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in (line.split(',') for line in text.strip().splitlines())}


def pick_gpu(min_free):
    pol = load(POLICY)
    busy = {c['gpu'] for c in children.values() if c['proc'].poll() is None}
    allowed = [g for g in pol['allowed_physical_gpus'] if g not in pol.get('forbidden_physical_gpus', []) and g not in busy]
    first = free_mib()
    cand = [g for g in allowed if first.get(g, 0) >= min_free]
    if not cand:
        state['last_admission'] = {'free': first, 'min_free': min_free, 'at': time.time()}
        return None
    time.sleep(20)
    second = free_mib()
    cand = [g for g in cand if second.get(g, 0) >= min_free]
    state['last_admission'] = {'free_first': first, 'free_second': second, 'min_free': min_free, 'at': time.time()}
    return max(cand, key=lambda g: second[g]) if cand else None


def spawn(name, args, gpu):
    LOGS.mkdir(parents=True, exist_ok=True)
    log = (LOGS / f'{name}.log').open('a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), REVIEW3_GPU4_AUTHORIZED='1', PYTHONUNBUFFERED='1')
    proc = subprocess.Popen([PY, SCRIPT, *args, '--gpu', str(gpu)], cwd=str(ROOT / 'scripts'), env=env,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    children[name] = {'proc': proc, 'gpu': gpu, 'started': time.time()}
    job = state['jobs'].setdefault(name, {})
    job.setdefault('launches', []).append({'pid': proc.pid, 'gpu': gpu, 'at': time.time()})
    event('spawned', job=name, pid=proc.pid, gpu=gpu)
    return proc


def passed_admission(name):
    """True if the worker got past its own admission check in its last run."""
    if name == 'smoke':
        p = OUT / 'smoke_status.json'
        return p.exists() and load(p).get('pid') == state['jobs'][name]['launches'][-1]['pid']
    split, shard = name[:-1], name[-1]
    status = OUT / f'worker_{split}_shard{shard}_status.json'
    if not status.exists():
        return False
    s = load(status)
    launch = state['jobs'][name]['launches'][-1]
    return s.get('pid') == launch['pid'] and s.get('stage') not in ('admission',)


def counted_launches(name):
    return sum(1 for l in state['jobs'].get(name, {}).get('launches', []) if l.get('counted'))


def finish_child(name):
    c = children.pop(name)
    code = c['proc'].returncode
    launch = state['jobs'][name]['launches'][-1]
    launch['returncode'] = code
    launch['counted'] = passed_admission(name)
    if not launch['counted']:
        state['jobs'][name]['admission_rejections'] = state['jobs'][name].get('admission_rejections', 0) + 1
    event('exited', job=name, code=code, counted=launch['counted'])
    return code


def shard_done(split, shard):
    p = OUT / f'worker_{split}_shard{shard}_status.json'
    return p.exists() and load(p).get('stage') == 'complete'


def stop_children(reason):
    for name, c in list(children.items()):
        if c['proc'].poll() is None:
            os.killpg(c['proc'].pid, signal.SIGTERM)
            event('terminated_own_child', job=name, pid=c['proc'].pid, reason=reason)


def give_up(stage, msg):
    state['stage'] = stage
    event(msg)
    stop_children(stage)
    save()
    sys.exit(0 if stage.startswith('complete') or stage.startswith('stopped') else 1)


def ensure_prep():
    for attempt in range(3):
        try:
            if load(OUT / 'prep_status.json')['stage'] == 'complete':
                return
        except Exception:
            pass
        # Only wait if a prep process is running; else (re)run it ourselves.
        running = subprocess.run(['pgrep', '-f', 'review4_see_or_think_prep.py'], capture_output=True, text=True).stdout.split()
        if running:
            state['stage'] = 'waiting_media_prep'
            save()
            while subprocess.run(['pgrep', '-f', 'review4_see_or_think_prep.py'], capture_output=True).returncode == 0:
                if time.time() > DEADLINE:
                    give_up('deadline', 'deadline during prep')
                time.sleep(30)
                save()
            continue
        event('running prep', attempt=attempt)
        subprocess.run([PY, str(ROOT / 'scripts/review4_see_or_think_prep.py'), '--workers', '4'], cwd=str(ROOT / 'scripts'),
                       stdout=(LOGS / 'prep_launcher.log').open('a'), stderr=subprocess.STDOUT)
    if load(OUT / 'prep_status.json')['stage'] != 'complete':
        event('prep incomplete after retries; workers will wait per item for media markers')


def run_jobs(names, min_free):
    """Run job set to completion with bounded launches; one own worker per GPU."""
    while True:
        if time.time() > DEADLINE:
            give_up('deadline', 'deadline reached; partial raw preserved')
        for name in list(children):
            if children[name]['proc'].poll() is not None:
                finish_child(name)
        pending = []
        for name in names:
            done = (OUT / 'smoke_gpu.json').exists() and load(OUT / 'smoke_gpu.json').get('passed') if name == 'smoke' \
                else shard_done(name[:-1], int(name[-1]))
            if name == 'smoke' and (OUT / 'smoke_gpu.json').exists() and not load(OUT / 'smoke_gpu.json').get('passed'):
                give_up('smoke_failed', 'GPU smoke gate failed; fail closed (see smoke_gpu.json)')
            if done:
                continue
            pending.append(name)
            if name in children:
                continue
            if counted_launches(name) >= MAX_LAUNCH:
                give_up('failed_launch_cap', f'{name} exhausted {MAX_LAUNCH} launches')
            if state['jobs'].get(name, {}).get('admission_rejections', 0) >= MAX_ADMISSION_REJECT:
                give_up('failed_admission_cap', f'{name} exhausted admission retries')
            gpu = pick_gpu(min_free)
            if gpu is None:
                state['stage'] = 'waiting_gpu:' + ','.join(n for n in names if n not in children)
                continue
            args = ['--smoke'] if name == 'smoke' else ['--split', name[:-1], '--shard', name[-1]]
            spawn(name, args, gpu)
            state['stage'] = 'running:' + ','.join(children)
        save()
        if not pending:
            return
        time.sleep(60)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    import psutil
    me = psutil.Process()
    atomic_json(OUT / 'launch.json', {'pid': me.pid, 'create_time': me.create_time(), 'cmd': me.cmdline(),
                                      'started_at': datetime.now().isoformat(timespec='seconds'),
                                      'deadline': '2026-12-15T12:00:00+08:00', 'status': str(OUT / 'status.json'),
                                      'logs': str(LOGS)})
    cfg = load(PROTOCOL)
    min_free = cfg['min_free_mib']
    state['min_free_mib'] = min_free
    save()
    ensure_prep()
    run_jobs(['smoke'], min_free)
    event('smoke passed')
    run_jobs(['dev0', 'dev1'], min_free)
    state['stage'] = 'calibrating'
    save()
    if not (OUT / 'frozen_policy.json').exists():
        r = subprocess.run([PY, str(ROOT / 'scripts/review4_see_or_think_analysis.py'), '--calibrate'], cwd=str(ROOT / 'scripts'),
                           stdout=(LOGS / 'calibrate.log').open('a'), stderr=subprocess.STDOUT)
        if r.returncode != 0:
            give_up('calibration_failed', 'dev calibration failed; see calibrate.log')
    frozen = load(OUT / 'frozen_policy.json')
    event('policy frozen', proceed=frozen['proceed_to_test'])
    if not frozen['proceed_to_test']:
        give_up('stopped_early_kill', 'early-kill with trivial dev policy; test not run (FINDINGS written)')
    time.sleep(2)
    run_jobs(['test0', 'test1'], min_free)
    state['stage'] = 'evaluating'
    save()
    r = subprocess.run([PY, str(ROOT / 'scripts/review4_see_or_think_analysis.py'), '--evaluate'], cwd=str(ROOT / 'scripts'),
                       stdout=(LOGS / 'evaluate.log').open('a'), stderr=subprocess.STDOUT)
    give_up('complete' if r.returncode == 0 else 'evaluation_failed', 'finished')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *a: give_up('stopped_sigterm', 'launcher received SIGTERM'))
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        state['error'] = traceback.format_exc()
        give_up('launcher_error', repr(exc))
