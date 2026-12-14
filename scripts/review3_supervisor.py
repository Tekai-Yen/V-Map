"""Finite resumable research queue, explicit GPU authorization, completed-result reports.

Only this project's recorded PIDs are adopted. Existing user/shared jobs are
never signalled. Answer collection may share VRAM; it cannot establish latency.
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

OUT=ROOT/'results/review3'
WORK=Path('/tmp/tekai324_deer/review3')
RESOURCE=ROOT/'configs/review3_resource_policy.json'
STATE=OUT/'queue_jobs.json'
STATUS=OUT/'supervisor_status.json'


def read(path,default=None):
    if not path.exists():return {} if default is None else default
    return json.loads(path.read_text())


def specifications():
    jobs=[{'name':'direct','script':'scripts/run_review3_direct.py','args':[],
           'status':'direct_status.json','expected':1092},
          {'name':'visual','script':'scripts/review3_visual_pilot.py','args':['run'],
           'status':'visual_status.json','expected':72},
          {'name':'latency_auto','script':'scripts/run_review3_latency.py','args':['--profile','auto'],
           'status':'latency_auto_status.json','expected':324,'requires_ready':'latency_runner_ready.json',
           'resource_group':'latency'}]
    for profile in ['native','direct_boxed','direct_tag','auto','eva']:
        jobs.append({'name':'nextqa_'+profile,'script':'scripts/run_review3_nextqa.py',
                     'args':['--profile',profile],'status':f'nextqa_{profile}_status.json',
                     'expected':180,'requires_media':True})
    jobs.append({'name':'latency_native','script':'scripts/run_review3_latency.py','args':['--profile','native'],
                 'status':'latency_native_status.json','expected':1080,'requires_ready':'latency_runner_ready.json',
                 'resource_group':'latency','requires_done':['direct']})
    return jobs


def alive(entry):
    try:
        process=psutil.Process(entry.get('pid',-1))
        return process.is_running() and process.status()!=psutil.STATUS_ZOMBIE and entry.get('script') in process.cmdline()
    except (psutil.Error,TypeError):return False


def completed(spec):
    s=read(OUT/spec['status'])
    if s.get('stage')!='complete':return False
    if spec['name']=='direct':
        return s.get('completed')==s.get('expected')==1092
    return s.get('completed')==spec['expected'] and s.get('expected',spec['expected'])==spec['expected']


def available(resource,occupied):
    assert 4 not in resource['allowed_physical_gpus'] or resource.get('gpu4_authorized_by_user') is True
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    result=[]
    for line in raw.strip().splitlines():
        gpu,free,util=map(int,line.split(','))
        if gpu in resource['allowed_physical_gpus'] and gpu not in resource['forbidden_physical_gpus'] and gpu not in occupied:
            if free>=max(40960,resource['min_free_mib']) and util<=resource['max_utilization_percent']:
                result.append({'gpu':gpu,'free_mib':free,'utilization_percent':util})
    return sorted(result,key=lambda v:v['free_mib'],reverse=True)


def launch(spec,gpu,attempt):
    resource=read(RESOURCE)
    assert gpu in resource['allowed_physical_gpus'] and gpu not in resource['forbidden_physical_gpus']
    assert gpu!=4 or resource.get('gpu4_authorized_by_user') is True
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'REVIEW3_ALLOW_SHARED_DIAGNOSTIC':'1',
         'HF_HOME':'/tmp/tekai324_deer/hf','HF_HUB_CACHE':'/tmp/tekai324_deer/hf/hub',
         'XDG_CACHE_HOME':'/tmp/tekai324_deer/cache','MPLCONFIGDIR':'/tmp/tekai324_deer/cache/matplotlib',
         'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
    if gpu==4:env['REVIEW3_GPU4_AUTHORIZED']='1'
    args=list(spec['args'])
    if spec['name']!='visual':args+=['--gpu',str(gpu)]
    logfile=WORK/'logs'/(spec['name']+'.log')
    with logfile.open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u',spec['script']]+args,cwd=ROOT,env=env,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('START',spec['name'],'PID',proc.pid,'GPU',gpu,'attempt',attempt,flush=True)
    return {'pid':proc.pid,'gpu':gpu,'script':spec['script'],'args':args,'started_at':time.time(),
            'attempt':attempt,'log':str(logfile),'gpu4_authorized_by_user':resource.get('gpu4_authorized_by_user',False),'diagnostic_timing_only':True}


def report_update(state):
    # CPU completion hooks do not read partial cohorts or fit target labels.
    visual_ready=read(OUT/'visual_fidelity_auditor_ready.json')
    visual_script=ROOT/'scripts/audit_review3_visual.py'
    visual_complete=read(OUT/'visual_status.json').get('stage')=='complete'
    if visual_complete and visual_ready.get('ready') and visual_script.exists() and not state.get('visual_finalized'):
        try:
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'}
            first=subprocess.run([sys.executable,'scripts/review3_visual_pilot.py','summarize'],cwd=ROOT,env=env,
                                 text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            second=subprocess.run([sys.executable,str(visual_script)],cwd=ROOT,env=env,text=True,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
            state['visual_finalized']=first.returncode==second.returncode==0
            state['visual_finalize_note']={'exit_codes':[first.returncode,second.returncode],
                                          'updated_at':time.time(),'tail':second.stdout[-500:]}
        except subprocess.TimeoutExpired:state['visual_finalized']=False
    # Optional CPU transfer helper is released independently of the report
    # renderer; it never fits target data and publishes only complete cohorts.
    transfer_ready=read(OUT/'nextqa_transfer_analyzer_ready.json')
    transfer_script=ROOT/'scripts/analyze_review3_nextqa_transfer.py'
    native_ready=read(OUT/'nextqa_native_summary.json').get('complete',False)
    if native_ready and transfer_ready.get('ready') and transfer_script.exists():
        digest=hashlib.sha256(transfer_script.read_bytes()).hexdigest()
        if transfer_ready.get('script_sha256')==digest:
            try:
                p=subprocess.run([sys.executable,str(transfer_script)],cwd=ROOT,
                                 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'},
                                 text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                with (WORK/'logs/nextqa_transfer_analysis.log').open('a') as log:
                    log.write(f'\nUPDATE {time.time()} exit={p.returncode}\n{p.stdout}\n')
                state['transfer_analysis']={'stage':'ok' if p.returncode==0 else 'failed_retry_next_poll',
                                            'updated_at':time.time(),'tail':p.stdout[-500:]}
            except subprocess.TimeoutExpired:
                state['transfer_analysis']={'stage':'timeout_retry_next_poll','updated_at':time.time()}
    accuracy_script=ROOT/'scripts/analyze_review3_accuracy_cost.py'
    if native_ready and accuracy_script.exists() and not state.get('accuracy_transfer_finalized'):
        try:
            p=subprocess.run([sys.executable,str(accuracy_script),'--nextqa'],cwd=ROOT,
                             env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'},
                             text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
            state['accuracy_transfer_finalized']=p.returncode==0
            state['accuracy_transfer_note']={'exit_code':p.returncode,'updated_at':time.time(),'tail':p.stdout[-500:]}
        except subprocess.TimeoutExpired:state['accuracy_transfer_finalized']=False
    sentinel=OUT/'report_updater_ready.json'
    if not sentinel.exists():return
    ready=read(sentinel)
    if not ready.get('ready'):return
    script=ROOT/'scripts/update_review3_report.py'
    if not script.exists():return
    if ready.get('updater_sha256') and hashlib.sha256(script.read_bytes()).hexdigest()!=ready['updater_sha256']:
        state['report_update']={'stage':'waiting_for_matching_ready_hash','updated_at':time.time()}
        return
    env={**os.environ,'XDG_CACHE_HOME':'/tmp/tekai324_deer/tex/cache','MPLCONFIGDIR':'/tmp/tekai324_deer/cache/matplotlib','CUDA_VISIBLE_DEVICES':''}
    try:
        p=subprocess.run([sys.executable,str(script)],cwd=ROOT,env=env,text=True,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
        with (WORK/'logs/report_updates.log').open('a') as log:
            log.write(f'\nUPDATE {time.time()} exit={p.returncode}\n{p.stdout}\n')
        state['report_update']={'stage':'ok' if p.returncode==0 else 'failed_retry_next_poll',
                                'exit_code':p.returncode,'updated_at':time.time(),'tail':p.stdout[-1000:]}
    except subprocess.TimeoutExpired:
        state['report_update']={'stage':'timeout_retry_next_poll','updated_at':time.time()}


def main(hours=16,once=False):
    OUT.mkdir(parents=True,exist_ok=True);(WORK/'logs').mkdir(parents=True,exist_ok=True)
    lock=(WORK/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    resource=read(RESOURCE);assert 4 not in resource['allowed_physical_gpus'] or resource.get('gpu4_authorized_by_user') is True
    state=read(STATE);specs=specifications();deadline=time.time()+hours*3600
    atomic_json(OUT/'supervisor_pid.json',{'pid':os.getpid(),'started_at':time.time(),'deadline':deadline,'resource_policy':str(RESOURCE)})
    observations={};rounds=0
    while time.time()<deadline:
        resource=read(RESOURCE)
        assert 4 not in resource['allowed_physical_gpus'] or resource.get('gpu4_authorized_by_user') is True, 'GPU4 needs explicit user authorization'
        for spec in specs:
            entry=state.get(spec['name'],{})
            if entry and alive(entry):
                assert entry['gpu']!=4 or resource.get('gpu4_authorized_by_user') is True
            elif completed(spec):
                entry.update(done=True,completed_at=entry.get('completed_at',time.time()));state[spec['name']]=entry
        active={name:e for name,e in state.items() if isinstance(e,dict) and e.get('script') and alive(e)}
        cards=available(resource,{e['gpu'] for e in active.values()})
        seen={c['gpu'] for c in cards}
        observations={gpu:(observations.get(gpu,0)+1 if gpu in seen else 0) for gpu in resource['allowed_physical_gpus']}
        eligible=[c for c in cards if observations[c['gpu']]>=resource['idle_observations_required']]
        for spec in specs:
            name=spec['name'];entry=state.get(name,{})
            if name in active or completed(spec):continue
            if any(not completed(next(item for item in specs if item['name']==dep)) for dep in spec.get('requires_done',[])):continue
            if spec.get('resource_group') and any(
                item.get('resource_group')==spec['resource_group'] and item['name'] in active for item in specs):continue
            if spec.get('requires_ready'):
                ready=read(OUT/spec['requires_ready'])
                source=ROOT/spec['script']
                if not ready.get('ready') or not source.exists():continue
                if ready.get('script_sha256') and hashlib.sha256(source.read_bytes()).hexdigest()!=ready['script_sha256']:continue
            if entry.get('attempt',0)>=3:
                entry['blocked']='finite_retry_budget_reached';state[name]=entry;continue
            if spec.get('requires_media') and not read(OUT/'nextqa_preparation.json').get('complete'):continue
            if not eligible:break
            card=eligible.pop(0)
            state[name]=launch(spec,card['gpu'],entry.get('attempt',0)+1)
            atomic_json(STATE,state)
            observations[card['gpu']]=0
        # Report only verified complete groups; updater ignores incomplete payloads.
        if rounds%2==0:report_update(state)
        progress={spec['name']:{**read(OUT/spec['status']),
                              'queue':state.get(spec['name'],{})} for spec in specs}
        done=all(completed(spec) for spec in specs)
        atomic_json(STATE,state)
        atomic_json(STATUS,{'stage':'complete' if done else 'running_or_waiting_for_allowed_gpu',
                    'updated_at':time.time(),'deadline':deadline,'forbidden_physical_gpus':resource['forbidden_physical_gpus'],
                    'resource_policy':resource,'jobs':progress,'report_update':state.get('report_update',{}),
                    'media':read(OUT/'nextqa_preparation.json')})
        if done:
            report_update(state);atomic_json(STATE,state);print('ALL_COMPLETE',flush=True);return
        if once:return
        rounds+=1;time.sleep(resource.get('observation_interval_seconds',20))
    report_update(state)
    atomic_json(STATUS,{'stage':'finite_budget_reached','updated_at':time.time(),'jobs':state,
                       'forbidden_physical_gpus':resource['forbidden_physical_gpus'],'resume_command':'python scripts/review3_supervisor.py'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--hours',type=float,default=16);parser.add_argument('--once',action='store_true')
    args=parser.parse_args();main(args.hours,args.once)
