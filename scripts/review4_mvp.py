"""Frozen new-source MVP pair confirmation + actual online sparse/fixed timing.

No GPU work occurs without --run --gpu; one bounded worker loads weights once.
24 disjoint pairs are the inference clusters. Full/direct/online raw are retained.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
import traceback
import zlib

import numpy as np

from common import ROOT, atomic_json, config, repair_incomplete_tail
from prepare_review4_mvp import STORE, MANIFEST, SELECTION, freeze_manifest, cache_path, select, ANNOTATION

OUT=ROOT/'results/review4/mvp'
PROTOCOL=ROOT/'configs/review4_mvp_runtime.json'
POLICY=ROOT/'configs/review4_improved_policy.json'
ADAPTER=ROOT/'configs/review4_sparse_online.json'
ROUTE=ROOT/'results/review4/headroom/route_frozen.json'
SEED=2026121402
EXPECTED=192
DIRECT_INSTRUCTION='Please provide only the single option letter (A or B) within the <answer> </answer> tags.'
SOURCES=['scripts/review4_mvp.py','scripts/prepare_review4_mvp.py','scripts/prepare_external.py',
         'scripts/review4_sparse_online.py','scripts/review4_improved_policy.py','scripts/review4_runtime.py',
         'scripts/review4_common.py','scripts/review4_headroom.py','scripts/review4_hard_transfer.py',
         'scripts/review4_holmes_latency.py','scripts/round2_policy.py','scripts/run_round1.py','scripts/common.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def read(path):
    if not Path(path).exists():return []
    data=Path(path).read_bytes()
    if data and not data.endswith(b'\n'):data=data.rsplit(b'\n',1)[0] if b'\n' in data else b''
    return [json.loads(x) for x in data.splitlines() if x.strip()]
def append(path,record):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def request_key(step):return step['id'],step['profile']


def freeze():
    if PROTOCOL.exists():return verify()[0]
    assert not any(p.stat().st_size for p in (STORE/'runtime').glob('*.jsonl'))
    manifest=freeze_manifest()
    sparse=load(POLICY);adapter=load(ADAPTER)
    assert sha(POLICY)=='12732b19c6dc3043bf35ca4e469d4d03340237d81642ddd5eb88615bc2edc0a5'
    assert adapter['frozen_policy_sha256']==sha(POLICY)
    assert sparse['selected']==dict(name='sparse8_32',stages=[8,32],early_margin=.75)
    native=load(ROOT/'configs/review4_holmes_runtime.json')
    rows=manifest['rows'];ids=sorted(r['id'] for r in rows)
    assert len(ids)==len(set(ids))==len({r['source_group'] for r in rows})==48
    groups={p:sorted(r['id'] for r in rows if r['pair_group']==p) for p in sorted({r['pair_group'] for r in rows})}
    assert len(groups)==24 and set(map(len,groups.values()))=={2}
    schedule=[dict(id=i,profile=p) for p in ['native','direct'] for i in ids]
    rng=random.Random(SEED);pair_order=list(groups);rng.shuffle(pair_order)
    for pair in pair_order:
        member_ids=list(groups[pair]);rng.shuffle(member_ids)
        for i in member_ids:
            methods=['online_fixed32','online_sparse8_32'];rng.shuffle(methods)
            schedule.extend(dict(id=i,profile=p) for p in methods)
    cfg=dict(frozen_at=time.time(),manifest_sha256=sha(MANIFEST),selection_sha256=sha(SELECTION),
             source_sha256={p:sha(ROOT/p) for p in SOURCES},sparse_policy_sha256=sha(POLICY),sparse_adapter_config_sha256=sha(ADAPTER),route_sha256=sha(ROUTE),
             sparse_policy=sparse['selected'],model=native['models']['videor1'],policies=native['policies'],dev_route=load(ROUTE)['selected']['policy'],
             seed=SEED,schedule=schedule,expected_requests=EXPECTED,profile_requests={p:48 for p in ['native','direct','online_fixed32','online_sparse8_32']},pairs=24,members=48,repeats=1,
             frames=32,max_pixels=100352,min_pixels=12544,max_new_tokens=2048,checkpoints=native['checkpoints'],max_gpu_memory_fraction=.24,min_free_mib=40960,max_seconds=3600,max_attempts=2,
             native_instruction='Video-R1 reasoning instruction with option examples replaced by only A or B.',direct_instruction=DIRECT_INSTRUCTION,
             warmup_id=manifest['warmup_rows'][0]['id'],warmup_profiles=['native','direct','online_fixed32','online_sparse8_32'],warmup_requests=4,warmup_excluded=True,
             target_refit=False,pair_metric='Both members correct; preserve each member. 24pair clusters for all uncertainty, never48 independent questions.',
             scope=manifest['scope'],prior_target_scope='Sparse selected on old660 only; Holmes late exploratory evaluation is not used for retuning. This new MVP source selection predates any MVP generation.',
             measurement='Actual online processor/chat/H2D + visual prefill + trunk decode + required probes; frames preloaded before timer. Exclude model loading, warmup, frame/cache I/O, GPU audits and output writes. Shared admitted GPU, no isolated speed claim.',
             complete_gate='All192 unique keys and all48 native/direct source IDs; native/direct full scoring raw hashes; exact online answer/trunk prefix/probe counts/input costs match frozen replay. Retain mismatches without retrying for agreement.',
             source_selection='Official pair IDs and video paths only; vertex-disjoint48 synthetic videos. Labels/question/candidates poisoning cannot change selected pair order.')
    assert len(schedule)==len({request_key(s) for s in schedule})==EXPECTED
    atomic_json(PROTOCOL,cfg)
    return cfg


def verify():
    cfg=load(PROTOCOL);manifest=load(MANIFEST)
    assert sha(MANIFEST)==cfg['manifest_sha256'] and sha(SELECTION)==cfg['selection_sha256']
    assert sha(POLICY)==cfg['sparse_policy_sha256'] and sha(ADAPTER)==cfg['sparse_adapter_config_sha256'] and sha(ROUTE)==cfg['route_sha256']
    for path,digest in cfg['source_sha256'].items():assert sha(ROOT/path)==digest,path
    from review4_sparse_online import verify as verify_adapter
    verify_adapter()
    return cfg,manifest


def model_row(row):
    result={k:v for k,v in row.items() if k not in {'answer','Explanation','explanation','original_answer'}}
    result.update(answer='',split='frozen_mvp_confirmation')
    return result


def prompt_text(row,direct=False):
    from review4_common import prompt_for
    from review4_runtime import VIDEO_R1_INSTRUCTION
    instruction=DIRECT_INSTRUCTION if direct else VIDEO_R1_INSTRUCTION.replace('(e.g., A, B, C, D, E, F, etc.)','(A or B)')
    return prompt_for(row).replace('Put your final answer in \\boxed{}.','')+'\n'+instruction


def runner_class():
    import torch
    from review4_runtime import DenseRunner
    from review4_sparse_online import make_runner_class
    class MVPInputRunner(DenseRunner):
        def prepare_inputs(self,row):
            started=time.perf_counter()
            assert self._preloaded_id==row['id'],'Frames must be preloaded outside online timer'
            frames,fps,timestamps=self._preloaded_frames
            text=prompt_text(row,self.cfg.get('prompt_mode')=='mvp_direct')
            messages=[dict(role='user',content=[dict(type='video',video='local'),dict(type='text',text=text)])]
            prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=self.processor(text=[prompt],videos=[torch.from_numpy(frames).permute(0,3,1,2)],fps=fps,do_resize=False,return_tensors='pt').to('cuda')
            return inputs,dict(preprocess_seconds=time.perf_counter()-started,frames=len(frames),fps=fps,timestamps=timestamps,frame_shape=list(frames.shape),prompt_tokens=inputs.input_ids.shape[-1],video_grid_thw=inputs.video_grid_thw.tolist(),frame_IO_excluded=True)
    return make_runner_class(MVPInputRunner)


def online_policy(profile):
    if profile=='online_fixed32':return dict(name='fixed32',gate='none',mode='fixed',budget=32)
    if profile=='online_sparse8_32':
        from review4_sparse_online import online_policy as policy
        return policy()
    return None


def replay(reference,profile):
    if profile=='online_sparse8_32':
        from review4_improved_policy import replay as sparse_replay
        p=sparse_replay(reference,load(POLICY)['selected'])
        return dict(answer=p['answer'],tokens=p['output'],probe_input_tokens=p['probe_input'],probe_calls=p['probe_calls'])
    from round2_policy import replay_dense
    return replay_dense(reference,online_policy(profile))


def fidelity(record,reference):
    expected=replay(reference,record['profile'])
    observed=[record['final_answer'],record['online_decode_tokens_including_probes'],record['online_probe_input_tokens'],record['online_probe_calls']]
    target=[expected['answer'],expected['tokens'],expected['probe_input_tokens'],expected['probe_calls']]
    trunk_n=expected['tokens']-expected['probe_calls'];prefix=reference['token_ids'][:trunk_n]
    trunk_agrees=len(record['token_ids'])==trunk_n and record['token_ids']==prefix
    digest=lambda ids:hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    inputs_agree=all(record[f]==reference[f] for f in ['frames','timestamps','frame_shape','video_grid_thw','prompt_tokens'])
    return dict(agrees=observed==target and trunk_agrees and inputs_agree,observed=observed,reference=target,exact_generated_trunk_prefix_agrees=trunk_agrees,input_metadata_agrees=inputs_agree,observed_trunk_sha256=digest(record['token_ids']),reference_prefix_sha256=digest(prefix))


def cpu_audit():
    cfg,manifest=verify()
    import pyarrow.parquet as pq
    import torch
    from review4_common import semantic_answer,parser_selfcheck
    from transformers import AutoProcessor
    assert not torch.cuda.is_initialized()
    annotations=pq.read_table(ANNOTATION).to_pylist()
    ident=lambda pp:[(pid,[r['video_id'] for r in rr]) for pid,rr in pp]
    assert ident(select(annotations))==ident(select([{**r,'answer':'POISON','question':'POISON','candidates':'POISON'} for r in annotations]))
    assert sha(ANNOTATION)==manifest['annotation_sha256']
    cases=parser_selfcheck()
    for text,expected in [('<answer>A</answer>','A'),('\\boxed{B}','B'),('<answer>F</answer>',None),('<answer>A</answer><answer>C</answer>',None)]:assert semantic_answer(text,'AB')==expected
    media=[]
    for row in manifest['rows']+manifest['warmup_rows']:
        marker=load(STORE/'ready'/(row['id']+'.json'));raw=Path(row['video_path']).read_bytes()
        assert marker['manifest_sha256']==sha(MANIFEST) and marker['archive_crc_verified']
        assert len(raw)==row['archive_member']['size'] and zlib.crc32(raw)&0xffffffff==row['archive_member']['crc']==marker['media_crc32']
        assert sha(row['video_path'])==marker['media_sha256']
        frame=cache_path(row);assert sha(frame)==marker['cached_frames']['sha256']
        with np.load(frame) as d:assert len(d['frames'])==len(d['timestamps'])==32 and np.all(np.diff(d['timestamps'])>=0)
        for direct in [False,True]:
            clean=prompt_text(model_row(row),direct);poison=prompt_text({**row,'answer':'POISON','explanation':'POISON','pair_id':'POISON'},direct)
            assert clean==poison and 'POISON' not in clean
            assert '(A or B)' in clean and 'C, D' not in clean
        media.append(row['id'])
    processor=AutoProcessor.from_pretrained(cfg['model'].get('processor_path',cfg['model']['path']),local_files_only=True)
    token_ids=[processor.tokenizer.encode(c,add_special_tokens=False) for c in 'AB'];assert all(len(t)==1 for t in token_ids)
    example=manifest['rows'][0]
    with np.load(cache_path(example)) as d:
        frames=d['frames'];fps=float(d['fps'])
    inputs=[]
    for direct in [False,True]:
        messages=[dict(role='user',content=[dict(type='video',video='local'),dict(type='text',text=prompt_text(model_row(example),direct))])]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        value=processor(text=[text],videos=[torch.from_numpy(frames).permute(0,3,1,2)],fps=fps,do_resize=False,return_tensors='pt')
        inputs.append(dict(direct=direct,prompt_tokens=value.input_ids.shape[-1],grid=value.video_grid_thw.tolist()))
    expected={(r['id'],p) for r in manifest['rows'] for p in cfg['profile_requests']}
    assert {request_key(s) for s in cfg['schedule']}==expected and len(cfg['schedule'])==len(expected)==192
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,gpu_launched=False,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),selection_sha256=sha(SELECTION),new_model_outcomes=0,media_CRC_SHA_cache_checks=len(media),evaluation_members=48,pair_clusters=24,poisoned_selection_invariance=True,poisoned_gold_prompt_invariance_checks=100,AB_parser_additional_cases=4,shared_parser_cases=cases,AB_single_token_ids=token_ids,processor_CPU_inputs=inputs,sparse_adapter_cpu_audit=load(ROOT/'results/review4/improvement/online_cpu_audit.json'),expected_requests=192,excluded_warmup_requests=4,source_frozen=True,command_args=['/tmp/tekai324_deer/env/bin/python','scripts/review4_mvp.py','--run','--gpu','{gpu}'],command='/tmp/tekai324_deer/env/bin/python scripts/review4_mvp.py --run --gpu N',postprocess_command='/tmp/tekai324_deer/env/bin/python scripts/review4_mvp.py --summarize --audit',scope=cfg['scope'],ready=False,awaiting_independent_preflight=True,updated_at=time.time())
    atomic_json(OUT/'cpu_audit.json',result);atomic_json(OUT/'ready.json',result)
    return result


def publish_ready():
    cfg,_=verify()
    result=load(OUT/'cpu_audit.json')
    audit_path=ROOT/'results/review4/improvement/mvp_preflight_audit.json'
    independent=load(audit_path)
    assert result['passed'] and independent['passed']
    assert result['protocol_sha256']==sha(PROTOCOL)==independent['protocol_sha256']
    result.update(ready=True,awaiting_independent_preflight=False,independent_audit_path=str(audit_path),independent_audit_sha256=sha(audit_path),updated_at=time.time())
    atomic_json(OUT/'ready.json',result)
    return result


def run(gpu):
    import fcntl
    STORE.mkdir(parents=True,exist_ok=True)
    lock=(STORE/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg,manifest=verify();ready=load(OUT/'ready.json')
    assert ready['ready'] and ready['protocol_sha256']==sha(PROTOCOL)
    assert sha(ready['independent_audit_path'])==ready['independent_audit_sha256']
    assert load(ready['independent_audit_path'])['passed']
    from review4_hard_transfer import admission
    deadline=time.time()+cfg['max_seconds'];runtime=STORE/'runtime';runtime.mkdir(parents=True,exist_ok=True)
    for name in ['records','errors','warmups']:repair_incomplete_tail(runtime/(name+'.jsonl'))
    target=runtime/'records.jsonl';errors=runtime/'errors.jsonl';existing=read(target)
    expected={request_key(s) for s in cfg['schedule']};done={request_key(r) for r in existing}
    assert len(done)==len(existing) and done<=expected
    def state(stage,**extra):atomic_json(OUT/'status.json',dict(stage=stage,pid=os.getpid(),physical_gpu=gpu,completed=len(done),expected=192,deadline=deadline,protocol_sha256=sha(PROTOCOL),updated_at=time.time(),**extra))
    state('admission');observations=admission(gpu,cfg)
    assert str(gpu)==os.environ.get('CUDA_VISIBLE_DEVICES',str(gpu));os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    import torch
    from run_round1 import get_frames,sync_time
    from review4_common import regrade
    from review4_holmes_latency import gpu_audit
    model=cfg['model'];rcfg=dict(config(),storage='/tmp/tekai324_deer',model_id=model['id'],model_path=model['path'],processor_path=model.get('processor_path',model['path']),frames=32,max_pixels=cfg['max_pixels'],min_pixels=cfg['min_pixels'],max_new_tokens=cfg['max_new_tokens'],checkpoints=cfg['checkpoints'],max_gpu_memory_fraction=.24,answer_format='answer_tag',prompt_mode=None)
    state('loading_model',admission=observations);runner=runner_class()(rcfg)
    by_id={r['id']:r for r in manifest['rows']+manifest['warmup_rows']}
    def collect(row,profile,timed=False):
        runner.cfg=dict(rcfg,prompt_mode='mvp_direct' if profile=='direct' else None)
        runner._preloaded_id=row['id'];runner._preloaded_frames=get_frames(row,runner.cfg)
        before=gpu_audit(gpu) if timed else None
        started=sync_time();record=runner.collect(model_row(row),policy=online_policy(profile),collect_probes=profile!='direct');outer_elapsed=sync_time()-started
        # The frozen adapter verifies source/file hashes around collect. Those
        # audit reads are outside the unchanged DenseRunner's synchronized wall
        # timer. Its timer includes all processor/prefill/decode/gate/probe work.
        elapsed=record['diagnostic_wall_seconds']
        after=gpu_audit(gpu) if timed else None
        record.update(gold=row['answer']);record=regrade(record,row['choices'])
        record.update(profile=profile,pair_group=row['pair_group'],pair_member=row['member'],model_input_gold_redacted=True,physical_gpu=gpu,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),cached_frames_sha256=sha(cache_path(row)),model_id=model['id'],model_revision=model['revision'],measurement=cfg['measurement'],measured_at=time.time())
        if timed:record.update(elapsed_seconds=elapsed,outer_collect_seconds=outer_elapsed,timing_source='unchanged_DenseRunner_collect_synchronized_wall',gpu_audit_before=before,gpu_audit_after=after,observed_clean=before['observed_clean'] and after['observed_clean'])
        return record
    warmup_done={(r['id'],r['profile']) for r in read(runtime/'warmups.jsonl')}
    for profile in cfg['warmup_profiles']:
        if (cfg['warmup_id'],profile) in warmup_done:continue
        assert time.time()<deadline,'Deadline reached in warmup'
        record=collect(by_id[cfg['warmup_id']],profile);record['excluded_warmup']=True;append(runtime/'warmups.jsonl',record)
    attempts=Counter()
    for e in read(errors):attempts[request_key(e)]+=1
    refs={r['id']:r for r in existing if r['profile']=='native'}
    for step in cfg['schedule']:
        key=request_key(step)
        if key in done:continue
        assert time.time()<deadline,'One-hour bounded worker elapsed; partial raw retained'
        row=by_id[step['id']];profile=step['profile']
        if profile.startswith('online'):assert len(refs)==48,'Need complete native group before online'
        state('collecting',current=step)
        while key not in done:
            assert attempts[key]<cfg['max_attempts'],'Finite retry budget exhausted'
            assert time.time()<deadline,'One-hour deadline reached during retries'
            try:
                record=collect(row,profile,profile.startswith('online'))
                if profile.startswith('online'):record['fidelity']=fidelity(record,refs[row['id']])
                append(target,record);done.add(key)
                if profile=='native':refs[row['id']]=record
                print('MVP',len(done),'/192',step,'tokens',record['full_tokens'],'fidelity',record.get('fidelity',{}).get('agrees'),flush=True)
            except Exception as error:
                attempts[key]+=1;append(errors,{**step,'attempt':attempts[key],'error':repr(error),'traceback':traceback.format_exc(),'at':time.time()});torch.cuda.empty_cache()
                if attempts[key]>=cfg['max_attempts']:raise
    state('complete');return summarize()


def cluster_interval(values,seed=SEED):
    values=np.asarray(values,float);assert len(values)==24
    rng=np.random.default_rng(seed);draws=values[rng.integers(0,24,(5000,24))].mean(axis=1)
    return dict(mean=float(values.mean()),pair_cluster_bootstrap95=np.quantile(draws,[.025,.975]).tolist(),pair_clusters=24,draws=5000)


def summarize():
    cfg,manifest=verify();path=STORE/'runtime/records.jsonl';records=read(path)
    expected={request_key(s) for s in cfg['schedule']};keys=[request_key(r) for r in records]
    assert len(keys)==len(set(keys)) and set(keys)<=expected
    result=dict(complete=set(keys)==expected,completed=len(records),expected=192,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),scope=cfg['scope'],profile_counts=dict(Counter(r['profile'] for r in records)),updated_at=time.time())
    if not result['complete']:atomic_json(OUT/'summary.json',result);return result
    from review4_common import regrade
    from round2_policy import replay_dense
    from review4_improved_policy import replay as sparse_replay
    from review4_headroom import replay_route
    by_id={r['id']:r for r in manifest['rows']};by_key={request_key(r):r for r in records}
    ids=sorted(by_id);native=[by_key[i,'native'] for i in ids];failures=[]
    for r in records:
        src=by_id[r['id']]
        assert r['protocol_sha256']==sha(PROTOCOL) and r['manifest_sha256']==sha(MANIFEST)
        assert r['gold']==src['answer'] and r['model_input_gold_redacted'] and r['pair_group']==src['pair_group']
        assert r['cached_frames_sha256']==sha(cache_path(src)) and r['frames']==32
        assert len(r['token_ids'])==r['full_tokens'] and regrade(r,src['choices'])['final_answer']==r['final_answer']
        assert r['full_correct']==(r['final_answer']==r['gold'])
        for cp in r['checkpoints']:
            p=cp['neutral'];assert len(p['normalized_option_probs'])==2 and abs(sum(p['normalized_option_probs'])-1)<1e-5
            assert p['valid']==(p['unrestricted_next_token'] in src['choices'])
        if r['profile'].startswith('online'):
            f=fidelity(r,by_key[r['id'],'native']);assert r['fidelity']==f
            if not f['agrees']:failures.append(dict(id=r['id'],profile=r['profile'],**f))
    result.update(audit_passed=not failures,fidelity_failures=failures,raw_sha256=sha(path),raw_path=str(path),all_outcomes_preserved=True,truncated_counts=dict(Counter(r['profile'] for r in records if r['truncated'])),pair_clusters=24,members=48)
    predictions={p['name']:[replay_dense(r,p) for r in native] for p in cfg['policies']}
    route=[replay_route(r,cfg['dev_route']) for r in native];predictions['dev_route_margin05']=[dict(answer=p['answer'],tokens=p['output'],probe_input_tokens=p['probe_input']) for p in route]
    sparse=[sparse_replay(r,cfg['sparse_policy']) for r in native];predictions['sparse8_32']=[dict(answer=p['answer'],tokens=p['output'],probe_input_tokens=p['probe_input']) for p in sparse]
    predictions['direct']=[dict(answer=by_key[i,'direct']['final_answer'],tokens=by_key[i,'direct']['full_tokens'],probe_input_tokens=0) for i in ids]
    pair_ids=sorted({r['pair_group'] for r in native});pair_indices=[[j for j,r in enumerate(native) if r['pair_group']==pair] for pair in pair_ids]
    table=[];correctness={};joint={}
    for name,pp in predictions.items():
        cc=np.array([p['answer']==r['gold'] for p,r in zip(pp,native)],int);correctness[name]=cc
        jj=np.array([int(cc[ix].all()) for ix in pair_indices]);joint[name]=jj
        table.append(dict(policy=name,n=48,correct=int(cc.sum()),accuracy=float(cc.mean()),both_correct_pairs=int(jj.sum()),pair_accuracy=float(jj.mean()),mean_output=statistics.mean(p['tokens'] for p in pp),mean_probe_input=statistics.mean(p.get('probe_input_tokens',0) for p in pp),member_accuracy_interval=cluster_interval([cc[ix].mean() for ix in pair_indices]),joint_accuracy_interval=cluster_interval(jj)))
    differences=[]
    for name in predictions:
        for baseline in ['full','fixed32','direct']:
            delta=correctness[name]-correctness[baseline]
            differences.append(dict(policy=name,reference=baseline,member_delta=cluster_interval([delta[ix].mean() for ix in pair_indices]),joint_delta=cluster_interval(joint[name]-joint[baseline]),member_gains=int((delta>0).sum()),member_harms=int((delta<0).sum())))
    result.update(table=table,paired_differences=differences,uncertainty='5000 bootstrap draws over24disjoint pairs; both members always resampled together; descriptive multi-comparisons, no p>0.05 equivalence claim.',timing_complete=False)
    if not failures:
        means={p:np.array([np.mean([by_key[ids[j],p]['elapsed_seconds'] for j in ix]) for ix in pair_indices]) for p in ['online_fixed32','online_sparse8_32']}
        rng=np.random.default_rng(SEED);draw=rng.integers(0,24,(5000,24));ratios=means['online_fixed32'][draw].mean(axis=1)/means['online_sparse8_32'][draw].mean(axis=1)
        result.update(timing_complete=True,timing=dict(pair_clusters=24,members=48,repeats=1,measurement=cfg['measurement'],fixed_mean_seconds=float(means['online_fixed32'].mean()),sparse_mean_seconds=float(means['online_sparse8_32'].mean()),fixed_over_sparse_ratio=float(means['online_fixed32'].mean()/means['online_sparse8_32'].mean()),pair_cluster_ratio_bootstrap95=np.quantile(ratios,[.025,.975]).tolist(),observed_clean_requests=sum(r.get('observed_clean',False) for r in records if r['profile'].startswith('online'))))
    atomic_json(OUT/'summary.json',result)
    with (STORE/'runtime/paired_predictions.jsonl').open('w') as f:
        for j,r in enumerate(native):f.write(json.dumps(dict(id=r['id'],pair_group=r['pair_group'],gold=r['gold'],predictions={name:pp[j] for name,pp in predictions.items()}))+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--cpu-audit',action='store_true');p.add_argument('--publish-ready',action='store_true');p.add_argument('--summarize',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--gpu',type=int,choices=range(6));a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        result=freeze() if a.freeze else cpu_audit() if a.cpu_audit else publish_ready() if a.publish_ready else summarize() if a.summarize or a.audit else run(a.gpu) if a.run and a.gpu is not None else p.error('Choose mode; --run requires --gpu')
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    except BaseException as e:
        if a.run:atomic_json(OUT/'failure.json',dict(stage='failed',pid=os.getpid(),gpu=a.gpu,error=repr(e),traceback=traceback.format_exc(),partial_raw_preserved=True,updated_at=time.time()))
        raise
