"""One fixed BUZZY-style video/text-prior forced-readout control; no tuning.

All model inputs contain only question/options, instruction, video (V only),
and a forced assistant <answer> prefix. This is not ordinary direct decoding.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np

from common import ROOT, atomic_json, repair_incomplete_tail

OUT = ROOT / 'results/review4/contrastive'
STORE = Path('/tmp/tekai324_deer/review4/contrastive')
PROTOCOL = ROOT / 'configs/review4_contrastive.json'
MANIFEST = ROOT / 'configs/review4_mvp_manifest.json'
MVP = ROOT / 'configs/review4_mvp_runtime.json'
PREFIX = '<answer>'
INSTRUCTION = 'Please provide only the single option letter (A or B) within the <answer> </answer> tags.'
ALPHA = .5
SOURCES = ['scripts/review4_contrastive.py', 'scripts/common.py', 'scripts/run_round1.py',
           'scripts/review4_hard_transfer.py', 'scripts/review4_holmes_latency.py']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def read(path):
    if not Path(path).exists(): return []
    data = Path(path).read_bytes()
    if data and not data.endswith(b'\n'): data = data.rsplit(b'\n', 1)[0] if b'\n' in data else b''
    return [json.loads(line) for line in data.splitlines() if line.strip()]
def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())


def model_input(row):
    # Deliberate allowlist; IDs, gold, explanations and paths never enter text.
    assert list(row['choices']) == ['A', 'B']
    return {'question': row['question'], 'choices': {k: row['choices'][k] for k in 'AB'}}


def prompt_text(row):
    row = model_input(row)
    options = '\n'.join(f'{k}. {v}' for k, v in row['choices'].items())
    return f"Question: {row['question']}\nOptions:\n{options}\n\n{INSTRUCTION}"


def prepare(processor, row, branch, frames=None, fps=None):
    import torch
    content = [dict(type='text', text=prompt_text(row))]
    if branch == 'visual': content.insert(0, dict(type='video', video='local'))
    else: assert branch == 'text'
    rendered = processor.apply_chat_template([dict(role='user', content=content)], tokenize=False, add_generation_prompt=True)
    kwargs = dict(text=[rendered], return_tensors='pt')
    if branch == 'visual': kwargs.update(videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], fps=fps, do_resize=False)
    inputs = processor(**kwargs)
    base_tokens = int(inputs.input_ids.shape[-1])
    prefix = processor.tokenizer.encode(PREFIX, add_special_tokens=False)
    tensor = torch.tensor([prefix], dtype=torch.long)
    inputs['input_ids'] = torch.cat([inputs['input_ids'], tensor], -1)
    inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(tensor)], -1)
    return inputs, dict(base_prompt_tokens=base_tokens, forced_prefix_input_tokens=len(prefix),
                        total_prefill_input_tokens=int(inputs.input_ids.shape[-1]), forced_prefix_ids=prefix,
                        input_ids_sha256=hashlib.sha256(inputs.input_ids.numpy().tobytes()).hexdigest(),
                        video_grid_thw=inputs.video_grid_thw.tolist() if branch == 'visual' else None)


def decide(v, t, label_ids):
    scores = {'visual': v, 'text': t, 'buzzy_alpha05': v - ALPHA * t}
    result = {}
    for name, z in scores.items():
        selected = z[label_ids]
        index = int(np.argmax(selected)); unrestricted = int(np.argmax(z))
        result[name] = dict(answer='AB'[index], closed_set_scores=selected.tolist(),
                            unrestricted_next_token_id=unrestricted,
                            unrestricted_argmax_is_available=unrestricted in label_ids,
                            selected_label_is_unrestricted_argmax=unrestricted == label_ids[index])
    return result


def candidate():
    native = load(MVP); manifest = load(MANIFEST)
    assert sha(MANIFEST) == native['manifest_sha256']
    assert manifest['members'] == 48 and manifest['pairs'] == 24
    groups = {}
    for row in manifest['rows']: groups.setdefault(row['pair_group'], []).append(row)
    assert len(groups) == 24 and all(len(rr) == 2 for rr in groups.values())
    for rr in groups.values():
        assert model_input(rr[0]) == model_input(rr[1])
        assert {r['answer'] for r in rr} == {'A', 'B'}
    rng = random.Random(2026121403); ids = sorted(r['id'] for r in manifest['rows']); rng.shuffle(ids)
    schedule = []
    for ident in ids:
        order = ['visual', 'text']; rng.shuffle(order); schedule.append(dict(id=ident, branch_order=order))
    return dict(created_at=time.time(), model=native['model'], manifest_sha256=sha(MANIFEST),
                parent_mvp_protocol_sha256=sha(MVP), source_sha256={p: sha(ROOT / p) for p in SOURCES},
                external_code_path=str(STORE/'literature/run_buzzy_eval.py'),
                external_code_sha256=sha(STORE/'literature/run_buzzy_eval.py'),
                method='BUZZY-style fixed alpha .5 forced option-label readout adapted to video', alpha=ALPHA,
                score='z_visual(label) - 0.5 * z_text(label)', labels='AB', prefix=PREFIX,
                instruction=INSTRUCTION, schedule=schedule, pairs=24, members=48,
                expected_records=48, expected_forward_passes=96, excluded_warmup_forward_passes=2,
                warmup_id=manifest['warmup_rows'][0]['id'], frames=32, max_pixels=100352, min_pixels=12544,
                max_gpu_memory_fraction=.24, min_free_mib=40960, max_seconds=1200, max_attempts=2,
                run_after='MVP original192 requests complete; no simultaneous MVP worker',
                input_allowlist=['question', 'choices', 'cached_video_frames_visual_only'],
                measurement='Synchronized per-branch processor/chat/prefix/H2D/prefill/readout, cached frames loaded before timer. Contrastive uses BOTH prefills and TWO actual readouts; argmax reused without further model forward. Excludes cache I/O, raw writes, GPU audit, model load, warmup. Shared-card diagnostic timing; no FLOP claim.',
                hypothesis='Text-prior subtraction may expose useful visual evidence; no guarantee or own-method novelty, no new stopping method.',
                novelty_boundary='Existing BUZZY already proposes exact subtraction with default .5. CAD predates it with (1+a)zContext-a*zPrior. This is one published-method baseline/control, no training/threshold/alpha grid.',
                sources=[dict(url='https://github.com/dmis-lab/Buzzy', detail='README default .5; official src/run_buzzy_eval.py --contrastive-alpha .5 and MCQA l_img-.5*l_txt'),
                         dict(url='https://txxnrd.github.io/buzzy/', detail='Updated project page; /scicon redirects here'),
                         dict(url='https://arxiv.org/abs/2305.14739', detail='CAD Eq2; alpha1 gives 2zContext-zPrior, not the chosen BUZZY setting')],
                comparison='Forced closed-set readout is separate from ordinary direct generation (~6.8 output tokens on Holmes); invalid unrestricted vocabulary flags retained. No text matching/gold in scoring.',
                metric='48 member accuracy descriptive; primary both-members-correct over24 source-pair clusters. Paired bootstrap over24 clusters only. Text-only same input within pair must produce same logits and cannot solve both opposite-gold members.',
                selection='Already frozen MVP manifest; no outcome/partial Holmes reads or refit; raw-zero verified when freezing.')


def cpu_checks(cfg):
    import torch
    from transformers import AutoProcessor
    assert not torch.cuda.is_initialized()
    processor = AutoProcessor.from_pretrained(cfg['model']['processor_path'], local_files_only=True)
    labels = [processor.tokenizer.encode(k, add_special_tokens=False) for k in 'AB']
    assert all(len(k) == 1 for k in labels)
    manifest = load(MANIFEST); processor_checks = []
    for row in manifest['rows'] + manifest['warmup_rows']:
        poison = {**row, 'id':'POISON', 'pair_id':'POISON', 'pair_group':'POISON', 'answer':'POISON', 'explanation':'POISON', 'outcome':'POISON'}
        assert prompt_text(row) == prompt_text(poison) and 'POISON' not in prompt_text(poison)
        marker = load(Path('/tmp/tekai324_deer/review4/mvp/ready') / (row['id']+'.json'))
        assert sha(row['frame_cache32']) == marker['cached_frames']['sha256']
    example = manifest['rows'][0]
    with np.load(example['frame_cache32']) as data: frames=data['frames']; fps=float(data['fps'])
    poison = {**example, 'answer':'POISON', 'explanation':'POISON', 'pair_id':'POISON'}
    for branch in ['visual', 'text']:
        clean, meta = prepare(processor, example, branch, frames, fps)
        bad, _ = prepare(processor, poison, branch, frames, fps)
        assert set(clean) == set(bad) and all(torch.equal(clean[k], bad[k]) for k in clean)
        assert ('pixel_values_videos' in clean) == (branch == 'visual')
        processor_checks.append(dict(branch=branch, **meta))
    v=np.array([0., 1., 10.]); t=np.array([8., 2., 9.]); result=decide(v,t,[0,1])
    assert result['visual']['answer']=='B' and not result['visual']['unrestricted_argmax_is_available']
    assert result['buzzy_alpha05']['answer']=='B' and not result['buzzy_alpha05']['unrestricted_argmax_is_available']
    assert decide(v+100,t+57,[0,1])['buzzy_alpha05']['answer']==result['buzzy_alpha05']['answer']
    tie=decide(np.ones(3),np.ones(3),[0,1]); assert all(r['answer']=='A' for r in tie.values())
    assert not torch.cuda.is_initialized()
    return dict(passed=True, gpu_launched=False, model_loaded=False, input_poison_checks=50,
                media_cache_hash_checks=50, AB_token_ids=labels, processor_inputs=processor_checks,
                synthetic_score_and_validity_checks=True, gold_free_closed_set_decision=True)


def freeze():
    if PROTOCOL.exists(): return verify()
    mvp_raw=list(Path('/tmp/tekai324_deer/review4/mvp/runtime').glob('*.jsonl'))
    own_raw=list(STORE.glob('*.jsonl'))
    assert not any(p.stat().st_size for p in mvp_raw+own_raw), 'Freeze requires zero MVP and control raw before seeing outcomes'
    cfg=candidate(); checks=cpu_checks(cfg)
    cfg['pre_generation_raw_zero_check']=dict(at=time.time(), mvp_files={str(p):p.stat().st_size for p in mvp_raw}, own_files={str(p):p.stat().st_size for p in own_raw})
    atomic_json(PROTOCOL,cfg)
    atomic_json(OUT/'cpu_audit.json',dict(**checks, protocol_sha256=sha(PROTOCOL), updated_at=time.time()))
    atomic_json(OUT/'ready.json',dict(ready=True, cpu_verified=True, independent_audit_pending=True,
                protocol_sha256=sha(PROTOCOL), expected_records=48, expected_forward_passes=96,
                command='/tmp/tekai324_deer/env/bin/python scripts/review4_contrastive.py --run --gpu N',
                postprocess_command='/tmp/tekai324_deer/env/bin/python scripts/review4_contrastive.py --summarize',
                prerequisite=cfg['run_after'], updated_at=time.time()))
    return cfg


def verify():
    cfg=load(PROTOCOL)
    assert sha(MANIFEST)==cfg['manifest_sha256'] and sha(MVP)==cfg['parent_mvp_protocol_sha256']
    assert cfg['alpha']==ALPHA==.5 and cfg['prefix']==PREFIX and cfg['instruction']==INSTRUCTION
    for path,digest in cfg['source_sha256'].items(): assert sha(ROOT/path)==digest,path
    assert sha(cfg['external_code_path'])==cfg['external_code_sha256']
    return cfg


def run(gpu):
    import fcntl
    STORE.mkdir(parents=True,exist_ok=True)
    lock=(STORE/'worker.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=verify(); ready=load(OUT/'ready.json'); assert ready['ready'] and ready['protocol_sha256']==sha(PROTOCOL)
    mvp_state=load(ROOT/'results/review4/mvp/status.json')
    assert mvp_state['stage']=='complete' and mvp_state['completed']==192, 'Wait for original MVP queue completion'
    from review4_hard_transfer import admission
    deadline=time.time()+cfg['max_seconds']
    for name in ['records','errors','warmups']: repair_incomplete_tail(STORE/(name+'.jsonl'))
    existing=read(STORE/'records.jsonl'); done={r['id'] for r in existing}
    assert len(done)==len(existing) and done<={s['id'] for s in cfg['schedule']}
    def state(stage,**extra): atomic_json(OUT/'status.json',dict(stage=stage,pid=os.getpid(),physical_gpu=gpu,completed=len(done),expected=48,forward_passes=len(done)*2,expected_forward_passes=96,deadline=deadline,protocol_sha256=sha(PROTOCOL),updated_at=time.time(),**extra))
    state('admission'); observations=admission(gpu,cfg)
    assert str(gpu)==os.environ.get('CUDA_VISIBLE_DEVICES',str(gpu)); os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    import torch
    from run_round1 import Runner, sync_time
    from review4_holmes_latency import gpu_audit
    state('loading_model',admission=observations)
    runner=Runner(dict(model_path=cfg['model']['path'],processor_path=cfg['model']['processor_path'],max_gpu_memory_fraction=.24))
    ids=[runner.tokenizer.encode(k,add_special_tokens=False)[0] for k in 'AB']
    manifest=load(MANIFEST); rows={r['id']:r for r in manifest['rows']+manifest['warmup_rows']}
    def collect(row,order,warmup=False):
        with np.load(row['frame_cache32']) as data: frames=data['frames']; fps=float(data['fps']); timestamps=data['timestamps'].tolist()
        before=gpu_audit(gpu); branches={}; zs={}
        for branch in order:
            started=sync_time(); inputs,meta=prepare(runner.processor,row,branch,frames,fps); inputs=inputs.to('cuda')
            prefill_started=sync_time()
            with torch.inference_mode(): output=runner.model(**inputs,use_cache=False,logits_to_keep=1)
            prefill_seconds=sync_time()-prefill_started
            z=output.logits[0,-1].float(); zcpu=z.cpu().numpy(); lps=torch.log_softmax(z,-1)[ids].cpu().tolist()
            branches[branch]=dict(**meta,prefill_seconds=prefill_seconds,elapsed_seconds=sync_time()-started,
                readout_output_tokens=1,label_logits=zcpu[ids].tolist(),label_log_probs=lps,
                unrestricted_next_token_id=int(np.argmax(zcpu)),unrestricted_next_token=runner.tokenizer.decode([int(np.argmax(zcpu))]))
            zs[branch]=zcpu; del inputs,output,z
        combine_started=time.perf_counter(); decisions=decide(zs['visual'],zs['text'],ids); combine_seconds=time.perf_counter()-combine_started
        after=gpu_audit(gpu)
        dest=STORE/'logits'/((row['id']+'_warmup' if warmup else row['id'])+'.npz'); dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,visual=zs['visual'],text=zs['text'],label_ids=np.asarray(ids))
        return dict(id=row['id'],pair_group=row['pair_group'],member=row['member'],gold=row['answer'],branches=branches,decisions=decisions,
                    contrastive_elapsed_seconds=sum(b['elapsed_seconds'] for b in branches.values())+combine_seconds,
                    contrastive_output_readouts=2,contrastive_input_tokens=sum(b['total_prefill_input_tokens'] for b in branches.values()),
                    contrastive_combine_seconds=combine_seconds,branch_order=order,physical_gpu=gpu,
                    gpu_audit_before=before,gpu_audit_after=after,observed_clean=before['observed_clean'] and after['observed_clean'],
                    full_logits_path=str(dest),full_logits_sha256=sha(dest),frames=32,timestamps=timestamps,cached_frames_sha256=sha(row['frame_cache32']),
                    protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),model_id=cfg['model']['id'],model_revision=cfg['model']['revision'],
                    input_gold_explanations_ids_excluded=True,measurement=cfg['measurement'],measured_at=time.time())
    if not read(STORE/'warmups.jsonl'):
        assert time.time()<deadline; record=collect(rows[cfg['warmup_id']],['visual','text'],True); record['excluded_warmup']=True; append(STORE/'warmups.jsonl',record)
    attempts=Counter(e['id'] for e in read(STORE/'errors.jsonl'))
    for step in cfg['schedule']:
        if step['id'] in done: continue
        while step['id'] not in done:
            assert time.time()<deadline, '20min deadline; retain partial raw'
            assert attempts[step['id']]<cfg['max_attempts'], 'Finite retry budget exhausted'
            state('collecting',current=step)
            try:
                record=collect(rows[step['id']],step['branch_order']); append(STORE/'records.jsonl',record); done.add(step['id'])
                print('CONTRASTIVE',len(done),'/48',step['id'],flush=True)
            except Exception as error:
                attempts[step['id']]+=1; append(STORE/'errors.jsonl',dict(**step,attempt=attempts[step['id']],error=repr(error),traceback=traceback.format_exc(),at=time.time())); torch.cuda.empty_cache()
                if attempts[step['id']]>=cfg['max_attempts']: raise
    state('complete'); return summarize()


def summarize():
    cfg=verify(); records=read(STORE/'records.jsonl'); expected={s['id'] for s in cfg['schedule']}
    assert len(records)==48 and {r['id'] for r in records}==expected, 'Complete group only'
    manifest=load(MANIFEST); rows={r['id']:r for r in manifest['rows']}; groups={}
    for r in records:
        assert r['protocol_sha256']==sha(PROTOCOL) and r['gold']==rows[r['id']]['answer']
        assert sha(r['full_logits_path'])==r['full_logits_sha256'] and sha(rows[r['id']]['frame_cache32'])==r['cached_frames_sha256']
        with np.load(r['full_logits_path']) as d: assert decide(d['visual'],d['text'],d['label_ids'].tolist())==r['decisions']
        groups.setdefault(r['pair_group'],[]).append(r)
    assert len(groups)==24 and all(len(rr)==2 for rr in groups.values())
    methods={}; rng=np.random.default_rng(2026121403)
    for method in ['visual','text','buzzy_alpha05']:
        pair=[int(all(r['decisions'][method]['answer']==r['gold'] for r in rr)) for rr in groups.values()]
        boot=np.asarray(pair)[rng.integers(0,24,size=(10000,24))].mean(1)
        methods[method]=dict(member_correct=sum(r['decisions'][method]['answer']==r['gold'] for r in records),members=48,
                            pairs_both_correct=sum(pair),pairs=24,pair_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                            unrestricted_valid=sum(r['decisions'][method]['unrestricted_argmax_is_available'] for r in records),
                            mean_output_readouts=2 if method=='buzzy_alpha05' else 1,
                            mean_input_tokens=float(np.mean([r['contrastive_input_tokens'] if method=='buzzy_alpha05' else r['branches'][method]['total_prefill_input_tokens'] for r in records])),
                            mean_elapsed_seconds=float(np.mean([r['contrastive_elapsed_seconds'] if method=='buzzy_alpha05' else r['branches'][method]['elapsed_seconds'] for r in records])))
    text_pair_logits_equal=all(rr[0]['branches']['text']['label_logits']==rr[1]['branches']['text']['label_logits'] for rr in groups.values())
    result=dict(complete=True,audited_by_runner=True,independent_audit_pending=True,protocol_sha256=sha(PROTOCOL),
                raw_sha256=sha(STORE/'records.jsonl'),methods=methods,text_same_pair_logits_exact=text_pair_logits_equal,
                pair_clusters=24,member_independence_assumed=False,observed_clean_pairs=sum(r['observed_clean'] for r in records),
                novelty_claim=False,new_stopping_method=False,ordinary_direct_comparison='Different forced-readout intervention; do not conflate output token counts.',
                timing_scope=cfg['measurement'],updated_at=time.time())
    atomic_json(OUT/'summary.json',result); return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--freeze',action='store_true'); p.add_argument('--cpu-audit',action='store_true'); p.add_argument('--run',action='store_true'); p.add_argument('--summarize',action='store_true'); p.add_argument('--gpu',type=int); args=p.parse_args()
    if args.freeze: result=freeze()
    elif args.cpu_audit: result=cpu_checks(verify())
    elif args.run:
        assert args.gpu is not None; result=run(args.gpu)
    elif args.summarize: result=summarize()
    else: result=dict(verified=True,protocol_sha256=sha(PROTOCOL),config=verify())
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
