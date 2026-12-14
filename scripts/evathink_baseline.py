"""Released EVAThink native adaptive baseline, separate Qwen3 architecture protocol."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, atomic_json, config, read_jsonl, repair_incomplete_tail, task_answers, regrade_mcq

OUT=ROOT/'results/evathink'
STORE=Path('/tmp/tekai324_deer')
REV='22cd77000d1aa5c22c3f9f01fbd07d14b95658b0'
MODEL=STORE/'models/EVAThink-Qwen3-VL-8B'


def direct_response(text):
    # Released plain-prompt outputs can start with "B. <option text>" rather
    # than the training reward's answer tag. This changes mode accounting only.
    return bool(re.match(r'^\s*(?:<answer>|\\boxed\{|(?:\*\*)?(?:\([A-E]\)|[A-E](?=[.)/:\s]|$)))',text))


def freeze():
    path=ROOT/'configs/evathink_validation.json'
    if path.exists():
        return json.loads(path.read_text())
    old=json.loads((ROOT/'configs/round2_manifest.json').read_text())
    external=json.loads((ROOT/'configs/external_validation.json').read_text())
    cfg={'frozen_at':time.time(),'model_id':'MaplesWCT/EVAThink','revision':REV,
         'model_path':str(MODEL),'frames':32,'max_pixels':100352,'min_pixels':12544,'max_new_tokens':2048,
         'prompt':'Plain question and options only, native adaptive mode; no forced think/answer instruction.',
         'answer_extraction':'Last answer tag, then box, then explicit leading option; no gold/choice-text matching.',
         'rows':old['mmvu_holdout']+old['tempcompass_holdout']+external['rows'],
         'scope':'Released RL adaptive baseline, no application or fitting of our stopping policy. Same frozen sources and frame timestamps. Qwen3 uses factor32 resizing and its own vocabulary/backend; no equal-FLOP or cross-backend speed claim.',
         'gpu_assignments':{'mmvu':1,'tempcompass':0,'videomme':4}}
    atomic_json(path,cfg)
    return cfg


def prepare():
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id='MaplesWCT/EVAThink',revision=REV,local_dir=str(MODEL),max_workers=4)
    atomic_json(ROOT/'results/external/evathink_model_ready.json',{'path':str(MODEL),'revision':REV,'ready_at':time.time()})


def predict(model,processor,row,cfg):
    import av
    import numpy as np
    import torch
    from PIL import Image
    from transformers.video_utils import VideoMetadata
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from run_round1 import get_frames
    from round2_timing import gpu_audit
    inference_row={**row,'answer':''}
    frames,fps,timestamps=get_frames(inference_row,{**config(),'frames':32,'max_pixels':100352})
    h,w=smart_resize(frames.shape[1],frames.shape[2],factor=32,min_pixels=12544,max_pixels=100352)
    resized=np.stack([np.asarray(Image.fromarray(f).resize((w,h),Image.Resampling.BICUBIC)) for f in frames])
    with av.open(row['video_path']) as video:
        stream=video.streams.video[0]
        nominal_fps=float(stream.average_rate or 25)
        total_frames=stream.frames or max(len(frames),int((timestamps[-1]+1/nominal_fps)*nominal_fps))
    # Already sampled frames; fractional source-fps positions preserve their real
    # timestamps in Qwen3's official pair-mean temporal prompt, including VFR.
    metadata=VideoMetadata(total_num_frames=total_frames,fps=nominal_fps,
                           frames_indices=[float(t*nominal_fps) for t in timestamps],height=h,width=w)
    question=inference_row['question']+'\n'+'\n'.join(f'{k}. {v}' for k,v in inference_row['choices'].items())
    messages=[{'role':'user','content':[{'type':'video','video':'local'},{'type':'text','text':question}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    before=gpu_audit()
    torch.cuda.synchronize();started=time.perf_counter()
    inputs=processor(text=[prompt],videos=[torch.from_numpy(resized).permute(0,3,1,2)],
                     video_metadata=[metadata],do_sample_frames=False,do_resize=False,return_tensors='pt').to('cuda')
    temporal_prompt=processor.tokenizer.decode(inputs.input_ids[0],skip_special_tokens=False)
    expected_times=[f'<{sum(timestamps[i:i+2])/len(timestamps[i:i+2]):.1f} seconds>' for i in range(0,len(timestamps),2)]
    actual_times=re.findall(r'<[\d.]+ seconds>',temporal_prompt)
    assert actual_times==expected_times,(actual_times,expected_times)
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=cfg['max_new_tokens'],do_sample=False,use_cache=True,
                              repetition_penalty=1.0,temperature=None,top_p=None,top_k=None)
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    after=gpu_audit()
    ids=output[0,inputs.input_ids.shape[1]:].tolist()
    text=processor.tokenizer.decode(ids,skip_special_tokens=True)
    answers=task_answers(text,'answer_tag')
    if not answers:
        answers=task_answers(text,'boxed_or_label')
    prediction=answers[-1][0] if answers else None
    if prediction not in row['choices']:
        prediction=None
    return {'id':row['id'],'dataset':row['dataset'],'source_group':row['source_group'],
            'profile':'evathink_qwen3_f32','model_id':cfg['model_id'],'model_revision':REV,
            'gold':row['answer'],'final_answer':prediction,'full_correct':prediction==row['answer'],
            'text':text,'full_tokens':len(ids),'token_ids':ids,'answer_format':'answer_tag',
            'native_direct':direct_response(text),'frames':len(frames),'frame_shape':list(resized.shape),
            'timestamps':timestamps,'temporal_prompt_verified':True,'video_grid_thw':inputs.video_grid_thw.tolist(),
            'prompt_tokens':inputs.input_ids.shape[1],'model_input_gold_redacted':True,'max_new_tokens':cfg['max_new_tokens'],
            'truncated':len(ids)==cfg['max_new_tokens'],'actual_online_seconds':seconds,
            'gpu_audit_before':before,'gpu_audit_after':after,'gpu_clean_observed':before['clean_observed'] and after['clean_observed'],
            'duration_group':row.get('duration_group'),'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'backend':'HF generate, BF16 SDPA; different architecture from custom Qwen2 diagnostic/replay backend'}


def collect(dataset,limit=None):
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    cfg=freeze();OUT.mkdir(parents=True,exist_ok=True)
    rows=[r for r in cfg['rows'] if r['dataset']==dataset]
    if limit:
        rows=rows[:limit]
    target=OUT/(dataset+'.jsonl')
    status=OUT/(dataset+'_status.json')
    repair_incomplete_tail(target)
    done={r['id'] for r in read_jsonl(target)}
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.45,0)
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={'':'cuda:0'},
                                                       attn_implementation='sdpa',local_files_only=True).eval()
    for row in rows:
        if row['id'] in done:
            continue
        record=predict(model,processor,row,cfg)
        with target.open('a') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        done.add(row['id'])
        atomic_json(status,{'stage':'running','completed':len(done),'expected':len(rows),'updated_at':time.time()})
        print(dataset,row['id'],'tokens',record['full_tokens'],'direct',record['native_direct'],'parsed',record['final_answer'] is not None,flush=True)
    atomic_json(status,{'stage':'complete' if not limit else 'pilot_complete','completed':len(done),'expected':len(rows),'updated_at':time.time()})


def summarize():
    import statistics
    cfg=freeze();table=[]
    for dataset in cfg['gpu_assignments']:
        # Read raw native responses: task scoring is explicitly recorded above.
        path=OUT/(dataset+'.jsonl')
        rows=[regrade_mcq(json.loads(line)) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        expected={r['id'] for r in cfg['rows'] if r['dataset']==dataset}
        assert len(rows)==len({r['id'] for r in rows})
        complete={r['id'] for r in rows}==expected
        cell={'dataset':dataset,'n':len(rows),'expected':len(expected),'complete':complete}
        if complete:
            cell.update(accuracy=statistics.mean(r['full_correct'] for r in rows),mean_output_tokens=statistics.mean(r['full_tokens'] for r in rows),
                        native_direct_rate=statistics.mean(direct_response(r['text']) for r in rows),invalid_answers=sum(r['final_answer'] is None for r in rows),
                        mean_visual_tokens=statistics.mean(__import__('math').prod(r['video_grid_thw'][0])/4 for r in rows),
                        truncations=sum(r['truncated'] for r in rows))
        table.append(cell)
    result={'table':table,'complete':all(r['complete'] for r in table),'updated_at':time.time(),
            'model_id':cfg['model_id'],'revision':REV,'scope':cfg['scope'],
            'mode_definition':'Direct if response begins with answer tag, boxed answer, or explicit option letter; computed from text, including correction of early tag-only accounting. Does not affect generation or accuracy.'}
    atomic_json(OUT/'summary.json',result)
    from write_project_findings import write
    write()
    return result


def supervise():
    import psutil
    cfg=freeze();OUT.mkdir(parents=True,exist_ok=True)
    state_path=OUT/'jobs.json';jobs=json.loads(state_path.read_text()) if state_path.exists() else {}
    deadline=time.time()+12*3600
    def live(item):
        try:
            p=psutil.Process(item.get('pid',-1));return p.is_running() and p.status()!=psutil.STATUS_ZOMBIE
        except (psutil.Error,ValueError):return False
    while time.time()<deadline:
        ready=(ROOT/'results/external/evathink_model_ready.json').exists()
        if not ready:
            download=jobs.get('download')
            if download is None:
                pointer=ROOT/'results/external/evathink_download_pid.json'
                download=json.loads(pointer.read_text()) if pointer.exists() else {}
                jobs['download']=download
            if not live(download):
                attempt=download.get('attempt',0)+1
                if attempt<=3:
                    with (STORE/'external/logs/evathink_download.log').open('a') as log:
                        child=subprocess.Popen([sys.executable,'-u','scripts/evathink_baseline.py','--prepare'],cwd=ROOT,
                            env={**os.environ,'HF_HOME':str(STORE/'hf'),'HF_HUB_CACHE':str(STORE/'hf/hub'),'HF_HUB_DISABLE_XET':'1'},
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    jobs['download']={'pid':child.pid,'attempt':attempt}
        pilot_status=OUT/'tempcompass_status.json'
        if pilot_status.exists() and json.loads(pilot_status.read_text()).get('stage')=='pilot_complete':
            jobs['pilot_passed']=True
        default_status=ROOT/'results/external/default_status.json'
        pilot_gpu_available=default_status.exists() and json.loads(default_status.read_text()).get('stage')=='complete'
        if ready and pilot_gpu_available and not jobs.get('pilot_passed') and not live(jobs.get('pilot',{})):
            attempt=jobs.get('pilot',{}).get('attempt',0)+1
            if attempt<=3:
                with (STORE/'external/logs/evathink_pilot.log').open('a') as log:
                    child=subprocess.Popen([sys.executable,'-u','scripts/evathink_baseline.py','--dataset','tempcompass','--limit','2'],cwd=ROOT,
                        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','HF_HOME':str(STORE/'hf'),'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'},
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                jobs['pilot']={'pid':child.pid,'attempt':attempt,'gpu':0}
        for dataset,gpu in cfg['gpu_assignments'].items():
            dependency={'mmvu':'base_mmvu','tempcompass':'default','videomme':'videor1_f32_online'}[dataset]
            dependency_path=ROOT/'results/external'/f'{dependency}_status.json'
            available=dependency_path.exists() and json.loads(dependency_path.read_text()).get('stage')=='complete'
            status_path=OUT/f'{dataset}_status.json'
            complete=status_path.exists() and json.loads(status_path.read_text()).get('stage')=='complete'
            if ready and jobs.get('pilot_passed') and available and not complete and not live(jobs.get(dataset,{})):
                attempt=jobs.get(dataset,{}).get('attempt',0)+1
                if attempt<=3:
                    with (STORE/'external/logs'/f'evathink_{dataset}.log').open('a') as log:
                        child=subprocess.Popen([sys.executable,'-u','scripts/evathink_baseline.py','--dataset',dataset],cwd=ROOT,
                            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HOME':str(STORE/'hf'),'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'},
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    jobs[dataset]={'pid':child.pid,'attempt':attempt,'gpu':gpu}
        atomic_json(state_path,jobs)
        result=summarize()
        atomic_json(OUT/'supervisor_status.json',{'stage':'complete' if result['complete'] else 'running','model_ready':ready,'jobs':jobs,'updated_at':time.time()})
        if result['complete']:
            from research_finalizer import archive
            archive()
            return
        time.sleep(45)
    atomic_json(OUT/'supervisor_status.json',{'stage':'finite_budget_reached','jobs':jobs,'updated_at':time.time()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--supervise',action='store_true')
    parser.add_argument('--dataset',choices=['mmvu','tempcompass','videomme']);parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.supervise:supervise()
    elif args.dataset:collect(args.dataset,args.limit)
    else:freeze()
