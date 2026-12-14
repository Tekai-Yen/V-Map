"""Freeze a fourth dataset without labels/scores affecting selection; selective ZIP reads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import requests
import pyarrow.parquet as pq

from common import ROOT, atomic_json, stable_hash
import prepare_external as remote

STORE = Path('/tmp/tekai324_deer/review3/nextqa')
REVISION = 'a0d7729e38399da9c8a70c59aa4ad7f6996d3c00'
BASE = f'https://huggingface.co/datasets/lmms-lab/NExTQA/resolve/{REVISION}/'
CONFIG = ROOT/'configs/review3_nextqa.json'
STATUS = ROOT/'results/review3/nextqa_preparation.json'
SEED = 20261213


def configure_remote():
    # Process-local reuse of verified range and CRC helpers. No source file edit.
    remote.STORE = STORE
    remote.BASE = BASE


def freeze():
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    STORE.mkdir(parents=True, exist_ok=True)
    meta = STORE/'mc_test.parquet'
    if not meta.exists():
        r = requests.get(BASE+'MC/test-00000-of-00001.parquet', timeout=90)
        r.raise_for_status();meta.write_bytes(r.content)
    info=requests.get(f'https://huggingface.co/api/datasets/lmms-lab/NExTQA/tree/{REVISION}?recursive=true&expand=false',timeout=30)
    info.raise_for_status()
    archive=next(x for x in info.json() if x['path']=='videos.zip')
    configure_remote();members=remote.index_one(archive)
    by_video={Path(x['filename']).stem:x for x in members}
    annotations=pq.read_table(meta).to_pylist()
    videos=defaultdict(list)
    for row in annotations:
        vid=str(row['video'])
        if vid in by_video:
            videos[vid].append(row)
    # For each category, choose one question per retained source; use no gold.
    category={'C':'causal','T':'temporal','D':'descriptive'}
    buckets=defaultdict(list)
    for vid,questions in videos.items():
        by_type=defaultdict(list)
        for q in questions:by_type[q['type'][0]].append(q)
        for typ,items in by_type.items():
            if typ not in category:continue
            q=min(items,key=lambda q:stable_hash(f'nextqa:q:{SEED}:{vid}:{q["qid"]}'))
            buckets[typ].append((vid,q))
    for typ in buckets:buckets[typ].sort(key=lambda item:stable_hash(f'nextqa:source:{SEED}:{item[0]}'))
    selected=[];used=set();indexes=Counter();counts=Counter()
    while min(counts[t] for t in category)<60:
        for typ in sorted(category):
            if counts[typ]>=60:continue
            while indexes[typ]<len(buckets[typ]) and buckets[typ][indexes[typ]][0] in used:indexes[typ]+=1
            if indexes[typ]>=len(buckets[typ]):raise RuntimeError('Insufficient distinct sources')
            vid,q=buckets[typ][indexes[typ]];indexes[typ]+=1;used.add(vid);counts[typ]+=1
            selected.append({'id':f'nextqa_{vid}_{q["qid"]}','dataset':'nextqa','split':'prospective_fourth_dataset',
                'source_group':'nextqa:'+vid,'video_id':'nextqa_'+vid,'subject':category[typ],
                'task_type':q['type'],'question':q['question'],'choices':{chr(65+i):q['a'+str(i)] for i in range(5)},
                'answer':chr(65+int(q['answer'])),'video_path':str(STORE/'videos'/(vid+'.mp4')),
                'archive_member':by_video[vid]})
    assert len(selected)==len(used)==180
    cfg={'frozen_at':time.time(),'seed':SEED,'dataset_id':'lmms-lab/NExTQA','canonical_dataset_id':'lmms-eval/NExTQA',
         'revision':REVISION,'annotation_sha256':hashlib.sha256(meta.read_bytes()).hexdigest(),
         'sampling':'One MC test question per video, 60 causal/60 temporal/60 descriptive; deterministic seeded hash ranking, no outcome/gold-based selection.',
         'scope':'New dataset for this project, no target threshold fitting. Released checkpoint training exposure cannot be ruled out; not an official full-benchmark score.',
         'native_policy':{'name':'vmap_frozen075','gate':'none','mode':'confidence','score':'margin','threshold':.75},
         'profiles':['videor1_full_and_probes','videor1_direct_boxed','videor1_direct_tag','videoauto_full_and_probes','evathink_native'],
         'frames':32,'max_pixels':100352,'min_pixels':12544,'max_new_tokens':2048,
         'checkpoints':[0,8,16,32,64,128,256,512],'target_tuning':False,'audio':False,'subtitles':False,
         'forbidden_physical_gpus':[4],'rows':selected}
    atomic_json(CONFIG,cfg)
    print('FROZEN',len(selected),dict(counts),flush=True)
    return cfg


def prepare(workers=3):
    cfg=freeze();configure_remote()
    ready=STORE/'ready';ready.mkdir(parents=True,exist_ok=True)
    def one(row):
        mark=ready/(row['id']+'.json')
        if mark.exists():return row['id']
        remote.extract_member(row)
        remote.seek_cache(row,32)
        atomic_json(mark,{'id':row['id'],'ready_at':time.time(),'frames':32,
                         'archive_crc_verified':True})
        return row['id']
    done={p.stem for p in ready.glob('*.json')};errors=[]
    atomic_json(STATUS,{'stage':'preparing','expected':180,'completed':len(done),'updated_at':time.time()})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one,r):r for r in cfg['rows'] if r['id'] not in done}
        for future in as_completed(futures):
            row=futures[future]
            try:
                done.add(future.result());print('READY',row['id'],len(done),flush=True)
            except Exception as exc:
                errors.append({'id':row['id'],'error':repr(exc)});print('ERROR',errors[-1],flush=True)
            atomic_json(STATUS,{'stage':'preparing','expected':180,'completed':len(done),'errors':errors,'updated_at':time.time()})
    complete=len(done)==180
    atomic_json(STATUS,{'stage':'complete' if complete else 'incomplete','complete':complete,
                       'expected':180,'completed':len(done),'errors':errors,'updated_at':time.time()})
    if not complete:raise RuntimeError(f'Only {len(done)}/180 media ready; no replacement sampling')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true');parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.freeze_only:freeze()
    else:prepare(args.workers)
