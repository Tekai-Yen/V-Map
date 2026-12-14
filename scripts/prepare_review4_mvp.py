"""Outcome-blind official MVP CLEVRER pair pilot; bounded selective ZIP ranges."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import struct
import time
import zlib

import requests

from common import ROOT, atomic_json, stable_hash
import prepare_external as remote

STORE = Path('/tmp/tekai324_deer/review4/mvp')
OUT = ROOT/'results/review4/mvp'
ANNOTATION = Path('/tmp/tekai324_deer/review4/literature/mvp/intuitive_physics_mini.parquet')
SELECTION = ROOT/'configs/review4_mvp_selection.json'
MANIFEST = ROOT/'configs/review4_mvp_manifest.json'
REVISION = '335f313b2b1c42c955d5c53f4ca7e66ce70b96eb'
BASE = 'https://data.csail.mit.edu/clevrer/videos/validation/'
ARCHIVE = dict(path='video_validation.zip',size=6206059321,etag='"171e8f339-59db35a74239f"',last_modified='Mon, 03 Feb 2020 22:22:05 GMT')
SEED = 2026121401


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())


def select(annotations):
    """Only source name, paired ID and video path influence ranking or admission."""
    grouped=defaultdict(list)
    for r in annotations:
        if r['source']=='clevrer': grouped[r['video_id'].rsplit('_',1)[0]].append(r)
    chosen=[]; used=set()
    for pair_id in sorted(grouped,key=lambda x:stable_hash(f'mvp:pair:{SEED}:{x}')):
        rr=sorted(grouped[pair_id],key=lambda r:r['video_id'])
        assert len(rr)==2
        vids={r['video_path'] for r in rr}
        if len(vids)!=2 or vids & used: continue
        chosen.append((pair_id,rr));used.update(vids)
        if len(chosen)==25:break
    assert len(chosen)==25 and len(used)==50
    return chosen


def freeze_selection():
    if SELECTION.exists(): return load(SELECTION)
    import pyarrow.parquet as pq
    annotations=pq.read_table(ANNOTATION).to_pylist()
    selected=select(annotations)
    poisoned=select([{**r,'answer':'POISON','question':'POISON','candidates':'POISON'} for r in annotations])
    ident=lambda pp:[(pid,[r['video_id'] for r in rr]) for pid,rr in pp]
    assert ident(selected)==ident(poisoned)
    rows=[]
    for k,(pid,rr) in enumerate(selected):
        assert rr[0]['question']==rr[1]['question'] and rr[0]['candidates']==rr[1]['candidates']
        candidates=ast.literal_eval(rr[0]['candidates'])
        assert isinstance(candidates,list) and len(candidates)==len(set(candidates))==2
        assert {r['answer'] for r in rr}==set(candidates), 'Opposite gold checked only AFTER selection'
        for j,r in enumerate(rr):
            vid=Path(r['video_path']).stem
            rid=f'mvp_{stable_hash(pid)[:16]}_{j+1}'
            video_id='mvp_clevrer_'+vid
            rows.append(dict(id=rid,dataset='mvp_clevrer',split='new_frozen_pair_confirmation' if k<24 else 'excluded_warmup',pair_id=pid,pair_group='mvp_pair:'+stable_hash(pid)[:24],source_group='clevrer:'+vid,video_id=video_id,official_video_id=r['video_id'],official_video_path=r['video_path'],video_path=str(STORE/'videos'/(vid+'.mp4')),question=r['question'],choices=dict(zip('AB',candidates)),answer='AB'[candidates.index(r['answer'])],subject='intuitive_physics_clevrer',member=j+1))
    cfg=dict(frozen_at=time.time(),dataset='facebook/minimal_video_pairs',revision=REVISION,annotation_path=str(ANNOTATION),annotation_sha256=sha(ANNOTATION),seed=SEED,selection='Stable pair-ID SHA256 rank; greedy vertex-disjoint video paths; first24 pairs evaluation, next1 pair excluded warmup. No answers/questions/candidates or outcomes used for selection.',selection_poison_invariance=True,available_clevrer_rows=sum(r['source']=='clevrer' for r in annotations),available_clevrer_pairs=926,pairs=24,members=48,distinct_video_ids=48,rows=rows[:48],warmup_rows=rows[48:],opposite_gold_verified_after_selection=True,preparation_script_sha256=sha(__file__),archive=ARCHIVE,scope='Synthetic-physics 24pair pilot, not full official MVP score; released-model training exposure unknown; 24pair clusters, not48 independent sources.')
    assert len({r['source_group'] for r in cfg['rows']})==48
    atomic_json(SELECTION,cfg)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'selection_ready.json',dict(frozen=True,selection_sha256=sha(SELECTION),new_model_outcomes=0,pairs=24,members=48,media_complete=False,gpu_launched=False))
    return cfg


def ranged(name,start,end,stream=False):
    assert 0<=start<=end<ARCHIVE['size']
    if end-start+1>2**25: raise IOError('Refuse range above32MiB')
    response=requests.get(BASE+name,params={'mvp_range':f'{start}-{end}'},headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90))
    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{ARCHIVE["size"]}':
        status=response.status_code;response.close();raise IOError(f'Exact206 range rejected: {status}')
    if stream:return response
    try:
        data=response.content
        if len(data)!=end-start+1:raise IOError('Incorrect range length')
        return data
    finally:response.close()


def configure():
    remote.STORE=STORE;remote.BASE=BASE;remote.ranged=ranged


def cache_path(row):
    return Path('/tmp/tekai324_deer/frames')/(stable_hash(f'{row["video_id"]}:32:100352:12544')[:24]+'.npz')


def freeze_manifest():
    if MANIFEST.exists():return load(MANIFEST)
    selection=freeze_selection();configure()
    head=requests.head(BASE+ARCHIVE['path'],timeout=(20,60));head.raise_for_status()
    assert int(head.headers['Content-Length'])==ARCHIVE['size'] and head.headers['ETag']==ARCHIVE['etag']
    assert head.headers['Last-Modified']==ARCHIVE['last_modified']
    assert ranged(ARCHIVE['path'],0,29)[:4]==b'PK\x03\x04'
    members=remote.index_one(ARCHIVE)
    by_stem={Path(m['filename']).stem:m for m in members}
    assert len(by_stem)==len(members)
    cfg={**selection,'selection_sha256':sha(SELECTION),'indexed_archive_members':len(members),'range_206_verified':True}
    for row in cfg['rows']+cfg['warmup_rows']:
        row['archive_member']=by_stem[Path(row['official_video_path']).stem]
        row['frame_cache32']=str(cache_path(row))
    atomic_json(MANIFEST,cfg)
    return cfg


def prepare_one(row):
    configure();remote.extract_member(row)
    raw=Path(row['video_path']).read_bytes()
    assert len(raw)==row['archive_member']['size']
    crc=zlib.crc32(raw)&0xffffffff;assert crc==row['archive_member']['crc']
    remote.seek_cache(row,32)
    frame=cache_path(row)
    import numpy as np
    with np.load(frame) as d:
        assert d['frames'].shape[0]==len(d['timestamps'])==32
        assert np.all(np.diff(d['timestamps'])>=0) and d['frames'].dtype==np.uint8
    marker=dict(id=row['id'],manifest_sha256=sha(MANIFEST),media_crc32=crc,media_sha256=sha(row['video_path']),archive_crc_verified=True,cached_frames=dict(path=str(frame),sha256=sha(frame)),prepared_at=time.time())
    atomic_json(STORE/'ready'/(row['id']+'.json'),marker)
    return row['id']


def prepare():
    cfg=freeze_manifest();started=time.time();completed=[];errors=[]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(prepare_one,r) for r in cfg['rows']+cfg['warmup_rows']]):
                try:completed.append(future.result())
                except Exception as e:errors.append(repr(e))
                atomic_json(OUT/'preparation.json',dict(complete=len(completed)==50,completed=len(completed),expected=50,errors=errors,manifest_sha256=sha(MANIFEST),elapsed_seconds=time.time()-started,gpu_launched=False))
        if errors:raise RuntimeError(errors)
    except BaseException as e:
        atomic_json(OUT/'preparation_failure.json',dict(error=repr(e),branch_closed_no_substitution=True,raw_preserved=True,at=time.time()));raise
    return cfg


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',action='store_true');p.add_argument('--manifest',action='store_true');p.add_argument('--prepare',action='store_true');a=p.parse_args()
    result=freeze_selection() if a.selection else freeze_manifest() if a.manifest else prepare() if a.prepare else p.error('Choose mode')
    print(json.dumps(dict(pairs=result['pairs'],members=result['members'],selection_sha256=sha(SELECTION)),indent=2))
