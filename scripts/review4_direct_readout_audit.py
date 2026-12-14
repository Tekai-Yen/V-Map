#!/usr/bin/env python3
"""CPU-only POSTHOC boundary-exact direct-prefix diagnostic; no raw mutation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
import json, hashlib, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from common import regrade_mcq
from review4_common import semantic_answer
OUT=ROOT/'results/review4/direct_readout'
RAW=Path('/tmp/tekai324_deer/review4/direct_readout')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def first_prefix(ids, available, tokenizer):
    """Controller sees generated IDs and label names only; returns on first event."""
    import re
    labels={tokenizer.encode(k,add_special_tokens=False)[0]:k for k in available}
    assert all(len(tokenizer.encode(k,add_special_tokens=False))==1 for k in available)
    rx=re.compile(r'^\s*(?:<answer>\s*)?(['+re.escape(''.join(available))+r'])$')
    prefix=[]
    for index,token in enumerate(ids,1):
        prefix.append(token)
        if token not in labels:continue
        decoded=tokenizer.decode(prefix,skip_special_tokens=False)
        match=rx.fullmatch(decoded)
        if match and match.group(1)==labels[token]:return dict(answer=match.group(1),tokens=index,prefix=decoded,token_id=token)
    return None

def bootstrap(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['cluster']].append(r)
    vals=np.array([[sum(r[k] for r in g) for k in ['first_correct','final_correct','first_tokens','full_tokens']]+[len(g)] for g in groups.values()],dtype=float)
    rng=np.random.default_rng(2026121407);totals=vals[rng.integers(0,len(vals),(5000,len(vals)))].sum(1)
    delta=(totals[:,0]-totals[:,1])/totals[:,4]
    saving=1-totals[:,2]/totals[:,3]
    return dict(clusters=len(groups),unit='MVP pair_group; otherwise source_group',draws=5000,accuracy_delta95=np.quantile(delta,[.025,.975]).tolist(),token_reduction_fraction95=np.quantile(saving,[.025,.975]).tolist())

def summary(rows,ci=True):
    n=len(rows)
    result=dict(n=n,final_correct=sum(r['final_correct'] for r in rows),first_correct=sum(r['first_correct'] for r in rows),harms=sum(r['final_correct'] and not r['first_correct'] for r in rows),gains=sum(not r['final_correct'] and r['first_correct'] for r in rows),answer_disagreements=sum(r['first_answer']!=r['final_answer'] for r in rows),early_exits=sum(r['early_exit'] for r in rows),fallbacks=sum(not r['early_exit'] for r in rows),full_tokens=sum(r['full_tokens'] for r in rows),first_tokens=sum(r['first_tokens'] for r in rows),full_invalid=sum(r['final_answer'] is None for r in rows),first_invalid=sum(r['first_answer'] is None for r in rows),full_truncated=sum(r['truncated'] for r in rows),first_reaches_cap=sum(r['truncated'] and not r['early_exit'] for r in rows),full_token_counts=dict(Counter(r['full_tokens'] for r in rows)),first_token_counts=dict(Counter(r['first_tokens'] for r in rows)))
    result.update(final_accuracy=result['final_correct']/n,first_accuracy=result['first_correct']/n,full_mean_tokens=result['full_tokens']/n,first_mean_tokens=result['first_tokens']/n,token_reduction_fraction=1-result['first_tokens']/result['full_tokens'])
    if ci:result['uncertainty']=bootstrap(rows)
    return result

def main():
    RAW.mkdir(parents=True,exist_ok=True)
    protocol=load(OUT/'protocol.json')
    tokenizer_path=Path('/tmp/tekai324_deer/models/Video-R1-7B-processor-compat')
    tok=AutoTokenizer.from_pretrained(str(tokenizer_path),local_files_only=True)
    # Contract checks use synthetic strings, never task labels or choice text.
    encode=lambda text:tok.encode(text,add_special_tokens=False)
    contract_cases=[(encode('A'),'AB','A'),(encode('  ')+encode('A'),'AB','A'),
                    (encode('<answer> ')+encode('A'),'AB','A'),
                    (encode('Reasoning A'),'AB',None),(encode('<think>A'),'AB',None),
                    (encode('\\boxed{A}'),'AB',None),(encode('C'),'AB',None),
                    (encode('  A'),'AB',None)]
    for ids,labels,answer in contract_cases:
        event=first_prefix(ids,labels,tok)
        assert (event['answer'] if event else None)==answer,(ids,event)
    manifests=['configs/review3_direct.json','configs/review3_nextqa.json','configs/review4_holmes_manifest.json','configs/review4_mvp_manifest.json']
    old=load(ROOT/manifests[0]);old_ids=set().union(*(set(v) for k,v in old['groups'].items() if 'development' not in k))
    specs=[(manifests[0],[ROOT/'results/review3/direct_tag_videor1_f32.jsonl'],old_ids,None,480,'old480'),(manifests[1],[ROOT/'results/review3/nextqa_direct_tag.jsonl'],None,None,180,'nextqa180'),(manifests[2],sorted(Path('/tmp/tekai324_deer/review4/holmes/runtime').glob('direct32__shard*.jsonl')),None,None,140,'holmes140'),(manifests[3],[Path('/tmp/tekai324_deer/review4/mvp/runtime/records.jsonl')],None,'direct',48,'mvp48')]
    allrows=[];inputs={};failures=[];excluded={}
    for manifest,paths,select,profile,expected,stage in specs:
        meta={r['id']:r for r in load(ROOT/manifest)['rows']}
        if select is None:select=set(meta)
        source=[(p,i,r) for p in paths for i,r in enumerate(read(p),1)]
        chosen=[x for x in source if x[2]['id'] in select and (profile is None or x[2]['profile']==profile)]
        assert len(chosen)==len({r['id'] for p,i,r in chosen})==expected,(stage,len(chosen))
        assert {r['id'] for p,i,r in chosen}==select
        excluded[stage]=len(source)-len(chosen)
        inputs[manifest]=sha(ROOT/manifest)
        inputs.update({str(p):sha(p) for p in paths})
        for path,line,r in chosen:
            m=meta[r['id']];labels=list(m['choices']);ids=r['token_ids']
            assert r.get('forced_prefix_tokens',0)==0
            assert len(ids)==r['full_tokens']
            assert r['gold']==m['answer']
            assert tok.decode(ids,skip_special_tokens=False)==r['text'],r['id']
            frozen=(regrade_mcq(r)['final_answer'] if stage in ['old480','nextqa180'] else semantic_answer(r['text'],labels))
            if frozen!=r['final_answer']:failures.append(dict(id=r['id'],kind='recorded_final_vs_frozen_parser',recorded=r['final_answer'],frozen=frozen))
            event=first_prefix(ids,labels,tok)
            a=event['answer'] if event else frozen
            row=dict(id=r['id'],dataset=r['dataset'],stage=stage,cluster=m.get('pair_group',m['source_group']),available_labels=labels,gold=m['answer'],final_answer=frozen,first_answer=a,final_correct=frozen==m['answer'],first_correct=a==m['answer'],full_tokens=len(ids),first_tokens=event['tokens'] if event else len(ids),early_exit=event is not None,prefix_event=event,truncated=r['truncated'],raw_path=str(path),raw_line=line,raw_file_sha256=inputs[str(path)],raw_record_sha256=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),raw_text_sha256=hashlib.sha256(r['text'].encode()).hexdigest())
            if row['truncated'] or frozen is None or a!=frozen:
                row['qualitative_text']=r['text'];row['token_ids']=ids
            allrows.append(row)
    assert len(allrows)==848 and not failures,failures
    for dataset in sorted({r['dataset'] for r in allrows}):
        subset=[r for r in allrows if r['dataset']==dataset]
        if dataset=='mvp_clevrer':assert len({r['cluster'] for r in subset})==24 and set(Counter(r['cluster'] for r in subset).values())=={2}
    rows_path=RAW/'predictions.jsonl';rows_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in allrows))
    result=dict(status='complete',audit_passed=not failures,scope=protocol['status'],protocol_sha256=sha(OUT/'protocol.json'),script_sha256=sha(__file__),input_sha256=inputs,tokenizer_path=str(tokenizer_path),tokenizer_files_sha256={str(p):sha(p) for p in tokenizer_path.iterdir() if p.is_file() and p.suffix=='.json'},n=848,excluded=excluded,by_dataset={d:summary([r for r in allrows if r['dataset']==d]) for d in sorted({r['dataset'] for r in allrows})},by_stage={s:summary([r for r in allrows if r['stage']==s]) for s in ['old480','nextqa180','holmes140','mvp48']},pooled_descriptive_only=summary(allrows,False),failures=failures,predictions_path=str(rows_path),predictions_sha256=sha(rows_path),no_actual_latency_measured=True,no_GPU_used=True,no_primary_scoring_changes=True)
    mvp=[r for r in allrows if r['stage']=='mvp48'];pairs=defaultdict(list)
    for r in mvp:pairs[r['cluster']].append(r)
    paired=[dict(pair_group=k,final_both_correct=all(r['final_correct'] for r in v),first_both_correct=all(r['first_correct'] for r in v),ids=[r['id'] for r in v]) for k,v in sorted(pairs.items())]
    result['mvp_pair_accuracy']=dict(pairs=24,final_both_correct=sum(p['final_both_correct'] for p in paired),first_both_correct=sum(p['first_both_correct'] for p in paired),harms=sum(p['final_both_correct'] and not p['first_both_correct'] for p in paired),gains=sum(not p['final_both_correct'] and p['first_both_correct'] for p in paired),details=paired)
    caps=[r for r in mvp if r['truncated']]
    result['mvp_cost_diagnostic']=dict(two_cap_tokens=sum(r['full_tokens'] for r in caps),all_full_tokens=sum(r['full_tokens'] for r in mvp),cap_token_share=sum(r['full_tokens'] for r in caps)/sum(r['full_tokens'] for r in mvp),all_first_tokens=sum(r['first_tokens'] for r in mvp),cap_first_answers_correct_and_unchanged=all(r['first_correct'] and r['first_answer']==r['final_answer'] for r in caps))
    result['synthetic_contract_cases']=len(contract_cases)
    # Prefix invariance under unavailable future tokens; controller returns before them.
    checks=0
    for row in allrows:
        if row['early_exit']:
            ids=read(row['raw_path'])[row['raw_line']-1]['token_ids'];j=row['first_tokens']
            assert first_prefix(ids[:j],row['available_labels'],tok)==row['prefix_event']
            assert first_prefix(ids[:j]+tok.encode(' irrelevant future reasoning <answer>invalid</answer>',add_special_tokens=False),row['available_labels'],tok)==row['prefix_event']
            checks+=2
    result['prefix_future_invariance_checks']=checks
    assert all(sha(p)==v for p,v in inputs.items()),'Input mutation during audit'
    write(OUT/'summary.json',result)
    write(OUT/'qualitative.json',[r for r in allrows if 'qualitative_text' in r])
    print(json.dumps({k:result[k] for k in ['status','audit_passed','by_stage','pooled_descriptive_only']},indent=2))
def semantic_sensitivity():
    """Separately amended visible-prefix sensitivity; retains strict output files."""
    import re
    strict=load(OUT/'summary.json');strict_sha=sha(OUT/'summary.json')
    protocol=OUT/'semantic_prefix_protocol.json'
    tok=AutoTokenizer.from_pretrained(strict['tokenizer_path'],local_files_only=True)
    source=read(strict['predictions_path']);cache={};rows=[]
    for r in source:
        path=r['raw_path']
        if path not in cache:cache[path]=read(path)
        raw=cache[path][r['raw_line']-1];ids=raw['token_ids'];labels=r['available_labels']
        rx=re.compile(r'^\s*(?:<answer>\s*)?(['+re.escape(''.join(labels))+r'])$')
        event=None;prefix=[]
        for j,token in enumerate(ids,1):
            prefix.append(token);visible=tok.decode(prefix,skip_special_tokens=False)
            match=rx.fullmatch(visible)
            if match:
                event=dict(answer=match.group(1),tokens=j,prefix=visible,token_id=token,token_text=tok.decode([token],skip_special_tokens=False),standalone_label_token=ids[j-1] in [tok.encode(x,add_special_tokens=False)[0] for x in labels]);break
        q=dict(r);q.update(first_answer=event['answer'] if event else r['final_answer'],first_tokens=event['tokens'] if event else len(ids),early_exit=event is not None,prefix_event=event,strict_first_answer=r['first_answer'],strict_first_tokens=r['first_tokens'])
        q['first_correct']=q['first_answer']==q['gold'];rows.append(q)
    output=dict(status='complete',scope=load(protocol)['status'],protocol_sha256=sha(protocol),script_sha256=sha(__file__),strict_summary_sha256=strict_sha,strict_source_snapshot='results/review4/direct_readout/strict_token_source.py',strict_source_snapshot_sha256=sha(OUT/'strict_token_source.py'),input_sha256=strict['input_sha256'],n=len(rows),by_dataset={d:summary([r for r in rows if r['dataset']==d]) for d in strict['by_dataset']},by_stage={s:summary([r for r in rows if r['stage']==s]) for s in strict['by_stage']},pooled_descriptive_only=summary(rows,False),merged_token_early_exits=sum(r['early_exit'] and not r['prefix_event']['standalone_label_token'] for r in rows),no_GPU_used=True,no_actual_latency_measured=True,no_primary_scoring_changes=True)
    mvp=[r for r in rows if r['stage']=='mvp48'];pairs=defaultdict(list)
    for r in mvp:pairs[r['cluster']].append(r)
    output['mvp_pair_accuracy']=dict(pairs=24,final_both_correct=sum(all(r['final_correct'] for r in v) for v in pairs.values()),first_both_correct=sum(all(r['first_correct'] for r in v) for v in pairs.values()))
    target=RAW/'semantic_prefix_predictions.jsonl';target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    output.update(predictions_path=str(target),predictions_sha256=sha(target),audit_passed=True)
    assert sha(OUT/'summary.json')==strict_sha
    assert all(sha(p)==v for p,v in strict['input_sha256'].items())
    write(OUT/'semantic_prefix_summary.json',output)
    print(json.dumps({k:output[k] for k in ['status','by_stage','pooled_descriptive_only']},indent=2))

if __name__=='__main__':
    semantic_sensitivity() if '--semantic-only' in sys.argv else main()
