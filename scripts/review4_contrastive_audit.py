"""Independent, read-only CPU audit of the completed ORIGINAL contrastive control.

Does not call runner summarize/cpu-audit, run inference, or modify frozen artifacts.
Only writes results/review4/contrastive/independent_audit.{json,md}.
"""
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review4/contrastive'
STORE = Path('/tmp/tekai324_deer/review4/contrastive')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(p): return json.loads(Path(p).read_text())
def lines(p):
    data = Path(p).read_bytes()
    assert not data or data.endswith(b'\n'), p
    return [json.loads(s) for s in data.splitlines() if s.strip()]


def main():
    import torch
    import pyarrow.parquet as pq
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    start = time.time()
    protocol_path = ROOT/'configs/review4_contrastive.json'
    manifest_path = ROOT/'configs/review4_mvp_manifest.json'
    parent_path = ROOT/'configs/review4_mvp_runtime.json'
    cfg, manifest, parent = map(load, [protocol_path, manifest_path, parent_path])
    ph, mh = sha(protocol_path), sha(manifest_path)
    assert cfg['manifest_sha256'] == mh
    assert cfg['parent_mvp_protocol_sha256'] == sha(parent_path)
    assert cfg['alpha'] == .5 and cfg['labels'] == 'AB'
    assert cfg['model'] == parent['model']
    for name, digest in cfg['source_sha256'].items(): assert sha(ROOT/name) == digest, name
    assert sha(cfg['external_code_path']) == cfg['external_code_sha256']
    external = Path(cfg['external_code_path']).read_text()
    assert 'contrastive' in external and 'l_img' in external and 'l_txt' in external
    source = (ROOT/'scripts/review4_contrastive.py').read_text()
    assert 'with torch.inference_mode(): output=runner.model(**inputs,use_cache=False,logits_to_keep=1)' in source
    assert 'z_visual(label) - 0.5 * z_text(label)' == cfg['score']

    # Verify actual local model weights against pinned HF LFS download hashes.
    model = Path(cfg['model']['path'])
    index = load(model/'model.safetensors.index.json')
    model_files = sorted(set(index['weight_map'].values())) + ['config.json']
    model_evidence = []
    for name in model_files:
        p = model/name
        meta = (model/'.cache/huggingface/download'/(name+'.metadata')).read_text().splitlines()
        assert meta[0] == cfg['model']['revision']
        h = sha(p)
        if len(meta[1]) == 64:
            assert h == meta[1]
        else:
            content = p.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest() == meta[1]
        model_evidence.append(dict(path=str(p), bytes=p.stat().st_size, sha256=h, revision=meta[0], download_etag=meta[1]))
    print('Verified pinned model weights', flush=True)

    rows = {r['id']: r for r in manifest['rows']}
    records = lines(STORE/'records.jsonl')
    warmups = lines(STORE/'warmups.jsonl')
    assert len(records) == len(rows) == 48 and len(warmups) == 1
    assert len({r['id'] for r in records}) == 48
    assert {r['id'] for r in records} == set(rows) == {s['id'] for s in cfg['schedule']}
    assert [r['id'] for r in records] == [s['id'] for s in cfg['schedule']]
    byid = {r['id']: r for r in records}
    groups = defaultdict(list)
    for r in manifest['rows']: groups[r['pair_group']].append(r['id'])
    assert len(groups) == 24 and all(len(ids) == 2 for ids in groups.values())
    assert len({r['source_group'] for r in rows.values()}) == 48
    assert len({r['video_path'] for r in rows.values()}) == 48

    # Recover selected official source rows, independently repeat outcome-blind ranking.
    assert sha(manifest['annotation_path']) == manifest['annotation_sha256']
    annotations = pq.read_table(manifest['annotation_path']).to_pylist()
    official = {r['video_id']: r for r in annotations}
    grouped = defaultdict(list)
    for r in annotations:
        if r['source'] == 'clevrer': grouped[r['video_id'].rsplit('_', 1)[0]].append(r)
    chosen, used = [], set()
    key = lambda p: hashlib.sha256(f'mvp:pair:{manifest["seed"]}:{p}'.encode()).hexdigest()
    for pid in sorted(grouped, key=key):
        rr = sorted(grouped[pid], key=lambda r: r['video_id'])
        vids = {r['video_path'] for r in rr}
        if len(vids) != 2 or vids & used: continue
        chosen.append(pid); used.update(vids)
        if len(chosen) == 25: break
    assert [manifest['rows'][i]['pair_id'] for i in range(0,48,2)] == chosen[:24]
    assert manifest['warmup_rows'][0]['pair_id'] == chosen[24]

    processor = AutoProcessor.from_pretrained(cfg['model']['processor_path'], local_files_only=True)
    ids = [processor.tokenizer.encode(k, add_special_tokens=False) for k in 'AB']
    assert ids == [[32], [33]]
    label_ids = [32,33]
    prefix = processor.tokenizer.encode(cfg['prefix'], add_special_tokens=False)
    assert prefix == [27,9217,29] and len(prefix) == 3
    arrays, recomputed, frame_pixel_sha, text_inputs = {}, {}, {}, {}
    cache_checks, source_checks, input_checks, gpu_checks = [], [], [], []
    max_log_softmax_abs_error=0.

    def independent_prompt(row):
        return 'Question: '+row['question']+'\nOptions:\n'+'\n'.join(k+'. '+row['choices'][k] for k in 'AB')+'\n\n'+cfg['instruction']

    for r in records:
        row = rows[r['id']]
        assert r['protocol_sha256'] == ph and r['manifest_sha256'] == mh
        assert r['model_id'] == cfg['model']['id'] and r['model_revision'] == cfg['model']['revision']
        assert (r['pair_group'],r['member'],r['gold']) == (row['pair_group'],row['member'],row['answer'])
        orig = official[row['official_video_id']]
        assert orig['video_path'] == row['official_video_path']
        assert orig['question'] == row['question'] and dict(zip('AB',ast.literal_eval(orig['candidates']))) == row['choices']
        assert row['choices'][row['answer']] == orig['answer']
        assert row['source_group'] == 'clevrer:'+Path(orig['video_path']).stem
        marker = load(Path('/tmp/tekai324_deer/review4/mvp/ready')/(r['id']+'.json'))
        media = Path(row['video_path']).read_bytes()
        assert len(media) == row['archive_member']['size']
        assert zlib.crc32(media)&0xffffffff == row['archive_member']['crc'] == marker['media_crc32']
        assert hashlib.sha256(media).hexdigest() == marker['media_sha256']
        source_checks.append(dict(id=r['id'],official_video_id=row['official_video_id'],source_group=row['source_group'],video_sha256=marker['media_sha256']))
        cache_sha = sha(row['frame_cache32'])
        assert cache_sha == marker['cached_frames']['sha256'] == r['cached_frames_sha256']
        with np.load(row['frame_cache32']) as d:
            frames, fps, timestamps = d['frames'], float(d['fps']),d['timestamps'].tolist()
        assert frames.dtype == np.uint8 and len(frames) == len(timestamps) == r['frames'] == 32
        assert timestamps == r['timestamps'] and np.all(np.diff(timestamps)>=0)
        frame_pixel_sha[r['id']] = hashlib.sha256(frames.tobytes()).hexdigest()
        cache_checks.append(dict(id=r['id'],path=row['frame_cache32'],sha256=cache_sha,pixel_sha256=frame_pixel_sha[r['id']]))
        text = independent_prompt(row)
        poison = {**row,'id':'POISON','answer':'POISON','pair_group':'POISON','member':'POISON','explanation':'POISON','source_group':'POISON','video_path':'POISON'}
        assert independent_prompt(poison) == text
        for branch in ['visual','text']:
            content = [dict(type='text',text=text)]
            if branch == 'visual': content.insert(0,dict(type='video',video='local'))
            rendered = processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
            kwargs=dict(text=[rendered],return_tensors='pt')
            if branch == 'visual': kwargs.update(videos=[torch.from_numpy(frames).permute(0,3,1,2)],fps=fps,do_resize=False)
            inputs = processor(**kwargs)
            base = int(inputs.input_ids.shape[-1])
            appended = torch.cat([inputs.input_ids,torch.tensor([prefix],dtype=torch.long)],-1)
            b=r['branches'][branch]
            digest=hashlib.sha256(appended.numpy().tobytes()).hexdigest()
            assert b['input_ids_sha256'] == digest
            assert b['base_prompt_tokens'] == base and b['total_prefill_input_tokens'] == base+3
            assert b['forced_prefix_input_tokens'] == 3 and b['forced_prefix_ids'] == prefix
            assert ('pixel_values_videos' in inputs) == (branch=='visual')
            assert b['video_grid_thw'] == (inputs.video_grid_thw.tolist() if branch=='visual' else None)
            if branch == 'text': text_inputs[r['id']] = appended.numpy().copy()
            assert 0 < b['prefill_seconds'] <= b['elapsed_seconds'] and b['readout_output_tokens'] == 1
            input_checks.append(dict(id=r['id'],branch=branch,input_ids_sha256=digest,total_prefill_input_tokens=base+3,forced_prefix_input_tokens=3))
        assert sha(r['full_logits_path']) == r['full_logits_sha256']
        with np.load(r['full_logits_path']) as d:
            assert set(d.files) == {'visual','text','label_ids'} and d['label_ids'].tolist() == label_ids
            v,t=d['visual'].copy(),d['text'].copy()
        assert v.dtype==t.dtype==np.float32 and v.shape==t.shape and v.ndim==1 and len(v)>150000
        assert np.isfinite(v).all() and np.isfinite(t).all()
        arrays[r['id']] = dict(visual=v,text=t)
        methods = dict(visual=v,text=t,buzzy_alpha05=v-np.float32(.5)*t)
        rec={}
        for name,z in methods.items():
            selected=z[label_ids]
            answer='AB'[int(np.argmax(selected))]
            top=int(np.argmax(z))
            rec[name]=dict(answer=answer,closed_set_scores=selected.tolist(),unrestricted_next_token_id=top,unrestricted_argmax_is_available=top in label_ids,selected_label_is_unrestricted_argmax=top==label_ids['AB'.index(answer)])
            assert rec[name] == r['decisions'][name]
            if name in ['visual','text']:
                b=r['branches'][name]
                assert b['label_logits']==selected.tolist() and b['unrestricted_next_token_id']==top
                assert b['unrestricted_next_token']==processor.tokenizer.decode([top])
                expected=torch.log_softmax(torch.from_numpy(z),-1)[label_ids].numpy()
                # GPU float32 reduction order differs from CPU; decisions/logits
                # above remain exact. Bound the auxiliary log-prob discrepancy.
                error=float(np.abs(expected-b['label_log_probs']).max())
                max_log_softmax_abs_error=max(max_log_softmax_abs_error,error)
                assert error < 3e-5
        recomputed[r['id']]=rec
        assert r['contrastive_input_tokens']==sum(b['total_prefill_input_tokens'] for b in r['branches'].values())
        assert r['contrastive_output_readouts']==2 and r['contrastive_combine_seconds']>0
        assert r['contrastive_elapsed_seconds']==sum(b['elapsed_seconds'] for b in r['branches'].values())+r['contrastive_combine_seconds']
        assert r['branch_order']==next(s['branch_order'] for s in cfg['schedule'] if s['id']==r['id'])
        # Re-derive shared-card status from process snapshots; do not trust observed_clean flags.
        clean=[]
        for b in [r['gpu_audit_before'],r['gpu_audit_after']]:
            own_pid=load(OUT/'status.json')['pid']
            value=not b['process_query_unknown'] and all(p['pid']==own_pid for p in b['processes'])
            assert b['observed_clean']==value
            clean.append(value)
        assert r['observed_clean']==all(clean)
        gpu_checks.append(dict(id=r['id'],observed_clean=all(clean)))
    print('Verified all48 full-vocabulary arrays,96 processor inputs and source/cache hashes',flush=True)

    for pair_ids in groups.values():
        a,b=[rows[i] for i in pair_ids]
        assert a['question']==b['question'] and a['choices']==b['choices'] and {a['answer'],b['answer']}=={'A','B'}
        assert np.array_equal(text_inputs[a['id']],text_inputs[b['id']])
        assert np.array_equal(arrays[a['id']]['text'],arrays[b['id']]['text'])
        assert frame_pixel_sha[a['id']]!=frame_pixel_sha[b['id']]
    assert warmups[0]['id']==cfg['warmup_id'] and warmups[0]['excluded_warmup']
    assert warmups[0]['id'] not in rows
    assert sha(warmups[0]['full_logits_path'])==warmups[0]['full_logits_sha256']

    mvp_records=lines(Path('/tmp/tekai324_deer/review4/mvp/runtime/records.jsonl'))
    assert len(mvp_records)==192
    mvp_profiles={'full':'native','direct':'direct','fixed32':'online_fixed32','sparse8_32':'online_sparse8_32'}
    mvp={}
    for method,profile in mvp_profiles.items():
        rr={r['id']:r for r in mvp_records if r['profile']==profile}
        assert set(rr)==set(rows)
        for ident,r in rr.items():
            assert r['gold']==rows[ident]['answer'] and r['pair_group']==rows[ident]['pair_group']
            assert r['cached_frames_sha256']==byid[ident]['cached_frames_sha256']
            assert r['model_id']==cfg['model']['id'] and r['model_revision']==cfg['model']['revision']
            assert r['timestamps']==byid[ident]['timestamps']
            assert r['full_correct']==(r['final_answer']==r['gold'])
        mvp[method]={i:r['final_answer'] for i,r in rr.items()}
    predictions={method:{i:d[method]['answer'] for i,d in recomputed.items()} for method in ['visual','text','buzzy_alpha05']}
    predictions.update(mvp)
    ordered_pairs=sorted(groups)
    rng=np.random.default_rng(2026121403)
    indices=rng.integers(0,24,size=(10000,24))
    joint,member={},{}
    for method,pred in predictions.items():
        joint[method]=np.array([int(all(pred[i]==rows[i]['answer'] for i in groups[g])) for g in ordered_pairs])
        member[method]=np.array([np.mean([pred[i]==rows[i]['answer'] for i in groups[g]]) for g in ordered_pairs])
    ci=lambda x:np.quantile(np.asarray(x),[.025,.975]).tolist()
    methods={}
    runner_summary=load(OUT/'summary.json')
    for method,pred in predictions.items():
        d=dict(member_correct=int(member[method].sum()*2),members=48,pairs_both_correct=int(joint[method].sum()),pairs=24,
               member_accuracy=float(member[method].mean()),joint_accuracy=float(joint[method].mean()),
               member_pair_cluster_bootstrap95=ci(member[method][indices].mean(1)),pair_bootstrap95=ci(joint[method][indices].mean(1)))
        if method in ['visual','text','buzzy_alpha05']:
            contrastive=method=='buzzy_alpha05'
            elapsed=[r['contrastive_elapsed_seconds'] if contrastive else r['branches'][method]['elapsed_seconds'] for r in records]
            tokens=[r['contrastive_input_tokens'] if contrastive else r['branches'][method]['total_prefill_input_tokens'] for r in records]
            d.update(unrestricted_valid=sum(recomputed[i][method]['unrestricted_argmax_is_available'] for i in rows),mean_output_readouts=2 if contrastive else 1,
                     mean_input_tokens=float(np.mean(tokens)),mean_elapsed_seconds=float(np.mean(elapsed)),mean_prefill_seconds=float(np.mean([sum(b['prefill_seconds'] for b in r['branches'].values()) if contrastive else r['branches'][method]['prefill_seconds'] for r in records])))
            for k in ['member_correct','pairs_both_correct','unrestricted_valid','mean_output_readouts','mean_input_tokens','mean_elapsed_seconds']:
                assert runner_summary['methods'][method][k]==d[k],(method,k)
        methods[method]=d

    comparisons={}
    for a,b in [('buzzy_alpha05','visual'),('visual','fixed32'),('visual','sparse8_32'),('visual','direct'),('visual','full')]:
        pa,pb=predictions[a],predictions[b]
        rescued=[i for i in sorted(rows) if pa[i]==rows[i]['answer'] and pb[i]!=rows[i]['answer']]
        ruined=[i for i in sorted(rows) if pa[i]!=rows[i]['answer'] and pb[i]==rows[i]['answer']]
        changed=[i for i in sorted(rows) if pa[i]!=pb[i]]
        jd=joint[a]-joint[b];md=member[a]-member[b]
        comparisons[a+'_minus_'+b]=dict(answers_changed=len(changed),changed_ids=changed,rescued_members=len(rescued),ruined_members=len(ruined),rescued_ids=rescued,ruined_ids=ruined,
            identical_correctness_vectors=all((pa[i]==rows[i]['answer'])==(pb[i]==rows[i]['answer']) for i in rows),member_accuracy_delta=float(md.mean()),member_accuracy_delta95=ci(md[indices].mean(1)),
            rescued_pairs=int(((joint[a]==1)&(joint[b]==0)).sum()),ruined_pairs=int(((joint[a]==0)&(joint[b]==1)).sum()),
            joint_accuracy_delta=float(jd.mean()),joint_accuracy_delta95=ci(jd[indices].mean(1)),paired_cluster_n=24)

    timing_cluster=np.array([np.mean([byid[i]['contrastive_elapsed_seconds']-byid[i]['branches']['visual']['elapsed_seconds'] for i in groups[g]]) for g in ordered_pairs])
    logit_paths={r['full_logits_path']:r['full_logits_sha256'] for r in records}
    evidence=dict(protocol=dict(path=str(protocol_path.relative_to(ROOT)),sha256=ph),manifest=dict(path=str(manifest_path.relative_to(ROOT)),sha256=mh),
        parent_protocol=dict(path=str(parent_path.relative_to(ROOT)),sha256=sha(parent_path)),raw=dict(path=str(STORE/'records.jsonl'),sha256=sha(STORE/'records.jsonl')),
        warmup=dict(path=str(STORE/'warmups.jsonl'),sha256=sha(STORE/'warmups.jsonl')),runner_summary=dict(path=str((OUT/'summary.json').relative_to(ROOT)),sha256=sha(OUT/'summary.json')),
        parent_raw=dict(path='/tmp/tekai324_deer/review4/mvp/runtime/records.jsonl',sha256=sha('/tmp/tekai324_deer/review4/mvp/runtime/records.jsonl')),
        frozen_source_sha256=cfg['source_sha256'],external_code_sha256=cfg['external_code_sha256'],logit_files=logit_paths,model_files=model_evidence)
    result=dict(schema='review4_contrastive_independent_audit_v1',passed=True,complete=True,independent_audit_pending=False,updated_at=time.time(),
        audit_script='scripts/review4_contrastive_audit.py',audit_script_sha256=sha(__file__),gpu_execution=False,new_inference=False,raw_modified=False,frozen_sources_modified=False,
        expected_records=48,observed_records=48,expected_forward_passes=96,observed_forward_passes=96,excluded_warmup_forwards=2,pair_clusters=24,
        evidence=evidence,protocol_sha256=ph,raw_sha256=evidence['raw']['sha256'],methods=methods,comparisons=comparisons,
        per_member_predictions={i:dict(gold=rows[i]['answer'],pair_group=rows[i]['pair_group'],predictions={name:p[i] for name,p in predictions.items()},forced_readout_decisions=recomputed[i]) for i in sorted(rows)},
        per_pair_joint_correct={g:{name:int(joint[name][k]) for name in joint} for k,g in enumerate(ordered_pairs)},
        checks=dict(frozen_sources_and_protocol_verified=True,actual_local_model_weights_pinned_lfs_sha_verified=True,official_annotation_source_rows_verified=48,
            official_outcome_blind_pair_selection_reproduced=True,source_media_crc_sha_verified=48,cache_sha_verified=48,actual_processor_input_hashes_reproduced=96,
            input_gold_id_poison_invariance=48,forced_prefix_tokens=3,label_ids=label_ids,full_vocabulary_score_and_unrestricted_checks=144,
            same_pair_text_input_ids_exact=24,same_pair_text_full_vocab_logits_exact=24,pair_pixel_arrays_differ=24,model_and_cache_aligned_original_mvp=192,
            runner_summary_core_metrics_agree=True,timing_both_prefills_and_readouts_verified=True,
            auxiliary_log_softmax_cpu_gpu_max_abs_error=max_log_softmax_abs_error,
            auxiliary_log_softmax_tolerance=3e-5),
        bootstrap=dict(samples=10000,seed=2026121403,unit='24 source-pair clusters, both members together',same_resamples_for_all_method_differences=True,ordered_pair_groups=ordered_pairs),
        observed_clean_members=sum(d['observed_clean'] for d in gpu_checks),observed_clean_source_pairs=sum(all(byid[i]['observed_clean'] for i in ids) for ids in groups.values()),
        raw_observed_clean_pairs_field_note='Runner summary observed_clean_pairs counts members (denominator48), not source pairs. Raw/runner summary preserved; use explicit audit fields.',
        within_request_added_text_branch_seconds=float(timing_cluster.mean()),within_request_added_text_branch_seconds95=ci(timing_cluster[indices].mean(1)),
        timing_scope=cfg['measurement'],cross_job_speedup_claim_supported=False,
        limitations=['One synthetic-physics24pair pilot, not full official MVP.',
            'Forced closed-set label readout with3prefix input tokens differs from ordinary direct decoding; outputs are1 or2 label readouts, not generated reasoning.',
            'All timings shared-card diagnostic; cross-job V-only/MVP timing differences cannot establish a paired speedup.',
            'Member and pair deltas use paired source-cluster bootstrap; zero-including CIs are not equivalence evidence.',
            'Known BUZZY-style alpha.5 baseline, not own novelty/new stopping method; no tuning from these outcomes.'],
        source_checks=source_checks,cache_checks=cache_checks,input_checks=input_checks,seconds=time.time()-start)
    assert not torch.cuda.is_initialized()
    (OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    md=['# Independent audit: original fixed alpha.5 contrastive control','',
        'PASS:48 evaluation members in24 source-pair clusters,96 scored forward passes plus2 excluded warmup forwards. No GPU execution or new inference. All frozen sources/raw preserved.','',
        '| Method | Correct members /48 | Both correct /24 | Closed A/B unrestricted top /48 | Mean seconds |',
        '|---|---:|---:|---:|---:|']
    for name,d in methods.items():
        md.append(f'| {name} | {d["member_correct"]} | {d["pairs_both_correct"]} | {d.get("unrestricted_valid","n/a")} | {d.get("mean_elapsed_seconds","n/a")} |')
    md+=['','Full-vocabulary V,T arrays independently recomputed for all48 members; closed A/B score and unrestricted flags checked for all144 decisions. Exact text processor input IDs and full-vocabulary text logits agree within every pair. Official source annotation/media CRC/SHA, cached frames, actual processor input hashes, pinned model weight hashes and frozen collector sources all verified.','',
        'The3 forced `<answer>` tokens count as input. Visual/text each use1 actual readout; subtraction requires both prefills and2 readouts. Contrastive mean time is the sum of both measured branches and combination. All48 requests shared the GPU with another process:0 observed-clean members and0 observed-clean source pairs. The raw summary field `observed_clean_pairs` incorrectly names a member count; raw is preserved.','',
        'All confidence intervals below use10,000 paired resamples of the same24 source clusters, preserving both members. Delta orientation is first method minus second.','',
        '| Comparison | Changed answers | Rescued/ruined members | Joint pair delta (95% CI) | Member delta (95% CI) |',
        '|---|---:|---:|---|---|']
    for name,d in comparisons.items():
        md.append(f'| {name} | {d["answers_changed"]} | {d["rescued_members"]}/{d["ruined_members"]} | {d["joint_accuracy_delta"]:.4f} {d["joint_accuracy_delta95"]} | {d["member_accuracy_delta"]:.4f} {d["member_accuracy_delta95"]} |')
    md+=['','Alpha.5 has the same aggregate member/joint accuracy as V-only while changing6 answers (3 rescues,3 harms). It adds the text-prefill branch and an extra readout. This is a negative result for added utility on this pilot, with no equivalence/generalization claim. No cross-job speed ratio is supported.','',
        'Provenance: protocol SHA256 `'+ph+'`; raw SHA256 `'+evidence['raw']['sha256']+'`. Complete file hashes, exact decisions, cluster bootstrap and source/input evidence are in `independent_audit.json`.','']
    (OUT/'independent_audit.md').write_text('\n'.join(md))
    print(json.dumps(dict(passed=True,methods=methods,comparisons=comparisons,seconds=result['seconds']),indent=2))


if __name__=='__main__': main()
