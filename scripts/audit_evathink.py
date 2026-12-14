"""Check every released-baseline trace against the frozen inputs and decoded IDs."""
import hashlib
import json
from pathlib import Path

from common import ROOT, atomic_json, regrade_mcq


def audit():
    from transformers import AutoProcessor
    protocol=ROOT/'configs/evathink_validation.json'
    cfg=json.loads(protocol.read_text())
    tokenizer=AutoProcessor.from_pretrained(cfg['model_path'],local_files_only=True).tokenizer
    expected={r['id']:r for r in cfg['rows']}
    counts={};changed={};total=0
    for dataset in cfg['gpu_assignments']:
        source=ROOT/'results/evathink'/f'{dataset}.jsonl'
        raw=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        ids={r['id'] for r in cfg['rows'] if r['dataset']==dataset}
        assert len(raw)==len(ids) and {r['id'] for r in raw}==ids
        assert len({r['source_group'] for r in raw})==len(raw)
        changes=[]
        for record in raw:
            row=expected[record['id']]
            assert record['gold']==row['answer'] and record['source_group']==row['source_group']
            assert record['model_revision']==cfg['revision'] and record['model_input_gold_redacted']
            assert record['frames']==32 and record['frame_shape'][0]==32
            _,height,width,channels=record['frame_shape']
            assert height%32==width%32==0 and height*width<=cfg['max_pixels'] and channels==3
            assert record['temporal_prompt_verified']
            assert len(record['timestamps'])==32 and all(b>=a for a,b in zip(record['timestamps'],record['timestamps'][1:]))
            assert record['full_tokens']==len(record['token_ids'])<=2048
            assert tokenizer.decode(record['token_ids'],skip_special_tokens=True)==record['text']
            graded=regrade_mcq(record)
            assert graded['final_answer'] is None or graded['final_answer'] in row['choices']
            if graded['final_answer']!=record['final_answer']:
                changes.append(record['id'])
        counts[dataset]=len(raw);changed[dataset]=changes;total+=len(raw)
    assert total==480
    report={'passed':True,'n':total,'datasets':counts,'token_ids_decode_verified':True,'temporal_prompts_verified':True,
            'source_and_gold_alignment_verified':True,'model_input_gold_redacted':True,
            'strict_vs_shared_semantic_extraction_changes':changed,'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
            'limits':'Same selected frames and pixel caps, architecture-specific factor32 patches and vocabulary. Actual timing excludes cache load/manual resize and is not compared with the custom Qwen2 backend. Training-set contamination is not ruled out.'}
    atomic_json(ROOT/'results/evathink/audit.json',report)
    return report


if __name__=='__main__':
    print(json.dumps(audit()))
