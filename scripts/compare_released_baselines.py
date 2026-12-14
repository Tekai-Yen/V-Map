"""Separate cross-architecture descriptive comparison, no compute-equivalence claim."""
import csv
import json

from analyze_transfer_mechanisms import compare
from common import ROOT, atomic_json, read_jsonl, regrade_mcq
from run_external import load_profile


def build():
    core_path=ROOT/'results/external/summary.json'
    eva_path=ROOT/'results/evathink/summary.json'
    if not core_path.exists() or not eva_path.exists():return
    core=json.loads(core_path.read_text());eva=json.loads(eva_path.read_text())
    rows=[]
    definitions=[('videor1_f32','full','Video-R1 full'),('videor1_f32','selected','Video-R1 + margin'),
                 ('auto_f32','auto','VideoAuto-R1 gate .97'),('auto_f32','selected','VideoAuto-R1 + selected'),
                 ('base_default_f32','full','Qwen base ordinary prompt'),('base_cot_f32','full','Qwen base CoT')]
    for profile,method,label in definitions:
        for cell in core['table']:
            if cell['profile']==profile and cell['policy']['name']==method:
                rows.append({'dataset':cell['dataset'],'label':label,'n':cell['n'],'accuracy':cell['accuracy'],
                             'output_tokens':cell['mean_decode_tokens'],'probe_input_tokens':cell['mean_probe_input_tokens'],
                             'visual_tokens':cell['mean_video_input_tokens'],'architecture':'Qwen2.5-VL-7B','method':method})
    paired=[]
    cfg=json.loads((ROOT/'configs/external_validation.json').read_text())
    for cell in eva['table']:
        if not cell['complete']:continue
        dataset=cell['dataset']
        rows.append({'dataset':dataset,'label':'EVAThink native adaptive','n':cell['n'],'accuracy':cell['accuracy'],
                     'output_tokens':cell['mean_output_tokens'],'probe_input_tokens':0.,'visual_tokens':cell['mean_visual_tokens'],
                     'architecture':'Qwen3-VL-8B','method':'native_adaptive'})
        source=ROOT/'results/evathink'/f'{dataset}.jsonl'
        native=[dict(regrade_mcq(json.loads(line)),checkpoints=[],main_decode_seconds=0.) for line in source.read_text().splitlines() if line.strip()]
        for profile in ['videor1_f32','auto_f32']:
            reference=load_profile(profile)+read_jsonl(ROOT/f'results/round2/{profile}__holdout.jsonl')
            reference=[r for r in reference if r['dataset']==dataset]
            if len(reference)!=cell['n']:continue
            result=compare(native,reference,{'name':'native_full','mode':'full','gate':'none'},cfg['policies'][profile])
            result.update(candidate='EVAThink native adaptive / Qwen3-VL-8B',reference=profile+' selected / Qwen2.5-VL-7B',dataset=dataset,
                          interpretation='Exploratory paired accuracy comparison across released model/prompt/architecture pipelines. Different patch sizes, vocabularies and backends; no equal-FLOP or latency superiority inference. Multiple comparisons are descriptive, unadjusted.')
            paired.append(result)
    output={'table':rows,'paired_accuracy_comparisons':paired,'eva_complete':eva['complete'],
            'scope':'Same sources and 32 sampled timestamps, common pixel caps, model-native prompts. Qwen3 factor32 vs Qwen2 factor28, different vocabulary/backends. Tokens are not equivalent compute and cross-backend wall times are not compared.'}
    atomic_json(ROOT/'results/evathink/comparison.json',output)
    with (ROOT/'results/evathink/comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else [])
        writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    colors=['#8797a4','#147d78','#c29643','#377dba','#8f6aa6','#b7867a','#191f29']
    labels=[d[2] for d in definitions]+['EVAThink native adaptive']
    for ax,dataset in zip(axes,['mmvu','tempcompass','videomme']):
        for row in rows:
            if row['dataset']!=dataset:continue
            ix=labels.index(row['label'])
            ax.scatter(row['output_tokens'],100*row['accuracy'],color=colors[ix],marker='*' if ix==6 else 'o',s=130 if ix==6 else 60,label=row['label'])
        ax.set(title=dataset+(' (180-video subset)' if dataset=='videomme' else ''),xlabel='Model-native output tokens incl. probes',ylabel='Accuracy (%)')
        ax.grid(alpha=.15)
    entries={}
    for ax in axes:
        handles,legend=ax.get_legend_handles_labels()
        entries.update(zip(legend,handles))
    fig.legend(list(entries.values()),list(entries),loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('Released adaptive baseline comparison — distinct architectures and prompts')
    fig.text(.02,.105,'Same sources / 32 timestamps / pixel caps; model-specific patches and vocabularies. This is not an equal-FLOP or backend-matched latency comparison.',fontsize=8)
    fig.tight_layout(rect=[0,.14,1,.95])
    fig.savefig(ROOT/'results/evathink/comparison.png',dpi=170)
    fig.savefig(ROOT/'results/evathink/comparison.pdf')
    plt.close(fig)
    return output


if __name__=='__main__':
    build()
