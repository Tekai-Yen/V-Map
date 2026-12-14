"""Descriptive grid-sensitivity illustration, no target-dependent method selection."""
import json
from pathlib import Path

from common import ROOT


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=json.loads((ROOT/'results/external/summary.json').read_text())
    coarse=json.loads((ROOT/'configs/external_score_family_controls.json').read_text())['families']
    fine=json.loads((ROOT/'configs/external_grid_sensitivity.json').read_text())['families']
    lookup={(r['dataset'],r['policy']['name']):r for r in summary['table'] if r['profile']=='videor1_f32'}
    rules=[('Margin .75','devsafe_margin',coarse['margin'],'#147d78','-'),
           ('Normalized .90','devsafe_normalized',coarse['normalized'],'#467ab0','-'),
           ('Raw .80','devsafe_raw',coarse['raw'],'#939da6','-'),
           ('Fine-grid margin .66','fine_devsafe_margin',fine['margin'],'#ba684f','--'),
           ('Fine-grid normalized .82','fine_devsafe_normalized',fine['normalized'],'#aa8b43','--')]
    datasets=['mmvu','tempcompass','videomme']
    if not all((dataset,name) in lookup for dataset in datasets for _,name,_,_,_ in rules):
        return
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for label,name,selected,color,style in rules:
        dev=selected['development_metrics']
        values=[dev]+[lookup[d,name] for d in datasets]
        axes[0].plot(range(4),[100*r['harms_vs_full']/r['n'] for r in values],style,marker='o',color=color,label=label)
        axes[1].plot(range(4),[r['mean_decode_tokens'] for r in values],style,marker='o',color=color,label=label)
    for ax in axes:
        ax.set_xticks(range(4),['MMVU dev\n66 questions','MMVU\n180 sources','TempCompass\n120 sources','Video-MME\n180 sources'])
        ax.axvspan(2.65,3.35,color='#eef5f8',zorder=-5)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Introduced errors vs full (% of all questions)')
    axes[1].set_ylabel('Output tokens incl. every probe readout')
    axes[0].legend(fontsize=8,loc='upper left')
    fig.suptitle('Zero observed development harms do not guarantee harmless transfer',fontsize=13)
    fig.text(.02,.01,'Coarse/fine family controls use original dev only. Their old-300 analysis is post-hoc; Video-MME supplements were frozen before complete target aggregates.',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.95])
    fig.savefig(ROOT/'results/external/calibration_transfer.png',dpi=180)
    fig.savefig(ROOT/'results/external/calibration_transfer.pdf')
    plt.close(fig)


if __name__=='__main__':
    plot()
