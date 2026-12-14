"""A1 landscape research draft; final native timing appears only after completion."""
import json
import textwrap

import numpy as np

from common import ROOT, atomic_json, read_jsonl

OUT = ROOT / "results/round2"


def build():
    native_path = OUT / "native_adaptivity_analysis.json"
    if not native_path.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    native = json.loads(native_path.read_text())
    pooled_path=ROOT/'results/external/native_all480.json'
    pooled=pooled_path.exists()
    if pooled:
        native=json.loads(pooled_path.read_text())
    external_path=ROOT/'results/external/summary.json'
    external=json.loads(external_path.read_text()) if external_path.exists() else {}
    transfer_names=['videor1_f32','auto_f32','base_cot_f32']
    transfer_complete=all(external.get('progress',{}).get(name,{}).get('datasets',{}).get('videomme',{}).get('complete',False) for name in transfer_names)
    eva_path=ROOT/'results/evathink/summary.json'
    eva=json.loads(eva_path.read_text()) if eva_path.exists() else {}
    eva_target=next((r for r in eva.get('table',[]) if r['dataset']=='videomme' and r['complete']),None)
    methods = {r["policy"]["name"]: r for r in native["table"]}
    probability = json.loads((OUT / "probability_components_analysis.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    fig = plt.figure(figsize=(33.11,23.39),facecolor="#edf2f7")
    navy, teal, ink = "#15344c", "#147d78", "#25384a"
    fig.patches.append(FancyBboxPatch((.015,.875),.97,.11,boxstyle="round,pad=.006",transform=fig.transFigure,facecolor=navy,edgecolor="none"))
    fig.text(.035,.945,"Calibrating Confidence for Early Stopping in Video Reasoning",fontsize=48,color="white",weight="bold")
    subtitle=("No additional model training  |  Three released 7B checkpoints  |  480 original-source evaluation videos" if transfer_complete else
              "No additional model training  |  Two released 7B checkpoints  |  300 original-source evaluation videos")
    if eva_target:
        subtitle='No new weight updates  |  Three 7B checkpoints + EVAThink 8B baseline  |  480 evaluation sources'
    fig.text(.035,.902,subtitle,fontsize=24,color="#d9e8f2")
    fig.text(.965,.902,"RESEARCH DRAFT",fontsize=18,color="#d9e8f2",ha="right")
    xs, width = [.025,.35,.675], .30

    def card(col,y,h,title):
        x=xs[col]
        fig.patches.append(FancyBboxPatch((x,y),width,h,boxstyle="round,pad=.006",transform=fig.transFigure,facecolor="white",edgecolor="#dae3eb",zorder=-1))
        fig.text(x+.012,y+h-.028,title,fontsize=23 if len(title)>42 else 26,color=navy,weight="bold")
        return x+.014,y+.014,width-.028,h-.06

    def body(area,text,size=20,width_chars=69):
        x,y,w,h=area
        paragraphs=[textwrap.fill(p,width=width_chars) for p in text.split("\n")]
        fig.text(x,y+h,"\n\n".join(paragraphs),fontsize=size,color=ink,va="top",linespacing=1.32)

    area=card(0,.705,.15,"Question and contributions")
    body(area,"How can a stopping score distinguish an answer that is ready from one that still needs reasoning?\nWe transfer confidence-based stopping to video models, test candidate-history effects, and measure complete online cost.",20)
    area=card(0,.425,.26,"Protocol and evaluation")
    ax=fig.add_axes([area[0],area[1],area[2],area[3]]);ax.axis("off")
    cells=[["Evaluation","180 MMVU + 120 TempCompass sources"],
           ["Development","66 questions from 40 original sources"],
           ["Backbones","Native Video-R1; answer-first VideoAuto-R1"],
           ["Inputs","32 frames, up to 100,352 pixels / frame"],
           ["Inference","BF16 greedy; same custom backend"],
           ["Checkpoints","0 / 8 / 16 / 32 / 64 / 128 / 256 / 512"],
           ["Outcomes","Accuracy, introduced errors, all probe costs"]]
    if transfer_complete:
        cells.insert(1,["External target","180 additional Video-MME sources; no refitting"])
        for row in cells:
            if row[0]=='Backbones':
                row[1]='Video-R1 / VideoAuto-R1 / Qwen2.5-VL base'
    table=ax.table(cellText=cells,cellLoc="left",colWidths=[.27,.73],bbox=[0,0,1,1]);table.auto_set_font_size(False);table.set_fontsize(18)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#e2e8ef")
        if c==0:cell.set_facecolor("#eff6fa");cell.set_text_props(weight="bold",color=navy)
    area=card(0,.205,.20,"Conditional confidence and calibration")
    x,y,w,h=area
    fig.text(x,y+h,"q(a) = p(a) / sum of option probabilities",fontsize=24,color=teal,weight="bold",va="top")
    fig.text(x,y+h-.04,"margin = largest q(a) - second-largest q(a)",fontsize=22,color=ink,va="top")
    fig.text(x,y+h-.085,"At each valid answer probe, stop if margin >= 0.75.\nOtherwise continue the original reasoning trajectory.\nThe threshold was selected on development data with\nzero observed introduced errors; no weights are trained.",fontsize=20,color=ink,va="top",linespacing=1.35)
    area=card(0,.06,.125,"What counts as an introduced error?")
    stress_path=OUT/"native_order_stress_summary.json"
    stress_text="The option-order stress test is reported separately; correlated variants are grouped by original source."
    if stress_path.exists():
        stress=json.loads(stress_path.read_text())
        row=next((v for v in stress["tables"].get("pooled",[]) if v["policy"]["name"]=="none_margin_0.75"),None)
        if row and stress["collected_total_variants"]==stress["expected_total_variants"]:
            additional=stress["expected_total_variants"]-stress["sources"]
            stress_text=f"Stress test: {row['additional_rotation_harms']} introduced errors in {additional} extra cyclic orders from {stress['sources']} sources. Full and margin have {row['full_semantic_instability_sources']} and {row['semantic_order_instability_sources']} order-unstable sources."
    body(area,"Full decoding is correct, but the stopping policy is wrong. Corrections of baseline-wrong answers are reported separately.\n"+stress_text,18)

    area=card(1,.705,.15,"Native Video-R1: all 480 sources" if pooled else "Native Video-R1: main operating point")
    margin,full=methods["none_margin_0.75"],methods["full"]
    saving=100*(1-margin["mean_decode_tokens"]/full["mean_decode_tokens"])
    x,y,w,h=area
    fig.text(x,y+h,f"{saving:.1f}% fewer generated tokens",fontsize=35,color=teal,weight="bold",va="top")
    n=margin['n'];baseline_correct=round(full['accuracy']*n);harms=margin['harms_vs_full'];gains=margin['gains_vs_full']
    fig.text(x,y+h-.047,f"{harms} introduced errors across {n} videos",fontsize=27,color=navy,weight="bold",va="top")
    fig.text(x,y+h-.083,f"Preserves {baseline_correct-harms}/{baseline_correct} baseline-correct decisions; corrects {gains} more.\nAccuracy delta {100*margin['accuracy_delta_vs_full']:+.2f}pp (exact p={margin['mcnemar_exact_two_sided_p']:.3g}); no significant gain.",fontsize=18,color=ink,va="top",linespacing=1.3)
    area=card(1,.435,.25,"Full, fixed budgets, and conditional stopping")
    names=[("Full","full"),("Raw .95 (64+)","periodic_raw095"),("Norm .95 (64+)","periodic_normalized095"),("Norm .95 dense","dense_normalized095"),("Margin .75 dense","none_margin_0.75"),("Fixed 128","fixed128")]
    if 'devsafe_normalized' in methods:
        names[2]=('Norm .90 dev*','devsafe_normalized')
    cells=[]
    for label,key in names:
        row=methods[key]
        cells.append([label,f"{100*row['accuracy']:.2f}",f"{row['mean_decode_tokens']:.1f}",f"{row['mean_probe_input_tokens']:.1f}",str(row['harms_vs_full']),str(row['gains_vs_full'])])
    ax=fig.add_axes([area[0],area[1]+.025,area[2],area[3]-.025]);ax.axis("off")
    table=ax.table(cellText=cells,colLabels=["Policy","Acc. %","Output\ntokens","Probe\ninputs","Harms","Gains"],cellLoc="center",colWidths=[.29,.14,.16,.15,.13,.13],bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(18)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#dbe5ec")
        if r==0:cell.set_facecolor(navy);cell.set_text_props(color="white",weight="bold")
        elif r==5:cell.set_facecolor("#dff3ee");cell.set_text_props(weight="bold")
    caption=('Output includes probes. *Dev-only family supplement; old-300 comparison post-hoc.' if 'devsafe_normalized' in methods else
             'Output tokens include probe readouts; probe-prefix inputs also cost compute.')
    fig.text(area[0],area[1],caption,fontsize=15,color=ink)
    area=card(1,.165,.25,"Actual online latency, including all probes")
    x,y,w,h=area
    status_path=OUT/"native_matched_status.json"
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    records=read_jsonl(OUT/"timing_native_matched.jsonl")
    latency_metadata={"stage":status.get("stage"),"records":len(records),"expected":288}
    keys=["full","fixed128","deer64_raw095","deer_dense_normalized095","none_margin_0.75"]
    paired_keys=keys+["deer64_normalized095"]
    blocks={}
    for record in records:
        if record["gpu_clean_observed"]:blocks.setdefault(record["id"],{})[record["online_policy"]]=record
    shared=[v for v in blocks.values() if all(key in v for key in paired_keys)]
    if status.get("stage")=="complete" and shared:
        values=np.array([[block[key]["diagnostic_wall_seconds"] for key in keys] for block in shared])
        paired=json.loads((OUT/"paired_latency_analysis.json").read_text())["native"]
        stats={r["policy"]:r for r in paired["table"]}
        means=np.array([stats[key]["mean_seconds"] for key in keys])
        ci=np.array([stats[key]["mean_seconds_bootstrap_95ci"] for key in keys]).T
        ax=fig.add_axes([x+.015,y+.043,w-.025,h-.043])
        ax.bar(["Full","Fixed128","Raw64+","Norm dense","Margin"],means,color=["#8ea5b5","#acb7c1","#b4c4cf","#639c99",teal],yerr=np.stack([means-ci[0],ci[1]-means]),capsize=5)
        ax.tick_params(labelsize=17);ax.set_ylabel("Mean seconds",fontsize=18)
        ax.set_title(f"{len(shared)} matched clean videos (24 MMVU + 11 TempCompass)",fontsize=17)
        reduction=stats['none_margin_0.75']['relative_mean_latency_reduction_vs_reference']
        reduction_ci=stats['none_margin_0.75']['paired_reduction_bootstrap_95ci']
        fig.text(x+.015,y+.004,f"Margin: {100*reduction:.1f}% lower mean time; stratified 95% CI [{100*reduction_ci[0]:.1f}, {100*reduction_ci[1]:.1f}]%",fontsize=16,color=ink)
        latency_metadata.update(matched_clean_n=len(shared),policies=keys,mean_seconds=means.tolist(),
                                paired_margin_vs_full_relative_reduction=reduction,
                                paired_reduction_bootstrap_95ci=reduction_ci,
                                dataset_counts=paired['dataset_counts'],
                                budget_scope=paired['budget_comparison_scope'],
                                mean_generated_tokens=[float(np.mean([block[key]["online_decode_tokens_including_probes"] for block in shared])) for key in keys])
    else:
        fig.text(x+.02,y+h*.67,"Matched measurement is running",fontsize=28,color=teal,weight="bold")
        fig.text(x+.02,y+h*.40,f"{len(records)} / 288 actual requests\n48 fixed videos x 6 policies; GPU process audits",fontsize=22,color=ink,linespacing=1.5)
    area=card(1,.06,.085,"Measurement boundary")
    body(area,"Includes video processing, prefill, and actual decoding/probes. Frames are cached; download and first-time raw-video decoding are excluded. Clean means no competitor observed at audit points.",16,width_chars=81)

    area=card(2,.605,.25,"Raw probability poorly ranks probe correctness")
    ranking=native["score_correctness_ranking"][0]
    x,y,w,h=area
    ax=fig.add_axes([x+.025,y+.045,w-.04,h-.055])
    aucs=[ranking["raw_confidence_auc"],ranking["normalized_confidence_auc"],ranking["margin_auc"]]
    ax.bar(["Raw token p","Option-normalized","Margin"],aucs,color=["#aab9c6",teal,"#5c9e99"])
    ax.axhline(.5,color="#748695",ls="--");ax.set_ylim(0,1);ax.set_ylabel("ROC-AUC",fontsize=18);ax.tick_params(labelsize=17)
    ax.set_title(f"{ranking['valid_probe_n']} valid first probes; same predicted options",fontsize=17)
    delta=ranking["normalized_confidence_auc"]-ranking["raw_confidence_auc"]
    ci=ranking["paired_source_bootstrap_normalized_minus_raw_auc_95ci"]
    fig.text(x+.025,y+.005,f"AUC increase {delta:.3f}; paired 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]",fontsize=18,color=ink)
    area=card(2,.345,.24,"Candidate history changes confidence")
    wrong=probability["profiles"]["auto_f8"]["strata"]["initial_wrong"]
    conditions=wrong["conditions"];keys2=["initial","same_candidate","deferred","rival_candidate"]
    means=np.array([conditions[key]["mean_probability_of_initial_candidate"] for key in keys2])
    ci=np.array([conditions[key]["mean_probability_source_bootstrap_95ci"] for key in keys2])
    x,y,w,h=area;ax=fig.add_axes([x+.025,y+.045,w-.04,h-.055])
    ax.bar(["Initial","Same candidate","Defer","Runner-up"],means,color=["#94a9ba",teal,"#80aaa4","#b6c3cd"],yerr=np.stack([means-ci[:,0],ci[:,1]-means]),capsize=5)
    ax.set_ylim(0,1.05);ax.set_ylabel("q(original candidate)",fontsize=18);ax.tick_params(labelsize=17)
    ax.set_title("102 initially wrong 8-frame choices; zero generated thoughts",fontsize=17)
    area=card(2,.16,.165,"Video-MME: transfer and RL baseline" if eva_target else "Frozen transfer: Video-MME subset" if transfer_complete else "Visual-budget controls and limits")
    if transfer_complete:
        lookup={(r['profile'],r['policy']['name']):r for r in external['table'] if r['dataset']=='videomme'}
        rows=[]
        for name,label in [('videor1_f32','Video-R1'),('auto_f32','VideoAuto-R1'),('base_cot_f32','Base + CoT')]:
            a,b=lookup[name,'full'],lookup[name,'selected']
            rows.append([label,f"{100*a['accuracy']:.1f}/{100*b['accuracy']:.1f}",f"{a['mean_decode_tokens']:.1f}/{b['mean_decode_tokens']:.1f}",str(b['harms_vs_full'])])
        if eva_target:
            rows.append(['EVAThink 8B†',f"{100*eva_target['accuracy']:.1f} native",f"{eva_target['mean_output_tokens']:.1f} native",'—'])
        ax=fig.add_axes([area[0],area[1]+.033,area[2],area[3]-.033]);ax.axis('off')
        table=ax.table(cellText=rows,colLabels=['32-frame model','Acc. full/exit','Tokens full/exit','Harms'],colWidths=[.30,.24,.30,.16],cellLoc='center',bbox=[0,0,1,1])
        table.auto_set_font_size(False);table.set_fontsize(17)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor('#dbe5ec')
            if r==0:cell.set_facecolor(navy);cell.set_text_props(color='white',weight='bold')
        note=('180 sources, no audio/subtitles. †Qwen3 native adaptive; no stopping patch.\nDifferent patches/vocabulary: cross-model tokens are not equal compute.' if eva_target else
              '180 independent sources; thresholds unchanged. Subset, no audio/subtitles.\nCalibration/grid sensitivity and direct-answer baseline: external tables.')
        fig.text(area[0],area[1]+.003,note,fontsize=15,color=ink,linespacing=1.4)
    else:
        body(area,"VideoAuto-R1 accuracy: 8 frames 66.0%; 16 frames 70.7%; 32 frames 70.0%. Fixed 16 frames is a strong comparator for adaptive visual routing.\nAll effects are limited to these checkpoints and source-grouped public subsets. No global optimality or universal zero-risk claim.",18,width_chars=72)
    area=card(2,.06,.08,"Interpreting the mechanism")
    body(area,"Same-candidate vs runner-up probes change one initial label at fixed video, question, and readout format. This measures answer-history sensitivity; it does not establish causal training effects or absence of visual grounding.",16,width_chars=81)
    fig.text(.027,.024,"Multimodal Artificial Intelligence — Final Project | Draft: authors/affiliation to add | Sources: DEER, VideoAuto-R1, Video-R1, EVAThink, MMVU, TempCompass, Video-MME. Settings and citations: repository protocols.",fontsize=16,color=ink)
    fig.savefig(OUT/"poster_draft.pdf",bbox_inches=None)
    fig.savefig(OUT/"poster_draft.png",dpi=75,bbox_inches=None)
    plt.close(fig)
    atomic_json(OUT/"poster_draft_metadata.json",{"paper_title":"Calibrating Confidence for Early Stopping in Video Reasoning", "native_accuracy_sources":n,"native_pooled_descriptive":pooled,"external_transfer_added":transfer_complete,"released_evathink_added":bool(eva_target),"native_latency":latency_metadata,
                "status":"Research draft; authors and affiliation remain to be added. Final presentation should use the completed timing version and its stated uncertainty."})


if __name__=="__main__":
    build()
