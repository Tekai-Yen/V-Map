"""Select a declared descriptive example of an introduced error avoided by adaptivity."""
import json

from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense

OUT=ROOT/"results/round2"


def main():
    manifest=json.loads((ROOT/"configs/round2_manifest.json").read_text())
    metadata={r["id"]:r for r in manifest["mmvu_holdout"]+manifest["tempcompass_holdout"]}
    rows=read_jsonl(OUT/"videor1_f32__holdout.jsonl")
    safe=json.loads((OUT/"frozen_safe_selection.json").read_text())["selection"]["videor1_f32"]["policy"]
    candidates=[]
    for row in rows:
        fixed=replay_dense(row,{"name":"fixed128","mode":"fixed","gate":"none","budget":128})
        adaptive=replay_dense(row,safe)
        if row["full_correct"] and fixed["answer"]!=row["gold"] and adaptive["answer"]==row["gold"]:
            candidates.append((row,fixed,adaptive))
    if not candidates:
        return
    preferred=[v for v in candidates if v[2]["stage"]=="intermediate" and (v[2]["checkpoint"] or 0)>128]
    row,fixed,adaptive=(preferred or candidates)[0]
    detail={"selection_rule":"First manifest-order example where full and frozen adaptive margin are correct but fixed128 is wrong; prefer a later intermediate adaptive exit when available. Descriptive illustration, not another evaluation sample.",
            "id":row["id"],"question":metadata[row["id"]]["question"],"choices":metadata[row["id"]]["choices"],
            "gold":row["gold"],"full_answer":row["final_answer"],"fixed128":fixed,"adaptive":adaptive,
            "checkpoints":[{"thought_tokens":p["thought_tokens"],"answer":p["neutral"]["answer"],
                            "correct":p["neutral"]["answer"]==row["gold"],"valid":p["neutral"]["valid"],
                            "raw_confidence":p["neutral"]["raw_confidence"],"normalized_confidence":max(p["neutral"]["normalized_option_probs"]),
                            "margin":p["neutral"]["margin"]} for p in row["checkpoints"]]}
    atomic_json(OUT/"native_case_study.json",detail)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    cp=detail["checkpoints"]
    ax.plot([p["thought_tokens"] for p in cp],[p["margin"] for p in cp],"o-",label="Conditional option margin")
    ax.axhline(.75,color="#147d78",ls="--",label="Frozen threshold 0.75")
    ax.axvline(128,color="#b64648",ls=":",label="Fixed budget 128")
    for p in cp:
        ax.annotate(p["answer"]+(" correct" if p["correct"] else " wrong"),(p["thought_tokens"],p["margin"]),xytext=(3,8),textcoords="offset points",fontsize=9)
    ax.set(xlabel="Generated thought tokens",ylabel="Top-two conditional probability gap",ylim=(0,1.08),
           title=f"{row['id']}: adaptivity avoids an introduced error\nOne descriptive case; aggregate evaluation uses 300 original sources")
    if adaptive["stage"]=="final":
        ax.text(.98,.82,f"Low margins keep reasoning running.\nFull fallback returns {row['final_answer']} (correct).",transform=ax.transAxes,ha="right",fontsize=10,
                bbox={"boxstyle":"round,pad=.4","facecolor":"#edf6f3","edgecolor":"#147d78"})
    ax.legend();fig.tight_layout();fig.savefig(OUT/"native_case_study.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    main()
