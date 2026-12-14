"""Standalone research panels with explicitly matched cohorts and input budgets."""
import json

import numpy as np

from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


def append_panels(pdf, plt):
    metadata = {}
    native_path = OUT / "native_adaptivity_analysis.json"
    if native_path.exists():
        native = json.loads(native_path.read_text())
        fixed = [r for r in native["table"] if r["policy"]["name"].startswith("fixed")]
        special = [r for r in native["table"] if r["policy"]["name"] in {"full","none_margin_0.75","dense_normalized095"}]
        fig, axes = plt.subplots(1,2,figsize=(12,5))
        for ax, field, label in [(axes[0],"accuracy","Accuracy (%)"),(axes[1],"harms_vs_full","Introduced errors vs full (count)")]:
            scale = 100 if field == "accuracy" else 1
            ax.plot([r["mean_decode_tokens"] for r in fixed],[scale*r[field] for r in fixed],"o-",label="Fixed thought budgets")
            for row in special:
                name = row["policy"]["name"]
                ax.scatter(row["mean_decode_tokens"],scale*row[field],s=100,marker="*" if name == "none_margin_0.75" else "D",label=name)
            ax.set(xlabel="Mean generated tokens including probe readouts",ylabel=label)
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle("Native Video-R1: adaptivity versus fixed budgets on 300 sources\nSimilar generated-token budgets require actual latency checks; report gains alongside harms")
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(OUT / "native_budget_and_harms.png",dpi=180)
        plt.close(fig)
    profiles = ["auto_f8", "auto_f16", "auto_f32", "auto_f64", "auto_f32_highres",
                "auto_f8_highres", "auto_f16_highres"]
    points = []
    rule = {"name": "prefix_hybrid64", "gate": "label", "mode": "fixed", "budget": 64}
    for name in profiles:
        traces = read_jsonl(OUT / f"{name}__holdout.jsonl")
        if len(traces) != 300:
            continue
        video_tokens = np.array([sum(np.prod(grid) for grid in r["video_grid_thw"]) / 4 for r in traces])
        accuracy = np.mean([replay_dense(r, rule)["answer"] == r["gold"] for r in traces])
        n, z = len(traces), 1.96
        center = (accuracy + z*z/(2*n))/(1+z*z/n)
        radius = z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/(1+z*z/n)
        points.append({"profile": name, "mean_video_tokens": float(video_tokens.mean()),
                       "accuracy": float(accuracy), "n": n, "wilson95": [float(center-radius), float(center+radius)],
                       "followup_profile": name in {"auto_f8_highres", "auto_f16_highres"}})
    if points:
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, point in enumerate(points):
            x, y = point["mean_video_tokens"], 100*point["accuracy"]
            ax.errorbar(x, y, yerr=[[y-100*point["wilson95"][0]], [100*point["wilson95"][1]-y]],
                        fmt="D" if point["followup_profile"] else "o", capsize=3,
                        markerfacecolor="white" if point["followup_profile"] else None)
            ax.annotate(point["profile"].replace("auto_", ""), (x,y), xytext=(7, 8 if i%2 == 0 else -15), textcoords="offset points", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set(xlabel="Mean video input tokens (log scale; not total FLOPs)", ylabel="Accuracy (%)",
               title="Where to spend visual tokens? Same prefix-hybrid64 rule on 300 sources\nHollow diamonds: exploratory matched-budget follow-up profiles")
        ax.grid(alpha=.2)
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(OUT / "visual_token_allocation.png", dpi=180)
        plt.close(fig)
        metadata["visual_budget_points"] = points
    available = {name: {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")} for name in ["auto_f32", "videor1_f32"]}
    common = sorted(set(available["auto_f32"]) & set(available["videor1_f32"]))
    if common:
        cohorts = {}
        for name, rows in available.items():
            probes = [next((p["neutral"] for p in rows[key]["checkpoints"] if p["thought_tokens"] == 0), None) for key in common]
            cohorts[name] = [p for p in probes if p is not None]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, probes in cohorts.items():
            axes[0].hist([p["raw_confidence"] for p in probes], bins=np.linspace(0,1,21), alpha=.55, label=name)
            axes[1].hist([max(p["normalized_option_probs"]) for p in probes], bins=np.linspace(0,1,21), alpha=.55, label=name)
        axes[0].set(xlabel="Raw probability of best option token", ylabel="Number of videos", title="Vocabulary-level confidence")
        axes[1].set(xlabel="Best option probability / summed option mass", ylabel="Number of videos", title="Conditional certainty among options")
        for ax in axes:
            ax.legend()
        fig.suptitle(f"Zero-thought probes: {len(common)} matched available videos\nBackbone and native prompt both differ; this comparison is descriptive")
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(OUT / "confidence_transfer.png", dpi=180)
        plt.close(fig)
        metadata["confidence_comparison"] = {"matched_available_n": len(common), "prospective_complete": len(common) == 300,
            "summary": {name: {"probe_n": len(probes), "mean_option_mass": float(np.mean([p["option_mass"] for p in probes])),
                               "mean_raw_best": float(np.mean([p["raw_confidence"] for p in probes])),
                               "mean_normalized_best": float(np.mean([max(p["normalized_option_probs"]) for p in probes]))} for name, probes in cohorts.items()}}
    atomic_json(OUT / "scientific_plots_metadata.json", metadata)
    path = OUT / "probability_components_analysis.json"
    if path.exists():
        analysis = json.loads(path.read_text())
        profiles = [(name,p) for name,p in analysis["profiles"].items() if p["n"] == 300]
        if profiles:
            fig, axes = plt.subplots(1, len(profiles), figsize=(6*len(profiles),4.8), squeeze=False)
            for ax, (name, profile) in zip(axes[0], profiles):
                wrong = profile["strata"]["initial_wrong"]
                conditions = wrong["conditions"]
                names = ["initial", "same_candidate", "deferred", "rival_candidate"]
                means = np.array([conditions[k]["mean_probability_of_initial_candidate"] for k in names])
                intervals = np.array([conditions[k]["mean_probability_source_bootstrap_95ci"] for k in names])
                ax.bar(["Initial", "Same candidate", "Defer", "Runner-up"], means,
                       yerr=np.stack([means-intervals[:,0], intervals[:,1]-means]), capsize=4)
                ax.set(ylim=(0,1.05), ylabel="Conditional probability of original candidate", title=f"{name}: {wrong['n']} initially wrong choices")
                ax.tick_params(axis="x", labelrotation=20)
            fig.suptitle("Confidence depends on candidate history, even with zero generated thoughts\nSame candidate vs runner-up changes one label; other comparisons also change readout context")
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(OUT / "candidate_history_confidence.png", dpi=180)
            plt.close(fig)
