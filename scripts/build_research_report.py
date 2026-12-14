"""Produce a concise, evidence-limited report and reusable static poster figures."""
import json
from pathlib import Path
from common import ROOT, atomic_json


def build():
    summary = json.loads((ROOT / "results/summary.json").read_text())
    online_path = ROOT / "results/online_summary.json"
    online = json.loads(online_path.read_text()) if online_path.exists() else {}
    follow_path = ROOT / "results/followup_summary.json"
    follow = json.loads(follow_path.read_text()) if follow_path.exists() else {}
    lines = [
        "Video reasoning early-exit research — automated experiment report",
        "",
        f"Round 1 completed: {summary['complete']}; variants {summary['progress']['total']}",
        "Development and confirmation videos are disjoint. Option permutations are correlated observations.",
        "Settings: VideoAuto-R1-7B, BF16 greedy, repetition penalty 1.0, 32 sampled frames.",
        "Periodic DEER-style checkpoints; this is not an exact reproduction of original DEER.",
        "",
        "Confirmation at development-frozen thresholds:",
    ]
    confirmation = summary.get("tables", {}).get("confirmation_frozen", [])
    for r in confirmation:
        interval = r.get("video_cluster_bootstrap_95ci")
        lines.append(f"{r['policy']}: acc={r['accuracy']:.4f}, decode tokens={r['mean_decode_tokens_including_probes']:.1f}, "
                     f"probe input tokens={r['mean_probe_input_tokens']:.1f}, delta CI={interval}")
    lines += ["", "Actual online pilot (shared GPU; not controlled speed benchmarking):"]
    for r in online.get("table", []):
        lines.append(f"{r['policy']}: n={r['n']}, acc={r['accuracy']:.4f}, mean seconds={r['mean_wall_seconds']:.2f}, "
                     f"P95={r.get('p95_wall_seconds')}, replay mismatches={r['replay_disagreements']}")
    lines += ["", "Transfer and ablations (no threshold retuning on these evaluations):"]
    for name, report in follow.get("experiments", {}).items():
        lines.append(f"{name}: {report['completed']}/{report['expected']}")
        for r in report.get("table", []):
            lines.append(f"  {r['policy']}: acc={r['accuracy']:.4f}; decode tokens={r['mean_decode_tokens_including_probes']:.1f}")
    lines += ["", "Interpretation rules:",
              "Do not claim improvement when the paired interval includes no improvement.",
              "Compare the rival-aware probe with ordinary repeat, not just full generation.",
              "Fewer decode tokens are not lower total compute: include probe input and online runtime.",
              "No-video accuracy measures dependence; it does not prove correct visual grounding.",
              "The base-checkpoint control changes weights, not just the stopping policy.",
              "All results are explicitly defined subsets, not official hidden-test leaderboard numbers."]
    (ROOT / "results/research_report.txt").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out = ROOT / "results/figures/poster_panels.pdf"
    with PdfPages(out) as pdf:
        if confirmation:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.axis("off")
            cells = [[r["policy"], f"{100*r['accuracy']:.1f}",
                      f"{r['mean_decode_tokens_including_probes']:.1f}",
                      f"{r['mean_probe_input_tokens']:.1f}",
                      f"{100*r['recoverable_errors_per_all']:.1f}"] for r in confirmation]
            table = ax.table(cellText=cells, colLabels=["Policy", "Accuracy %", "Decode tokens", "Probe input tokens", "Recoverable errors %"],
                             cellLoc="center", loc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.7)
            ax.set_title("MMVU confirmation: 130 questions / 650 cyclic-order variants\nThresholds frozen on 66 development questions; video-clustered uncertainty in summary.json")
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(ROOT / "results/figures/confirmation_table.png", dpi=180)
            plt.close(fig)
        if online.get("table"):
            fig, ax = plt.subplots(figsize=(9, 5))
            data = online["table"]
            ax.bar([r["policy"] for r in data], [r["mean_wall_seconds"] for r in data])
            ax.set(ylabel="Measured mean seconds", title="Actual online pilot: 24 questions, shared busy GPUs\nPreliminary timing only; not a controlled speedup claim")
            ax.tick_params(axis="x", labelrotation=25)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(ROOT / "results/figures/online_pilot.png", dpi=180)
            plt.close(fig)
    atomic_json(ROOT / "results/artifacts.json", {
        "report": str(ROOT / "results/research_report.txt"), "poster_panels": str(out),
        "policy_table": str(ROOT / "results/policy_metrics.csv"),
        "followup_tables": str(ROOT / "results/figures/followup_tables.pdf"),
        "limitation": "Reusable research panels, not a finished poster design or a claim of positive efficacy."})
    print("RESEARCH_ARTIFACTS_BUILT", flush=True)


if __name__ == "__main__":
    build()
