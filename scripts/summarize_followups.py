"""Evaluate queued experiments at MMVU-development-frozen settings; produce figures."""
import json
import statistics
from common import ROOT, atomic_json, config, read_jsonl
from analyze_round1 import metrics, paired_bootstrap


def summarize():
    cfg = config()
    frozen_path = ROOT / "results/frozen_thresholds.json"
    if not frozen_path.exists():
        return
    frozen = json.loads(frozen_path.read_text())
    jobs = json.loads((ROOT / "configs/followup_queue.json").read_text())["jobs"]
    reports = {}
    policies = ["full", "auto", "deer", "repeat", "rival", "hybrid", "hybrid_rival"]
    for job in jobs:
        data = read_jsonl(ROOT / f"results/{job['name']}.jsonl")
        if not data:
            continue
        eval_rows = data if job["name"] == "tempcompass" else [r for r in data if r["split"] == "confirmation"]
        local = {**cfg, "permutations": job["shifts"]}
        table = []
        for policy in policies:
            threshold = frozen["thresholds"].get(policy)
            if threshold is None:
                threshold = cfg["reference_threshold"]
            if eval_rows:
                m = metrics(eval_rows, policy, threshold, local)
                if len(data) == job["expected"]:
                    m.update(paired_bootstrap(eval_rows, policy, threshold, local))
                table.append(m)
        reports[job["name"]] = {"completed": len(data), "expected": job["expected"],
            "table": table, "question": job["question"], "thresholds_retuned": False,
            "format_failures": sum(r["final_answer"] is None for r in data),
            "response_template_failures": sum(not r.get("response_template_compliant", True) for r in data),
            "truncations": sum(r["truncated"] for r in data)}
    # Matched 32-frame reference for the precise ablation subset and rotations.
    subset = json.loads((ROOT / "configs/ablation_manifest.json").read_text())["rows"]
    ids = {r["id"] for r in subset if r["split"] == "confirmation"}
    baseline = [r for f in (ROOT / "results").glob("round1_worker*.jsonl") for r in read_jsonl(f)
                if r["id"] in ids and r["shift"] in [0, 1, 2]]
    if baseline:
        table = []
        for policy in policies:
            threshold = frozen["thresholds"].get(policy)
            if threshold is None:
                threshold = cfg["reference_threshold"]
            table.append(metrics(baseline, policy, threshold, {**cfg, "permutations": [0, 1, 2]}))
        reports["mmvu_frames32_matched"] = {"completed": len(baseline), "expected": len(ids) * 3, "table": table}
        original_order = [r for r in baseline if r["shift"] == 0]
        reports["mmvu_auto_checkpoint_original_matched"] = {
            "completed": len(original_order), "expected": len(ids),
            "table": [metrics(original_order, policy,
                       frozen["thresholds"].get(policy) or cfg["reference_threshold"],
                       {**cfg, "permutations": [0]}) for policy in policies]}
    atomic_json(ROOT / "results/followup_summary.json", {"experiments": reports,
        "scoring_version": "v2_last_box_task_answer; template compliance separate; raw inference files unchanged",
        "interpretation": "Transfer/ablation at thresholds frozen on original MMVU development data. Dataset subsets and shared backbone template are explicit; not leaderboard numbers."})
    if reports:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        (ROOT / "results/figures").mkdir(exist_ok=True)
        with PdfPages(ROOT / "results/figures/followup_tables.pdf") as pdf:
            for name, report in reports.items():
                if not report.get("table"):
                    continue
                fig, ax = plt.subplots(figsize=(11, 5.5))
                ax.axis("off")
                values = [[r["policy"], f"{r['accuracy']*100:.1f}",
                           f"{r['mean_decode_tokens_including_probes']:.1f}",
                           f"{r['mean_probe_input_tokens']:.1f}", f"{r['mean_probe_calls']:.2f}"] for r in report["table"]]
                tab = ax.table(cellText=values, colLabels=["Policy", "Accuracy %", "Decode tokens", "Probe input tokens", "Probe calls"],
                               cellLoc="center", loc="center")
                tab.auto_set_font_size(False)
                tab.set_fontsize(10)
                tab.scale(1, 1.8)
                ax.set_title(f"{name}: {report['completed']}/{report['expected']} variants\nMMVU-development-frozen thresholds; decode length is not total compute")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
    print("FOLLOWUP_SUMMARY_UPDATED", flush=True)


if __name__ == "__main__":
    summarize()
