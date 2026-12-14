"""Export analysis, uncertainty, mechanism checks and poster-ready figures."""
import csv
import fcntl
import json
import math
import statistics
from collections import Counter, defaultdict

import numpy as np
from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


def timing_pairs():
    records = read_jsonl(OUT / "timing_initial.jsonl")
    blocks = defaultdict(dict)
    for r in records:
        blocks[(r["id"], r["repeat"])][r["online_policy"]] = r
    results = []
    source_map = json.loads((ROOT / "configs/round2_source_groups.json").read_text()) if (ROOT / "configs/round2_source_groups.json").exists() else {}
    for candidate in ["prefix_auto", "hybrid64", "prefix_hybrid64"]:
        by_video = defaultdict(lambda: [0., 0., 0])
        for block in blocks.values():
            if candidate not in block or "auto" not in block:
                continue
            a, b = block[candidate], block["auto"]
            if not a["gpu_clean_observed"] or not b["gpu_clean_observed"]:
                continue
            value = by_video[source_map.get(a["id"], a["video_id"])]
            value[0] += a["diagnostic_wall_seconds"]
            value[1] += b["diagnostic_wall_seconds"]
            value[2] += 1
        if not by_video:
            continue
        values = np.array(list(by_video.values()))
        rng = np.random.default_rng(20261212)
        ids = rng.integers(0, len(values), size=(3000, len(values)))
        bootstrap = values[ids].sum(axis=1)
        results.append({"policy": candidate, "reference": "auto", "clean_paired_requests": int(values[:, 2].sum()),
                        "n_videos": len(values), "relative_mean_latency_reduction": float(1-values[:, 0].sum()/values[:, 1].sum()),
                        "video_cluster_bootstrap_95ci": np.quantile(1-bootstrap[:, 0]/bootstrap[:, 1], [.025,.975]).tolist()})
    return results


def _build():
    if not (OUT / "summary.json").exists():
        return
    report = json.loads((OUT / "summary.json").read_text())
    from analyze_mechanisms import main as mechanism_analysis
    mechanism_analysis()
    from analyze_probability_components import main as probability_analysis
    probability_analysis()
    from analyze_native_adaptivity import main as native_analysis
    native_analysis()
    timing = json.loads((OUT / "timing_summary.json").read_text()) if (OUT / "timing_summary.json").exists() else {}
    pairs = timing_pairs()
    claim_rows = []
    reference_traces = read_jsonl(OUT / "auto_f32__holdout.jsonl")
    if len(reference_traces) == 300:
        from analyze_round2 import evaluate
        methods = [{"name": "full", "gate": "none", "mode": "full"},
                   {"name": "auto", "gate": "box", "mode": "full"},
                   {"name": "prefix_auto", "gate": "label", "mode": "full"},
                   {"name": "hybrid64", "gate": "box", "mode": "fixed", "budget": 64},
                   {"name": "prefix_hybrid64", "gate": "label", "mode": "fixed", "budget": 64}]
        times = {r["policy"]: r for r in timing.get("stages", {}).get("initial", {}).get("table", [])}
        for method in methods:
            score = evaluate(reference_traces, method, uncertainty=True)
            measured = times.get(method["name"], {})
            claim_rows.append({"method": method["name"], "prospective_n_sources": 300,
                               "prospective_accuracy": score["accuracy"], "harms_vs_full": score["harms_vs_full"],
                               "gains_vs_full": score["gains_vs_full"], "decode_tokens_with_probes": score["mean_decode_tokens"],
                               "zero_harm_one_sided_95_upper": score.get("zero_harm_one_sided_95_upper"),
                               "known_question_clean_timing_n_requests": measured.get("clean_n"),
                               "known_question_clean_mean_seconds": measured.get("clean_mean_seconds")})
        atomic_json(OUT / "poster_claims.json", {"table": claim_rows,
                    "accuracy_scope": "300 new original-source videos: 180 MMVU and 120 TempCompass, one question per source.",
                    "latency_scope": "Different cohort: 96 previously known confirmation questions, two repeats, same policies and backend. Do not describe these as latency measured over the new 300-video cohort.",
                    "positive_claim": "The same prefix_hybrid64 policy has no observed accuracy loss on 300 new sources and lower matched clean-GPU latency on the 96-question timing cohort.",
                    "limits": "No population zero-risk or global-optimality claim; controls are DEER-style adaptations. The joint-tuned policy is a different operating point and must use its own timing."})
    mechanisms = {}
    if (OUT / "deployment_choice.json").exists():
        for name, profile in report["prospective_holdouts"].items():
            rows = read_jsonl(OUT / f"{name}__holdout.jsonl")
            counts = Counter()
            for row in rows:
                initial = row.get("initial") or {}
                if initial.get("answer"):
                    counts["initial_answers"] += 1
                    counts["initial_to_final_change"] += initial["answer"] != row["final_answer"]
                    counts["initial_wrong_final_correct"] += initial["answer"] != row["gold"] and row["full_correct"]
                else:
                    counts["initial_deferred_or_native"] += 1
                cp = next((p["neutral"] for p in row["checkpoints"] if p["thought_tokens"] == 0), None)
                if cp and cp["valid"]:
                    counts["zero_thought_valid"] += 1
                    counts["zero_thought_correct"] += cp["answer"] == row["gold"]
                    counts["zero_thought_wrong_final_correct"] += cp["answer"] != row["gold"] and row["full_correct"]
                    counts["zero_thought_correct_final_wrong"] += cp["answer"] == row["gold"] and not row["full_correct"]
                if row.get("prefix_answer") and initial.get("answer"):
                    counts["prefix_comparable"] += 1
                    counts["prefix_identity_mismatch"] += row["prefix_answer"]["answer"] != initial["answer"]
            mechanisms[name] = dict(counts)
    atomic_json(OUT / "analysis_details.json", {"paired_clean_timing": pairs, "mechanisms": mechanisms,
                "interpretation": "Prefix identity is a fidelity check. Checkpoint correctness trajectories describe the sampled model/prompt; they do not prove causal visual grounding or global reasoning sufficiency."})
    rows = []
    for profile, data in report["prospective_holdouts"].items():
        for dataset, result in data["datasets"].items():
            for entry in result["table"]:
                rows.append({"profile": profile, "dataset": dataset, **entry, "policy": entry["policy"]["name"]})
    if rows:
        with (OUT / "prospective_metrics.csv").open("w", newline="") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    lines = ["Round 2: prefix-aware early exit and visual-budget search", "",
             "300 new original-source evaluation videos (180 MMVU + 120 TempCompass), one question per original source.",
             "66 previously designated MMVU development questions; no prospective labels used for selection.",
             "Six profiles: 8/16/32/64 frames, high-resolution 32 frames, and native Video-R1.",
             "All claims below are limited to tested settings. No claim of absolute highest efficiency.", "",
             f"Collection complete: {report['complete']}", "", "Clean paired timing versus original initial-answer gating:"]
    if claim_rows:
        lines += ["", "Poster claim table: SAME policies, distinct accuracy and timing cohorts:",
                  "Accuracy = 300 new original sources; clean timing = 96 known questions x 2 repeats."]
        for row in claim_rows:
            lines.append(f"  {row['method']}: prospective accuracy={row['prospective_accuracy']:.4f}, decode tokens={row['decode_tokens_with_probes']:.2f}, clean known-question mean seconds={row['known_question_clean_mean_seconds']}")
    for p in pairs:
        lines.append(f"{p['policy']}: reduction={100*p['relative_mean_latency_reduction']:.2f}%, CI={p['video_cluster_bootstrap_95ci']}, clean paired requests={p['clean_paired_requests']}")
    if (OUT / "deployment_choice.json").exists():
        choice = json.loads((OUT / "deployment_choice.json").read_text())
        lines += ["", "Development-only deployment selection:", json.dumps(choice["selected"], ensure_ascii=False)]
    for name, data in report["prospective_holdouts"].items():
        lines += ["", f"{name}: selected {data['selected_policy']}"]
        for dataset, result in data["datasets"].items():
            selected = next((r for r in result["table"] if r["policy"]["name"] == data["selected_policy"]["name"]), None)
            baseline = next((r for r in result["table"] if r["policy"]["name"] == "full"), None)
            if selected and baseline:
                lines.append(f"  {dataset} {result['completed']}/{result['expected']}: full accuracy {baseline['accuracy']:.4f}; selected accuracy {selected['accuracy']:.4f}; decode tokens {selected['mean_decode_tokens']:.2f}; harms {selected['harms_vs_full']}; gains {selected['gains_vs_full']}; zero-harm upper {selected.get('zero_harm_one_sided_95_upper')}")
                h, g = selected["harms_vs_full"], selected["gains_vs_full"]
                p = min(1., 2*sum(math.comb(h+g,k) for k in range(min(h,g)+1))/2**(h+g)) if h+g else 1.
                lines.append(f"    Exact paired two-sided p={p:.6f}; do not use a rare-event bootstrap interval alone as evidence of an accuracy gain.")
    if (OUT / "view_routing_summary.json").exists():
        lines += ["", "Supplementary selective visual reinspection (fixed before shifted-view holdout inspection):"]
        view = json.loads((OUT / "view_routing_summary.json").read_text())
        for dataset, table in view["datasets"].items():
            for row in table:
                lines.append(f"  {dataset} {row['route']['family']}: accuracy={row['accuracy']:.4f}; calibrated proxy={row['development_calibrated_latency_proxy']:.4f}; routes={row['routes']}")
    if (OUT / "view_timing_summary.json").exists():
        lines += ["", "Actual view routing timing (36 paired prospective videos):"]
        for row in json.loads((OUT / "view_timing_summary.json").read_text())["table"]:
            lines.append(f"  {row['family']}: n={row['n']}, clean_n={row['clean_n']}, accuracy={row['accuracy']:.4f}, clean mean seconds={row['clean_mean_seconds']}, encoded frames={row['mean_encoded_frames']:.1f}, replay mismatches={row['replay_mismatches']}")
    if (OUT / "prefix_prefill_summary.json").exists():
        prefix = json.loads((OUT / "prefix_prefill_summary.json").read_text())
        lines += ["", "Structured answer-prefix prefill (backend optimization, no new controller fitting):",
                  f"  Development n={prefix['development_n']}, full text mismatches={prefix['development_token_mismatches']}, answer mismatches={prefix['development_answer_mismatches']}",
                  f"  Prospective n={prefix['prospective_n']}, answer mismatches={prefix['prospective_answer_mismatches']}, token-accounting mismatches={prefix['prospective_token_accounting_mismatches']}"]
        for row in prefix["timing_table"]:
            lines.append(f"  {row['method']}: n={row['n']}, clean_n={row['clean_n']}, accuracy={row['accuracy']:.4f}, clean mean seconds={row['clean_mean_seconds']}")
        lines.append("  Parallel prefill changes floating-point execution; answer equality is empirical, not guaranteed bitwise/full-text equivalence.")
    if (OUT / "mechanism_analysis.txt").exists():
        lines += ["", (OUT / "mechanism_analysis.txt").read_text().strip()]
    if (OUT / "anchor_summary.json").exists():
        anchor = json.loads((OUT / "anchor_summary.json").read_text())
        lines += ["", "Exploratory candidate-history intervention (development pilot decides whether to expand):",
                  json.dumps(anchor["development_decision"], ensure_ascii=False),
                  "Alternative initial labels are chosen cyclically without gold labels; they are not necessarily incorrect."]
        for stage, datasets in anchor["stages"].items():
            for dataset, result in datasets.items():
                lines.append(f"  {stage} {dataset}: canonical/alternative full-answer disagreement {result['canonical_alternative_full_answer_disagreements']}/{result['canonical_alternative_n']}")
                for row in result["table"]:
                    lines.append(f"    {row['condition']}: n={row['n']}, accuracy={row['accuracy']:.4f}, decode tokens={row['mean_decode_tokens']:.2f}, original-matched accuracy={row.get('original_full_accuracy_on_same_questions')}")
        lines.append("  Main intervention outcomes were unopened at declaration, but original outcomes on these videos were already known: follow-up exploratory evidence, not a fresh untouched benchmark.")
    if (OUT / "deferred_policy_summary.json").exists():
        deferred = json.loads((OUT / "deferred_policy_summary.json").read_text())
        lines += ["", "Actual development-frozen deferred stopping policy on all 300 sources:", json.dumps(deferred["policy"])]
        for dataset, row in deferred["datasets"].items():
            lines.append(f"  {dataset}: n={row['n']}, accuracy={row['candidate_accuracy']:.4f}, baseline joint accuracy={row['reference_accuracy']:.4f}, harms={row['harms']}, gains={row['gains']}, decode tokens={row['mean_decode_tokens']:.2f}, forced prefix input tokens={row['mean_forced_prefix_input_tokens']:.1f}")
        full_refs = {r["id"]: r for r in read_jsonl(OUT / "anchor_deferred_initial__holdout.jsonl")}
        actual = {r["id"]: r for r in read_jsonl(OUT / "deferred_policy__holdout.jsonl")}
        shared = sorted(set(full_refs) & set(actual))
        checks = [(key, replay_dense(full_refs[key], deferred["policy"])) for key in shared]
        audit = {"shared_full_diagnostic_n": len(shared), "actual_online_n": len(actual),
                 "answer_mismatches": sum(actual[key]["final_answer"] != prediction["answer"] for key,prediction in checks),
                 "token_count_mismatches": sum(actual[key]["online_decode_tokens_including_probes"] != prediction["tokens"] for key,prediction in checks)}
        atomic_json(OUT / "deferred_policy_fidelity.json", audit)
        lines.append("  Fidelity against available full deferred diagnostics: " + json.dumps(audit))
    if (OUT / "native_format_summary.json").exists():
        probe = json.loads((OUT / "native_format_summary.json").read_text())
        lines += ["", "Gold-free native probe-format pilot:", json.dumps(probe["pilot"], ensure_ascii=False)]
        for stage, datasets in probe["stages"].items():
            for dataset, table in datasets.items():
                for row in table:
                    if row["suffix"] == "original" or row["selected_suffix"]:
                        lines.append(f"  {stage} {dataset} {row['suffix']} {row['policy']['name']}: n={row['n']}, accuracy={row['accuracy']:.4f}, decode tokens={row['mean_decode_tokens']:.2f}, harms={row['harms_vs_full']}, gains={row['gains_vs_full']}")
    if (OUT / "development_source_cv.json").exists():
        lines += ["", "Internal source-grouped development calibration diagnostic (40 original sources, 66 questions):"]
        for name, value in json.loads((OUT / "development_source_cv.json").read_text())["profiles"].items():
            lines.append(f"  {name}: full accuracy={value['full_accuracy']:.4f}, source-LOO selector accuracy={value['out_of_fold_selected_accuracy']:.4f}, harms={value['out_of_fold_harms']}, gains={value['out_of_fold_gains']}")
            if "conservative_selector" in value:
                safe = value["conservative_selector"]
                lines.append(f"    zero-training-harms selector: out-of-fold accuracy={safe['out_of_fold_accuracy']:.4f}, harms={safe['out_of_fold_harms']}, gains={safe['out_of_fold_gains']}")
        lines.append("  This is an internal cross-validation diagnostic. It does not replace prospective evaluation or change any frozen controller.")
    if (OUT / "spatiotemporal_budget_summary.json").exists():
        spatial = json.loads((OUT / "spatiotemporal_budget_summary.json").read_text())
        lines += ["", "Exploratory approximately matched visual-token allocation:"]
        for name, value in spatial["profiles"].items():
            for dataset, cohort in value["stages"].get("holdout", {}).items():
                lines.append(f"  {name} vs {value['reference']} {dataset}: {cohort['n']}/{cohort['expected']}, visual tokens={cohort['mean_visual_tokens']:.1f} vs {cohort['reference_mean_visual_tokens']:.1f}, matched-budget n={cohort['matched_budget_n']}")
                for row in cohort["table"]:
                    comparison = row["paired_vs_reference_same_policy"]
                    lines.append(f"    {row['policy']['name']}: accuracy={row['accuracy']:.4f}, delta={comparison['accuracy_delta']:.4f}, harms={comparison['harms']}, gains={comparison['gains']}")
    if (OUT / "history_guard_summary.json").exists():
        guard = json.loads((OUT / "history_guard_summary.json").read_text())
        lines += ["", "Cheap KV-reusing history-sensitivity guard (explicit development stop rule):",
                  json.dumps(guard["decision"], ensure_ascii=False)]
        for stage, datasets in guard["stages"].items():
            for dataset, table in datasets.items():
                for row in table:
                    lines.append(f"  {stage} {dataset} {row['family']}: n={row['n']}, accuracy={row['accuracy']:.4f}, harms={row['harms_vs_joint32']}, gains={row['gains_vs_joint32']}, mean encoded frames={row['mean_encoded_frames']:.1f}")
    if (OUT / "initial_routing_summary.json").exists():
        routed = json.loads((OUT / "initial_routing_summary.json").read_text())
        lines += ["", "Initial versus post-exit confidence for allocating visual budget (fixed threshold 0.99):"]
        for dataset, table in routed.get("holdouts", {}).items():
            for row in table:
                lines.append(f"  {dataset} {row['family']}: n={row['n']}, accuracy={row['candidate_accuracy']:.4f}, harms={row['harms']}, gains={row['gains']}, encoded frames={row['mean_encoded_frames']:.2f}, video input tokens={row['mean_video_tokens_across_actual_views']:.1f}")
        lines.append("  Compare against the fixed 16-frame control as well. Fewer video tokens do not establish lower latency, and this cohort cannot certify 1pp population noninferiority.")
    if (OUT / "probability_components_analysis.json").exists():
        components = json.loads((OUT / "probability_components_analysis.json").read_text())
        lines += ["", "Controlled candidate-history probability analysis (no generated thought tokens):"]
        for name, profile in components["profiles"].items():
            wrong = profile["strata"].get("initial_wrong")
            if not wrong:
                continue
            conditions = wrong["conditions"]
            lines.append(f"  {name} {profile['n']}/300; initially wrong n={wrong['n']}: conditional initial-candidate probability initial={conditions['initial']['mean_probability_of_initial_candidate']:.4f}, self-history={conditions['same_candidate']['mean_probability_of_initial_candidate']:.4f}, deferred={conditions['deferred']['mean_probability_of_initial_candidate']:.4f}, rival-history={conditions['rival_candidate']['mean_probability_of_initial_candidate']:.4f}")
            lines.append(f"    Branch-initial labels differ from original sequential readout on {len(profile['initial_short_branch_vs_original_sequential_readout_mismatches'])}/{profile['n']} videos; strata refer to branch-initial predictions.")
        lines.extend("  " + value for value in components["interpretation"])
    recheck = timing.get("stages", {}).get("recheck", {}).get("table", [])
    if recheck:
        lines += ["", "Opportunistic matched prospective latency recheck (24 videos; main accuracy uses all 300):"]
        for row in recheck:
            lines.append(f"  {row['profile']} {row['policy']}: n={row['n']}, clean_n={row['clean_n']}, clean mean seconds={row['clean_mean_seconds']}, replay mismatches={row['replay_mismatches']}")
    if (OUT / "native_adaptivity_analysis.json").exists():
        native = json.loads((OUT / "native_adaptivity_analysis.json").read_text())
        lines += ["", "Native adaptivity versus fixed budgets (all 300 original sources):"]
        for row in native["table"]:
            lines.append(f"  {row['policy']['name']}: accuracy={row['accuracy']:.4f}, decode tokens={row['mean_decode_tokens']:.2f}, probe input tokens={row['mean_probe_input_tokens']:.2f}, harms={row['harms_vs_full']}, gains={row['gains_vs_full']}, exact accuracy p={row['mcnemar_exact_two_sided_p']:.6f}")
        lines.append("  Matched-budget harm comparison: " + json.dumps(native["harm_comparison"]))
        lines.append("  Correctness ranking among valid answer probes: " + json.dumps(native["score_correctness_ranking"]))
        lines.append("  The preservation test is distinct from an overall accuracy-gain test; the fixed rule corrects more baseline-wrong questions. Runtime must include all probe inputs.")
    native_times = timing.get("stages", {}).get("native_matched", {}).get("table", [])
    if native_times:
        lines += ["", "Native matched online timing (48 fixed sources, six controls):"]
        for row in native_times:
            lines.append(f"  {row['policy']}: n={row['n']}, clean_n={row['clean_n']}, clean mean seconds={row['clean_mean_seconds']}, replay mismatches={row['replay_mismatches']}")
    lines += ["", "Limitations:",
              "GPU process audits are observations, not OS-level exclusivity guarantees.",
              "Cached-frame pipeline timing excludes downloads and first-time raw-video decoding.",
              "A zero observed accuracy difference is not proof of zero risk; inspect upper bounds and paired changes.",
              "The native Video-R1 backbone uses its own think-then-answer prompt, not the answer-first template.",
              "Any gain limited to malformed/truncated full responses must be described as format/budget recovery.",
              "Poster panels are data exports; a finalized poster still needs an evidence-supported narrative."]
    (OUT / "research_report.txt").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT / "poster_panels.pdf") as pdf:
        if claim_rows:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].bar([r["method"] for r in claim_rows], [100*r["prospective_accuracy"] for r in claim_rows])
            axes[0].set(ylabel="Accuracy (%)", ylim=(0,100), title="300 new original sources\n180 MMVU + 120 TempCompass")
            axes[1].bar([r["method"] for r in claim_rows], [r["known_question_clean_mean_seconds"] for r in claim_rows])
            axes[1].set(ylabel="Mean online seconds", title="96 known questions, two repeats\nSame policy definitions; clean GPU audits")
            for ax in axes:
                ax.tick_params(axis="x", labelrotation=30)
            fig.suptitle("Prefix-aware stopping: preserve the visual budget, reduce decoding")
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(OUT / "poster_primary_result.png", dpi=180)
            plt.close(fig)
        table = [r for r in timing.get("stages", {}).get("initial", {}).get("table", []) if r["clean_mean_seconds"] is not None]
        if table:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar([r["policy"] for r in table], [r["clean_mean_seconds"] for r in table])
            ax.tick_params(axis="x", labelrotation=20)
            ax.set(ylabel="Mean seconds (clean GPU audit requests)", title="Matched backend: early option-label readout / short reasoning")
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(OUT / "clean_timing.png", dpi=180)
            plt.close(fig)
        if (OUT / "view_timing_summary.json").exists():
            table = [r for r in json.loads((OUT / "view_timing_summary.json").read_text())["table"] if r["clean_mean_seconds"] is not None]
            if table:
                fig, ax = plt.subplots(figsize=(9, 5))
                ax.bar([r["family"] for r in table], [r["clean_mean_seconds"] for r in table])
                ax.set(ylabel="Measured mean seconds", title="Selective visual reinspection: 36 matched videos\nAccuracy uncertainty remains substantial at this sample size")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(OUT / "view_routing_timing.png", dpi=180)
                plt.close(fig)
        if (OUT / "mechanism_analysis.json").exists():
            data = json.loads((OUT / "mechanism_analysis.json").read_text())
            table = [r for r in data["frame_and_backbone_comparisons"] if r["stage"] == "holdout" and r["dataset"] == "pooled" and r["complete"] and r["comparison"] == "selected_vs_full32"]
            if table:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.bar([r["profile"] for r in table], [100*r["candidate_accuracy"] for r in table])
                ax.axhline(70., linestyle="--", color="gray", label="32-frame full decoding: 70%")
                ax.tick_params(axis="x", labelrotation=20)
                ax.set(ylabel="Accuracy (%)", ylim=(0,100), title="Frozen development-selected policies on 300 new original-source videos\nBackbone/native-prompt differences are not a causal training ablation")
                ax.legend()
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(OUT / "prospective_profile_accuracy.png", dpi=180)
                plt.close(fig)
        for dataset in ["mmvu", "tempcompass"]:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            plotted = False
            for ax, name in zip(axes, ["auto_f32", "videor1_f32"]):
                data = report["prospective_holdouts"].get(name, {}).get("datasets", {}).get(dataset, {})
                table = data.get("table", [])
                if not table:
                    continue
                values = [r for r in table if r["policy"]["name"].startswith("none_fixed")]
                # Additional budgets are replayed only as a prespecified descriptive curve.
                traces = [r for r in read_jsonl(OUT / f"{name}__holdout.jsonl") if r["dataset"] == dataset]
                from analyze_round2 import evaluate
                values = [evaluate(traces, {"name": f"none_fixed{b}", "gate": "none", "mode": "fixed", "budget": b}) for b in [0,8,16,32,64,128]]
                ax.plot([0,8,16,32,64,128], [100*r["accuracy"] for r in values], "o-")
                baseline = next(r for r in table if r["policy"]["name"] == "full")
                ax.axhline(100*baseline["accuracy"], linestyle="--", color="gray", label="full")
                ax.set(xlabel="Explicit thought token budget", ylabel="Accuracy (%)", title=f"{dataset}: {name}")
                ax.legend()
                plotted = True
            if plotted:
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(OUT / f"{dataset}_budget_curve.png", dpi=180)
            plt.close(fig)
        from scientific_panels import append_panels
        append_panels(pdf, plt)
    from research_status import write_status
    write_status()
    from build_poster_draft import build as build_poster
    build_poster()
    print("ROUND2_RESEARCH_REPORT_UPDATED", flush=True)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".report.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _build()


if __name__ == "__main__":
    build()
