"""CPU-only exploratory continuation analysis and finite, dev-only route freeze.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/review4_headroom.py.
No GPU, fitting, threshold search on evaluation, or existing artifact mutation.
The 660 previously inspected examples are explicitly post-hoc diagnostics.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analyze_review3_policies import observe, replay
from round2_policy import replay_dense

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/review4/headroom"
DEV = "results/round2/videor1_f32__development.jsonl"
EVAL = ["results/round2/videor1_f32__holdout.jsonl",
        "results/external/videor1_f32.jsonl", "results/review3/nextqa_native.jsonl"]
SEED = 20261214


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines() if line.strip()]


def route_family():
    """Small declared family: no policies are chosen using the old 660."""
    result = [{"name": "route_full", "mode": "full"},
              {"name": "route_fixed32", "mode": "route32", "threshold": 0.0,
               "probe_t0": False, "continue_on_disagreement": False}]
    for threshold in [.25, .50, .75, .90]:
        result.append({"name": f"route_margin{threshold:g}", "mode": "route32",
                       "threshold": threshold, "probe_t0": False,
                       "continue_on_disagreement": False})
    result.append({"name": "route_disagreement", "mode": "route32", "threshold": 0.0,
                   "probe_t0": True, "continue_on_disagreement": True})
    for threshold in [.50, .75]:
        result.append({"name": f"route_disagreement_or_margin{threshold:g}", "mode": "route32",
                       "threshold": threshold, "probe_t0": True,
                       "continue_on_disagreement": True})
    return result


def route_decision(prefix_probes, policy):
    """Deployable prefix-only predicate, called at thought token 32.

    Inputs are ONLY checkpoint thought_tokens and neutral valid/answer/margin.
    No gold, full answer, future probes, source IDs, or question types are read.
    Missing/invalid 32 readout continues. A disagreement policy also continues
    if its t0 readout is missing/invalid. The caller pays only declared probes.
    Returns a stop answer or None (=continue ordinary decoding to completion).
    """
    if policy["mode"] == "full":
        return None
    permitted = {0, 32} if policy["probe_t0"] else {32}
    probes = {int(c["thought_tokens"]): c["neutral"] for c in prefix_probes
              if int(c["thought_tokens"]) in permitted}
    p = probes.get(32)
    if p is None or not p["valid"]:
        return None
    if p["margin"] < policy["threshold"]:
        return None
    if policy["continue_on_disagreement"]:
        first = probes.get(0)
        if first is None or not first["valid"] or first["answer"] != p["answer"]:
            return None
    return p["answer"]


def replay_route(record, policy):
    """Label-free sequential replay. Full output is used ONLY on fallback.

    At most two probes, each costs one readout plus seven suffix input tokens.
    Only actually reached stages incur costs. A natural finish before t32 is
    retained; no missing checkpoint or invalid readout is invented.
    """
    if policy["mode"] == "full":
        return {"answer": record["final_answer"], "output": record["full_tokens"],
                "probe_input": 0, "probe_calls": 0, "checkpoint": None, "exit": False}
    allowed = {0, 32} if policy["probe_t0"] else {32}
    prefix, calls, inputs = [], 0, 0
    for c in record["checkpoints"]:
        if c["thought_tokens"] not in allowed:
            continue
        calls += 1
        inputs += c["neutral"]["input_tokens"]
        prefix.append({"thought_tokens": c["thought_tokens"], "neutral":
                       {k: c["neutral"][k] for k in ["valid", "answer", "margin"]}})
        if c["thought_tokens"] == 32:
            answer = route_decision(prefix, policy)
            if answer is not None:
                return {"answer": answer, "output": c["total_tokens"] + calls,
                        "probe_input": inputs, "probe_calls": calls,
                        "checkpoint": 32, "exit": True}
            break
    return {"answer": record["final_answer"], "output": record["full_tokens"] + calls,
            "probe_input": inputs, "probe_calls": calls, "checkpoint": None, "exit": False}


def metrics(rows, predictions, reference=None, bootstrap=False):
    correct = np.array([p["answer"] == r["gold"] for r, p in zip(rows, predictions)], bool)
    baseline = np.array([r["full_correct"] for r in rows], bool) if reference is None else np.array(
        [p["answer"] == r["gold"] for r, p in zip(rows, reference)], bool)
    diff = correct.astype(int) - baseline.astype(int)
    n = len(rows)
    out = {"n": n, "source_groups": len({r["source_group"] for r in rows}),
           "correct": int(correct.sum()), "accuracy": float(correct.mean()),
           "harms": int(np.sum(baseline & ~correct)), "gains": int(np.sum(~baseline & correct)),
           "delta": float(diff.mean()), "mean_output_tokens": float(np.mean([p["output"] for p in predictions])),
           "mean_probe_input_tokens": float(np.mean([p["probe_input"] for p in predictions])),
           "mean_probe_calls": float(np.mean([p["probe_calls"] for p in predictions]))}
    if bootstrap:
        # All analysis cohorts have exactly one observation per recorded group.
        assert out["source_groups"] == n
        rng = np.random.default_rng(SEED)
        # Pooled resampling holds dataset composition fixed; source clusters are
        # the randomization unit, never checkpoints or repeated requests.
        draws = []
        for dataset in sorted({r["dataset"] for r in rows}):
            ids = np.array([i for i, r in enumerate(rows) if r["dataset"] == dataset])
            draws.append(diff[ids[rng.integers(0, len(ids), (4000, len(ids)))]].sum(axis=1))
        out["paired_source_bootstrap_delta_95ci"] = np.quantile(sum(draws) / n, [.025, .975]).tolist()
    return out


def auc(labels, scores):
    yy, ss = np.asarray(labels, int), np.asarray(scores, float)
    if not len(yy) or yy.min() == yy.max():
        return None
    # Average ranks handle all ties exactly; no fitted estimator is involved.
    order = np.argsort(ss, kind="stable")
    ranks = np.empty(len(ss), float)
    a = 0
    while a < len(ss):
        b = a + 1
        while b < len(ss) and ss[order[b]] == ss[order[a]]:
            b += 1
        ranks[order[a:b]] = (a + 1 + b) / 2
        a = b
    positives = int(yy.sum())
    return float((ranks[yy == 1].sum() - positives * (positives + 1) / 2) /
                 (positives * (len(yy) - positives)))


def cheap_features(row):
    """Read only checkpoints <=32; no future/full/gold/text/identity access."""
    probes = {c["thought_tokens"]: c["neutral"] for c in row["checkpoints"] if c["thought_tokens"] <= 32}
    p = probes.get(32)
    if p is None or not p["valid"]:
        return None
    q = np.asarray(p["normalized_option_probs"], float)
    first = probes.get(0)
    return {"low_margin32": -float(p["margin"]),
            "entropy32": float(-np.sum(q * np.log(np.maximum(q, 1e-30))) / math.log(len(q))),
            "low_option_mass32": -float(p["option_mass"]),
            "low_raw_confidence32": -float(p["raw_confidence"]),
            "t0_invalid_or_disagreement": int(first is None or not first["valid"] or first["answer"] != p["answer"]),
            "valid_prefix_answer_changes": sum(a["answer"] != b["answer"] for a, b in
                zip([v for _, v in sorted(probes.items()) if v["valid"]],
                    [v for _, v in sorted(probes.items()) if v["valid"]][1:]))}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = read(DEV)
    dev_manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())["development"]
    dev_sources = {r["id"]: r["source_group"] for r in dev_manifest}
    for row in dev:
        row["source_group"] = dev_sources[row["id"]]
    assert len(dev) == 66 and len(set(dev_sources.values())) == 40

    # Construct the tiny family and select on original development only before
    # loading old evaluation rows. This freeze must be bound into the root's
    # new-target protocol before any target outcomes are collected.
    candidates = route_family()
    dev_predictions = {p["name"]: [replay_route(r, p) for r in dev] for p in candidates}
    dev_table = [{"policy": p, **metrics(dev, dev_predictions[p["name"]])} for p in candidates]
    floor = sum(r["full_correct"] for r in dev) / len(dev) - .01
    eligible = [r for r in dev_table if r["accuracy"] >= floor]
    selected = min(eligible, key=lambda r: (r["mean_output_tokens"], r["mean_probe_input_tokens"], r["policy"]["name"]))
    frozen = {"scope": "New finite hypothesis selected on original66 development only; old660 metrics are post-hoc.",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha(__file__), "development_path": DEV,
              "development_sha256": sha(ROOT / DEV), "development_n": 66,
              "development_source_groups": 40, "candidates": candidates,
              "selection": "min output with dev accuracy >= full minus .01; tie input then name",
              "accuracy_floor": floor, "selected": selected,
              "all_development_candidates": dev_table,
              "target_requirement": "Root must freeze this file hash in the new-target config before collecting outcomes.",
              "no_novelty_claim": True,
              "online_predicate": "review4_headroom.route_decision(prefix_probes, policy)",
              "replay_adapter": "review4_headroom.replay_route(record, policy)",
              "cost": "One readout and seven suffix inputs at each reached declared t0/t32 probe; no uncalled probes. Extra prefill=0."}
    frozen_path = OUT / "route_frozen.json"
    if frozen_path.exists():
        prior = json.loads(frozen_path.read_text())
        assert prior["script_sha256"] == frozen["script_sha256"], "Do not silently overwrite frozen source"
        assert prior["selected"] == frozen["selected"] and prior["candidates"] == candidates
    else:
        save("route_frozen.json", frozen)

    rows = sum([read(p) for p in EVAL], [])
    assert len(rows) == len({r["id"] for r in rows}) == len({r["source_group"] for r in rows}) == 660
    assert Counter(r["dataset"] for r in rows) == {"mmvu": 180, "tempcompass": 120, "videomme": 180, "nextqa": 180}
    assert not set(dev_sources.values()) & {r["source_group"] for r in rows}
    nextqa = {r["id"]: r for r in json.loads((ROOT / "configs/review3_nextqa.json").read_text())["rows"]}
    standards = [{"name": "full", "mode": "full"},
                 {"name": "vmap075", "mode": "confidence", "family": "margin", "threshold": .75},
                 {"name": "normalized090", "mode": "confidence", "family": "normalized", "threshold": .90},
                 {"name": "normalized070", "mode": "confidence", "family": "normalized", "threshold": .70},
                 {"name": "margin040", "mode": "confidence", "family": "margin", "threshold": .40},
                 {"name": "raw0325", "mode": "confidence", "family": "raw", "threshold": .325}]
    standards += [{"name": f"fixed{b}", "mode": "fixed", "budget": b} for b in [0, 8, 16, 32, 64, 128, 256, 512]]
    predictions = {p["name"]: [replay(observe(r), p) for r in rows] for p in standards}
    predictions.update({p["name"]: [replay_route(r, p) for r in rows] for p in candidates})

    checks = Counter()
    for row in rows:
        assert row["full_correct"] == (row["final_answer"] == row["gold"])
        changed = {**row, "gold": "POISON", "full_correct": not row["full_correct"],
                   "subject": "POISON", "source_group": "POISON", "text": "POISON", "id": "POISON"}
        assert cheap_features(changed) == cheap_features(row)
        for policy in candidates:
            assert replay_route(changed, policy) == replay_route(row, policy)
            checks["route_label_identity_text_poisoning_invariance"] += 1
        # Fallback legitimately reads the final answer only AFTER the prefix
        # predicate chose continuation. The stop predicate never receives it.
        prefix = [{"thought_tokens": c["thought_tokens"], "neutral":
                   {k: c["neutral"][k] for k in ["valid", "answer", "margin"]}}
                  for c in row["checkpoints"] if c["thought_tokens"] <= 32]
        for policy in candidates:
            assert route_decision(prefix, policy) == route_decision(prefix +
                [{"thought_tokens": 64, "neutral": {"valid": True, "answer": "POISON", "margin": 100.}}], policy)
            checks["route_future_checkpoint_invariance"] += 1
        for policy in standards:
            prior = {"name": policy["name"], "gate": "none", "mode": policy["mode"]}
            if policy["mode"] == "fixed":
                prior["budget"] = policy["budget"]
            if policy["mode"] == "confidence":
                prior.update(score=policy["family"], threshold=policy["threshold"])
            original = replay_dense(row, prior)
            new = replay(observe(row), policy)
            assert (original["answer"], original["tokens"], original["probe_input_tokens"], original["probe_calls"]) == (
                new["answer"], new["output"], new["probe_input"], new["probe_calls"])
            checks["standard_exact_replay_matches"] += 1

    groups = {"pooled": list(range(660))}
    for dataset in sorted({r["dataset"] for r in rows}):
        groups[dataset] = [i for i, r in enumerate(rows) if r["dataset"] == dataset]
    for dataset, subject in sorted({(r["dataset"], r["subject"]) for r in rows}):
        groups[f"{dataset}/subject/{subject}"] = [i for i, r in enumerate(rows) if (r["dataset"], r["subject"]) == (dataset, subject)]
    for task in sorted({r["task_type"] for r in nextqa.values()}):
        groups[f"nextqa/task_type/{task}"] = [i for i, r in enumerate(rows) if r["id"] in nextqa and nextqa[r["id"]]["task_type"] == task]
    for duration in sorted({r["duration_group"] for r in rows if r.get("duration_group")}):
        groups[f"videomme/duration/{duration}"] = [i for i, r in enumerate(rows) if r.get("duration_group") == duration]

    tables, oracles, signals = [], [], []
    for group, ids in groups.items():
        subset = [rows[i] for i in ids]
        fixed = [predictions["fixed32"][i] for i in ids]
        for name, preds in predictions.items():
            chosen = [preds[i] for i in ids]
            tables.append({"group": group, "policy": name,
                           "versus_fixed32": metrics(subset, chosen, fixed, bootstrap=("/" not in group or group.startswith("nextqa/subject"))),
                           "versus_full": metrics(subset, chosen)})
        short_good = np.array([p["answer"] == r["gold"] for r, p in zip(subset, fixed)])
        full_good = np.array([r["full_correct"] for r in subset])
        vmap_good = np.array([predictions["vmap075"][i]["answer"] == rows[i]["gold"] for i in ids])
        oracle_pred = []
        for r in subset:
            correct_probes = [c for c in r["checkpoints"] if c["neutral"]["valid"] and c["neutral"]["answer"] == r["gold"]]
            choices = [(r["full_tokens"], 0)] if r["full_correct"] else []
            choices += [(c["total_tokens"] + 1, 7) for c in correct_probes]
            oracle_pred.append(min(choices) if choices else (r["full_tokens"], 0))
        any_probe_good = np.array([r["full_correct"] or any(c["neutral"]["valid"] and c["neutral"]["answer"] == r["gold"] for c in r["checkpoints"]) for r in subset])
        oracles.append({"group": group, "n": len(ids), "short32_correct": int(short_good.sum()),
                        "full_correct": int(full_good.sum()), "short_full_oracle_correct": int(np.sum(short_good | full_good)),
                        "short_full_rescue_count": int(np.sum(~short_good & full_good)),
                        "short_full_ruin_count": int(np.sum(short_good & ~full_good)),
                        "short_vmap_oracle_correct": int(np.sum(short_good | vmap_good)),
                        "all_valid_probes_or_full_oracle_correct": int(any_probe_good.sum()),
                        "hindsight_min_correct_probe_output": float(np.mean([p[0] for p in oracle_pred])),
                        "oracle_cost_semantics": "Label-informed earliest correct checkpoint charged only selected readout; no verifier search cost, not achievable runtime.",
                        "short_full_routing_cost_semantics": "No deployable routing cost asserted for accuracy-max short/full oracle."})

        feature_rows = [(i, cheap_features(rows[i])) for i in ids]
        feature_rows = [(i, f) for i, f in feature_rows if f is not None]
        for feature in list(feature_rows[0][1]) if feature_rows else []:
            valid_ids = [i for i, _ in feature_rows]
            values = [f[feature] for _, f in feature_rows]
            short = np.array([predictions["fixed32"][i]["answer"] == rows[i]["gold"] for i in valid_ids])
            full = np.array([rows[i]["full_correct"] for i in valid_ids])
            events = short != full
            signals.append({"group": group, "feature": feature, "valid_cp32_n": len(valid_ids),
                            "benefit_n": int(np.sum(~short & full)), "harm_n": int(np.sum(short & ~full)),
                            "auroc_predict_short_wrong": auc(~short, values),
                            "auroc_predict_continuation_rescue_all": auc(~short & full, values),
                            "auroc_rescue_vs_ruin_only": auc((~short & full)[events], np.asarray(values)[events]),
                            "additional_probe_requirement": "cp0/8/16 required" if feature == "valid_prefix_answer_changes" else "cp0 required" if feature == "t0_invalid_or_disagreement" else "none beyond fixed32 readout"})

    save("tables.json", {"scope": "Exploratory post-hoc on previously inspected 660; no target selection.", "rows": tables})
    save("oracles.json", {"scope": "Label-informed ceilings only, no deployable or cost-free oracle claim.", "rows": oracles})
    save("signals.json", {"scope": "Unfitted rank diagnostics, not prospective policy performance.", "rows": signals})
    with (OUT / "tables.csv").open("w", newline="") as stream:
        keys = ["group", "policy", "n", "correct", "accuracy", "harms", "gains", "delta", "mean_output_tokens", "mean_probe_input_tokens"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in tables:
            writer.writerow({"group": row["group"], "policy": row["policy"], **{k: row["versus_fixed32"][k] for k in keys[2:]}})
    paired = []
    for i, row in enumerate(rows):
        paired.append({"id": row["id"], "source_group": row["source_group"], "dataset": row["dataset"],
                       "subject": row["subject"], "gold": row["gold"],
                       "predictions": {name: value[i] for name, value in predictions.items()}})
    (OUT / "paired_predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in paired))
    audit = {"complete": True, "cpu_only": True, "no_fitted_model": True,
             "route_freeze_sha256": sha(frozen_path), "input_sha256": {p: sha(ROOT / p) for p in [DEV] + EVAL},
             "script_sha256": sha(__file__), "n": 660, "source_groups": 660,
             "source_separation": "Recorded benchmark source groups distinct; raw web-source overlap across datasets/training unverified.",
             "dataset_counts": dict(Counter(r["dataset"] for r in rows)), "group_count": len(groups),
             "policy_count": len(predictions), "assertions": dict(checks),
             "selection_data": "Original66 dev only; no selection on old660 or new-target outcomes.",
             "elapsed_seconds": time.perf_counter() - started}
    save("audit.json", audit)

    lines = ["# 第四輪：推理效益與低成本 continuation route", "",
             "全部 660 題都已在先前看過；本文件是 post-hoc 描述性分析，不是新確認測試。", "",
             "## 已凍結的小型政策族", "",
             f"原66題dev選出 `{selected['policy']['name']}`：{selected['correct']}/66 正確、{selected['mean_output_tokens']:.2f} output。",
             "只在t32讀取margin；可選加t0讀取檢查答案分歧；低margin／分歧時繼續原生成，否則返回t32答案。",
             "所有實際到達的readout都計入1 output＋7 suffix input；不重做prefill。門檻只在原66dev選擇。",
             f"凍結檔SHA256：`{audit['route_freeze_sha256']}`。Root必須在新資料生成前把此hash綁入新protocol。", "",
             "## Full相對Fixed32的配對變化", "", "| Group | N | Fixed32 correct | Full correct | Rescue | Ruin | Short/full oracle |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in oracles:
        if "/" not in row["group"] or row["group"].startswith("nextqa/subject"):
            lines.append(f"| {row['group']} | {row['n']} | {row['short32_correct']} | {row['full_correct']} | {row['short_full_rescue_count']} | {row['short_full_ruin_count']} | {row['short_full_oracle_correct']} |")
    lines += ["", "Oracle使用gold決定路徑，僅是上限；short/full accuracy oracle沒有宣稱routing成本，earliest-probe oracle亦未計入找出正確點的成本。", "",
              "## 判讀", "", "整體Fixed32與V-MAP同為468/660，不代表相同題目答對。Full可救32個Fixed32錯答，同時毀掉34個原正確答案，故泛用『更多推理』沒有淨收益。",
              "需辨識『繼續會受益』而非單純『目前不確定』；signals.json分開報目前錯答、可救錯答與rescue-vs-ruin排序。",
              "MMVU固定256比固定32多7正確，但Video-MME少6；這是已見資料的線索，不能依它挑新測試或部署dataset router。",
              "新方向只值得有限試驗：32-token readout之後，以便宜的單點margin或t0→t32分歧決定是否續推。它是簡單對照，不單獨宣稱方法創新。",
              "若新來源上仍輸給固定32，關閉這條分支；優先檢查影片時間／推理階段差異，避免擴充大型learner/RL。", "",
              "完整每subject/task_type/duration的表、配對預測及來源bootstrap區間見tables.json/csv；小組僅描述，未做多重比較顯著性主張。",
              f"CPU用時{audit['elapsed_seconds']:.2f}秒，標準replay逐筆精確比對{checks['standard_exact_replay_matches']}次；無GPU。"]
    (OUT / "FINDINGS.zh.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"selected": selected, "pooled_oracle": oracles[0], "audit": audit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
