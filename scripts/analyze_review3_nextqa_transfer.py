"""CPU-only replay of the development-frozen policies on complete NExTQA180.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_review3_nextqa_transfer.py
No model loading, fitting, threshold search, GPU use, or job launching occurs.
The summary JSON is the atomic completion marker; CSV/predictions exist only
after all 180 fixed sources pass validation. Re-running is safe while collecting.
"""
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from analyze_review3_policies import features, metrics, observe, replay
from common import ROOT, regrade_mcq
from round2_policy import replay_dense
from run_review3_nextqa import load_frozen

OUT = ROOT / "results/review3"
FROZEN = ROOT / "results/review3/policy_frozen_for_transfer.json"
FROZEN_SHA256 = "ccac875394832c579a76f907e66c89fd05cd28f99101682b42849e61c9449d4c"
NATIVE = OUT / "nextqa_native.jsonl"
SUMMARY = OUT / "nextqa_transfer.json"
CSV = OUT / "nextqa_transfer.csv"
PREDICTIONS = OUT / "nextqa_transfer_predictions.jsonl"
AUDIT = OUT / "nextqa_transfer_audit.json"
COMMAND = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_review3_nextqa_transfer.py"
FEATURE_ORDER = ["margin", "normalized_entropy", "option_mass", "margin_change", "checkpoint_fraction"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_snapshot(path):
    """A live unterminated final line is pending; never repair the source file."""
    if not path.exists():
        return [], {"exists": False, "sha256": None, "unterminated_tail": False}
    data = path.read_bytes()
    tail = bool(data and not data.endswith(b"\n"))
    complete = data.rsplit(b"\n", 1)[0] if tail else data
    rows = [json.loads(line) for line in complete.splitlines() if line.strip()]
    return rows, {"exists": True, "sha256": hashlib.sha256(data).hexdigest(),
                  "bytes": len(data), "unterminated_tail": tail}


def frozen_policies():
    assert sha(FROZEN) == FROZEN_SHA256, "Frozen transfer export drift"
    value = json.loads(FROZEN.read_text())
    standard = value["frozen_comparison_policies"]
    assert len(standard) == 14
    assert set(value["learned_gates"]) == {"current_correct"}, "Continuation-benefit remains closed"
    learner = value["learned_gates"]["current_correct"]
    assert learner["feature_order"] == FEATURE_ORDER
    assert learner["policy"] == {"name": "learned_current_correct_0.55", "mode": "learned",
                                  "target": "current_correct", "threshold": .55}
    assert value["no_refit_or_target_threshold_tuning"] is True
    assert all(float(s) > 0 for s in learner["scaler_scale"])
    return value, {**standard, learner["policy"]["name"]: learner["policy"]}


def expected_checkpoints(row, schedule, tokenizer):
    """Reconstruct DenseRunner checkpoint availability from its generated trunk.

    A naturally short reasoning trace legitimately lacks later checkpoints.
    Reconstructing every reached stage also catches a missing final probe.
    Tokenizer is a CPU Rust tokenizer, with no transformers/model import.
    """
    ids = row["token_ids"]
    assert row.get("forced_prefix_tokens", 0) == 0
    assert len(ids) == row["full_tokens"] and len(ids) > 0
    start = None
    result = []
    eos = {tokenizer.token_to_id("<|im_end|>"), tokenizer.token_to_id("<|endoftext|>")}
    for n in range(1, len(ids) + 1):
        if ids[n - 1] in eos:
            break
        text = tokenizer.decode(ids[:n], skip_special_tokens=False)
        if start is None and "<think>" in text:
            start = n
        thought = n - start if start is not None else 0
        if (start is not None and "</think>" not in text and len(result) < len(schedule)
                and thought >= schedule[len(result)]):
            result.append((thought, n))
        if "</think>" in text or len(result) == len(schedule):
            break
    return result


def adapt(full, probes, schedule, tokenizer, expected=None):
    """Separate provenance-bearing full/probe records, then strict online view.

    Identity and diagnostic-trunk checks run before any label-free observation
    is returned. Gold is deliberately excluded from the feature boundary.
    """
    for key in ["id", "source_group", "video_id", "dataset", "full_tokens", "token_ids", "final_answer"]:
        assert full[key] == probes[key], f"Full/probe source mismatch: {key}"
    for row in [full, probes]:
        assert row.get("online_policy") is None and row.get("exit_stage") == "final", "Need diagnostic full trunk"
    if expected is not None:
        for key in ["id", "source_group", "video_id", "dataset", "subject", "split"]:
            assert full[key] == expected[key], f"Manifest source mismatch: {key}"
        assert full["gold"] == expected["answer"]
        assert full["label_to_original"] == {k: k for k in expected["choices"]}
    cps = probes["checkpoints"]
    assert [(c["thought_tokens"], c["total_tokens"]) for c in cps] == expected_checkpoints(full, schedule, tokenizer), "Missing/duplicate/misaligned checkpoint"
    labels = list(full["label_to_original"])
    assert full["full_correct"] == (full["final_answer"] == full["gold"])
    for cp in cps:
        p = cp["neutral"]
        assert p["generated_tokens"] == 1 and p["input_tokens"] == 7, "Frozen readout/suffix count drift"
        assert isinstance(p["valid"], bool)
        assert p["answer"] in labels
        assert p["valid"] == (p["unrestricted_next_token"] in labels), "Unrestricted-vocabulary validity mismatch"
        if p["valid"]:
            assert p["answer"] == p["unrestricted_next_token"]
        q = np.asarray(p["normalized_option_probs"], float)
        assert len(q) == len(labels) and np.isfinite(q).all() and (q >= 0).all()
        assert abs(q.sum() - 1) < 1e-5
        assert all(math.isfinite(float(p[k])) for k in ["margin", "option_mass", "raw_confidence"])
    return observe({**full, "checkpoints": cps})


def probabilities(obs, learner):
    result = {}
    for t, x in features(obs).items():
        z = np.dot((np.asarray(x) - learner["scaler_mean"]) / learner["scaler_scale"],
                   learner["coefficients_standardized"]) + learner["intercept"]
        result[t] = float(1 / (1 + np.exp(-np.clip(z, -700, 700))))
    return result


def predictions(obs, frozen, policies):
    probs = probabilities(obs, frozen["learned_gates"]["current_correct"])
    return {name: replay(obs, policy, learned_scores=probs) for name, policy in policies.items()}


def assert_rejected(fn):
    try:
        fn()
    except (AssertionError, KeyError):
        return
    raise AssertionError("Synthetic invalid input unexpectedly accepted")


def completeness(rows, expected_ids, tail=False):
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate native question"
    assert set(ids) <= expected_ids, "Unknown native question"
    return set(ids) == expected_ids and not tail


def roundtrip(frozen, policies, tokenizer):
    cfg_path = ROOT / "configs/review3_policies.json"
    cfg = json.loads(cfg_path.read_text())
    paths = [ROOT / p for p in cfg["evaluation"]["paths"]]
    paired_path = OUT / "policy_paired_predictions.jsonl"
    source_paths = paths + [cfg_path, paired_path]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    rows = [r for p in paths for r in read_snapshot(p)[0]]
    paired = {(r["dataset"], r["id"]): r for r in read_snapshot(paired_path)[0]}
    assert len(rows) == len(paired) == 480
    checks = 0
    for row in rows:
        obs = adapt(row, row, frozen["schedule"], tokenizer)
        assert obs == observe(row)
        ref = paired[(row["dataset"], row["id"])]
        assert (ref["source_group"], ref["gold"], ref["full_answer"]) == (row["source_group"], row["gold"], row["final_answer"])
        values = predictions(obs, frozen, policies)
        assert set(values) == set(ref["predictions"])
        for name, pred in values.items():
            assert pred == ref["predictions"][name], f"480 roundtrip mismatch: {row['id']}/{name}"
            if name in frozen["round2_replay_policy_configs"]:
                dense = replay_dense(row, frozen["round2_replay_policy_configs"][name])
                assert (pred["answer"], pred["output"], pred["probe_input"], pred["probe_calls"], pred["checkpoint"], pred["exit"]) == (dense["answer"], dense["tokens"], dense["probe_input_tokens"], dense["probe_calls"], dense["checkpoint"], dense["stage"] == "intermediate")
            checks += 1
        poison = {**row, "gold": "POISON", "full_correct": not row["full_correct"],
                  "source_group": "POISON", "subject": "POISON", "text": "POISON"}
        assert observe(poison) == obs and features(observe(poison)) == features(obs)
    sample = rows[0]
    assert_rejected(lambda: adapt(sample, {**sample, "id": "WRONG_SOURCE"}, frozen["schedule"], tokenizer))
    assert_rejected(lambda: adapt(sample, {**sample, "source_group": "WRONG_SOURCE"}, frozen["schedule"], tokenizer))
    for cps in [sample["checkpoints"][1:], sample["checkpoints"][:-1],
                sample["checkpoints"][:2] + sample["checkpoints"][3:]]:
        assert_rejected(lambda cps=cps: adapt(sample, {**sample, "checkpoints": cps}, frozen["schedule"], tokenizer))
    ids = {"a", "b"}
    assert not completeness([], ids) and not completeness([{"id": "a"}], ids)
    assert not completeness([{"id": "a"}, {"id": "b"}], ids, tail=True)
    assert completeness([{"id": "a"}, {"id": "b"}], ids)
    assert_rejected(lambda: completeness([{"id": "a"}, {"id": "a"}], ids))
    assert_rejected(lambda: completeness([{"id": "x"}], ids))
    assert hashes == {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    return {"passed": True, "questions": 480, "policies": len(policies), "exact_prediction_matches": checks,
            "adapter_equals_original_observe": True, "standard_equals_original_replay_dense": True,
            "exported_learner_equals_paired_predictions": True,
            "gold_correctness_source_subject_text_poisoning_feature_invariance": True,
            "reject_full_probe_source_mismatch": True, "reject_missing_first_middle_last_checkpoint": True,
            "pending_empty_partial_unterminated_tail_guards": True,
            "reject_duplicate_unknown_id": True, "source_sha256": hashes}


def paired_metrics(rows, preds, baseline):
    a = np.asarray([p["answer"] == r["gold"] for r, p in zip(rows, preds)], bool)
    b = np.asarray([p["answer"] == r["gold"] for r, p in zip(rows, baseline)], bool)
    h, g = int(np.sum(b & ~a)), int(np.sum(~b & a))
    d = h + g
    return {"n": len(rows), "harms": h, "gains": g, "accuracy_delta": float(np.mean(a) - np.mean(b)),
            "mean_output_tokens_delta": float(np.mean([p["output"] - q["output"] for p, q in zip(preds, baseline)])),
            "mean_probe_input_tokens_delta": float(np.mean([p["probe_input"] - q["probe_input"] for p, q in zip(preds, baseline)])),
            "mean_probe_calls_delta": float(np.mean([p["probe_calls"] - q["probe_calls"] for p, q in zip(preds, baseline)])),
            "mcnemar_exact_p": min(1., 2 * sum(math.comb(d, k) for k in range(min(h, g) + 1)) / 2 ** d) if d else 1.}


def evaluate(rows, frozen, policies, tokenizer, manifest, runtime):
    by_id = {r["id"]: r for r in manifest["rows"]}
    model = runtime["models"]["videor1"]
    all_predictions = []
    for row in rows:
        assert row["profile"] == "native" and row["model_input_gold_redacted"] is True
        assert row["model_id"] == model["id"] and row["model_revision"] == model["revision"]
        assert row["manifest_sha256"] == sha(ROOT / "configs/review3_nextqa.json")
        assert row["protocol_sha256"] == sha(ROOT / "configs/review3_nextqa_runtime.json")
        assert row["scoring_version"] == "v4_case_sensitive_option_markers"
        assert regrade_mcq(row)["final_answer"] == row["final_answer"]
        obs = adapt(row, row, frozen["schedule"], tokenizer, expected=by_id[row["id"]])
        all_predictions.append(predictions(obs, frozen, policies))
    table = []
    for group in ["pooled", "causal", "temporal", "descriptive"]:
        indexes = [i for i, r in enumerate(rows) if group == "pooled" or r["subject"] == group]
        subset = [rows[i] for i in indexes]
        assert len(subset) == (180 if group == "pooled" else 60)
        for name, policy in policies.items():
            preds = [all_predictions[i][name] for i in indexes]
            value = {"group": group, "policy": policy, **metrics(subset, preds)}
            value["paired_vs_full"] = paired_metrics(subset, preds, [all_predictions[i]["full"] for i in indexes])
            value["paired_vs_vmap"] = paired_metrics(subset, preds, [all_predictions[i]["vmap_margin075"] for i in indexes])
            table.append(value)
    paired_rows = [{"id": r["id"], "source_group": r["source_group"], "dataset": r["dataset"],
                    "subject": r["subject"], "gold": r["gold"], "full_answer": r["final_answer"],
                    "predictions": p} for r, p in zip(rows, all_predictions)]
    return table, paired_rows


def csv_text(table):
    flat = []
    for value in table:
        item = {"group": value["group"], "policy_name": value["policy"]["name"]}
        item.update({k: v for k, v in value.items() if isinstance(v, (int, float))})
        for base in ["full", "vmap"]:
            item.update({f"paired_vs_{base}_{k}": v for k, v in value[f"paired_vs_{base}"].items()})
        flat.append(item)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
    return stream.getvalue()


def main():
    started = time.perf_counter()
    frozen, policies = frozen_policies()
    runtime, manifest = load_frozen()
    assert manifest["target_tuning"] is False and manifest["checkpoints"] == frozen["schedule"]
    expected = {r["id"] for r in manifest["rows"]}
    assert len(manifest["rows"]) == len(expected) == len({r["source_group"] for r in manifest["rows"]}) == 180
    assert Counter(r["subject"] for r in manifest["rows"]) == {"causal": 60, "temporal": 60, "descriptive": 60}
    tokenizer_path = Path(runtime["models"]["videor1"]["processor_path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    source_paths = [Path(__file__), FROZEN, ROOT / "scripts/analyze_review3_policies.py",
                    ROOT / "scripts/round2_policy.py", ROOT / "scripts/common.py",
                    ROOT / "scripts/run_review3_nextqa.py", ROOT / "configs/review3_nextqa.json",
                    ROOT / "configs/review3_nextqa_runtime.json", ROOT / "configs/review3_scoring_amendment.json"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    audit = {"cpu_only": True, "no_gpu_framework_imported": True,
             "no_target_fitting_or_threshold_selection": True, "continuation_benefit": "closed_in_development",
             "source_sha256": hashes, "tokenizer_sha256": sha(tokenizer_path),
             "roundtrip_480": roundtrip(frozen, policies, tokenizer), "command": COMMAND}
    rows, snapshot = read_snapshot(NATIVE)
    complete = completeness(rows, expected, snapshot["unterminated_tail"])
    common = {"schema_version": 1, "complete": complete, "status": "complete" if complete else "pending",
              "n": len(rows), "expected": 180, "updated_at": time.time(), "command": COMMAND,
              "native_source": snapshot, "source_sha256": hashes, "policy_names": list(policies),
              "scope": "Project-new fixed NExTQA test subset; no target fitting. Released checkpoint was exposed to NExTQA training data; model-unseen status cannot be guaranteed. Not a full-benchmark score.",
              "token_accounting": "Output = executed trunk total_tokens (or full_tokens fallback) + one readout token per executed probe. Probe input = seven suffix tokens per executed probe; reported separately. No latency/FLOPs claim.",
              "selection": "14 already-frozen standard anchors plus development-frozen current_correct learner threshold .55; no target policy ranking or threshold sweep."}
    if complete:
        rows.sort(key=lambda r: next(i for i, m in enumerate(manifest["rows"]) if m["id"] == r["id"]))
        table, paired = evaluate(rows, frozen, policies, tokenizer, manifest, runtime)
        common["table"] = table
        common["scoring_versions"] = sorted({r["scoring_version"] for r in rows})
        common["audit_passed"] = True
        assert snapshot["sha256"] == sha(NATIVE), "Native source changed during complete replay"
        atomic_text(CSV, csv_text(table))
        atomic_text(PREDICTIONS, "".join(json.dumps(p, ensure_ascii=False, allow_nan=False) + "\n" for p in paired))
        common["artifacts_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in [CSV, PREDICTIONS]}
    else:
        common["pending_reason"] = "Awaiting all 180 fixed native full-plus-dense-probe records; no partial quality or cost aggregates are published."
        # Remove stale tables when the source is replaced with an incomplete file.
        for path in [CSV, PREDICTIONS]:
            path.unlink(missing_ok=True)
    assert hashes == {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    assert "torch" not in sys.modules, "CPU-only analyzer unexpectedly imported a GPU framework"
    audit.update(passed=True, native_source=snapshot, complete=complete, native_records=len(rows),
                 full_180_validation="passed" if complete else "pending",
                 partial_metrics_withheld=not complete, elapsed_seconds=time.perf_counter() - started)
    save(AUDIT, audit)
    common["audit_sha256"] = sha(AUDIT)
    save(SUMMARY, common)  # Last atomic publication is the completion marker.
    print(json.dumps({"complete": complete, "status": common["status"], "n": len(rows),
                      "expected": 180, "audit_passed": True, "summary": str(SUMMARY.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
