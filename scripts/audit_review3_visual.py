"""CPU-only visual-pilot fidelity audit; raw traces are never rewritten.

Run without arguments after collection (safe while collection is pending).
--selfcheck exercises comparisons in memory and writes no synthetic results.
--publish-ready publishes the supervisor interface after successful selfcheck.
"""
import argparse
import ast
import collections
import hashlib
import json
import os
from pathlib import Path
import time

# Hide GPUs before importing any processor dependency. No model is loaded.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

from common import ROOT, atomic_json, permute, prompt_for, regrade_mcq, stable_hash

OUT = ROOT / "results/review3"
CONFIG = ROOT / "configs/review3_visual_pilot.json"
REFERENCE = ROOT / "results/round2/videor1_f32__holdout.jsonl"
FIELDS = ["frame_shape", "fps", "timestamps", "video_grid_thw", "prompt_tokens",
          "final_answer", "full_tokens", "token_ids"]
VERSION = "v4_case_sensitive_option_markers"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(path):
    """Hash exactly the bytes parsed, ignoring a live incomplete final line."""
    data = Path(path).read_bytes() if Path(path).exists() else b""
    tail = bool(data and not data.endswith(b"\n"))
    kept = data[:data.rfind(b"\n") + 1] if tail else data
    return [json.loads(x) for x in kept.splitlines() if x.strip()], {
        "path": str(path), "snapshot_sha256": digest(data),
        "complete_lines_sha256": digest(kept), "snapshot_bytes": len(data),
        "ignored_incomplete_tail": tail}


def compare_intact(row, ref):
    a, b = regrade_mcq(row), regrade_mcq(ref)
    fields = {k: row.get(k) == ref.get(k) and k in row and k in ref for k in FIELDS}
    fields["v4_final_answer"] = a["final_answer"] == b["final_answer"]
    mismatch = [k for k, ok in fields.items() if not ok]
    first = next((i for i, (x, y) in enumerate(zip(row["token_ids"], ref["token_ids"])) if x != y), None)
    if first is None and len(row["token_ids"]) != len(ref["token_ids"]):
        first = min(len(row["token_ids"]), len(ref["token_ids"]))
    return {"id": row["id"], "fields_exact": fields, "mismatch_layers": mismatch,
            "exact_replay": not mismatch, "first_token_mismatch_index": first,
            "reference_tokens": ref["full_tokens"], "visual_tokens": row["full_tokens"],
            "reference_raw_answer": ref["final_answer"], "visual_raw_answer": row["final_answer"],
            "reference_v4_answer": b["final_answer"], "visual_v4_answer": a["final_answer"],
            "answer_equal_but_token_mismatch": fields["v4_final_answer"] and not fields["token_ids"]}


def selfcheck():
    refs, _ = snapshot(REFERENCE)
    assert refs and all(regrade_mcq(r)["scoring_version"] == VERSION and compare_intact(r, r)["exact_replay"] for r in refs)
    r = refs[0]
    assert compare_intact(r, r)["exact_replay"]
    bad = {**r, "token_ids": list(r["token_ids"])}
    bad["token_ids"][5] += 1
    got = compare_intact(bad, r)
    assert not got["exact_replay"] and got["answer_equal_but_token_mismatch"]
    assert got["mismatch_layers"] == ["token_ids"] and got["first_token_mismatch_index"] == 5
    for field in FIELDS[:-1]:
        assert field in compare_intact({**r, field: None}, r)["mismatch_layers"]
    # A full-schema synthetic triple exists only in memory; never publish its scores.
    triple = [{**r, "condition": c, "forced_prefix_tokens": 0,
               "forced_prefix_text": None, "independently_generated_prefix": True}
              for c in ["intact", "temporal_pair_shuffle", "matched_replacement"]]
    assert len({(x["id"], x["condition"]) for x in triple}) == 3
    assert all(regrade_mcq(x)["scoring_version"] == VERSION for x in triple)
    return {"passed": True, "real_reference_rows_checked": len(refs),
            "synthetic_results_saved": False,
            "checks": ["reference_identity", "token_mismatch_same_answer_is_not_exact",
                       "all_comparison_layers_detect_changes", "in_memory_full_schema_triple", "v4_scoring"]}


def audit():
    from PIL import Image
    from transformers import AutoProcessor
    import torch
    torch.set_num_threads(4)
    c = json.loads(CONFIG.read_text())
    manifest_path = OUT / "visual_manifest.json"
    ready_path = OUT / "visual_frames_ready.json"
    test_path = OUT / "visual_selftest.json"
    m, ready, test = [json.loads(p.read_text()) for p in [manifest_path, ready_path, test_path]]
    traces_path = Path(c["storage"]) / "traces.jsonl"
    raw, trace_snapshot = snapshot(traces_path)
    refs, ref_snapshot = snapshot(REFERENCE)
    expected = {(r["id"], condition) for r in m["rows"] for condition in c["conditions"]}
    counts = collections.Counter((r["id"], r["condition"]) for r in raw)
    index = {(r["id"], r["condition"]): r for r in raw}
    cache = {(r["id"], r["condition"]): r for r in ready["records"]}
    ref_index = {r["id"]: r for r in refs}
    errors, differences, cache_audit, processor_audit, prefixes, probe_replay = [], [], [], [], [], []

    def require(ok, layer, source_id=None, condition=None, detail=None):
        if not ok:
            errors.append({"layer": layer, "id": source_id, "condition": condition, "detail": detail})

    require(m["config_sha256"] == sha(CONFIG), "manifest_config_hash")
    require(ready["manifest_sha256"] == sha(manifest_path), "frames_manifest_hash")
    require(len(m["rows"]) == m["n_sources"] == 24 and len(expected) == m["n_condition_runs"] == 72,
            "frozen_sample_size")
    require(set(cache) == expected and len(ready["records"]) == len(expected), "cache_keys")
    require(all(n == 1 for n in counts.values()), "duplicate_trace_keys", detail=[list(k) for k, n in counts.items() if n != 1])
    require(not set(index) - expected, "unexpected_trace_keys", detail=[list(k) for k in set(index) - expected])
    for field in ["actual_processor_checked", "pair_permutation_survives_processor_exactly",
                  "all_condition_prompt_token_schedules_equal", "cpu_only"]:
        require(test.get(field) is True, "prior_processor_selftest:" + field)
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    c1 = json.loads((ROOT / "configs/round1.json").read_text())
    model = c2["models"]["videor1"]
    processor = AutoProcessor.from_pretrained(model["processor_path"], local_files_only=True)
    tokenizer = processor.tokenizer
    runtime = ROOT / "scripts/round2_runtime.py"
    instruction = next(ast.literal_eval(node.value) for node in ast.parse(runtime.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VIDEO_R1_INSTRUCTION" for t in node.targets))
    # Source inspection supports provenance, but does not claim runtime attestation.
    runner_text = (ROOT / "scripts/review3_visual_pilot.py").read_text()
    source_provenance = {
        "runner_collects_each_condition_from_question": "record = runner.collect(permute(row, 0))" in runner_text,
        "condition_set_before_collect": "runner.condition = condition\n            record = runner.collect" in runner_text,
        "runtime_initializes_generated_from_forced_prefix": "generated = list(forced_prefix)" in runtime.read_text(),
        "interpretation": "Static source plus zero forced-prefix fields and token-decoded prefix checks; identical natural prefixes alone cannot prove copying or independence."}
    for key, ok in source_provenance.items():
        if isinstance(ok, bool):
            require(ok, "prefix_source:" + key)
    frame_hashes = {}
    probe_counts = {cond: {"collected": 0, "available": 0, "valid": 0, "missing_ids": [], "invalid_ids": []} for cond in c["conditions"]}
    for row in m["rows"]:
        sid = row["id"]
        require(sid in ref_index, "missing_original_reference", sid)
        key = stable_hash(f"{row['video_id']}:{c['frames']}:{c['max_pixels']}:{c['min_pixels']}")[:24]
        original_cache = Path(c1["storage"]) / "frames" / (key + ".npz")
        require(original_cache.exists(), "original_frame_cache_missing", sid)
        with np.load(cache[(sid, "intact")]["path"]) as data:
            target = data["frames"].copy()
            target_fps = float(data["fps"])
            target_times = data["timestamps"].tolist()
        if original_cache.exists():
            with np.load(original_cache) as old:
                require(np.array_equal(old["frames"], target), "original_cache_pixels", sid)
                require(float(old["fps"]) == target_fps and old["timestamps"].tolist() == target_times, "original_cache_timing", sid)
            frame_hashes[str(original_cache)] = sha(original_cache)
        text = prompt_for(permute(row, 0)).replace("Put your final answer in \\boxed{}.", "") + "\n" + instruction
        prompt = processor.apply_chat_template([{"role": "user", "content": [{"type": "video", "video": "local"}, {"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True)
        baseline_ids = baseline_grid = baseline_pixels = None
        for condition in c["conditions"]:
            item = cache[(sid, condition)]
            path = Path(item["path"])
            file_sha = sha(path)
            frame_hashes[str(path)] = file_sha
            with np.load(path) as data:
                frames, fps, times = data["frames"], float(data["fps"]), data["timestamps"].tolist()
            pixel_sha = digest(frames.tobytes())
            require(file_sha == item["sha256"], "frozen_cache_file_sha256", sid, condition)
            require(pixel_sha == item["pixel_sha256"], "frozen_cache_pixel_sha256", sid, condition)
            require(list(frames.shape) == item["shape"] == list(target.shape), "cache_shape", sid, condition)
            require(fps == item["fps"] == target_fps and times == target_times, "cache_timing_slots", sid, condition)
            if condition == "temporal_pair_shuffle":
                order = item["temporal_pair_permutation"]
                require(sorted(order) == list(range(len(frames))) and all(order[i] // 2 != i // 2 for i in range(len(frames)))
                        and all(order[i+1] == order[i] + 1 for i in range(0, len(frames), 2)), "pair_derangement", sid, condition)
                require(np.array_equal(frames, target[order]), "shuffle_pixel_mapping", sid, condition)
            elif condition == "matched_replacement":
                donor_id = row["replacement_id"]
                require(item["replacement_id"] == donor_id, "frozen_donor_identity", sid, condition)
                donor_row = next(x for x in m["rows"] if x["id"] == donor_id)
                require(donor_row["dataset"] == row["dataset"] and donor_row["source_group"] != row["source_group"], "donor_different_source_same_dataset", sid, condition)
                with np.load(cache[(donor_id, "intact")]["path"]) as data:
                    donor = data["frames"]
                if len(donor) != len(target):
                    donor = donor[np.linspace(0, len(donor)-1, len(target)).round().astype(int)]
                replacement = np.stack([np.asarray(Image.fromarray(f).resize((target.shape[2], target.shape[1]), Image.Resampling.BICUBIC)) for f in donor])
                require(np.array_equal(frames, replacement), "donor_pixel_mapping", sid, condition)
            if condition != "intact":
                require(not np.array_equal(frames, target), "perturbed_pixels_changed", sid, condition)
            x = processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], fps=fps, do_resize=False, return_tensors="pt")
            ids, grid = x.input_ids.tolist(), x.video_grid_thw.tolist()
            if baseline_ids is None:
                baseline_ids, baseline_grid = ids, grid
                baseline_pixels = x.pixel_values_videos.clone()
            require(ids == baseline_ids and grid == baseline_grid, "all_condition_prompt_ids_grid", sid, condition)
            if condition != "intact":
                require(not torch.equal(x.pixel_values_videos, baseline_pixels), "processed_pixels_changed", sid, condition)
            if condition == "temporal_pair_shuffle":
                pairs = np.asarray(item["temporal_pair_permutation"])[::2] // 2
                n = baseline_pixels.shape[0]
                permuted = baseline_pixels.reshape(len(pairs), n // len(pairs), -1)[pairs].reshape_as(baseline_pixels)
                require(torch.equal(permuted, x.pixel_values_videos), "processor_pair_permutation_exact", sid, condition)
            cache_audit.append({"id": sid, "condition": condition, "file_sha256": file_sha, "pixel_sha256": pixel_sha})
            processor_audit.append({"id": sid, "condition": condition, "prompt_sha256": digest(prompt.encode()),
                                    "input_ids_sha256": digest(json.dumps(ids).encode()),
                                    "processed_pixel_sha256": digest(x.pixel_values_videos.numpy().tobytes()),
                                    "prompt_tokens": len(ids[0]), "video_grid_thw": grid})
            r = index.get((sid, condition))
            if r is None:
                continue
            require(r.get("protocol_sha256") == sha(CONFIG) and r.get("manifest_sha256") == sha(manifest_path), "trace_protocol_hashes", sid, condition)
            require(r.get("frame_file_sha256") == file_sha, "trace_frame_file_hash", sid, condition)
            for field, expected_value in {"frame_shape": list(frames.shape), "fps": fps, "timestamps": times,
                                           "prompt_tokens": len(ids[0]), "video_grid_thw": grid,
                                           "model_id": model["id"], "model_revision": model["revision"],
                                           "id": sid, "video_id": row["video_id"], "source_group": row["source_group"],
                                           "dataset": row["dataset"], "gold": permute(row, 0)["answer"], "shift": 0,
                                           "replacement_id": row["replacement_id"] if condition == "matched_replacement" else None}.items():
                require(r.get(field) == expected_value, "trace:" + field, sid, condition)
            require(r.get("independently_generated_prefix") is True and r.get("forced_prefix_tokens") == 0
                    and r.get("forced_prefix_text") is None and r.get("online_policy") is None, "no_forced_or_transferred_prefix", sid, condition)
            require(r["full_tokens"] == len(r["token_ids"]), "generated_token_count", sid, condition)
            require(tokenizer.decode(r["token_ids"], skip_special_tokens=False) == r["text"], "token_ids_decode_full_text", sid, condition)
            require(regrade_mcq(r)["scoring_version"] == VERSION, "v4_scoring", sid, condition)
            cp = r["checkpoints"]
            require(len(cp) <= 1 and all(p["thought_tokens"] == c["checkpoint"] for p in cp), "probe128_only", sid, condition)
            thought_start = expected_cp_tokens = None
            for i in range(1, len(r["token_ids"]) + 1):
                prefix = tokenizer.decode(r["token_ids"][:i], skip_special_tokens=False)
                if "</think>" in prefix:
                    break
                if thought_start is None and "<think>" in prefix:
                    thought_start = i
                if thought_start is not None and i - thought_start >= c["checkpoint"]:
                    expected_cp_tokens = i
                    break
            require(bool(cp) == (expected_cp_tokens is not None), "probe_availability_from_own_tokens", sid, condition)
            pc = probe_counts[condition]
            pc["collected"] += 1
            pc["available"] += bool(cp)
            pc["valid"] += bool(cp and cp[0]["neutral"]["valid"])
            if not cp:
                pc["missing_ids"].append(sid)
            elif not cp[0]["neutral"]["valid"]:
                pc["invalid_ids"].append(sid)
            for p in cp:
                prefix = tokenizer.decode(r["token_ids"][:p["total_tokens"]], skip_special_tokens=False)
                require(prefix[-700:] == p["prefix_tail"] and "</think>" not in prefix, "probe_prefix_from_own_generated_tokens", sid, condition)
                require(p["total_tokens"] == expected_cp_tokens, "probe128_token_position", sid, condition)
                q = p["neutral"]
                probs, normalized = np.asarray(q["option_probs"]), np.asarray(q["normalized_option_probs"])
                require(len(probs) == len(row["choices"]) == len(normalized) and np.isfinite(probs).all()
                        and np.isfinite(normalized).all() and (probs >= 0).all() and (probs <= 1).all(), "probe_probabilities_schema", sid, condition)
                require(np.allclose(normalized, probs / probs.sum(), atol=2e-6, rtol=2e-5)
                        and np.isclose(q["option_mass"], probs.sum(), atol=1e-8), "probe_normalization", sid, condition)
                answer = "ABCDE"[int(probs.argmax())]
                order = np.argsort(-probs, kind="stable")
                require(q["answer"] == answer and np.isclose(q["raw_confidence"], probs.max(), atol=1e-8)
                        and np.isclose(q["margin"], normalized[order[0]] - normalized[order[1]], atol=1e-8), "probe_choice_confidence_margin", sid, condition)
                require(q["valid"] == (q["unrestricted_next_token"] == answer), "probe_valid_letter", sid, condition)
                require(q["input_tokens"] == len(tokenizer.encode(c["probe_suffix"], add_special_tokens=False))
                        and q["generated_tokens"] == 1, "probe_suffix_budget", sid, condition)
                prefixes.append({"id": sid, "condition": condition, "prefix_tokens": p["total_tokens"],
                                 "prefix_token_ids_sha256": digest(json.dumps(r["token_ids"][:p["total_tokens"]]).encode()),
                                 "prefix_matches_original_reference_tokens": r["token_ids"][:p["total_tokens"]] == ref_index[sid]["token_ids"][:p["total_tokens"]]})
            if condition == "intact" and sid in ref_index:
                differences.append(compare_intact(r, ref_index[sid]))
                original_probe = [p for p in ref_index[sid]["checkpoints"] if p["thought_tokens"] == c["checkpoint"]]
                current_probe = cp[0]["neutral"] if cp else None
                old_probe = original_probe[0]["neutral"] if original_probe else None
                probe_replay.append({"id": sid, "visual_available": bool(cp), "reference_available": bool(original_probe),
                                     "visual_valid": current_probe["valid"] if current_probe else None,
                                     "reference_valid": old_probe["valid"] if old_probe else None,
                                     "visual_answer": current_probe["answer"] if current_probe else None,
                                     "reference_answer": old_probe["answer"] if old_probe else None,
                                     "max_abs_option_probability_difference": float(np.max(np.abs(np.asarray(current_probe["option_probs"]) - np.asarray(old_probe["option_probs"])))) if current_probe and old_probe else None,
                                     "interpretation": "Probe numeric differences are reported separately from full-trajectory exact replay."})
    complete_ids = [r["id"] for r in m["rows"] if all((r["id"], cond) in index for cond in c["conditions"])]
    complete = set(index) == expected and all(n == 1 for n in counts.values()) and len(complete_ids) == 24
    mismatches = [r for r in differences if not r["exact_replay"]]
    source_paths = [CONFIG, manifest_path, ready_path, test_path, REFERENCE, Path(__file__),
                    ROOT / "scripts/common.py", ROOT / "scripts/review3_visual_pilot.py", runtime,
                    ROOT / "scripts/run_round1.py", ROOT / "configs/round1.json", ROOT / "configs/round2.json"]
    for optional in [OUT / "visual_runtime_amendment.json", ROOT / "configs/review3_scoring_amendment.json"]:
        if optional.exists():
            source_paths.append(optional)
    processor_hashes = {str(p): sha(p) for p in Path(model["processor_path"]).iterdir()
                        if p.is_file() and p.suffix in {".json", ".txt", ".jinja"}}
    regrading_changes = []
    for origin, values in [("visual_snapshot", raw), ("original_selected_references", [r for r in refs if r["id"] in {x["id"] for x in m["rows"]}])]:
        for r in values:
            new = regrade_mcq(r)
            if new["final_answer"] != r["final_answer"] or new["full_correct"] != r["full_correct"]:
                regrading_changes.append({"origin": origin, "id": r["id"], "condition": r.get("condition"),
                                          "raw_final_answer": r["final_answer"], "v4_final_answer": new["final_answer"],
                                          "raw_full_correct": r["full_correct"], "v4_full_correct": new["full_correct"]})
    return {"status": "pending" if not complete else ("failed" if errors else ("complete_with_replay_differences" if mismatches else "complete_pass")),
            "complete": complete, "cpu_only": True, "scoring_version": VERSION,
            "generated_at": time.time(), "expected_sources": 24, "expected_condition_runs": 72,
            "observed_condition_runs": len(raw), "complete_source_triples": len(complete_ids),
            "missing_condition_keys": [list(k) for k in sorted(expected - set(index))],
            "publication_eligible_as_complete_group": complete and not errors,
            "exact_intact_replay_all24": complete and len(differences) == 24 and not mismatches,
            "intact_comparisons_observed": differences, "replay_differences": mismatches,
            "validation_error_count": len(errors), "validation_errors": errors,
            "probe128_availability_observed_only": probe_counts,
            "intact_probe128_reference_comparison": probe_replay,
            "v4_regrading_changes": regrading_changes,
            "source_provenance": source_provenance, "own_prefix_audit": prefixes,
            "cache_audit": cache_audit, "processor_audit": processor_audit,
            "source_sha256": {str(p): sha(p) for p in source_paths},
            "frame_cache_sha256": frame_hashes, "processor_source_sha256": processor_hashes,
            "raw_snapshot": trace_snapshot, "reference_snapshot": ref_snapshot,
            "raw_outputs_modified": False, "scores_published": False,
            "limitations": ["Pending observations are fidelity checks only and are never full-pilot scores.",
                            "Perturbed agreement with original labels is not task accuracy or evidence of useful grounding.",
                            "Original traces retain prompt token count and grid, but not full input token IDs; reconstructed three-condition input IDs are checked exactly.",
                            "Token equality and answer equality are separate; answer equality never excuses a token mismatch.",
                            "Static current-source provenance and trace flags are not an independent dynamic execution attestation."]}


def write_report(result):
    atomic_json(OUT / "visual_fidelity.json", result)
    lines = ["# Visual pilot fidelity audit", "", f"Status: **{result['status']}**. CPU only; raw outputs preserved; scoring {VERSION}.", "",
             f"Observed {result['observed_condition_runs']}/72 runs and {result['complete_source_triples']}/24 complete triples. No experiment scores are published by this auditor.", "",
             f"Validation errors: {result['validation_error_count']}. Exact intact replay of all 24: {result['exact_intact_replay_all24']}.", "",
             "Intact comparisons below are observed-record fidelity checks, including while the complete pilot is pending.", "",
             "| ID | Exact replay | Mismatch layers | Tokens visual/reference | Answer visual/reference (v4) |", "|---|---|---|---|---|"]
    for r in result["intact_comparisons_observed"]:
        lines.append(f"| {r['id']} | {r['exact_replay']} | {', '.join(r['mismatch_layers']) or 'none'} | {r['visual_tokens']}/{r['reference_tokens']} | {r['visual_v4_answer']}/{r['reference_v4_answer']} |")
    lines.extend(["", "Probe128 observed-only availability (collected / available / valid):", ""])
    for condition, r in result["probe128_availability_observed_only"].items():
        lines.append(f"- {condition}: {r['collected']} / {r['available']} / {r['valid']}; missing IDs {r['missing_ids']}; invalid IDs {r['invalid_ids']}.")
    lines.extend(["", "Validation errors:", "", "```json", json.dumps(result["validation_errors"], ensure_ascii=False, indent=2), "```", ""])
    numeric = [r["max_abs_option_probability_difference"] for r in result["intact_probe128_reference_comparison"] if r["max_abs_option_probability_difference"] is not None]
    lines.extend([f"V4 regrading changes: {len(result['v4_regrading_changes'])}; raw values and changed IDs are retained in the JSON.", "",
                  f"Maximum observed intact-vs-reference probe128 option-probability difference: {max(numeric) if numeric else None}. Per-ID probe availability, validity and answers are retained in the JSON.", ""])
    lines.extend("- " + x for x in result["limitations"])
    (OUT / "visual_fidelity.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--publish-ready", action="store_true")
    args = parser.parse_args()
    check = selfcheck()
    if args.selfcheck:
        print(json.dumps(check))
    else:
        result = audit()
        write_report(result)
        print(json.dumps({k: result[k] for k in ["status", "complete", "observed_condition_runs", "complete_source_triples", "validation_error_count", "exact_intact_replay_all24"]}))
        if result["validation_error_count"]:
            raise SystemExit(1)
    if args.publish_ready:
        atomic_json(OUT / "visual_fidelity_auditor_ready.json", {
            "ready": True, "cpu_only": True, "script": "scripts/audit_review3_visual.py",
            "script_sha256": sha(Path(__file__)), "selfcheck": check,
            "command": ["/tmp/tekai324_deer/env/bin/python", "scripts/audit_review3_visual.py"],
            "completion_gate": "72 unique frozen conditions and 24 complete triples; pending is never a full result",
            "output": "results/review3/visual_fidelity.json", "updated_at": time.time()})


if __name__ == "__main__":
    main()
