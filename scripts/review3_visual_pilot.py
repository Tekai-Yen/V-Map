"""Finite native Video-R1 visual diagnostic. prepare/selftest/status are CPU-only."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from common import ROOT, atomic_json, label_dependent, permute, read_jsonl, regrade_mcq, repair_incomplete_tail, stable_hash

OUT = ROOT / "results/review3"
CONFIG = ROOT / "configs/review3_visual_pilot.json"
MANIFEST = OUT / "visual_manifest.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mm_source(row):
    u = urlparse(row.get("youtube_url", ""))
    return parse_qs(u.query).get("v", [u.path.strip("/")])[0] or row["video"]


def metadata_and_exposure():
    """Selection reads identity fields only; outcome values never enter selection."""
    import pyarrow.parquet as pq
    base = Path("/tmp/tekai324_deer/data")
    raw_mm = json.loads((base / "mmvu_validation.json").read_text())
    raw_temp = pq.read_table(base / "tempcompass/questions.parquet").to_pylist()
    ids, groups, videos, temp_sources = set(), set(), set(), set()
    inputs = []

    def visit(x):
        if isinstance(x, dict):
            for key, dest in [("id", ids), ("source_group", groups), ("video_id", videos)]:
                if isinstance(x.get(key), str):
                    dest.add(x[key])
            if "tempcompass" in str(x.get("video_path", "")):
                temp_sources.update(re.findall(r"\d{7,}", x["video_path"]))
            for value in x.values():
                if isinstance(value, (dict, list)):
                    visit(value)
        elif isinstance(x, list):
            for value in x:
                visit(value)

    paths = sorted(list((ROOT / "configs").glob("*.json")) +
                   list((ROOT / "results").rglob("*.json")) +
                   list((ROOT / "results").rglob("*.jsonl")))
    for path in paths:
        if path.name.startswith("visual_") or path == CONFIG:
            continue
        inputs.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        if path.suffix == ".jsonl":
            for line in path.read_text().splitlines():
                try:
                    visit(json.loads(line))
                except json.JSONDecodeError:
                    # A concurrently written final partial record is not exposed.
                    if line != path.read_text().splitlines()[-1]:
                        raise
        else:
            visit(json.loads(path.read_text()))
    used_mm = {mm_source(r) for r in raw_mm if r["id"] in ids or
               stable_hash(r["video"])[:20] in videos or
               stable_hash("mmvu_source:" + mm_source(r))[:20] in groups}
    mm, temp = [], []
    for r in raw_mm:
        group = stable_hash("mmvu_source:" + mm_source(r))[:20]
        path = base / "mmvu" / unquote(r["video"].split("/resolve/main/")[1])
        if r["question_type"] != "multiple-choice" or label_dependent(r) or not path.exists():
            continue
        mm.append({"id": r["id"], "video_id": stable_hash(r["video"])[:20],
                   "video_path": str(path), "video_url": r["video"], "source_group": group,
                   "original_source": mm_source(r), "dataset": "mmvu", "subject": r["metadata"]["subject"],
                   "question": r["question"], "choices": r["choices"], "answer": r["answer"],
                   "previously_exposed_source": mm_source(r) in used_mm})
    # Recover every stock ID from exposed question/clip IDs, including concatenations.
    for i, r in enumerate(raw_temp):
        vid = stable_hash("tempcompass:" + r["video_id"])[:20]
        sources = set(re.findall(r"\d{7,}", r["video_id"]))
        if f"tempcompass_{i}" in ids or vid in videos or any(
                stable_hash("tempcompass_source:" + s)[:20] in groups for s in sources):
            temp_sources.update(sources)
    for i, r in enumerate(raw_temp):
        sources = set(re.findall(r"\d{7,}", r["video_id"]))
        path = base / "tempcompass/videos/videos" / (r["video_id"] + ".mp4")
        if len(sources) != 1 or not path.exists():
            continue
        source = next(iter(sources))
        parts = re.split(r"(?m)^([A-E])\.\s*", r["question"])
        row = {"id": f"tempcompass_{i}", "video_id": stable_hash("tempcompass:" + r["video_id"])[:20],
               "video_path": str(path), "source_group": stable_hash("tempcompass_source:" + source)[:20],
               "original_source": source, "dataset": "tempcompass", "subject": r["dim"],
               "question": parts[0].strip(), "choices": {parts[j]: parts[j+1].strip() for j in range(1, len(parts), 2)},
               "answer": r["answer"][0], "previously_exposed_source": source in temp_sources}
        if not label_dependent(row):
            temp.append(row)
    audit = {"scanned_identity_inputs": inputs,
             "raw_metadata_sha256": {"mmvu": sha(base / "mmvu_validation.json"),
                                       "tempcompass": sha(base / "tempcompass/questions.parquet")},
             "used_mmvu_original_sources": len(used_mm), "used_tempcompass_stock_sources": len(temp_sources),
             "local_eligible_unused_sources": {d: len({r["source_group"] for r in rows if not r["previously_exposed_source"]})
                                               for d, rows in [("mmvu", mm), ("tempcompass", temp)]},
             "selection_uses_outcomes": False,
             "scope": "All identity-bearing local configs and results at freeze time; outside-workspace exposure is not knowable."}
    return mm, temp, audit


def stratified(rows, count, seed):
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[row["subject"]].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda r: stable_hash(f"{seed}:{r['id']}"))
    selected, used = [], set()
    while len(selected) < count:
        progress = False
        for subject in sorted(buckets):
            while buckets[subject]:
                row = buckets[subject].pop(0)
                if row["source_group"] in used:
                    continue
                selected.append(row)
                used.add(row["source_group"])
                progress = True
                break
            if len(selected) == count:
                break
        if not progress:
            raise RuntimeError(f"Only {len(selected)} independent local sources, requested {count}")
    return selected


def pair_permutation(n, key):
    """Permute two-frame native temporal patches; every pair changes position."""
    if n % 2 or n < 4:
        raise ValueError("Need an even frame count >=4")
    rng = np.random.default_rng(int(stable_hash(key)[:16], 16))
    pairs = np.arange(n // 2)
    for _ in range(1000):
        order = rng.permutation(pairs)
        if np.all(order != pairs):
            return np.stack([2 * order, 2 * order + 1], axis=1).ravel()
    raise RuntimeError("Could not draw deterministic pair derangement")


def prepare(c):
    store = Path(c["storage"])
    (store / "frames").mkdir(parents=True, exist_ok=True)
    (store / "logs").mkdir(exist_ok=True)
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        if manifest["config_sha256"] != sha(CONFIG):
            raise RuntimeError("Frozen protocol changed")
    else:
        mm, temp, audit = metadata_and_exposure()
        unused = [r for r in mm + temp if not r["previously_exposed_source"]]
        if sum(audit["local_eligible_unused_sources"].values()) >= c["minimum_fresh_sources"]:
            rows = stratified(unused, c["target_sources"], c["seed"])
            mode = "fresh_local_sources_exploratory_pilot"
        else:
            prior = json.loads((ROOT / "configs/round2_manifest.json").read_text())
            prior_ids = {r["id"] for r in prior["mmvu_holdout"] + prior["tempcompass_holdout"]}
            rows = []
            for candidates in [mm, temp]:
                rows += stratified([r for r in candidates if r["id"] in prior_ids],
                                   c["sources_per_dataset_if_existing"], c["seed"])
            mode = "descriptive_existing_source_mechanistic_pilot"
        for row in rows:
            row["split"] = mode
        # Prefer a different source in the identical task stratum; otherwise use
        # another source from the same dataset. Gold/predictions never considered.
        for row in rows:
            donors = [r for r in rows if r["dataset"] == row["dataset"] and r["source_group"] != row["source_group"]]
            matched = [r for r in donors if r["subject"] == row["subject"]]
            donor = min(matched or donors, key=lambda r: stable_hash(f"{c['seed']}:{row['id']}:{r['id']}"))
            row["replacement_id"] = donor["id"]
            row["replacement_same_subject"] = bool(matched)
        manifest = {"frozen_at": time.time(), "config_sha256": sha(CONFIG), "mode": mode, "rows": rows,
                    "selection_audit": audit, "n_sources": len(rows), "n_condition_runs": len(rows) * len(c["conditions"]),
                    "strata": dict(collections.Counter(r["dataset"] + ":" + r["subject"] for r in rows)),
                    "prefix_policy": "Generate each condition from scratch. No teacher-forcing or cross-video prefix transfer."}
        atomic_json(MANIFEST, manifest)
    # Imports load the existing CPU frame decoder; no runner/model/CUDA is created.
    from run_round1 import get_frames
    from PIL import Image
    frames = {}
    for row in manifest["rows"]:
        frames[row["id"]] = get_frames(row, {**c, "storage": str(store)})
    ready = []
    for row in manifest["rows"]:
        original, fps, timestamps = frames[row["id"]]
        order = pair_permutation(len(original), f"{c['seed']}:{row['id']}")
        donor = frames[row["replacement_id"]][0]
        if len(donor) != len(original):
            donor = donor[np.linspace(0, len(donor)-1, len(original)).round().astype(int)]
        h, w = original.shape[1:3]
        replacement = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BICUBIC)) for f in donor])
        variants = {"intact": original, "temporal_pair_shuffle": original[order], "matched_replacement": replacement}
        for condition, array in variants.items():
            path = store / "frames" / f"{row['id']}__{condition}.npz"
            np.savez_compressed(path, frames=array, fps=fps, timestamps=timestamps)
            ready.append({"id": row["id"], "condition": condition, "path": str(path), "sha256": sha(path),
                          "pixel_sha256": hashlib.sha256(array.tobytes()).hexdigest(), "shape": list(array.shape),
                          "fps": fps, "temporal_pair_permutation": order.tolist() if condition == "temporal_pair_shuffle" else None,
                          "replacement_id": row["replacement_id"] if condition == "matched_replacement" else None})
    atomic_json(OUT / "visual_frames_ready.json", {"manifest_sha256": sha(MANIFEST), "records": ready,
                "timestamp_policy": "All conditions retain target fps and timestamp slots. Replacement is resized to target H/W; original target prompt/video token budget is preserved.",
                "temporal_policy": "Derange 16 contiguous two-frame pairs. Preserve within-pair temporal patch contents; change all pair positions."})
    atomic_json(OUT / "visual_status.json", {"stage": "cpu_ready_gpu_not_started", "sources": len(manifest["rows"]),
                "runs": len(ready), "mode": manifest["mode"], "updated_at": time.time()})
    print(json.dumps({"mode": manifest["mode"], "sources": len(manifest["rows"]), "runs": len(ready),
                      "local_unused_sources": manifest["selection_audit"]["local_eligible_unused_sources"], "strata": manifest["strata"]}, indent=2))


def selftest(c):
    # A real processor check catches frame permutations accidentally canceled
    # before vision tokenization, and validates matched visual token schedules.
    from transformers import AutoProcessor
    from round2_runtime import VIDEO_R1_INSTRUCTION
    from common import prompt_for
    import torch
    frozen = json.loads(MANIFEST.read_text())
    records = json.loads((OUT / "visual_frames_ready.json").read_text())["records"]
    processor = AutoProcessor.from_pretrained("/tmp/tekai324_deer/models/Video-R1-7B-processor-compat", local_files_only=True)
    row = frozen["rows"][0]
    text = prompt_for(row).replace("Put your final answer in \\boxed{}.", "") + "\n" + VIDEO_R1_INSTRUCTION
    prompt = processor.apply_chat_template([{"role": "user", "content": [{"type": "video", "video": "local"}, {"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True)
    processed = {}
    for item in records:
        if item["id"] != row["id"]:
            continue
        with np.load(item["path"]) as data:
            x = processor(text=[prompt], videos=[torch.from_numpy(data["frames"]).permute(0, 3, 1, 2)], fps=float(data["fps"]), do_resize=False, return_tensors="pt")
        processed[item["condition"]] = x
    base = processed["intact"]
    results = {}
    for condition, x in processed.items():
        results[condition] = {"identical_input_ids": torch.equal(base.input_ids, x.input_ids),
                              "identical_grid": torch.equal(base.video_grid_thw, x.video_grid_thw),
                              "changed_pixel_values": not torch.equal(base.pixel_values_videos, x.pixel_values_videos),
                              "prompt_tokens": x.input_ids.shape[-1], "grid": x.video_grid_thw.tolist()}
        assert results[condition]["identical_input_ids"] and results[condition]["identical_grid"]
        if condition != "intact":
            assert results[condition]["changed_pixel_values"]
    n = base.pixel_values_videos.shape[0]
    patch_order = next(r["temporal_pair_permutation"] for r in records if r["id"] == row["id"] and r["condition"] == "temporal_pair_shuffle")
    pair_order = np.asarray(patch_order)[::2] // 2
    tokens_per_pair = n // len(pair_order)
    expected = base.pixel_values_videos.reshape(len(pair_order), tokens_per_pair, -1)[pair_order].reshape_as(base.pixel_values_videos)
    assert torch.equal(expected, processed["temporal_pair_shuffle"].pixel_values_videos), "Temporal patch order canceled or altered"
    atomic_json(OUT / "visual_selftest.json", {"cpu_only": True, "actual_processor_checked": True,
                "pair_permutation_survives_processor_exactly": True, "all_condition_prompt_token_schedules_equal": True,
                "sample_id": row["id"], "conditions": results, "updated_at": time.time()})
    print("CPU_PROCESSOR_SELFTEST_PASS", json.dumps(results))


def summarize(c):
    frozen = json.loads(MANIFEST.read_text())
    records = [regrade_mcq(r) for r in read_jsonl(Path(c["storage"]) / "traces.jsonl")]
    by_key = {(r["id"], r["condition"]): r for r in records}
    complete = [row for row in frozen["rows"] if all((row["id"], cond) in by_key for cond in c["conditions"])]
    tables = {}
    for dataset in ["mmvu", "tempcompass", "pooled"]:
        sources = [r for r in complete if dataset == "pooled" or r["dataset"] == dataset]
        table = []
        for cond in c["conditions"]:
            traces = [by_key[(r["id"], cond)] for r in sources]
            valid = [(r, r["checkpoints"][0]["neutral"]) for r in traces if r["checkpoints"] and r["checkpoints"][0]["neutral"]["valid"]]
            paired = [(r, p, by_key[(r["id"], "intact")]["checkpoints"][0]["neutral"])
                      for r, p in valid if by_key[(r["id"], "intact")]["checkpoints"]
                      and by_key[(r["id"], "intact")]["checkpoints"][0]["neutral"]["valid"]]
            mean = lambda values: float(np.mean(values)) if len(values) else None
            delta = [float(r["full_correct"]) - float(by_key[(r["id"], "intact")]["full_correct"]) for r in traces]
            rng = np.random.default_rng(c["seed"])
            ci = np.quantile(np.asarray(delta)[rng.integers(0, len(delta), (4000, len(delta)))].mean(axis=1), [.025, .975]).tolist() if delta else None
            def selected(r):
                if r["checkpoints"]:
                    p = r["checkpoints"][0]["neutral"]
                    if p["valid"] and max(p["normalized_option_probs"]) >= c["diagnostic_threshold"]:
                        return p["answer"]
                return r["final_answer"]
            table.append({"condition": cond, "complete_sources": len(traces),
                          "metric_semantics": "Valid original-video task accuracy and continuation rescue/ruin" if cond == "intact" else "Original-label agreement/correction proxies only; altered evidence may remove/change the answer or make the original question unanswerable",
                          "primary_continuation_endpoint": cond == "intact",
                          ("task_accuracy" if cond == "intact" else "original_label_agreement"): mean([r["full_correct"] for r in traces]),
                          "original_label_agreement_delta_vs_intact": mean(delta), "source_paired_bootstrap_95ci": ci,
                          "full_answer_changes_vs_intact": sum(r["final_answer"] != by_key[(r["id"], "intact")]["final_answer"] for r in traces),
                          "checkpoint_observed": sum(bool(r["checkpoints"]) for r in traces), "valid_checkpoint_n": len(valid),
                          ("probe_task_accuracy_valid_only" if cond == "intact" else "probe_original_label_agreement_valid_only"): mean([p["answer"] == r["gold"] for r, p in valid]),
                          "mean_raw_confidence_valid_only": mean([p["raw_confidence"] for r, p in valid]),
                          "mean_normalized_confidence_valid_only": mean([max(p["normalized_option_probs"]) for r, p in valid]),
                          "mean_option_mass_valid_only": mean([p["option_mass"] for r, p in valid]),
                          "paired_valid_probe_n_vs_intact": len(paired),
                          "paired_probe_original_label_agreement_delta_vs_intact": mean([float(p["answer"] == r["gold"]) - float(q["answer"] == r["gold"]) for r, p, q in paired]),
                          "paired_raw_confidence_delta_vs_intact": mean([p["raw_confidence"] - q["raw_confidence"] for r, p, q in paired]),
                          "paired_normalized_confidence_delta_vs_intact": mean([max(p["normalized_option_probs"]) - max(q["normalized_option_probs"]) for r, p, q in paired]),
                          ("continuation_rescue_count_valid_only" if cond == "intact" else "continuation_original_label_rescue_proxy_count_valid_only"): sum(p["answer"] != r["gold"] and r["full_correct"] for r, p in valid),
                          ("continuation_ruin_count_valid_only" if cond == "intact" else "continuation_original_label_ruin_proxy_count_valid_only"): sum(p["answer"] == r["gold"] and not r["full_correct"] for r, p in valid),
                          ("normalized095_probe_else_full_task_accuracy" if cond == "intact" else "normalized095_probe_else_full_original_label_agreement"): mean([selected(r) == r["gold"] for r in traces]),
                          "truncated_n": sum(r["truncated"] for r in traces)})
        tables[dataset] = table
    atomic_json(OUT / "visual_summary.json", {"mode": frozen["mode"], "expected_sources": frozen["n_sources"],
                "scoring_versions": sorted({r.get('scoring_version','unknown') for r in records}),
                "completed_source_triples": len(complete), "collected_condition_runs": len(by_key), "tables": tables,
                "question": "On intact native-video questions, how often does continuation rescue/ruin the 128-token probe? How do independent visual perturbations alter decisions, confidence and original-label agreement proxies?",
                "falsification": "Confidence or answer changes alone cannot demonstrate useful grounding. Stable original-label agreement under replacement does not demonstrate lack of grounding; decreased agreement does not demonstrate grounding success or general robustness failure. Perturbed evidence is not guaranteed to preserve a valid original question/gold.",
                "limitations": ["Existing-source fallback is descriptive and post hoc, not independent confirmation.",
                                "Checkpoint visibility/validity may vary by condition; probe tables are censored subsets. Task accuracy/original-label agreement uses complete source triples.",
                                "Independent native reasoning per condition estimates total pipeline sensitivity, not a fixed-prefix direct video effect.",
                                "Replacement is a negative control, not an annotated counterfactual with a new gold answer; original gold is retained only for original-label agreement diagnostics.",
                                "Only intact condition correctness is task accuracy. Perturbed original-label agreement and rescue/ruin proxies are mechanistic features, not new benchmark accuracy or a general robustness test.",
                                "Neither maintaining nor changing the answer under perturbation is by itself a grounded/ungrounded decision rule.",
                                "Donor reuse induces dependence beyond target-source pairing; bootstrap intervals are descriptive, not confirmatory significance tests.",
                                "24 sources has little power; no-change intervals cannot establish equivalence."]})


def run(c, max_records=None):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Root must allocate an explicit CUDA_VISIBLE_DEVICES before launch")
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible) != 1 or visible[0] not in {"0", "1", "2", "3", "4", "5"}:
        raise RuntimeError("Allocate exactly one numeric physical GPU")
    if visible[0] == '4':
        resource=json.loads((ROOT/'configs/review3_resource_policy.json').read_text())
        if os.environ.get('REVIEW3_GPU4_AUTHORIZED')!='1' or 4 not in resource['allowed_physical_gpus'] or 4 in resource['forbidden_physical_gpus']:
            raise RuntimeError('GPU4 needs explicit current user/resource authorization')
    shared = os.environ.get("REVIEW3_ALLOW_SHARED_DIAGNOSTIC") == "1"
    import torch
    from round2_runtime import DenseRunner, VIDEO_R1_INSTRUCTION
    from round2_worker import runtime_config
    from round2_timing import gpu_audit
    from common import prompt_for
    frozen = json.loads(MANIFEST.read_text())
    ready = json.loads((OUT / "visual_frames_ready.json").read_text())
    assert frozen["config_sha256"] == sha(CONFIG) and ready["manifest_sha256"] == sha(MANIFEST)
    assert json.loads((OUT / "visual_selftest.json").read_text())["actual_processor_checked"]
    for item in ready["records"]:
        assert sha(item["path"]) == item["sha256"], item["path"]
    index = {(r["id"], r["condition"]): r for r in ready["records"]}
    before_load = gpu_audit()
    free_mib = int(subprocess.check_output(["nvidia-smi", "-i", visible[0], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    if shared and free_mib < 40960:
        raise RuntimeError(f"Shared diagnostic requires >=40960 MiB free before model load, got {free_mib}")
    if not shared and not before_load["clean_observed"]:
        raise RuntimeError(f"Allocated GPU has other compute processes: {before_load}")
    c2 = json.loads((ROOT / "configs/round2.json").read_text())
    profile = next(p for p in c2["profiles"] if p["name"] == "videor1_f32")
    cfg = {**runtime_config(c2, profile), "checkpoints": [c["checkpoint"]], "probe_suffix": c["probe_suffix"],
           "max_new_tokens": c["max_new_tokens"], "storage": c["storage"]}
    if shared:
        cfg["max_gpu_memory_fraction"] = .24

    class VisualRunner(DenseRunner):
        def prepare_inputs(self, row):
            started = time.perf_counter()
            item = index[(row["id"], self.condition)]
            with np.load(item["path"]) as data:
                frames, fps, timestamps = data["frames"], float(data["fps"]), data["timestamps"].tolist()
            text = prompt_for(row).replace("Put your final answer in \\boxed{}.", "") + "\n" + VIDEO_R1_INSTRUCTION
            messages = [{"role": "user", "content": [{"type": "video", "video": "local"}, {"type": "text", "text": text}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], fps=fps, do_resize=False, return_tensors="pt").to("cuda")
            return inputs, {"preprocess_seconds": time.perf_counter() - started, "frames": len(frames), "fps": fps,
                            "timestamps": timestamps, "frame_shape": list(frames.shape), "prompt_tokens": inputs.input_ids.shape[-1],
                            "video_grid_thw": inputs.video_grid_thw.tolist(), "frame_file_sha256": item["sha256"]}

    path = Path(c["storage"]) / "traces.jsonl"
    repair_incomplete_tail(path)
    previous = read_jsonl(path)
    done = {(r["id"], r["condition"]) for r in previous}
    if len(previous) != len(done) or any(r["protocol_sha256"] != sha(CONFIG) or r["manifest_sha256"] != sha(MANIFEST) for r in previous):
        raise RuntimeError("Duplicate or incompatible resumed traces")
    resource_audit = {"shared_diagnostic": shared, "physical_gpu": visible[0], "free_mib_before_model_load": free_mib,
                      "max_gpu_memory_fraction": cfg["max_gpu_memory_fraction"], "gpu_audit_before_model_load": before_load,
                      "time_interpretation": "Diagnostic collection only; shared execution cannot support clean latency claims.",
                      "amendment_sha256": sha(OUT / "visual_runtime_amendment.json"), "updated_at": time.time()}
    atomic_json(OUT / "visual_runtime_audit.json", resource_audit)
    if len(done) == frozen["n_condition_runs"]:
        summarize(c)
        atomic_json(OUT / "visual_status.json", {"stage": "complete", "completed": len(done), "expected": frozen["n_condition_runs"], "updated_at": time.time()})
        return
    started = time.time()
    deadline = started + c["max_hours"] * 3600
    runner = VisualRunner(cfg)
    count = 0
    for i, row in enumerate(frozen["rows"]):
        order = c["conditions"][i % 3:] + c["conditions"][:i % 3]
        for condition in order:
            if (row["id"], condition) in done:
                continue
            if time.time() > deadline or (max_records is not None and count >= max_records):
                summarize(c)
                atomic_json(OUT / "visual_status.json", {"stage": "paused_finite_budget", "completed": len(done), "expected": frozen["n_condition_runs"], "updated_at": time.time()})
                return
            before = gpu_audit()
            if not shared and not before["clean_observed"]:
                raise RuntimeError(f"Competing GPU process appeared: {before}")
            runner.condition = condition
            record = runner.collect(permute(row, 0))
            after = gpu_audit()
            record.update(condition=condition, protocol_sha256=sha(CONFIG), manifest_sha256=sha(MANIFEST),
                          model_id=c2["models"]["videor1"]["id"], model_revision=c2["models"]["videor1"]["revision"],
                          gpu_audit_before=before, gpu_audit_after=after, gpu_clean_observed=before["clean_observed"] and after["clean_observed"],
                          shared_diagnostic=shared, clean_latency_eligible=False,
                          timing_interpretation="Diagnostic collection including a probe and full continuation; shared execution is not clean latency.",
                          resource_audit=resource_audit,
                          replacement_id=row["replacement_id"] if condition == "matched_replacement" else None,
                          independently_generated_prefix=True)
            with path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            done.add((row["id"], condition))
            count += 1
            summarize(c)
            atomic_json(OUT / "visual_status.json", {"stage": "collecting", "completed": len(done), "expected": frozen["n_condition_runs"],
                        "last_id": row["id"], "condition": condition, "updated_at": time.time()})
            print(f"VISUAL {len(done)}/{frozen['n_condition_runs']} {row['id']} {condition} tokens={record['full_tokens']}", flush=True)
            if not shared and not after["clean_observed"]:
                raise RuntimeError("Competing GPU process appeared during last record; preserved with audit flag")
    atomic_json(OUT / "visual_status.json", {"stage": "complete", "completed": len(done), "expected": frozen["n_condition_runs"], "updated_at": time.time()})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("command", choices=["prepare", "selftest", "run", "status", "summarize"])
    parser.add_argument("--max-records", type=int, help="Operational smoke budget only; frozen sample selection stays unchanged")
    args = parser.parse_args()
    c = json.loads(CONFIG.read_text())
    try:
        if args.command == "prepare":
            prepare(c)
        elif args.command == "selftest":
            selftest(c)
        elif args.command == "run":
            run(c, args.max_records)
        elif args.command == "summarize":
            summarize(c)
        else:
            print((OUT / "visual_status.json").read_text())
    except Exception as error:
        atomic_json(OUT / "visual_status.json", {"stage": "failed", "command": args.command,
                    "error_type": type(error).__name__, "error": str(error), "updated_at": time.time()})
        raise


if __name__ == "__main__":
    main()
