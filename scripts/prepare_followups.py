"""Freeze useful next experiments before observing confirmation outcomes."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from common import ROOT, atomic_json, config, label_dependent, stable_hash


def main():
    cfg = config()
    store = Path(cfg["storage"])
    raw = pq.read_table(store / "data/tempcompass/questions.parquet").to_pylist()
    buckets = defaultdict(list)
    for i, row in enumerate(raw):
        pieces = re.split(r"(?m)^([A-E])\.\s*", row["question"])
        choices = {pieces[j]: pieces[j + 1].strip() for j in range(1, len(pieces), 2)}
        video = store / "data/tempcompass/videos/videos" / (row["video_id"] + ".mp4")
        if not video.exists():
            raise FileNotFoundError(video)
        item = {"id": f"tempcompass_{i}", "video_id": stable_hash("tempcompass:" + row["video_id"])[:20],
                "video_path": str(video), "subject": row["dim"], "question": pieces[0].strip(),
                "choices": choices, "answer": row["answer"][0], "split": "external_confirmation"}
        if not 2 <= len(choices) <= 5 or item["answer"] not in choices:
            raise ValueError(row)
        if not label_dependent(item):
            buckets[row["dim"]].append(item)
    rng = random.Random(cfg["seed"] + 1)
    for values in buckets.values():
        rng.shuffle(values)
    chosen, used = [], set()
    while len(chosen) < 96:
        changed = False
        for dim in sorted(buckets):
            while buckets[dim]:
                row = buckets[dim].pop()
                if row["video_id"] in used:
                    continue
                used.add(row["video_id"])
                chosen.append(row)
                changed = True
                break
            if len(chosen) == 96:
                break
        if not changed:
            raise RuntimeError("Insufficient distinct videos")
    manifest = {"source": "lmms-lab/TempCompass multi-choice test mirror",
                "source_parquet_sha256": __import__("hashlib").sha256((store / "data/tempcompass/questions.parquet").read_bytes()).hexdigest(),
                "selection": "96 distinct videos, round robin over five temporal dimensions; seed fixed before evaluation",
                "rows": chosen}
    atomic_json(ROOT / "configs/tempcompass_manifest.json", manifest)
    original = json.loads((ROOT / "configs/round1_manifest.json").read_text())
    subset = ([r for r in original["rows"] if r["split"] == "development"][:24] +
              [r for r in original["rows"] if r["split"] == "confirmation"][:48])
    atomic_json(ROOT / "configs/ablation_manifest.json", {
        "selection": "First 24 development and first 48 confirmation questions from frozen round-1 manifest; no outcome filtering",
        "rows": subset})
    base_path = "/home/tekai324/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
    jobs = [
        {"name": "tempcompass", "manifest": "configs/tempcompass_manifest.json", "frames": 32,
         "visual_mode": "video", "shifts": [0, 1], "expected": 192,
         "question": "Do stopping behavior and the intervention transfer to temporal video questions without retuning MMVU thresholds?"},
        {"name": "mmvu_text_only", "manifest": "configs/ablation_manifest.json", "frames": 0,
         "visual_mode": "text_only", "shifts": [0, 1, 2], "expected": 216,
         "question": "How much accuracy and stopping behavior persists without video evidence? This is a dependence diagnostic, not proof of grounding."},
        {"name": "mmvu_frames8", "manifest": "configs/ablation_manifest.json", "frames": 8,
         "visual_mode": "video", "shifts": [0, 1, 2], "expected": 216,
         "question": "Does reducing temporal evidence change overconfidence, recoverable early errors, and confidence calibration?"},
        {"name": "mmvu_base_checkpoint", "manifest": "configs/ablation_manifest.json", "frames": 32,
         "visual_mode": "video", "shifts": [0], "expected": 72, "model_path": base_path,
         "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "model_revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
         "question": "Is intermediate stopping headroom specific to the VideoAuto-trained checkpoint or also present in the base checkpoint under the same response template?"},
    ]
    atomic_json(ROOT / "configs/followup_queue.json", {
        "created_before_confirmation_inspection": True, "jobs": jobs,
        "followup_variants": sum(j["expected"] for j in jobs),
        "stopping_rule": "Run these finite, useful experiments; stop after artifacts are produced. Do not fabricate additional experiments just to occupy GPUs."})
    print(json.dumps({"queued_jobs": len(jobs), "variants": sum(j["expected"] for j in jobs)}))


if __name__ == "__main__":
    main()
