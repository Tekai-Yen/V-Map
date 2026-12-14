"""Freeze a video-disjoint MMVU development/confirmation manifest; download selected videos."""
import argparse
import concurrent.futures
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

import requests
from common import ROOT, atomic_json, config, label_dependent, stable_hash


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            with requests.get(url, timeout=(20, 120), stream=True) as response:
                response.raise_for_status()
                temp = dest.with_suffix(dest.suffix + ".partial")
                with temp.open("wb") as f:
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
                temp.replace(dest)
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def prepare(cfg):
    storage = Path(cfg["storage"])
    raw = storage / "data/mmvu_validation.json"
    fetch("https://huggingface.co/datasets/yale-nlp/MMVU/resolve/main/validation.json", raw)
    rows = json.loads(raw.read_text())
    groups = defaultdict(list)
    excluded = []
    for row in rows:
        if row["question_type"] != "multiple-choice":
            continue
        if set(row["choices"]) != set("ABCDE") or row["answer"] not in "ABCDE":
            raise ValueError(f"Invalid choices: {row['id']}")
        if label_dependent(row):
            excluded.append(row["id"])
            continue
        groups[row["video"]].append(row)
    # Round-robin subjects after seeded within-subject video shuffling.
    by_subject = defaultdict(list)
    for url, group in groups.items():
        by_subject[group[0]["metadata"]["subject"]].append((url, group))
    rng = random.Random(cfg["seed"])
    subjects = sorted(by_subject)
    rng.shuffle(subjects)
    for values in by_subject.values():
        values.sort(key=lambda x: x[0])
        rng.shuffle(values)
    ordered = []
    while any(by_subject.values()):
        for subject in subjects:
            if by_subject[subject]:
                ordered.append(by_subject[subject].pop())
    selected = []
    counts = {"development": 0, "confirmation": 0}
    for url, group in ordered:
        split = "development" if counts["development"] < cfg["development_questions"] else "confirmation"
        if counts["confirmation"] >= cfg["confirmation_questions"]:
            break
        video_id = stable_hash(url)[:20]
        relative = unquote(url.split("/resolve/main/")[1])
        for row in group:
            selected.append({
                "id": row["id"], "video_url": url, "video_id": video_id,
                "video_path": str(storage / "data/mmvu" / relative),
                "subject": row["metadata"]["subject"], "question": row["question"],
                "choices": row["choices"], "answer": row["answer"], "split": split,
            })
        counts[split] += len(group)
    manifest = {"seed": cfg["seed"], "source": "yale-nlp/MMVU validation.json",
                "source_sha256": stable_hash(raw.read_text()), "counts": counts,
                "excluded_label_dependent": excluded, "rows": selected}
    dest = ROOT / "configs/round1_manifest.json"
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        raise RuntimeError("Refusing to replace an existing frozen manifest with different data")
    atomic_json(dest, manifest)
    videos = {r["video_url"]: r["video_path"] for r in selected}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, u, p): u for u, p in videos.items()}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            atomic_json(ROOT / "results/data_status.json", {"downloaded_videos": n,
                        "total_videos": len(videos), "counts": counts})
            print(f"videos {n}/{len(videos)}", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()
    prepare(config(args.config))
