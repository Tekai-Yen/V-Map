"""Freeze entirely unused evaluation videos and fetch only required MMVU files."""
import concurrent.futures
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

import pyarrow.parquet as pq
from common import ROOT, atomic_json, label_dependent, stable_hash
from prepare import fetch


def round_robin(buckets, count, rng):
    for a in buckets.values():
        a.sort(key=lambda r: r["id"])
        rng.shuffle(a)
    subjects = sorted(buckets)
    rng.shuffle(subjects)
    result, used = [], set()
    while len(result) < count:
        changed = False
        for subject in subjects:
            while buckets[subject]:
                row = buckets[subject].pop()
                group = row.get("source_group", row["video_id"])
                if group in used:
                    continue
                result.append(row)
                used.add(group)
                changed = True
                break
            if len(result) == count:
                break
        if not changed:
            raise RuntimeError(f"Only {len(result)} eligible unseen videos, need {count}")
    return result


def main():
    cfg = json.loads((ROOT / "configs/round2.json").read_text())
    store = Path(cfg["storage"])
    previous = json.loads((ROOT / "configs/round1_manifest.json").read_text())["rows"]
    used_urls = {r["video_url"] for r in previous}
    raw_mmvu = json.loads((store / "data/mmvu_validation.json").read_text())
    def original_mmvu_source(row):
        parsed = urlparse(row.get("youtube_url", ""))
        return parse_qs(parsed.query).get("v", [parsed.path.strip("/")])[0] or row["video"]
    source_map = {r["id"]: stable_hash("mmvu_source:" + original_mmvu_source(r))[:20] for r in raw_mmvu}
    used_sources = {source_map[r["id"]] for r in previous}
    dev = [{**r, "dataset": "mmvu", "split": "development", "source_group": source_map[r["id"]]}
           for r in previous if r["split"] == "development"]
    buckets = defaultdict(list)
    for r in raw_mmvu:
        if r["question_type"] != "multiple-choice" or source_map[r["id"]] in used_sources or label_dependent(r):
            continue
        url = r["video"]
        item = {"id": r["id"], "video_id": stable_hash(url)[:20], "video_url": url,
                "video_path": str(store / "data/mmvu" / unquote(url.split("/resolve/main/")[1])),
                "subject": r["metadata"]["subject"], "question": r["question"], "choices": r["choices"],
                "answer": r["answer"], "dataset": "mmvu", "split": "prospective_holdout"}
        item["source_group"] = source_map[r["id"]]
        buckets[item["subject"]].append(item)
    mmvu = round_robin(buckets, cfg["new_mmvu_videos"], random.Random(cfg["seed"]))
    old_temp = json.loads((ROOT / "configs/tempcompass_manifest.json").read_text())["rows"]
    used_temp = set().union(*(set(re.findall(r"\d{7,}", r["video_path"])) for r in old_temp))
    buckets = defaultdict(list)
    for i, r in enumerate(pq.read_table(store / "data/tempcompass/questions.parquet").to_pylist()):
        vid = stable_hash("tempcompass:" + r["video_id"])[:20]
        sources = set(re.findall(r"\d{7,}", r["video_id"]))
        if len(sources) != 1 or sources & used_temp:
            continue
        parts = re.split(r"(?m)^([A-E])\.\s*", r["question"])
        item = {"id": f"tempcompass_{i}", "video_id": vid,
                "video_path": str(store / "data/tempcompass/videos/videos" / (r["video_id"] + ".mp4")),
                "subject": r["dim"], "question": parts[0].strip(),
                "choices": {parts[j]: parts[j + 1].strip() for j in range(1, len(parts), 2)},
                "answer": r["answer"][0], "dataset": "tempcompass", "split": "prospective_holdout"}
        item["source_group"] = stable_hash("tempcompass_source:" + next(iter(sources)))[:20]
        if not label_dependent(item):
            buckets[item["subject"]].append(item)
    temp = round_robin(buckets, cfg["new_tempcompass_videos"], random.Random(cfg["seed"] + 1))
    manifest = {"seed": cfg["seed"], "development": dev, "mmvu_holdout": mmvu, "tempcompass_holdout": temp,
                "counts": {"development": len(dev), "mmvu_holdout": len(mmvu), "tempcompass_holdout": len(temp)},
                "protocol": "One question per original source video. MMVU YouTube sources exclude all round-1 sources. TempCompass original stock-video IDs exclude all sources used in any round-1 transformed or concatenated video; multi-source concatenations are excluded. No prospective predictions were collected before this source-level correction."}
    dest = ROOT / "configs/round2_manifest.json"
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        raise RuntimeError("Frozen round-2 manifest differs; refusing replacement")
    atomic_json(dest, manifest)
    assert not {r["video_url"] for r in mmvu} & used_urls
    assert not {r["source_group"] for r in mmvu} & used_sources
    assert len({r["video_id"] for r in mmvu}) == len(mmvu)
    assert len({r["source_group"] for r in mmvu}) == len(mmvu)
    assert len({r["source_group"] for r in temp}) == len(temp)
    atomic_json(ROOT / "configs/round2_source_groups.json", source_map)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(fetch, r["video_url"], r["video_path"]) for r in mmvu]
        for i, future in enumerate(concurrent.futures.as_completed(pending), 1):
            future.result()
            atomic_json(ROOT / "results/round2/data_status.json", {"downloaded": i, "expected": len(pending), "counts": manifest["counts"]})
    print("ROUND2_DATA_READY", json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
