"""See-or-Think: outcome-blind fresh Video-Holmes dev/test manifest and media prep.

Ownership: configs/review4_see_or_think_manifest.json, results/review4/see_or_think/,
/tmp/tekai324_deer/review4/see_or_think/. Reuses the frozen Holmes sampler and the
ranged-ZIP/seek-cache helpers by import (no edits to shared sources).

Amendment (recorded in the manifest): Video-Holmes test has only 270 videos and
140 are used by the existing review4 manifest, so 130 fresh test sources remain.
Dev therefore uses the official *train* annotation split (233 videos, zero video
overlap with test by construction; Video-R1-7B predates the Holmes release), with
30 questions per official type (210). Test uses fresh test-split sources only,
scaled from 40 to 18 per type (126; PAR has 67 fresh candidates, max balanced 18).
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from common import ROOT, atomic_json, stable_hash
import prepare_review4_holmes as holmes
import prepare_external as remote

STORE = Path('/tmp/tekai324_deer/review4/see_or_think')
HOLMES = Path('/tmp/tekai324_deer/review4/holmes')
MANIFEST = ROOT / 'configs/review4_see_or_think_manifest.json'
OUT = ROOT / 'results/review4/see_or_think'
SEED = 20261214
DEV_PER_TYPE = 30
TEST_PER_TYPE = 18
TYPES = holmes.TYPES


def sha(path):
    return holmes.sha(path)


def used_holmes_sources():
    """All Holmes YouTube IDs referenced by any existing review4 config/result."""
    import re
    used = set()
    scanned = []
    for path in sorted(list((ROOT / 'configs').glob('*.json')) + list((ROOT / 'results/review4').rglob('*.json'))):
        if 'see_or_think' in str(path):
            continue
        text = path.read_text(errors='ignore')
        if 'holmes' not in text.lower():
            continue
        found = set(re.findall(r'holmes_([A-Za-z0-9_-]{11})_\d+', text))
        found |= set(re.findall(r'"youtube_id": "([A-Za-z0-9_-]{11})"', text))
        found |= set(re.findall(r'holmes_([A-Za-z0-9_-]{11})"', text))
        if found:
            scanned.append(str(path.relative_to(ROOT)))
        used |= found
    main = json.loads((ROOT / 'configs/review4_holmes_manifest.json').read_text())
    used |= {r['youtube_id'] for r in main['rows']}
    return used, scanned


def to_row(q, split, members, store_dir):
    vid, qid = str(q['video ID']), str(q['Question ID'])
    assert list(q['Options']) == list('ABCDEF') and q['Answer'] in q['Options']
    video_id = 'holmes_' + vid
    return {'id': f'sot_{split}_{vid}_{qid}', 'dataset': 'videoholmes', 'split': split,
            'video_id': video_id, 'youtube_id': vid, 'source_group': 'youtube:' + vid,
            'subject': q['Question Type'], 'task_type': q['Question Type'],
            'question': q['Question'], 'choices': q['Options'], 'answer': q['Answer'],
            'video_path': str(store_dir / (vid + '.mp4')), 'archive_member': members[vid],
            'frame_cache32': str(holmes.cache_path(video_id, 32)),
            'frame_cache64': str(holmes.cache_path(video_id, 64))}


def freeze():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    holmes.configure_remote()
    test_path = HOLMES / 'metadata/test_Video-Holmes.json'
    train_path = HOLMES / 'metadata/train_Video-Holmes.json'
    test, train = json.loads(test_path.read_text()), json.loads(train_path.read_text())
    index_path = HOLMES / 'zip_indexes/videos.zip.json'
    members = {Path(m['filename']).stem: m for m in json.loads(index_path.read_text())}
    excluded, origins = holmes.source_exclusions()
    used, scanned = used_holmes_sources()
    holmes.SEED = SEED
    holmes.PER_TYPE = DEV_PER_TYPE
    dev_q, dev_counts = holmes.select_questions(train, members, excluded | used)
    holmes.PER_TYPE = TEST_PER_TYPE
    fresh_test = [r for r in test if r['video ID'] not in used]
    test_q, test_counts = holmes.select_questions(fresh_test, members, excluded | used)
    # Label blindness: removing Answer/Explanation leaves selection unchanged.
    blind = lambda rows: [{k: v for k, v in r.items() if k not in ('Answer', 'Explanation')} for r in rows]
    holmes.PER_TYPE = DEV_PER_TYPE
    assert [(r['video ID'], r['Question ID']) for r in holmes.select_questions(blind(train), members, excluded | used)[0]] == \
        [(r['video ID'], r['Question ID']) for r in dev_q]
    holmes.PER_TYPE = TEST_PER_TYPE
    assert [(r['video ID'], r['Question ID']) for r in holmes.select_questions(blind(fresh_test), members, excluded | used)[0]] == \
        [(r['video ID'], r['Question ID']) for r in test_q]
    videos = STORE / 'videos'
    dev = [to_row(q, 'dev', members, videos) for q in dev_q]
    tst = [to_row(q, 'test', members, videos) for q in test_q]
    dev_src, test_src = {r['source_group'] for r in dev}, {r['source_group'] for r in tst}
    assert len(dev_src) == len(dev) == 210 and len(test_src) == len(tst) == 126
    assert not dev_src & test_src
    assert not {r['youtube_id'] for r in dev + tst} & used
    assert Counter(r['subject'] for r in dev) == {t: DEV_PER_TYPE for t in TYPES}
    assert Counter(r['subject'] for r in tst) == {t: TEST_PER_TYPE for t in TYPES}
    cfg = {'frozen_at': time.time(), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
           'dataset_id': holmes.REPO, 'revision': holmes.REVISION,
           'test_annotation_sha256': sha(test_path), 'train_annotation_sha256': sha(train_path),
           'zip_index_sha256': sha(index_path), 'prep_script_sha256': sha(__file__),
           'existing_review4_holmes_sources_excluded': len(used), 'existing_reference_files_scanned': scanned,
           'source_exclusion_inputs': origins, 'excluded_original_youtube_ids': len(excluded),
           'candidate_videos_by_type': {'dev_train_split': dev_counts, 'test_fresh_test_split': test_counts},
           'fresh_test_split_sources_available': len({r['video ID'] for r in fresh_test}),
           'sampling': 'Reused prepare_review4_holmes.select_questions (one question per source, SHA256 source/question ranking, round-robin by official type), seed 20261214. No gold/explanation/model output used.',
           'selection_label_blindness_verified': True,
           'amendment_scale_down': 'Requested dev 30/type from fresh test-split sources and test 40/type is infeasible (only 130 fresh test-split sources). Dev uses official train-split videos (0 overlap with test split); test uses fresh test-split sources at 18/type (126). Recorded before any generation.',
           'splits': {'dev': len(dev), 'test': len(tst)}, 'types': list(TYPES),
           'scope': 'Fresh Video-Holmes sources, disjoint from all existing review4 Holmes manifests (main/nested/latency/text-only/EVA). Not official full benchmark.',
           'rows': dev + tst}
    atomic_json(MANIFEST, cfg)
    print('FROZEN', MANIFEST, sha(MANIFEST), flush=True)
    return cfg


def prepare_one(row):
    import numpy as np
    marker = STORE / 'ready' / (row['id'] + '.json')
    if marker.exists():
        return row['id']
    last = None
    for attempt in range(3):
        try:
            remote.extract_member(row)
            holmes.verify_media(row)
            cached = {}
            for frames in (32, 64):
                remote.seek_cache(row, frames)
                path = holmes.cache_path(row['video_id'], frames)
                with np.load(path) as data:
                    assert data['frames'].shape[0] == frames and data['frames'].dtype == np.uint8
                    assert len(data['timestamps']) == frames
                cached[str(frames)] = {'path': str(path), 'sha256': sha(path)}
            atomic_json(marker, {'id': row['id'], 'manifest_sha256': sha(MANIFEST), 'archive_crc_verified': True,
                                 'cached_frames': cached, 'ready_at': time.time()})
            return row['id']
        except Exception as exc:
            last = exc
            time.sleep(5 * (attempt + 1))
    raise last


def prepare(workers=4):
    cfg = freeze()
    holmes.configure_remote()
    (STORE / 'ready').mkdir(parents=True, exist_ok=True)
    (STORE / 'videos').mkdir(parents=True, exist_ok=True)
    rows = sorted(cfg['rows'], key=lambda r: (r['split'] != 'dev', r['id']))
    done, errors = set(), []
    def publish(stage):
        atomic_json(OUT / 'prep_status.json', {'stage': stage, 'expected': len(rows), 'completed': len(done),
                    'errors': errors, 'manifest_sha256': sha(MANIFEST), 'updated_at': time.time()})
    publish('preparing')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_one, r): r for r in rows}
        for future in as_completed(futures):
            try:
                done.add(future.result())
            except Exception as exc:
                errors.append({'id': futures[future]['id'], 'error': repr(exc)})
            publish('preparing')
    publish('complete' if len(done) == len(rows) else 'incomplete')
    return len(done) == len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.freeze_only:
        freeze()
    else:
        raise SystemExit(0 if prepare(args.workers) else 1)
