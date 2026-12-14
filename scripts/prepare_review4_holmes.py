"""Pinned, outcome-blind Holmes sampling and CRC-verified selective media prep.

Owns only the review4 Holmes manifest/preparation state and its /tmp media.
Existing range/seek helpers are reused process-locally; no shared source edits.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs, urlparse
import zlib

import requests

from common import ROOT, atomic_json, stable_hash
import prepare_external as remote

STORE = Path('/tmp/tekai324_deer/review4/holmes')
METADATA = Path('/tmp/tekai324_deer/review4/metadata')
REVISION = '02fcfc696a7e101bb0e3b8d620280bda717db3d0'
REPO = 'TencentARC/Video-Holmes'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/'
CONFIG = ROOT / 'configs/review4_holmes_manifest.json'
STATUS = ROOT / 'results/review4/holmes_preparation.json'
SEED = 20261213
TYPES = ('CTI', 'IMC', 'MHR', 'PAR', 'SR', 'TA', 'TCI')
PER_TYPE = 20


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(2 ** 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def configure_remote():
    remote.STORE = STORE
    remote.BASE = BASE


def metadata_file(name):
    target = STORE / 'metadata' / name
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # Root's previously downloaded annotations are the same pinned repo revision.
    existing = METADATA / ('Video-Holmes_' + name)
    if existing.exists():
        target.write_bytes(existing.read_bytes())
    else:
        response = requests.get(BASE + name, timeout=(20, 90))
        response.raise_for_status()
        target.write_bytes(response.content)
    return target


def youtube_id(url):
    return parse_qs(urlparse(url or '').query).get('v', [''])[0]


def source_exclusions():
    excluded = set()
    origins = []
    mmvu = Path('/tmp/tekai324_deer/data/mmvu_validation.json')
    if not mmvu.exists():
        raise FileNotFoundError('Full original MMVU validation metadata required')
    data = json.loads(mmvu.read_text())
    found = {youtube_id(r.get('youtube_url', '')) for r in data} - {''}
    excluded.update(found)
    origins.append({'path': str(mmvu), 'sha256': sha(mmvu), 'sources': len(found),
                    'scope': 'All original MMVU validation YouTube IDs, not only evaluated rows'})
    old_mme = ROOT / 'configs/external_validation.json'
    if not old_mme.exists():
        raise FileNotFoundError('Old Video-MME manifest required')
    data = json.loads(old_mme.read_text())['rows']
    found = {r.get('youtube_id', '') for r in data}
    found.update(r['source_group'].split(':', 1)[1] for r in data
                 if r.get('source_group', '').startswith('youtube:'))
    found.discard('')
    excluded.update(found)
    origins.append({'path': str(old_mme), 'sha256': sha(old_mme), 'sources': len(found),
                    'scope': 'All old Video-MME evaluated sources'})
    # Further exclude the full available Video-MME metadata where cheaply known.
    full_mme = Path('/tmp/tekai324_deer/external/videomme_questions.parquet')
    if full_mme.exists():
        import pyarrow.parquet as pq
        found = {str(r['videoID']) for r in pq.read_table(full_mme).to_pylist()}
        excluded.update(found)
        origins.append({'path': str(full_mme), 'sha256': sha(full_mme), 'sources': len(found),
                        'scope': 'All known original Video-MME metadata video IDs'})
    return excluded, origins


def select_questions(annotations, members, excluded):
    by_type_video = defaultdict(lambda: defaultdict(list))
    for row in annotations:
        vid, typ = str(row['video ID']), row['Question Type']
        if typ in TYPES and vid in members and vid not in excluded:
            by_type_video[typ][vid].append(row)
    buckets = {}
    for typ in TYPES:
        candidates = []
        for vid, rows in by_type_video[typ].items():
            selected = min(rows, key=lambda q: stable_hash(
                f'holmes:question:{SEED}:{vid}:{q["Question ID"]}'))
            candidates.append((vid, selected))
        buckets[typ] = sorted(candidates, key=lambda item: stable_hash(
            f'holmes:source:{SEED}:{item[0]}'))
    chosen, used, cursor, counts = [], set(), Counter(), Counter()
    while any(counts[t] < PER_TYPE for t in TYPES):
        for typ in TYPES:
            if counts[typ] >= PER_TYPE:
                continue
            while cursor[typ] < len(buckets[typ]) and buckets[typ][cursor[typ]][0] in used:
                cursor[typ] += 1
            if cursor[typ] >= len(buckets[typ]):
                raise RuntimeError(f'Insufficient distinct-source candidates for {typ}')
            vid, question = buckets[typ][cursor[typ]]
            cursor[typ] += 1
            used.add(vid)
            counts[typ] += 1
            chosen.append(question)
    assert len(chosen) == len(used) == len(TYPES) * PER_TYPE
    return chosen, {typ: len(buckets[typ]) for typ in TYPES}


def cache_path(video_id, frames):
    signature = f'{video_id}:{frames}:100352:12544'
    return Path('/tmp/tekai324_deer/frames') / (stable_hash(signature)[:24] + '.npz')


def freeze():
    if CONFIG.exists():
        cfg = json.loads(CONFIG.read_text())
        assert cfg['revision'] == REVISION and cfg['seed'] == SEED
        return cfg
    STORE.mkdir(parents=True, exist_ok=True)
    test_path = metadata_file('test_Video-Holmes.json')
    train_path = metadata_file('train_Video-Holmes.json')
    test = json.loads(test_path.read_text())
    train = json.loads(train_path.read_text())
    tree_path = METADATA / 'Video-Holmes_tree.json'
    tree = json.loads(tree_path.read_text())
    assert tree['revision'] == REVISION
    archive = next(r for r in tree['tree'] if r['path'] == 'videos.zip')
    configure_remote()
    indexed = remote.index_one(archive)
    members = {}
    for member in indexed:
        vid = Path(member['filename']).stem
        if vid in members:
            raise ValueError('Duplicate ZIP video ID: ' + vid)
        members[vid] = member
    excluded, origins = source_exclusions()
    selected, candidate_counts = select_questions(test, members, excluded)
    # Demonstrate that changing every answer/explanation does not affect selection.
    blinded = [{k: v for k, v in r.items() if k not in ('Answer', 'Explanation')} for r in test]
    blinded_selected, _ = select_questions(blinded, members, excluded)
    selection_identity = lambda rows: [(r['video ID'], r['Question ID']) for r in rows]
    assert selection_identity(selected) == selection_identity(blinded_selected)
    rows = []
    for q in selected:
        vid, qid = str(q['video ID']), str(q['Question ID'])
        assert list(q['Options']) == list('ABCDEF') and q['Answer'] in q['Options']
        video_id = 'holmes_' + vid
        rows.append({'id': f'holmes_{vid}_{qid}', 'dataset': 'videoholmes',
                     'split': 'prospective_harder_dataset', 'video_id': video_id,
                     'youtube_id': vid, 'source_group': 'youtube:' + vid,
                     'subject': q['Question Type'], 'task_type': q['Question Type'],
                     'question': q['Question'], 'choices': q['Options'], 'answer': q['Answer'],
                     'video_path': str(STORE / 'videos' / (vid + '.mp4')),
                     'archive_member': members[vid],
                     'frame_cache32': str(cache_path(video_id, 32))})
    nested = []
    for typ in TYPES:
        eligible = [r for r in rows if r['subject'] == typ]
        eligible.sort(key=lambda r: stable_hash(f'holmes:f64:{SEED}:{r["source_group"]}'))
        nested.extend(r['id'] for r in eligible[:4])
    for row in rows:
        row['nested_64frames'] = row['id'] in nested
        if row['nested_64frames']:
            row['frame_cache64'] = str(cache_path(row['video_id'], 64))
    test_vids = {r['video ID'] for r in test}
    train_vids = {r['video ID'] for r in train}
    cfg = {'frozen_at': time.time(), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
           'seed': SEED, 'dataset_id': REPO, 'revision': REVISION,
           'annotation_sha256': sha(test_path), 'train_annotation_sha256': sha(train_path),
           'repository_tree_sha256': sha(tree_path), 'preparation_script_sha256': sha(__file__),
           'archive': {'path': archive['path'], 'size': archive['size'],
                       'lfs_sha256': archive.get('lfs', {}).get('oid')},
           'sampling': '20 questions per seven official types, one per distinct video, round-robin sorted type allocation; source and question SHA256 ranking independent of gold, explanations and outcomes.',
           'selection_label_blindness_verified': True,
           'available_test_questions': len(test), 'available_test_videos': len(test_vids),
           'indexed_video_count': len(members), 'candidate_videos_by_type': candidate_counts,
           'official_train_test_video_overlap': len(test_vids & train_vids),
           'official_train_questions': len(train), 'official_train_videos': len(train_vids),
           'source_exclusion_inputs': origins, 'excluded_original_youtube_ids': len(excluded),
           'excluded_available_holmes_ids': sorted(test_vids & excluded),
           'source_overlap_caveat': 'Exact known YouTube IDs only; original websource and checkpoint training exposure not guaranteed absent.',
           'questions': 140, 'distinct_sources': 140, 'types': list(TYPES),
           'frames': 32, 'max_pixels': 100352, 'min_pixels': 12544,
           'frame_cache_storage': '/tmp/tekai324_deer',
           'nested64': {'ids': nested, 'questions': 28, 'per_type': 4,
                        'selection': 'Nested source SHA256 rank per type frozen before any outcomes; all methods must use identical views.'},
           'target_tuning': False, 'audio': False, 'subtitles': False,
           'explanations_in_model_input': False, 'answer_labels': 'ABCDEF',
           'sampler': 'Existing prepare_external.seek_cache; uniform timestamps with keyframe seek, first frame within half nominal frame interval.',
           'scope': 'New outcome-blind, balanced harder-benchmark subset. Not official full Video-Holmes evaluation; all selected rows must complete before publication.',
           'rows': rows}
    assert Counter(r['subject'] for r in rows) == {t: 20 for t in TYPES}
    assert len({r['source_group'] for r in rows}) == 140
    assert Counter(r['subject'] for r in rows if r['nested_64frames']) == {t: 4 for t in TYPES}
    atomic_json(CONFIG, cfg)
    print('FROZEN', CONFIG, 'sha256', sha(CONFIG), flush=True)
    return cfg


def verify_media(row):
    path = Path(row['video_path'])
    crc = 0
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2 ** 20), b''):
            crc = zlib.crc32(chunk, crc)
    info = row['archive_member']
    assert path.stat().st_size == info['size'] and crc == info['crc'], row['id']
    return crc


def prepare_one(row):
    import numpy as np
    marker = STORE / 'ready' / (row['id'] + '.json')
    if marker.exists():
        old = json.loads(marker.read_text())
        assert old['manifest_sha256'] == sha(CONFIG)
        for item in old['cached_frames'].values():
            assert Path(item['path']).exists() and sha(item['path']) == item['sha256']
        return row['id']
    remote.extract_member(row)
    crc = verify_media(row)
    cached = {}
    for frames in [32, 64] if row['nested_64frames'] else [32]:
        remote.seek_cache(row, frames)
        path = cache_path(row['video_id'], frames)
        with np.load(path) as data:
            array = data['frames']
            times = data['timestamps']
            assert array.shape[0] == frames and array.dtype == np.uint8
            assert array.shape[1] % 28 == array.shape[2] % 28 == 0
            assert len(times) == frames and np.all(np.diff(times) >= 0)
            assert 0 < float(data['fps'])
            shape = list(array.shape)
        cached[str(frames)] = {'path': str(path), 'sha256': sha(path), 'shape': shape}
    atomic_json(marker, {'id': row['id'], 'source_group': row['source_group'],
                         'manifest_sha256': sha(CONFIG), 'archive_crc_verified': True,
                         'media_crc32': crc, 'media_sha256': sha(row['video_path']),
                         'cached_frames': cached, 'ready_at': time.time()})
    return row['id']


def prepare(workers=3):
    cfg = freeze()
    configure_remote()
    (STORE / 'ready').mkdir(parents=True, exist_ok=True)
    (Path('/tmp/tekai324_deer') / 'frames').mkdir(parents=True, exist_ok=True)
    done, errors = set(), []
    def publish(stage):
        atomic_json(STATUS, {'stage': stage, 'pid': __import__('os').getpid(),
                            'manifest': str(CONFIG), 'manifest_sha256': sha(CONFIG),
                            'expected': 140, 'completed': len(done), 'complete': len(done) == 140,
                            'expected64': 28, 'completed64': sum(r['nested_64frames'] and r['id'] in done for r in cfg['rows']),
                            'ready_directory': str(STORE / 'ready'), 'errors': errors,
                            'updated_at': time.time()})
    publish('preparing')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_one, row): row for row in cfg['rows']}
        for future in as_completed(futures):
            row = futures[future]
            try:
                done.add(future.result())
                print('READY', row['id'], len(done), flush=True)
            except Exception as exc:
                errors.append({'id': row['id'], 'error': repr(exc)})
                print('ERROR', errors[-1], flush=True)
            publish('preparing')
    publish('complete' if len(done) == 140 else 'incomplete')
    if len(done) != 140:
        raise RuntimeError(f'Only {len(done)}/140 prepared; no replacement sampling')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.freeze_only:
        freeze()
    else:
        prepare(args.workers)
