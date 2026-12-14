"""Pinned Video-MME, source-disjoint sampling, selective ZIP ranges and seek caches.

No scores are read here. All media and intermediate arrays live under /tmp.
"""
import argparse
import concurrent.futures
import io
import hashlib
import json
import os
import re
import struct
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests
from common import ROOT, atomic_json, stable_hash

STORE = Path('/tmp/tekai324_deer/external')
REVISION = 'ead1408f75b618502df9a1d8e0950166bf0a2a0b'
BASE = f'https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/{REVISION}/'


def ranged(name, start, end, stream=False):
    """Assert the server really honors Range; never accidentally read a whole ZIP."""
    for attempt in range(5):
        try:
            response = requests.get(BASE + name, params={'download': 'true', 'bytes': f'{start}-{end}'},
                                    headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=(20, 120))
            if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                response.close()
                raise IOError(f'Range rejected: {response.status_code} {response.headers.get("Content-Range")}')
            if stream:
                return response
            data = response.content
            response.close()
            if len(data) != end - start + 1:
                raise IOError('Incomplete HTTP range')
            return data
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 10))


class RemoteZIP(io.RawIOBase):
    def __init__(self, name, size):
        self.name, self.size, self.position = name, size, 0
        self.tail_start = max(0, size - 262144)
        self.tail = ranged(name, self.tail_start, size - 1)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size) + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position + count)
        if end <= self.position:
            return b''
        if self.position >= self.tail_start:
            data = self.tail[self.position - self.tail_start:end - self.tail_start]
        else:
            if end - self.position > 2 ** 23:
                raise IOError('ZIP metadata request exceeds 8 MiB; refusing accidental archive download')
            data = ranged(self.name, self.position, end - 1)
        self.position = end
        return data


def index_one(item):
    target = STORE / 'zip_indexes' / (item['path'] + '.json')
    if target.exists():
        return json.loads(target.read_text())
    with zipfile.ZipFile(RemoteZIP(item['path'], item['size'])) as archive:
        rows = [{'archive': item['path'], 'filename': x.filename, 'header_offset': x.header_offset,
                 'compressed_size': x.compress_size, 'size': x.file_size, 'crc': x.CRC,
                 'compression': x.compress_type} for x in archive.infolist() if x.filename.endswith('.mp4')]
    atomic_json(target, rows)
    print('INDEX', item['path'], len(rows), flush=True)
    return rows


def freeze():
    import pyarrow.parquet as pq
    target = ROOT / 'configs/external_validation.json'
    if target.exists():
        return json.loads(target.read_text())
    annotations = pq.read_table(STORE / 'videomme_questions.parquet').to_pylist()
    tree = json.loads((STORE / 'videomme_repo_tree.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        indexes = list(pool.map(index_one, [x for x in tree if re.fullmatch(r'videos_chunked_\d+\.zip', x['path'])]))
    members = {}
    for group in indexes:
        for member in group:
            stem = Path(member['filename']).stem
            if stem in members:
                raise ValueError(f'Duplicate video filename: {stem}')
            members[stem] = member
    originals = json.loads(Path('/tmp/tekai324_deer/data/mmvu_validation.json').read_text())
    excluded = {parse_qs(urlparse(r.get('youtube_url', '')).query).get('v', [''])[0] for r in originals}
    grouped = defaultdict(list)
    for row in annotations:
        if row['videoID'] not in excluded and row['videoID'] in members:
            grouped[row['videoID']].append(row)
    cells = defaultdict(list)
    for vid, questions in grouped.items():
        questions.sort(key=lambda q: stable_hash('question:20261212:' + q['question_id']))
        q = questions[0]
        cells[(q['domain'], q['duration'])].append(q)
    selected = []
    for cell in sorted(cells):
        candidates = sorted(cells[cell], key=lambda q: stable_hash('video:20261212:' + q['videoID']))
        if len(candidates) < 10:
            raise ValueError(f'Insufficient cell {cell}: {len(candidates)}')
        selected.extend(candidates[:10])
    assert len(selected) == 180 and len({q['videoID'] for q in selected}) == 180
    rows = []
    for q in selected:
        vid = q['videoID']
        rows.append({'id': 'videomme_' + q['question_id'], 'dataset': 'videomme', 'split': 'external_holdout',
                     'video_id': 'videomme_' + vid, 'source_group': 'youtube:' + vid,
                     'video_path': str(STORE / 'videos' / (vid + '.mp4')), 'youtube_id': vid,
                     'subject': q['domain'], 'duration_group': q['duration'], 'task_type': q['task_type'],
                     'question': q['question'], 'choices': {chr(65+i): re.sub(r'^[A-D][.)]\s*', '', s)
                                                          for i, s in enumerate(q['options'])},
                     'answer': q['answer'], 'archive_member': members[vid]})
    c2 = json.loads((ROOT / 'configs/round2.json').read_text())
    auto = json.loads((ROOT / 'results/round2/frozen_joint_selection.json').read_text())['selection']
    safe = json.loads((ROOT / 'results/round2/frozen_safe_selection.json').read_text())['selection']
    base_model = {'id': 'Qwen/Qwen2.5-VL-7B-Instruct', 'revision': 'cc594898137f460bfe9f0759e9844b3ce807cfb5',
                  'path': '/tmp/tekai324_deer/models/Qwen2.5-VL-7B-Instruct', 'answer_format': 'answer_tag'}
    cfg = {'frozen_at': time.time(), 'seed': 20261212, 'dataset_id': 'lmms-eval/Video-MME',
           'dataset_revision': REVISION, 'sampling': 'One question per source, 10 sources per domain x duration cell, SHA256 ranking independent of answer.',
           'source_exclusion': 'All original YouTube IDs in the entire MMVU validation metadata, not only prior experiment rows.',
           'excluded_youtube_sources': len(excluded - {''}), 'available_indexed_videos': len(members),
           'question_metadata_sha256': hashlib.sha256((STORE / 'videomme_questions.parquet').read_bytes()).hexdigest(),
           'new_target_calibration': False, 'subtitles': False, 'audio': False, 'max_new_tokens': 2048,
           'checkpoints': c2['checkpoints'], 'rows': rows,
           'models': {**c2['models'], 'base': base_model},
           'profiles': [{'name': 'videor1_f32', 'model': 'videor1', 'frames': 32},
                        {'name': 'auto_f32', 'model': 'videoauto', 'frames': 32},
                        {'name': 'auto_f16', 'model': 'videoauto', 'frames': 16},
                        {'name': 'base_cot_f32', 'model': 'base', 'frames': 32},
                        {'name': 'base_default_f32', 'model': 'base', 'frames': 32, 'prompt_mode': 'base_default'}],
           'policies': {'videor1_f32': safe['videor1_f32']['policy'], 'auto_f32': auto['auto_f32']['policy'],
                        'auto_f16': auto['auto_f16']['policy'], 'base_cot_f32': safe['videor1_f32']['policy']},
           'base_transfer': 'Strict same threshold 0.75 from Video-R1 MMVU dev; no base- or target-specific tuning.',
           'comparators': ['full', 'fixed128', 'deer_dense_raw095', 'deer64_raw095', 'deer64_normalized095', 'normalized095_dense', 'selected'],
           'scope': '180-video balanced subset, not official full Video-MME leaderboard; rerun all baselines on exactly the same sources.'}
    atomic_json(target, cfg)
    print('FROZEN', len(rows), 'sources', dict(Counter((r['subject'], r['duration_group']) for r in rows)), flush=True)
    return cfg


def extract_member(row):
    target = Path(row['video_path'])
    info = row['archive_member']
    if target.exists() and target.stat().st_size == info['size']:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    header = ranged(info['archive'], info['header_offset'], info['header_offset'] + 29)
    if header[:4] != b'PK\x03\x04':
        raise ValueError('Invalid ZIP local header')
    name_length, extra_length = struct.unpack_from('<HH', header, 26)
    begin = info['header_offset'] + 30 + name_length + extra_length
    decoder = zlib.decompressobj(-15) if info['compression'] == zipfile.ZIP_DEFLATED else None
    if info['compression'] not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError('Unsupported ZIP compression')
    response = ranged(info['archive'], begin, begin + info['compressed_size'] - 1, stream=True)
    tmp = target.with_suffix('.partial.mp4')
    crc, size, compressed = 0, 0, 0
    try:
        with tmp.open('wb') as f:
            for chunk in response.iter_content(2 ** 20):
                compressed += len(chunk)
                data = decoder.decompress(chunk) if decoder else chunk
                crc = zlib.crc32(data, crc)
                size += len(data)
                f.write(data)
            if decoder:
                data = decoder.flush()
                crc = zlib.crc32(data, crc)
                size += len(data)
                f.write(data)
        if compressed != info['compressed_size'] or size != info['size'] or crc != info['crc']:
            raise ValueError('ZIP member checksum or length mismatch')
        tmp.replace(target)
    finally:
        response.close()


def seek_cache(row, count):
    import av
    import numpy as np
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    signature = f"{row['video_id']}:{count}:100352:12544"
    target = Path('/tmp/tekai324_deer/frames') / (stable_hash(signature)[:24] + '.npz')
    if target.exists():
        return
    frames, timestamps = [], []
    with av.open(row['video_path']) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        rate = float(stream.average_rate or 25)
        start = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / av.time_base
        if duration <= 0:
            raise ValueError('Invalid video duration')
        targets = np.linspace(start, start + max(0, duration - 1/rate), count)
        for requested in targets:
            container.seek(max(stream.start_time or 0, int(requested / float(stream.time_base))), stream=stream, backward=True)
            last = None
            chosen = None
            for frame in container.decode(stream):
                t = float(frame.time) if frame.time is not None else requested
                last = frame
                if t >= requested - .5/rate:
                    chosen = frame
                    break
            chosen = chosen or last
            if chosen is None:
                raise ValueError(f'Cannot seek timestamp {requested}')
            image = chosen.to_image()
            h, w = smart_resize(image.height, image.width, factor=28, min_pixels=12544, max_pixels=100352)
            frames.append(np.asarray(image.resize((w, h), Image.Resampling.BICUBIC)))
            timestamps.append(float(chosen.time if chosen.time is not None else requested))
        assert len(frames) == count and all(b >= a for a, b in zip(timestamps, timestamps[1:]))
    fps = max(.01, (count-1) / max(timestamps[-1]-timestamps[0], .01))
    temp = target.with_suffix(f'.{os.getpid()}.partial.npz')
    np.savez_compressed(temp, frames=np.stack(frames), fps=fps, timestamps=timestamps)
    temp.replace(target)


def prepare_one(row):
    target = STORE / 'ready' / (row['id'] + '.json')
    if target.exists():
        return
    for attempt in range(3):
        try:
            extract_member(row)
            seek_cache(row, 32)
            seek_cache(row, 16)
            atomic_json(target, {'id': row['id'], 'source': row['source_group'], 'crc_verified': True,
                                 'frames': [16, 32], 'sampler': 'uniform timestamps, backward keyframe seek, first frame within half nominal frame interval',
                                 'ready_at': time.time()})
            print('READY', row['id'], row['duration_group'], flush=True)
            return
        except Exception as exc:
            print('RETRY', row['id'], attempt, repr(exc), flush=True)
            if attempt == 2:
                atomic_json(STORE / 'errors' / (row['id'] + '.json'), {'error': repr(exc), 'id': row['id']})
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cfg = freeze()
    if not args.freeze_only:
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(prepare_one, row): row['id'] for row in cfg['rows']}
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    errors.append({'id': futures[future], 'error': repr(exc)})
        atomic_json(ROOT / 'results/external/data_preparation.json', {'complete': not errors, 'n': 180,
                     'ready': len(list((STORE / 'ready').glob('*.json'))), 'errors': errors, 'updated_at': time.time()})
        if errors:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
