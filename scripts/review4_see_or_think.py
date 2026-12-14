"""See-or-Think (protocol v2): true frame-subset answer readouts -> BALD uncertainty
decomposition (perceptual MI vs reasoning entropy) -> route answer/see/think.

Frozen Video-R1-7B weights, same model/processor/decoder (BF16, SDPA, greedy) as
the review4 Holmes native32/direct32/direct64 profiles. Existing runners are
imported, not edited. The direct_tag prompt of review4_hard_transfer.HardRunner
(defined inside its run()) is replicated verbatim and checked against the
existing direct32 raw outputs in the GPU smoke gate.

Readouts append "<answer" and read the six merged tokens ">A".. ">F" (the exact
tokens Video-R1 greedily emits in direct32). p_full: on the direct32 KV cache
(cropped back before greedy generation). Views (amendment v2): separate prefills
on the even-16 / odd-16 subsets of the same 32 sampled frames; p_text: separate
text-only prefill. v1 KV-cache masking was abandoned after the smoke gate showed
it does not remove visual evidence (see configs amendments).

All raw/log/cache data live under /tmp/tekai324_deer/review4/see_or_think.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from common import ROOT, atomic_json, config, repair_incomplete_tail

OUT = ROOT / 'results/review4/see_or_think'
WORK = Path('/tmp/tekai324_deer/review4/see_or_think')
RUNTIME = WORK / 'runtime'
MANIFEST = ROOT / 'configs/review4_see_or_think_manifest.json'
PROTOCOL = ROOT / 'configs/review4_see_or_think.json'
FROZEN_POLICY = OUT / 'frozen_policy.json'
HOLMES_MAIN = ROOT / 'configs/review4_holmes_manifest.json'
HOLMES_RAW = Path('/tmp/tekai324_deer/review4/holmes/runtime')
SOURCES = ['scripts/review4_see_or_think.py', 'scripts/review4_see_or_think_analysis.py',
           'scripts/review4_see_or_think_prep.py', 'scripts/review4_runtime.py', 'scripts/review4_common.py',
           'scripts/run_round1.py', 'scripts/round2_policy.py', 'scripts/common.py',
           'scripts/prepare_review4_holmes.py', 'scripts/prepare_external.py']
LETTERS = 'ABCDEF'
DIRECT_SUFFIX = '<answer'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def raw_rows(path):
    if not Path(path).exists():
        return []
    text = Path(path).read_text()
    if text and not text.endswith('\n'):
        text = text.rsplit('\n', 1)[0] if '\n' in text else ''
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------- uncertainty
def entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)


def kl(p, q):
    return sum(a * (math.log(a) - math.log(max(b, 1e-12))) for a, b in zip(p, q) if a > 0)


def decompose(view_probs):
    """BALD over views: total=H[mean p_k], aleatoric=mean H[p_k], MI=total-aleatoric."""
    k = len(view_probs)
    mean = [sum(p[i] for p in view_probs) / k for i in range(len(view_probs[0]))]
    total = entropy(mean)
    aleatoric = sum(entropy(p) for p in view_probs) / k
    return {'total': total, 'aleatoric': aleatoric, 'perceptual_mi': max(0.0, total - aleatoric),
            'mean_view_probs': mean}


def features(readouts, view_names):
    """Pre-specified (amendment v2): BALD members are the K=2 true-subset views only
    (even16, odd16); the full-32 readout is NOT a member. MI including full is logged
    as a diagnostic (`perceptual_mi_with_full`) and is never routed on."""
    full = readouts['full']['normalized_option_probs']
    d = decompose([readouts[v]['normalized_option_probs'] for v in view_names])
    d_full = decompose([readouts[v]['normalized_option_probs'] for v in view_names] + [full])
    order = sorted(full, reverse=True)
    return {'perceptual_mi': d['perceptual_mi'], 'aleatoric': d['aleatoric'], 'total': d['total'],
            'perceptual_mi_with_full': d_full['perceptual_mi'],
            'full_entropy': entropy(full), 'full_margin': order[0] - order[1],
            'visual_reliance_kl': kl(full, readouts['text']['normalized_option_probs']),
            'view_answer_agreement': sum(readouts[v]['answer'] == readouts['full']['answer'] for v in view_names) / len(view_names)}


def view_indices(n_frames, spec):
    """True frame subsets of the same sampled frames (amendment v2)."""
    views = {}
    for v in spec:
        if v['kind'] == 'even':
            views[v['name']] = list(range(0, n_frames, 2))
        elif v['kind'] == 'odd':
            views[v['name']] = list(range(1, n_frames, 2))
        else:
            raise ValueError(v)
    return views


# ---------------------------------------------------------------- readout primitives
def tick():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def cache_layer(cache, i):
    layer = cache.layers[i]
    return layer.keys, layer.values


def cache_snapshot(cache):
    n = len(cache.layers)
    return [tuple(t.clone() for t in cache_layer(cache, i)) for i in sorted({0, n // 2, n - 1})], n


def cache_equal(cache, snapshot):
    snap, n = snapshot
    idx = sorted({0, n // 2, n - 1})
    import torch
    return len(cache.layers) == n and all(
        torch.equal(cache_layer(cache, i)[0], k) and torch.equal(cache_layer(cache, i)[1], v)
        for i, (k, v) in zip(idx, snap))


def masked_readout(model, cache, suffix_ids, label_ids, keep=None, tokenizer=None):
    """Option readout on an existing cache. keep=None -> standard 2D path (identical
    to Runner.forward_tokens); keep=bool[L] -> explicit 4D mask hiding cache positions.
    The cache is always cropped back to its trunk length."""
    import torch
    device = label_ids.device
    length = cache.get_seq_length()
    q = len(suffix_ids)
    ids = torch.tensor([suffix_ids], device=device, dtype=torch.long)
    if keep is None:
        mask = torch.ones((1, length + q), device=device, dtype=torch.long)
    else:
        assert keep.shape == (length,) and keep.dtype == torch.bool
        allowed = torch.zeros((q, length + q), dtype=torch.bool, device=device)
        allowed[:, :length] = keep[None, :]
        allowed[:, length:] = torch.ones((q, q), dtype=torch.bool, device=device).tril()
        mask = allowed[None, None]
    started = tick()
    try:
        out = model(input_ids=ids, past_key_values=cache, attention_mask=mask,
                    cache_position=torch.arange(length, length + q, device=device),
                    use_cache=True, logits_to_keep=1)
        logits = out.logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        selected = lp[label_ids]
        probs = selected.exp().cpu().tolist()
        normalized = torch.softmax(selected, -1).cpu().tolist()
        best = int(selected.argmax().item())
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        top = int(logits.argmax().item())
        return {'answer': LETTERS[best], 'option_probs': probs, 'normalized_option_probs': normalized,
                'option_mass': sum(probs), 'margin': normalized[order[0]] - normalized[order[1]],
                'valid': top == int(label_ids[best].item()),
                'unrestricted_next_token': tokenizer.decode([top]) if tokenizer else top,
                'label_logprobs': selected.cpu().tolist(), 'input_tokens': q,
                'masked_positions': 0 if keep is None else int((~keep).sum().item()),
                'seconds': tick() - started}
    finally:
        cache.crop(length)
        if cache.get_seq_length() != length:
            raise RuntimeError('Readout KV cache rollback failed')


def greedy(model_forward, logits, eos, max_new):
    """Same greedy loop as DenseRunner.collect without probes."""
    started = tick()
    generated = []
    for _ in range(max_new):
        token = int(logits.argmax().item())
        generated.append(token)
        if token in eos:
            break
        logits = model_forward(token)
    return generated, tick() - started



def logits_readout(logits, label_ids, tokenizer=None):
    import torch
    logits = logits.float()
    lp = torch.log_softmax(logits, -1)
    selected = lp[label_ids]
    probs = selected.exp().cpu().tolist()
    normalized = torch.softmax(selected, -1).cpu().tolist()
    best = int(selected.argmax().item())
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top = int(logits.argmax().item())
    return {'answer': LETTERS[best], 'option_probs': probs, 'normalized_option_probs': normalized,
            'option_mass': sum(probs), 'margin': normalized[order[0]] - normalized[order[1]],
            'valid': top == int(label_ids[best].item()),
            'unrestricted_next_token': tokenizer.decode([top]) if tokenizer else top,
            'label_logprobs': selected.cpu().tolist()}


def prefill_readout(model, inputs, suffix_ids, label_ids, tokenizer=None):
    """Separate prefill (no cache kept) of prompt + "<answer", read >A..>F."""
    import torch
    suffix = torch.tensor([suffix_ids], device=inputs['input_ids'].device, dtype=inputs['input_ids'].dtype)
    inputs = dict(inputs)
    inputs['input_ids'] = torch.cat([inputs['input_ids'], suffix], -1)
    inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(suffix)], -1)
    started = tick()
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    r = logits_readout(out.logits[0, -1], label_ids, tokenizer)
    r.update(forward_seconds=tick() - started, input_tokens=int(inputs['input_ids'].shape[-1]))
    return r


# ---------------------------------------------------------------- CPU test (tiny random Qwen2.5-VL)
def cpu_test():
    import torch
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config={'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 3, 'num_attention_heads': 4,
                     'num_key_value_heads': 2, 'vocab_size': 300, 'max_position_embeddings': 4096,
                     'rope_scaling': {'type': 'mrope', 'mrope_section': [2, 3, 3]}},
        vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 2, 'out_hidden_size': 64,
                       'patch_size': 14, 'spatial_merge_size': 2, 'temporal_patch_size': 2, 'fullatt_block_indexes': [1],
                       'window_size': 56},
        image_token_id=290, video_token_id=291, vision_start_token_id=292, vision_end_token_id=293, vocab_size=300)
    cfg._attn_implementation = 'sdpa'
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    label_ids = torch.tensor([40, 41, 42, 43, 44, 45])
    suffix = [50, 51]
    text = list(range(10, 30))

    def video_inputs(frame_idx):
        t = len(frame_idx) // 2
        grid = torch.tensor([[t, 4, 4]])
        g = torch.Generator().manual_seed(1)
        base = torch.randn(8, 16, 3 * 14 * 14, generator=g)  # per frame, 16 patches
        sel = base[frame_idx].reshape(t, 2, 16, 3 * 14 * 14).permute(0, 2, 1, 3).reshape(t * 16, 2 * 3 * 14 * 14)
        n_tok = t * 4
        ids = torch.tensor([[1, 2, 3, 292] + [291] * n_tok + [293] + text])
        return {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'pixel_values_videos': sel,
                'video_grid_thw': grid, 'second_per_grid_ts': torch.tensor([1.0])}
    with torch.inference_mode():
        full = video_inputs(list(range(8)))
        def prefill():
            out = model(**full, use_cache=True, logits_to_keep=1)
            return out.past_key_values, out.logits[0, -1]
        def forward(cache):
            def step(token):
                length = cache.get_seq_length()
                out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                            attention_mask=torch.ones((1, length + 1), dtype=torch.long),
                            cache_position=torch.arange(length, length + 1), use_cache=True, logits_to_keep=1)
                return out.logits[0, -1]
            return step
        cache, logits = prefill()
        snap = cache_snapshot(cache)
        r_cache = masked_readout(model, cache, suffix, label_ids, None)
        restored = cache_equal(cache, snap)
        probed, _ = greedy(forward(cache), logits, {299}, 12)
        cache2, logits2 = prefill()
        clean, _ = greedy(forward(cache2), logits2, {299}, 12)
        r_full = prefill_readout(model, full, suffix, label_ids)
        views = view_indices(8, [{'name': 'even', 'kind': 'even'}, {'name': 'odd', 'kind': 'odd'}])
        r_views = {k: prefill_readout(model, video_inputs(v), suffix, label_ids) for k, v in views.items()}
        tids = torch.tensor([[1, 2, 3] + text])
        r_text = prefill_readout(model, {'input_ids': tids, 'attention_mask': torch.ones_like(tids)}, suffix, label_ids)
    diff = lambda a, b: max(abs(x - y) for x, y in zip(a['normalized_option_probs'], b['normalized_option_probs']))
    result = {'cache_restored_exact': restored, 'generation_identical_after_readout': probed == clean,
              'cache_readout_vs_separate_prefill_diff': diff(r_cache, r_full),
              'view_diff_vs_full': {k: diff(v, r_full) for k, v in r_views.items()},
              'text_diff_vs_full': diff(r_text, r_full), 'views': views,
              'view_partition_32': view_indices(32, [{'name': 'e', 'kind': 'even'}, {'name': 'o', 'kind': 'odd'}]),
              'dtype': 'float32_cpu_tiny_random', 'protocol_version': 2, 'updated_at': time.time()}
    vp = result['view_partition_32']
    result['passed'] = bool(restored and probed == clean and result['cache_readout_vs_separate_prefill_diff'] < 1e-4
                            and min(result['view_diff_vs_full'].values()) > 1e-5 and result['text_diff_vs_full'] > 1e-5
                            and sorted(vp['e'] + vp['o']) == list(range(32)) and len(vp['e']) == len(vp['o']) == 16)
    atomic_json(OUT / 'cpu_test.json', result)
    print(json.dumps(result, indent=1))
    assert result['passed'], 'CPU test failed'
    return result


# ---------------------------------------------------------------- frozen protocol
V1_ARCHIVE = ROOT / 'configs/review4_see_or_think.v1_kvmask.json'


def freeze():
    if PROTOCOL.exists() and load(PROTOCOL).get('protocol_version') == 2:
        return verify()
    assert not any(p.stat().st_size for p in RUNTIME.glob('*.jsonl')) if RUNTIME.exists() else True
    amendments = []
    if PROTOCOL.exists():  # archive v1 (KV-mask views) before re-freezing; zero dev/test records exist
        v1 = load(PROTOCOL)
        V1_ARCHIVE.write_text(PROTOCOL.read_text())
        amendments = list(v1.get('amendments', []))
        smoke_v1 = load(OUT / 'smoke_gpu_attempt3_kvmask.json')
        amendments.append({
            'at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'by': 'see_or_think agent (requested by root/user)',
            'file': 'scripts/review4_see_or_think.py + analysis', 'superseded_protocol': str(V1_ARCHIVE.relative_to(ROOT)),
            'superseded_protocol_sha256': sha(V1_ARCHIVE),
            'change': 'Replace KV-cache-masked views (4 views) with TRUE frame-subset prefills: K=2 views (even 16 / odd 16 of the same 32 sampled frames, same prompt/processor), and a real text-only prefill (no video) for p_text. BALD over the 2 views only (full-32 not a member; MI-with-full logged as diagnostic). Router cost now includes the full readout + both view prefills; text-only prefill logged but excluded from router cost (VR not routed). Smoke gates updated (KV-mask gates dropped; real text-only must differ by >0.05 on >=2/3 items; views differ; direct32/direct64/native final answers match existing). Manifest, epsilon, delta, grid quantiles, LTT, test-once rule unchanged; grid feature names unchanged.',
            'reason': 'GPU smoke failed closed: masking ALL video positions in the cache changed the readout by only ' +
                      ', '.join(f"{i['text_readout_diff']:.4f}" for i in smoke_v1['items']) +
                      ' (max abs normalized prob); text/question KV already absorbed the visual evidence, so KV-masked views are not valid perceptual views.',
            'records_at_change': 0})
    manifest = load(MANIFEST)
    old = load(ROOT / 'configs/review4_holmes_runtime.json')
    analysis = __import__('review4_see_or_think_analysis')
    cfg = {'protocol_version': 2, 'frozen_at': time.time(), 'manifest_sha256': sha(MANIFEST),
           'source_sha256': {p: sha(ROOT / p) for p in SOURCES},
           'model': old['models']['videor1'], 'frames': {'direct32': 32, 'native32': 32, 'direct64': 64},
           'max_pixels': old['max_pixels'], 'min_pixels': old['min_pixels'], 'max_new_tokens': old['max_new_tokens'],
           'native_checkpoints': old['checkpoints'], 'attention_implementation': 'sdpa (unchanged, no custom masks)',
           'readout': {'suffix': DIRECT_SUFFIX, 'label_tokens': ['>' + c for c in LETTERS],
                       'note': 'Direct32 greedily emits "<", "answer", ">X"; readouts read the merged >X tokens, normalized over six options.'},
           'views': [{'name': 'even16', 'kind': 'even'}, {'name': 'odd16', 'kind': 'odd'}],
           'view_unit': 'True subset prefill: frames 0,2,..,30 or 1,3,..,31 of the cached 32 uniformly sampled frames; fps recomputed from subset timestamps exactly as get_frames does; same direct_tag prompt and processor settings.',
           'bald_members': ['even16', 'odd16'], 'bald_full_member': False,
           'readouts': {'full': 'direct32 KV cache + "<answer" (cache cropped back before greedy direct32 generation)',
                        'even16/odd16': 'separate prefill of prompt+"<answer" on the subset video',
                        'text': 'separate prefill, same text prompt without video content'},
           'actions': {'direct32': 'direct_tag prompt, 32 frames, greedy generation (same as review4 direct32)',
                       'fixed32': 'native32 trajectory, readout at 32 thought tokens; invalid/early end -> native final (round2_policy.replay_dense fixed budget 32)',
                       'direct64': 'direct_tag prompt, 64 frames, separate prefill (same as review4 direct64)',
                       'full': 'native32 full reasoning final answer'},
           'comparators_logged': {'vmap075': {'name': 'V-MAP075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75}},
           'analysis': analysis.PREREGISTERED,
           'smoke_gates': {'cache_restored_exact': 'all', 'generation_identical_after_readout': 'all',
                           'text_only_readout_differs': 'max abs normalized prob diff > 0.05 on >= 2 of 3 items',
                           'view_readouts_differ': 'some view diff > 1e-3 on >= 1 item',
                           'direct32_direct64_native_final_match_existing': 'all 3 items'},
           'max_gpu_memory_fraction': .24, 'min_free_mib': 28000,
           'resource_amendment': 'User-authorized 2026-12-13/14 (via coordinator): admission min free lowered to 28000 MiB; memory fraction .24, two observations 20 s apart, one worker per GPU, never stop other processes. User accepts risk to co-located jobs.',
           'admission_observations': 2, 'admission_interval_s': 20,
           'max_attempts_per_item': 2, 'max_launches_per_shard': 3, 'shards': 2,
           'shard_rule': 'sorted id index modulo 2 within split; no outcomes',
           'deadline': '2026-12-15T12:00:00+08:00',
           'gold_isolation': 'answer/Explanation removed before model input; gold attached after generation',
           'timing': 'Per-component wall seconds with torch.cuda.synchronize on shared GPUs: diagnostic only, not isolated latency.',
           'limitations': ['Even/odd 16-frame views are interleaved subsets of the same clip, so they probe sensitivity to temporal sampling density, not removal of whole segments.',
                           'Dev uses official Holmes train split videos (test split exhausted); test uses fresh test-split sources, 18/type.'],
           'negative_finding_v1': 'KV-cache masking of video positions does not remove visual evidence (see amendments / smoke_gpu_attempt3_kvmask.json).',
           'amendments': amendments, 'splits': manifest['splits']}
    atomic_json(PROTOCOL, cfg)
    print('FROZEN', PROTOCOL, sha(PROTOCOL), flush=True)
    return cfg, manifest


def verify():
    cfg = load(PROTOCOL)
    assert cfg.get('protocol_version') == 2, 'protocol v2 required'
    assert sha(MANIFEST) == cfg['manifest_sha256'], 'manifest drift'
    for path, digest in cfg['source_sha256'].items():
        assert sha(ROOT / path) == digest, f'Frozen source drift: {path}'
    return cfg, load(MANIFEST)


def split_rows(manifest, split, shard=None, shards=2):
    rows = sorted([r for r in manifest['rows'] if r['split'] == split], key=lambda r: r['id'])
    return rows if shard is None else [r for i, r in enumerate(rows) if i % shards == shard]


# ---------------------------------------------------------------- GPU runner
def build_runner(cfg):
    import torch
    from review4_runtime import DenseRunner
    from review4_common import prompt_for
    from run_round1 import get_frames

    def direct_text(row):
        text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '')
        return text + '\nPlease provide only the single option letter (A, B, C, D, E, or F) within the <answer> </answer> tags.'

    class SoTRunner(DenseRunner):
        def prepare_inputs(self, row):
            if self.cfg.get('prompt_mode') != 'direct_tag':
                return super().prepare_inputs(row)
            # Verbatim copy of review4_hard_transfer.HardRunner.prepare_inputs (direct_tag).
            started = time.perf_counter()
            frames, fps, timestamps = get_frames(row, self.cfg)
            text = prompt_for(row).replace('Put your final answer in \\boxed{}.', '')
            text += '\nPlease provide only the single option letter (A, B, C, D, E, or F) within the <answer> </answer> tags.'
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': text}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)],
                                    fps=fps, do_resize=False, return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': len(frames), 'fps': fps,
                            'timestamps': timestamps, 'frame_shape': list(frames.shape), 'prompt_tokens': inputs.input_ids.shape[-1],
                            'video_grid_thw': inputs.video_grid_thw.tolist()}

        def subset_inputs(self, row, idx):
            """Same direct_tag prompt/processor on a true subset of the cached 32 frames."""
            started = time.perf_counter()
            frames, _, timestamps = get_frames(row, self.cfg)
            frames = frames[idx]
            ts = [timestamps[i] for i in idx]
            fps = max(0.01, (len(ts) - 1) / max(ts[-1] - ts[0], 0.01))  # get_frames definition
            messages = [{'role': 'user', 'content': [{'type': 'video', 'video': 'local'}, {'type': 'text', 'text': direct_text(row)}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)],
                                    fps=fps, do_resize=False, return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': len(idx), 'fps': fps,
                            'prompt_tokens': inputs.input_ids.shape[-1], 'video_grid_thw': inputs.video_grid_thw.tolist()}

        def text_inputs(self, row):
            started = time.perf_counter()
            messages = [{'role': 'user', 'content': [{'type': 'text', 'text': direct_text(row)}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], return_tensors='pt').to('cuda')
            return inputs, {'preprocess_seconds': time.perf_counter() - started, 'frames': 0,
                            'prompt_tokens': inputs.input_ids.shape[-1]}

    model = cfg['model']
    def rcfg(profile):
        return {**config(), 'storage': '/tmp/tekai324_deer', 'model_id': model['id'], 'model_path': model['path'],
                'processor_path': model.get('processor_path', model['path']), 'frames': cfg['frames'][profile],
                'max_pixels': cfg['max_pixels'], 'min_pixels': cfg['min_pixels'], 'max_new_tokens': cfg['max_new_tokens'],
                'checkpoints': cfg['native_checkpoints'], 'max_gpu_memory_fraction': cfg['max_gpu_memory_fraction'],
                'answer_format': 'answer_tag', 'prompt_mode': 'direct_tag' if profile.startswith('direct') else None}
    runner = SoTRunner(rcfg('direct32'))
    tok = runner.tokenizer
    labels = [tok.encode('<answer>' + c, add_special_tokens=False) for c in LETTERS]
    suffix = tok.encode(DIRECT_SUFFIX, add_special_tokens=False)
    assert all(len(x) == len(suffix) + 1 and x[:-1] == suffix for x in labels), labels
    runner.sot_labels = torch.tensor([x[-1] for x in labels], device='cuda')
    runner.sot_suffix = suffix
    runner.rcfg = rcfg
    return runner


def model_row_of(row):
    r = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
    r.update(answer='', split='see_or_think_' + row.get('split', 'x'))
    return r


def direct32_with_probes(runner, mrow, cfg, probes=True):
    import torch
    with torch.inference_mode():  # amendment (root): autograd retained activations -> OOM at 0.24 cap
        return _direct32_with_probes(runner, mrow, cfg, probes)


def _direct32_with_probes(runner, mrow, cfg, probes=True):
    from review4_common import semantic_answer
    runner.cfg = runner.rcfg('direct32')
    runner.n_options = 6
    t0 = tick()
    inputs, meta = runner.prepare_inputs(mrow)
    t1 = tick()
    out = runner.model(**inputs, use_cache=True, logits_to_keep=1)
    cache, logits = out.past_key_values, out.logits[0, -1]
    t2 = tick()
    readouts, pmeta = None, None
    if probes:
        snapshot = cache_snapshot(cache)
        readouts = {'full': masked_readout(runner.model, cache, runner.sot_suffix, runner.sot_labels, None, runner.tokenizer)}
        readouts['full']['preprocess_seconds'] = 0.0
        pmeta = {'cache_restored_exact': cache.get_seq_length() == inputs['input_ids'].shape[-1] and cache_equal(cache, snapshot)}
        del snapshot
    step = lambda token: runner.forward_tokens([token], cache).logits[0, -1]
    generated, decode_s = greedy(step, logits, runner.eos, cfg['max_new_tokens'])
    text = runner.tokenizer.decode(generated, skip_special_tokens=False)
    rec = {'text': text, 'token_ids': generated, 'tokens': len(generated),
           'final_answer': semantic_answer(text, list(mrow['choices'])),
           'preprocess_seconds': t1 - t0, 'prefill_seconds': t2 - t1, 'decode_seconds': decode_s,
           'prompt_tokens': meta['prompt_tokens'], 'video_grid_thw': meta['video_grid_thw'], 'frames': meta['frames']}
    del cache, out, inputs
    if probes:
        n = meta['frames']
        views = view_indices(n, cfg['views'])
        for name, idx in views.items():
            t = tick()
            vin, vmeta = runner.subset_inputs(mrow, idx)
            pre = tick() - t
            r = prefill_readout(runner.model, vin, runner.sot_suffix, runner.sot_labels, runner.tokenizer)
            r.update(preprocess_seconds=pre, seconds=pre + r['forward_seconds'], prompt_tokens=vmeta['prompt_tokens'],
                     video_grid_thw=vmeta['video_grid_thw'], fps=vmeta['fps'], frames=vmeta['frames'])
            readouts[name] = r
            del vin
        t = tick()
        tin, tmeta = runner.text_inputs(mrow)
        pre = tick() - t
        r = prefill_readout(runner.model, tin, runner.sot_suffix, runner.sot_labels, runner.tokenizer)
        r.update(preprocess_seconds=pre, seconds=pre + r['forward_seconds'], prompt_tokens=tmeta['prompt_tokens'])
        readouts['text'] = r
        pmeta.update(views_frame_indices=views, n_frames=n)
    return rec, readouts, pmeta


def collect_item(runner, row, cfg):
    from review4_common import regrade
    mrow = model_row_of(row)
    started = time.time()
    d32, readouts, pmeta = direct32_with_probes(runner, mrow, cfg)
    names = [v['name'] for v in cfg['views']]
    feats = features(readouts, names)
    runner.cfg = runner.rcfg('direct64')
    d64 = runner.collect(mrow, collect_probes=False)
    runner.cfg = runner.rcfg('native32')
    nat = runner.collect(mrow, collect_probes=True)
    for r in (d64, nat):
        r['gold'] = row['answer']
        r.update(regrade(r, list(row['choices'])))
        r.pop('label_to_original', None)
    return {'id': row['id'], 'split': row['split'], 'source_group': row['source_group'], 'subject': row['subject'],
            'gold': row['answer'], 'model_input_gold_redacted': True, 'started_at': started, 'finished_at': time.time(),
            'direct32': {**d32, 'correct': d32['final_answer'] == row['answer']},
            'readouts': readouts, 'probe_meta': pmeta, 'features': feats,
            # Router probe cost: full readout + both view prefills (preprocess+forward). Text prefill excluded (VR not routed).
            'probe_seconds_total': readouts['full']['seconds'] + sum(readouts[v]['seconds'] for v in names),
            'text_probe_seconds': readouts['text']['seconds'],
            'readout_matches_direct32': readouts['full']['answer'] == d32['final_answer'],
            'direct64': d64, 'native32': nat}


def admission(gpu, min_free):
    snaps = []
    for i in range(2):
        if i:
            time.sleep(20)
        text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
        free, util = map(int, text.strip().split(','))
        assert free >= min_free, f'GPU{gpu} free {free} < {min_free}'
        snaps.append({'physical_gpu': gpu, 'free_mib': free, 'utilization': util, 'at': time.time()})
    return snaps


def smoke(gpu):
    """GPU gate on already-used main-Holmes nested64 items (never dev/test)."""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cfg, _ = verify()
    snaps = admission(gpu, cfg['min_free_mib'])
    atomic_json(OUT / 'smoke_status.json', {'pid': os.getpid(), 'stage': 'admitted', 'physical_gpu': gpu, 'admission': snaps, 'at': time.time()})
    main = {r['id']: r for r in load(HOLMES_MAIN)['rows']}
    existing = {}
    for profile in ('direct32', 'direct64', 'native32'):
        for path in HOLMES_RAW.glob(profile + '__shard*.jsonl'):
            if not path.stem.endswith('_errors'):
                for r in raw_rows(path):
                    existing[(profile, r['id'])] = r
    nested = sorted(load(ROOT / 'configs/review4_holmes_runtime.json')['nested64_ids'])[:3]
    runner = build_runner(cfg)
    items = []
    diff = lambda a, b: max(abs(x - y) for x, y in zip(a['normalized_option_probs'], b['normalized_option_probs']))
    for item_id in nested:
        row = dict(main[item_id], split='smoke')
        rec = collect_item(runner, row, cfg)
        clean, _, _ = direct32_with_probes(runner, model_row_of(row), cfg, probes=False)
        r = rec['readouts']
        items.append({
            'id': item_id,
            'cache_restored_exact': rec['probe_meta']['cache_restored_exact'],
            'generation_identical_to_no_probe': clean['token_ids'] == rec['direct32']['token_ids'],
            'text_readout_diff': diff(r['text'], r['full']),
            'view_readout_diffs': {v['name']: diff(r[v['name']], r['full']) for v in cfg['views']},
            'view_vs_view_diff': diff(r[cfg['views'][0]['name']], r[cfg['views'][1]['name']]),
            'readout_answers': {k: v['answer'] for k, v in r.items()},
            'readout_matches_direct32': rec['readout_matches_direct32'],
            'direct32_matches_existing': rec['direct32']['final_answer'] == existing[('direct32', item_id)]['final_answer'],
            'direct32_text_identical_existing': rec['direct32']['text'] == existing[('direct32', item_id)]['text'],
            'direct64_matches_existing': rec['direct64']['final_answer'] == existing[('direct64', item_id)]['final_answer'],
            'native_final_matches_existing': rec['native32']['final_answer'] == existing[('native32', item_id)]['final_answer'],
            'native_tokens_identical_existing': rec['native32']['token_ids'] == existing[('native32', item_id)]['token_ids'],
            'features': rec['features'], 'probe_seconds_total': rec['probe_seconds_total'],
            'text_probe_seconds': rec['text_probe_seconds'],
            'view_seconds': {v['name']: r[v['name']]['seconds'] for v in cfg['views']},
            'direct32_prefill_seconds': rec['direct32']['prefill_seconds']})
    gates = {'cache_restored_exact': all(i['cache_restored_exact'] for i in items),
             'generation_identical_after_readout': all(i['generation_identical_to_no_probe'] for i in items),
             'text_only_readout_differs_gt_0.05_on_2of3': sum(i['text_readout_diff'] > .05 for i in items) >= 2,
             'view_readouts_differ': any(max(i['view_readout_diffs'].values()) > 1e-3 for i in items),
             'direct32_matches_existing': all(i['direct32_matches_existing'] for i in items),
             'direct64_matches_existing': all(i['direct64_matches_existing'] for i in items),
             'native_final_matches_existing': all(i['native_final_matches_existing'] for i in items)}
    result = {'passed': all(gates.values()), 'gates': gates, 'items': items, 'admission': snaps, 'physical_gpu': gpu,
              'pid': os.getpid(), 'protocol_sha256': sha(PROTOCOL), 'protocol_version': 2, 'updated_at': time.time(),
              'diagnostic_only': ['native_tokens_identical_existing', 'direct32_text_identical_existing', 'readout_matches_direct32']}
    atomic_json(OUT / 'smoke_gpu.json', result)
    print(json.dumps(result, indent=1), flush=True)
    if not result['passed']:
        raise SystemExit('SMOKE_FAILED')


def worker(gpu, split, shard):
    import fcntl
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cfg, manifest = verify()
    smoke_result = load(OUT / 'smoke_gpu.json')
    assert smoke_result['passed'] and smoke_result['protocol_sha256'] == sha(PROTOCOL), 'Smoke gate not passed'
    policy_sha = None
    if split == 'test':
        assert FROZEN_POLICY.exists(), 'Test generation requires frozen_policy.json'
        policy_sha = sha(FROZEN_POLICY)
        assert load(FROZEN_POLICY)['protocol_sha256'] == sha(PROTOCOL)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    lock = (RUNTIME / f'{split}__shard{shard}.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = OUT / f'worker_{split}_shard{shard}_status.json'
    def state(stage, **extra):
        atomic_json(state_path, {'stage': stage, 'pid': os.getpid(), 'physical_gpu': gpu, 'split': split, 'shard': shard,
                                 'updated_at': time.time(), **extra})
    state('admission')
    snaps = admission(gpu, cfg['min_free_mib'])
    state('loading_model', admission=snaps)
    import torch
    runner = build_runner(cfg)
    rows = split_rows(manifest, split, shard, cfg['shards'])
    target = RUNTIME / f'{split}__shard{shard}.jsonl'
    errors = RUNTIME / f'{split}__shard{shard}_errors.jsonl'
    repair_incomplete_tail(target)
    done = {r['id'] for r in raw_rows(target)}
    attempts = Counter()
    for e in raw_rows(errors):
        attempts[e['id']] = max(attempts[e['id']], e['attempt'])
    exhausted = []
    for row in rows:
        if row['id'] in done:
            continue
        ready = WORK / 'ready' / (row['id'] + '.json')
        while not ready.exists():
            state('waiting_for_media', completed=len(done), expected=len(rows), current_id=row['id'])
            time.sleep(10)
        while row['id'] not in done:
            if attempts[row['id']] >= cfg['max_attempts_per_item']:
                exhausted.append(row['id'])
                break
            try:
                state('collecting', completed=len(done), expected=len(rows), current_id=row['id'], exhausted=exhausted)
                rec = collect_item(runner, row, cfg)
                rec.update(physical_gpu=gpu, protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                           frozen_policy_sha256=policy_sha, model_id=cfg['model']['id'], model_revision=cfg['model']['revision'],
                           execution_condition='shared_diagnostic_uncontrolled_not_latency')
                with target.open('a') as stream:
                    stream.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    stream.flush(); os.fsync(stream.fileno())
                done.add(row['id'])
                print('SOT', split, shard, len(done), '/', len(rows), row['id'], flush=True)
            except Exception as exc:
                attempts[row['id']] += 1
                with errors.open('a') as stream:
                    stream.write(json.dumps({'id': row['id'], 'attempt': attempts[row['id']], 'error': repr(exc),
                                             'traceback': traceback.format_exc(), 'at': time.time()}) + '\n')
                print('ERROR', row['id'], repr(exc), flush=True)
                torch.cuda.empty_cache()
    state('complete', completed=len(done), expected=len(rows), exhausted=exhausted)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-test', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpu', type=int, choices=range(6))
    parser.add_argument('--split', choices=['dev', 'test'])
    parser.add_argument('--shard', type=int, choices=[0, 1])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cpu_test:
        cpu_test()
    elif args.freeze:
        freeze()
    elif args.smoke:
        smoke(args.gpu)
    else:
        try:
            worker(args.gpu, args.split, args.shard)
        except BaseException as exc:
            atomic_json(OUT / f'worker_{args.split}_shard{args.shard}_failure.json',
                        {'pid': os.getpid(), 'gpu': args.gpu, 'error': repr(exc), 'traceback': traceback.format_exc(),
                         'updated_at': time.time(), 'partial_raw_preserved': True})
            raise
