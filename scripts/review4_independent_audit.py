"""Independent CPU audit of frozen harder-video collection and complete groups.

Writes only results/review4/hard_audit. Never launches or initializes CUDA.
Partial group counts are exposed; partial quality aggregates are withheld.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review4/hard_audit'
STORE = Path('/tmp/tekai324_deer/review4/holmes')
MANIFEST = ROOT / 'configs/review4_holmes_manifest.json'
PROTOCOL = ROOT / 'configs/review4_holmes_runtime.json'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    if not Path(path).exists():
        return []
    data = Path(path).read_bytes()
    if data and not data.endswith(b'\n'):
        data = data.rsplit(b'\n', 1)[0] if b'\n' in data else b''
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def preflight():
    started = time.perf_counter()
    cfg, manifest = load(PROTOCOL), load(MANIFEST)
    assert sha(MANIFEST) == cfg['manifest_sha256']
    for path, digest in cfg['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    assert cfg['nested64_ids'] == manifest['nested64']['ids']
    rows = manifest['rows']
    assert len(rows) == len({r['id'] for r in rows}) == len({r['source_group'] for r in rows}) == 140
    assert Counter(r['subject'] for r in rows) == {t: 20 for t in manifest['types']}
    nested = [r for r in rows if r['id'] in cfg['nested64_ids']]
    assert len(nested) == 28 and Counter(r['subject'] for r in nested) == {t: 4 for t in manifest['types']}

    from review4_common import parser_selfcheck, semantic_answer, runner_class
    from prepare_review4_holmes import select_questions, source_exclusions
    from common import prompt_for
    parser_cases = parser_selfcheck()
    additional_cases = [('<answer>F</answer><answer>invalid</answer>', 'ABCDEF', None),
                        ('<ANSWER>F</ANSWER>', 'ABCDEF', 'F'),
                        ('Answer: G', 'ABCDEF', None), ('The answer is A. Final answer: F', 'ABCDEF', 'F'),
                        ('Final answer is a dog', 'ABCDEF', None),
                        ('\\boxed{F} then \\boxed{G}', 'ABCDEF', None)]
    for text, available, answer in additional_cases:
        assert semantic_answer(text, available) == answer
    test = load(STORE / 'metadata/test_Video-Holmes.json')
    train = load(STORE / 'metadata/train_Video-Holmes.json')
    assert sha(STORE / 'metadata/test_Video-Holmes.json') == manifest['annotation_sha256']
    assert sha(STORE / 'metadata/train_Video-Holmes.json') == manifest['train_annotation_sha256']
    assert not {r['video ID'] for r in test} & {r['video ID'] for r in train}
    index = load(STORE / 'zip_indexes/videos.zip.json')
    members_list = index['members'] if isinstance(index, dict) else index
    members = {Path(r['filename']).stem: r for r in members_list}
    excluded, origins = source_exclusions()
    sampled, _ = select_questions(test, members, excluded)
    blinded, _ = select_questions([{k: v for k, v in r.items() if k not in {'Answer', 'Explanation'}} for r in test], members, excluded)
    key = lambda r: (str(r['video ID']), str(r['Question ID']))
    assert [key(r) for r in sampled] == [key(r) for r in blinded]
    assert [f'holmes_{r["video ID"]}_{r["Question ID"]}' for r in sampled] == [r['id'] for r in rows]
    assert not {r['youtube_id'] for r in rows} & excluded
    gold_prompt_checks = 0
    for row in rows:
        model_row = {k: v for k, v in row.items() if k not in {'answer', 'Explanation', 'explanation', 'original_answer'}}
        model_row.update(answer='', split='frozen_review4_transfer')
        assert model_row['answer'] == '' and not {'Explanation', 'explanation', 'original_answer'} & model_row.keys()
        poisoned = {**model_row, 'answer': 'POISON', 'explanation': 'POISON'}
        assert prompt_for(model_row) == prompt_for(poisoned)
        gold_prompt_checks += 1

    # Exact collect-loop compatibility: ignore only the declared label regex.
    old = ast.parse((ROOT / 'scripts/round2_runtime.py').read_text())
    new = ast.parse((ROOT / 'scripts/review4_runtime.py').read_text())
    method = lambda tree, name: next(m for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'DenseRunner'
                                   for m in c.body if isinstance(m, ast.FunctionDef) and m.name == name)
    expected = ast.dump(method(old, 'collect'), include_attributes=False).replace('[ABCDE]', '[ABCDEFGHIJ]')
    assert expected == ast.dump(method(new, 'collect'), include_attributes=False), 'Undeclared decoding-loop difference'
    assert ast.dump(method(old, 'prepare_inputs'), include_attributes=False) == ast.dump(method(new, 'prepare_inputs'), include_attributes=False)

    # CPU-only fake cache: real isolated branch code, success and exception.
    import torch
    import run_round1
    assert not torch.cuda.is_initialized()
    prior_sync = run_round1.sync_time
    run_round1.sync_time = lambda: 0.0
    General = runner_class()
    class Cache:
        def __init__(self): self.length = 19
        def get_seq_length(self): return self.length
        def crop(self, length): self.length = length
    class Tokenizer:
        def encode(self, text, **kwargs): return [ord(c) for c in text]
        def decode(self, ids, **kwargs): return ''.join(chr(x) for x in ids if x)
    obj = object.__new__(General)
    obj.tokenizer, obj.label_ids, obj.n_options = Tokenizer(), torch.tensor([ord(c) for c in 'ABCDEFGHIJ']), 6
    def forwarded(ids, cache):
        cache.length += len(ids)
        logits = torch.full((1, 1, 256), -20.)
        logits[0, 0, ord('F')] = 20.
        return SimpleNamespace(logits=logits)
    obj.forward_tokens = forwarded
    cache = Cache()
    branch = obj.branch(cache, '\n</think>\n<answer>')
    assert cache.length == 19 and branch['answer'] == 'F' and branch['valid'] and len(branch['normalized_option_probs']) == 6
    def invalid_forwarded(ids, cache):
        result = forwarded(ids, cache)
        result.logits[0, 0, ord('G')] = 30.
        return result
    obj.forward_tokens = invalid_forwarded
    invalid_branch = obj.branch(cache, 'suffix')
    assert cache.length == 19 and not invalid_branch['valid'] and invalid_branch['answer'] == 'F'
    def broken(ids, cache):
        cache.length += len(ids)
        raise RuntimeError('Injected branch failure')
    obj.forward_tokens = broken
    try:
        obj.branch(cache, 'suffix')
        raise AssertionError('Expected failure')
    except RuntimeError as error:
        assert str(error) == 'Injected branch failure'
    assert cache.length == 19

    # Run the actual collect implementation on a CPU fake model. F must be
    # recognized before its closing box and preserved as the initial decision.
    import review4_runtime
    review4_runtime.sync_time = lambda: 0.0
    class FakeDense:
        collect = review4_runtime.DenseRunner.collect
        def __init__(self):
            self.cfg = {'answer_format': 'boxed', 'max_new_tokens': 128,
                        'checkpoints': [0, 8, 16, 32], 'initial_threshold': .97}
            self.tokenizer = Tokenizer()
            self.label_ids = torch.tensor([ord(c) for c in 'ABCDEFGHIJ'])
            self.eos = {0}
            self.sequence = list(map(ord, '\\boxed{F}<think>reason</think>\\boxed{A}')) + [0]
            self.index = 0
            self.model = self.prefill
        def logits(self):
            result = torch.full((1, 1, 256), -20.)
            result[0, 0, self.sequence[self.index]] = 20.
            return SimpleNamespace(logits=result, past_key_values=Cache())
        def prefill(self, **kwargs): return self.logits()
        def prepare_inputs(self, row): return {}, {}
        def forward_tokens(self, ids, cache):
            self.index += 1
            return self.logits()
    fake_row = {'id': 'CPU_F', 'video_id': 'CPU_F', 'subject': 'test', 'split': 'test',
                'choices': {c: c for c in 'ABCDEF'}, 'answer': ''}
    full_fake = FakeDense().collect(fake_row, collect_probes=False)
    prefix_fake = FakeDense().collect(fake_row, policy={'name': 'label0', 'gate': 'label', 'mode': 'full', 'gate_threshold': 0.}, collect_probes=False)
    assert full_fake['prefix_answer']['answer'] == full_fake['initial']['answer'] == 'F'
    assert full_fake['final_answer'] == 'A'
    assert prefix_fake['final_answer'] == 'F' and prefix_fake['exit_stage'] == 'initial'
    assert prefix_fake['initial'] is None and prefix_fake['full_tokens'] == len('\\boxed{F')
    assert not torch.cuda.is_initialized()
    run_round1.sync_time = prior_sync

    ready = []
    for row in rows:
        marker = STORE / 'ready' / (row['id'] + '.json')
        if not marker.exists():
            continue
        m = load(marker)
        assert m['manifest_sha256'] == sha(MANIFEST) and m['archive_crc_verified']
        raw = Path(row['video_path']).read_bytes()
        assert (zlib.crc32(raw) & 0xffffffff) == row['archive_member']['crc'] == m['media_crc32']
        assert hashlib.sha256(raw).hexdigest() == m['media_sha256']
        for frames, view in m['cached_frames'].items():
            assert sha(view['path']) == view['sha256']
            with np.load(view['path']) as data:
                assert data['frames'].shape[0] == len(data['timestamps']) == int(frames)
                assert data['frames'].dtype == np.uint8 and np.all(np.diff(data['timestamps']) >= 0)
        ready.append(row['id'])
    result = {'passed': True, 'cpu_only': True, 'cuda_initialized': False,
              'protocol_sha256': sha(PROTOCOL), 'manifest_sha256': sha(MANIFEST),
              'source_hashes_match': True, 'route_sha256': cfg['route_frozen_sha256'],
              'parser_cases': parser_cases + len(additional_cases),
              'F_initial_prefix_and_full_cpu_decoder_checks': True,
              'branch_success_exception_rollback_and_F_G_validity_checks': True,
              'collect_loop_AST_diff_only_A_to_J_regex': True,
              'sampling_and_answer_explanation_poisoning_invariance': True,
              'known_original_youtube_exclusions': len(excluded), 'train_test_video_disjoint': True,
              'gold_prompt_invariance_checks': gold_prompt_checks, 'ready_CRC_and_sha_verified': len(ready),
              'ready_media_complete': len(ready) == 140,
              'nested64_ids_exact_manifest_match': True, 'elapsed_seconds': time.perf_counter() - started,
              'source_exposure_caveat': 'Exact known source IDs only; cross-benchmark/released training exposure not universally excluded.'}
    save('preflight.json', result)
    return result


def boot_delta(a, b, subjects, seed=2026121501):
    diff = np.asarray(a, int) - np.asarray(b, int)
    gains = int(np.sum(diff > 0))
    harms = int(np.sum(diff < 0))
    discordant = gains + harms
    exact_p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(gains, harms) + 1)) / 2 ** discordant) if discordant else 1.
    rng = np.random.default_rng(seed)
    parts = []
    for group in sorted(set(subjects)):
        ix = np.array([i for i, t in enumerate(subjects) if t == group])
        parts.append(diff[ix[rng.integers(0, len(ix), (5000, len(ix)))]].sum(axis=1))
    return {'delta': float(diff.mean()), 'source_type_stratified_bootstrap_95ci': np.quantile(sum(parts)/len(diff), [.025, .975]).tolist(),
            'harms': harms, 'gains': gains, 'discordant_n': discordant,
            'mcnemar_exact_p_descriptive_uncorrected': exact_p,
            'inference_caveat': 'Descriptive multiple comparisons; p>0.05 is not equivalence or noninferiority.'}


def complete_groups():
    from review4_common import regrade
    from review4_headroom import replay_route, cheap_features, auc
    from round2_policy import replay_dense
    from tokenizers import Tokenizer
    cfg, manifest = load(PROTOCOL), load(MANIFEST)
    protocol_sha = sha(PROTOCOL)
    for path, digest in cfg['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    sources = {r['id']: r for r in manifest['rows']}
    complete, progress = {}, {}
    for profile in cfg['profiles']:
        expected = set(cfg['nested64_ids']) if profile.endswith('64') else set(sources)
        paths = [STORE / 'runtime' / f'{profile}__shard{s}.jsonl' for s in range(cfg['shards'])]
        rows = sum([read(p) for p in paths], [])
        ids = [r['id'] for r in rows]
        assert len(ids) == len(set(ids)) and set(ids) <= expected
        progress[profile] = {'completed': len(rows), 'expected': len(expected), 'complete': set(ids) == expected}
        if set(ids) != expected:
            continue
        rows.sort(key=lambda r: r['id'])
        tokenizer = Tokenizer.from_file(str(Path(cfg['models']['videor1']['path']) / 'tokenizer.json')) if profile.startswith('native') else None
        for row in rows:
            src = sources[row['id']]
            assert row['protocol_sha256'] == sha(PROTOCOL) and row['manifest_sha256'] == sha(MANIFEST)
            assert row['model_input_gold_redacted'] and row['gold'] == src['answer']
            assert row['source_group'] == src['source_group'] and row['subject'] == src['subject']
            assert row['frames'] == (64 if profile.endswith('64') else 32)
            marker = load(STORE / 'ready' / (row['id'] + '.json'))
            view = marker['cached_frames']['64' if profile.endswith('64') else '32']
            assert row['cached_frames_sha256'] == view['sha256'] == sha(view['path'])
            assert row['full_correct'] == (row['final_answer'] == row['gold'])
            assert regrade(row, src['choices'])['final_answer'] == row['final_answer']
            assert len(row['token_ids']) == row['full_tokens']
            if profile.startswith('direct'):
                assert row['checkpoints'] == []
            for cp in row['checkpoints']:
                p = cp['neutral']
                assert len(p['normalized_option_probs']) == 6 and abs(sum(p['normalized_option_probs']) - 1) < 1e-5
                assert p['valid'] == (p['unrestricted_next_token'] in src['choices'])
                assert not p['valid'] or p['answer'] == p['unrestricted_next_token']
                assert p['generated_tokens'] == 1
                assert cp['thought_tokens'] in cfg['checkpoints']
            if profile.startswith('native'):
                eos = {tokenizer.token_to_id('<|im_end|>'), tokenizer.token_to_id('<|endoftext|>')}
                start, expected_cp = None, []
                for n in range(1, len(row['token_ids'])+1):
                    if row['token_ids'][n-1] in eos:
                        break
                    text = tokenizer.decode(row['token_ids'][:n], skip_special_tokens=False)
                    if start is None and '<think>' in text:
                        start = n
                    thought = n-start if start is not None else 0
                    if start is not None and '</think>' not in text and len(expected_cp) < len(cfg['checkpoints']) and thought >= cfg['checkpoints'][len(expected_cp)]:
                        expected_cp.append((thought, n))
                    if '</think>' in text or len(expected_cp) == len(cfg['checkpoints']):
                        break
                assert [(c['thought_tokens'], c['total_tokens']) for c in row['checkpoints']] == expected_cp
        complete[profile] = rows
    result = {'scope': 'Only complete frozen profile groups have quality aggregates.', 'progress': progress,
              'protocol_sha256': protocol_sha, 'manifest_sha256': sha(MANIFEST),
              'source_sha256': cfg['source_sha256'],
              'raw_groups': {p: {'n': len(rows), 'source_groups': len({r['source_group'] for r in rows}),
                            'correct': sum(r['full_correct'] for r in rows), 'truncated_n': sum(r['truncated'] for r in rows)} for p, rows in complete.items()}}
    for profile, rows in complete.items():
        paths = [STORE / 'runtime' / f'{profile}__shard{s}.jsonl' for s in range(cfg['shards'])]
        result['raw_groups'][profile].update({'audit_passed': True,
            'raw_files': [{'path': str(p), 'sha256': sha(p)} for p in paths],
            'summary_agreement_verified': False, 'summary_sha256': None})
        summary_path = ROOT / 'results/review4' / f'{profile}_summary.json'
        if not summary_path.exists() or not load(summary_path).get('complete'):
            continue
        summary = load(summary_path)
        assert summary['completed'] == len(rows) == summary['expected']
        assert summary['protocol_sha256'] == protocol_sha and summary['manifest_sha256'] == sha(MANIFEST)
        assert summary['source_groups'] == len({r['source_group'] for r in rows})
        assert summary['truncated_n'] == sum(r['truncated'] for r in rows)
        for cell in summary['table']:
            sub = [r for r in rows if cell['subject'] == 'pooled' or r['subject'] == cell['subject']]
            policy = cell['policy']
            if policy['mode'] == 'route32':
                pp = [replay_route(r, policy) for r in sub]
                pp = [{'answer': p['answer'], 'tokens': p['output'], 'probe_input_tokens': p['probe_input']} for p in pp]
            else:
                pp = [replay_dense(r, policy) for r in sub]
            assert cell['n'] == len(sub)
            assert cell['correct'] == sum(p['answer'] == r['gold'] for p, r in zip(pp, sub))
            assert abs(cell['accuracy'] - cell['correct']/len(sub)) < 1e-12
            assert abs(cell['mean_output_tokens'] - float(np.mean([p['tokens'] for p in pp]))) < 1e-9
            assert abs(cell['mean_probe_input_tokens'] - float(np.mean([p.get('probe_input_tokens', 0) for p in pp]))) < 1e-9
            assert cell['harms'] == sum(r['full_correct'] and p['answer'] != r['gold'] for r, p in zip(sub, pp))
            assert cell['gains'] == sum(not r['full_correct'] and p['answer'] == r['gold'] for r, p in zip(sub, pp))
        result['raw_groups'][profile].update({'summary_agreement_verified': True, 'summary_sha256': sha(summary_path)})
    for profile in ['native32', 'native64']:
        if profile not in complete:
            continue
        rows = complete[profile]
        policies = cfg['policies']
        predictions = {p['name']: [replay_dense(r, p) for r in rows] for p in policies}
        route = load(ROOT / 'results/review4/headroom/route_frozen.json')['selected']['policy']
        predictions[route['name']] = [dict(answer=p['answer'], tokens=p['output'], probe_input_tokens=p['probe_input']) for p in [replay_route(r, route) for r in rows]]
        direct = 'direct64' if profile.endswith('64') else 'direct32'
        if direct in complete:
            by_id = {r['id']: r for r in complete[direct]}
            predictions['direct'] = [{'answer': by_id[r['id']]['final_answer'], 'tokens': by_id[r['id']]['full_tokens']} for r in rows]
        correct = {name: [p['answer'] == r['gold'] for p, r in zip(ps, rows)] for name, ps in predictions.items()}
        table = []
        for name, ps in predictions.items():
            table.append({'policy': name, 'n': len(rows), 'correct': sum(correct[name]), 'accuracy': sum(correct[name])/len(rows),
                          'output': float(np.mean([p['tokens'] for p in ps])),
                          'probe_input': float(np.mean([p.get('probe_input_tokens', 0) for p in ps])),
                          'vs_full': boot_delta(correct[name], correct['full'], [r['subject'] for r in rows]),
                          'vs_fixed32': boot_delta(correct[name], correct['fixed32'], [r['subject'] for r in rows])})
            if 'direct' in correct:
                table[-1]['vs_direct'] = boot_delta(correct[name], correct['direct'], [r['subject'] for r in rows])
        valid_ids = [i for i, r in enumerate(rows) if cheap_features(r) is not None]
        score = [cheap_features(rows[i])['low_margin32'] for i in valid_ids]
        short = np.array([correct['fixed32'][i] for i in valid_ids], bool)
        full = np.array([correct['full'][i] for i in valid_ids], bool)
        rescue, ruin = ~short & full, short & ~full
        event = short != full
        def auc_interval(labels, scores, strata, seed=2026121503):
            labels, scores = np.asarray(labels), np.asarray(scores)
            if len(labels) < 2 or len(set(labels)) < 2:
                return None
            rng = np.random.default_rng(seed)
            values = []
            for _ in range(4000):
                parts = []
                for subject in sorted(set(strata)):
                    ix = np.array([i for i, t in enumerate(strata) if t == subject])
                    parts.extend(ix[rng.integers(0, len(ix), len(ix))])
                value = auc(labels[parts], scores[parts])
                if value is not None:
                    values.append(value)
            return {'auroc': auc(labels, scores), 'source_type_stratified_95ci': np.quantile(values, [.025, .975]).tolist(),
                    'valid_draws': len(values), 'draws': 4000}
        valid_subjects = np.array([rows[i]['subject'] for i in valid_ids])
        result[profile] = {'table': table, 'signal': {'valid_cp32_n': len(valid_ids), 'rescue': int(rescue.sum()), 'ruin': int(ruin.sum()),
              'auroc_short_wrong': auc(~short, score), 'auroc_rescue_vs_all': auc(rescue, score),
              'auroc_rescue_vs_ruin_only': auc(rescue[event], np.asarray(score)[event]),
              'short_wrong_source_ci': auc_interval(~short, score, valid_subjects),
              'rescue_all_source_ci': auc_interval(rescue, score, valid_subjects),
              'rescue_ruin_source_ci': auc_interval(rescue[event], np.asarray(score)[event], valid_subjects[event]),
              'conditional_caveat': 'Gold-conditioned descriptive subset only, not observable controller information.'}}
    if 'native64' in complete and 'native32' in complete:
        rows64 = complete['native64']
        by32 = {r['id']: r for r in complete['native32']}
        rows32 = [by32[r['id']] for r in rows64]
        result['matched_32_vs_64'] = {'n': len(rows64), 'nested_exact_ids': set(by32) >= {r['id'] for r in rows64}, 'table': []}
        for p in cfg['policies']:
            a, b = [replay_dense(r, p) for r in rows64], [replay_dense(r, p) for r in rows32]
            result['matched_32_vs_64']['table'].append({'policy': p['name'],
                '32_correct': sum(x['answer'] == r['gold'] for x, r in zip(b, rows32)),
                '64_correct': sum(x['answer'] == r['gold'] for x, r in zip(a, rows64)),
                'delta_64_minus_32': boot_delta([x['answer'] == r['gold'] for x, r in zip(a, rows64)], [x['answer'] == r['gold'] for x, r in zip(b, rows32)], [r['subject'] for r in rows64])})
    assert sha(PROTOCOL) == protocol_sha, 'Protocol changed during independent audit'
    save('complete_groups.json', result)
    return result


def utility_audit():
    """Audit exported coefficients/decision isolation only; never fit or tune."""
    import review4_utility_probe as utility
    frozen_path = ROOT / 'results/review4/utility_probe/frozen_models.json'
    frozen = load(frozen_path)
    assert sha(ROOT / 'scripts/review4_utility_probe.py') == frozen['design']['script_sha256']
    rows = []
    for path, digest in frozen['design']['input_sha256'].items():
        assert sha(ROOT / path) == digest
        rows.extend(read(ROOT / path))
    assert len(rows) == len({r['source_group'] for r in rows}) == 660
    assert frozen['design']['new_target_inputs_read'] == []
    assert frozen['design']['hyperparameter_search'] is False and frozen['design']['threshold_search'] is False
    checks, validity, signed = Counter(), Counter(), Counter()
    for row in rows:
        cp = next((c for c in row['checkpoints'] if c['thought_tokens'] == 32), None)
        x = utility.features(row)
        validity['missing32' if cp is None else 'invalid32' if not cp['neutral']['valid'] else 'valid32'] += 1
        poisoned = {**row, 'gold': 'POISON', 'full_correct': 'POISON', 'final_answer': 'POISON',
                    'text': 'POISON', 'subject': 'POISON', 'source_group': 'POISON',
                    'checkpoints': [c for c in row['checkpoints'] if c['thought_tokens'] <= 32]}
        assert utility.features(poisoned) == x
        checks['feature_gold_identity_future_invariance'] += 1
        if x is not None:
            signed[str(int(row['full_correct']) - int(cp['neutral']['answer'] == row['gold']))] += 1
        for kind, model in frozen['models'].items():
            p = utility.replay(row, model)
            q = utility.replay(poisoned, model)
            assert p['stop'] == q['stop'] and p['continue_score'] == q['continue_score']
            assert p['probe_input_tokens'] == (cp['neutral']['input_tokens'] if cp else 0)
            assert p['tokens'] == ((cp['total_tokens'] + 1) if p['stop'] else row['full_tokens'] + int(cp is not None))
            assert p['answer'] == (cp['neutral']['answer'] if p['stop'] else row['final_answer'])
            assert cp is not None and cp['neutral']['valid'] or not p['stop']
            if x is not None:
                z = (np.asarray(x) - model['mean']) / model['scale']
                logits = np.asarray(model['coef']) @ z + model['intercept']
                if kind == 'current_error':
                    expected = 1/(1+math.exp(-float(np.clip(logits[0], -700, 700))))
                else:
                    probs = np.exp(logits - max(logits))
                    probs /= probs.sum()
                    expected = float(np.dot(probs, model['classes']))
                assert abs(expected - p['continue_score']) < 1e-12
            checks['model_decision_cost_formula_and_missing_invalid_fallback'] += 1
    assert signed == frozen['utility_class_counts']
    assert validity['valid32'] == frozen['valid_t32']
    result = {'passed': True, 'no_new_fitting_or_tuning': True, 'cpu_only': True,
              'frozen_models_sha256': sha(frozen_path), 'script_sha256': frozen['design']['script_sha256'],
              'n': len(rows), 'validity_counts': dict(validity), 'utility_classes': dict(signed),
              'assertions': dict(checks), 'feature_inputs': utility.NAMES,
              'scope': frozen['design']['late_freeze'],
              'caveat': 'Old660 now training/development; neither cross-fitting nor late frozen target transfer creates a preregeneration primary claim. Decision CPU latency unmeasured.'}
    save('utility_probe_audit.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete-groups', action='store_true')
    parser.add_argument('--utility', action='store_true')
    args = parser.parse_args()
    result = utility_audit() if args.utility else complete_groups() if args.complete_groups else preflight()
    print(json.dumps(result, ensure_ascii=False, indent=2))
