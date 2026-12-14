"""See-or-Think offline routing analysis: dev calibration (Learn-then-Test) and a
single frozen test evaluation. PREREGISTERED is copied into the frozen protocol
before any generation; this file's SHA256 is frozen too.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review4/see_or_think'
RUNTIME = Path('/tmp/tekai324_deer/review4/see_or_think/runtime')
PROTOCOL = ROOT / 'configs/review4_see_or_think.json'
FROZEN_POLICY = OUT / 'frozen_policy.json'

PREREGISTERED = {
    'actions': ['direct32', 'fixed32', 'direct64', 'full'],
    'single_baselines_for_reference': ['direct32', 'fixed32', 'direct64'],
    'router': 'if perceptual_mi > tau_see -> direct64; elif aleatoric > tau_think -> think_action; else direct32',
    'router_features_used': ['perceptual_mi', 'aleatoric'],
    'logged_not_routed': ['full_margin', 'visual_reliance_kl', 'total', 'view_answer_agreement', 'perceptual_mi_with_full'],
    'bald_members': 'even16 and odd16 true-subset views only (full-32 not a member)',
    'grid': {'see_quantiles': [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, None],
             'think_quantiles': [0.0, 0.25, 0.5, 0.7, 0.85, None],
             'think_actions': ['fixed32', 'full'],
             'quantile_semantics': 'thresholds = dev feature quantiles (outcome-free); 0.0 -> -inf (always), None -> +inf (never)'},
    'ltt': {'epsilon': 0.03, 'delta': 0.10,
            'loss': 'l_i=(1[policy wrong]-1[B wrong]+1)/2 in [0,1]; H0: E[l] >= (epsilon+1)/2, i.e. acc(B)-acc(policy) >= epsilon',
            'reference_B': 'single baseline in {direct32,fixed32,direct64} with highest dev accuracy (tie: lower mean cost); data-dependent choice is conservative for the router',
            'p_value': 'Waudby-Smith--Ramdas hedged-capital (predictable plug-in, c=0.75), order by sha256(id)',
            'multiplicity': 'fixed-sequence testing at level delta, ordered by fraction of dev items routed away from B (features only), ties by config key; stop at first non-rejection',
            'selection': 'among valid configs, lowest mean composed seconds; tie -> higher dev accuracy'},
    'ablation': 'total-entropy-only router with the same structure (total replaces both MI and aleatoric), same grid quantiles and LTT',
    'cost': 'composed per-item wall seconds: router = direct32 preprocess+prefill + full readout on the direct32 cache + both true-subset view prefills (even16/odd16, preprocess+forward; protocol v2) + chosen action; text-only prefill logged but excluded (visual reliance not routed); direct32 action adds its decode; fixed32/full use native replay_dense estimated_seconds; direct64 = its preprocess+prefill+decode. Secondary: generated tokens (+3 readout tokens for router).',
    'early_kill': {'oracle3_gain_min': 0.03, 'auroc': 'perceptual MI vs 1[direct64 correct and direct32 wrong], 95% bootstrap CI lower bound must exceed 0.5',
                   'nontrivial_policy': 'at least two actions each receive >=5% of dev items',
                   'rule': 'if kill: FINDINGS negative; run frozen test only if dev policy non-trivial'},
    'success': 'test router accuracy minus best test single in {direct32,fixed32,direct64}: paired bootstrap 95% CI lower > 0, AND router mean composed seconds <= that baseline',
    'bootstrap': {'reps': 10000, 'seed': 20261214, 'unit': 'source (one question per source)'},
}
FIXED32 = {'name': 'fixed32', 'gate': 'none', 'mode': 'fixed', 'budget': 32}
FULL = {'name': 'full', 'gate': 'none', 'mode': 'full'}
VMAP = {'name': 'V-MAP075', 'gate': 'none', 'mode': 'confidence', 'score': 'margin', 'threshold': .75}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def records(split):
    rows = []
    for path in sorted(RUNTIME.glob(f'{split}__shard*.jsonl')):
        if path.stem.endswith('_errors'):
            continue
        text = path.read_text()
        if text and not text.endswith('\n'):
            text = text.rsplit('\n', 1)[0]
        rows += [json.loads(x) for x in text.splitlines() if x.strip()]
    assert len(rows) == len({r['id'] for r in rows}), 'duplicate records'
    return rows


def derive(rec):
    from round2_policy import replay_dense
    nat, d64, d32 = rec['native32'], rec['direct64'], rec['direct32']
    gold = rec['gold']
    fx, fu, vm = replay_dense(nat, FIXED32), replay_dense(nat, FULL), replay_dense(nat, VMAP)
    base = d32['preprocess_seconds'] + d32['prefill_seconds']
    cost = {'direct32': base + d32['decode_seconds'], 'fixed32': fx['estimated_seconds'], 'full': fu['estimated_seconds'],
            'direct64': d64['preprocess_seconds'] + d64['prefill_seconds'] + d64['main_decode_seconds'],
            'vmap075': vm['estimated_seconds']}
    tokens = {'direct32': d32['tokens'], 'fixed32': fx['tokens'], 'full': fu['tokens'], 'direct64': d64['full_tokens'],
              'vmap075': vm['tokens']}
    correct = {'direct32': d32['final_answer'] == gold, 'fixed32': fx['answer'] == gold, 'full': fu['answer'] == gold,
               'direct64': d64['final_answer'] == gold, 'vmap075': vm['answer'] == gold}
    probe_tokens = sum(v['input_tokens'] for k, v in rec['readouts'].items() if k != 'text')
    return {'id': rec['id'], 'subject': rec['subject'], 'f': rec['features'], 'correct': correct, 'cost': cost,
            'tokens': tokens, 'router_base': base, 'probe_seconds': rec['probe_seconds_total'], 'probe_tokens': probe_tokens}


def route_action(f, pol):
    see = pol['see_feature']
    think = pol['think_feature']
    if pol['tau_see'] is not None and f[see] > pol['tau_see']:
        return 'direct64'
    if pol['tau_think'] is not None and f[think] > pol['tau_think']:
        return pol['think_action']
    return 'direct32'


def router_outcome(d, pol):
    a = route_action(d['f'], pol)
    extra_decode = d['cost'][a] - (d['router_base'] if a == 'direct32' else 0)
    return a, d['correct'][a], d['router_base'] + d['probe_seconds'] + extra_decode, d['tokens'][a] + 3


def quantile(values, q):
    if q is None:
        return None
    if q == 0.0:
        return -math.inf
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo)


def wsr_pvalue(x, m, delta, c=0.75):
    """Hedged capital test of H0: mean >= m for x in [0,1]; p = 1/max_t K_t (Ville)."""
    n = len(x)
    cap, best = 1.0, 1.0
    s, ss, mu, sig2 = 0.0, 0.0, 0.5, 0.25
    for t, xt in enumerate(x, 1):
        lam = min(math.sqrt(2 * math.log(1 / delta) / (n * sig2)), c / (1 - m))
        cap *= 1 + lam * (m - xt)
        best = max(best, cap)
        ss += (xt - mu) ** 2
        s += xt
        mu = (0.5 + s) / (t + 1)
        sig2 = (0.25 + ss) / (t + 1)
    return min(1.0, 1.0 / best)


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((p > q) + .5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def bootstrap(n, stat, reps, seed):
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        v = stat(idx)
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return None
    return [vals[int(.025 * len(vals))], vals[min(len(vals) - 1, int(.975 * len(vals)))]]


def grid_configs(ds, see_feature, think_feature):
    g = PREREGISTERED['grid']
    sv = [d['f'][see_feature] for d in ds]
    tv = [d['f'][think_feature] for d in ds]
    configs, seen = [], set()
    for qs in g['see_quantiles']:
        for qt in g['think_quantiles']:
            for act in g['think_actions']:
                pol = {'see_feature': see_feature, 'think_feature': think_feature, 'see_quantile': qs,
                       'think_quantile': qt, 'tau_see': quantile(sv, qs), 'tau_think': quantile(tv, qt), 'think_action': act}
                key = f'see{qs}_think{qt}_{act}'
                if key in seen:
                    continue
                seen.add(key)
                configs.append((key, pol))
    return configs


def jsonable_policy(pol):
    return {k: (('-inf' if v == -math.inf else v) if isinstance(v, float) else v) for k, v in pol.items()}


def load_policy(pol):
    return {k: (-math.inf if v == '-inf' else v) for k, v in pol.items()}


def calibrate_family(ds, see_feature, think_feature, B):
    eps, delta = PREREGISTERED['ltt']['epsilon'], PREREGISTERED['ltt']['delta']
    m = (eps + 1) / 2
    order = sorted(range(len(ds)), key=lambda i: hashlib.sha256(ds[i]['id'].encode()).hexdigest())
    rows = []
    for key, pol in grid_configs(ds, see_feature, think_feature):
        outs = [router_outcome(d, pol) for d in ds]
        loss = [((not outs[i][1]) - (not ds[i]['correct'][B]) + 1) / 2 for i in order]
        acts = Counter(o[0] for o in outs)
        rows.append({'key': key, 'policy': jsonable_policy(pol), 'dev_accuracy': sum(o[1] for o in outs) / len(ds),
                     'dev_mean_seconds': statistics.mean(o[2] for o in outs), 'dev_mean_tokens': statistics.mean(o[3] for o in outs),
                     'deviation_from_B': sum(o[0] != B for o in outs) / len(ds), 'actions': dict(acts),
                     'empirical_loss': statistics.mean(2 * l - 1 for l in loss), 'p_value': wsr_pvalue(loss, m, delta)})
    rows.sort(key=lambda r: (r['deviation_from_B'], r['key']))
    valid = []
    for r in rows:
        if r['p_value'] <= delta:
            r['valid'] = True
            valid.append(r)
        else:
            r['valid'] = False
            break
    for r in rows[len(valid) + 1:]:
        r['valid'] = None  # untested after first non-rejection
    chosen = min(valid, key=lambda r: (r['dev_mean_seconds'], -r['dev_accuracy'])) if valid else None
    return chosen, rows


def calibrate():
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    cfg = json.loads(PROTOCOL.read_text())
    manifest = json.loads((ROOT / 'configs/review4_see_or_think_manifest.json').read_text())
    expected = {r['id'] for r in manifest['rows'] if r['split'] == 'dev'}
    recs = records('dev')
    assert {r['id'] for r in recs} <= expected
    missing = sorted(expected - {r['id'] for r in recs})
    assert not records('test'), 'test records exist before calibration'
    ds = [derive(r) for r in recs]
    n = len(ds)
    singles = PREREGISTERED['single_baselines_for_reference']
    acc = {a: sum(d['correct'][a] for d in ds) / n for a in PREREGISTERED['actions'] + ['vmap075']}
    sec = {a: statistics.mean(d['cost'][a] for d in ds) for a in PREREGISTERED['actions'] + ['vmap075']}
    B = max(singles, key=lambda a: (acc[a], -sec[a]))
    oracle3 = sum(any(d['correct'][a] for a in singles) for d in ds) / n
    oracle4 = sum(any(d['correct'][a] for a in PREREGISTERED['actions']) for d in ds) / n
    mi = [d['f']['perceptual_mi'] for d in ds]
    lab = [d['correct']['direct64'] and not d['correct']['direct32'] for d in ds]
    au = auroc(mi, lab)
    bs = PREREGISTERED['bootstrap']
    au_ci = bootstrap(n, lambda idx: auroc([mi[i] for i in idx], [lab[i] for i in idx]), 2000, bs['seed'])
    alea = [d['f']['aleatoric'] for d in ds]
    lab_think = [d['correct']['fixed32'] and not d['correct']['direct32'] for d in ds]
    chosen, table = calibrate_family(ds, 'perceptual_mi', 'aleatoric', B)
    abl, abl_table = calibrate_family(ds, 'total', 'total', B)
    shares = Counter(router_outcome(d, load_policy(chosen['policy']))[0] for d in ds) if chosen else Counter()
    nontrivial = sum(v >= .05 * n for v in shares.values()) >= 2
    kill_oracle = oracle3 - acc[B] < PREREGISTERED['early_kill']['oracle3_gain_min']
    kill_auroc = au is None or au_ci is None or au_ci[0] <= .5
    killed = kill_oracle or kill_auroc
    proceed = chosen is not None and ((not killed) or nontrivial)
    dev = {'n': n, 'missing_or_failed_ids': missing, 'accuracy': acc, 'mean_seconds': sec, 'reference_B': B,
           'oracle3': oracle3, 'oracle3_gain_over_B': oracle3 - acc[B], 'oracle4': oracle4,
           'auroc_mi_direct64_beats_direct32': au, 'auroc_ci95': au_ci, 'positives': sum(lab),
           'auroc_aleatoric_fixed32_beats_direct32': auroc(alea, lab_think),
           'auroc_total_direct64_beats_direct32': auroc([d['f']['total'] for d in ds], lab),
           'early_kill': {'oracle_gain_below_min': kill_oracle, 'no_mi_association': kill_auroc, 'killed': killed},
           'selected': chosen, 'selected_action_shares': dict(shares), 'nontrivial': nontrivial,
           'ablation_total_only_selected': abl, 'proceed_to_test': proceed,
           'valid_configs': sum(1 for r in table if r['valid']), 'grid_size': len(table)}
    atomic_json(OUT / 'dev_calibration_table.json', {'main': table, 'ablation_total_only': abl_table})
    frozen = {'frozen_at': time.time(), 'protocol_sha256': sha(PROTOCOL), 'analysis_sha256': sha(__file__),
              'dev_record_files': [{'path': str(p), 'sha256': sha(p)} for p in sorted(RUNTIME.glob('dev__shard*.jsonl'))],
              'reference_B': B, 'policy': chosen['policy'] if chosen else None,
              'ablation_total_only_policy': abl['policy'] if abl else None, 'proceed_to_test': proceed,
              'dev_summary': dev, 'note': 'Frozen before any test generation. No threshold changes after test.'}
    atomic_json(FROZEN_POLICY, frozen)
    atomic_json(OUT / 'frozen_policy.sha256.json', {'sha256': sha(FROZEN_POLICY), 'at': time.time()})
    write_dev_findings(dev)
    print(json.dumps({k: dev[k] for k in ('n', 'accuracy', 'reference_B', 'oracle3', 'auroc_mi_direct64_beats_direct32', 'auroc_ci95', 'early_kill', 'proceed_to_test')}, indent=1, default=str))
    return frozen


def pct(x):
    return 'NA' if x is None else f'{100 * x:.1f}%'


def write_dev_findings(dev):
    sel = dev['selected']
    lines = ['# See-or-Think 開發集（dev）結果', '',
             f"- dev 題數：{dev['n']}（Video-Holmes 官方 train split 影片，七題型各30）；缺漏/失敗：{len(dev['missing_or_failed_ids'])}",
             '- 準確率：' + '，'.join(f'{k} {pct(v)}' for k, v in dev['accuracy'].items()),
             '- 平均組合秒數（共享GPU診斷）：' + '，'.join(f'{k} {v:.2f}s' for k, v in dev['mean_seconds'].items()),
             f"- 參考單一基線 B = {dev['reference_B']}；oracle3 = {pct(dev['oracle3'])}（高於B {100*dev['oracle3_gain_over_B']:.1f} 點）；oracle4 = {pct(dev['oracle4'])}",
             f"- 感知MI 對「direct64對且direct32錯」的 AUROC = {dev['auroc_mi_direct64_beats_direct32']}，95% CI {dev['auroc_ci95']}（正例 {dev['positives']}）",
             f"- 早停判準：{dev['early_kill']}", '',
             f"- LTT（ε=0.03, δ=0.10, fixed-sequence, WSR p值）有效設定數 {dev['valid_configs']}/{dev['grid_size']}",
             f"- 選定政策：{sel['key'] if sel else '無'}；dev 準確率 {pct(sel['dev_accuracy']) if sel else 'NA'}；平均秒數 {sel['dev_mean_seconds'] if sel else 'NA'}；動作分佈 {dev['selected_action_shares']}",
             f"- 非平凡政策：{dev['nontrivial']}；是否執行凍結 test：{dev['proceed_to_test']}", '']
    if dev['early_kill']['killed']:
        lines += ['## 負面結果', '', '依預先登錄的早停規則，dev 顯示「看更多 vs 想更多」的分解訊號不足（見上方 oracle 差距或 AUROC 信賴區間）。'
                  '所有原始輸出均保留；' + ('因 dev 政策非平凡，仍執行一次凍結 test。' if dev['proceed_to_test'] else '政策平凡，停止，不執行 test。'), '']
    lines += ['限制：兩個視角為同一32幀的奇/偶16幀子集（真實分開prefill），衡量的是對取樣密度的敏感度，而非移除整段影片；v1的KV遮罩視角已證實無法移除視覺證據而廢棄；計時為共享GPU診斷值。']
    (OUT / 'FINDINGS.zh.md').write_text('\n'.join(lines) + '\n')


def evaluate():
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    frozen = json.loads(FROZEN_POLICY.read_text())
    assert frozen['protocol_sha256'] == sha(PROTOCOL)
    recs = records('test')
    assert recs, 'no test records'
    first = min(r['started_at'] for r in recs)
    assert frozen['frozen_at'] < first and os.path.getmtime(FROZEN_POLICY) < first, 'frozen_policy does not predate first test record'
    fsha = sha(FROZEN_POLICY)
    assert all(r['frozen_policy_sha256'] == fsha for r in recs), 'test record policy SHA mismatch'
    manifest = json.loads((ROOT / 'configs/review4_see_or_think_manifest.json').read_text())
    expected = {r['id'] for r in manifest['rows'] if r['split'] == 'test'}
    missing = sorted(expected - {r['id'] for r in recs})
    ds = [derive(r) for r in recs]
    n = len(ds)
    pol, abl = load_policy(frozen['policy']), load_policy(frozen['ablation_total_only_policy'])
    methods = {}
    for a in PREREGISTERED['actions'] + ['vmap075']:
        methods[a] = [(d['correct'][a], d['cost'][a], d['tokens'][a], a) for d in ds]
    for name, p in (('see_or_think', pol), ('ablation_total_only', abl)):
        methods[name] = [(o[1], o[2], o[3], o[0]) for o in (router_outcome(d, p) for d in ds)]
    singles = PREREGISTERED['single_baselines_for_reference']
    methods['oracle3'] = [(any(d['correct'][a] for a in singles), None, None, None) for d in ds]
    methods['oracle4'] = [(any(d['correct'][a] for a in PREREGISTERED['actions']), None, None, None) for d in ds]
    bs = PREREGISTERED['bootstrap']
    def summary(rows, idx=None):
        idx = range(len(rows)) if idx is None else idx
        sub = [rows[i] for i in idx]
        return {'accuracy': sum(r[0] for r in sub) / len(sub),
                'mean_seconds': statistics.mean(r[1] for r in sub) if sub[0][1] is not None else None,
                'mean_tokens': statistics.mean(r[2] for r in sub) if sub[0][2] is not None else None}
    table = {k: summary(v) for k, v in methods.items()}
    table['see_or_think']['actions'] = dict(Counter(r[3] for r in methods['see_or_think']))
    table['ablation_total_only']['actions'] = dict(Counter(r[3] for r in methods['ablation_total_only']))
    comps = {}
    for target in ('see_or_think', 'ablation_total_only'):
        for other in PREREGISTERED['actions'] + ['vmap075', 'ablation_total_only']:
            if other == target:
                continue
            a, b = methods[target], methods[other]
            diff = lambda idx: sum(a[i][0] - b[i][0] for i in idx) / len(idx)
            cdiff = lambda idx: sum(a[i][1] - b[i][1] for i in idx) / len(idx)
            comps[f'{target}_vs_{other}'] = {'acc_diff': diff(range(n)), 'acc_diff_ci95': bootstrap(n, diff, bs['reps'], bs['seed']),
                                             'seconds_diff': cdiff(range(n)), 'seconds_diff_ci95': bootstrap(n, cdiff, 2000, bs['seed'])}
    best = max(singles, key=lambda a: (table[a]['accuracy'], -table[a]['mean_seconds']))
    c = comps[f'see_or_think_vs_{best}']
    success = bool(c['acc_diff_ci95'] and c['acc_diff_ci95'][0] > 0 and table['see_or_think']['mean_seconds'] <= table[best]['mean_seconds'])
    per_type = {}
    for t in sorted({d['subject'] for d in ds}):
        idx = [i for i, d in enumerate(ds) if d['subject'] == t]
        per_type[t] = {k: summary(v, idx) for k, v in methods.items()}
    out = {'n': n, 'missing_or_failed_ids': missing, 'frozen_policy_sha256': fsha, 'policy': frozen['policy'],
           'reference_B_dev': frozen['reference_B'], 'best_single_test': best, 'table': table, 'comparisons': comps,
           'success_criterion': PREREGISTERED['success'], 'success': success, 'per_type': per_type,
           'timing_note': 'Shared-GPU diagnostic composed seconds; not isolated latency.',
           'evaluated_at': time.time(), 'test_record_files': [{'path': str(p), 'sha256': sha(p)} for p in sorted(RUNTIME.glob('test__shard*.jsonl'))]}
    atomic_json(OUT / 'summary.json', out)
    write_test_findings(out, frozen['dev_summary'])
    print(json.dumps({'n': n, 'success': success, 'table': table}, indent=1, default=str))
    return out


def write_test_findings(out, dev):
    t, c = out['table'], out['comparisons']
    best = out['best_single_test']
    lines = ['# See-or-Think 結果（凍結政策，test 僅評估一次）', '',
             f"測試集：{out['n']} 題（新 Video-Holmes test-split 來源，七題型各18；缺漏 {len(out['missing_or_failed_ids'])}）。政策於 dev 以 Learn-then-Test 選定並凍結（SHA {out['frozen_policy_sha256'][:12]}）。", '',
             '| 方法 | 準確率 | 平均組合秒數 | 平均tokens |', '|---|---|---|---|']
    for k, v in t.items():
        secs = '-' if v['mean_seconds'] is None else f"{v['mean_seconds']:.2f}"
        toks = '-' if v['mean_tokens'] is None else f"{v['mean_tokens']:.1f}"
        lines.append(f"| {k} | {pct(v['accuracy'])} | {secs} | {toks} |")
    lines += ['', '## 配對 bootstrap（以來源為單位，95% CI）', '']
    for k, v in c.items():
        if k.startswith('see_or_think'):
            lines.append(f"- {k}：準確率差 {100*v['acc_diff']:+.1f} 點 CI {[round(100*x, 1) for x in v['acc_diff_ci95']] if v['acc_diff_ci95'] else 'NA'}；秒數差 {v['seconds_diff']:+.2f}")
    abl = c.get('see_or_think_vs_ablation_total_only')
    lines += ['', f"- 分解消融（僅總熵）：See-or-Think 相對差 {100*abl['acc_diff']:+.1f} 點 CI {abl['acc_diff_ci95']}" if abl else '',
              f"- 動作分佈：{t['see_or_think'].get('actions')}",
              f"- 成功判準（test 最佳單一基線 {best}；CI下界>0 且秒數不高於它）：{'達成' if out['success'] else '未達成'}", '',
              '## 各題型', '']
    for typ, v in out['per_type'].items():
        lines.append(f"- {typ}：See-or-Think {pct(v['see_or_think']['accuracy'])}，direct32 {pct(v['direct32']['accuracy'])}，fixed32 {pct(v['fixed32']['accuracy'])}，direct64 {pct(v['direct64']['accuracy'])}，full {pct(v['full']['accuracy'])}，oracle3 {pct(v['oracle3']['accuracy'])}")
    lines += ['', '## dev 摘要', '', f"B={dev['reference_B']}；oracle3 gain {100*dev['oracle3_gain_over_B']:.1f} 點；MI AUROC {dev['auroc_mi_direct64_beats_direct32']} CI {dev['auroc_ci95']}；早停 {dev['early_kill']}", '',
              '限制：每題型 n=18，題型結果僅描述；視角為奇/偶16幀真實子集（v1 KV遮罩已廢棄）；計時為共享GPU診斷值；dev 取自官方 train split 影片。']
    (OUT / 'FINDINGS.zh.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if args.calibrate:
        calibrate()
    elif args.evaluate:
        evaluate()
