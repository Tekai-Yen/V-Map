"""Matched-source transfer tables; never select or retune a target policy."""
import csv
import json
import time
from collections import Counter

import numpy as np
from analyze_round2 import evaluate
from common import ROOT, atomic_json, read_jsonl
from run_external import load_profile

OUT = ROOT / 'results/external'


def controls(cfg, name):
    policies = [{'name': 'full', 'gate': 'none', 'mode': 'full'}]
    if name == 'base_default_f32':
        return policies
    policies += [{'name': 'fixed128', 'gate': 'none', 'mode': 'fixed', 'budget': 128},
                 {'name': 'deer_dense_raw095', 'gate': 'none', 'mode': 'confidence', 'threshold': .95},
                 {'name': 'deer64_raw095', 'gate': 'none', 'mode': 'confidence', 'threshold': .95, 'allowed_checkpoints': [64,128,256,512]},
                 {'name': 'deer64_normalized095', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .95, 'allowed_checkpoints': [64,128,256,512]},
                 {'name': 'normalized095_dense', 'gate': 'none', 'mode': 'confidence', 'score': 'normalized', 'threshold': .95},
                 {**cfg['policies'][name], 'name': 'selected'}]
    if name.startswith('auto_'):
        policies += [{'name': 'auto', 'gate': 'box', 'mode': 'full'},
                     {'name': 'prefix_hybrid64', 'gate': 'label', 'mode': 'fixed', 'budget': 64}]
    if name in {'videor1_f32', 'base_cot_f32'}:
        supplement = json.loads((ROOT / 'configs/external_score_family_controls.json').read_text())
        policies += [r['policy'] for r in supplement['families'].values()]
        finer_path = ROOT / 'configs/external_grid_sensitivity.json'
        if finer_path.exists():
            policies += [r['policy'] for r in json.loads(finer_path.read_text())['families'].values()]
    return policies


def summarize():
    cfg = json.loads((ROOT / 'configs/external_validation.json').read_text())
    old = json.loads((ROOT / 'configs/round2_manifest.json').read_text())
    ids = {'mmvu': {r['id'] for r in old['mmvu_holdout']},
           'tempcompass': {r['id'] for r in old['tempcompass_holdout']},
           'videomme': {r['id'] for r in cfg['rows']}}
    progress, results, lines = {}, [], []
    lines += ['跨資料集／模型驗證（測試集不調參）', '',
              'MMVU:180新來源；TempCompass:120新來源；Video-MME:180來源平衡子集。',
              'Video-MME:6主題×3片長×10來源，每來源一題，排除所有MMVU validation原始YouTube來源。',
              '全部方法各自使用相同影片／幀數／空間預算。Video-MME無字幕、無音訊，uniform timestamp seek抽幀。',
              'selected門檻沿用原MMVU開發集，base CoT直接使用Video-R1的margin>=0.75，不另行校正。',
              'DEER-style是固定檢查點的移植控制，並非原始DEER程式的精確重現。',
              '生成token包含每次探針的一個答案token；額外probe輸入另列，不等於總FLOPs。',
              '完整診斷軌跡的秒數包含其他控制所需的探針，不用來宣稱實際推論加速。', '']
    for profile in cfg['profiles']:
        name = profile['name']
        new = load_profile(name)
        if len(new) != len({r['id'] for r in new}):
            raise ValueError(f'Duplicate source/question in {name}')
        data = list(new)
        if not name.startswith('base_'):
            data += read_jsonl(ROOT / f'results/round2/{name}__holdout.jsonl')
        progress[name] = {'total_collected_new': len(new), 'datasets': {}}
        for dataset, expected_ids in ids.items():
            rows = [r for r in data if r['id'] in expected_ids]
            if len(rows) != len({r['id'] for r in rows}):
                raise ValueError('Repeated IDs after combining old/new evidence')
            complete = {r['id'] for r in rows} == expected_ids
            progress[name]['datasets'][dataset] = {'n': len(rows), 'expected': len(expected_ids), 'complete': complete}
            if not complete:
                lines.append(f'{name} / {dataset}: 進行中 {len(rows)}/{len(expected_ids)}；尚不彙整部分樣本作結論。')
                continue
            assert len({r['source_group'] for r in rows}) == len(rows)
            policies = controls(cfg, name)
            table = [evaluate(rows, p, uncertainty=True) for p in policies]
            full_tokens = table[0]['mean_decode_tokens']
            for score in table:
                score.update({'profile': name, 'dataset': dataset, 'model': cfg['models'][profile['model']]['id'],
                              'frames': profile['frames'], 'decode_token_reduction_vs_full': 1-score['mean_decode_tokens']/full_tokens,
                              'mean_video_input_tokens': float(np.mean([np.prod(r['video_grid_thw'][0])/4 for r in rows])),
                              'invalid_full_answers': sum(r['final_answer'] is None for r in rows),
                              'truncated_full_answers': sum(r['truncated'] for r in rows)})
                # Replay times are diagnostic estimates, unsuitable for primary speed claims.
                score.pop('estimated_mean_seconds', None)
                results.append(score)
                lines.append(f"{name} / {dataset} / {score['policy']['name']}: acc={100*score['accuracy']:.2f}%, tokens={score['mean_decode_tokens']:.2f}, probe-input={score['mean_probe_input_tokens']:.2f}, harm/gain={score['harms_vs_full']}/{score['gains_vs_full']}, exact-p={score['mcnemar_exact_two_sided_p']:.4g}")
            if dataset == 'videomme':
                lines.append('  Video-MME duration counts: ' + str(dict(Counter(r['duration_group'] for r in rows))))
    complete = all(x['complete'] for p in progress.values() for x in p['datasets'].values())
    report = {'updated_at': time.time(), 'complete': complete, 'frozen_at': cfg['frozen_at'],
              'target_tuning': False, 'progress': progress, 'table': results,
              'scope': cfg['scope'], 'notes': lines[:10]}
    atomic_json(OUT / 'summary.json', report)
    (OUT / 'status_zh.txt').write_text('\n'.join(lines) + '\n')
    fields = ['profile','model','dataset','frames','n','policy','accuracy','mean_decode_tokens',
              'mean_probe_input_tokens','mean_probe_calls','harms_vs_full','gains_vs_full',
              'mcnemar_exact_two_sided_p','decode_token_reduction_vs_full','mean_video_input_tokens',
              'invalid_full_answers','truncated_full_answers']
    with (OUT / 'transfer_table.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row['policy']['name'] if k == 'policy' else row[k] for k in fields})
    if results:
        figure(results)
    transfer_names=['videor1_f32','auto_f32','base_cot_f32']
    if all(progress[name]['datasets']['videomme']['complete'] for name in transfer_names):
        pooled_path=OUT/'native_all480.json'
        if not pooled_path.exists():
            from analyze_native_all_sources import build
            build()
        import importlib
        import build_poster_draft
        importlib.reload(build_poster_draft).build()
    if complete:
        from analyze_transfer_mechanisms import analyze
        analyze()
    from write_project_findings import write
    write()
    print(json.dumps(progress), flush=True)
    return report


def figure(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [('videor1_f32', 'Video-R1, 32 frames'), ('base_cot_f32', 'Qwen2.5-VL base + CoT, 32 frames')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), squeeze=False)
    styles = {'full': ('o','black'), 'selected': ('*','tab:green'), 'fixed128': ('s','tab:orange'),
              'deer64_raw095': ('x','tab:red'), 'deer64_normalized095': ('^','tab:blue')}
    for i, (name, title) in enumerate(names):
        for j, dataset in enumerate(['mmvu','tempcompass','videomme']):
            ax = axes[i,j]
            data = [r for r in results if r['profile'] == name and r['dataset'] == dataset]
            for r in data:
                if r['policy']['name'] in styles:
                    marker, color = styles[r['policy']['name']]
                    ax.scatter(r['mean_decode_tokens'], 100*r['accuracy'], marker=marker, color=color,
                               s=110 if marker == '*' else 45, label=r['policy']['name'])
            ax.set(title=f'{title}\n{dataset}'+(' (180-video subset)' if dataset=='videomme' else ''),
                   xlabel='Generated tokens incl. probe readouts', ylabel='Accuracy (%)')
            if not data:
                ax.text(.5,.5,'Collection in progress',transform=ax.transAxes,ha='center')
            elif i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle('Frozen-threshold transfer: no target-dataset calibration', fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / 'transfer_panels.png', dpi=170)
    fig.savefig(OUT / 'transfer_panels.pdf')
    plt.close(fig)


if __name__ == '__main__':
    summarize()
