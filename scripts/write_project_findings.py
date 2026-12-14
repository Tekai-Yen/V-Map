"""Readable current evidence and project decision, without target retuning."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from common import ROOT


def write():
    path=ROOT/'results/external/summary.json'
    if not path.exists():
        return
    summary=json.loads(path.read_text())
    lookup={(r['profile'],r['dataset'],r['policy']['name']):r for r in summary['table']}
    lines=['# 目前結果與研究決策', '',
           '更新時間：'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d %H:%M 台北時間'), '',
           '主線固定為：**影片問答的條件信心停止與決策保留校正**。不再擴充沒有建立優勢的動態補看、candidate guard 或反覆換提示分支。', '',
           '原生 Video-R1 在原300個新來源上：full 67.33%、margin>=0.75為68.67%；輸出含探針428.4→135.0 tokens，0個新增錯誤、4個修正。準確率增加exact p=0.125，不能宣稱顯著提高。', '',
           '35個相同來源／同卡且六種方法皆觀察乾淨的配對計時：5.749→1.216秒，平均降低78.8%，分資料集bootstrap 95% CI [67.8%,88.4%]。計時為24 MMVU+11 TempCompass；輸出長度分布不同於300題，不能稱與fixed128等token計時。', '',
           '## 完成的跨資料集／模型比較', '',
           '每個資料集欄位都要完整才列出；未完成者不先報部分樣本分數。Video-MME是固定180來源子集，非官方完整leaderboard。', '',
           '| 模型／視覺預算 | 資料集 | n | full acc | exit acc | full→exit tokens | 新增錯誤／修正 |',
           '|---|---|---:|---:|---:|---:|---:|']
    names=[('videor1_f32','Video-R1 / 32幀'),('auto_f32','VideoAuto-R1 / 32幀'),
           ('auto_f16','VideoAuto-R1 / 16幀'),('base_cot_f32','Qwen base+CoT / 32幀')]
    for name,label in names:
        for dataset in ['mmvu','tempcompass','videomme']:
            full,selected=lookup.get((name,dataset,'full')),lookup.get((name,dataset,'selected'))
            if not full or not selected:
                continue
            lines.append(f"| {label} | {dataset} | {full['n']} | {100*full['accuracy']:.2f}% | {100*selected['accuracy']:.2f}% | {full['mean_decode_tokens']:.1f}→{selected['mean_decode_tokens']:.1f} | {selected['harms_vs_full']}／{selected['gains_vs_full']} |")
    native_target=lookup.get(('videor1_f32','videomme','selected'))
    pooled_path=ROOT/'results/external/native_all480.json'
    if pooled_path.exists():
        pooled=json.loads(pooled_path.read_text());m={r['policy']['name']:r for r in pooled['table']}
        f,p=m['full'],m['none_margin_0.75']
        lines += ['',f"全部480來源的描述性合併：full {100*f['accuracy']:.2f}%、margin {100*p['accuracy']:.2f}%；{f['mean_decode_tokens']:.1f}→{p['mean_decode_tokens']:.1f} tokens，減少{100*(1-p['mean_decode_tokens']/f['mean_decode_tokens']):.1f}%；新增{p['harms_vs_full']}錯、修正{p['gains_vs_full']}題，exact p={p['mcnemar_exact_two_sided_p']:.4g}。各資料集的退步仍須分開報告。"]
    if native_target and native_target['harms_vs_full']:
        lines += ['',f"**泛化邊界：Video-R1在Video-MME新增{native_target['harms_vs_full']}個錯誤、修正{native_target['gains_vs_full']}題，準確率變化{100*native_target['accuracy_delta_vs_full']:+.2f}pp（exact p={native_target['mcnemar_exact_two_sided_p']:.3g}）。不能宣稱無損泛化或損失≤1pp；主要門檻維持凍結。**",
                  '兩個錯誤案例保存在`results/external/native_transfer_failure_cases.json`：一題在32 thought tokens、另一題在256 tokens停止；後者在剛提到錯誤選項D時讀出D。這是描述性案例，不用於新門檻或新guard的測試集調參。']
    lines += ['', '一般回答 baseline 使用相同Qwen基礎權重與32幀，但不要求CoT；這是實際部署比較，不能把與CoT的差異全部歸因於模型權重。其明確的開頭選項字母也作為有效任務答案，原始boxed-format分數保留供審查。', '',
              '| 一般回答 baseline | n | accuracy | output tokens | 無法抽取答案 |',
              '|---|---:|---:|---:|---:|']
    for dataset in ['mmvu','tempcompass','videomme']:
        row=lookup.get(('base_default_f32',dataset,'full'))
        if row:
            lines.append(f"| {dataset} | {row['n']} | {100*row['accuracy']:.2f}% | {row['mean_decode_tokens']:.1f} | {row['invalid_full_answers']} |")
    eva_path=ROOT/'results/evathink/summary.json'
    if eva_path.exists():
        eva=json.loads(eva_path.read_text())
        lines += ['', '額外近期RL baseline：EVAThink（Qwen3-VL-8B）使用原生自動推理提示，不套用或重調我們的停止規則。沿用相同來源、32個抽樣幀與每幀像素上限；Qwen3的patch處理／詞彙／generation backend不同，所以不宣稱等FLOPs或跨backend時間優勢。', '',
                  '| EVAThink 資料集 | 進度 | accuracy | output tokens | 明確答案開頭率 |',
                  '|---|---:|---:|---:|---:|']
        for cell in eva['table']:
            if cell['complete']:
                lines.append(f"| {cell['dataset']} | {cell['n']}/{cell['expected']} | {100*cell['accuracy']:.2f}% | {cell['mean_output_tokens']:.1f} | {100*cell['native_direct_rate']:.1f}% |")
            else:
                lines.append(f"| {cell['dataset']} | {cell['n']}/{cell['expected']} | 未完成 | 未完成 | 未完成 |")
    lines += ['', '所有準確率比較的exact p、保守區間、probe額外輸入與視覺token都在`results/external/transfer_table.csv`及`summary.json`；不得只挑有利的harms而不報gains與總分。', '',
              '## 這輪能回答什麼', '',
              '- 門檻只在原MMVU開發集選，TempCompass與Video-MME完全不調；Qwen base直接接收Video-R1門檻，檢查跨資料集和跨模型移轉。',
              '- 同一模型內比較full、fixed128、raw／normalized的dense／periodic版本與primary selected；分辨分數、門檻與檢查頻率的影響。',
              '- 每個分數家族另用相同開發集目標校正；相同0.01搜尋格點的敏感度控制，檢查margin優勢是否只是格點選擇。這些補充控制的舊300題比較是post-hoc。',
              '- 一般回答與CoT prompting的同權重比較，檢查昂貴推理baseline是否必要。',
              '- 16對32幀的影響在不同資料集是否一致。Video-MME目前點估計51.11%對55.56%，paired exact p約0.229，方向不同但不足以宣稱顯著劣化。', '',
              '## 接下來的固定工作', '',
              '1. 本輪核心推論已完成：1632條新增完整軌跡、252次額外實際在線檢查，答案與token accounting全數一致；EVAThink另完成480來源。停止擴張門檻與router分支。',
              '2. 以跨資料集風險／成本取捨、候選歷史控制與既有checkpoint的training-free追加方法為貢獻。EVAThink在MMVU有較好的品質／輸出組合，不能宣稱我們全面優於RL或達到SOTA。',
              '3. 整理A1 poster與三分鐘講稿，補作者／課程指定格式；使用已驗證demo、失敗案例與完整封裝進行排練。', '',
              '可主張的是受控移植、候選歷史機制診斷、保留式校正與實際效率證據；margin本身不是新公式，零觀察錯誤不是母體安全保證。', '',
              '即時監控：`results/external/supervisor_status.json`。完整表：`results/external/transfer_table.csv`。Poster：`results/round2/poster_draft.pdf`。Demo：`DEMO.md`。']
    (ROOT/'results/project_findings_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    write()
