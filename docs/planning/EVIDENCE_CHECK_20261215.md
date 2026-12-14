# 下一階段規劃前的證據核對

日期：2026-12-15（Asia/Taipei）。Owner：plan_evidence agent。本次只讀既有工件並執行無寫入的 CPU 計數／AUROC 重算；沒有啟動 GPU、修改 frozen source／配置或選出新政策。本文件是規劃依據，**不是已完成的新機制實驗**。完整進度與工作日誌由主整合者同步。

## 可確認的事實與主張邊界

| 建議中的數字／主張 | 核對結果 | 可用的解讀 |
|---|---|---|
| Full 救32題、毀34題 | `headroom/paired_predictions.jsonl` 的660題／660個 source groups，Fixed32→full 為434兩者正確、160兩者錯誤、32 rescue、34 ruin；本次獨立重算吻合 | 在已見樣本中續推有雙向改變。不能直接解釋改變的原因，也不能推出普遍推理無用 |
| rescue-vs-ruin AUROC .504 | 原始三組 native trajectories 的有效 t32 readout637/660；全部66個事件均有效。以 **負 t32 選項正規化 top-two margin** 為分數、rescue為正例，逐正負對比較含ties，本次重算為0.5036764705882353 | 只是一個特定分數在 gold／full-outcome 條件子群上的描述性診斷。不是所有信心特徵都沒資訊，也不是可部署的風險或效益保證 |
| AUROC 的不確定性 | 既有4000次 source／dataset-stratified bootstrap為[.3678,.6329] | 不足以精確證明與隨機相同；新訊號與該分數比較須做**同批來源的配對差值CI** |
| 799條首末答案相同 | VideoAuto old660＋Holmes140共800次；799條有至少兩個box，其中799條首末相同，另1條僅一個box。Holmes140全部完成think、末box與EOS | 不是因只抓首box的評分假象；仍限指定 VideoAuto checkpoint、prompt、greedy、視覺預算。它不是原660 native Video-R1的統計，也不能單獨證明CoT不忠實或沒有內部計算價值 |
| 既有 text-only 可直接分析66個事件 | **沒有覆蓋同一模型／prompt／來源的全660配對 text-only** | 必須先做 matched coverage inventory；不能把不同checkpoint／cohort的文字答案拼上事件作為「漂向文字先驗」證據 |

原始 headroom 詳表：`results/review4/headroom/{FINDINGS.zh.md,SIGNAL_FINDINGS.zh.md,signal_uncertainty.json,oracles.json}`。計算邏輯：`scripts/review4_headroom.py` 的 `cheap_features`、truth-pair／AUROC aggregation。799證據：`results/review4/hard_audit/{auto_800_first_last_audit.json,auto_raw_box_audit.json}`；`scripts/review4_common.py` 記錄原評分語意。這些內部證據位置不表示其完整 payload 已公開。

## 必須處理的資料集異質性

| 資料集 | rescue／ruin | 同一負margin的 rescue-vs-ruin AUROC |
|---|---:|---:|
| MMVU | 8／8 | .891 |
| TempCompass | 8／7 | .420 |
| Video-MME | 11／13 | .259 |
| NExT-QA | 5／6 | .533 |

這些小群組全是已見資料，CI寬，不能挑一組宣布成功；但它們說明 pooled .504 並不能排除資料集條件訊號。新分析應保留分資料集結果、固定同一分數方向，避免事後各資料集翻轉分數再合併。應比較 dataset-only baseline、同階段margin／entropy及visual訊號；不要把跨資料集方向抵銷誤認為單一普遍機制。

## 既有 text-only／影片介入可重用的範圍

- 原 `configs/followup_queue.json` 的 MMVU text-only 是72個來源、三個選項順序，共216條的早期 ablation；主 checkpoint 是早期 VideoAuto 系列，不是原660 native Video-R1的全面配對 text-only。
- `configs/review4_holmes_textonly.json`／`scripts/review4_visual_budget.py` 是 native Video-R1 的28個 Holmes來源、native/direct兩個profile（56 requests），不是660或新SoT336。
- SoT v2 是新 Holmes336來源的獨立 text-only **prefill readout**；不是相同來源完整 text-only CoT，不可把另一條軌跡終點當t32分布。見 `scripts/review4_see_or_think.py`。
- MVP contrastive 分支有視覺／文字prefill的48成員診斷，但cohort不同且prompt／readout要逐項對齊，不可直接沿用到66事件。
- `scripts/review3_visual_pilot.py`／`configs/review3_visual_pilot.json` 已做24來源×intact／temporal-pair-shuffle／donor-replacement三條件。每條件從自己的影片重新生成prefix，**沒有中途換影片**；擾動會改變或移除gold，因此量的是original-label agreement／dependence proxy，不能假設原gold依然有效。時間打亂對順序無關題不一定是有效介入。

重用前先核對 checkpoint／revision、source IDs、prompt、frame tensors、選項順序、answer suffix與parser，並分開「已存label」和「已存全選項分布」。看不到完整分布時不能推算其距離／KL。

## Visual-drift 實驗的實作與識別陷阱

1. **Attention不是因果依賴。** Thought tokens 對 video positions 的比例下降，可能只是新增文字位置分母增大、位置／head差異、attention sink或視覺資訊已寫進文字states。至少同時報token-count-adjusted density／與題目文字的相對分配、固定layer/head匯總、相同長度窗口與matched controls；只能先稱關聯訊號。
2. **時間歸因不等於精確逐幀。** 現有 Qwen 流程使用二幀 temporal patches；既有visual pilot實測以16個二幀block置換32幀，保留block內內容。新實驗須從 processor 的 `video_grid_thw`、temporal patch size、spatial merge與時間metadata建立明確映射；先稱時間block歸因，除非另有單幀可辨識驗證。
3. **Backend變更可能改軌跡。** Frozen runtime 為SDPA，不能假設設定 `output_attentions=True` 就有完整可信權重。若使用eager或hook，需新版本、資源／數值fidelity小測，對 canonical token trajectory teacher-force並比較readout/logits；不能默默把新backend生成的不同軌跡貼回原rescue／ruin標籤。
4. **不要保存巨大全attention矩陣。** 先以有限checkpoint／query windows串流彙總video mass與時間block分布；保留必要最小數值與映射檢查。實際記憶體與耗時由smoke量測，不承諾66條一定一兩天可完成。
5. **不可用未來訊息打敗過去基線。** 若visual訊號用了t128以後，對照也要能看到同時點信心／答案變動。僅用t0–t32才能評估t32路由；整條CoT訊號只適用事後機制診斷。
6. **66個變動事件是依結果挑的病例。** 可當探索／假說生成，但不能拿其AUC作未見資料確認或實際router收益。加入stable-correct／stable-wrong及長度／資料集matched controls，凍結聚合後再上新的來源；不得只按舊66的最大AUC挑layer/head/window。
7. **t32強制readout不是自然發出的第一答案。** Fixed32透過結束think＋answer suffix分支讀取，full是自然延伸後解析終點。改變可能含readout語意／格式效應，不能全部命名為思考把正確信念毀掉。保留格式失敗、自然提前終止與invalid readout的分層分析。

## 中途換影片／CoT介入的有效性要求

SoT v1全video-position KV遮罩曾只改變readout機率約 .00064／.00795／.00236；它沒有移除fused視覺資訊。這是本機實作的直接警訊，不是所有cache介入不可能的證明。

- 在 decoder-only VLM，問題文字及已生成thought的KV已可能吸收原影片。只替換／遮罩video KV會留下原視覺訊息；不能以「答案沒變」推論後續沒有看影片。
- 可定義的反事實是**新影片＋相同可見文字prefix整段重新prefill**，重建attention／position／cache，再繼續。它量的是在保留舊文字敘述下對新影片的反應；若舊prefix描述原影片，就有刻意的跨模態衝突，不能稱完全移除原影片資訊。
- 必須有same-video sham、等長／同格式文字sham、matched替換與資料／prompt有效性檢查；重prefill後原影片＋原prefix必須重現未介入分支的readout／continuation至預定容差。
- 若使用「關鍵片段」，selection只能用事先指定或當下prefix可觀察訊號，另比較等預算random/uniform片段；不以gold或最終結果選片段再稱部署策略。
- 原影片gold通常不適用替換影片。主要endpoint應先是答案／分布對已知有效介入的敏感度；準確率主張需反事實影片可核實的對應標籤。MVP的有標籤成對設計有價值，但仍需檢查問題與干預是否相容。
- VideoAuto首末相同只能提出post-hoc rationalization假說。要識別CoT影響，需早答／中斷／答案內容或推理內容介入、對等sham及影片敏感性正對照；no-change本身不能排除模型已在prefill完成有用推理、重新驗證同答案，或干預沒有碰到必要證據。

## 給下一個 session 的最小交接

先做CPU source／coverage inventory及frozen canonical replay清單，再做極小範圍 instrumentation／介入有效性smoke。通過數值fidelity、cache一致性、時間block映射及資源檢查後，才展開已見事件的探索性pilot。機制與新來源確認分開，停止條件要寫成資源配置決策，不能把低檢定力的AUC門檻失敗寫成已否定visual drift。

此文件不指定最終新方法、沒有凍結任何新測試協定，也沒有建立／啟動GPU工作。整體實驗階段、正對照與統計設計以主整合者的新計畫為準。
