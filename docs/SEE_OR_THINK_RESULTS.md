# See-or-Think：結果與重現說明

See-or-Think 已完成，**未達成功標準，保留為負面結果**。凍結政策在 dev210 與 test126 都選擇 `direct64`；因此它逐題重現該基線答案，還支付額外探測成本。這不支持「感知／推理不確定性分解成功分流」的主張。此分支已關閉，未重新選參。

## 實驗與主要結果

模型為 `Video-R1/Video-R1-7B`，revision `e6840e4cdc86b484b05aacdcb5c88ad3d7ef3d76`。Video-Holmes 開發集使用官方 train split 的210個來源（七題型各30），主要測試使用新的官方 test split 126個來源（各18）。每來源一題，兩集互斥，並排除既有140個 Holmes 來源及已知原資料集來源。這是平衡子集，不是官方完整 benchmark；來源排除也不代表已證明模型預訓練無污染。

政策及分析程式先凍結，再開始 test generation；留存工件支持一次 test 評估，無缺漏或重複。以下僅以 **test126 為主要結果**。

| 方法 | 正確數／126 | 準確率 | 平均組合秒數† | 平均生成 tokens‡ |
|---|---:|---:|---:|---:|
| direct32 | 50 | 39.7% | 1.12 | 7.0 |
| Fixed32 | 55 | 43.7% | 3.15 | 38.9 |
| direct64 | 55 | 43.7% | 1.79 | 7.0 |
| full（32幀） | 51 | 40.5% | 26.95 | 434.5 |
| V-MAP .75（32幀） | 51 | 40.5% | 13.88 | 208.6 |
| See-or-Think | 55 | 43.7% | 3.66 | 10.0 |
| 僅總熵分流 | 51 | 40.5% | 2.74 | 10.0 |
| Oracle3（事後知道哪個答對） | 65 | 51.6% | — | — |

† 共享 GPU 的逐組件 wall time，屬診斷值；Fixed32／V-MAP 由軌跡離線 replay 組合，不是獨立部署的 online latency。full 不含中途探測成本。沒有隔離卡、重複配對時序或通用加速保證。

‡ 生成／答案探測 tokens，不包含大部分輸入 prefill 計算；路由器額外計3個 readout tokens，不能據此認為其額外計算僅有3 tokens。

See-or-Think 的3.66秒包含 direct64 1.79秒、direct32 preprocessing＋prefill 0.80秒，以及 full readout＋兩個子視角 prefill 1.07秒。text-only prefill 僅診斷、未參與 routing，依凍結協定排除於路由成本。

以來源配對 bootstrap（accuracy 10,000次；seconds 2,000次；seed 20261214）的95% CI：

| 比較（左減右） | 準確率差，百分點 [95% CI] | 組合秒數差 [95% CI] |
|---|---:|---:|
| See-or-Think − direct64 | 0.0 [0.0, 0.0] | +1.87 [1.76, 1.98] |
| See-or-Think − Fixed32 | 0.0 [−7.1, 7.1] | +0.51 [0.22, 0.68] |
| See-or-Think − full | +3.2 [−3.2, 9.5] | −23.29 [−24.92, −21.71] |
| See-or-Think − 僅總熵分流 | +3.2 [0.8, 6.3] | +0.92 [0.79, 1.06] |

與 direct64 的 [0,0] 來自相同動作、相同答案；不是一般方法間的統計等效證據。最後一列實際上比較「總是 direct64」與總熵路由器，不能用來宣稱分解有效。凍結成功條件要求優於 test 最佳單一基線的準確率差 CI 下界大於0，且平均組合秒數不更高；本次未達成。

## 政策與訊號

v2 使用相同32幀中的偶數／奇數位置各16幀，分別真實 prefill。對兩個六選項答案分布 `p_even, p_odd`：

```text
total = H((p_even + p_odd) / 2)
aleatoric = (H(p_even) + H(p_odd)) / 2
perceptual_mi = max(0, total − aleatoric)
if perceptual_mi > tau_see: direct64
elif aleatoric > tau_think: think_action
else: direct32
```

這是對時間取樣密度的敏感度分解；`aleatoric` 只是平均視角熵的名稱，尚未驗證為純粹的推理不確定性。full32 分布不是 BALD 的第三成員；text-only KL 等其他訊號只記錄、不分流。

dev 以96個預定設定、`ε=.03, δ=.10` 的 Learn-then-Test 程式選參。參考基線 B 為 dev 表現最佳的 direct64；WSR capital test 依 `sha256(id)` 排序，fixed-sequence 先測偏離 B 較少的政策，同分依設定鍵排序，首個未拒絕即停止。main family 的12個有效設定全部走 direct64；第一個偏離 B 的設定 p=.486，未通過。最低組合成本的選定政策為 `tau_see=-inf`，故 think 分支永遠不執行。總熵消融有54個設定通過，選定 dev 70% direct32／30% direct64（test 79／47題）。

獨立審核重現上述完整計算；這不另行證明同一 dev 選 B、feature quantiles 與測試順序所需的所有母體風險推論條件，也不構成 test 風險保證。

| dev 訊號 | 正例定義（其餘皆為負例） | 正例／負例 | AUROC [95% CI] |
|---|---|---:|---:|
| perceptual MI | direct64 對且 direct32 錯 | 17／193 | .671 [.519, .796] |
| total entropy | direct64 對且 direct32 錯 | 17／193 | .717 [.609, .820] |
| aleatoric | Fixed32 對且 direct32 錯 | 15／195 | .733 [.640, .829] |

CI 使用2,000次來源 bootstrap。total／aleatoric 的 CI 由本次獨立審核補算；三者正例事件可重疊，負例包含兩者都對、都錯及動作造成錯誤，不能將 AUROC 當成「繼續的淨效益」或互斥錯誤原因分類。test 的 MI 正例僅8題；事後訊號分析沒有用來重選政策。

## 副發現與反例

dev210＋test126 合併的336題中，direct64 為178／336（53.0%，1.99秒），Fixed32 為176（52.4%，3.47秒），full 為174（51.8%，30.98秒），direct32 為165（49.1%，1.26秒）。這是**混合 train/test split 的描述性 pooling**，包含政策開發資料，不是336題的新前瞻確認。

主要 test 中，direct64 相對 direct32 為 +4.0百分點，CI [−0.8, 9.5]；相對 Fixed32 為0.0 [−7.1, 7.1]；相對 full 為 +3.2 [−3.2, 9.5]。這支持繼續研究影格與推理預算分配，尚不支持普遍的「多看勝過多想」。既有28來源對照中，full 的32→64幀從18／28降為14／28，Fixed32 從15降為13，direct 從17升為18；更多影格不保證改善。該組32／64幀分別均勻取樣，並非32幀集合外再增加32幀。

v1 的 KV 遮罩亦保留為負面結果：遮住全部 video positions 後，三個 smoke 問題的 readout 最大機率差僅 .00064、.00795、.00236，未通過門檻。這個實作未有效移除視覺證據；不能把它當成感知視角或一般 cache intervention 不可能性的證明。v2 真實子集修訂在任何 dev/test 紀錄產生前完成。

## 工件與重現

核心程式：[`review4_see_or_think.py`](../scripts/review4_see_or_think.py)（收集／訊號）、[`review4_see_or_think_analysis.py`](../scripts/review4_see_or_think_analysis.py)（既有校正／評估）、[`audit_see_or_think.py`](../scripts/audit_see_or_think.py)（本次獨立 CPU 審核）。方法協定：[`review4_see_or_think.json`](../configs/review4_see_or_think.json)。公開聚合摘要：[`results/public/summary.json`](../results/public/summary.json)。原始 `results/review4/see_or_think/summary.json` 與 `frozen_policy.json` 保留在內部證據庫，不隨公開版提供；下表保留政策與 manifest 的 identity hashes。本頁只提供聚合結果，不收錄完整題目、模型輸出、影音、權重、憑證或機器程序資訊。

| 工件 | SHA256 前12碼 |
|---|---|
| v2 protocol | `eb2ae906e417` |
| manifest | `79ab8c07856a` |
| frozen policy | `081985318904` |

獨立審核結果為 `pass_with_scientific_limitations`：核對 frozen source／raw hashes、精確題目 IDs、來源與官方 split、無答案的相同抽樣、時間先後、raw final parser、特徵、完整 LTT 表、全部 test 表及配對 CI。審核不執行模型、不更新凍結協定或既有摘要。一次 test 評估的說法依留存 launch／policy／summary 工件與程式邏輯佐證，無法排除未記錄的歷史檢視。

已有授權 raw shard 與原 metadata 的本機研究環境可執行：

```bash
python -m pip install numpy pyarrow
python scripts/audit_see_or_think.py --runtime /path/to/runtime --metadata /path/to/holmes
```

`runtime` 應含 `dev__shard{0,1}.jsonl` 與 `test__shard{0,1}.jsonl`；`holmes` 應含原 annotation 與 ZIP index。來源排除檢查另需 manifest 所記錄的原始 metadata。公開 source checkout 沒有這些私有本機 raw／cache，僅憑聚合結果不能獨立重建模型推論。審核輸出 `results/review4/see_or_think/independent_audit.{json,md}`；JSON 含本機 provenance 路徑，公開打包需使用發佈 allowlist。

下一步宜保留本次負面結果，另行預先登錄多資料集的 frames × reasoning-budget 研究，採共同品質／實際時間曲線與新的確認來源；不要在本 test 上再調 threshold、重啟分流搜尋或把 pooling 改稱確認結果。
