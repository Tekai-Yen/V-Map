# 專案狀態

更新日期：2026-12-15，Asia/Taipei。此頁是公開研究紀錄，不是即時 GPU／程序監控。開始與結束工作前後，所有協作者都必須更新本頁與 [EXPERIMENT_LOG](EXPERIMENT_LOG.md)；不得將預備完成當成實驗或獨立審核完成。

V-MAP 是針對 Video-R1 影片多選問答的免訓練停止控制器。既有實驗支持相對 full 的品質／成本取捨；Fixed32、普通 direct 等簡單對照很強，結果不支持動態停止普遍必要或全面勝過既有方法。

| 工作範圍 | 狀態 | 已確認的結果與限制 |
|---|---|---|
| 原始主佇列 | GPU 完成、獨立審核完成、已納入報告 | 3468 requests；四資料集共660題。V-MAP 70.91%、full 70.61%；Fixed32 同為70.91%，且 output 更少。跨階段660題是描述性 pooling |
| 新 Holmes transfer | 完成、獨立審核完成、已納入報告 | 140個不同來源，七題型各20。full 67/140、V-MAP 66、Fixed32 63；同權重 direct 66。不是官方完整 benchmark |
| 原夜間四組 | 全部完成、獨立審核完成、已納入報告 | Holmes latency112、EVA140、MVP192 requests、contrastive48 records／96 forwards；不重跑已完成佇列 |
| MVP／sparse 對照 | 完成、獨立審核完成 | 48 members／24 pairs：full 與 V-MAP 42/48，Fixed32 與 sparse 41/48、逐題預測相同；sparse／Fixed32 配對時間2.0657／2.727秒（共享 GPU）。不是統計等效或新停止原理 |
| Direct 首答敏感度 | 已完成 post-hoc CPU 分析、已納入報告 | 848筆既有輸出；不改 primary 評分，不具有該控制的實測 online latency |
| See-or-Think | 生成完成、獨立審核 `pass_with_scientific_limitations`；負面分支關閉 | dev210＋test126；凍結政策全走 direct64。test 55/126，與 direct64 逐題答案相同；組合時間3.6572／1.7893秒，仍支付額外探測成本。詳見[結果與限制](SEE_OR_THINK_RESULTS.md) |
| 正式報告 | 原始證據版本已完成；公開提供 PDF | [`paper/report.pdf`](../paper/report.pdf)：30頁、9圖、37表、23引用；尚未納入 See-or-Think。原機來源包曾完成解壓獨立重建、PDF文字／像素一致核對；公開版不提供 template、私有 evidence JSON 或來源 ZIP |
| 程式與文件整理 | 完成；owner：文件／CPU 入口協作者 | 新增導覽、重現說明、CPU 管理入口與自有影片問答入口；保留凍結程式／配置內容。只做 CPU 驗證，未新增模型實驗 |
| 公開 staging 與 GitHub 發布 | 已發布並完成 fresh-clone CPU 驗證；owner：發布協作者 | [Tekai-Yen/V-Map](https://github.com/Tekai-Yen/V-Map) 為 PUBLIC。初始160檔與 allowlist bytes 全一致；27項通過、1項缺 manifest 跳過，40個 SHA checks／dry-run 通過。發布驗證摘要見 `results/public/release_checks.json` |

See-or-Think 的336題 dev/test 合併副發現只能作描述性分析。主要 test 的比較 CI 尚不支持普遍「多看勝過多想」；其時間是共享 GPU 組件與離線 replay 的組合值，不是配對 online benchmark。審核通過表示已重現留存工件與計算，並不等於方法成功、風險保證或排除預訓練曝光。

目前只在原工作目錄驗證過 CPU 入口：既有28項契約測試通過；選定 frozen source bindings、報告 hashes 與來源 ZIP CRC 通過；自有影片 `--dry-run`、輸入錯誤／缺模型拒絕與 gold 白名單檢查通過。**公開 staging 已實測：27項通過、1項因缺 manifest 跳過；38個 frozen source bindings 和 PDF／公開摘要 SHA 通過，單題 dry-run 通過；缺私有來源的 paper 命令如預期拒絕**；若公開版不含歷史 manifest，來源去重測試應明示 skipped，不能寫成完整28項全部通過。沒有重新執行 GPU 推論。

公開版已從 GitHub HTTPS clone 實跑 `status/test/verify` 與單題 dry-run；缺私有 paper snapshots 如預期拒絕。下一步隊友先讀 README、用自有影片與合法本機模型熟悉入口，每次工作同步更新進度與日誌。後續任何新研究先建立有界協定、資料分割與預定成功條件；不因舊佇列完成而再次啟動模型，不回頭為漂亮分數調測試門檻。

每次狀態更新應填：日期／時區、owner、工作範圍與假設、freeze/config/source hashes、命令、資料分割與 revision、預計／完成數、結果與 CI、成本定義及限制、負面結果、審核／論文／發布狀態、下一步。公開紀錄不包含原始題目、私人對話或程序識別資訊；完整欄位見 [CONTRIBUTING](../CONTRIBUTING.md)。
