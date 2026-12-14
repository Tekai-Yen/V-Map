# 公開專案協作指示

先讀 `README.md`、`docs/STATUS.md`、`docs/EXPERIMENT_LOG.md`，需要修改程式時再讀 `docs/CODE_MAP.md`、`docs/REPRODUCIBILITY.md` 與 `CONTRIBUTING.md`。公開 repository 是程式與研究結果的發布版本，沒有內部 HANDOFF、完整 raw、歷史題目 manifest、模型或論文私有來源；不要假設這些資產已安裝。

- **所有協作者開始與結束工作時，都必須更新 `docs/STATUS.md` 和 `docs/EXPERIMENT_LOG.md`。** 記錄 owner、範圍、假設、freeze/config/source hashes、實際命令、資料分割／revision、預計與完成數、結果／CI、成本限制、負面結果、驗證狀態及下一步；不記錄不存在的執行或審核。
- 保留 frozen core scripts 與 `configs/` 原始內容。程式／路徑／格式可能綁定 SHA；必要變更先記錄 amendment、前後 hash 及生效範圍。優先用新 wrapper 或隔離版本，勿為整理而搬動、重新命名或批次格式化歷史來源。
- 既有研究組已完成；不要提供預設「全部重跑」，也不要啟動歷史 supervisor／launcher。新增模型實驗需使用者明確授權及有界協定；不得停止其他工作。委派工作時分配互斥檔案所有權。
- CPU 導覽與驗證用 `python scripts/project.py status`、`test`、`verify`。測試實際通過、skip、外部資產缺少與審核範圍須分開說明；完整28項在公開版缺歷史 manifest 時可能有1項 skipped。`verify` 僅是可用 SHA／CRC 檢查，不能宣稱重新完成 GPU 或 raw 科學審核。
- 自有影片入口為 `scripts/run_video_qa.py`；先用 `--help`／`--dry-run`。只有明確 `--run --gpu N` 才載本機模型。保持 gold／answer 在模型呼叫前以欄位白名單移除，cache／大型輸出留在 scratch，不提交資料、權重、完整 raw 或憑證。
- 公開報告為 `paper/report.pdf`；`project.py paper` 需要未公開的內部 template／evidence JSON，fresh clone 應明確拒絕。不要由精簡 summaries 補造私有 snapshot，或因缺來源而宣稱論文已成功重建。
- 區分 CPU-ready、GPU-complete、audited 與 paper-published。只發表完整且已審核的 dataset groups；明示 post-hoc、凍結 transfer、描述性 pooling 與 pending。成本計帳、共享 GPU、offline replay 與 online latency 不得混稱。
- 保留 Fixed32／普通 direct 等強簡單基線及負面結果。See-or-Think 已獨立審核為 `pass_with_scientific_limitations`，方法仍未達成功條件；詳見 `docs/SEE_OR_THINK_RESULTS.md`，不得改寫為成功分流或一般風險保證。
- 公開修改避免放入原始題目、私人對話、程序識別資訊、未授權第三方材料或帳密。發版前按 allowlist 檢查實際檔案並在乾淨 staging／clone 驗證，不用原機測試代替公開環境測試。
