# 協作方式

先讀 [README](README.md)、[STATUS](docs/STATUS.md)、[程式導覽](docs/CODE_MAP.md) 與[重現說明](docs/REPRODUCIBILITY.md)。若在原始研究機器工作，再依 AGENTS 指定順序讀 HANDOFF、WORK_STATE 與 live supervisor status。文字歷史與公開 snapshot 不代表當下程序仍存在。

開始工作前，在 [EXPERIMENT_LOG](docs/EXPERIMENT_LOG.md) 追加一筆計畫，並更新 [STATUS](docs/STATUS.md) 的負責人、範圍與狀態。結束時追加結果、驗證與下一步；不要靜默覆寫舊結論。程式整理或文件工作也要記錄「未執行新模型實驗」。多代理協作須指定互斥檔案所有權。

每筆實驗紀錄至少包含：

- 日期與時區、owner、問題／假設、預期完成條件與停止條件。
- 開發／校正／測試資料範圍、去重單位、資料及模型 revision，外部程式／processor／tokenizer 版本。
- 凍結時間、protocol/config/source SHA-256、freeze 命令、實際執行命令與 seed；修改後另記 amendment 的原因、前後 SHA 與生效範圍。
- PID／GPU 與資源政策；CPU-only 工作填不適用。公開紀錄只留必要摘要，完整 raw／log 的本機指標留在私有工作紀錄，不提交敏感路徑或憑證。
- 預計／完成數、失敗與重試、raw 保留位置、評分器版本、結果與不確定性、獨立 audit 狀態。
- 負面結果、假設是否成立、分支保留或關閉、下一步與負責人。

`CPU-ready` 只代表程式／配置 preflight 就緒；`GPU-complete` 代表完整指定資料已生成；`audited` 需獨立核對 raw／protocol／summary；`paper-published` 需完整組通過報告與來源包流程。明示 post-hoc 分析、freeze 後 transfer 與 pending generation，不把描述性 pooling 寫成全新 prospective test。See-or-Think 已完成獨立 CPU 審核，狀態為 `pass_with_scientific_limitations`；方法仍為負面結果，保留副發現與科學限制，詳見[結果說明](docs/SEE_OR_THINK_RESULTS.md)。

保留 frozen 程式、配置與 raw 的原始內容。它們可能相互綁定 SHA，重新排版、搬檔或改名稱都需明示協定變更；新增 wrapper 或隔離的新版本通常更容易審閱。新政策只能在指定 dev/calibration 選參，測試完成後不能回頭挑門檻並聲稱 untouched transfer。固定預算、普通 direct 等強簡單對照及負面結果必須保留。

不要重啟已完成的歷史 supervisor。任何新 GPU 工作須有有限協定與授權，先查 recorded PID／live process、讀當前 resource policy、檢查 GPU 資源；不停止其他人的工作。資料、模型、cache、raw 與完整 log 留在 scratch，不進 Git。不要發布憑證、模型權重、未授權資料或完整生成輸出。

提交前依變更執行 `python scripts/project.py test` 與 `python scripts/project.py verify`，說明實際通過範圍、skip、缺少的外部資產及尚未重現項目。文件修改不需要重跑歷史模型。論文變更依重現說明使用 snapshot builder 或原機 updater，保留 ready marker／lock／完整組 gate，並確認來源 ZIP 解壓重建；不能只改 PDF 或 ready JSON 宣稱完成。
