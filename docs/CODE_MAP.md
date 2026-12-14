# 程式導覽

先看 [README](../README.md) 與 [目前狀態](STATUS.md)，需要操作時再看[重現說明](REPRODUCIBILITY.md)。本次整理新增導覽入口，保留舊檔案的位置與內容：多個凍結協定已將程式 SHA-256 寫入配置，直接搬檔、重新排版或改名稱都會破壞可追溯性。

| 要做的事 | 入口 | 執行範圍 |
|---|---|---|
| 看狀態／跑既有契約測試／核對可用檔案 | `python scripts/project.py status\|test\|verify`（擇一子命令） | CPU；不下載模型、不開 worker |
| 閱讀公開報告 | [`paper/report.pdf`](../paper/report.pdf) | 公開版僅提供 PDF，沒有內部來源 snapshot |
| 內部重建 PDF 與來源 ZIP | `python scripts/project.py paper` | 僅限原機／完整內部來源包；需要 template、私有 JSON、TeX 與繪圖套件，公開 clone 會明確拒絕 |
| 內部完整證據更新論文 | `python scripts/project.py paper --update-local` | 僅限原機；需要原始 audit/raw 與 ready marker |
| 用自己的影片做單題問答 | `python scripts/run_video_qa.py --help` | `--dry-run` 僅 CPU 檢查；`--run --gpu N` 才載入本機模型 |
| 新實驗、重跑或 GPU 需求 | 先讀 [CONTRIBUTING](../CONTRIBUTING.md) | 沒有預設的「全部重跑」命令 |

核心可以依「資料與評分 → 政策 → 模型執行 → 彙整與審核 → 論文」閱讀：

| 層次 | 檔案 | 職責與注意事項 |
|---|---|---|
| 共用資料／評分 | `scripts/common.py` | boxed／明示選項解析、標籤旋轉、舊版 replay、JSON 工具；CPU 可閱讀使用 |
| 停止政策 | `scripts/round2_policy.py` | `gate_answer`、`wants_checkpoint`、`should_stop`、`replay_dense`；在線決策不讀 gold 或未來 checkpoint |
| 影片與模型底層 | `scripts/run_round1.py` | 模型載入、取幀、基本 Runner；不是新使用者的預設入口 |
| 原始 dense 解碼 | `scripts/round2_runtime.py` | `DenseRunner`、cache 分支、answer-prefix readout、token/time 計帳；需要 CUDA／模型 |
| Holmes 相容層 | `scripts/review4_common.py`、`scripts/review4_runtime.py` | A–J 多選與六選項 prompt 的隔離版本，避免改動舊凍結 runtime |
| Holmes transfer | `scripts/review4_hard_transfer.py` | 凍結配置、CPU preflight、profile 收集與摘要；`--profiles` 會啟動推論，舊組已完成 |
| MVP 確認組 | `scripts/prepare_review4_mvp.py`、`scripts/review4_mvp.py` | 成對 manifest、有限 quality/time schedule、完整組 gate；`--run` 是 GPU 實驗 |
| Sparse 對照 | `scripts/review4_improved_policy.py`、`scripts/review4_sparse_online.py` | 開發 replay 與 sparse8→32 adapter；保留為簡化對照，不能由 output tokens 推定實測延遲 |
| See-or-Think | `scripts/review4_see_or_think_prep.py`、`scripts/review4_see_or_think.py`、`scripts/review4_see_or_think_analysis.py` | 新資料排除、true subset prefill、dev 校正與單次 frozen test；方法為負面結果，獨立 CPU 審核已完成，狀態為 `pass_with_scientific_limitations`，限制見 [結果說明](SEE_OR_THINK_RESULTS.md) |
| 獨立審核 | `scripts/review4_independent_audit.py`、`scripts/review4_pending_audit.py`、`scripts/review4_contrastive_audit.py`、`scripts/audit_see_or_think.py` | 各自核對 source/protocol/raw/summary；不是所有分支共用的一鍵驗證器 |
| 報告整合 | `scripts/update_review3_report.py` | 讀完整 audit、核對 hashes、寫 snapshot、持鎖更新報告與來源包；保留原名稱以維持相容 |
| 內部論文來源 | `template/build_report.py`、`template/build_assets.py`、`template/build_review3_assets.py`、`template/build_review4_assets.py` | 原機保留的完整來源包以 `paper_data.json`／`review3_data.json` 產圖編譯；此 template 與私有 JSON 不在公開 clone 中 |

歷史輪次依原名保留。`prepare.py`、`run_round1.py`、`analyze_round1.py` 是最早資料／收集／分析；`prepare_round2.py`、`round2_worker.py`、`analyze_round2.py`、`view_routing.py` 是第二輪政策與路由；`run_review3_direct.py`、`run_review3_nextqa.py`、`run_review3_latency.py` 與 `analyze_review3_*.py` 是第三輪公平對照、transfer 與時間證據。`*_supervisor.py`、`*_launcher.py` 會排程或啟動程序，歷史已完成佇列不應再次執行。

`scripts/run_video_qa.py` 是公開版獨立單題入口，只用自己的影片、問題與選項及本機 model/processor 目錄，直接呼叫凍結 `review4_runtime.DenseRunner`，不讀歷史 manifest／dev warmup／私有結果。舊 `demo_video_reasoning.py` 保留為原機歷史入口，仍依賴未公開 manifest，公開版請用新入口。

`configs/` 存科學協定及 amendment，`tests/` 存契約測試；公開版的精簡結果與目前進度見 [STATUS](STATUS.md)／[EXPERIMENT_LOG](EXPERIMENT_LOG.md)。公開報告位於 `paper/report.pdf`；本機完整 `results/`、HANDOFF、raw 指標、`template/` 來源、私有 evidence JSON 與第三方 style 不隨公開版提供。公開 clone 執行論文重建會明確拒絕；不能由 sanitized summaries 還原私有 snapshot，也不能將公開結果當成新獨立審核。
