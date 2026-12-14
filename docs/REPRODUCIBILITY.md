# 重現與驗證

公開版提供程式、凍結配置、精簡結果與 [`paper/report.pdf`](../paper/report.pdf)；影片、模型、完整 raw/log/cache 另外取得。歷史論文的 `template/` 來源、私有 evidence JSON 與第三方 style 未公開，因此 fresh clone 無法重建 PDF。先閱讀 [STATUS](STATUS.md) 判斷哪些組已完成、已審核及已納入論文。CPU 測試通過、GPU 收集完成、獨立 audit 通過與可發表是四種不同狀態。See-or-Think 已完成獨立 CPU 審核，狀態為 `pass_with_scientific_limitations`；方法仍為負面結果，科學限制見[結果說明](SEE_OR_THINK_RESULTS.md)。

最小 CPU 路徑使用 Python 3.11 以上（`hashlib.file_digest` 的需求）。原研究環境為 Python 3.13.12、NumPy 2.4.4；以下不會安裝 CUDA 或模型：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.4
python scripts/project.py status
python scripts/project.py test
python scripts/project.py verify
```

NumPy 2.4.4 適用 Python 3.11 以上。`status`／`verify` 本身只用標準函式庫。`test` 只執行 `tests/test_contracts.py` 與 `tests/test_round2.py` 的 28 個既有測試，子程序隱藏 CUDA。公開版若不含原 manifest，來源去重測試會明示 skipped；不能宣稱完整 28 項全部通過。其餘 parser、policy 與統計契約仍可跑，不需影片、模型或 scipy。

`verify` 核對四個目前 review4 配置的 `source_sha256`、可用的 PDF／ZIP metadata、ZIP CRC 與路徑；若有 `docs/public_artifacts.json`，也核對其中 `files` 的相對路徑 SHA-256。缺少 metadata／來源會列入 `unavailable`，不冒充已驗證；有不一致回傳非零。完全沒有可查項目回傳 2。成功僅代表可用檔案的完整性檢查，輸出固定標明外部 raw／模型／資料集未重新審核；它不重跑 source build、目視 PDF 或任何推論。

論文重建僅適用完整內部來源包或原機含 `template/paper_data.json`、`template/review3_data.json` 的 snapshot；公開版不提供上述來源與私有 JSON，`project.py paper` 會明確拒絕並列出缺檔，請讀發布 PDF、用 `verify` 核對 hashes。精簡 summaries 無法取代完整 snapshot。以下僅供具備完整內部來源時使用，另外需要 `numpy==2.4.4`、`matplotlib==3.10.8`、`PyMuPDF==1.28.2`，並在 PATH 安裝 Tectonic：

```bash
python -m pip install matplotlib==3.10.8 PyMuPDF==1.28.2
python scripts/project.py paper
```

此命令明確呼叫 `template/build_report.py`，會重畫圖、編譯、更新 PDF／audit／來源 ZIP，並解壓來源包再次產圖編譯，比較 PDF 文字及像素；不需 GPU、模型或原始影片。也可將來源 ZIP 解壓後進入 `video_stopping_paper/` 執行 `python build_report.py`。既有 builder **沒有 `--verify` 參數**；`--no-package` 只略過再次打包，`--no-assets` 只略過產圖，不是唯讀驗證模式。唯讀核對用 `project.py verify`。

論文 builder 仍沿用研究機器的 scratch 慣例：中介檔在 `/tmp/tekai324_deer/review3/report`；若 PATH 找不到 Tectonic，會嘗試 `/tmp/tekai324_deer/tex/bin/tectonic`，TeX cache 指向 `/tmp/tekai324_deer/tex/cache`。需有這些 scratch 路徑的寫入權限。這是目前可攜性限制，沒有在此次整理中悄悄改動已驗證來源。

原機實驗 Python 位於 `/tmp/tekai324_deer/env/bin/python`，這是既有 scratch 環境，公開 clone 不會自動擁有。完整 GPU 環境另讀 `requirements.txt`，研究機使用 torch 2.12.0+cu130、torchvision 0.27.0+cu130、transformers 4.57.6、accelerate 1.16.0、av 16.1.0、scipy 1.18.1。torch／torchvision 沒有由該 requirements 安裝；需依硬體與可用套件來源另外準備。這些版本是已量測機器的紀錄，不能據此保證其他 CUDA／硬體有相同速度。CPU 導覽不需要安裝完整 requirements。

完整重做模型實驗需要另外取得各配置指定的資料集、影片、模型 revision、processor/tokenizer 與外部 baseline 程式；依各來源授權取得，gated 資產需使用自己的核准權限。不要把 token、帳密、資料集或權重提交到 Git。資料／模型／cache／完整 raw／log 全放 scratch。凍結配置保留了原機器的絕對 scratch 路徑與 artifact hashes；換機器時先建立新本機配置與明示 amendment，記錄路徑、revision、source hash 及改動範圍，再做 preflight。不要批次改寫舊 frozen JSON，也不要將缺資產誤報為可完整重現。

原機完整證據更新論文才使用：

```bash
python scripts/project.py paper --update-local
```

它需要原本的 HANDOFF、review3 policy/audit JSON 與 `report_updater_ready.json` 的 `ready=true`；公開 clone 不提供全部原始證據時會明確拒絕。既有 updater 會再核對 runtime raw、完整組、summary/config/source hashes，並使用 scratch 的 `updater.lock` 防止並行覆寫。`busy` 與 `unchanged` 都可能 exit 0，需讀 JSON 的 status；只有完整 build／audit／來源包驗證之後才發布新的 ready marker。不要刪鎖、手改 ready 或從 CPU-ready 推論 GPU 已完成。

開始與結束工作都要更新 [EXPERIMENT_LOG](EXPERIMENT_LOG.md) 與 [STATUS](STATUS.md)，格式見 [CONTRIBUTING](../CONTRIBUTING.md)。已完成的歷史佇列不需要重跑。若獲准新增有限 GPU 工作，先讀本機 HANDOFF／WORK_STATE／live status、查 recorded PID 及實際程序，再讀 resource policy、檢查可用資源；不停止其他工作。公開 snapshot 是紀錄，不能代替即時資源檢查。

自己的影片可用獨立入口，不需私有 manifest 或歷史 warmup：

```bash
python scripts/run_video_qa.py --input-json examples/video_qa.json --model-dir /tmp/vmap/models/Video-R1-7B --processor-dir /tmp/vmap/models/processor --dry-run
```

範例是自行撰寫的合成情境。把 `video_path` 改為自己的影片（相對路徑以 JSON 所在目錄為準），問題與 2–10 個連續大寫 A–J 選項可自行修改。`--dry-run` 只用標準函式庫、驗證結構與必要檔案存在性，缺影片或模型仍會列出 `missing_assets` 並回傳有效配置；`assets_ready` 不代表模型內容／revision 已獨立驗證。它不建立 cache、不查 GPU、不載模型。輸入若帶 `gold`／`answer`／其他 metadata，程式會在呼叫模型前以欄位白名單丟棄，只提供空白 answer。

實際推論需先安裝前述完整 GPU 環境、取得本機模型與相容 processor。原模型 pin 是 `Video-R1/Video-R1-7B@e6840e4cdc86b484b05aacdcb5c88ad3d7ef3d76`。原機可依 `configs/round2.json` 使用 `python scripts/prepare_models.py --download-missing --prepare-processor`；它會處理該配置中所有模型並使用既有絕對 scratch 路徑。若只準備自己的單題環境，可使用 huggingface-hub 的 `snapshot_download` 指定上述 repo/revision 及自己的 scratch `local_dir`，下載權重、config、tokenizer/processor 檔案。若 gated，先用自己的核准帳號取得權限；不要將 token 寫進命令紀錄或 Git。原機相容 processor 將 `preprocessor_config.json` 的 `image_processor_type` 改為 `Qwen2VLImageProcessor`，其餘 tokenizer/template 保持原樣；自建 alias 時另存新目錄並記錄此轉換，勿覆寫原下載快照。

確認資產後明確執行：

```bash
python scripts/run_video_qa.py --input-json examples/video_qa.json --model-dir /tmp/vmap/models/Video-R1-7B --processor-dir /tmp/vmap/models/processor --policy vmap --gpu 0 --run
```

`--policy full|vmap|fixed32` 擇一，固定 32 幀、原生 Video-R1 prompt、greedy BF16/SDPA、2048 token 上限；V-MAP margin=.75，checkpoints=0/8/16/32/64/128/256/512，不做選參或訓練。需明確給 physical GPU；程式在 torch import 前設定可見性，預設兩次相隔 20 秒確認 free≥28000 MiB，process memory fraction=.24，不停止其他程序。資源門檻可用 `--min-free-mib`／`--max-gpu-memory-fraction` 明示覆寫並記在輸出。

所有 frame cache、HF/cache 與單題結果預設在 `/tmp/vmap`，可用 `--storage-root` 指向自己的 scratch；模型與 processor 只從給定本機目錄載入，不自動下載。沒有歷史資料、選參結果或 warmup 依賴。輸出是自用單題示範，時間包含當次解碼／prefill／online probes，模型載入另列；沒有 warmup、配對 baseline 或硬體隔離，不能據此宣稱 benchmark 加速。
