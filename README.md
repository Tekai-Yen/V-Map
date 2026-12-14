# V-Map

研究影片多選問答的免訓練推論控制：中途答案探測、短推理、直接回答與影格預算。這是課程研究專案；沒有宣稱會議接受或新方法全面勝出。

**隊友開始前請讀 [目前進度](docs/STATUS.md) 與 [實驗日誌](docs/EXPERIMENT_LOG.md)。每次新增／修改實驗、修正評分、得到結果或結束工作，都必須更新兩份文件，保留失敗、阻塞與負面結果。** 協作規範見 [CONTRIBUTING](CONTRIBUTING.md)。

下一步研究與交接：[分階段研究計畫](docs/RESEARCH_PLAN.md)（規劃完成，尚未啟動新實驗）。

導覽：[程式地圖](docs/CODE_MAP.md) · [環境與重現限制](docs/REPRODUCIBILITY.md) · [See-or-Think 結果](docs/SEE_OR_THINK_RESULTS.md) · [公開範圍](docs/PUBLICATION.md)

## CPU 快速檢查

建議 Python 3.11 以上。以下不載入模型、不開 GPU 工作：

```bash
git clone https://github.com/Tekai-Yen/V-Map.git
cd V-Map
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python scripts/project.py status
python scripts/project.py test
python scripts/project.py verify
```

`verify` 核對可用檔案與 SHA-256，不代表重跑模型或審核全部 raw。公開版不含歷史題目 manifest，依賴它的測試會明示跳過。

## 使用自己的影片

修改 [examples/video_qa.json](examples/video_qa.json) 的影片路徑、問題與選項。範例為自行撰寫的格式示意，沒有附影片。CPU 檢查會列出缺少的本機資產：

```bash
python scripts/run_video_qa.py --input-json examples/video_qa.json \
  --model-dir /path/to/Video-R1-7B --processor-dir /path/to/processor --dry-run
```

實際推論另需 CUDA、相容 PyTorch、requirements.txt 的模型套件及合法取得的本機權重／processor：

```bash
python scripts/run_video_qa.py --input-json examples/video_qa.json \
  --model-dir /path/to/Video-R1-7B --processor-dir /path/to/processor \
  --policy vmap --gpu 0 --storage-root /tmp/vmap --run
```

支援 `full`、`vmap`、`fixed32`。V-MAP 在32幀輸入下，於 thought tokens 0/8/16/32/64/128/256/512 探測；有效答案的選項正規化 top-two margin ≥ .75 就停止。凍結控制器不會因新輸入重新選門檻。入口會檢查 GPU 資源；cache／輸出放指定的外部儲存目錄。

## 已知結果

| 完整實驗組 | 結果與解讀 |
|---|---|
| 原四資料集660題（跨階段描述性合併） | full 70.61%／424.6 output tokens；V-MAP 70.91%／141.0；Fixed32 同為70.91%／49.5。短推理是必要強對照。 |
| 原 Holmes140題 | full67、V-MAP66、Fixed32為63、direct32為66題正確。 |
| MVP24pairs／48題 | full／V-MAP42；Fixed32／sparse41；direct40。Sparse與Fixed32答案相同，該共享GPU配對時間約2.07 vs2.73秒。 |
| See-or-Think：dev210＋一次 frozen test126 | 政策退化為全部 direct64；test同為55/126，卻增加探測成本（組合時間3.66 vs1.79秒）。未達成功標準，分支關閉。 |

See-or-Think 獨立 CPU 審核結論為 `pass_with_scientific_limitations`。詳細 CI、成本邊界與反例見[結果文件](docs/SEE_OR_THINK_RESULTS.md)。336題合併含開發資料，不能當成新的確認實驗；小樣本差異不顯著不能推論等效。更少 output 不等於更少實際推論時間。

## 目錄與交接

```text
scripts/         凍結核心、準備／實驗／分析／審核、新統一入口
configs/         經篩選的科學協定，不含完整題目 manifest
tests/          CPU 契約測試
examples/        自行撰寫的單題輸入格式
docs/           狀態、日誌、方法結果與協作規範
results/public/  發佈時整理的聚合數字，不是原始生成日誌
paper/           經審查的研究草稿 PDF
```

歷史腳本保留原位置與 bytes，避免破壞 frozen provenance。supervisor／launcher 會啟動實驗，**不要為了熟悉專案就重啟已完成佇列**。公開單題入口是 `scripts/run_video_qa.py`；舊 demo 依賴原機 manifest。

公開 repo 不含權重、影音、完整題目／gold、raw JSONL、機器程序狀態、私有交接或完整 paper evidence snapshots。歷史腳本存在不表示 clone 已具備全部輸入。公開30頁 PDF 尚未加入 See-or-Think 新審核；不附可重建全部圖表的私有 source archive。完整限制見重現文件。

本次發佈未替原作者另行指定整體軟體授權；第三方模型、資料集與依賴遵循各自條款。
