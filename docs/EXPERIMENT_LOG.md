# 實驗與工作紀錄

整理日期：2026-12-15，Asia/Taipei。以下12月10–14日為依留存工件整理的**回溯紀錄**；日期區段描述研究階段，不替代原始 generation／freeze 時間戳。保留負面結果與限制，不重寫原始實驗歷史。公開版不收錄原始題目、私人對話、完整 raw/log 或程序識別資訊。

所有協作者開始工作前先追加計畫並更新 [STATUS](STATUS.md)，結束後再追加結果、實際驗證與下一步。不能僅更新本頁或僅更新狀態頁。

| 時段／owner | 工作、凍結與資料範圍 | 結果、證據層級與下一步 |
|---|---|---|
| 2026-12-10–12，原研究協作者；回溯 | 建立原始影片 QA、答題格式與 early-exit 證據，分開 dev 選參與 holdout；凍結協定／程式以 `configs/` 原始 SHA bindings 與 amendment 為準 | 保留 parser、成本與來源去重限制；後續補普通 direct、固定預算與公平基線，不能用新名稱宣稱新估計器 |
| 2026-12-13，原研究協作者；回溯 | 原主佇列完成3468 requests；四資料集總660題包含歷史480與新增180 transfer。新增政策比較與 pooling 標為 post-hoc／跨階段描述性 | V-MAP 70.91%、full 70.61%；output 141.0／424.6；共享 GPU 配對時間3.383／8.032秒。Fixed32 同70.91%、output 49.46，保留強簡單對照。審核及原報告更新完成；不宣稱顯著提升、統計等效或普遍勝出 |
| 2026-12-13–14，原研究協作者；回溯 | Holmes140來源、七題型各20；完整 profile 與來源／raw／summary 審核。另保留已宣告 sparse schedule 的 late exploratory transfer | full 67/140、V-MAP 66、Fixed32 63、同權重 direct 66；直接回答很強。完整140組已納入報告；不是官方完整 benchmark，也不證明模型訓練無曝光 |
| 2026-12-14，原研究協作者；回溯 | 原夜間四組：Holmes paired latency112、EVA140、MVP192 requests、contrastive48 records／96 forwards；按完整 dataset group 發表，保留 frozen protocol | 四組均完整、獨立 audit 通過。MVP full／V-MAP 42/48，Fixed32／sparse 41/48；24 pair clusters、各方法 pair-both-correct 18/24。EVA 為不同架構，不能當成同權重控制；完成組不重跑 |
| 2026-12-14，原研究協作者；回溯 | MVP sparse 與 Fixed32 同題配對計時；固定政策、保留48 members | 逐題預測完全相同；2.0657／2.727秒，speed ratio 1.320，95% CI [1.186, 1.552]，共享 GPU。不是獨立硬體隔離或統計等效。BUZZY-style α=.5 與 V-only 同41/48，額外 prefill 未見 aggregate 品質收益，負面結果保留 |
| 2026-12-14，原研究協作者；回溯 | 848筆既有 direct 輸出的首答敏感度，明示 post-hoc CPU replay；primary parser／原結果不改 | MVP 另控制41/48，primary 40/48；保留一個後續真正修正會被提早截掉的情況。沒有該控制的 GPU／online latency，不能把 tokens 下降當實測加速 |
| 2026-12-14，See-or-Think 協作者；回溯 | dev210＋新 test126，policy／analysis 在 test 前凍結；true even/odd 子集 prefill，單次 frozen test。未為結果重選政策 | 未達成功條件，選定政策全走 direct64；test 55/126 與基線逐題相同，組合秒數3.6572／1.7893。與 direct64 的 accuracy CI [0,0] 來自相同動作，時間差+1.87秒，95% CI [1.76,1.98]。負面分支關閉；336題混合 dev/test 僅作描述性副發現 |
| 2026-12-14，原報告協作者；回溯 | 完整已審核原始結果更新正式報告及精簡來源包，保留來源包解壓重建流程 | 報告30頁／9圖／37表／23引用，原機53檔來源包 CRC、獨立產圖／PDF文字與像素一致通過。此版本不含 See-or-Think；公開版僅提供 `paper/report.pdf`，不分發內部來源與私有 JSON |
| 2026-12-15，See-or-Think 審核協作者 | `scripts/audit_see_or_think.py`：獨立 CPU 重算 frozen selection、test 表、配對 CI 與來源工件，不做新 generation 或 fitting | 狀態 `pass_with_scientific_limitations`。保留共享 GPU／組合時間、dev 風險推論條件、one-run／資料曝光等限制；[完整結果說明](SEE_OR_THINK_RESULTS.md)。審核通過不使方法變成成功，也不代表已寫入原報告 |
| 2026-12-15，文件／CPU 入口協作者；計畫與完成紀錄 | 在不改 frozen core／config 的前提下，新增 CODE_MAP／REPRODUCIBILITY／CONTRIBUTING、`scripts/project.py` 與 `scripts/run_video_qa.py`、自撰輸入範例；只做 CPU 整理 | 原工作目錄 `project.py test` 28項通過；`verify` 的選定38個 source bindings、PDF／ZIP metadata 與53檔 CRC 通過。自有影片 dry-run／缺模型與缺 GPU 拒絕／A–J／gold 白名單檢查通過；無 GPU 推論。這些不是 fresh-clone 驗證 |
| 2026-12-15，發布協作者；進行中 | 整理公開檔案 allowlist、授權／敏感資訊、公開 PDF 與 sanitized summaries；準備 GitHub | **公開 staging 測試待執行，GitHub 發布進行中。** 下一步實測 public clone 的 `status/test/verify`、自有影片 dry-run、缺私有 paper snapshots 的明確拒絕，記錄 skip／缺外部資產後才更新發布完成 |

後續追加格式（開始與結束各一筆；不覆蓋舊紀錄）：

```text
日期／時區：
owner、工作範圍、假設、成功／停止條件：
階段：planned / CPU-ready / GPU-complete / audited / paper-published / public-verified
freeze 時間、protocol/config/source SHA-256、amendment：
freeze／執行／驗證命令（未實際執行須註明）：
資料分割、去重單位、data/model/processor revision、seed：
預計／完成數、失敗／重試、raw 是否保留（公開僅摘要）：
結果、配對單位、CI、成本計帳範圍、硬體／共享資源限制：
負面結果、假設判定、獨立 audit 與論文狀態：
下一步、owner、STATUS.md 同步更新：
```

歷史命令與 freeze hashes 以原凍結工件及公開配置為準；回溯欄位沒有可靠證據時填未記錄，不能補造命令、時間、CI 或完成狀態。唯讀 CPU integrity check 不等於重新審核外部 raw、模型或資料集。

## 2026-12-15：公開 staging 驗證完成，遠端授權待完成

- owner：發布協作者；未執行新 GPU／模型實驗。160檔經明確 allowlist 篩選，靜態審核通過，零 findings；首次測試產生的 bytecode 已移除，CPU wrapper 現在也抑制子程序 bytecode。
- 公開 staging 實跑 `python scripts/project.py test`：27項通過、1項因缺歷史 manifest 跳過；沒有修改 frozen tests。111個 Python 檔案語法檢查通過。
- `python scripts/project.py verify`：38個 frozen source bindings 加 PDF／公開摘要共40個 SHA checks 通過；私有 source ZIP 不提供，明示 unavailable。這不是新 raw 科學審核。
- `status` 與 `run_video_qa.py --dry-run` 通過；範例影片／本機權重缺少如實列出，未載入模型。`project.py paper` 因缺私有 snapshot 如預期回傳2，不宣稱重建成功。
- GitHub owner 已透過現有 SSH 確認；建立 repo 所需 API 登入尚待完成。遠端尚未建立，下一步建立乾淨提交、clone 核對與公開推送。

## 2026-12-15：GitHub 公開發布與遠端 clone 驗證完成

- owner：發布協作者。公開 repo：[Tekai-Yen/V-Map](https://github.com/Tekai-Yen/V-Map)，預設分支 `main`；GitHub API 確認 `private=false`。
- 初始發布 commit：`a4d830ad3909909bbd00f8ded68cd3f5ab7e7f95`。從 GitHub HTTPS 重新 clone，160個 tracked files 逐檔 SHA 與發布 allowlist 一致；不是拿原機完整資料當公開環境測試。
- 遠端 clone 實跑：`python scripts/project.py status`／`test`／`verify`，27項通過、1項因缺歷史 manifest 跳過、40個 SHA checks 通過。單題 `--dry-run` 通過且列出缺少的外部資產；`paper` 因缺內部 snapshots 如預期拒絕（returncode2）。
- 未執行新模型或 GPU 實驗。公開 summary 是回溯聚合，PDF尚未整合新 See-or-Think 審核；權重、影片、完整題目、raw 與私有 paper source archive 不隨版提供。
- 本次後續提交只同步發布紀錄、clone 指令和 CPU 驗證摘要；保留初始 commit 作為上述遠端測試的精確版本。隊友接手後務必同時更新本日誌與 STATUS.md。

## 2026-12-15：研究延伸規劃開始（未啟動實驗）

- owner：主 agent 整合；evidence／statistics／literature 三個隔離 agent 分別只負責 `docs/planning/` 下獨立核對文件。使用者要求本輪先規劃，下一個 session 再落實。
- 假說與 scope：評估「推理前綴形成後，時間性視覺證據對答案的受控影響，是否能區分有益與有害續推」。先查既有事件定義、近鄰文獻、介入有效性與正對照，不預設 visual drift 為真。
- 狀態：planning；不啟動 GPU、下載大型資產、排程 worker、改 frozen sources／既有 primary results 或 paper。新實驗的 sample manifests／source hashes／量測驗證尚未凍結。
- 預定交付：`docs/RESEARCH_PLAN.md`、`configs/review5_plan.json`、更新 STATUS／HANDOFF；完整命令待新 adapter 實作後才能標記 runnable。原主佇列及負面分支保持完成／關閉。

## 2026-12-15：研究延伸規劃交付（planning complete；執行仍planned）

- owner：主agent整合，evidence／statistics／literature三個agent隔離核對。交付 [RESEARCH_PLAN.md](RESEARCH_PLAN.md)、`configs/review5_plan.json` 與三份 `docs/planning/*20261215.md`。主文已交由statistics agent複核階段／樣本上限，修正確認條件循環及DeltaV必須有預期負方向；沒有把planning JSON當frozen science protocol。
- 既有證據獨立CPU核對：660來源，434兩者對、160兩者錯、32rescue、34ruin；負t32 margin條件AUROC=.503676，637有效readouts，66事件均有效。各dataset方向不同，不能從pooled .504推出所有confidence無資訊。799/799是VideoAuto雙box條件統計；text-only未全面配對原660。
- 文獻核對新增最接近When Thinking Drifts／Video-R2／TVC等，拒絕「首個video drift／attention／faithfulness」敘事；候選研究改為固定可見prefix的影片×文字交叉介入，分開claimed grounding、attention與條件介入效應，並預先列正確摘要／錨定／取樣不足等替代解釋。新穎性仍待protocol逐項比對。
- 下一session階段：有效性smoke → 舊66＋66stable回溯探索及96來源正對照校準 → 通過閘門才做新32pairs／2模型機制pilot。明示全影片交換不等於逐幀因果定位；局部時間歸因需獨立標註及後續確認。
- 樣本／成本上限：P1A最多396主teacher-forced readouts＋132純文字先驗＋132額外控制；P1B96×2×3最多576完整requests（僅一個事前固定modality block）；P2最多384生成＋640教師強制／控制forwards。新session建議累積GPU≤24h，smoke估算超額就不開後續階段。上限不是實際已完成數，也不保證全部階段能在預算內完成。
- 統計：3pp配對差異需求依discordance .10/.20/.30/.50約870/1742/2614/4359獨立來源，cluster／多重比較另計；32pairs只作pilot。66事件AUC下界未過.60記inconclusive，不當作機制不存在；正控制校準不等於新來源確認。
- 實際完成：規劃、文獻查核、既有CPU證據核對與文件一致性檢查。**新GPU=0，新模型推論=0，新樣本manifest=未建立，新協定／執行source hashes=未凍結，新adapter=未實作。** 沒有改既有frozen程式／primary scores／原PDF／ready marker。下一owner依HANDOFF的新段落落實，每階段同步STATUS與本日誌。
