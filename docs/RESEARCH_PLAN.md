# 下一輪研究計畫：推理前綴與時間性視覺證據

日期：2026-12-15（Asia/Taipei）。**狀態：規劃完成，未啟動新模型／GPU實驗；不是已凍結的生成協定。** 使用者本輪要求規劃，下一個 session 實作。先讀本頁，再讀 [STATUS](STATUS.md)、[EXPERIMENT_LOG](EXPERIMENT_LOG.md)；原機仍先依 AGENTS 讀 HANDOFF、review3 WORK_STATE 與 live status。機器可讀階段／上限見 `configs/review5_plan.json`。

## 決策與候選科學問題

**優先做方向1＋2的受控機制研究；先研究影片證據和既有推理文字各自如何影響答案，不先開發新router，也不先掃大規模 frames×tokens grid。** 原主軸仍是免訓練影片推論控制：什麼時候值得續推，什麼時候簡單讀答案較好。機制診斷若有價值，才考慮長出停止／重新取證方法。

一句話研究問題：**固定可見的推理前綴後，答案對時間性視覺證據的反應，能否解釋並預測「續推救回／弄錯」的差別，且超越同決策時點的信心？** 這是待驗證的問題，不是已成立的論文標題或新穎性宣稱。

不預設「長推理必定造成視覺漂移」。需要區分：H1 有害的證據偏離、H2 正確視覺資訊已充分摘要到文字、H3 答案文字錨定／複製、H4 當前視覺取樣根本沒有涵蓋所需證據。注意力下降同時符合多種解釋，不能單獨證明 H1。

## 對外部建議的獨立判斷

- 主會方法貢獻不足、正對照／成本／樣本量需要補，判斷合理；不採用「主會必定3/10」「workshop必接受」的確定預測。沒有實證前不承諾會議級結果。
- `.504` 是負 t32 top-two margin 在66個依gold與未來結果選出的事件上的AUROC，不是所有信心訊號的資訊上限。MMVU為.891、Video-MME為.259，pooled值掩蓋異質性。不能把「無分流空間」當定理。Fixed32是加answer suffix的強制readout，不是模型自然發出的「原本信念」；rescue／ruin還可能含readout語意或格式效應，必須保留invalid／提前EOS分層與相同suffix控制。
- 66事件可以便宜探索，但不能充當新test。只重跑這66題，容易把目前答對與否／資料集差異當成機制；需 stable-correct／stable-wrong 控制。AUC=.70在32/34事件的規劃近似CI約[.573,.827]，下界未過.60通常是未定，不等於沒有機制。
- 799/799 首末答案相同是 **VideoAuto** 的800條中799條雙box軌跡；另1條只有一個box。不能當成 native Video-R1 的結果，也不能單憑一致性宣稱CoT不忠實。
- 舊text-only並未與原660題完整配對，必須新增相同模型／來源／prompt／prefix的控制。
- 「至少3模型、每格1000題」不是固定定律。先用2個模型建立可識別性與正對照；通過後再加入不同架構及新來源。3pp配對差異的需求取決於discordance／cluster，不可直接套1000。
- 同checkpoint內可以公平比direct／Fixed32／full／新介入；EVAThink、AdaThinkV、Video-FLAIR包含訓練與模式設計，不是能原樣插入任意checkpoint的三個控制器。跨checkpoint原生復現另表列，不混成單一控制器比較。

完整核對：[證據](planning/EVIDENCE_CHECK_20261215.md)、[統計](planning/STATISTICAL_DESIGN_20261215.md)、[文獻](planning/LITERATURE_CHECK_20261215.md)。

## 新穎性邊界：最重要的前置閘門

| 最接近工作 | 已經有的內容 | 本計畫不能再宣稱什麼 |
|---|---|---|
| [When Thinking Drifts](https://arxiv.org/html/2510.06077v1) | 影片CoT覆蓋正確直覺、視覺漂移、Visual Evidence Reward訓練 | 首次發現影片visual drift；只把圖像現象搬到影片就算新方法 |
| [Video-R2](https://arxiv.org/html/2511.23478) | TAC、VAS、時間對齊訓練及video attention分析；VAS本身是文字judge proxy，非attention權重 | 首次評估影片推理一致性／視覺依賴；把VAS當因果grounding |
| [TVC](https://aclanthology.org/2025.acl-long.257.pdf) | 中途截斷、移除圖像後續推、重新注入視覺 | 中途移除／重新放入視覺本身就是新穎性 |
| [More Thinking, Less Seeing](https://proceedings.neurips.cc/paper_files/paper/2025/file/777db387a5ccb131ba8c7cd155166b85-Paper-Conference.pdf) | 推理長度、attention與感知可靠度 | 單一attention衰減圖構成新機制 |
| [Lanham et al.](https://arxiv.org/abs/2307.13702)／CaST-Bench等 | CoT介入、證據與答案faithfulness評估 | 第一次做CoT忠實度或影片證據faithfulness |

候選增量是：**在真值可追蹤的minimal video pairs上，對影片與固定文字前綴做交叉介入，分開量測視覺依賴與文字依賴，再連到rescue/ruin與新來源續推價值。** 目前未證明這個組合沒有被做過。下一session實作前完成最接近工作逐項protocol矩陣；若已高度重合，縮小成可重現評估／workshop主線，不靠改名迴避prior art。

## 階段0：介入可識別性與工程預檢（下一session先做）

1. CPU核對既有660來源、66事件、four-way strata、raw/config/source hashes、已用來源排除清單；本輪已獨立核對，實作時讀證據而非重跑原佇列。
2. 新建隔離的 `review5_` adapter／配置。先做至多6個來源的smoke，檢查完整prefill、prefix重播、video tensor／timestamps／grid、讀取答案及計帳。先不抓全部attention，不新增大型訓練。
3. **不要只在舊cache上mask／換video KV。** 視覺資訊已融合進question／thought states，SoT的舊mask失敗已有直接證據。每個介入從原始指定影片＋相同question/options＋固定可見thought prefix完整重prefill；用teacher forcing，不帶gold。這測的是「給定文字前綴時對視覺輸入的敏感度」，不是保證清除所有曾經由視覺產生的文字資訊。
4. Sham必須重播相同input／prefix並重現canonical讀答；預先記錄浮點容差、near-tie與backend不一致。建議同backend option-normalized probability最大差≤1e-3且greedy答案一致；不通過就先修／明示新版本，不悄悄刪掉不一致題目。此值是工程容差，不是科學成功條件。
5. 影片正控制：同題幹、同候選、相反gold的官方MVP pair，先確認原始t0影像差異能改變答案分布。若模型連整段有效影片差異都無反應，記為assay未建立／模型對該任務無視覺敏感度，不能據此否定「推理中漂移」。
6. 無效／缺媒體／早EOS／不到t32／格式失敗全部記錄；不為湊66事件或漂亮AUC替換來源。影片重排可能改真值，只能稱原答案保持率，不能沿用原gold稱accuracy。

**階段0停止：** sham、視覺正控制、gold隔離或prefix忠實重播任一不通過，停止科學解讀與擴大。最多兩次明示修訂／smoke循環；仍失敗則交接technical-invalid，不整夜反覆試backend。

## 階段1A：便宜回溯探索（舊資料，不能作確認）

- Video-R1原660中全部66事件＋66 stable controls（both-correct33、both-wrong33），按dataset／原split分層與hash固定抽取；不能按新feature選樣。若某層不足，先記固定補額規則。
- 先只做t32、三種完整prefill：原影片、無影片但保留相同prefix、時間區塊重排。共最多396個teacher-forced readout forwards，**不是396次完整生成**。t0控制與sham另計上限；不用重跑原660條full。
- 無影片＋既有視覺prefix仍可能含視覺摘要，不能叫純文字先驗。真正question-only先驗須是沒有該prefix的 `p_text,0`，另取≤132次readout。是否更接近 `p_text,0` 僅為描述性輔助，不當因果證據。
- 四個strata一併報分布、dataset interaction、coverage；新score和同時點t32 margin／entropy比較。最多預先記錄兩類候選：介入引起的option-distribution變化、校正後attention聚合；若探索多個設定，全部列出。未來t128/final只用來描述，不拿來和t32信心比「在線預測力」。
- 只有需要定位時，對hash選的至多24來源（四strata各6）做額外attention診斷。先做單query／少量預定層頭的聚合，不存每層整個N×N矩陣。SDPA未必提供attention；eager或hook須通過獨立重播檢查，不改舊runner。
- 原始attention mass會隨文字token數稀釋；至少同時報video/文字token數、per-token密度、時間位置、layer/head與長度控制。Qwen temporal patches混合兩幀時只宣稱temporal-block歸因，不假裝精確單幀因果定位。

這66事件上的AUC只可協助選後續一個primary score，不能把CI當新確認。`.70且下界>.60`不是硬性的機制生死線；結果分 promising／inconclusive／negative-with-scope／technical-invalid。低attention AUC不會自動關閉有有效介入效應的研究，反之高AUC不自動建立機制。

## 階段1B：正推理收益校準（和1A可分agent並行）

- 模型1為已pin的Video-R1-7B；模型2優先[官方Video-R2-7B](https://github.com/mbzuai-oryx/Video-R2)，因它直接針對grounding／consistency，且可望共用Qwen2.5系adapter。下載前核對實際模型card、revision、processor、license、影片支援與顯存；公開存在不等於本機已ready。
- 優先核對VideoMathQA完整輸入與媒體。官方Video-R1的+10.2pp來自有字幕條件，visual-only約+2.4pp，不能套到本專案無字幕32幀。視覺only與官方字幕必須分block，不能拿字幕增益稱視覺推理增益。
- 在新、outcome-blind、按video去重的96個校準來源上，兩模型各比同checkpoint的direct／Fixed32／full，最多576個完整requests。媒體不足96則事前減少並註明，不把同影片多題湊成96獨立來源。此集合是開發校準，不能再充當最終test。
- Video-MMMU只在正式授權、影片、adaptation圖片和A–J接口全部齊全時作預先指定替代；不得因VideoMathQA模型分數不好就換成更漂亮的dataset。兩個資料來源最多各一次存取／格式評估，缺權限記blocked，不繞gate。
- 進展資源準則：至少一個預定模型／設定上，full相對direct及Fixed32的觀察增益有研究價值（預設約≥5pp），且無明顯parser／truncation問題。這是校準決策，不是「已證明推理有效」。CI仍須報；寬CI記inconclusive。正式正對照必須在新確認來源、足夠power下獨立建立。
- 96來源不足以排除3pp收益；若沒有進展，記「在此校準預算未建立正對照」，縮小論文外推或停止昂貴擴大。不可宣稱這個模型不會推理，也不繼續盲搜大量模型／dataset。

## 階段2：新的成對機制pilot（1A／1B／工程閘門通過後才做）

選**新的32個MVP pairs（64 members）**，排除原24pairs、warmup、所有舊660／Holmes／SoT已用來源及已知同源影片。按pair ID hash而非模型答案選樣，保存排除範圍；不承諾預訓練無污染。選兩模型；總pair數固定32，不能邊看普通CI邊補題直到顯著。

對每個pair，官方兩影片 `vA,vB` 的同一題與候選有相反gold `a,b`。先各自原生生成，保存 **t32可見prefix** `rA,rB`；隨後完整重prefill交叉評分：

| 當前影片 | prefix來自vA | prefix來自vB |
|---|---|---|
| vA | 自洽控制 | 文字／視覺衝突 |
| vB | 文字／視覺衝突 | 自洽控制 |

另有空prefix t0、sham、同成本的固定／隨機時間區塊重排控制。沒有獨立時間證據標註時，不能把某區塊稱為「非關鍵」。t128僅是有條件的後續診斷，不加入首個pilot的主要grid。先凍結token邊界與readout suffix，所有cells相同；兩成員未到t32時保留為不可達並報coverage，不能無聲排除。t0→t32曲線在同一可達pair集合比較，並另報全體任務結果。

**主要可觀察量（介入，不是attention）：** `p_a(v,r)`為相同readout對答案a的選項正規化機率。定義

```text
V_t = 1/2 * [(p_a(vA,rA_t) - p_a(vB,rA_t))
           + (p_a(vA,rB_t) - p_a(vB,rB_t))]
T_t = 1/2 * [(p_a(vA,rA_t) - p_a(vA,rB_t))
           + (p_a(vB,rA_t) - p_a(vB,rB_t))]
Primary contrast: DeltaV = V_32 - V_0
```

V量測給定文字時對當前影片差異的反應，T量測給定影片時對前綴差異的反應。按pair共同bootstrap，seed與次數在生成前凍結；暫定10,000次、雙側95%CI。主要問題不是「答案有沒有變」而是是否跟隨有正確真值的影片差異，及這如何隨prefix改變。

**不可過度解讀：** V下降可能是正確摘要，並非必然漂移；衝突prefix屬分布外介入，不能證明自然CoT不忠實。交叉重prefill會重新計算prefix hidden states，並非保持自然run所有latent states不變。不能將MVP兩影片當成只改一個frame的完美因果世界。需要四strata、sham／等長文字／同成本時間控制及真實資料的額外確認，才能支持更強機制敘述。

進展判準須在pilot開跑前定稿。本計畫建議：assay可識別，原H1的主要DeltaV觀察值≤−0.05（視覺依賴下降；這是答案機率差，**不是accuracy 5pp**）且方向穩定、信號不被sham／單純長度控制解釋，才投入同方向確認。pilot95%CI排除0是支持訊號，非足夠novelty；CI寬為inconclusive。若有效量測能排除事前最小有用效果，記negative-with-scope。若相反方向，保留並討論H2等替代，不事後翻方向宣稱原假說成功。

**模型與時間軸界線：** 在freeze前指定一個primary模型；建議Video-R2為主要機制比較、Video-R1為事前指定複驗，不把兩者任一顯著當原假說成功；若都作主要檢定需處理多重比較。整對影片交換仍是全影片依賴assay，不能單憑它宣稱找到關鍵時間幀。階段3若要主張「時間性證據機制」，必須加入有獨立時間證據標註／可驗證真值的局部時間介入、相同長度的對照區塊，以及至少一個真實影片來源範圍。標註者不可看模型rescue／ruin結果，標註也不是部署時免費oracle。若無這層證據，論文範圍限於影片與文字前綴的受控依賴。

**用途界線：** 交叉影片需要另一個影片及gold來定義方向，僅是offline機制assay，不能直接當部署router。若後續要router，只能使用當時可取得的影片變體／prefix資料，不含gold、另一世界答案或未來thought。介入需要額外prefill，須全數計入成本。

首個pair pilot上限：兩模型×32pairs，每pair至多6個原生baseline requests、6個t0/t32交叉readout forwards、2個sham、2個時間控制，共最多1024個不同型態的工作單元；分開列生成與teacher-forced forward，不能當相同成本的1024次完整生成。重播不一定能等價替代online Fixed32，需明示採用的證據層級。

## 階段3：有條件的確認／方法（現在不排程）

只有下列同時成立才擴大：介入有效；至少一個P1B正對照有值得確認的校準收益；機制超越長度／文字複製等替代；最接近文獻仍有清楚增量。

1. 用pilot變異與discordance做power analysis，再固定新確認N、primary contrast、dataset/model分層與多重比較。同一預先登錄確認階段須在未用於校準的新來源上獨立確認正推理收益；P1B進展只允許準備確認，不提前宣稱正對照成立。不能直接沿用32pairs做主會泛化結論。舊660／舊132／新32pairs校準後都不是untouched test。
2. 若要證明3pp accuracy提升，兩側α=.05、80%power，q=.10/.20/.30/.50時近似需870/1742/2614/4359個獨立配對來源；cluster、失敗與多重比較另增。VideoMathQA的題數本身有限，多題同video更少，不能預先承諾單一dataset提供1000獨立來源。若預算不足，主張機制效應而非硬稱小幅品質增益成立。
3. 增加一個不同架構的已釋出推理checkpoint作外部轉移，先驗證video input、direct／thinking模式與readout。R1與R2同為7B不等於跨架構；EVA／Qwen3等需正式pin與adapter，不假裝現成可互換。較完整論文的目標範圍可為3個checkpoint（至少2種模型家族）、2個真實影片benchmark加MVP的受控證據；這是分階段外部複驗目標，不是現在就排的最低數量或錄取保證。只通過第一個synthetic pair pilot時，不能跨benchmark／模型普遍化。
4. 只有已辨識機制才試最多一個免訓練介入，例如t32重新取證；同時比較無介入、固定讀答、等成本隨機／固定時間重新取證、TVC-style控制。它是機制引導的候選設計，未證明有理論保證，也不是因為「重新注入」就新穎。
5. 主張新router時，凍結可部署feature與方向，在新來源比較同決策時點margin／entropy，報paired AUC difference及實際品質／成本；不能只挑discordant題報AUC。各dataset分開報，不事後按dataset翻轉feature方向。

方向3的全compute-scaling研究暫緩。若機制分支無收穫，保留現有誠實實證稿，而不是立刻啟動3模型×4dataset×幀數×解析度×投票的大grid。

## 成本與資源協定

- 新code、模型、配置、資料與raw分別記hash；bulk/cache/log仍放本機指定scratch，公開日誌不放完整題目、憑證或機器程序清單。
- 生成可在政策允許的共享卡做，但速度一律diagnostic。正式效率至少要一個觀察無其他compute程序、隨機method order、warmup、同源重複的cohort；不停止別人的工作，不把未觀察到競爭當硬體獨占保證。量測期間也檢查競爭，受干擾cohort另報。
- 同時保存decode／frame preprocessing／vision encoder／language prefill／trunk decode／所有readout與counterfactual prefills／完整online總時間／peak memory。分別給cached-media online與含frame解碼端到端邊界；model load、下載另列。不能拿不同cohort的品質與時間組成逐題保證。
- FLOPs不是天然精確通用單位。下一session先對實際vision encoder、投影、LLM prefill與逐步KV解碼建可重算估計，記input shape、visual tokens、prefix長度、probe suffix及重複prefill；乘加按2FLOPs，清楚列不支援算子／fused kernels／missing terms。Profiler驗證小型case，不能把工具沒算到的算子當0。不因FLOPs較低直接宣稱實測較快。
- 先做最小成本表，再畫品質－總估計FLOPs／實測時間曲線。後續只有兩個已測運算點成本相近才能稱iso-compute；不在prefill未入帳時稱iso-FLOP。
- 建議首個落實session **最多24個累積GPU小時，含失敗與smoke**；每階段先以smoke外推上限，若超過上限則不launch後續階段。這是本輪提出的有限預算，非實測一兩天即可完成的承諾。使用GPU前重新讀live policy、recorded PID與資源，不把本頁卡號當授權。

## 下一session交付與分工

| owner角色 | 互斥檔案範圍 | 本輪之後的第一項交付 |
|---|---|---|
| 主協調 | 新protocol／manifest／階段ledger、STATUS與EXPERIMENT_LOG | 完成實際split／hash／成功條件凍結，核對資源後才允許bounded launch |
| 介入adapter agent | 新 `scripts/review5_interventions.py` 及對應有意義的契約測試 | sham、完整重prefill、gold白名單、A–J與prefix重播preflight；本頁檔名尚不存在 |
| 正對照 agent | 新 `scripts/review5_positive_control.py`、asset readiness紀錄 | 模型／媒體／字幕／query image／授權接口檢查，再建立96來源校準；不得因分數換資料 |
| 審核／計帳 agent | 新 `scripts/audit_review5.py`、power／cost ledger | 獨立審核split／raw／完整組，核對全部prefill與控制成本；不和worker改同一檔 |

上述新腳本是**預定名稱，尚未實作**，不能複製這些檔名就稱可執行。先建立並測試 `--preflight`／`--dry-run`，再在日誌貼真實命令。phase狀態只能從planned→implemented→CPU-validated→frozen→running→complete→audited逐項晉級；現在只有planning完成。

可以直接貼給新session的指令：

> 先依AGENTS讀HANDOFF、review3 WORK_STATE和live status，再讀docs/RESEARCH_PLAN.md、configs/review5_plan.json及docs/planning三份核對。只實作階段0與有界1A／1B；通過閘門後才執行階段2，累積GPU≤24h。原3468 requests、原夜間四組與SoT都已完成，不重跑。保留frozen core，使用review5隔離adapter及明示amendment；不改原主分數、不把舊132當test、不使用不完整text-only配對。每個agent有互斥檔案所有權，每階段開始／結束同步STATUS和EXPERIMENT_LOG，負結果或未定都保留。完整新audit前不改paper或宣稱主會貢獻。

## 論文寫作邊界

尚未有新證據前，主文仍是既有實證結果，不把本計畫寫成已完成方法。若確認成功，主文圍繞一個機制結論、成對介入圖、四strata／跨模型主要圖表和完整成本；provenance、source hashes及大量逐項audit移附錄／repo。若失敗，保留可識別的窄範圍負結果，停止反覆調門檻，完成誠實課程／workshop稿，不虛構正面方法或普遍結論。
