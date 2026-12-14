# 統計設計補充：2026-12-15

本文件是下一輪的規劃補充；沒有新模型推論、沒有凍結新政策，也沒有新增確認結果。公開內容只使用聚合數字。已完成佇列不重跑；新的機制診斷應另立協定。

## 已有證據能支持什麼

`results/review4/headroom/FINDINGS.zh.md` 的660題比較為：Fixed32正確468、full正確466，rescue32、ruin34。因此兩者都正確434、都錯160，correctness discordance為66/660=.10。這些資料都已看過，屬回溯探索。

`SIGNAL_FINDINGS.zh.md` 的t32 margin對目前錯誤AUROC=.748；rescue-vs-all=.852；**只在66個rescue/ruin事件內**AUROC=.504，source-bootstrap CI [.368,.633]。它不能證明信心完全沒有資訊，更不能證明新grounding訊號會有資訊。資料集內的rescue-vs-ruin AUC差異很大：MMVU .891、TempCompass .420、Video-MME .259、NExTQA .533；每組只有11–24事件。Pooled .504可能混合異質性；不得先看每組結果再翻轉訊號方向、挑模型／dataset並稱確認成功。

66題是依gold和未來full結果篩選的條件樣本。可用它debug／探索機制，但不能估計一般影片QA人口的效應、在線可用的router淨收益或新的前瞻AUROC。穩定正確／穩定錯誤兩類必須保留為對照；只比較rescue和ruin，可能把「t32答對與否」或資料集差異誤當成視覺漂移。

## 先分開三個問題

1. **回溯關聯：** continuation後的attention或grounding統計是否與rescue/ruin相關？使用未來完整推理特徵可以回答這個問題，不能作為t32部署訊號。
2. **機制影響：** 在預定checkpoint對視覺證據施加有效且有對照的介入，是否系統性改變答案分布？應在所有預選來源上比較paired treatment/control，不能只選最終被毀的題來證明普遍因果效應。打亂／換影片可能改變題目的真值；此時原gold agreement不是新影片條件下的accuracy。
3. **可部署價值：** 只使用決策當時可見資訊的訊號，能否在新來源改善品質／計算成本？即使第1項AUROC高也不推出第3項成立；需要先凍結訊號、時間窗、方向及決策，再單獨測試。

Attention比例本身不是faithfulness或因果歸因；下降也可能來自文字context變長的分母效應。候選訊號的層、頭、時間窗、正規化和方向都屬研究者自由度。先在舊資料探索並選定至多一個primary score；新確認集不重新選這些設定。透過重新prefill保留固定thought-prefix的視覺替換，最多是「給定該文字前綴的視覺敏感度」；不可直接宣稱測量自然生成的全部推理忠實度。

## 66題先導門檻需要修正

32個正類、34個負類時，簡單獨立樣本AUC方差近似給AUC=.70的95% CI約[.573,.827]；即使真實效果值得研究，也不容易達成「下界>.60」。這是規劃用近似，不取代實際source bootstrap，也沒有處理資料集混合或特徵選擇。

- `LCB > .60`可作為預先設定的強進展標準，不能把`LCB <= .60`解讀為已否定機制。
- `UCB < .60`才有條件排除事先定義的「至少.60」排序效果；仍只適用該population與有效量測。
- CI同時包含無效與有用區間是 **inconclusive**。可因成本關閉分支，但記錄為「未獲足夠證據／預算停止」，不是「visual drift不存在」。
- 舊66題上的門檻只能用於資源分配，不作確認性p-value。新測試的primary應同時報score AUC及**相對同題confidence的AUC差**，以source paired bootstrap計算CI；不能拿兩個不同樣本的CI相交與否代替差異檢定。
- 若只在某一已看過的dataset有訊號，先記為exploratory interaction；跨dataset確認不得只報pooled AUC。

## 配對3pp差異不是固定需要1000題

每個獨立來源令`D = correctness_A − correctness_B ∈ {-1,0,1}`，效果`δ = E[D]`，discordance `q=P(D≠0)`，則`Var(D)=q−δ²`。雙側α=.05、80% power、目標δ=.03的McNemar正常近似：

```text
n ≈ ceil((z_.975 * sqrt(q) + z_.80 * sqrt(q − .03²))² / .03²)
```

| 假設discordance q | 約需獨立配對來源n |
|---:|---:|
| .10 | 870 |
| .20 | 1742 |
| .30 | 2614 |
| .50 | 4359 |

這是單一主要比較的規劃近似，非樣本量承諾；小樣本exact power、群聚、缺失、多重比較和pilot估計誤差需另處理。660題的q=.10只能用作其中一種情境，不可套到新模型／benchmark／介入。若一個影片有多題或多個option orders，不能把它們當獨立來源；所有條件／重複同時以video/source cluster bootstrap，MVP成對任務需保留pair cluster。設計效應會增加需求。增加模型數不能取代每個條件的有效樣本數。

若要主張非劣／等效，先選有科學理由的容忍δ_NI（例如3pp只是候選，尚未由本輪定案），再設計單側CI／TOST與power；`p>.05`或「一樣正確數」不支持等效。不要在結果出來後把superiority失敗改成非劣成功。

最短可重算數字的CPU程式：

```python
from math import ceil, sqrt
from statistics import NormalDist
z1, z2 = NormalDist().inv_cdf(.975), NormalDist().inv_cdf(.8)
for q in (.10, .20, .30, .50):
    print(q, ceil((z1*sqrt(q)+z2*sqrt(q-.03**2))**2/.03**2))
```

## 下一session可採的有界設計

**A：探索與量測有效性。** 舊66個discordant來源作機制debug，同時加入按dataset／既有split事前固定抽取的both-correct／both-wrong對照；不要把此集合改稱held-out。先做少量可逆正／負控制，證明視覺輸入／cached state確實改變、sham重現原答案、介入不洩漏gold。量測不通過就停技術路線，不能將零效應當科學負結果。

**B：小型、來源盲選的新pilot。** 新來源在看新模型結果前選定；報全體來源上的primary paired介入效應及所有四個correctness strata。此階段旨在量測效應方向、有效變異與處理成本，不能要求同時有主會級3pp accuracy power。若只收200來源且q≈.10，預期僅約20個discordant事件，無法可靠確認AUC=.70。應使用所有來源的預定連續敏感度作機制primary，不把少量條件事件硬做router成功檢定。

**C：新的確認集合。** 只有量測有效、pilot有足夠機制訊號且至少一個事先選定模型／benchmark顯示reasoning正對照時，才投入大樣本。以pilot的保守q／cluster variance決定固定N；凍結checkpoint、feature、方向、intervention、主要比較、樣本量與失敗處置。效應大小與AUC不再於確認集選擇。固定N或事先有效的sequential方法二選一；不每多跑幾題就用普通95% CI反覆判斷是否停止。

如果主要確認標的是rescue/ruin AUC，樣本量由**正負事件數**決定，而非總影片數。目標約100個正事件＋100個負事件只是可用的規劃情境，依q=.10可能要約2000個新來源；不能把舊66題加新20題湊成「新86題確認」。是否值得此成本應在pilot後再決定，現在不預先排大型grid。

## 結果發表與停止規則

先登錄一個主要機制對比；其次才是attention關聯、時間軸歸因、跨模型interaction、router品質等secondary，避免一輪試數十特徵只報最好的AUROC。重要secondary可用Holm或另外確認集；探索結果清楚標記即可，不必為所有描述表硬套顯著性。

連續量測的CI重抽樣單位是source，跨條件保留paired structure；相同影片的所有題、budgets、heads、layers與runs隨同抽取。每個模型×benchmark分開報效應和CI，pooled摘要附來源權重；小數量模型不是隨機抽樣的模型母體，不能把「至少三個」當成普遍化保證。

決策應分四類：technical-invalid（修實作，不下科學結論）、promising（符合預設進展條件）、inconclusive（訊號未定且達預算上限）、negative-with-scope（量測有效且能排除預設最小有用效應）。所有情況都保留raw、凍結工件和日誌。注意力AUC沒有提升不會自動否定介入效應；反之預測力提升也不等於因果機制成立。
