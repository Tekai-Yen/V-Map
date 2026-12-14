# 文獻與可行性核對：2026-12-15

範圍：下一階段規劃，未執行 GPU／新模型實驗。來源於本日查閱的官方論文、作者專案頁及模型／資料卡；不把網頁可讀等同本機完整資產 ready。以下不是完整系統性文獻回顧，也不保證指定差異尚無其他工作。

## 建議方向的重疊比原評語描述更大

| 已有工作 | 本日核實內容 | 對我們的界線 |
|---|---|---|
| [More Thinking, Less Seeing?](https://proceedings.neurips.cc/paper_files/paper/2025/hash/777db387a5ccb131ba8c7cd155166b85-Abstract-Conference.html)，NeurIPS 2025 | 研究長推理、視覺 attention 降低、hallucination，提出 RH-AUC／RH-Bench | 單做 attention 隨長度下降，不是新機制發現。 |
| [TVC](https://aclanthology.org/2025.acl-long.257/)，ACL 2025 | 已在中途截斷推理、移除圖片後重新完成；方法在關鍵推理階段加入視覺條件及 pruning | 「中途拿掉影像」或「重新放入視覺」本身也已有直接先例，不只借用一個名稱。 |
| [When Thinking Drifts](https://arxiv.org/html/2510.06077v1)，arXiv 2025-10-07 | 已在影片 CoT 研究正確直覺被覆蓋、過時時間線索及語言先驗，稱 visual thinking drift，提出 Visual Evidence Reward／Video-VER | 不能宣稱首次把 drift 從圖片搬到影片；影片 CoT 造成錯誤與證據獎勵都已有人做。其 Bayesian 敘事不代表我們的 attention slope 有因果識別。 |
| [Video-R2](https://arxiv.org/html/2511.23478v1)，arXiv 2025-11-28 | 跨11個 benchmark 研究 Think–Answer Consistency（TAC）、Video Attention Score（VAS），以時間對齊訓練改善；亦呈現 transformer video-attention 圖 | 注意 **VAS 是 LLM judge 評估推理文字「聲稱」依據視覺的程度，不是實際 attention 或 causal reliance**。可把 claimed grounding、attention、輸入介入效應分開比較，不能把 TAC/VAS 重命名。 |
| [CaST-Bench](https://arxiv.org/abs/2605.23216)，2026；[V-STORM](https://arxiv.org/abs/2611.09511)，2026 | 已有影片時空證據鏈、Evidence–Answer Faithfulness 與逐步 grounded CoT 的評測／資料方向 | 「逐幀／時間歸因＋faithfulness benchmark」亦不能籠統主張首創；後續需讀其完整指標／干預定義再凍結新協定。 |
| [Lanham et al.](https://arxiv.org/abs/2307.13702)，2023；[BonaFide](https://arxiv.org/abs/2605.25052)，2026 | 前者研究 early answering、錯誤插入等 CoT 介入；後者用可得 ground truth 的任務指出許多 faithfulness proxies 的侷限 | 答案不變不是裝飾性 CoT 的充分證明；答案改變也不是忠實度的充分證明。新實驗應稱量測 evidence dependence／prefix intervention effect，除非另有可驗證的 faithful ground truth。 |

因此較值得驗證的狹窄問題是：**固定同一段已生成 thought prefix 後，對特定時間證據的受控改變能否預測後續 rescue／ruin，而且比信心、文字聲稱 grounding 與原始 attention 更有資訊？** 這是尚待檢驗的差異化定位，不是已確立的 novelty。目標先做可否證的測量研究，不能先承諾一定長出成功 router。

## 為何不直接收66題 attention 就下結論

Attention ratio 隨 prefix 變長，可能只是可注意的文字 key 變多造成的分母效應；應同時記每個 key 的平均、video／固定 question tokens 的相對量與隨機／非關鍵時間窗控制。Video token 已和文字融合，注意力低不代表沒有視覺資訊；先前 KV 遮罩失敗也不能證明模型不看影片。

有意義的介入至少分開：(a) 從像素重新 prefill，在原影片／受控替換影片下 teacher-force 同一 thought prefix，量答案分布與續推理的改變；(b) 整段重生成，檢查自然生成下是否也有一致效應。不可換了影片卻保留原 fused text KV，再聲稱移除了全部影片資訊。(a) 是固定 prefix 的條件效果，可能有不自然的影片／文字不一致；(b) 同時改變 prefix，回答的是另一個問題。兩者不是同一 estimand。

優先用有合法成對影片／已知答案改變的時間反事實作 intervention validity 的正對照；對任意 shuffle／刪幀後的舊 gold，只能報原標籤一致率，不能當成新影片 accuracy 或 grounding correctness。若人工標關鍵區段，標註者不能看 rescue／ruin 標籤；標註只用於診斷與評估，不可作部署時的免費 oracle。

## 正對照與資產順序

1. **第一候選第二模型：Video-R2。** [官方 GitHub](https://github.com/mbzuai-oryx/Video-R2) 已列 code、最終模型及 SFT checkpoint；[官方模型卡](https://huggingface.co/MBZUAI/Video-R2) 宣告 Apache-2.0、Qwen2.5-VL 7B base（HF 以參數數量標約8B）。是合理的本機同架構候選，非本次已下載、可直接推論或已證明我們設定有 reasoning gain。下一 session 需 pin revision、資產／processor 相容性及小型 greedy full/direct 合約測試。
2. **第一候選新 benchmark：VideoMathQA。** [官方專案](https://mbzuai-oryx.github.io/VideoMathQA/) 提供420題 MCQ及CoT／direct表；[官方資料卡](https://huggingface.co/datasets/MBZUAI/VideoMathQA) 標 Apache-2.0、mcq/test 420 rows。影片完整性、字幕／音訊需求及 access 要本機檢查；不能把專家 steps 放模型輸入。
3. **VideoMathQA 的「+10pp」有條件。** 官方表中 Video-R1：visual-only CoT23.8 vs direct21.4（+2.4pp）；有 subtitles 為27.6 vs17.4（+10.2pp）。這不是保證我們32frames、無音訊／字幕條件有10pp gain。若用字幕，兩種解碼都給相同字幕並另列 modality，不能把增加文字證據的增益算作推理增益。
4. **Video-MMMU 作條件式後續。** [官方 repo](https://github.com/EvolvingLMMs-Lab/VideoMMMU) 為300 videos／900QA、每影片3個認知層級；adaptation 可能需要題目附圖（官方在影片末幀加入或 interleave）。它的 Δknowledge 比較 with-video vs question-only，不是 CoT vs direct。既有本地 access／附圖阻塞不可因網頁可讀就改稱解決；本輪未測 authenticated 資產下載。
5. **模型數量採 gate，別先大掃描。** 先 Video-R1＋可行的第二模型和兩個來源範圍驗證測量；之後再用不同架構（例如既有 EVAThink checkpoint）的確認，才支撐較廣推廣。三個 checkpoint 是 scope 選擇，非自動帶來因果識別或 main-conference 充分條件。Video-R1＋Video-R2 共用架構，仍須明示。

## 效率方法的公平比較界線

[EVAThink](https://arxiv.org/abs/2611.13907)、[AdaThinkV](https://arxiv.org/abs/2608.01980) 和 [Video-FLAIR](https://arxiv.org/abs/2608.26495) 透過訓練／RL 學習模式偏好或生成策略，不是可不改動地套上任何同一 checkpoint 的 plugin。公平比較應有兩層：每個釋出 checkpoint 內的 direct／Fixed32／full／新 intervention，與各作者釋出模型的原生方法（另列架構、訓練、視覺與輸出預算）。把它們改成免訓練 proxy，必須明稱 adapter ablation，不可當原方法精確復現。

若下一步是機制測量，先不為湊數重訓以上方法。先確認一組同權重 direct→full 有可重現的正推理收益，再做 frozen-prefix 介入；若測量本身失敗，不展開新的 routing threshold／learner。Iso-compute 細掃描留為後續：任何 speed claim 都須算輸入 prefill、額外介入與 probes，並以完整端到端配對時間或明定運算模型比較。
