"""Concise Traditional Chinese research status, regenerated with the evidence report."""
import json

from common import ROOT, atomic_json

OUT = ROOT / "results/round2"


def read(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else {}


def write_status():
    summary = read("summary.json")
    lines = ["影片 adaptive thinking 專題：目前研究狀態", "",
             "完整跨資料集／EVAThink結果與研究決策請先讀：results/project_findings_zh.md。以下保留原round2的300來源研究。", "",
             "評估：180 個新 MMVU 原始來源 + 120 個新 TempCompass 原始來源，每個來源一題。",
             "66 題開發集來自 40 個原始來源。門檻與原始部署選擇已凍結，不用測試結果重調。", "",
             "可用的主要成果："]
    native = read("native_adaptivity_analysis.json")
    if native:
        methods = {r["policy"]["name"]:r for r in native["table"]}
        margin, full, fixed = methods["none_margin_0.75"], methods["full"], methods["fixed128"]
        lines += [f"原生 Video-R1：margin 規則 {100*margin['accuracy']:.2f}% vs full {100*full['accuracy']:.2f}%；輸出含探針 {margin['mean_decode_tokens']:.1f} vs {full['mean_decode_tokens']:.1f} tokens。",
                  f"新增錯誤 {margin['harms_vs_full']}、修正 {margin['gains_vs_full']}；固定 128 約 {fixed['mean_decode_tokens']:.1f} tokens，新增錯誤 {fixed['harms_vs_full']}、修正 {fixed['gains_vs_full']}。",
                  "margin 的準確率增加未達統計顯著（exact p=0.125）；主要收益是效率與保留完整推理本來會答對的題目。"]
    claims = read("poster_claims.json").get("table", [])
    if claims:
        method = next(r for r in claims if r["method"] == "prefix_hybrid64")
        baseline = next(r for r in claims if r["method"] == "auto")
        reduction = 1-method["known_question_clean_mean_seconds"]/baseline["known_question_clean_mean_seconds"]
        lines += [f"相同 prefix_hybrid64 策略在 300 個新來源上準確率 {100*method['prospective_accuracy']:.2f}%，與完整推理相同，觀察到的新增錯誤為 0。",
                  f"另一批 96 題舊確認題、各重複兩次的乾淨同卡計時：{method['known_question_clean_mean_seconds']:.3f}s vs Auto {baseline['known_question_clean_mean_seconds']:.3f}s，平均減少 {100*reduction:.1f}%。",
                  "準確率與計時使用不同題目集合；此速度屬於 gate=0.97 的 prefix_hybrid64，不能直接借給 gate=0.99 的 joint 策略。"]
    lines += ["", "新來源上的固定視覺預算（開發集凍結的各 profile 策略）："]
    latency=read("paired_latency_analysis.json").get("native", {})
    if latency.get("matched_clean_n"):
        item=next(r for r in latency["table"] if r["policy"]=="none_margin_0.75")
        lo,hi=item["paired_reduction_bootstrap_95ci"]
        lines += [f"實際在線推論：{latency['matched_clean_n']} 個相同來源、相同卡且所有條件均觀察乾淨的配對；margin 平均 {item['mean_seconds']:.3f}s，平均時間減少 {100*item['relative_mean_latency_reduction_vs_reference']:.1f}%（分資料集 bootstrap 95% CI {100*lo:.1f}–{100*hi:.1f}%）。",
                  "此計時子集為24 MMVU+11 TempCompass；margin生成長度比主300題短，不能稱作與fixed128等token的時間比較。"]
    mechanism = read("mechanism_analysis.json")
    for row in mechanism.get("frame_and_backbone_comparisons", []):
        if row["stage"] == "holdout" and row["dataset"] == "pooled" and row["complete"] and row["comparison"] == "selected_vs_full32":
            lines.append(f"{row['profile']}: {100*row['candidate_accuracy']:.2f}%，相對 32 幀 full {100*row['accuracy_delta']:+.2f}pp；新增錯誤 {row['harms']}、修正 {row['gains']}。")
    routing = read("initial_routing_summary.json")
    table = routing.get("holdouts", {}).get("pooled", [])
    if table:
        initial = next(r for r in table if r["family"] == "initial_confidence")
        full = next(r for r in table if r["family"] == "always32_joint")
        saving = 1-initial["mean_video_tokens_across_actual_views"]/full["mean_video_tokens_across_actual_views"]
        lines += ["", f"初答信心路由：{100*initial['candidate_accuracy']:.2f}% vs 32 幀 {100*full['candidate_accuracy']:.2f}%，視覺輸入 token 平均減少 {100*saving:.1f}%。",
                  "這是後續探索結果；樣本無法認證母體損失小於 1pp。固定16幀在已測品質／輸入預算上更好，動態視覺路由不再作為主線；配對乾淨計時也未建立路由的速度優勢。"]
    deferred = read("deferred_policy_summary.json")
    if deferred:
        row = deferred["datasets"]["pooled"]
        lines += ["", f"延後初答的實際停止策略：全部 {row['n']} 題實際執行，準確率 {100*row['candidate_accuracy']:.2f}%，基線 joint {100*row['reference_accuracy']:.2f}%；新增錯誤 {row['harms']}、修正 {row['gains']}，平均輸出含探針 {row['mean_decode_tokens']:.2f} tokens。",
                  "完整延後推理縮為固定來源前綴的機制子集；方法本身仍完整評估 300 題，開發集凍結的 margin 門檻沒有重調。"]
    components = read("probability_components_analysis.json")
    for name, profile in components.get("profiles", {}).items():
        if profile["n"] != 300:
            continue
        wrong = profile["strata"].get("initial_wrong", {})
        if wrong:
            cond = wrong["conditions"]
            lines += ["", f"機制控制 {name}：在初答錯誤的 {wrong['n']} 題，原候選的條件機率平均由 {cond['initial']['mean_probability_of_initial_candidate']:.3f} 升至自答歷史後的 {cond['same_candidate']['mean_probability_of_initial_candidate']:.3f}。",
                      "同候選與 runner-up 控制只改一個初答字母，影片和題目相同，沒有生成任何思考。此結果顯示信心依賴候選歷史，不能把 token 機率直接當作正確率。"]
            mismatches = profile.get("initial_short_branch_vs_original_sequential_readout_mismatches", [])
            if mismatches:
                lines.append(f"此短分支初答與原始逐 token 解碼有 {len(mismatches)}/300 不同；機制分組使用短分支自身的初答，另列數值敏感性。")
    lines += ["", "已關閉／停止加碼的分支：",
              "候選比較探針：沒有建立額外準確率收益。",
              "第二視角補看：沒有達成比固定 32 幀更好的品質／成本組合。",
              "空白／換行格式探針：開發集有效答案率與機率尺度沒有同時改善。",
              "候選歷史 guard：比單純初答信心更貴，沒有額外降低開發集錯誤。",
              "固定標記 prefill：保留工程消融；300 題答案相同，但思考文字／停止路徑不完全相同，計時沒有乾淨樣本。", "",
              "自動任務狀態："]
    for name in ["supervisor_status", "timing_status", "view_pipeline_status", "anchor_status", "anchor_deferred_status", "spatiotemporal_budget_status", "initial_routing_status", "probability_components_status", "clean_recheck_status"]:
        value = read(name + ".json")
        count = value.get("completed", value.get("completed_stage_records"))
        lines.append(f"{name}: {value.get('stage','尚未開始')}" + (f"，已完成 {count}" if count is not None else ""))
    lines += ["", "圖表：poster_panels.pdf；詳細表格與限制：research_report.txt。",
              "大型模型、影片、frame cache、環境及日誌均在 /tmp/tekai324_deer。",
              "目標是完成可辯護的結果與實際測量，沒有宣稱全域最高效率或普遍零風險。"]
    (OUT / "status_zh.txt").write_text("\n".join(lines) + "\n")
    atomic_json(OUT / "branch_decisions.json", {
        "candidate_comparison": "closed: no established incremental accuracy benefit",
        "second_visual_view": "closed for deployment: fails the intended quality/cost target; retain measured ablation",
        "probe_whitespace": "closed after development pilot",
        "candidate_history_guard": "closed after development pilot: no gain over confidence-only control",
        "structural_prefix_prefill": "completed engineering ablation; no clean speed claim",
        "initial_confidence_visual_routing": "closed as main method: fixed 16-frame control dominates measured quality/input budget; route speed improvement not established",
        "native_stopping_scores": "complete fixed development choices and both datasets; no retuning",
        "spatiotemporal_token_allocation": "complete; 21 actually token-matched sources are insufficient for an equal-budget superiority claim; no further sweep",
        "candidate_history_mechanism": "complete canonical/rival full300; full deferral scope140 and online deferred policy300; close optimization",
        "probability_components": "controlled descriptive analysis; no new threshold fitting",
        "cross_dataset_model_transfer": "Complete core extension: 480 held-out sources across three datasets; Qwen base and VideoAuto/Video-R1, no target retuning. Native Video-MME has two introduced harms, retained.",
        "released_adaptive_RL_baseline": "EVAThink native Qwen3-VL-8B evaluated on same480 sources; separate architecture/prompt/token accounting, see results/evathink/summary.json",
        "publication_claims": "Use the same policy definition for accuracy and speed claims, and state different cohort sizes explicitly."})
