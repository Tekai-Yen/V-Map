"""Fixed qualitative case selection for resolution gains and harms; no new fitting."""
import json
from collections import Counter
from pathlib import Path

from common import ROOT, atomic_json, read_jsonl
from round2_policy import replay_dense

OUT = ROOT / "results/round2"


def main():
    c = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    frozen = json.loads((OUT / "frozen_joint_selection.json").read_text())["selection"]
    rows = manifest["mmvu_holdout"] + manifest["tempcompass_holdout"]
    refs = {name: {r["id"]: r for r in read_jsonl(OUT / f"{name}__holdout.jsonl")} for name in ["auto_f32", "auto_f32_highres"]}
    if any(len(v) != 300 for v in refs.values()):
        return
    gains, harms = [], []
    categories = {}
    for row in rows:
        a = replay_dense(refs["auto_f32"][row["id"]], frozen["auto_f32"]["policy"])
        b = replay_dense(refs["auto_f32_highres"][row["id"]], frozen["auto_f32_highres"]["policy"])
        ac, bc = a["answer"] == row["answer"], b["answer"] == row["answer"]
        key = (row["dataset"], row["subject"])
        counts = categories.setdefault(key, Counter())
        counts["n"] += 1
        counts["gain"] += bc and not ac
        counts["harm"] += ac and not bc
        if ac != bc:
            (gains if bc else harms).append({**row, "low_resolution_answer": a["answer"], "high_resolution_answer": b["answer"]})
    selected = gains[:3] + harms[:3]
    import av
    for row in selected:
        with av.open(row["video_path"]) as video:
            codec = video.streams.video[0].codec_context
            row["native_source_shape"] = [codec.height, codec.width]
        for name in refs:
            row[f"{name}_processed_shape"] = refs[name][row["id"]]["frame_shape"][1:3]
    atomic_json(OUT / "resolution_case_study.json", {"selection_rule": "First three gains and first three harms in the frozen prospective manifest order, using each profile's development-frozen controller.",
                "not_for_policy_selection": True, "gain_n": len(gains), "harm_n": len(harms),
                "interpretation": "Larger processed grids can include upsampling. They do not necessarily add source image information. Examples do not establish OCR or causal visual grounding.",
                "by_dataset_subject": [{"dataset": d, "subject": s, **dict(v)} for (d,s),v in categories.items()], "selected_cases": selected})
    from round2_worker import runtime_config
    from run_round1 import get_frames
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    profiles = {p["name"]: p for p in c["profiles"]}
    fig, axes = plt.subplots(len(selected), 2, figsize=(12, 3*len(selected)), squeeze=False)
    for i, row in enumerate(selected):
        for j, name in enumerate(["auto_f32", "auto_f32_highres"]):
            frames, _, _ = get_frames(row, runtime_config(c, profiles[name]))
            image = frames[len(frames)//2]
            axes[i,j].imshow(image)
            axes[i,j].axis("off")
            axes[i,j].set_title(f"{row['id']} | {row['subject']} | {'low' if j == 0 else 'high'} resolution\n{'gain' if i < min(3,len(gains)) else 'harm'} | same center timestamp", fontsize=9)
    fig.suptitle("Resolution intervention: same 32 timestamps, different spatial budgets\nQualitative illustrations selected by a fixed descriptive rule; not proof of model grounding")
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(OUT / "resolution_case_study.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
