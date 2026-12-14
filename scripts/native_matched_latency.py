"""Matched actual runtime for native confidence scores and a similar fixed budget."""
import json
import time

from common import ROOT, atomic_json, read_jsonl
from round2_runtime import DenseRunner
from round2_worker import runtime_config
from round2_timing import execute_block, summarize

OUT = ROOT / "results/round2"


def main():
    c = json.loads((ROOT / "configs/round2.json").read_text())
    manifest = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    conservative = json.loads((OUT / "frozen_safe_selection.json").read_text())["selection"]["videor1_f32"]["policy"]
    cfg = runtime_config(c, next(p for p in c["profiles"] if p["name"] == "videor1_f32"))
    runner = DenseRunner(cfg)
    rows = manifest["mmvu_holdout"][:24] + manifest["tempcompass_holdout"][:24]
    refs = {r["id"]: r for r in read_jsonl(OUT / "videor1_f32__holdout.jsonl")}
    policies = [{"name": "full", "gate": "none", "mode": "full"},
                {"name": "fixed128", "gate": "none", "mode": "fixed", "budget": 128}, conservative,
                {"name": "deer64_raw095", "gate": "none", "mode": "confidence", "threshold": .95, "allowed_checkpoints": [64,128,256,512]},
                {"name": "deer64_normalized095", "gate": "none", "mode": "confidence", "threshold": .95, "score": "normalized", "allowed_checkpoints": [64,128,256,512]},
                {"name": "deer_dense_normalized095", "gate": "none", "mode": "confidence", "threshold": .95, "score": "normalized"}]
    execute_block(runner, "videor1_f32", rows, policies, "native_matched", repeats=1, references=refs)
    summarize()
    atomic_json(OUT / "native_matched_status.json", {"stage": "complete", "updated_at": time.time()})
    from round2_report import build
    build()


if __name__ == "__main__":
    main()
