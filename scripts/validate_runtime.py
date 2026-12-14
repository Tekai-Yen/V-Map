"""Real-model checks for generation parity and online-versus-replay decisions."""
import json
import torch

from common import ROOT, atomic_json, config, permute, read_jsonl, replay
from run_round1 import Runner


def main():
    cfg = config()
    records = [r for f in (ROOT / "results").glob("round1_worker*.jsonl") for r in read_jsonl(f)
               if r["split"] == "development"]
    eligible = [r for r in records if r["checkpoints"] and r["full_tokens"] < 256]
    source = max(eligible, key=lambda r: len(r["checkpoints"]))
    manifest = json.loads((ROOT / "configs/round1_manifest.json").read_text())
    row = next(r for r in manifest["rows"] if r["id"] == source["id"])
    row = permute(row, source["shift"])
    runner = Runner(cfg)
    inputs, _ = runner.prepare_inputs(row)
    with torch.inference_mode():
        reference = runner.model.generate(**inputs, do_sample=False,
                                         repetition_penalty=1.0, use_cache=True,
                                         max_new_tokens=cfg["max_new_tokens"])
    reference_ids = reference[0, inputs.input_ids.shape[1]:].tolist()
    manual = runner.run(row, collect_probes=False)
    if reference_ids != manual["token_ids"]:
        atomic_json(ROOT / "results/generation_parity_failure.json", {"hf_generate": reference_ids,
                    "manual": manual["token_ids"]})
        raise AssertionError("Manual cached decoder differs from HF generate")
    checks = []
    for policy in ["auto", "deer", "repeat", "rival", "hybrid_rival"]:
        actual = runner.run(row, online_policy=policy, threshold=.95)
        expected = replay(source, policy, .95, cfg["initial_threshold"])
        ok = actual["final_answer"] == expected["answer"] and actual["online_decode_tokens_including_probes"] == expected["tokens"]
        checks.append({"policy": policy, "answer_matches": actual["final_answer"] == expected["answer"],
                       "tokens_match": actual["online_decode_tokens_including_probes"] == expected["tokens"],
                       "online_tokens": actual["online_decode_tokens_including_probes"],
                       "replay_tokens": expected["tokens"], "passed": ok})
        if not ok:
            atomic_json(ROOT / "results/online_parity_failure.json", {"actual": actual, "expected": expected})
            raise AssertionError(f"Online/replay disagreement: {policy}")
    atomic_json(ROOT / "results/runtime_verified.json", {
        "id": row["id"], "shift": row["shift"], "reference_tokens": len(reference_ids),
        "hf_generate_matches_manual_decoder": True, "checks": checks,
    })
    print("RUNTIME_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
