"""Check real-model equivalence and online compute accounting before optimization runs."""
import json

from common import ROOT, atomic_json, permute, read_jsonl
from round2_policy import replay_dense
from round2_runtime import DenseRunner
from round2_worker import runtime_config


def main():
    out = ROOT / "results/round2"
    c = json.loads((ROOT / "configs/round2.json").read_text())
    m = json.loads((ROOT / "configs/round2_manifest.json").read_text())
    cfg = runtime_config(c, next(p for p in c["profiles"] if p["name"] == "auto_f32"))
    runner = DenseRunner({**cfg, "prefill_answer_prefix": True})
    refs = {r["id"]: r for r in read_jsonl(out / "auto_f32__development.jsonl")}
    policy = json.loads((out / "frozen_joint_selection.json").read_text())["selection"]["auto_f32"]["policy"]
    rows = m["development"][:2]
    deferred = next((r for r in m["development"] if replay_dense(refs[r["id"]], policy)["stage"] != "initial"), None)
    if deferred and deferred not in rows:
        rows.append(deferred)
    checks = []
    for row in rows:
        forced = runner.collect(permute(row, 0), collect_probes=False)
        original = refs[row["id"]]
        online = runner.collect(permute(row, 0), policy=policy)
        expected = replay_dense(original, policy)
        result = {"id": row["id"], "forced_prefix_tokens": forced["forced_prefix_tokens"],
                  "full_tokens_equal": forced["token_ids"] == original["token_ids"],
                  "full_answer_equal": forced["final_answer"] == original["final_answer"],
                  "online_answer_equal": online["final_answer"] == expected["answer"],
                  "online_compute_accounting_equal": online["online_decode_tokens_including_probes"] == expected["tokens"] - online["forced_prefix_tokens"],
                  "online_exit_stage": online["exit_stage"]}
        checks.append(result)
        print(json.dumps(result), flush=True)
        atomic_json(out / "smoke_prefix_verified.json", {"checks": checks,
                    "full_text_equivalence": all(r["full_tokens_equal"] for r in checks),
                    "note": "Full text may differ under parallel prefill floating-point arithmetic; answer and online accounting are checked separately."})
        assert result["full_answer_equal"]
        assert result["online_answer_equal"] and result["online_compute_accounting_equal"]
    atomic_json(out / "smoke_prefix_verified.json", {"checks": checks})


if __name__ == "__main__":
    main()
