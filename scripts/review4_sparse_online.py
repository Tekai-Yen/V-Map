"""Isolated online adapter and late exploratory transfer for frozen sparse8_32.

The frozen DenseRunner.collect implementation is reused unchanged. A scoped,
process-local stop closure sees only the next called readout; no trunk output,
question metadata, gold, future probe, or dataset identity reaches its gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

from common import ROOT, atomic_json
from review4_improved_policy import BASE, CANDIDATES, CONFIG, OUT, BULK, replay, metrics

ONLINE_CONFIG = ROOT / "configs/review4_sparse_online.json"
LOCK = threading.RLock()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    cfg = json.loads(ONLINE_CONFIG.read_text())
    assert cfg["frozen_policy_sha256"] == sha(CONFIG)
    for path, digest in cfg["source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    return cfg


def online_policy():
    cfg = verify()
    return {"name": "sparse8_32", "gate": "none", "mode": "confidence", "score": "margin",
            "threshold": .75, "allowed_checkpoints": cfg["stages"]}


def collect_sparse(runner, row, collect_impl=None):
    """Call an existing review4_runtime.DenseRunner instance sequentially.

    The runner's frozen wants_checkpoint already supports allowed_checkpoints.
    It calls should_stop exactly once for each actually called branch. The
    two-stage closure thus gates t8 and unconditionally accepts valid t32.
    Do not run unrelated collect calls concurrently in the same process.
    """
    import review4_runtime as module
    cfg = verify()
    assert all(t in runner.cfg["checkpoints"] for t in cfg["stages"])
    assert runner.cfg["checkpoints"] == sorted(set(runner.cfg["checkpoints"]))
    called = 0

    def sparse_stop(probe, policy, previous_answer=None):
        nonlocal called
        assert policy["name"] == "sparse8_32"
        called += 1
        assert called <= len(cfg["stages"])
        return bool(probe["valid"] and (called == 2 or probe["margin"] >= .75))

    with LOCK:
        original = module.should_stop
        module.should_stop = sparse_stop
        try:
            result = (collect_impl or runner.collect)(row, policy=online_policy(), collect_probes=True)
        finally:
            module.should_stop = original
    assert result["online_probe_calls"] == called <= 2
    assert [c["thought_tokens"] for c in result["checkpoints"]] == cfg["stages"][:called]
    result["sparse_adapter_sha256"] = sha(__file__)
    result["frozen_sparse_policy_sha256"] = sha(CONFIG)
    return result


def make_runner_class(base_cls=None):
    """Factory for a DenseRunner subclass; custom prepare_inputs is inherited.

    Root may subclass the returned class to override prepare_inputs. Standard
    fixed/full/direct policies run the inherited unchanged collect method.
    """
    import review4_runtime as module
    base_cls = base_cls or module.DenseRunner
    assert base_cls.collect is module.DenseRunner.collect, "Base collect must be the frozen review4 implementation"

    class SparseCompatibleRunner(base_cls):
        def collect(self, row, policy=None, collect_probes=True):
            if policy is not None and policy.get("name") == "sparse8_32":
                return collect_sparse(self, row, collect_impl=super().collect)
            return super().collect(row, policy=policy, collect_probes=collect_probes)

    return SparseCompatibleRunner


def cpu_selfcheck():
    """Fake CPU logits exercise the exact frozen collect loop and trunk trace."""
    import torch
    from types import SimpleNamespace
    import review4_runtime as module
    verify()
    saved_sync = module.sync_time
    module.sync_time = time.perf_counter
    pieces = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 10: "<think>",
              11: "x", 12: "</think>", 13: "<answer>", 14: "</answer>", 15: "<eos>"}
    fixture = {"id": "cpu", "video_id": "cpu", "dataset": "cpu", "subject": "cpu", "split": "cpu",
               "answer": "POISON", "choices": {k: k for k in "ABCDEF"}}

    class CPUTraceRunner(module.DenseRunner):
        def __init__(self, probes, thought_length=40):
            self.cfg = {"answer_format": "answer_tag", "max_new_tokens": 128, "initial_threshold": .97,
                        "checkpoints": [0, 8, 16, 32, 64, 128, 256, 512]}
            self.trace = ([10] + [11] * thought_length + [12, 13, 1, 14, 15]
                          if thought_length is not None else [13, 1, 14, 15])
            self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[i] for i in ids))
            self.label_ids = torch.tensor([0, 1, 2, 3, 4, 5])
            self.eos = {15}
            self.position = self.calls = 0
            self.probes = probes
            self.forward_trace = []
            self.model = lambda **kw: self.output()

        def output(self):
            logits = torch.full((1, 1, 16), -30.)
            logits[0, 0, self.trace[self.position]] = 30.
            return SimpleNamespace(logits=logits, past_key_values=object())

        def prepare_inputs(self, row):
            self.position = self.calls = 0
            self.forward_trace = []
            return {}, {"frames": 32}

        def forward_tokens(self, ids, cache):
            self.forward_trace.extend(ids)
            self.position += 1
            return self.output()

        def branch(self, cache, suffix):
            self.calls += 1
            t = max(0, self.position - 1)
            valid, margin, answer = self.probes.get(t, (False, 0., "F"))
            return {"answer": answer, "valid": valid, "raw_confidence": .9, "margin": margin,
                    "input_tokens": 7, "generated_tokens": 1, "seconds": 0.,
                    "normalized_option_probs": [.9, .02, .02, .02, .02, .02]}

    cases = [("early", {8: (True, .9, "A"), 32: (True, .5, "C")}, 40),
             ("late", {8: (True, .5, "A"), 32: (True, .1, "C")}, 40),
             ("invalid_early", {8: (False, .99, "A"), 32: (True, .1, "C")}, 40),
             ("invalid_both", {8: (False, .99, "A"), 32: (False, .99, "C")}, 40),
             ("natural_finish_before8", {}, 4),
             ("natural_finish_between8and32", {8: (True, .5, "A")}, 12),
             ("margin_equal_threshold", {8: (True, .75, "A"), 32: (True, .1, "C")}, 40),
             ("margin_below_threshold", {8: (True, .749999, "A"), 32: (True, .1, "C")}, 40),
             ("early_low_late_invalid", {8: (True, .1, "A"), 32: (False, .99, "C")}, 40),
             ("early_high_late_invalid", {8: (True, .99, "A"), 32: (False, .99, "C")}, 40),
             ("empty_think_missing_stages", {}, 0),
             ("no_think_missing_stages", {}, None)]
    checks = []
    try:
        original_stop = module.should_stop
        for name, probes, length in cases:
            dense_runner = CPUTraceRunner(probes, length)
            dense = dense_runner.collect(fixture, policy=None, collect_probes=True)
            expected = replay(dense, json.loads(CONFIG.read_text())["selected"])
            runner = CPUTraceRunner(probes, length)
            actual = collect_sparse(runner, fixture)
            assert (actual["final_answer"], actual["online_decode_tokens_including_probes"],
                    actual["online_probe_input_tokens"], actual["online_probe_calls"]) == (
                    expected["answer"], expected["output"], expected["probe_input"], expected["probe_calls"]), (name, actual, expected)
            assert runner.forward_trace == dense_runner.forward_trace[:len(runner.forward_trace)]
            assert actual["token_ids"] == dense["token_ids"][:len(actual["token_ids"])]
            assert module.should_stop is original_stop
            checks.append({"case": name, "probe_calls": actual["online_probe_calls"],
                           "answer": actual["final_answer"], "output": actual["online_decode_tokens_including_probes"],
                           "suffix_input": actual["online_probe_input_tokens"], "exact_trunk_and_replay": True})
        compatible = make_runner_class(CPUTraceRunner)
        subclass_result = compatible({8: (True, .9, "A")}).collect(fixture, policy=online_policy())
        assert subclass_result["online_probe_calls"] == 1
        fixed = compatible({32: (True, .1, "C")}).collect(fixture, policy={"name": "fixed32", "gate": "none", "mode": "fixed", "budget": 32})
        assert fixed["final_answer"] == "C" and fixed["online_probe_calls"] == 1
        for missing in [8, 32]:
            runner = CPUTraceRunner({})
            runner.cfg["checkpoints"].remove(missing)
            try:
                collect_sparse(runner, fixture)
                raise RuntimeError("Missing configured stage must fail before decoding")
            except AssertionError:
                assert runner.position == 0
        failing = CPUTraceRunner({})
        def fail_branch(cache, suffix):
            raise ValueError("synthetic branch failure")
        failing.branch = fail_branch
        try:
            collect_sparse(failing, fixture)
            raise RuntimeError("Failure must propagate")
        except ValueError:
            assert module.should_stop is original_stop
        result = {"passed": True, "gpu_used": False, "actual_latency_measured": False,
                  "unchanged_collect": "review4_runtime.DenseRunner.collect", "cases": checks,
                  "subclass_sparse_and_fixed_compatible": True,
                  "missing_configured_stages_rejected_before_decode": [8, 32],
                  "exception_restores_context": True,
                  "config_sha256": sha(ONLINE_CONFIG), "frozen_policy_sha256": sha(CONFIG)}
        atomic_json(OUT / "online_cpu_audit.json", result)
        print(json.dumps(result))
    finally:
        module.sync_time = saved_sync


def evaluate_holmes():
    from review4_hard_transfer import all_records, verify as verify_holmes
    from round2_policy import replay_dense
    verify()
    cfg, manifest = verify_holmes()
    rows = all_records("native32")
    direct = {r["id"]: r for r in all_records("direct32")}
    assert len(rows) == len(direct) == len(manifest["rows"]) == 140
    assert {r["id"] for r in rows} == set(direct) == {r["id"] for r in manifest["rows"]}
    pred = {p["name"]: [replay(r, p) for r in rows] for p in [BASE] + CANDIDATES}
    pred["full"] = [{"answer": r["final_answer"], "output": r["full_tokens"], "probe_input": 0,
                     "probe_calls": 0, "checkpoint": None} for r in rows]
    pred["direct"] = [{"answer": direct[r["id"]]["final_answer"], "output": direct[r["id"]]["full_tokens"],
                       "probe_input": 0, "probe_calls": 0, "checkpoint": None} for r in rows]
    vmap = [replay_dense(r, {"name": "vmap075", "gate": "none", "mode": "confidence", "score": "margin", "threshold": .75}) for r in rows]
    pred["vmap075"] = [{"answer": p["answer"], "output": p["tokens"], "probe_input": p["probe_input_tokens"],
                        "probe_calls": p["probe_calls"], "checkpoint": p["checkpoint"]} for p in vmap]
    table = []
    for group in ["pooled"] + sorted({r["subject"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if group == "pooled" or r["subject"] == group]
        for name, pp in pred.items():
            chosen = [pp[i] for i in ids]
            table.append({"group": group, "policy": name, **metrics([rows[i] for i in ids], chosen,
                         [pred["fixed32"][i] for i in ids]),
                         "answer_changes_vs_fixed32": sum(pp[i]["answer"] != pred["fixed32"][i]["answer"] for i in ids)})
    paired = []
    selected = pred["sparse8_32"]
    for baseline in ["fixed32", "full", "direct", "vmap075"]:
        paired.append({"reference": baseline, **metrics(rows, selected, pred[baseline]),
                       "answer_changes": sum(a["answer"] != b["answer"] for a, b in zip(selected, pred[baseline]))})
    result = {"complete": True, "n": 140, "scope": json.loads(CONFIG.read_text())["design"]["late_freeze"],
              "selected_frozen": "sparse8_32", "frozen_policy_sha256": sha(CONFIG), "no_refit": True,
              "actual_latency_measured": False, "table": table, "selected_paired_comparisons": paired,
              "target_protocol_sha256": sha(ROOT / "configs/review4_holmes_runtime.json")}
    atomic_json(OUT / "holmes_exploratory_transfer.json", result)
    with (BULK / "holmes_exploratory_predictions.jsonl").open("w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "source_group": r["source_group"], "subject": r["subject"],
                                "gold": r["gold"], "predictions": {name: pp[i] for name, pp in pred.items()}}) + "\n")
    print(json.dumps({"table": [r for r in table if r["group"] == "pooled"], "paired": paired}))


def freeze():
    assert not ONLINE_CONFIG.exists()
    policy = json.loads(CONFIG.read_text())
    assert policy["selected"] == {"name": "sparse8_32", "stages": [8, 32], "early_margin": .75}
    paths = ["scripts/review4_sparse_online.py", "scripts/review4_improved_policy.py", "scripts/review4_runtime.py",
             "scripts/round2_policy.py", "scripts/review4_common.py", "scripts/run_round1.py", "scripts/common.py"]
    cfg = {"frozen_at": time.time(), "stages": [8, 32], "early_margin": .75,
           "frozen_policy_sha256": sha(CONFIG), "source_sha256": {p: sha(ROOT / p) for p in paths},
           "online_api": "review4_sparse_online.collect_sparse(existing_review4_DenseRunner, model_row)",
           "implementation": "Scoped process-local should_stop closure with finally restoration and sequential process lock; unchanged DenseRunner.collect and wants_checkpoint.",
           "threading": "No concurrent unrelated collect in same process; separate worker processes are isolated.",
           "novelty": False, "gpu_launch_authorized_here": False,
           "timing": "CPU fake-model test is functional only; actual GPU latency still required."}
    atomic_json(ONLINE_CONFIG, cfg)
    print(json.dumps({"online_config_sha256": sha(ONLINE_CONFIG), "policy_sha256": sha(CONFIG)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--cpu-audit", action="store_true")
    parser.add_argument("--evaluate-holmes", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.cpu_audit:
        cpu_selfcheck()
    elif args.evaluate_holmes:
        evaluate_holmes()
    else:
        parser.error("Choose a mode")
