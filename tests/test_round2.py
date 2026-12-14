import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import normalize_task_scoring
from round2_policy import candidate_policies, replay_dense, should_stop
from view_routing import route


class Round2Contracts(unittest.TestCase):
    def test_semantic_answer_article_is_not_option_a(self):
        from common import semantic_mcq_answers
        for text in ['The answer is a dog.', 'The answer is a cat, so option C.',
                     'The correct answer is a person holding a cup.']:
            self.assertEqual(semantic_mcq_answers(text), [])
        self.assertEqual(semantic_mcq_answers('the ANSWER is C. A cat.')[-1][0], 'C')
        self.assertEqual(semantic_mcq_answers('Final Answer: (B)')[-1][0], 'B')
        self.assertEqual(semantic_mcq_answers('The answer is a cat.\n<answer>D</answer>')[-1][0], 'D')

    def test_semantic_mcq_explicit_final_markers_are_not_format_failures(self):
        from common import semantic_mcq_answers
        examples={'The correct answer is **E. Myopia**.':'E',
                  'Reasoning.\n\nTherefore, the correct answer is:\n\nA<|im_end|>':'A',
                  '### Final Answer:\n**B. Description**':'B',
                  'A. Initial choice\nFinal answer: D':'D'}
        for text,expected in examples.items():
            self.assertEqual(semantic_mcq_answers(text)[-1][0],expected)
        self.assertEqual(semantic_mcq_answers('The video has A and B.\nA. One option\nB. Another option'),[])
        self.assertIsNone(semantic_mcq_answers('The answer is A. <answer>N/A</answer>')[-1][0])
        self.assertIsNone(semantic_mcq_answers('The answer is A. \\boxed{9}')[-1][0])

    def test_plain_baseline_task_score_accepts_explicit_leading_choice(self):
        from common import task_answers
        for text in ['B. They are group auditions.<|im_end|>', 'C<|im_end|>', '**D.** Description', '(A) Option']:
            self.assertIsNotNone(task_answers(text, 'boxed_or_label')[0][0])
        self.assertEqual(task_answers('The video shows A and B.', 'boxed_or_label'), [])
        self.assertEqual(task_answers('A. Initially considered. Final: \\boxed{D}', 'boxed_or_label')[-1][0], 'D')
        self.assertEqual(task_answers('B. Description', 'boxed'), [])

    def test_four_corrections_do_not_establish_significant_accuracy_gain(self):
        from analyze_round2 import evaluate
        rows = [{"id": str(i), "gold": "A", "final_answer": "B" if i < 4 else "A",
                 "full_correct": i >= 4, "full_tokens": 10, "truncated": False,
                 "main_decode_seconds": 0., "checkpoints": [{"thought_tokens": 0, "total_tokens": 1,
                 "main_decode_seconds": 0., "neutral": {"answer": "A", "valid": True, "input_tokens": 1, "seconds": 0.}}]}
                for i in range(300)]
        score = evaluate(rows, {"name": "zero", "mode": "fixed", "gate": "none", "budget": 0}, uncertainty=True)
        self.assertEqual(score["gains_vs_full"], 4)
        self.assertAlmostEqual(score["mcnemar_exact_two_sided_p"], .125)
        lo, hi = score["paired_accuracy_delta_conservative_95ci"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_zero_observed_harms_still_has_nonzero_population_upper_bound(self):
        from analyze_round2 import evaluate
        rows = [{"gold": "A", "final_answer": "A", "full_correct": True,
                 "full_tokens": 10, "truncated": False, "checkpoints": [], "main_decode_seconds": 0.}
                for _ in range(300)]
        score = evaluate(rows, {"name": "full", "mode": "full", "gate": "none"}, uncertainty=True)
        self.assertEqual(score["paired_bootstrap_delta_95ci"], [0.,0.])
        self.assertGreater(score["zero_harm_one_sided_95_upper"], 0)
        self.assertLess(score["zero_harm_one_sided_95_upper"], .01)

    def record(self):
        def probe(answer, raw, valid=True):
            return {"answer": answer, "raw_confidence": raw, "valid": valid, "input_tokens": 10,
                    "generated_tokens": 1, "seconds": .1, "normalized_option_probs": [.9,.05,.05], "margin": .85}
        return {"initial": {"answer": "A", "confidence": .98, "tokens": 12, "decode_seconds": .2},
                "prefix_answer": {"answer": "A", "confidence": .98, "tokens": 4, "decode_seconds": .1},
                "final_answer": "C", "full_tokens": 100, "main_decode_seconds": 2,
                "checkpoints": [
                    {"thought_tokens": 0, "total_tokens": 15, "main_decode_seconds": .3, "neutral": probe("B", .2)},
                    {"thought_tokens": 8, "total_tokens": 23, "main_decode_seconds": .4, "neutral": probe("B", .3)},
                    {"thought_tokens": 16, "total_tokens": 31, "main_decode_seconds": .5, "neutral": probe("C", .99)}]}

    def test_label_gate_exits_at_letter_not_box_end(self):
        result = replay_dense(self.record(), {"name": "prefix", "gate": "label", "mode": "full"})
        self.assertEqual(result["tokens"], 4)
        self.assertEqual(result["probe_calls"], 0)

    def test_fixed_zero_does_not_consult_future_confidence(self):
        result = replay_dense(self.record(), {"name": "zero", "gate": "none", "mode": "fixed", "budget": 0})
        self.assertEqual((result["answer"], result["tokens"]), ("B", 16))

    def test_stability_uses_previous_probe_and_charges_both(self):
        result = replay_dense(self.record(), {"name": "stable", "gate": "none", "mode": "stable", "threshold": .1})
        self.assertEqual((result["answer"], result["tokens"], result["probe_calls"]), ("B", 25, 2))

    def test_legacy_checkpoint_schedule_skips_earlier_probes(self):
        policy = {"name": "legacy", "gate": "none", "mode": "confidence", "threshold": .1,
                  "allowed_checkpoints": [16,64]}
        result = replay_dense(self.record(), policy)
        self.assertEqual((result["answer"], result["tokens"], result["probe_calls"]), ("C", 32, 1))

    def test_choice_normalization_is_distinct_from_raw_confidence(self):
        p = self.record()["checkpoints"][0]["neutral"]
        self.assertFalse(should_stop(p, {"mode": "confidence", "threshold": .8}))
        self.assertTrue(should_stop(p, {"mode": "confidence", "score": "normalized", "threshold": .8}))

    def test_native_answer_tag_is_scored_without_boxed_answer(self):
        r = {"text": "<think>reason</think><answer>B</answer>", "gold": "B", "final_answer": "B",
             "full_correct": True, "answer_format": "answer_tag"}
        self.assertTrue(normalize_task_scoring(r)["full_correct"])

    def test_candidate_names_are_unique(self):
        for native in [False, True]:
            a = candidate_policies([0,8,16,32,64,128], native=native, gate_thresholds=[.9,.95,.97,.99,.995,.999])
            self.assertEqual(len(a), len({p["name"] for p in a}))

    def test_joint_gate_threshold_can_defer_a_confident_initial(self):
        result = replay_dense(self.record(), {"name": "joint", "gate": "label", "gate_threshold": .99,
                                              "mode": "fixed", "budget": 16})
        self.assertEqual(result["answer"], "C")
        self.assertEqual(result["probe_calls"], 1)

    def test_second_view_is_not_evaluated_when_first_view_is_confident(self):
        a = self.record()
        a["initial"]["confidence"] = .999
        p8 = {"name": "auto", "gate": "box", "mode": "full"}
        policy = {"name": "conditional", "family": "conditional", "high": .995, "low": .99}
        result, calls = route(a, None, None, p8, {}, policy)
        self.assertEqual((result["answer"], calls), ("A", ["a"]))

    def test_disagreeing_views_fall_back_to_full_view(self):
        a, b, c = self.record(), self.record(), self.record()
        b["initial"]["answer"] = "B"
        p8 = {"name": "auto", "gate": "box", "mode": "full"}
        p32 = {"name": "full", "gate": "none", "mode": "full"}
        result, calls = route(a, b, c, p8, p32, {"name": "agree", "family": "agreement", "low": .9})
        self.assertEqual((result["answer"], calls), ("C", ["a", "b", "c"]))

    def test_prospective_video_groups_are_unused(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / "configs/round2_manifest.json").exists():
            self.skipTest("Manifest not prepared")
        new = json.loads((root / "configs/round2_manifest.json").read_text())
        old = json.loads((root / "configs/round1_manifest.json").read_text())["rows"]
        self.assertFalse({r["video_url"] for r in old} & {r["video_url"] for r in new["mmvu_holdout"]})
        for key in ["mmvu_holdout", "tempcompass_holdout"]:
            self.assertEqual(len(new[key]), len({r["video_id"] for r in new[key]}))
            self.assertEqual(len(new[key]), len({r["source_group"] for r in new[key]}))
        sources = json.loads((root / "configs/round2_source_groups.json").read_text())
        self.assertFalse({sources[r["id"]] for r in old} & {r["source_group"] for r in new["mmvu_holdout"]})


if __name__ == "__main__":
    unittest.main()
