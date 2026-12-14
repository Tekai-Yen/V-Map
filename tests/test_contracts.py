import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import boxed_answers, choice, label_dependent, label_span, normalize_task_scoring, permute, replay


class Contracts(unittest.TestCase):
    def test_real_model_answer_prefix(self):
        self.assertEqual(choice("D. Leptospira interrogans"), "D")
        self.assertEqual(choice("(B) some description"), "B")
        self.assertIsNone(choice("Let's analyze the problem step by step."))
        self.assertIsNone(choice("Because the video shows water"))
        self.assertEqual(choice("E"), "E")

    def test_initial_confidence_is_letter_only(self):
        text = "\\boxed{D. Long answer}<think>reason</think>\\boxed{B}"
        boxes = boxed_answers(text)
        self.assertEqual([b[0] for b in boxes], ["D", "B"])
        lo, hi = label_span(boxes[0][2], boxes[0][1])
        self.assertEqual(text[lo:hi], "D")

    def test_math_inside_box_preserves_option_label(self):
        boxes = boxed_answers(r"\boxed{B. \frac{1}{2}}<think>x</think>\boxed{C. x^{2}}")
        self.assertEqual([b[0] for b in boxes], ["B", "C"])

    def test_final_answer_before_end_think_is_valid_for_qa(self):
        r = {"text": r"\boxed{Let's analyze.}<think>reason \boxed{C}</think>",
             "gold": "C", "final_answer": None, "full_correct": False}
        scored = normalize_task_scoring(r)
        self.assertTrue(scored["full_correct"])
        self.assertFalse(scored["response_template_compliant"])
        self.assertIsNone(r["final_answer"])

    def test_final_fallback_does_not_reuse_initial_answer(self):
        r = {"text": r"\boxed{A}<think>reason</think>\boxed{Let's analyze.}",
             "gold": "A", "final_answer": None, "full_correct": False}
        self.assertIsNone(normalize_task_scoring(r)["final_answer"])

    def test_online_exit_keeps_the_actual_selected_answer(self):
        r = {"text": r"\boxed{A}<think>unfinished", "gold": "B", "final_answer": "B",
             "full_correct": True, "online_policy": "rival", "exit_stage": "intermediate"}
        self.assertEqual(normalize_task_scoring(r)["final_answer"], "B")

    def test_rotations_preserve_semantic_gold(self):
        row = {"choices": dict(zip("ABCDE", ["one", "two", "three", "four", "five"])), "answer": "D"}
        golds = []
        for shift in range(5):
            p = permute(row, shift)
            self.assertEqual(p["choices"][p["answer"]], "four")
            self.assertEqual(p["label_to_original"][p["answer"]], "D")
            golds.append(p["answer"])
        self.assertEqual(set(golds), set("ABCDE"))

    def test_three_option_transfer(self):
        row = {"choices": {"A": "left", "B": "right", "C": "still"}, "answer": "B"}
        p = permute(row, 1)
        self.assertEqual(p["answer"], "A")
        self.assertEqual(p["choices"]["A"], "right")
        self.assertEqual(set(p["choices"]), set("ABC"))

    def test_label_dependent_options_are_excluded(self):
        row = {"question": "Which is true?", "choices": {"A": "Both A and B", "B": "water"}}
        self.assertTrue(label_dependent(row))
        row["choices"]["A"] = "None of the above"
        self.assertTrue(label_dependent(row))

    def record(self):
        def probe(answer, confidence):
            return {"answer": answer, "raw_confidence": confidence, "valid": True,
                    "generated_tokens": 1, "input_tokens": 10}
        return {"initial": {"answer": "A", "confidence": 0.98, "tokens": 5},
                "final_answer": "C", "full_tokens": 400,
                "checkpoints": [
                    {"thought_tokens": 64, "total_tokens": 70, "neutral": probe("B", .96),
                     "repeat": probe("B", .98), "rival": probe("C", .9)},
                    {"thought_tokens": 128, "total_tokens": 134, "neutral": probe("C", .99),
                     "repeat": probe("C", .99), "rival": probe("C", .99)}]}

    def test_replay_counts_failed_probe_cost(self):
        result = replay(self.record(), "rival")
        self.assertEqual(result["answer"], "C")
        self.assertEqual(result["tokens"], 138)
        self.assertEqual(result["probes"], 4)
        self.assertEqual(result["extra_input_tokens"], 40)

    def test_initial_gating_precedes_any_probes(self):
        result = replay(self.record(), "hybrid_rival")
        self.assertEqual(result["answer"], "A")
        self.assertEqual(result["probes"], 0)

    def test_minimum_length_avoids_earlier_probes(self):
        result = replay(self.record(), "min128")
        self.assertEqual(result["probes"], 1)
        self.assertEqual(result["tokens"], 135)


if __name__ == "__main__":
    unittest.main()
