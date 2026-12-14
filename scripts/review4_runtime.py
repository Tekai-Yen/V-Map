# Isolated review4 compatibility copy, created before target outcomes.
# Base scripts/round2_runtime.py SHA256: aa7f183d74b2c74b32b7d282ac4f4464e051aa2ab826e377d4d08847f0bb73e1
# Changes: A--J parsing/branch support, six-option prompt examples, generalized Runner.
# Decoding loop, schedule, sampling, cache policy and cost accounting are unchanged.
"""Dense checkpoint collection, early label readout, and native Video-R1 prompts."""
import math
import re
import time
import torch

from review4_common import (SYSTEM_PROMPT, boxed_answers, label_span, prompt_for, task_answers, runner_class)
from round2_policy import gate_answer, wants_checkpoint, should_stop
from run_round1 import get_frames, sync_time
Runner = runner_class()

VIDEO_R1_INSTRUCTION = (
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> and </think> tags, and then give your final answer between the <answer> and </answer> tags."
    " Please provide only the single option letter (e.g., A, B, C, D, E, F, etc.) within the <answer> </answer> tags."
)


class DenseRunner(Runner):
    def prepare_inputs(self, row):
        if self.cfg.get("answer_format", "boxed") == "boxed" and self.cfg.get("prompt_mode") != "base_default":
            return super().prepare_inputs(row)
        started = time.perf_counter()
        frames, fps, timestamps = get_frames(row, self.cfg)
        text = (prompt_for(row) if self.cfg.get("prompt_mode") == "base_default" else
                prompt_for(row).replace("Put your final answer in \\boxed{}.", "") + "\n" + VIDEO_R1_INSTRUCTION)
        messages = [{"role": "user", "content": [{"type": "video", "video": "local"},
                                                       {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)
        inputs = self.processor(text=[prompt], videos=[video], fps=fps, do_resize=False,
                                return_tensors="pt").to("cuda")
        return inputs, {"preprocess_seconds": time.perf_counter() - started, "frames": len(frames),
                        "fps": fps, "timestamps": timestamps, "frame_shape": list(frames.shape),
                        "prompt_tokens": inputs.input_ids.shape[-1], "video_grid_thw": inputs.video_grid_thw.tolist()}

    @torch.inference_mode()
    def collect(self, row, policy=None, collect_probes=True):
        self.n_options = len(row["choices"])
        answer_format = self.cfg.get("answer_format", "boxed")
        started = sync_time()
        inputs, meta = self.prepare_inputs(row)
        forced_prefix = []
        forced_prefix_text = self.cfg.get("prefill_prefix_text")
        if forced_prefix_text is None and self.cfg.get("prefill_answer_prefix", False):
            forced_prefix_text = "\\boxed{"
        if answer_format == "boxed" and forced_prefix_text:
            forced_prefix = self.tokenizer.encode(forced_prefix_text, add_special_tokens=False)
            prefix_tensor = torch.tensor([forced_prefix], device="cuda", dtype=torch.long)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], prefix_tensor], dim=-1)
            inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(prefix_tensor)], dim=-1)
            meta["prompt_tokens"] += len(forced_prefix)
        prefill_started = sync_time()
        output = self.model(**inputs, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        logits = output.logits[0, -1]
        prefill_seconds = sync_time() - prefill_started
        generated = list(forced_prefix)
        token_lps = [0.] * len(forced_prefix)
        offsets = [(len(self.tokenizer.decode(forced_prefix[:i])), len(self.tokenizer.decode(forced_prefix[:i+1])))
                   for i in range(len(forced_prefix))]
        checkpoints = []
        initial = None
        prefix_answer = None
        text = self.tokenizer.decode(forced_prefix) if forced_prefix else ""
        thought_start = None
        checkpoint_index = 0
        main_seconds = 0.0
        chosen = None
        exit_stage = "final"
        probe_calls = 0
        probe_inputs = 0
        previous_answer = None
        first_gate = None
        default_suffix = "\n</think>\n<answer>" if answer_format == "answer_tag" else "\n</think>\nThe answer is \\boxed{"
        suffix = self.cfg.get("probe_suffix", default_suffix)
        for _ in range(self.cfg["max_new_tokens"] - len(forced_prefix)):
            token_started = sync_time()
            token = int(logits.argmax().item())
            # Only the first answer needs generated-token log probabilities.
            token_lps.append(float(torch.log_softmax(logits.float(), -1)[token].item()) if initial is None else 0.0)
            old_length = len(text)
            generated.append(token)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            offsets.append((old_length, len(text)))
            prediction_seconds = sync_time() - token_started
            state = {"initial": initial, "prefix_answer": prefix_answer}
            if answer_format == "boxed":
                if prefix_answer is None:
                    match = re.fullmatch(r"\s*\\boxed\{([ABCDEFGHIJ])", text)
                    if match and token == int(self.label_ids[ord(match.group(1)) - ord('A')].item()):
                        prefix_answer = {"answer": match.group(1), "confidence": math.exp(token_lps[-1]),
                                         "tokens": len(generated) - len(forced_prefix), "decode_seconds": main_seconds + prediction_seconds}
                boxes = boxed_answers(text)
                if initial is None and boxes and text.lstrip().startswith("\\boxed") and (
                        "<think>" not in text or boxes[0][1][0] < text.index("<think>")):
                    answer, span, raw = boxes[0]
                    lo, hi = label_span(raw, span) or span
                    lps = [lp for lp, (a, b) in zip(token_lps, offsets) if b > lo and a < hi]
                    initial = {"answer": answer, "raw": raw,
                               "confidence": math.exp(sum(lps) / len(lps)) if answer and lps else -1,
                               "tokens": len(generated) - len(forced_prefix), "decode_seconds": main_seconds + prediction_seconds}
                    if forced_prefix and len(self.tokenizer.decode(forced_prefix)) >= hi:
                        initial["confidence"] = -1
                        initial["forced_by_intervention"] = True
                state = {"initial": initial, "prefix_answer": prefix_answer}
                first_gate = gate_answer(state, policy, self.cfg["initial_threshold"]) if policy else None
            if first_gate is not None:
                chosen, exit_stage = first_gate["answer"], "initial"
                main_seconds += prediction_seconds
                break
            if token in self.eos:
                main_seconds += prediction_seconds
                break
            output = self.forward_tokens([token], cache)
            logits = output.logits[0, -1]
            main_seconds += sync_time() - token_started
            if thought_start is None and "<think>" in text:
                thought_start = len(generated)
            thought_tokens = len(generated) - thought_start if thought_start is not None else 0
            if (collect_probes and checkpoint_index < len(self.cfg["checkpoints"])
                    and thought_start is not None and "</think>" not in text
                    and thought_tokens >= self.cfg["checkpoints"][checkpoint_index]):
                checkpoint_index += 1
                if policy and not wants_checkpoint(policy, thought_tokens):
                    continue
                probe = self.branch(cache, suffix)
                checkpoints.append({"thought_tokens": thought_tokens, "total_tokens": len(generated) - len(forced_prefix),
                                    "main_decode_seconds": main_seconds, "neutral": probe,
                                    "prefix_tail": text[-700:]})
                if policy:
                    probe_calls += 1
                    probe_inputs += probe["input_tokens"]
                    stop = should_stop(probe, policy, previous_answer)
                    previous_answer = probe["answer"] if probe["valid"] else None
                    if stop:
                        chosen, exit_stage = probe["answer"], "intermediate"
                        break
        answers = task_answers(text, answer_format)
        final = chosen if chosen is not None else (answers[-1][0] if answers else None)
        return {
            "id": row["id"], "video_id": row["video_id"], "dataset": row.get("dataset", "mmvu"),
            "source_group": row.get("source_group", row["video_id"]),
            "subject": row["subject"], "split": row["split"], "shift": row.get("shift", 0),
            "gold": row["answer"], "label_to_original": row.get("label_to_original", {k: k for k in row["choices"]}),
            "initial": initial, "prefix_answer": prefix_answer, "answer_format": answer_format,
            "final_answer": final, "full_correct": final == row["answer"], "full_tokens": len(generated) - len(forced_prefix),
            "forced_prefix_tokens": len(forced_prefix),
            "forced_prefix_text": forced_prefix_text,
            "truncated": chosen is None and generated[-1] not in self.eos,
            "checkpoints": checkpoints, "text": text, "token_ids": generated,
            "has_think": "<think>" in text, "has_end_think": "</think>" in text,
            "main_decode_seconds": main_seconds, "prefill_seconds": prefill_seconds,
            "diagnostic_wall_seconds": sync_time() - started,
            "online_policy": policy["name"] if policy else None, "policy_config": policy,
            "exit_stage": exit_stage, "online_probe_calls": probe_calls,
            "online_probe_input_tokens": probe_inputs,
            "online_decode_tokens_including_probes": len(generated) - len(forced_prefix) + probe_calls,
            "prefix_matches_complete_initial": (prefix_answer["answer"] == initial["answer"])
                if prefix_answer and initial else None,
            **meta,
        }
