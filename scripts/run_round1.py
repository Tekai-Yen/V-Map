"""Collect full video reasoning trajectories and isolated candidate-answer branches.

This is a diagnostic harness: online early-exit policies are replayed later.
Its wall time includes branches that a deployed policy would never execute.
"""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from common import (ROOT, LETTERS, SYSTEM_PROMPT, atomic_json, boxed_answers,
                    config, label_span, permute, prompt_for, read_jsonl, repair_incomplete_tail, stable_hash)


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def get_frames(row, cfg):
    """Decode selected frames only; save all bulk arrays outside the home directory."""
    signature = f"{row['video_id']}:{cfg['frames']}:{cfg['max_pixels']}:{cfg['min_pixels']}"
    view = cfg.get("sampling_view", "uniform")
    if view != "uniform":
        signature += ":" + view
    key = stable_hash(signature)[:24]
    target = Path(cfg["storage"]) / "frames" / (key + ".npz")
    if target.exists():
        with np.load(target) as data:
            return data["frames"], float(data["fps"]), data["timestamps"].tolist()
    with av.open(row["video_path"]) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        rate = float(stream.average_rate or 25)
        total = stream.frames or int(float(stream.duration * stream.time_base) * rate)
        if total < 1:
            raise ValueError(f"Cannot determine video length: {row['video_path']}")
        count = min(cfg["frames"], total)
        if view == "midpoint":
            indexes = set(np.clip(((np.arange(count) + .5) * total / count).astype(int), 0, total - 1).tolist())
        else:
            indexes = set(np.linspace(0, total - 1, count).round().astype(int).tolist())
        frames, timestamps = [], []
        for i, frame in enumerate(container.decode(stream)):
            if i not in indexes:
                continue
            image = frame.to_image()
            h, w = smart_resize(image.height, image.width, factor=28,
                                min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"])
            image = image.resize((w, h), Image.Resampling.BICUBIC)
            frames.append(np.asarray(image))
            timestamps.append(float(frame.time if frame.time is not None else i / rate))
            if len(frames) == len(indexes):
                break
    if not frames:
        raise ValueError(f"No video frames: {row['video_path']}")
    if len(frames) % 2:
        frames.append(frames[-1].copy())
        timestamps.append(timestamps[-1] + 1 / rate)
    effective_fps = max(0.01, (len(frames) - 1) / max(timestamps[-1] - timestamps[0], 0.01))
    array = np.stack(frames)
    temp = target.with_suffix(".partial.npz")
    np.savez_compressed(temp, frames=array, fps=effective_fps, timestamps=timestamps)
    temp.replace(target)
    return array, effective_fps, timestamps


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(cfg["max_gpu_memory_fraction"], 0)
        self.processor = AutoProcessor.from_pretrained(cfg.get("processor_path", cfg["model_path"]), local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg["model_path"], torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True,
        ).eval()
        self.label_ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        if not all(len(x) == 1 for x in self.label_ids):
            raise ValueError("This diagnostic requires single-token answer labels")
        self.label_ids = torch.tensor([x[0] for x in self.label_ids], device="cuda")
        self.n_options = 5
        self.eos = set(self.model.generation_config.eos_token_id if isinstance(
            self.model.generation_config.eos_token_id, list) else [self.model.generation_config.eos_token_id])
        print("MODEL_READY", json.dumps({"gpu": torch.cuda.get_device_name(0),
              "allocated_mib": torch.cuda.memory_allocated() / 2**20}), flush=True)

    def prepare_inputs(self, row):
        started = time.perf_counter()
        if self.cfg.get("visual_mode") == "text_only":
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_for(row)}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
            return inputs, {"preprocess_seconds": time.perf_counter() - started,
                            "frames": 0, "fps": None, "timestamps": [], "frame_shape": [],
                            "prompt_tokens": inputs.input_ids.shape[-1], "video_grid_thw": []}
        frames, fps, timestamps = get_frames(row, self.cfg)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "video", "video": "local"},
                                           {"type": "text", "text": prompt_for(row)}]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], videos=[video], fps=fps, do_resize=False,
                                return_tensors="pt").to("cuda")
        return inputs, {"preprocess_seconds": time.perf_counter() - started,
                        "frames": len(frames), "fps": fps, "timestamps": timestamps,
                        "frame_shape": list(frames.shape), "prompt_tokens": inputs.input_ids.shape[-1],
                        "video_grid_thw": inputs.video_grid_thw.tolist()}

    def forward_tokens(self, ids, cache):
        ids = torch.tensor([ids], device="cuda", dtype=torch.long)
        length = cache.get_seq_length()
        return self.model(input_ids=ids, past_key_values=cache,
                          attention_mask=torch.ones((1, length + ids.shape[1]), device="cuda", dtype=torch.long),
                          cache_position=torch.arange(length, length + ids.shape[1], device="cuda"),
                          use_cache=True, logits_to_keep=1)

    def branch(self, cache, suffix):
        """Branch by appending tokens, then crop the KV cache back to the exact trunk."""
        start_len = cache.get_seq_length()
        ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        started = sync_time()
        try:
            output = self.forward_tokens(ids, cache)
            logits = output.logits[0, -1].float()
            lp = torch.log_softmax(logits, dim=-1)
            label_ids = self.label_ids[:self.n_options]
            selected = lp[label_ids]
            probs = selected.exp().cpu().tolist()
            normalized = torch.softmax(selected, dim=-1).cpu().tolist()
            top = int(logits.argmax().item())
            best = int(selected.argmax().item())
            order = sorted(range(self.n_options), key=lambda i: probs[i], reverse=True)
            result = {
                "answer": LETTERS[best], "raw_confidence": probs[best],
                "option_probs": probs, "normalized_option_probs": normalized,
                "option_mass": sum(probs), "margin": normalized[order[0]] - normalized[order[1]],
                "rival": LETTERS[order[1]], "valid": top == int(self.label_ids[best].item()),
                "unrestricted_next_token": self.tokenizer.decode([top]),
                "input_tokens": len(ids), "generated_tokens": 1,
                "seconds": sync_time() - started,
            }
            return result
        finally:
            cache.crop(start_len)
            if cache.get_seq_length() != start_len:
                raise RuntimeError("Branch KV cache rollback failed")

    @torch.inference_mode()
    def run(self, row, collect_probes=True, online_policy=None, threshold=0.95):
        self.n_options = len(row["choices"])
        started = sync_time()
        inputs, meta = self.prepare_inputs(row)
        prefill_start = sync_time()
        output = self.model(**inputs, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        logits = output.logits[0, -1]
        prefill_seconds = sync_time() - prefill_start
        generated, token_logprobs, offsets = [], [], []
        checkpoints = []
        initial = None
        text = ""
        next_checkpoint = 0
        thought_start = None
        main_decode_seconds = 0.0
        selected_answer = None
        selected_stage = None
        online_probe_calls = 0
        online_probe_inputs = 0
        if online_policy in {"full", "auto"}:
            collect_probes = False
        while len(generated) < self.cfg["max_new_tokens"]:
            token_start = sync_time()
            lp = torch.log_softmax(logits.float(), dim=-1)
            token = int(logits.argmax().item())
            token_logprobs.append(float(lp[token].item()))
            previous_length = len(text)
            generated.append(token)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            offsets.append((previous_length, len(text)))
            if token in self.eos:
                main_decode_seconds += sync_time() - token_start
                break
            output = self.forward_tokens([token], cache)
            logits = output.logits[0, -1]
            main_decode_seconds += sync_time() - token_start
            boxes = boxed_answers(text)
            if initial is None and boxes and text.lstrip().startswith("\\boxed") and ("<think>" not in text or boxes[0][1][0] < text.index("<think>")):
                answer, span, raw = boxes[0]
                lo, hi = label_span(raw, span) or span
                span_lp = [p for p, (a, b) in zip(token_logprobs, offsets) if b > lo and a < hi]
                confidence = math.exp(sum(span_lp) / len(span_lp)) if answer and span_lp else -1
                initial = {"answer": answer, "raw": raw, "confidence": confidence,
                           "tokens": len(generated), "decode_seconds": main_decode_seconds}
                if (online_policy in {"auto", "hybrid", "hybrid_rival"} and answer
                        and confidence >= self.cfg["initial_threshold"]):
                    selected_answer, selected_stage = answer, "initial"
                    break
            if thought_start is None and "<think>" in text:
                thought_start = len(generated)
            thought_tokens = len(generated) - thought_start if thought_start is not None else 0
            if (collect_probes and next_checkpoint < len(self.cfg["checkpoints"])
                    and thought_start is not None and "</think>" not in text
                    and thought_tokens >= self.cfg["checkpoints"][next_checkpoint]):
                if online_policy in {"min128", "fixed128"} and thought_tokens < 128:
                    next_checkpoint += 1
                    continue
                neutral = self.branch(cache, "\n</think>\nThe answer is \\boxed{")
                candidate, rival = neutral["answer"], neutral["rival"]
                suffix = (
                    f"\nBefore concluding, I should distinguish option {candidate}: {row['choices'][candidate]} "
                    f"from option {rival}: {row['choices'][rival]}. "
                    "I must compare them using the video evidence rather than their order. "
                    f"I will choose the best answer among all { {2: 'two', 3: 'three', 4: 'four', 5: 'five'}[self.n_options]} original options.\n"
                    "</think>\nThe answer is \\boxed{"
                )
                may_exit = neutral["valid"] and (online_policy == "fixed128" or neutral["raw_confidence"] >= threshold)
                repeat = None
                contrastive = None
                if online_policy is None or (online_policy == "repeat" and may_exit):
                    repeat = self.branch(cache, "\nI will independently check my conclusion against the question and video again.\n</think>\nThe answer is \\boxed{")
                if online_policy is None or (online_policy in {"rival", "hybrid_rival"} and may_exit):
                    contrastive = self.branch(cache, suffix)
                checkpoints.append({"thought_tokens": thought_tokens, "total_tokens": len(generated),
                                    "main_decode_seconds": main_decode_seconds,
                                    "neutral": neutral, "repeat": repeat, "rival": contrastive,
                                    "prefix_tail": text[-1000:]})
                next_checkpoint += 1
                if online_policy is not None:
                    actual = [p for p in [neutral, repeat, contrastive] if p is not None]
                    online_probe_calls += len(actual)
                    online_probe_inputs += sum(p["input_tokens"] for p in actual)
                    check = repeat if online_policy == "repeat" else contrastive
                    if online_policy in {"repeat", "rival", "hybrid_rival"}:
                        may_exit = may_exit and check is not None and check["valid"] and check["answer"] == candidate
                    if may_exit:
                        selected_answer, selected_stage = candidate, "intermediate"
                        break
        boxes = boxed_answers(text)
        final_answer = boxes[-1][0] if boxes else None
        if selected_answer is not None:
            final_answer = selected_answer
        # Grade the final boxed task answer; report template compliance separately.
        result = {
            "id": row["id"], "video_id": row["video_id"], "subject": row["subject"],
            "split": row["split"], "shift": row["shift"], "gold": row["answer"],
            "label_to_original": row["label_to_original"], "initial": initial,
            "final_answer": final_answer, "full_correct": final_answer == row["answer"],
            "full_tokens": len(generated), "truncated": selected_answer is None and generated[-1] not in self.eos,
            "has_think": "<think>" in text, "has_end_think": "</think>" in text,
            "checkpoints": checkpoints, "text": text, "token_ids": generated,
            "main_decode_seconds": main_decode_seconds, "prefill_seconds": prefill_seconds,
            "diagnostic_wall_seconds": sync_time() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "online_policy": online_policy, "exit_stage": selected_stage or "final",
            "online_probe_calls": online_probe_calls, "online_probe_input_tokens": online_probe_inputs,
            "online_decode_tokens_including_probes": len(generated) + online_probe_calls,
            **meta,
        }
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shifts", default="")
    parser.add_argument("--verify-rollback", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg = config(args.config)
    output = Path(args.output or ROOT / f"results/round1_worker{args.worker}.jsonl")
    repair_incomplete_tail(output)
    manifest = json.loads(Path(cfg.get("manifest_path", ROOT / "configs/round1_manifest.json")).read_text())
    rows = [r for r in manifest["rows"] if int(r["video_id"], 16) % args.workers == args.worker]
    if args.limit:
        rows = rows[:args.limit]
    done = {(r["id"], r["shift"]) for r in read_jsonl(output)}
    shifts = [int(x) for x in args.shifts.split(",")] if args.shifts else cfg["permutations"]
    runner = Runner(cfg)
    output_prefix = output.stem
    atomic_json(ROOT / f"results/environment_{output_prefix}.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0), "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "config": cfg, "started_at": time.time(),
    })
    deadline = time.time() + cfg["max_worker_hours"] * 3600
    completed = 0
    for row in rows:
        for shift in shifts:
            if (row["id"], shift) in done:
                continue
            if time.time() > deadline:
                print("TIME_BUDGET_REACHED resumable", flush=True)
                return
            item = permute(row, shift)
            print(f"START {row['id']} shift={shift} split={row['split']}", flush=True)
            record = runner.run(item)
            if args.verify_rollback and completed == 0:
                control = runner.run(item, collect_probes=False)
                if record["token_ids"] != control["token_ids"]:
                    atomic_json(ROOT / "results/rollback_failure.json", {"probe": record, "control": control})
                    raise AssertionError("Probe branches changed the full reasoning trajectory")
                atomic_json(ROOT / "results/rollback_verified.json", {
                    "id": row["id"], "tokens": record["full_tokens"],
                    "checkpoints": len(record["checkpoints"]), "identical_tokens": True,
                })
            with output.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            completed += 1
            print(f"DONE {row['id']} shift={shift} gold={item['answer']} final={record['final_answer']} "
                  f"tokens={record['full_tokens']} cps={len(record['checkpoints'])} "
                  f"seconds={record['diagnostic_wall_seconds']:.1f}", flush=True)
            progress_path = (ROOT / f"results/progress_worker{args.worker}.json") if output.name.startswith("round1_worker") else output.with_name(output.stem + "_progress.json")
            atomic_json(progress_path, {
                "completed_this_launch": completed, "completed_total": len(done) + completed,
                "expected": len(rows) * len(shifts), "last_id": row["id"], "shift": shift,
                "updated_at": time.time(), "last_seconds": record["diagnostic_wall_seconds"],
            })
    print("WORKER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
