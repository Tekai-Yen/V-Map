"""Run the finite follow-up queue unattended on one GPU, resuming completed items."""
import gc
import json
import os
import time
import traceback

import torch
from common import ROOT, atomic_json, config, permute, read_jsonl, repair_incomplete_tail
from run_round1 import Runner


def main():
    cfg = config()
    jobs = json.loads((ROOT / "configs/followup_queue.json").read_text())["jobs"]
    runner = None
    loaded_path = None
    deadline = time.time() + 30 * 3600
    for job in jobs:
        output = ROOT / f"results/{job['name']}.jsonl"
        repair_incomplete_tail(output)
        done = {(r["id"], r["shift"]) for r in read_jsonl(output)}
        rows = json.loads((ROOT / job["manifest"]).read_text())["rows"]
        job_cfg = {**cfg, "frames": job["frames"], "visual_mode": job["visual_mode"],
                   "model_path": job.get("model_path", cfg["model_path"])}
        if loaded_path != job_cfg["model_path"]:
            runner = None
            gc.collect()
            torch.cuda.empty_cache()
            runner = Runner(job_cfg)
            loaded_path = job_cfg["model_path"]
        runner.cfg = job_cfg
        failures = []
        for row in rows:
            for shift in job["shifts"]:
                if (row["id"], shift) in done:
                    continue
                if time.time() > deadline:
                    atomic_json(ROOT / "results/followup_status.json", {"stage": "time_budget_reached", "job": job["name"]})
                    return
                record = None
                for attempt in range(2):
                    try:
                        record = runner.run(permute(row, shift))
                        break
                    except Exception:
                        traceback.print_exc()
                        gc.collect()
                        torch.cuda.empty_cache()
                        if attempt == 0:
                            time.sleep(5)
                if record is None:
                    failures.append({"id": row["id"], "shift": shift})
                    continue
                record["job"] = job["name"]
                record["model_id"] = job.get("model_id", cfg["model_id"])
                record["model_revision"] = job.get("model_revision", cfg["model_revision"])
                with output.open("a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done.add((row["id"], shift))
                atomic_json(ROOT / "results/followup_status.json", {
                    "stage": "running", "job": job["name"], "completed": len(done), "expected": job["expected"],
                    "failures": failures, "updated_at": time.time(), "question": job["question"]})
                print(f"FOLLOWUP {job['name']} {len(done)}/{job['expected']} {row['id']} shift={shift} "
                      f"answer={record['final_answer']} tokens={record['full_tokens']}", flush=True)
        atomic_json(ROOT / f"results/{job['name']}_status.json", {
            "complete": len(done) == job["expected"], "completed": len(done), "expected": job["expected"],
            "failures": failures, "updated_at": time.time()})
    runner = None
    gc.collect()
    torch.cuda.empty_cache()
    # Analysis uses the already frozen development thresholds. Wait without holding GPU memory.
    while time.time() < deadline:
        if (ROOT / "results/frozen_thresholds.json").exists():
            from summarize_followups import summarize
            summarize()
            all_complete = all(json.loads((ROOT / f"results/{j['name']}_status.json").read_text())["complete"] for j in jobs)
            atomic_json(ROOT / "results/followup_status.json", {"stage": "complete" if all_complete else "partial_complete", "updated_at": time.time()})
            print("FOLLOWUP_QUEUE_COMPLETE", flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
