"""Stopping rules whose online decisions never consult correctness or future states."""
def candidate_policies(checkpoints, native=False, thresholds=None, gate_thresholds=None):
    result = [{"name": "full", "gate": "none", "mode": "full"}]
    gates = ["none"] if native else ["none", "box", "label"]
    if not native:
        result += [{"name": "auto", "gate": "box", "mode": "full"},
                   {"name": "prefix_auto", "gate": "label", "mode": "full"}]
    for gate in gates:
        gate_values = [.97] if gate == "none" else (gate_thresholds or [.97])
        for gate_threshold in gate_values:
            suffix = "" if gate_threshold == .97 else f"_g{gate_threshold}"
            extra = {"gate_threshold": gate_threshold} if gate != "none" else {}
            if gate != "none" and gate_threshold != .97:
                result.append({"name": f"{gate}_auto{suffix}", "gate": gate, "mode": "full", **extra})
            for budget in checkpoints:
                if budget > 128:
                    continue
                result.append({"name": f"{gate}_fixed{budget}{suffix}", "gate": gate,
                               "mode": "fixed", "budget": budget, **extra})
            for threshold in thresholds or [.05, .1, .2, .35, .5, .65, .8, .9, .95, .97, .99]:
                for mode in ["confidence", "stable"]:
                    result.append({"name": f"{gate}_{mode}_{threshold}{suffix}", "gate": gate,
                                   "mode": mode, "threshold": threshold, **extra})
            for score, values in [("normalized", [.5, .65, .8, .9, .95, .99]),
                                  ("margin", [.1, .25, .5, .75, .9])]:
                for threshold in values:
                    result.append({"name": f"{gate}_{score}_{threshold}{suffix}", "gate": gate,
                                   "mode": "confidence", "score": score, "threshold": threshold, **extra})
    # Preserve exact named controls for the previous round's hybrid.
    if not native:
        result += [{"name": "hybrid64", "gate": "box", "mode": "fixed", "budget": 64},
                   {"name": "prefix_hybrid64", "gate": "label", "mode": "fixed", "budget": 64}]
    result += [{"name": "deer64_raw095", "gate": "none", "mode": "confidence", "threshold": .95,
                "allowed_checkpoints": [64,128,256,512]},
               {"name": "deer_dense_raw095", "gate": "none", "mode": "confidence", "threshold": .95},
               {"name": "deer64_normalized095", "gate": "none", "mode": "confidence", "score": "normalized",
                "threshold": .95, "allowed_checkpoints": [64,128,256,512]}]
    return result


def gate_answer(record, policy, initial_threshold=.97):
    gate = policy.get("gate", "none")
    value = record.get("prefix_answer" if gate == "label" else "initial") if gate != "none" else None
    if value and value.get("answer") and value.get("confidence", -1) >= policy.get("gate_threshold", initial_threshold):
        return value
    return None


def wants_checkpoint(policy, thought_tokens):
    if policy.get("allowed_checkpoints") is not None and thought_tokens not in policy["allowed_checkpoints"]:
        return False
    mode = policy.get("mode", "full")
    if mode == "full":
        return False
    return mode != "fixed" or thought_tokens == policy["budget"]


def should_stop(probe, policy, previous_answer=None):
    if not probe["valid"]:
        return False
    mode = policy["mode"]
    if mode == "fixed":
        return True
    score = probe["raw_confidence"]
    if policy.get("score") == "normalized":
        score = max(probe["normalized_option_probs"])
    elif policy.get("score") == "margin":
        score = probe["margin"]
    if score < policy["threshold"]:
        return False
    return mode != "stable" or previous_answer == probe["answer"]


def replay_dense(record, policy, initial_threshold=.97):
    initial = gate_answer(record, policy, initial_threshold)
    overhead = record.get("preprocess_seconds", 0) + record.get("prefill_seconds", 0)
    if initial is not None:
        return {"answer": initial["answer"], "tokens": initial["tokens"], "probe_input_tokens": 0,
                "probe_calls": 0, "stage": "initial", "checkpoint": None,
                "estimated_seconds": overhead + initial.get("decode_seconds", 0)}
    calls = 0
    inputs = 0
    branch_seconds = 0
    previous_answer = None
    for cp in record["checkpoints"]:
        if not wants_checkpoint(policy, cp["thought_tokens"]):
            continue
        probe = cp["neutral"]
        calls += 1
        inputs += probe["input_tokens"]
        branch_seconds += probe["seconds"]
        stop = should_stop(probe, policy, previous_answer)
        previous_answer = probe["answer"] if probe["valid"] else None
        if stop:
            return {"answer": probe["answer"], "tokens": cp["total_tokens"] + calls,
                    "probe_input_tokens": inputs, "probe_calls": calls, "stage": "intermediate",
                    "checkpoint": cp["thought_tokens"],
                    "estimated_seconds": overhead + cp["main_decode_seconds"] + branch_seconds}
    return {"answer": record["final_answer"], "tokens": record["full_tokens"] + calls,
            "probe_input_tokens": inputs, "probe_calls": calls, "stage": "final", "checkpoint": None,
            "estimated_seconds": overhead + record["main_decode_seconds"] + branch_seconds}
