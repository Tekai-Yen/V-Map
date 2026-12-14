"""Pure routing decisions: answer, inspect a second sparse view, or use 32 frames."""
from round2_policy import replay_dense


def exit_confidence(record, result, policy):
    if result["stage"] == "initial":
        key = "prefix_answer" if policy.get("gate") == "label" else "initial"
        return (record.get(key) or {}).get("confidence", 0)
    if result["stage"] == "intermediate":
        cp = next(p for p in record["checkpoints"] if p["thought_tokens"] == result["checkpoint"])
        return cp["neutral"]["raw_confidence"]
    return 0.0


def candidates(protocol):
    result = [{"name": "always32", "family": "always32"}, {"name": "always8", "family": "always8"}]
    result += [{"name": f"confidence_{t}", "family": "confidence", "high": t}
               for t in protocol["confidence_only_thresholds"]]
    result += [{"name": f"agreement_{t}", "family": "agreement", "low": t}
               for t in protocol["agreement_thresholds"]]
    result += [{"name": f"conditional_{hi}_{lo}", "family": "conditional", "high": hi, "low": lo}
               for hi in protocol["conditional_high_thresholds"] for lo in protocol["conditional_agreement_thresholds"]]
    return result


def route(a, b, c, policy8, policy32, route_policy):
    """Returns only branches that would actually be evaluated online."""
    family = route_policy["family"]
    if family == "always32":
        return replay_dense(c, policy32), ["c"]
    pa = replay_dense(a, policy8)
    if family == "always8":
        return pa, ["a"]
    ca = exit_confidence(a, pa, policy8)
    if family in {"confidence", "conditional"} and pa["answer"] and ca >= route_policy["high"]:
        return pa, ["a"]
    if family == "confidence":
        return replay_dense(c, policy32), ["a", "c"]
    pb = replay_dense(b, policy8)
    cb = exit_confidence(b, pb, policy8)
    if pa["answer"] and pa["answer"] == pb["answer"] and min(ca, cb) >= route_policy["low"]:
        return pa, ["a", "b"]
    return replay_dense(c, policy32), ["a", "b", "c"]
