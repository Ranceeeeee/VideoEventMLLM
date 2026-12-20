"""Metrics on one model's complete set of predictions."""

from collections import defaultdict

from .parsers import parse_counts, parse_options


DSEC_TASKS = ("counting", "mcq", "spatial", "temporal_comparison")


def counting_metrics(samples, counts):
    """Score each enabled category and the exact match across enabled categories."""
    correct = joint_correct = total = joint_total = valid = error = 0
    for sample in samples:
        mask = sample.get("category_enabled", [True] * 3)
        if len(mask) != 3 or any(type(flag) is not bool for flag in mask):
            raise ValueError(f"Invalid counting mask for {sample['id']}")
        indices = [i for i, flag in enumerate(mask) if flag]
        if not sample["enabled"] or not indices:
            continue
        truth = sample["gt"]
        if len(truth) != 3 or any(type(x) is not int or x < 0 for x in truth):
            raise ValueError(f"Invalid counting target for {sample['id']}")
        for ratio in sample["ratios"]:
            total += len(indices)
            joint_total += 1
            pred = counts[sample["id"], float(ratio)]
            if pred is None:
                continue
            errors = [abs(pred[i] - truth[i]) for i in indices]
            valid += len(errors)
            error += sum(errors)
            correct += errors.count(0)
            joint_correct += int(not any(errors))

    if not total:
        raise ValueError("Counting selection has no enabled categories")
    return {
        "acc": correct / total,
        "mae": error / valid if valid else None,
        "n": total,
        "valid": valid,
        "joint_acc": joint_correct / joint_total,
        "joint_n": joint_total,
    }


def dsec_options(samples, outputs, task):
    correct = total = 0
    f1 = 0.0
    for sample in samples:
        question = sample["questions"][task]
        if not sample.get("enabled", True) or not question.get("enabled", True):
            continue
        truth = parse_options(",".join(question["gt"]))
        for ratio in sample["ratios"]:
            pred = parse_options(outputs[sample["id"], float(ratio), task])
            total += 1
            correct += int(pred == truth)
            denom = len(pred) + len(truth)
            f1 += 2 * len(pred & truth) / denom if denom else 1.0
    if not total:
        raise ValueError(f"No enabled questions for {task}")
    return {"n": total, "correct": correct, "acc": correct / total, "f1": f1 / total}


def score_dsec(samples, outputs, gamma, v0):
    # Gamma and v0 have their own frozen targets as well as category masks.
    counts = {
        (sample_id, ratio): parse_counts(text)
        for (sample_id, ratio, task), text in outputs.items()
        if task == "counting"
    }
    full = [
        {
            "id": sample["id"],
            "ratios": sample["ratios"],
            "enabled": True,
            "gt": sample["questions"]["counting"]["gt"],
        }
        for sample in samples
    ]
    result = {"all57": counting_metrics(full, counts)}
    for name, snapshot in (("gamma", gamma), ("v0", v0)):
        keys = [(s["id"], float(r)) for s in snapshot for r in s["ratios"]]
        if len(keys) != len(counts) or set(keys) != set(counts):
            raise ValueError(f"Question and {name} sample/brightness keys differ")
        if any("category_enabled" not in s for s in snapshot):
            raise ValueError(f"Missing category mask in {name}")
        result[name] = counting_metrics(snapshot, counts)
    for task in DSEC_TASKS[1:]:
        result[task] = dsec_options(samples, outputs, task)
    return result


def aggregate(rows):
    grouped = defaultdict(list)
    for sample, _, correct in rows:
        grouped[sample["group"]].append(correct)
    per_task = {
        name: {"correct": sum(values), "n": len(values), "acc": sum(values) / len(values)}
        for name, values in sorted(grouped.items())
    }
    total = sum(task["correct"] for task in per_task.values())
    return {
        "qa": len({s["id"] for s, _, _ in rows}),
        "source_videos": len({s["source_sequence"] for s, _, _ in rows}),
        "answers": len(rows),
        "correct": total,
        "acc": total / len(rows),
        "macro_acc": sum(task["acc"] for task in per_task.values()) / len(per_task),
        "per_task": per_task,
    }


def score_video_mcq(samples, outputs, *, mvbench, paper_ids=None):
    """Micro and task-macro accuracy, with source counts independent of brightness."""
    rows = []
    by_ratio = defaultdict(list)
    by_split = defaultdict(list)
    for sample in samples:
        truth = set(sample["questions"]["mcq"]["gt"])
        if mvbench:
            overlap = sample["known_star_trainval_overlap"]
            split = "known_instruction_overlap" if overlap else "no_known_instruction_overlap"
        else:
            split = "additional_qa" if sample.get("added_in_expansion") else "original324"
        for ratio in sample["ratios"]:
            output = outputs[sample["id"], float(ratio), "mcq"]
            correct = int(parse_options(output, mvbench=mvbench) == truth)
            row = (sample, ratio, correct)
            rows.append(row)
            by_ratio[float(ratio)].append(row)
            by_split[split].append(row)
            if not mvbench and paper_ids is not None and sample["id"] in paper_ids:
                by_split["paper_selected415"].append(row)
    return {
        "overall": aggregate(rows),
        "by_brightness": {str(k): aggregate(v) for k, v in sorted(by_ratio.items())},
        **{k: aggregate(v) for k, v in by_split.items()},
    }
