"""Export per-brightness DSEC results for one complete prediction file."""

import argparse
import csv
import sys
from pathlib import Path

from .__main__ import DATASETS, index_outputs, predictions, read_samples
from .metrics import DSEC_TASKS, score_dsec


DSEC_RATIOS = (0.05, 0.08, 0.1, 0.125, 0.2, 0.4, 0.5, 0.75, 1, 2, 3, 5, 7.5, 8, 10, 15, 20)


def breakdown(samples, outputs, gamma, v0):
    if len(samples) != 57:
        raise ValueError("Expected 57 clips with a common 17-level brightness grid")
    ratios = samples[0]["ratios"]
    if len(ratios) != 17 or any(s["ratios"] != ratios for s in samples):
        raise ValueError("Expected 57 clips with a common 17-level brightness grid")
    if len(set(ratios)) != 17:
        raise ValueError("Repeated brightness value")
    if tuple(ratios) != DSEC_RATIOS or any(
        type(r) not in (int, float) for s in samples for r in s["ratios"]
    ):
        raise ValueError("Expected the original DSEC brightness grid")
    # Validate the complete frozen snapshots before splitting them by exposure.
    totals = score_dsec(samples, outputs, gamma, v0)
    rows = []
    for ratio in ratios:
        def at_ratio(items):
            return [dict(item, ratios=[ratio]) for item in items]

        selection = {key: item for key, item in outputs.items() if key[1] == ratio}
        metrics = score_dsec(at_ratio(samples), selection, at_ratio(gamma), at_ratio(v0))
        for task, stats in metrics.items():
            rows.append({
                "brightness": ratio, "task": task,
                "correct": round(stats["acc"] * stats["n"]), "n": stats["n"],
                "accuracy": stats["acc"], "valid": stats.get("valid"), "mae": stats.get("mae")
            })
    for task, stats in totals.items():
        part = [row for row in rows if row["task"] == task]
        if (sum(row["n"] for row in part) != stats["n"]
                or sum(row["correct"] for row in part) != round(stats["acc"] * stats["n"])):
            raise ValueError(f"Brightness results disagree with the pooled score for {task}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASETS, help="Root containing dsec/")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New CSV file. Defaults to stdout.")
    args = parser.parse_args()
    try:
        root = args.data / "dsec"
        samples = read_samples(root / "questions_original.json", "dsec/questions_original.json")
        gamma = read_samples(root / "gamma.json", "dsec/gamma.json", "Gamma Counting")
        v0 = read_samples(root / "v0.json", "dsec/v0.json", "Counting v0")
        outputs = index_outputs(samples, predictions(args.predictions), DSEC_TASKS)
        rows = breakdown(samples, outputs, gamma, v0)

        def emit(stream):
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as target:
                emit(target)
        else:
            emit(sys.stdout)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
