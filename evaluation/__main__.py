"""Score one model against a complete benchmark manifest."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .metrics import DSEC_TASKS, score_dsec, score_video_mcq


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
SAMPLE_COUNTS = {"dsec": 57, "star": 519, "mvbench": 3786}
STAR_SUBSET = Path(__file__).with_name("star_paper_sha256.json")


def star_paper_ids(samples):
    """Apply a fixed, model-informed development split without inspecting predictions."""
    doc = json.loads(STAR_SUBSET.read_bytes())
    hashes = doc["sample_sha256"]
    digest = hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()
    if digest != "2fcb69ab84b1500f63333b484bff7f5b6142b52cfcb33044da09e9185565f8b7":
        raise ValueError("STAR paper selection changed")
    allowed = set(hashes)
    chosen = {
        s["id"] for s in samples if hashlib.sha256(s["id"].encode("utf-8")).hexdigest() in allowed
    }
    sources = {s["source_sequence"] for s in samples if s["id"] in chosen}
    if len(chosen) != 415 or len(sources) != 255 or any(
        s["id"] not in chosen and s["source_sequence"] in sources for s in samples
    ):
        raise ValueError("STAR paper selection does not match the 415 questions from 255 videos")
    return chosen


def read_samples(path, key, version=None):
    """Match the exact annotation bytes used by inference, including counting masks."""
    expected = json.loads((DATASETS / "annotations.sha256.json").read_bytes())[key]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Annotation changed: expected {key} at {path}")
    doc = json.loads(raw)
    if version is not None and doc["version"] != version:
        raise ValueError(f"Expected {version} in {path}")
    samples = doc["samples"]
    if not samples or len({s["id"] for s in samples}) != len(samples):
        raise ValueError(f"Empty manifest or duplicate sample IDs in {path}")
    return samples


def predictions(path):
    with path.open(encoding="utf-8-sig") as source:
        if path.suffix.lower() == ".json":
            rows = json.load(source)
            if not isinstance(rows, list):
                raise ValueError("Prediction JSON must be an array of records")
            yield from rows
        else:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def index_outputs(samples, rows, tasks):
    expected = set()
    for sample in samples:
        ratios = [float(r) for r in sample["ratios"]]
        if not ratios or len(set(ratios)) != len(ratios) or not all(map(math.isfinite, ratios)):
            raise ValueError(f"Invalid or duplicate ratios for {sample['id']}")
        expected.update((sample["id"], ratio, task) for ratio in ratios for task in tasks)
    outputs = {}
    for row in rows:
        key = (row["sample_id"], float(row["ratio"]), row["task"])
        if key not in expected:
            raise ValueError(f"Unexpected prediction {key}")
        if key in outputs:
            raise ValueError(f"Duplicate prediction {key}")
        value = row["output"]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Expected text or null for {key}")
        outputs[key] = value or ""
    if len(outputs) != len(expected):
        missing = expected.difference(outputs)
        raise ValueError(f"Missing {len(missing)} predictions, including {min(missing)}")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="benchmark", required=True)
    for name in ("dsec", "star", "mvbench"):
        command = subcommands.add_parser(name)
        default_name = "questions_original.json" if name == "dsec" else "questions.json"
        command.set_defaults(question_key=f"{name}/{default_name}")
        command.add_argument("--questions", type=Path, default=DATASETS / name / default_name)
        command.add_argument("--predictions", type=Path, required=True)
        command.add_argument("--output", type=Path, help="New JSON file. Defaults to stdout.")
        if name == "dsec":
            command.add_argument("--gamma", type=Path)
            command.add_argument("--v0", type=Path)
    args = parser.parse_args()
    try:
        samples = read_samples(args.questions, args.question_key)
        if len(samples) != SAMPLE_COUNTS[args.benchmark]:
            raise ValueError(f"Expected {SAMPLE_COUNTS[args.benchmark]} {args.benchmark} samples")
        ratios = samples[0]["ratios"]
        if len(ratios) != 17 or any(s["ratios"] != ratios for s in samples):
            raise ValueError("Expected the same 17 brightness ratios for every question")
        tasks = DSEC_TASKS if args.benchmark == "dsec" else ("mcq",)
        outputs = index_outputs(samples, predictions(args.predictions), tasks)
        if args.benchmark == "dsec":
            gamma = read_samples(
                args.gamma or args.questions.with_name("gamma.json"), "dsec/gamma.json", "Gamma Counting"
            )
            v0 = read_samples(args.v0 or args.questions.with_name("v0.json"), "dsec/v0.json", "Counting v0")
            metrics = score_dsec(samples, outputs, gamma, v0)
        else:
            metrics = score_video_mcq(
                samples, outputs, mvbench=args.benchmark == "mvbench",
                paper_ids=star_paper_ids(samples) if args.benchmark == "star" else None,
            )
        text = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as target:
                target.write(text + "\n")
        else:
            print(text)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
