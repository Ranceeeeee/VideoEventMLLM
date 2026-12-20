"""Run both scales in dependency order, keeping each stage in a fresh process."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .common import ROOT, check, digest, read, single_frame_input, single_frame_option, write


def export_file(source, destination, expected):
    check(digest(source) == expected, f"Unexpected checkpoint at {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    # Only the newly trained files in this run are linked. All stage folders are immutable thereafter.
    os.link(source, destination)


def run(args):
    output = args.output.resolve()
    weights = output / "weights"
    warmstart = []
    if args.single_frame_root is not None:
        # Catch a missing 7B initialization before running the entire 3B branch.
        for scale in ("3B", "7B"):
            single_frame_input(args.single_frame_root, scale, args.smoke)
        warmstart = ["--single-frame-root", str(args.single_frame_root.resolve())]
    output.mkdir(parents=True, exist_ok=False)
    common = ["--data", str(args.data.resolve()), "--external", str(args.external.resolve())]
    if args.smoke:
        common.append("--smoke")
    history = []

    def stage(name, module, scale, *extra):
        dest = output / name
        cmd = [
            sys.executable,
            "-m",
            f"video_event.{module}",
            "--scale",
            scale,
            "--output",
            str(dest),
            *common,
            *extra,
        ]
        subprocess.run(cmd, check=True)
        record = read(dest / "complete.json")
        history.append({"stage": name, "result": record})
        write(output / "history.json", history)
        return dest, record

    for scale in ("3B", "7B"):
        base = weights / scale
        seed = ["--seed", str(args.seed)]
        heads = {}
        for objective in ("stage1", "strong", "medium") if scale == "3B" else ("stage1", "strong"):
            initial = warmstart if objective == "stage1" else ["--initial", str(heads["stage1"])]
            folder, record = stage(
                f"{scale}/{objective}", "train_alignment", scale, *seed, "--stage", objective, *initial
            )
            heads[objective] = folder / record["checkpoint"]
            name = "stage1.pt" if objective == "stage1" else f"kl_{objective}.pt"
            export_file(heads[objective], base / name, record["sha256"])
        gate = weights / "shared" / "exposure_gate.pt"
        if scale == "3B":
            folder, record = stage(
                "shared_gate",
                "train_gate",
                "3B",
                "--stage1",
                str(heads["stage1"]),
                "--medium",
                str(heads["medium"]),
                "--seed",
                "20261008" if args.seed == 42 else "43",
            )
            export_file(folder / "normal_balanced" / "best.pt", gate, record["sha256"])
        sources = {
            file.relative_to(weights).as_posix(): digest(file) for file in [base / "kl_strong.pt", gate]
        }
        write(base / "inputs.json", dict(files=sources, seed=args.seed, smoke=args.smoke))
        folder, record = stage(f"{scale}/mixed", "train_lora", scale, *seed, "--weights", str(weights))
        check(
            record["gate_sha256"] == digest(gate)
            and record["merger_sha256"] == digest(base / "kl_strong.pt"),
            "Training and export weights differ",
        )
        model = base / "lora" / "adapter_model.safetensors"
        config = base / "lora" / "adapter_config.json"
        for path, key in ((model, "adapter_sha256"), (config, "config_sha256")):
            export_file(folder / "lora" / path.name, path, record[key])
        files = {
            path.relative_to(weights).as_posix(): dict(sha256=digest(path))
            for path in (gate, base / "kl_strong.pt", model, config)
        }
        write(base / "export.json", dict(files=files, scale=scale, seed=args.seed, smoke=args.smoke))
        folder, record = stage(
            f"{scale}/dsec", "infer", scale, "--weights", str(weights), "--arm", "ours"
        )
        predictions = folder / "predictions.jsonl"
        check(record["sha256"] == digest(predictions), "Prediction file changed")
        if not args.smoke:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation",
                    "dsec",
                    "--questions",
                    str(args.data / "dsec" / "questions_original.json"),
                    "--predictions",
                    str(predictions),
                    "--output",
                    str(folder / "scores.json"),
                ],
                check=True,
            )
    write(output / "complete.json", dict(seed=args.seed, smoke=args.smoke, stages=len(history)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    single_frame_option(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43], default=42)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets")
    parser.add_argument("--external", type=Path, default=ROOT / "external")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
