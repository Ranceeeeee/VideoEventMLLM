"""Run both scales in dependency order, keeping each stage in a fresh process."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .common import GATE_SEEDS, ROOT, check, digest, read, single_frame_input, single_frame_option, write
from .fusion import load_gate


def export_file(source, destination, expected):
    check(digest(source) == expected, f"Unexpected checkpoint at {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    # Only the newly trained files in this run are linked. All stage folders are immutable thereafter.
    os.link(source, destination)


def released_gate(path, seed):
    """Validate the historical fit independently of any newly trained heads."""
    run = {42: "paper", 43: "seed43"}[seed]
    files = read(ROOT / "checkpoints" / "manifest.json")["files"]
    checksum = files[f"{run}/shared/exposure_gate.pt"]["sha256"]
    check(digest(path) == checksum, f"Expected the released {run} exposure gate")
    bases = [files[f"{run}/3B/{head}.pt"]["sha256"] for head in ("stage1", "kl_medium")]
    load_gate(path, expected_bases=bases)
    return dict(source="released", run=run, seed=GATE_SEEDS[seed],
                sha256=checksum, training_bases=bases, arm="normal_balanced")


def run(args):
    output = args.output.resolve()
    weights = output / "weights"
    pretrained = getattr(args, "pretrained_gate", None)
    if pretrained is not None:
        gate_record = released_gate(pretrained, args.seed)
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

    gate = weights / "shared" / "exposure_gate.pt"
    if pretrained is not None:
        gate.parent.mkdir(parents=True)
        shutil.copyfile(pretrained, gate)
        check(digest(gate) == gate_record["sha256"], "Gate changed during copy")
        write(gate.parent / "gate_source.json", gate_record)
    for scale in ("3B", "7B"):
        base = weights / scale
        seed = ["--seed", str(args.seed)]
        heads, records = {}, {}
        fit_gate = scale == "3B" and pretrained is None
        for objective in ("stage1", "strong", "medium") if fit_gate else ("stage1", "strong"):
            initial = warmstart if objective == "stage1" else ["--initial", str(heads["stage1"])]
            folder, record = stage(
                f"{scale}/{objective}", "train_alignment", scale, *seed, "--stage", objective, *initial
            )
            heads[objective] = folder / record["checkpoint"]
            check(
                record["scale"] == scale and record["stage"] == objective
                and record["seed"] == args.seed
                and record["steps"] == (1 if args.smoke else 900)
                and record["checkpoint"] == ("epoch01.pt" if args.smoke else "epoch06.pt")
                and (objective == "stage1" or record["initial_sha256"] == records["stage1"]["sha256"]),
                f"Unexpected {scale} {objective} training handoff",
            )
            records[objective] = record
            name = "stage1.pt" if objective == "stage1" else f"kl_{objective}.pt"
            export_file(heads[objective], base / name, record["sha256"])
        write(base / "alignment.json", records)
        if fit_gate:
            folder, record = stage(
                "shared_gate",
                "train_gate",
                "3B",
                "--stage1",
                str(heads["stage1"]),
                "--medium",
                str(heads["medium"]),
                "--seed",
                str(GATE_SEEDS[args.seed]),
            )
            bases = [records[key]["sha256"] for key in ("stage1", "medium")]
            check(record["training_bases"] == bases and record["seed"] == GATE_SEEDS[args.seed]
                  and record["arm"] == "normal_balanced" and record["smoke"] == args.smoke,
                  "Gate training inputs differ from this run")
            export_file(folder / "normal_balanced" / "best.pt", gate, record["sha256"])
            gate_record = dict(source="trained", **record)
            write(gate.parent / "gate_source.json", gate_record)
        check(digest(gate) == gate_record["sha256"], "Shared gate changed between stages")
        check(digest(base / "kl_strong.pt") == records["strong"]["sha256"], "Strong head changed")
        sources = {
            file.relative_to(weights).as_posix(): digest(file) for file in [base / "kl_strong.pt", gate]
        }
        write(base / "inputs.json", dict(files=sources, seed=args.seed, smoke=args.smoke))
        folder, record = stage(f"{scale}/mixed", "train_lora", scale, *seed, "--weights", str(weights))
        check(
            record["gate_sha256"] == gate_record["sha256"] == digest(gate)
            and record["merger_sha256"] == records["strong"]["sha256"] == digest(base / "kl_strong.pt"),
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
        binding = read(folder / "binding.json")
        check(
            binding["arm"] == "ours" and binding["scale"] == scale and binding["seed"] == 0
            and binding["weights"] == {name: entry["sha256"] for name, entry in files.items()},
            f"{scale} inference did not use the exported Strong, gate and LoRA",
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
    write(output / "complete.json", dict(seed=args.seed, smoke=args.smoke, stages=len(history),
                                         gate_source=gate_record["source"], gate_sha256=gate_record["sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    single_frame_option(parser)
    parser.add_argument("--pretrained-gate", type=Path,
                        help="Reuse the matching released gate and skip 3B Medium and gate fitting")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43], default=42)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets")
    parser.add_argument("--external", type=Path, default=ROOT / "external")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
