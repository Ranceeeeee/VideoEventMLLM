"""Stage 1 reconstruction and Stage 2 temporal relation distillation."""

import argparse
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from .common import (
    RATIOS,
    ROOT,
    read,
    brightness,
    check,
    common_options,
    digest,
    initialize,
    annotation,
    read_frame,
    single_frame_input,
    single_frame_option,
    write,
)
from .model import Encoder

# Calibrated once on training features and frozen across the two training runs.
KL_WEIGHT = {
    ("3B", "strong"): 0.42686905723726426,
    ("3B", "medium"): 0.12806071717117928,
    ("7B", "strong"): 0.4268691,
}


def relations(x):
    frames = F.normalize(x.float().mean(dim=1), dim=-1, eps=1e-8)
    matrix = frames @ frames.T
    mask = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    return F.log_softmax(matrix[mask].reshape(len(x), -1) / 0.005, dim=-1)


def alignment_loss(student, teacher, weight):
    teacher = teacher.detach()
    mse = (student - teacher).square().mean()
    if not weight:
        return mse
    target = relations(teacher)
    kl = (target.exp() * (target - relations(student))).sum(-1).mean()
    return mse + weight * kl


def pair(data, row, indices=range(12)):
    check(len(row["rgb"]) == len(row["event"]) == 12, "Training clip must contain 12 paired frames")
    return tuple([read_frame(data / row[k][i]) for i in indices] for k in ("rgb", "event"))


def training_data(root):
    rows = annotation(root, "training/training_samples.json")
    for split, n in (("train", 900), ("val", 108)):
        check(len(rows[split]) == n, "Unexpected split size")
    check(len({r["id"] for r in rows["train"] + rows["val"]}) == 1008, "Duplicate clip")
    return rows


def features(engine, data, row, ratio):
    rgb, event = pair(data, row)
    low = brightness(rgb, ratio)
    teacher = engine.image_tokens(rgb)
    event_tokens = engine.image_tokens(event)
    inputs = (
        teacher if ratio == 1 else engine.image_tokens(low),
        event_tokens,
        engine.illumination(low),
    )
    return inputs, teacher


@torch.no_grad()
def validation(engine, data, examples, weight, smoke):
    engine.merger.eval()
    report = {}
    for ratio in [1.0] if smoke else RATIOS:
        losses = []
        for row in examples[:1] if smoke else examples:
            inputs, teacher = features(engine, data, row, ratio)
            student = engine.merger(*inputs)
            error = student - teacher
            delta = (
                sum(
                    ((student[lag:] - student[:-lag]) - (teacher[lag:] - teacher[:-lag])).square().mean()
                    for lag in (1, 2, 4)
                )
                / 3
            )
            losses.append(
                dict(
                    loss=float(alignment_loss(student, teacher, weight)),
                    frame_mse=float(error.square().mean()),
                    delta_mse=float(delta),
                )
            )
        report[str(ratio)] = {k: sum(row[k] for row in losses) / len(losses) for k in losses[0]}
    return report


def checked_head(path, scale, stage, seed, smoke, parent_sha=None):
    """Identify a released head, a completed alignment run or its pipeline export."""
    sha = digest(path)
    run = {42: "paper", 43: "seed43"}[seed]
    files = read(ROOT / "checkpoints" / "manifest.json")["files"]
    name = "stage1.pt" if stage == "stage1" else f"kl_{stage}.pt"
    if sha == files[f"{run}/{scale}/{name}"]["sha256"]:
        if parent_sha is not None:
            check(parent_sha == files[f"{run}/{scale}/stage1.pt"]["sha256"],
                  "Released Medium requires its original Stage 1")
        return sha
    check(not any(item["sha256"] == sha for item in files.values()),
          f"Wrong released head for {run}/{scale}/{name}")
    exported = path.parent / "alignment.json"
    if exported.is_file():
        record = read(exported).get(stage, {})
    else:
        marker = path.parent / "complete.json"
        check(marker.is_file(), f"Missing alignment record for {path}")
        record = read(marker)
    steps = record.get("steps")
    check(
        record.get("sha256") == sha and record.get("scale") == scale
        and record.get("seed") == seed and record.get("stage") == stage
        and (steps == 900 or (smoke and steps == 1))
        and record.get("checkpoint") == ("epoch06.pt" if steps == 900 else "epoch01.pt")
        and record.get("kl_weight") == KL_WEIGHT.get((scale, stage), 0.0)
        and (parent_sha is None or record.get("initial_sha256") == parent_sha),
        f"Incorrect {scale} {stage} checkpoint, seed, budget or parent: {path}",
    )
    return sha


def train(args):
    check(
        (args.stage == "stage1") == (args.initial is None),
        "Provide --initial Stage 1 weights only for temporal training",
    )
    check(args.stage != "medium" or args.scale == "3B", "The shared gate uses the 3B medium checkpoint")
    check(
        args.stage == "stage1" or args.single_frame_root is None,
        "Use --single-frame-root only for stage1. Temporal training requires --initial.",
    )
    source = None
    initial = args.initial or args.external / "eventmllm" / args.scale / "best.pt"
    if args.single_frame_root is not None:
        initial, source = single_frame_input(args.single_frame_root, args.scale, args.smoke)
        expected = source["sha256"]
    elif args.stage == "stage1":
        expected = read(ROOT / "external" / "sha256.json")[f"eventmllm/{args.scale}/best.pt"]
    else:
        expected = checked_head(initial, args.scale, "stage1", args.seed, args.smoke)
    check(digest(initial) == expected, "Incorrect initialization")
    initialize(args)
    weight = KL_WEIGHT.get((args.scale, args.stage), 0.0)
    rows = training_data(args.data)
    engine = Encoder(args.external, args.scale, initial)
    merger = engine.merger.requires_grad_(True)
    optimizer = torch.optim.Adam(merger.parameters(), lr=1e-4)
    steps = 0
    best = float("inf")
    for epoch in range(1, 2 if args.smoke else 7):
        order = list(range(len(rows["train"])))
        random.Random(args.seed + epoch).shuffle(order)
        rng = random.Random(args.seed * 1000 + epoch)
        if args.smoke:
            order = order[:2]
        merger.train()
        for start in range(0, len(order), 6):
            batch = order[start : start + 6]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                inputs, y = features(engine, args.data, rows["train"][i], rng.choice(RATIOS))
                loss = alignment_loss(merger(*inputs), y, weight)
                check(torch.isfinite(loss), "Non-finite alignment loss")
                (loss / len(batch)).backward()
            norm = torch.nn.utils.clip_grad_norm_(merger.parameters(), 1.0, error_if_nonfinite=True)
            check(norm > 0, "No merger gradients")
            optimizer.step()
            steps += 1
            print(epoch, steps, float(loss.detach()), flush=True)
        path = args.output / f"epoch{epoch:02d}.pt"
        torch.save(merger.state_dict(), path)
        with torch.no_grad():
            before = merger(*inputs)
            merger.load_state_dict(
                torch.load(path, map_location=engine.device, weights_only=True), strict=True
            )
            check(torch.equal(before, merger(*inputs)), "Reload changed merger outputs")
        metrics = validation(engine, args.data, rows["val"], weight, args.smoke)
        if args.stage == "stage1":
            score = sum(r["frame_mse"] + 0.25 * r["delta_mse"] for r in metrics.values()) / len(metrics)
            if score < best:
                best = score
                write(args.output / "best.json", dict(checkpoint=path.name, score=best))
        write(path.with_suffix(".json"), dict(step=steps, validation_loss=metrics, sha256=digest(path)))
    check(steps == (1 if args.smoke else 900), "Wrong update count")
    write(
        args.output / "complete.json",
        dict(
            steps=steps,
            stage=args.stage,
            scale=args.scale,
            seed=args.seed,
            kl_weight=weight,
            initial_sha256=expected,
            single_frame=source,
            checkpoint=path.name,
            sha256=digest(path),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    single_frame_option(parser)
    parser.add_argument("--stage", required=True, choices=["stage1", "medium", "strong"])
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seed", type=int, choices=[42, 43], default=42)
    train(parser.parse_args())
