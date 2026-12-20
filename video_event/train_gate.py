"""Fit the shared 3B exposure gate from two frozen projection heads."""

import argparse
from pathlib import Path
import torch
from .common import ROOT, RATIOS, brightness, check, common_options, digest, initialize, read, write
from .model import Encoder
from .fusion import FrameGate, gate_inputs, load_gate, load_merger
from .train_alignment import pair, training_data

TRAIN_RATIOS = (0.05, 0.2, 0.75, 1.0, 2.0, 5.0, 20.0)


def coefficients(rgb, teacher, outputs):
    # The full patch-wise error for any scalar gate is a*g^2 + 2*b*g + c.
    error = rgb - teacher
    deltas = [z - rgb for z in outputs]
    a = sum(d.square().mean((1, 2)) for d in deltas) / 2
    b = sum((d * error).mean((1, 2)) for d in deltas) / 2
    c = error.square().mean((1, 2))
    return a, b, c


@torch.no_grad()
def collect(engine, stage1, data, rows, split, smoke):
    train = split == "train"
    indices = [2 * i + i % 2 for i in range(450)] if train else list(range(108))
    records = []
    for index in indices[:1] if smoke else indices:
        # In the 12-frame sequence, slots 2 and 9 have source offsets 7 and 30.
        rgb, event = pair(data, rows[index], (2, 9))
        teacher = engine.image_tokens(rgb)
        motion = engine.image_tokens(event)
        for ratio in TRAIN_RATIOS if train else RATIOS:
            low = brightness(rgb, ratio)
            tokens = teacher if ratio == 1 else engine.image_tokens(low)
            dino = engine.illumination(low)
            outputs = [model(tokens, motion, dino) for model in (stage1, engine.merger)]
            a, b, c = coefficients(tokens, teacher, outputs)
            for g in (0.0, 0.25, 0.5, 0.75, 1.0):
                direct = (
                    sum((tokens + g * (z - tokens) - teacher).square().mean((1, 2)) for z in outputs) / 2
                )
                torch.testing.assert_close(direct, a * g * g + 2 * b * g + c, rtol=2e-4, atol=2e-6)
            records.append(
                dict(
                    x=gate_inputs(low, dino),
                    a=a,
                    b=b,
                    c=c,
                    ratio=torch.full((2,), ratio, device=tokens.device),
                )
            )
    return {k: torch.cat([r[k] for r in records]) for k in records[0]}


def groups(ratio):
    return [ratio == 1, (ratio >= 0.75) & (ratio <= 2) & (ratio != 1), (ratio < 0.75) | (ratio > 2)]


def objective(model, z, balanced):
    g = model(z["x"])
    err = z["a"] * g.square() + 2 * z["b"] * g + z["c"]
    if not balanced:
        return err.mean()
    return sum(w * err[m].mean() for w, m in zip((0.4, 0.2, 0.4), groups(z["ratio"])))


def fit(args, train, val, arm):
    torch.manual_seed(args.seed)
    device = train["x"].device
    model = FrameGate().to(device)
    model.center.copy_(train["x"].mean(0))
    model.scale.copy_(train["x"].std(0).clamp_min(0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = float("inf")
    pools = [torch.where(mask)[0] for mask in groups(train["ratio"])]
    dest = args.output / arm
    dest.mkdir()
    for epoch in range(1, 2 if args.smoke else 61):
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        model.train()
        for _ in range(13):
            indices = torch.cat(
                [
                    pool[torch.randint(len(pool), (n,), device=device, generator=generator)]
                    for pool, n in zip(pools, (72, 144, 288))
                ]
            )
            loss = objective(model, {k: v[indices] for k, v in train.items()}, arm == "normal_balanced")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(objective(model, val, True))
        if score < best:
            best = score
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    arm=arm,
                    epoch=epoch,
                    supported_base_sha256=args.bases,
                    base_sha256=args.bases[1],
                ),
                dest / "best.pt",
            )
    reloaded = FrameGate().to(device)
    reloaded.load_state_dict(torch.load(dest / "best.pt", weights_only=True)["state_dict"])
    with torch.no_grad():
        check(float(objective(reloaded, val, True)) == best, "Gate reload mismatch")
    return best


def validate_bases(args):
    files = read(ROOT / "checkpoints" / "manifest.json")["files"]
    for run, seed in (("paper", 20261008), ("seed43", 43)):
        known = [files[f"{run}/3B/{name}.pt"]["sha256"] for name in ("stage1", "kl_medium")]
        if args.bases == known and args.seed == seed:
            return
    a, b = (read(path.parent / "complete.json") for path in (args.stage1, args.medium))
    check(
        [a["sha256"], b["sha256"]] == args.bases
        and b["initial_sha256"] == a["sha256"]
        and a["scale"] == b["scale"] == "3B"
        and a["seed"] == b["seed"] == (42 if args.seed == 20261008 else args.seed)
        and a["stage"] == "stage1"
        and b["stage"] == "medium"
        and (args.smoke or a["steps"] == b["steps"] == 900),
        "Incorrect exposure gate training inputs",
    )


def train_gate(args):
    check(args.scale == "3B", "The gate is shared across scales. Fit it once on 3B.")
    initialize(args)
    args.bases = [digest(args.stage1), digest(args.medium)]
    check(len(set(args.bases)) == 2, "Two distinct gate bases are required")
    validate_bases(args)
    engine = Encoder(args.external, "3B", args.medium)
    stage1 = load_merger(args.stage1, 2048).cuda()
    data = {
        split: collect(engine, stage1, args.data, items, split, args.smoke)
        for split, items in training_data(args.data).items()
        if split in ("train", "val")
    }
    if not args.smoke:
        check(len(data["train"]["x"]) == 6300 and len(data["val"]["x"]) == 3672, "Gate split mismatch")
    scores = {arm: fit(args, data["train"], data["val"], arm) for arm in ("uniform", "normal_balanced")}
    write(
        args.output / "selection.json",
        dict(
            lowest_validation_loss=min(scores, key=scores.get),
            protocol_arm="normal_balanced",
            scores=scores,
        ),
    )
    path = args.output / "normal_balanced" / "best.pt"
    load_gate(path)
    write(
        args.output / "complete.json",
        dict(validation=scores, sha256=digest(path), training_bases=args.bases),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--medium", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261008)
    train_gate(parser.parse_args())
