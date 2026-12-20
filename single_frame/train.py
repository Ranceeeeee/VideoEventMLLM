"""Fit a fresh single-frame merger on the paired EventMLLM images."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from video_event.common import RATIOS, ROOT, check, digest, initialize, write
from video_event.fusion import FeatureMergerMLP, load_merger


# Both historical training logs list these validation settings. Training uses
# independent continuous draws, regardless of the validation grid.
LOGGED = (0.05, 0.1, 0.125, 0.2, 0.5, 0.8, 1.0, 1.25, 2.0, 5.0, 8.0, 10.0, 15.0)
SPLITS = {
    "train": (2241, "e2f83ad918c4f856aa6f6263b158206f19e4c36423a2935c6c9ae122c053f06d"),
    "val": (237, "89b3a447edac7c9b0d1dd58006818d3ac94f7327cdbc9f2cedf61578d1278f4b"),
}


def paired_paths(folder):
    """The audited release uses identical filenames, including extensions."""
    def files(name):
        return {
            p.name: p for p in (folder / name).iterdir()
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
        }

    rgb, events = files("RGB"), files("event")
    check(rgb and rgb.keys() == events.keys(), f"Missing or unpaired images in {folder}")
    pairs = [(rgb[name], events[name]) for name in sorted(rgb)]
    fingerprint = hashlib.sha256()
    for image, event in pairs:
        row = f"{image.name}\t{digest(image)}\t{digest(event)}\n"
        fingerprint.update(row.encode("utf-8"))
    return pairs, fingerprint.hexdigest()


def verified_data(root):
    data = {}
    for split, (count, expected) in SPLITS.items():
        pairs, actual = paired_paths(root / split)
        check(len(pairs) == count and actual == expected,
              f"{split} image inventory mismatch: {len(pairs)} pairs, SHA-256 {actual}")
        data[split] = pairs
    return data


def decode(batch):
    def rgb(path):
        with Image.open(path) as im:
            return im.convert("RGB")

    return tuple([rgb(path) for path in stream] for stream in zip(*batch))


def resize(image):
    return image.resize((336, 336), Image.Resampling.BICUBIC)


def expose(image, factor):
    # Per-channel saturation commutes with RGB/BGR permutation.
    pixels = cv2.convertScaleAbs(np.asarray(image), alpha=float(factor))
    return resize(Image.fromarray(pixels))


class FrozenFeatures:
    """Batch the three Qwen visual passes and the DINOv2 pass separately."""

    def __init__(self, external, scale):
        from torchvision import transforms
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = torch.device("cuda:0")
        self.width = {"3B": 2048, "7B": 3584}[scale]
        base = external / "qwen" / scale
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True, use_fast=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
        )
        check(model.config.hidden_size == self.width, "Incorrect Qwen scale")
        self.visual = model.model.visual.eval().requires_grad_(False)
        del model
        dino = external / "dinov2"
        self.dino = torch.hub.load(
            str(dino / "repo"), "dinov2_vitb14", source="local", pretrained=False
        )
        self.dino.load_state_dict(
            torch.load(dino / "dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True)
        )
        self.dino.to(self.device).eval().requires_grad_(False)
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def tokens(self, frames):
        batch = self.processor(
            text=[""] * len(frames), images=frames, padding=True, return_tensors="pt"
        )
        grid = batch.image_grid_thw
        check(grid.tolist() == [[1, 24, 24]] * len(frames), "Unexpected Qwen image grid")
        tokens = self.visual(
            batch.pixel_values.to(self.device, dtype=torch.bfloat16), grid.to(self.device)
        )
        return tokens.view(len(frames), 144, self.width).float()

    def light(self, frames):
        batch = torch.stack([self.normalize(frame) for frame in frames]).to(self.device)
        patches = self.dino(batch, is_training=True)["x_norm_patchtokens"]
        # The original merger averages runs of four consecutive flattened tokens.
        return patches.float().view(len(frames), 144, 4, 768).mean(dim=2)


@torch.no_grad()
def encode(engine, batch, factor=None):
    images, events = batch
    teacher = engine.tokens([resize(image) for image in images])
    varied = [
        expose(image, torch.empty(()).uniform_(0.1, 10.0).item() if factor is None else factor)
        for image in images
    ]
    light = engine.light(varied)
    student = (engine.tokens(varied), engine.tokens([resize(event) for event in events]), light)
    return student, teacher


def objective(merger, inputs, target):
    prediction = merger(*inputs)
    check(prediction.shape == target.shape, "Student and teacher shapes differ")
    loss = (prediction - target).square().mean()
    check(torch.isfinite(loss), "Non-finite single-frame loss")
    return loss


@torch.no_grad()
def validate(engine, merger, batches, ratios):
    merger.eval()
    scores = {}
    for ratio in ratios:
        # Match the historical equal weighting of batches, including the short last batch.
        losses = [objective(merger, *encode(engine, batch, ratio)).item() for batch in batches]
        scores[str(ratio)] = sum(losses) / len(losses)
    return {"validation": scores, "mean": sum(scores.values()) / len(scores)}


def fit(engine, data, args):
    batch_size = 2 if args.smoke else 32
    workers = 0 if args.smoke else 4
    epochs = 1 if args.smoke else 30
    ratios = LOGGED if args.grid == "logged13" else RATIOS
    if args.smoke:
        data = {split: pairs[:2] for split, pairs in data.items()}
        ratios = (ratios[0], 1.0, ratios[-1])
    loaders = {
        split: DataLoader(pairs, batch_size=batch_size, shuffle=split == "train",
                          num_workers=workers, collate_fn=decode)
        for split, pairs in data.items()
    }
    merger = FeatureMergerMLP(engine.width).to(engine.device)
    optimizer = torch.optim.Adam(merger.parameters(), lr=1e-4)
    output = args.output
    checkpoint = output / "best.pt"
    torch.save(merger.state_dict(), output / "init.pt")
    history = [{"epoch": 0, **validate(engine, merger, loaders["val"], ratios)}]
    write(output / "history.json", history)
    steps, best = 0, None
    for epoch in range(1, epochs + 1):
        merger.train()
        total = 0.0
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(merger, *encode(engine, batch))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(merger.parameters(), float("inf"), error_if_nonfinite=True)
            check(norm > 0, "No single-frame gradients")
            optimizer.step()
            total += loss.item()
            steps += 1
        row = {"epoch": epoch, "train": total / len(loaders["train"]),
               **validate(engine, merger, loaders["val"], ratios)}
        # Epoch zero is diagnostic only. Keep the earliest strict minimum.
        if best is None or row["mean"] < best["mean"]:
            torch.save(merger.state_dict(), checkpoint)
            best = row
        history.append(row)
        write(output / "history.json", history)
        print(json.dumps(row), flush=True)

    check(steps == (1 if args.smoke else 2130), "Unexpected single-frame step count")
    restored = load_merger(checkpoint, engine.width)
    check(all(torch.isfinite(p).all() for p in restored.parameters()), "Non-finite checkpoint")
    report = dict(
        stage="single_frame", scale=args.scale, seed=args.seed, smoke=args.smoke, steps=steps,
        batch_size=batch_size, epochs=epochs, workers=workers, lr=1e-4, validation_ratios=ratios,
        images=SPLITS, best_epoch=best["epoch"], best_mean=best["mean"],
        checkpoint=checkpoint.name, sha256=digest(checkpoint), init_sha256=digest(output / "init.pt"),
    )
    write(output / "complete.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "EventMLLM")
    parser.add_argument("--external", type=Path, default=ROOT / "external")
    parser.add_argument("--check-only", action="store_true", help="Hash both image splits on CPU")
    parser.add_argument("--scale", choices=["3B", "7B"])
    parser.add_argument("--grid", choices=["logged13", "packaged17"], default="logged13")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, help="Fresh directory for this scale")
    args = parser.parse_args()
    if not args.check_only and (not args.output or not args.scale):
        parser.error("--scale and --output are required for training")
    check(0 <= args.seed < 2**32, "Use a 32-bit unsigned seed")
    data = verified_data(args.data)
    if args.check_only:
        print(json.dumps(SPLITS))
        return
    initialize(args)
    fit(FrozenFeatures(args.external, args.scale), data, args)


if __name__ == "__main__":
    main()
