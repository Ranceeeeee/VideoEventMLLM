"""Shared experiment settings, image transforms and output isolation."""

import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import torch

RATIOS = (0.05, 0.08, 0.1, 0.125, 0.2, 0.4, 0.5, 0.75, 1.0, 2.0, 3.0, 5.0, 7.5, 8.0, 10.0, 15.0, 20.0)
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def annotation(data, key):
    expected = read(ROOT / "datasets" / "annotations.sha256.json")
    path = data / key
    check(digest(path) == expected[key], f"Annotation changed: {key}")
    return read(path)


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
        return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_frame(path):
    with Image.open(path) as im:
        return im.convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)


def brightness(frames, ratio):
    return [ImageEnhance.Brightness(frame).enhance(float(ratio)) for frame in frames]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def single_frame_input(root, scale, smoke):
    """Validate a completed single-frame run before starting video training."""
    folder = root / scale
    path = folder / "best.pt"
    record = read(folder / "complete.json")
    short = record.get("smoke")
    seed = record.get("seed")
    check(
        record.get("stage") == "single_frame"
        and record.get("scale") == scale
        and type(seed) is int and 0 <= seed < 2**32
        and type(short) is bool
        and type(record.get("steps")) is int
        and record["steps"] == (1 if short else 2130),
        f"Invalid {scale} single-frame completion record in {folder}",
    )
    check(smoke or not short, "Full video training requires full single-frame training")
    check(digest(path) == record.get("sha256"), f"Single-frame checkpoint changed: {path}")
    return path, {k: record[k] for k in ("stage", "scale", "seed", "smoke", "steps", "sha256")}


def single_frame_option(parser):
    parser.add_argument(
        "--single-frame-root", type=Path,
        help="Use <root>/<scale>/best.pt and complete.json from single_frame.train",
    )


def initialize(args):
    check(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Select exactly one GPU with CUDA_VISIBLE_DEVICES.",
    )
    check(
        not os.environ.get("WORLD_SIZE") or int(os.environ["WORLD_SIZE"]) == 1,
        "Run one process on a single GPU.",
    )
    torch.set_num_threads(4)
    seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["device_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    write(args.output / "run.json", settings)


def common_options(parser):
    parser.add_argument("--scale", choices=["3B", "7B"], required=True)
    parser.add_argument("--external", type=Path, default=ROOT / "external")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for this invocation")
    parser.add_argument(
        "--smoke", action="store_true", help="Exercise the real path with a small workload"
    )
