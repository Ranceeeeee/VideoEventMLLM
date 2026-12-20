"""Validate the local base models and DINO source tree before running experiment code."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--scale", choices=("3B", "7B"))
    parser.add_argument("--mode", choices=("native", "ours", "training"), default="training")
    args = parser.parse_args()
    records = json.loads(Path(__file__).with_name("sha256.json").read_text(encoding="utf8"))
    count = 0
    for name, expected in records.items():
        if args.scale and not (name.startswith("dinov2/") or f"/{args.scale}/" in name):
            continue
        if args.mode == "native" and not name.startswith("qwen/"):
            continue
        if args.mode != "training" and name.startswith("eventmllm/"):
            continue
        path = args.root / name
        value = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                value.update(block)
        if value.hexdigest() != expected:
            raise ValueError(f"External dependency mismatch: {name}")
        count += 1
    print(f"Matched {count} reference files.")


if __name__ == "__main__":
    main()
