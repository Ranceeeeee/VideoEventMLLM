"""Validate released model bundles using the standard library."""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_files(variant):
    paths = {variant[key] for key in ("merger", "gate") if variant[key] is not None}
    if variant["lora"] is not None:
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            paths.add(f"{variant['lora']}/{filename}")
    return paths


def validate_manifest(manifest):
    if manifest["version"] != 1:
        raise ValueError("Unsupported checkpoint manifest version")
    files = manifest["files"]
    variants = manifest["variants"]
    if not files or not variants:
        raise ValueError("Empty checkpoint manifest")
    for name, record in files.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or str(path) != name
                or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)):
            raise ValueError(f"Invalid artifact path: {name}")
        if not re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) or record["bytes"] <= 0:
            raise ValueError(f"Invalid file record: {name}")
    for name, variant in variants.items():
        required = required_files(variant)
        if not required or not required.issubset(files):
            raise ValueError(f"Incomplete checkpoint binding: {name}")


def verify(root, manifest, variant=None):
    validate_manifest(manifest)
    files = manifest["files"]
    selected = required_files(manifest["variants"][variant]) if variant else set(files)
    root = root.resolve()
    for name in sorted(selected):
        path = root / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected a regular file at {path}")
        if path.stat().st_size != files[name]["bytes"] or sha256(path) != files[name]["sha256"]:
            raise ValueError(f"Checksum or length mismatch: {name}")
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing the downloaded checkpoint folders")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--variant", help="Verify one inference bundle, e.g. paper/3B")
    mode.add_argument("--manifest-only", action="store_true", help="Check the index without weight files")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    if args.manifest_only:
        validate_manifest(manifest)
        print(f"Index validated: {len(manifest['variants'])} bundles. Weight files were not read.")
        return
    if args.variant and args.variant not in manifest["variants"]:
        parser.error(f"Unknown variant. Choose from {', '.join(manifest['variants'])}")
    count = verify(args.root, manifest, args.variant)
    print(f"Verified byte lengths and SHA-256 for {count} checkpoint files.")


if __name__ == "__main__":
    main()
