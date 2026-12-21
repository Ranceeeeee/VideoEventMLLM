"""Fetch only the required model and data files from pinned Hugging Face revisions."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REPOS = {"model": "Rancesama/Video-Event-MLLM", "dataset": "Rancesama/Video-Event-MLLM-Data"}
GATE_RUNS = {"gate-paper": "paper", "gate-seed43": "seed43"}
SCOPES = ("dsec-native", "dsec-3b", "dsec-7b", "dsec-all", "alignment",
          "training", "shared-gates", *GATE_RUNS, "all")


def validate_spec(spec):
    """Reject malformed metadata, path aliases and file/directory conflicts before I/O."""
    if not spec or not spec.keys() <= REPOS.keys():
        raise ValueError("Invalid repository selection")
    for kind, record in spec.items():
        if (record.get("repo") != REPOS[kind] or not isinstance(record.get("revision"), str)
                or not re.fullmatch("[a-f0-9]{40}", record["revision"])):
            raise ValueError("Invalid repository or revision")
        files = record["files"]
        names = {name.lower() for name in files}
        if not files or len(names) != len(files):
            raise ValueError("Empty inventory or ambiguous filenames")
        for name, info in files.items():
            parts = name.split("/")
            if any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", p)
                   or p.endswith(".") or PureWindowsPath(p).is_reserved() for p in parts):
                raise ValueError(f"Unsafe artifact path {name}")
            if any("/".join(parts[:i]).lower() in names for i in range(1, len(parts))):
                raise ValueError(f"File conflicts with directory in {name}")
            if (type(info.get("bytes")) is not int or info["bytes"] < 0
                    or not isinstance(info.get("sha256"), str)
                    or not re.fullmatch("[a-f0-9]{64}", info["sha256"])):
                raise ValueError(f"Invalid file metadata for {name}")


def local_index(path, published):
    # Git clients on Windows may convert line endings in the source checkout.
    raw = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    if len(raw) != published["bytes"] or hashlib.sha256(raw).hexdigest() != published["sha256"]:
        raise ValueError(f"Source index differs from published snapshot: {path}")
    return json.loads(raw)


def plan(scope):
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope}")
    release = json.loads((ROOT / "docs/artifacts.json").read_bytes())
    if set(release) != set(REPOS):
        raise ValueError("Invalid artifact inventory")
    validate_spec(release)
    models = local_index("checkpoints/manifest.json", release["model"]["files"]["manifest.json"])
    for path, expected in models["files"].items():
        downloaded = release["model"]["files"].get(path)
        if not downloaded or any(downloaded[k] != expected[k] for k in ("bytes", "sha256")):
            raise ValueError(f"Checkpoint metadata differs for {path}")
    model_files = release["model"]["files"]
    needed = ["manifest.json", "README.md", "NOTICE.txt"]
    needed.extend(k for k in model_files if k.startswith("LICENSES/"))
    if scope == "shared-gates":
        needed.append("lineage.json")
        needed.extend(f"{run}/shared/exposure_gate.pt" for run in GATE_RUNS.values())
        release["model"]["files"] = {name: model_files[name] for name in sorted(needed)}
        return {"model": release["model"]}

    files = release["dataset"]["files"]
    annotations = local_index("datasets/annotations.sha256.json", files["annotations.sha256.json"])
    # Six third-party label files are restored locally from their original sources.
    restored = {"star/questions.json", "mvbench/questions.json", "training/image_train.json",
                "training/image_val.json", "training/star_train.json", "training/star_val.json"}
    expected = {"annotations/" + k: v for k, v in annotations.items() if k not in restored}
    if {k: v["sha256"] for k, v in files.items() if k.startswith("annotations/")} != expected:
        raise ValueError("Bundled annotations differ from the dataset index")
    if scope == "all":
        return release
    if scope == "training":
        # The pipeline builds its own heads, gate and adapters.
        needed.append("tools/install_initializers.py")
        release["model"]["files"] = {name: model_files[name] for name in sorted(needed)}
        return release

    # The unpacker checks all nine bundled annotations regardless of the media groups.
    gate_run = GATE_RUNS.get(scope)
    media = ("media/train/", "media/val/") if gate_run or scope == "alignment" else ("media/evaluation/",)
    release["dataset"]["files"] = {
        name: info for name, info in files.items()
        if name.startswith(("annotations/", *media))
        or name in ("tools/unpack.py", "contents.json", "README.md", "LAYOUT.md")
    }
    if scope == "dsec-all":
        return release
    if scope in ("dsec-native", "alignment"):
        del release["model"]
        return release

    if gate_run:
        # Both teachers come from the same run. The trained gate is an output.
        needed.extend([f"{gate_run}/3B/stage1.pt", f"{gate_run}/3B/kl_medium.pt", "lineage.json"])
    else:
        scale = {"dsec-3b": "3B", "dsec-7b": "7B"}[scope]
        variant = models["variants"]["paper/" + scale]
        needed.extend([variant["gate"], variant["merger"]])
        needed += [variant["lora"] + "/" + f for f in ("adapter_config.json", "adapter_model.safetensors")]
    release["model"]["files"] = {name: model_files[name] for name in sorted(needed)}
    return release


def verify(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Missing or unexpected file at {path}")
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch at {path}")


def fetch(folder, spec, download=None):
    """Check existing files before adding anything. Never replace a conflicting file."""
    validate_spec(spec)
    root = folder.resolve()
    pending = []
    for kind, snapshot in spec.items():
        for name, expected in snapshot["files"].items():
            target = root / kind / name
            if target.resolve() != target or target.is_symlink():
                raise ValueError(f"Unsafe artifact path {name}")
            if any(p.exists() and not p.is_dir() for p in target.parents):
                raise ValueError(f"A file blocks the destination for {name}")
            if target.exists():
                verify(target, expected)
            elif download is None:
                raise FileNotFoundError(target)
            else:
                pending.append((kind, snapshot, name, target, expected))
    for kind, snapshot, name, target, expected in pending:
        if target.resolve() != target:
            raise ValueError(f"Destination changed for {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Isolate Hub metadata and partial files. Only expose a verified artifact.
        with TemporaryDirectory(dir=root / kind, prefix=".fetch-") as stage:
            download(repo_id=snapshot["repo"], repo_type=kind, filename=name,
                     revision=snapshot["revision"], local_dir=stage, token=True)
            staged = Path(stage) / name
            if staged.resolve() != staged or target.resolve() != target:
                raise ValueError(f"Expected regular local files under {root}")
            verify(staged, expected)
            # Both operations fail if another process has already created the destination.
            if os.name == "nt":
                staged.rename(target)
            else:
                os.link(staged, target)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    parser.add_argument("--root", type=Path, default=ROOT / "artifacts")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Show sizes without network or writes")
    mode.add_argument("--verify", action="store_true", help="Read local files only")
    mode.add_argument("--download", action="store_true", help="Use your HF account to fetch missing files")
    args = parser.parse_args()
    spec = plan(args.scope)
    for kind, snapshot in spec.items():
        files = snapshot["files"]
        size = sum(item["bytes"] for item in files.values())
        print(f"{kind}: {len(files)} files, {size:,} bytes, revision {snapshot['revision']}", flush=True)
    if args.plan:
        return
    download = None
    if args.download:
        from huggingface_hub import hf_hub_download
        download = hf_hub_download
    count = fetch(args.root, spec, download)
    print(f"All requested files verified. Downloaded {count} files.")


if __name__ == "__main__":
    main()
