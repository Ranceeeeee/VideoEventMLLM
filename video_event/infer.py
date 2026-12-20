"""Generate fresh predictions using frozen questions and paired DSEC inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from .common import (
    ROOT,
    RATIOS,
    annotation,
    brightness,
    check,
    common_options,
    digest,
    initialize,
    read,
    read_frame,
    write,
)
from .model import Encoder
from .video import use_fractional_time, video_inputs, generate

TASKS = ("counting", "mcq", "spatial", "temporal_comparison")


def pixel_hash(images):
    h = hashlib.sha256()
    for image in images:
        h.update(image.tobytes())
    return h.hexdigest()


def sampled_frames(folder, indices, expected):
    files = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    frames = [read_frame(files[i]) for i in indices]
    check(pixel_hash(frames) == expected, f"Sampled pixels differ for {folder.name}")
    return frames


def bundle(args):
    """Resolve released variants from one index, or a fresh training export."""
    if args.arm == "native":
        return (None, None, None), {}
    run = args.weights.name
    if run in ("paper", "seed43"):
        root = args.weights.parent
        manifest = read(ROOT / "checkpoints" / "manifest.json")
        variant = {
            "ours": run,
            "rgb_lora": "rgb_lora",
            "no_temporal": "ablations/no_temporal",
            "no_gate": "ablations/no_gate",
            "no_lora": "ablations/no_lora",
        }[args.arm]
        check(run == "paper" or args.arm == "ours", "Ablations are available for the paper run only")
        spec = manifest["variants"][f"{variant}/{args.scale}"]
        files = manifest["files"]
    else:
        check(args.arm == "ours", "Custom training exports support Ours only")
        root = args.weights
        spec = dict(
            merger=f"{args.scale}/kl_strong.pt",
            gate="shared/exposure_gate.pt",
            lora=f"{args.scale}/lora",
        )
        export = read(root / args.scale / "export.json")
        check(
            export["scale"] == args.scale and (args.smoke or not export["smoke"]),
            "Invalid scale or smoke-only export",
        )
        files = export["files"]
    merger, gate, adapter = (
        root / spec[key] if spec[key] else None for key in ("merger", "gate", "lora")
    )
    paths = [p for p in (merger, gate) if p is not None]
    if adapter:
        paths.extend([adapter / "adapter_model.safetensors", adapter / "adapter_config.json"])
    binding = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    for name, sha in binding.items():
        check(sha == files[name]["sha256"], f"Mismatched weight: {name}")
    return (merger, gate, adapter), binding


def load_encoder(args):
    parts, binding = bundle(args)
    encoder = Encoder(args.external, args.scale, *parts)
    use_fractional_time(encoder.model)
    return encoder, binding


@torch.inference_mode()
def run(args):
    initialize(args)
    data = args.data / "dsec"
    samples = annotation(args.data, "dsec/questions_original.json")["samples"]
    media = annotation(args.data, "dsec/media_manifest.json")["samples"]
    check(len({s["id"] for s in samples}) == len(samples) == 57, "Expected 57 DSEC clips")
    engine, binding = load_encoder(args)
    write(
        args.output / "binding.json",
        dict(
            weights=binding,
            questions=digest(data / "questions_original.json"),
            media=digest(data / "media_manifest.json"),
            seed=0,
            scale=args.scale,
            arm=args.arm,
        ),
    )
    per_frame = args.arm not in ("native", "rgb_lora")
    total = 0
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8", buffering=1) as out:
        for sample in samples[:1] if args.smoke else samples:
            sid = sample["id"]
            record = media[sid]
            indices = record["source_indices"]
            rgb = sampled_frames(data / "RGB" / sid, indices, record["rgb_sha256"])
            event = sampled_frames(data / "event" / sid, indices, record["event_sha256"])
            event_tokens = engine.image_tokens(event) if per_frame else None
            check(tuple(sample["ratios"]) == RATIOS, "Brightness protocol changed")
            fps = float(sample["media"]["fps"])
            for ratio in [0.05, 1.0, 20.0] if args.smoke else RATIOS:
                low = brightness(rgb, ratio)
                pixels = pixel_hash(low)
                check(pixels == record["brightness_sha256"][str(ratio)], "Brightness pixels differ")
                if per_frame:
                    tokens = engine.fused(low, event_tokens)
                else:
                    packet = engine.processor(
                        videos=[low], text=[""], fps=6.0, return_tensors="pt", padding=True
                    ).to(engine.device)
                    tokens = engine.visual(packet.pixel_values_videos, packet.video_grid_thw)
                for task in TASKS:
                    prompt = sample["questions"][task]["prompt"]
                    inputs, meta = video_inputs(engine, low, prompt, fps, per_frame)
                    answer = generate(engine, inputs, tokens)
                    if args.smoke:
                        check(answer == generate(engine, inputs, tokens), "Greedy repeat failed")
                    row = dict(
                        sample_id=sid,
                        ratio=ratio,
                        task=task,
                        output=answer,
                        final_prompt=prompt,
                        source_indices=indices,
                        input_frame_sha256=pixels,
                        event_sha256=record["event_sha256"],
                        **meta,
                    )
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total += 1
            print(sid, total, flush=True)
    check(total == (12 if args.smoke else 3876), "Incomplete inference")
    write(
        args.output / "complete.json",
        dict(answers=total, sha256=digest(args.output / "predictions.jsonl")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument(
        "--arm",
        choices=["native", "ours", "rgb_lora", "no_temporal", "no_gate", "no_lora"],
        required=True,
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "paper")
    parser.set_defaults(seed=0)
    run(parser.parse_args())
