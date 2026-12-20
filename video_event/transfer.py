"""Run STAR or MVBench with the paired RGB and event evaluation protocol."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .common import (
    RATIOS,
    ROOT,
    annotation,
    brightness,
    check,
    common_options,
    digest,
    initialize,
    read_frame,
    write,
)
from .infer import load_encoder, pixel_hash
from .video import generate, video_inputs

QUESTIONS = {"star": 519, "mvbench": 3786}


def sampling(benchmark, sample, rgb_info, event_info):
    """Pair RGB and event timestamps on the original full-video time axis."""
    nr, rfps = rgb_info
    ne, efps = event_info
    sid = sample["id"]
    media = sample["media"]
    check(min(nr, ne) > 1 and min(rfps, efps) > 0, f"Invalid video metadata for {sid}")
    durations = [nr / rfps, ne / efps]
    tolerance = max(0.15 if benchmark == "star" else 0.5, 2 / min(rfps, efps))
    check(abs(durations[0] - durations[1]) <= tolerance, f"Duration mismatch for {sid}")
    start = max(0.0, float(media.get("start", 0)))
    end = min(float(media.get("end", durations[0])), *durations)
    if benchmark == "mvbench" and sample["phase"] == "tail_inference":
        # These clips have unequal final timestamps despite compatible durations.
        end = min(end, (nr - 1) / rfps, (ne - 1) / efps)
    check(end > start, f"Empty time interval for {sid}")

    if benchmark == "star":
        targets = np.arange(start, end, 1 / 6)
        if len(targets) > 12:
            targets = targets[np.linspace(0, len(targets) - 1, 12, dtype=np.int64)]
        targets = targets[: len(targets) // 2 * 2].tolist()
        rgb = [min(round(t * rfps), nr - 1) for t in targets]
    else:
        first = max(0, min(nr - 1, round(start * rfps)))
        last = max(first, min(nr - 1, round(end * rfps)))
        rgb = np.linspace(first, last, min(8, last - first + 1), dtype=int).tolist()
        rgb = rgb[: len(rgb) // 2 * 2]
        # MVBench anchors event frames on the actual decoded RGB timestamps.
        targets = [i / rfps for i in rgb]

    check(len(rgb) >= 2 and rgb[-1] > rgb[0], f"No temporal pair for {sid}")
    event = [min(round(t * efps), ne - 1) for t in targets]
    times = [i / rfps for i in rgb]
    event_times = [i / efps for i in event]
    drift = max(abs(a - b) for a, b in zip(times, event_times))
    check(drift <= 1 / min(rfps, efps) + 1e-5, f"Frame misalignment for {sid}")
    return dict(
        rgb_indices=rgb,
        event_indices=event,
        seconds=times,
        event_seconds=event_times,
        native_fps=[rfps, efps],
        durations=durations,
        start=start,
        end=end,
        effective_fps=(len(rgb) - 1) / (times[-1] - times[0]),
    )


def video_reader(path, stack):
    cap = cv2.VideoCapture(str(path))
    stack.callback(cap.release)
    check(cap.isOpened(), f"Cannot open {path}")
    info = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))

    def frame(index):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        check(ok and bgr is not None, f"Cannot decode frame {index} in {path}")
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return image.resize((336, 336), Image.Resampling.BICUBIC)

    return info, frame


def paired_frames(root, benchmark, sample, record):
    sid = sample["id"]
    rgb_path = root / sample["media"]["rgbfolder"]
    event_path = root / sample["media"]["eventfolder"]
    with ExitStack() as stack:
        if benchmark == "mvbench" and rgb_path.is_dir():
            files = sorted(
                p for p in rgb_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            rgb_info = len(files), 3.0

            def read_rgb(index):
                return read_frame(files[index])

        else:
            rgb_info, read_rgb = video_reader(rgb_path, stack)
        event_info, read_event = video_reader(event_path, stack)
        meta = sampling(benchmark, sample, rgb_info, event_info)
        check(meta == record["media_sampling"], f"Frame selection changed for {sid}")
        check(meta["effective_fps"] == record["fps"], f"FPS changed for {sid}")
        rgb, event = [], []
        for i, j in zip(meta["rgb_indices"], meta["event_indices"]):
            rgb.append(read_rgb(i))
            event.append(read_event(j))
    check(pixel_hash(rgb) == record["rgb_sha256"], f"RGB pixels changed for {sid}")
    check(pixel_hash(event) == record["event_sha256"], f"Event pixels changed for {sid}")
    return rgb, event


@torch.inference_mode()
def run(args):
    initialize(args)
    questions = f"{args.benchmark}/questions.json"
    manifest = f"{args.benchmark}/media_manifest.json"
    samples = annotation(args.data, questions)["samples"]
    media = annotation(args.data, manifest)["samples"]
    ids = [s["id"] for s in samples]
    check(len(ids) == len(set(ids)) == QUESTIONS[args.benchmark], "Unexpected question IDs")
    check(ids == list(media), "Media and questions differ in membership or order")
    engine, binding = load_encoder(args)
    write(
        args.output / "binding.json",
        dict(
            benchmark=args.benchmark,
            arm=args.arm,
            scale=args.scale,
            seed=args.seed,
            weights=binding,
            questions=digest(args.data / questions),
            media=digest(args.data / manifest),
        ),
    )
    per_frame = args.arm == "ours"
    ratios = (0.05, 1.0, 20.0) if args.smoke else RATIOS
    predictions = args.output / "predictions.jsonl"
    total = 0
    with predictions.open("x", encoding="utf-8", buffering=1) as out:
        for sample in samples[:1] if args.smoke else samples:
            sid = sample["id"]
            check(tuple(sample["ratios"]) == RATIOS, f"Brightness protocol changed for {sid}")
            prompt = sample["questions"]["mcq"]["prompt"]
            record = media[sid]
            rgb, event = paired_frames(args.data, args.benchmark, sample, record)
            event_tokens = engine.image_tokens(event) if per_frame else None
            for ratio in ratios:
                frames = brightness(rgb, ratio)
                inputs, timing = video_inputs(engine, frames, prompt, record["fps"], per_frame)
                if per_frame:
                    tokens = engine.fused(frames, event_tokens)
                else:
                    tokens = engine.visual(inputs.pixel_values_videos, inputs.video_grid_thw)
                check(torch.isfinite(tokens).all(), f"Invalid visual features for {sid}")
                answer = generate(engine, inputs, tokens)
                if args.smoke:
                    check(answer == generate(engine, inputs, tokens), "Greedy repeat failed")
                row = dict(
                    sample_id=sid,
                    ratio=ratio,
                    task="mcq",
                    output=answer,
                    final_prompt=prompt,
                    rgb_sha256=record["rgb_sha256"],
                    event_sha256=record["event_sha256"] if per_frame else None,
                    source_event_sha256=record["event_sha256"],
                    input_frame_sha256=pixel_hash(frames),
                    media_sampling=record["media_sampling"],
                    **timing,
                )
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                total += 1
            print(sid, total, flush=True)
    check(total == (3 if args.smoke else len(samples) * len(RATIOS)), "Incomplete inference")
    write(args.output / "complete.json", dict(answers=total, sha256=digest(predictions)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--benchmark", choices=QUESTIONS, required=True)
    parser.add_argument("--arm", choices=["native", "ours"], required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "paper")
    parser.set_defaults(seed=0)
    run(parser.parse_args())
