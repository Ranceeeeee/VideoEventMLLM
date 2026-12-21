"""Check the frozen dataset inventory and optionally validate the linked media on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path, PurePosixPath
import re


RATIOS = [0.05, 0.08, 0.1, 0.125, 0.2, 0.4, 0.5, 0.75, 1.0, 2.0, 3.0, 5.0, 7.5, 8.0, 10.0, 15.0, 20.0]
TASKS = {"counting", "mcq", "spatial", "temporal_comparison"}
RGB_ROOT = "media/dsec/OpenDataLab-DSEC-Semantic/DSEC-Semantic/TrainingData"
EVENT_ROOT = "media/dsec/cache/dsec_autocached_event_vis_no_rectify/samples"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def relative(name):
    path = PurePosixPath(name)
    check(
        bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and ":" not in name
        and "\\" not in name,
        f"Invalid media path: {name}",
    )
    return path


def read(root, name):
    return json.loads((root / relative(name)).read_bytes())


def unique(rows, field, count):
    ids = {row[field] for row in rows}
    check(len(ids) == len(rows) == count, f"Wrong count or duplicate {field}, expected {count}")
    return ids


def nonempty(path):
    check(path.is_file() and path.stat().st_size > 0, f"Missing or empty file: {path}")


def verify_frames(directory, indices, expected=None, brightness=None):
    # Match video_event.infer.sampled_frames, including its accepted extensions.
    check(directory.is_dir(), f"Missing frame directory: {directory}")
    files = sorted(
        p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    check(len(files) > indices[-1], f"Missing frame at index {indices[-1]} in {directory}")
    selected = [files[i] for i in indices]
    for path in selected:
        nonempty(path)
    if expected is None:
        return

    from PIL import Image, ImageEnhance
    base = sha256()
    ratios = {ratio: sha256() for ratio in (brightness or {})}
    for path in selected:
        with Image.open(path) as source:
            frame = source.convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)
        base.update(frame.tobytes())
        if ratios:
            enhancer = ImageEnhance.Brightness(frame)
            for ratio, digest in ratios.items():
                digest.update(enhancer.enhance(float(ratio)).tobytes())
    check(base.hexdigest() == expected, f"Sampled pixels differ in {directory}")
    for ratio, digest in ratios.items():
        check(digest.hexdigest() == brightness[ratio], f"Brightness {ratio} differs in {directory}")


def verify_segment(root, row, data, media, paths=False):
    key = row["id"]
    check(re.fullmatch(r"[a-z0-9_]+-right-segment_[0-9]+", key), f"Bad segment ID: {key}")
    indices = data["source_indices"]
    check(
        18 <= len(indices) <= 60 and len(indices) % 2 == 0 and len(indices) == data["frames"]
        and all(type(index) is int and index == round(i * 20 / 6) for i, index in enumerate(indices)),
        f"Invalid sampled indices: {key}",
    )
    check(
        row["media"]["fps"] == data["fps"]
        and isclose(data["fps"], (len(indices) - 1) * 20 / indices[-1]),
        f"Invalid effective FPS: {key}",
    )
    for field, stream, digest in (("rgbfolder", "RGB", "rgb_sha256"),
                                  ("eventfolder", "event", "event_sha256")):
        check(row["media"][field] == f"{stream}/{key}", f"Wrong {field}: {key}")
        if media or paths:
            verify_frames(
                root / "dsec" / stream / key, indices, data[digest] if media else None,
                data["brightness_sha256"] if media and stream == "RGB" else None,
            )


def verify_dsec(root, media, paths=False):
    clips = read(root, "dsec/questions_original.json")["samples"]
    ids = unique(clips, "id", 57)
    manifest = read(root, "dsec/media_manifest.json")["samples"]
    check(set(manifest) == ids, "DSEC media and annotations disagree")
    sources = {key.split("-right-segment_")[0] for key in ids}
    check(len(sources) == 12, "DSEC evaluation source count changed")
    targets = {}
    for row in clips:
        key = row["id"]
        data = manifest[key]
        verify_segment(root, row, data, media, paths)
        check(row["ratios"] == RATIOS, key)
        check(set(row["questions"]) == TASKS and row["enabled"], key)
        check(set(data["brightness_sha256"]) == set(map(str, RATIOS)), key)
        check(data["brightness_sha256"]["1.0"] == data["rgb_sha256"], key)
        targets[key] = row["questions"]["counting"]["gt"]

    for subset, expected in [("gamma", (50, 124)), ("v0", (51, 142))]:
        rows = read(root, f"dsec/{subset}.json")["samples"]
        check(unique(rows, "id", 57) == ids and all(r["ratios"] == RATIOS for r in rows), subset)
        active = [r for r in rows if r["enabled"] and any(r["category_enabled"])]
        check((len(active), sum(sum(r["category_enabled"]) for r in active)) == expected, subset)
        check(sum(r["gt"] != targets[r["id"]] for r in rows) == 14, f"{subset} targets changed")
    return sources


def verify_clip(root, row, paths):
    """Map slice-local event offsets to sequence-global left-camera RGB frames."""
    key = row["id"]
    match = re.fullmatch(r"([a-z0-9_]+)_slice([0-9]{6})_vis-binary_max_(head|tail)2s", key)
    check(match, f"Bad training clip ID: {key}")
    sequence, number, part = match.groups()
    sample = key.rsplit("_", 1)[0]
    check(len(row["rgb"]) == len(row["event"]) == 12, f"Expected 12 pairs: {key}")
    for i, (rgb, event) in enumerate(zip(row["rgb"], row["event"])):
        offset = (0 if part == "head" else 60) + round(i * 20 / 6)
        frame = 100 * int(number) + offset
        check(rgb == f"{RGB_ROOT}/{sequence}/images/left/rectified/{frame:06d}.png",
              f"Wrong RGB path in {key}, pair {i}: {rgb}")
        check(event == f"{EVENT_ROOT}/{sample}/event_vis/frame_{offset:06d}.png",
              f"Wrong event path in {key}, pair {i}: {event}")
        if paths:
            nonempty(root / rgb)
            nonempty(root / event)


def verify_alignment(root, paths, benchmark):
    clips = read(root, "training/training_samples.json")
    split_sources = {}
    for split, count in (("train", 900), ("val", 108)):
        rows = clips[split]
        keys = unique(rows, "id", count)
        split_sources[split] = {key.split("_slice")[0] for key in keys}
        check(not split_sources[split] & benchmark, f"DSEC benchmark overlaps {split}")
        for row in rows:
            verify_clip(root, row, paths)
        # The gate selects a fixed row from every consecutive head/tail pair.
        for head, tail in zip(rows[::2], rows[1::2]):
            check(head["id"].removesuffix("_head2s") == tail["id"].removesuffix("_tail2s"),
                  f"Unpaired head/tail clips: {head['id']}")
    for field in ("rgb", "event"):
        train = {path for row in clips["train"] for path in row[field]}
        check(not any(path in train for row in clips["val"] for path in row[field]),
              f"DSEC train/val share {field} frames")
    overlap = split_sources["train"] & split_sources["val"]
    check(overlap == {"zurich_city_10_b"}, "Unexpected DSEC train/val sources")


def verify_instructions(root, media, paths=False):
    videos = set()
    checked = {}

    def check_file(name, expected=None):
        path = root / relative(name)
        if not (media or paths):
            return
        if name not in checked:
            nonempty(path)
            checked[name] = sha256(path.read_bytes()).hexdigest() if media and expected else None
        if media and expected:
            check(checked[name] == expected, f"Corrupt training image: {name}")

    for split, num_images, num_videos in [("train", 9318, 8000), ("val", 256, 1000)]:
        images = read(root, f"training/image_{split}.json")
        unique(images, "id", num_images)
        for row in images:
            for field in ("rgb", "event"):
                check_file(row[field], row[field + "_sha"])
        star = read(root, f"training/star_{split}.json")
        unique(star, "question_id", num_videos)
        split_videos = {row["video_id"] for row in star}
        check(not videos & split_videos, "STAR train/val video overlap")
        videos.update(split_videos)
        for row in star:
            check_file(row["rgb"])
            check_file(row["event"])

    for seed in (20261013, 43):
        schedule = read(root, f"training/schedule_{seed}.json")
        check(len(set(map(tuple, schedule))) == len(schedule) == 6000, seed)
        for start in range(0, 6000, 4):
            group = schedule[start : start + 4]
            check(Counter(kind for kind, _ in group) == {"image": 3, "video": 1}, start)
            for kind, index in group:
                check(0 <= index < {"image": 9318, "video": 8000}[kind], start)
    return videos


def verify_transfer_paths(root, benchmark, row, sample, paths):
    rgb = root / relative(row["media"]["rgbfolder"])
    event = root / relative(row["media"]["eventfolder"])
    if not paths:
        return
    nonempty(event)
    # In the frozen manifests only MVBench TVQA uses extensionless RGB
    # directories. All event streams and the remaining RGB streams are videos.
    if benchmark != "mvbench" or rgb.suffix:
        nonempty(rgb)
        return
    check(rgb.is_dir(), f"Missing frame directory: {rgb}")
    # Match transfer.paired_frames. The number of entries also determines
    # duration, so a missing unsampled frame can change the sampling record.
    files = sorted(p for p in rgb.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    check(sample["native_fps"][0] == 3.0 and len(files) / 3.0 == sample["durations"][0],
          f"MVBench RGB frame count or rate changed: {rgb}")
    for index in sample["rgb_indices"]:
        check(type(index) is int and 0 <= index < len(files), f"Invalid frame index {index} in {rgb}")
        nonempty(files[index])


def verify_crossbench(root, media, training_videos):
    star = read(root, "star/questions.json")["samples"]
    mv = read(root, "mvbench/questions.json")["samples"]
    for benchmark, rows, n in (("star", star, 519), ("mvbench", mv, 3786)):
        frozen = read(root, f"{benchmark}/media_manifest.json")["samples"]
        unique(rows, "id", n)
        check([row["id"] for row in rows] == list(frozen), f"Mismatched {benchmark} media or order")
        for row in rows:
            key = row["id"]
            check(row["enabled"] and row["ratios"] == RATIOS, key)
            item = frozen[key]
            sample = item["media_sampling"]
            lengths = {
                len(sample[k]) for k in ("rgb_indices", "event_indices", "seconds", "event_seconds")
            }
            check(
                len(lengths) == 1 and min(lengths) >= 2 and min(lengths) % 2 == 0 and item["fps"] > 0,
                key,
            )
            verify_transfer_paths(root, benchmark, row, sample, media)
    original = [s for s in star if not s.get("added_in_expansion")]
    extra = [s for s in star if s.get("added_in_expansion")]
    sources = unique(original, "source_sequence", 324)
    check(unique(extra, "source_sequence", 195) <= sources, "STAR expansion")
    check(not sources & training_videos, "STAR benchmark overlaps instruction data")
    check(
        Counter(s["phase"] for s in mv)
        == {"main": 3366, "tail_inference": 409, "alternate_star_inference": 11},
        "MVBench stage counts",
    )
    check(len({s["source_sequence"] for s in mv}) == 3473, "MVBench video count")
    check(sum(s["known_star_trainval_overlap"] for s in mv) == 445, "MVBench overlap flags")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root of the restored data")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--dsec-only", action="store_true",
        help="Check just the DSEC benchmark, without requiring training or transfer data",
    )
    scope.add_argument(
        "--alignment-only", action="store_true",
        help="Check just the paired DSEC training and validation clips",
    )
    parser.add_argument(
        "--paths", action="store_true", help="Check sampled file paths without decoding or hashing media"
    )
    parser.add_argument(
        "--media", action="store_true", help="Check linked files and recompute DSEC pixels"
    )
    args = parser.parse_args()
    root = args.root
    hashes = read(Path(__file__).parent, "annotations.sha256.json")
    if args.dsec_only:
        hashes = {name: value for name, value in hashes.items() if name.startswith("dsec/")}
        check(set(hashes) == {
            "dsec/questions_original.json", "dsec/media_manifest.json",
            "dsec/gamma.json", "dsec/v0.json",
        }, "Incomplete DSEC file index")
    elif args.alignment_only:
        name = "training/training_samples.json"
        hashes = {name: hashes[name]}
    else:
        check(len(hashes) == 15, "Incomplete full file index")
    for name, expected in hashes.items():
        check(sha256((root / relative(name)).read_bytes()).hexdigest() == expected, name)
    paths = args.paths or args.media
    sources = set() if args.alignment_only else verify_dsec(root, args.media, paths)
    if not args.dsec_only:
        verify_alignment(root, paths, sources)
    full = not (args.alignment_only or args.dsec_only)
    if full:
        video_ids = verify_instructions(root, args.media, paths)
        verify_crossbench(root, paths, video_ids)
    print(
        json.dumps(
            {
                "verified_manifests": len(hashes),
                "dsec_sources": len(sources),
                "dsec_segments": 0 if args.alignment_only else 57,
                "alignment_train_clips": 0 if args.dsec_only else 900,
                "alignment_val_clips": 0 if args.dsec_only else 108,
                "star_questions": 519 if full else 0,
                "mvbench_questions": 3786 if full else 0,
                "media_paths_checked": paths,
                "dsec_pixels_checked": args.media and not args.alignment_only,
            }
        )
    )


if __name__ == "__main__":
    main()
