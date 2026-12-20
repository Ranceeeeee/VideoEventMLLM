"""Check the frozen dataset inventory and optionally validate the linked media on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath


RATIOS = [0.05, 0.08, 0.1, 0.125, 0.2, 0.4, 0.5, 0.75, 1.0, 2.0, 3.0, 5.0, 7.5, 8.0, 10.0, 15.0, 20.0]
TASKS = {"counting", "mcq", "spatial", "temporal_comparison"}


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


def verify_frames(directory, indices, expected, brightness=None):
    from PIL import Image, ImageEnhance

    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    check(len(files) > indices[-1], f"Missing frames in {directory}")
    base = sha256()
    ratios = {ratio: sha256() for ratio in (brightness or {})}
    for index in indices:
        with Image.open(files[index]) as source:
            frame = source.convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)
        base.update(frame.tobytes())
        if ratios:
            enhancer = ImageEnhance.Brightness(frame)
            for ratio, digest in ratios.items():
                digest.update(enhancer.enhance(float(ratio)).tobytes())
    check(base.hexdigest() == expected, f"Sampled pixels differ in {directory}")
    for ratio, digest in ratios.items():
        check(digest.hexdigest() == brightness[ratio], f"Brightness {ratio} differs in {directory}")


def verify_dsec(root, media):
    clips = read(root, "dsec/questions_original.json")["samples"]
    ids = unique(clips, "id", 57)
    manifest = read(root, "dsec/media_manifest.json")["samples"]
    check(set(manifest) == ids, "DSEC media and annotations disagree")
    sources = {key.split("-right-segment_")[0] for key in ids}
    targets = {}
    for row in clips:
        key = row["id"]
        data = manifest[key]
        indices = data["source_indices"]
        check(
            indices == sorted(set(indices))
            and indices[0] == 0
            and len(indices) == data["frames"]
            and len(indices) % 2 == 0,
            key,
        )
        check(row["ratios"] == RATIOS and row["media"]["fps"] == data["fps"], key)
        check(set(row["questions"]) == TASKS and row["enabled"], key)
        check(set(data["brightness_sha256"]) == set(map(str, RATIOS)), key)
        check(data["brightness_sha256"]["1.0"] == data["rgb_sha256"], key)
        targets[key] = row["questions"]["counting"]["gt"]
        if media:
            for field, digest in [("rgbfolder", "rgb_sha256"), ("eventfolder", "event_sha256")]:
                folder = root / "dsec" / relative(row["media"][field])
                ratios = data["brightness_sha256"] if field == "rgbfolder" else None
                verify_frames(folder, indices, data[digest], ratios)

    for subset, expected in [("gamma", (50, 124)), ("v0", (51, 142))]:
        rows = read(root, f"dsec/{subset}.json")["samples"]
        check(unique(rows, "id", 57) == ids and all(r["ratios"] == RATIOS for r in rows), subset)
        active = [r for r in rows if r["enabled"] and any(r["category_enabled"])]
        check((len(active), sum(sum(r["category_enabled"]) for r in active)) == expected, subset)
        check(sum(r["gt"] != targets[r["id"]] for r in rows) == 14, f"{subset} targets changed")
    return sources


def verify_training(root, media, benchmark):
    clips = read(root, "training/training_samples.json")
    split_sources = {}
    videos = set()
    checked = {}

    def check_file(name, expected=None):
        path = root / relative(name)
        if not media:
            return
        if name not in checked:
            check(path.is_file() and path.stat().st_size > 0, path)
            checked[name] = sha256(path.read_bytes()).hexdigest() if expected else None
        if expected:
            check(checked[name] == expected, f"Corrupt training image: {name}")

    for split, count, num_images, num_videos in [("train", 900, 9318, 8000), ("val", 108, 256, 1000)]:
        rows = clips[split]
        keys = unique(rows, "id", count)
        split_sources[split] = {key.split("_slice")[0] for key in keys}
        check(not split_sources[split] & benchmark, f"DSEC benchmark overlaps {split}")
        for row in rows:
            check(len(row["rgb"]) == len(row["event"]) == 12, row["id"])
            for name in row["rgb"] + row["event"]:
                check_file(name)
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

    for field in ("rgb", "event"):
        train = {path for row in clips["train"] for path in row[field]}
        check(
            not any(path in train for row in clips["val"] for path in row[field]),
            f"DSEC train/val share {field} frames",
        )
    overlap = split_sources["train"] & split_sources["val"]
    check(overlap == {"zurich_city_10_b"}, "Unexpected DSEC train/val sources")
    for seed in (20261013, 43):
        schedule = read(root, f"training/schedule_{seed}.json")
        check(len(set(map(tuple, schedule))) == len(schedule) == 6000, seed)
        for start in range(0, 6000, 4):
            group = schedule[start : start + 4]
            check(Counter(kind for kind, _ in group) == {"image": 3, "video": 1}, start)
            for kind, index in group:
                check(0 <= index < {"image": 9318, "video": 8000}[kind], start)
    return videos


def verify_crossbench(root, media, training_videos):
    star = read(root, "star/questions.json")["samples"]
    mv = read(root, "mvbench/questions.json")["samples"]
    for benchmark, rows, n in (("star", star, 519), ("mvbench", mv, 3786)):
        frozen = read(root, f"{benchmark}/media_manifest.json")["samples"]
        check(unique(rows, "id", n) == set(frozen), f"Mismatched {benchmark} media")
        for key, item in frozen.items():
            sample = item["media_sampling"]
            lengths = {
                len(sample[k]) for k in ("rgb_indices", "event_indices", "seconds", "event_seconds")
            }
            check(
                len(lengths) == 1 and min(lengths) >= 2 and min(lengths) % 2 == 0 and item["fps"] > 0,
                key,
            )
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
    for row in star + mv:
        check(row["enabled"] and row["ratios"] == RATIOS, row["id"])
        for field in ("rgbfolder", "eventfolder"):
            path = root / relative(row["media"][field])
            if media:
                if path.is_dir():
                    check(any(path.iterdir()), path)
                else:
                    check(path.is_file() and path.stat().st_size > 0, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root of the restored data")
    parser.add_argument(
        "--dsec-only", action="store_true",
        help="Check just the DSEC benchmark, without requiring training or transfer data",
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
    else:
        check(len(hashes) == 15, "Incomplete full file index")
    for name, expected in hashes.items():
        check(sha256((root / relative(name)).read_bytes()).hexdigest() == expected, name)
    sources = verify_dsec(root, args.media)
    if not args.dsec_only:
        video_ids = verify_training(root, args.media, sources)
        verify_crossbench(root, args.media, video_ids)
    print(
        json.dumps(
            {
                "verified_manifests": len(hashes),
                "dsec_sources": len(sources),
                "dsec_segments": 57,
                "star_questions": 0 if args.dsec_only else 519,
                "mvbench_questions": 0 if args.dsec_only else 3786,
                "media_paths_checked": args.media,
                "dsec_pixels_checked": args.media,
            }
        )
    )


if __name__ == "__main__":
    main()
