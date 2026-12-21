"""Check real video decoding, paired sampling, pixel identity and weight routing on CPU."""

from pathlib import Path
import runpy
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from video_event.common import ROOT, read
from video_event.infer import bundle, pixel_hash, sampled_frames
from video_event.instruction_data import sample_window
from video_event.transfer import paired_frames, sampling

# Load the standalone CLI without importing the unrelated Hugging Face datasets package.
verify = SimpleNamespace(**runpy.run_path(str(ROOT / "datasets" / "verify.py")))


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_reference_bundles(self):
        ref = read(ROOT / "checkpoints" / "manifest.json")

        def recorded(path):
            return ref["files"][path.relative_to(ROOT / "checkpoints").as_posix()]["sha256"]

        for name, spec in ref["variants"].items():
            arm, scale = name.rsplit("/", 1)
            run = arm if arm in {"paper", "seed43"} else "paper"
            mode = "ours" if arm in {"paper", "seed43"} else arm.split("/")[-1]
            a = SimpleNamespace(scale=scale, arm=mode, weights=ROOT / "checkpoints" / run, smoke=True)
            with patch("video_event.infer.digest", side_effect=recorded):
                items, _ = bundle(a)
            paths = [p.relative_to(ROOT / "checkpoints").as_posix() if p else None for p in items]
            self.assertEqual(paths, [spec[k] for k in ("merger", "gate", "lora")])
            with patch("video_event.infer.digest", return_value="wrong"):
                with self.assertRaises(ValueError):
                    bundle(a)
        self.assertEqual(bundle(SimpleNamespace(arm="native")), ((None, None, None), {}))

    def test_dsec_resize_and_order(self):
        for i in (2, 1, 0):
            Image.new("RGB", (23, 21), (2, i, 4)).save(self.folder / f"{i:02d}.png")
        expected = pixel_hash([Image.new("RGB", (336, 336), (2, i, 4)) for i in (0, 2)])
        self.assertEqual(len(sampled_frames(self.folder, [0, 2], expected)), 2)
        with self.assertRaises(ValueError):
            sampled_frames(self.folder, [2, 0], expected)

    def test_alignment_paths_use_local_event_offsets(self):
        sample = "zurich_city_10_b_slice000012_vis-binary_max"
        rgb = "media/dsec/OpenDataLab-DSEC-Semantic/DSEC-Semantic/TrainingData/zurich_city_10_b"
        event = f"media/dsec/cache/dsec_autocached_event_vis_no_rectify/samples/{sample}"
        for part, start in (("head", 0), ("tail", 60)):
            offsets = [start + n for n in (0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37)]
            row = dict(
                id=f"{sample}_{part}2s",
                rgb=[f"{rgb}/images/left/rectified/{1200 + n:06d}.png" for n in offsets],
                event=[f"{event}/event_vis/frame_{n:06d}.png" for n in offsets],
            )
            verify.verify_clip(self.folder, row, paths=False)
            for name in row["rgb"] + row["event"]:
                path = self.folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"nonempty")
            verify.verify_clip(self.folder, row, paths=True)
            path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty file"):
                verify.verify_clip(self.folder, row, paths=True)
            for bad in (
                dict(event=row["event"][:-1]),
                dict(event=row["event"][::-1]),
                dict(rgb=[row["rgb"][1]] + row["rgb"][1:]),
                dict(id=row["id"].replace("000012", "000013")),
            ):
                with self.subTest(part=part, change=next(iter(bad))), self.assertRaises(ValueError):
                    verify.verify_clip(self.folder, {**row, **bad}, paths=False)

    def test_dsec_segment_sampling_and_media(self):
        key = "interlaken_00_a-right-segment_0"
        indices = [0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40, 43, 47, 50, 53, 57]
        fps = 17 * 20 / 57
        row = dict(id=key, media=dict(rgbfolder=f"RGB/{key}", eventfolder=f"event/{key}", fps=fps))
        record = dict(source_indices=indices, frames=len(indices), fps=fps)
        verify.verify_segment(self.folder, row, record, media=False)
        with self.assertRaisesRegex(ValueError, "Missing frame directory"):
            verify.verify_segment(self.folder, row, record, media=False, paths=True)
        # Source lengths can differ if both streams contain every sampled position.
        for stream, count in (("RGB", 59), ("event", 58)):
            folder = self.folder / "dsec" / stream / key
            folder.mkdir(parents=True)
            (folder / "timestamps.txt").write_bytes(b"ignored")
            for i in reversed(range(count)):
                Image.new("RGB", (3, 3), (count, i, 5)).save(folder / f"{i:03d}.bmp")
            expected = pixel_hash([Image.new("RGB", (336, 336), (count, i, 5)) for i in indices])
            sampled_frames(folder, indices, expected)
            record[stream.lower() + "_sha256"] = expected
        record["brightness_sha256"] = {"1.0": record["rgb_sha256"]}
        verify.verify_segment(self.folder, row, record, media=False, paths=True)
        verify.verify_segment(self.folder, row, record, media=True)
        for bad in (dict(source_indices=[0, 4] + indices[2:]), dict(fps=6.0), dict(frames=17)):
            with self.assertRaises(ValueError):
                verify.verify_segment(self.folder, row, {**record, **bad}, media=False)
        wrong = dict(row, media=dict(row["media"], eventfolder=f"RGB/{key}"))
        with self.assertRaisesRegex(ValueError, "eventfolder"):
            verify.verify_segment(self.folder, wrong, record, media=False)
        record["event_sha256"] = record["rgb_sha256"]
        with self.assertRaisesRegex(ValueError, "Sampled pixels differ"):
            verify.verify_segment(self.folder, row, record, media=True)
        (folder / "057.bmp").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty file"):
            verify.verify_segment(self.folder, row, record, media=False, paths=True)

    def test_transfer_rgb_directory_uses_sampled_positions(self):
        rgb = self.folder / "tvqa_frames"
        rgb.mkdir()
        event = self.folder / "events.mp4"
        event.write_bytes(b"video")
        row = dict(id="tvqa", phase="main", media=dict(rgbfolder=rgb.name, eventfolder=event.name))
        sample = sampling("mvbench", row, (10, 3.0), (20, 6.0))
        verify.verify_transfer_paths(self.folder, "mvbench", row, sample, paths=False)
        frames = [rgb / f"{i:02d}.{('PNG', 'jpg', 'jpeg')[i % 3]}" for i in range(10)]
        for path in reversed(frames):
            path.write_bytes(b"frame")
        for name in ("00.bmp", "01.webp", "timestamps.txt"):
            (rgb / name).write_bytes(b"ignored")
        # A path-only check reads the same sorted RGB positions as paired_frames.
        self.assertNotIn(4, sample["rgb_indices"])
        frames[4].write_bytes(b"")
        verify.verify_transfer_paths(self.folder, "mvbench", row, sample, paths=True)
        for index in (-1, len(frames)):
            bad = dict(sample, rgb_indices=[0, index])
            with self.assertRaisesRegex(ValueError, "Invalid frame index"):
                verify.verify_transfer_paths(self.folder, "mvbench", row, bad, paths=True)
        frames[5].write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty file"):
            verify.verify_transfer_paths(self.folder, "mvbench", row, sample, paths=True)
        frames[5].write_bytes(b"frame")
        frames[4].rename(rgb / "04.txt")
        with self.assertRaisesRegex(ValueError, "frame count"):
            verify.verify_transfer_paths(self.folder, "mvbench", row, sample, paths=True)

    def test_transfer_requires_video_files(self):
        video = self.folder / "sample.mp4"
        video.write_bytes(b"video")
        directory = self.folder / "wrong.mp4"
        directory.mkdir()
        (directory / "frame.png").write_bytes(b"frame")
        for benchmark in ("star", "mvbench"):
            for field in ("rgbfolder", "eventfolder"):
                media = dict(rgbfolder=video.name, eventfolder=video.name)
                media[field] = directory.name
                with self.subTest(benchmark=benchmark, field=field), self.assertRaisesRegex(
                    ValueError, "empty file"
                ):
                    verify.verify_transfer_paths(self.folder, benchmark, dict(media=media), {}, paths=True)
        row = dict(media=dict(rgbfolder="missing_frames", eventfolder=video.name))
        with self.assertRaisesRegex(ValueError, "Missing frame directory"):
            verify.verify_transfer_paths(self.folder, "mvbench", row, {}, paths=True)

    def test_mjpeg(self):
        path = self.folder / "sample.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 6.0, (32, 32))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(12):
                writer.write(np.full((32, 32, 3), i * 10, dtype=np.uint8))
        finally:
            writer.release()
        frames, times = sample_window(path, 0, 2)
        self.assertEqual(times, [i / 6 for i in range(12)])
        media = {"rgbfolder": path.name, "eventfolder": path.name, "start": 0, "end": 2}
        row = {"id": "sample", "phase": "main", "media": media}
        for benchmark in ("star", "mvbench"):
            indices = sampling(benchmark, row, (12, 6.0), (12, 6.0))
            verify.verify_transfer_paths(self.folder, benchmark, row, indices, paths=True)
            expected = pixel_hash([frames[i] for i in indices["rgb_indices"]])
            record = dict(
                media_sampling=indices,
                rgb_sha256=expected,
                event_sha256=expected,
                fps=indices["effective_fps"],
            )
            rgb, event = paired_frames(self.folder, benchmark, row, record)
            self.assertEqual(len(rgb), 12 if benchmark == "star" else 8)
            self.assertEqual(pixel_hash(event), expected)
            record["event_sha256"] = "incorrect"
            with self.assertRaises(ValueError):
                paired_frames(self.folder, benchmark, row, record)
        with self.assertRaises(ValueError):
            sampling("mvbench", row, (12, 6.0), (1, 6.0))
