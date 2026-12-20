"""Check real video decoding, paired sampling, pixel identity and weight routing on CPU."""

from pathlib import Path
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
