"""CPU checks for image preparation, fitting and the video Stage 1 handoff."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from single_frame import train
from video_event.common import read, single_frame_input
from video_event.fusion import load_merger


class TinyFeatures:
    device = "cpu"
    width = 3

    def tokens(self, images):
        assert not torch.is_grad_enabled()
        return torch.tensor([im.getpixel((0, 0)) for im in images]).float()[:, None, :] / 255

    def light(self, images):
        return self.tokens(images).mean(-1, keepdim=True).expand(-1, -1, 768)


def pair(folder, name, color):
    for subdir, pixel in (("RGB", color), ("event", (200, 0, 70))):
        target = folder / subdir
        target.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (5, 7), pixel).save(target / name)


class SingleFrameTest(unittest.TestCase):
    def test_token_layout(self):
        engine = train.FrozenFeatures.__new__(train.FrozenFeatures)
        engine.width, engine.device = 3, "cpu"
        frames = [torch.zeros(3, 3, 3)] * 2
        patches = torch.arange(1152).reshape(2, 576, 1).float().expand(2, 576, 768)
        engine.normalize = lambda frame: frame
        engine.dino = lambda *a, **kw: {"x_norm_patchtokens": patches}
        pooled = engine.light(frames)
        self.assertEqual(pooled.shape, (2, 144, 768))
        self.assertEqual(pooled[:, :2, 0].tolist(), [[1.5, 5.5], [577.5, 581.5]])

        batch = SimpleNamespace(
            image_grid_thw=torch.tensor([[1, 24, 24], [1, 24, 24]]), pixel_values=torch.zeros(2)
        )
        engine.processor = lambda **kw: batch
        engine.visual = lambda pixels, grid: torch.arange(288 * 3).view(-1, 3)
        self.assertEqual(engine.tokens(frames)[1, 0].tolist(), [432, 433, 434])
        batch.image_grid_thw[0, 1] = 12
        with self.assertRaisesRegex(ValueError, "image grid"):
            engine.tokens(frames)

    def test_pair_digest_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "train"
            pair(folder, "z.png", (1, 2, 3))
            pair(folder, "a.png", (30, 40, 50))
            pairs, fingerprint = train.paired_paths(folder)
            self.assertEqual([a.name for a, _ in pairs], ["a.png", "z.png"])
            lines = []
            for rgb, event in pairs:
                hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (rgb, event)]
                lines.append("\t".join([rgb.name, *hashes]) + "\n")
            self.assertEqual(hashlib.sha256("".join(lines).encode()).hexdigest(), fingerprint)
            with patch.object(train, "SPLITS", {"train": (2, fingerprint)}):
                self.assertEqual(train.verified_data(folder.parent)["train"], pairs)
                pair(folder, "z.png", (5, 6, 7))
                with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                    train.verified_data(folder.parent)
            Image.new("RGB", (1, 1)).save(folder / "RGB" / "extra.png")
            with self.assertRaisesRegex(ValueError, "unpaired"):
                train.paired_paths(folder)

    def test_exposure_before_resampling(self):
        rgb = np.array([[[3, 7, 10], [255, 128, 43]], [[0, 0, 0], [137, 198, 234]]], np.uint8)
        for factor in (0.125, 1, 2.5, 15):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            changed = cv2.cvtColor(cv2.convertScaleAbs(bgr, alpha=factor), cv2.COLOR_BGR2RGB)
            expected = Image.fromarray(changed).resize((336, 336), Image.Resampling.BICUBIC)
            self.assertEqual(train.expose(Image.fromarray(rgb), factor).tobytes(), expected.tobytes())

    def test_fixed_teacher_and_event(self):
        engine = TinyFeatures()
        batch = ([Image.new("RGB", (3, 3), (90, 0, 140))] * 3,
                 [Image.new("RGB", (3, 3), (5, 80, 30))] * 3)
        (normal, events, _), target = train.encode(engine, batch, 1.0)
        self.assertTrue(torch.equal(normal, target))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            (varied, fixed, _), teacher = train.encode(engine, batch)
            torch.manual_seed(27)
            factors = [torch.empty(()).uniform_(0.1, 10).item() for _ in range(3)]
            expected = [train.expose(im, f) for im, f in zip(batch[0], factors)]
            with torch.no_grad():
                self.assertTrue(torch.equal(varied, engine.tokens(expected)))
        self.assertTrue(torch.equal(teacher, target))
        self.assertTrue(torch.equal(events, fixed))

    def test_validation_batch_weights(self):
        self.assertEqual(len(train.LOGGED), 13)
        self.assertEqual(len(train.RATIOS), 17)
        engine = TinyFeatures()

        def batch(size, intensity):
            frames = [Image.new("RGB", (1, 1), (intensity,) * 3)] * size
            return frames, frames

        class Black(torch.nn.Module):
            def forward(self, rgb, event, light):
                return torch.zeros_like(rgb)

        stats = train.validate(engine, Black(), [batch(2, 0), batch(1, 255)], [0.2, 1.0])
        self.assertEqual(stats["validation"], {"0.2": 0.5, "1.0": 0.5})
        self.assertEqual(stats["mean"], 0.5)

    def test_smoke_and_handoff(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            root = Path(tmp)
            data = {}
            for name in ("train", "val"):
                pair(root / name, "1.png", (50, 80, 30))
                pair(root / name, "2.png", (200, 10, 30))
                data[name] = train.paired_paths(root / name)[0]
            output = root / "3B"
            output.mkdir()
            args = SimpleNamespace(output=output, smoke=True, seed=11, scale="3B", grid="logged13")
            report = train.fit(TinyFeatures(), data, args)
            self.assertEqual((report["best_epoch"], report["steps"]), (1, 1))
            self.assertEqual([row["epoch"] for row in read(output / "history.json")], [0, 1])
            path, record = single_frame_input(root, "3B", True)
            self.assertEqual(record, read(output / "complete.json"))
            self.assertEqual(record["checkpoint"], path.name)
            self.assertEqual(record["validation_ratios"], [0.05, 1.0, 15.0])
            self.assertEqual(record["best_mean"], report["best_mean"])
            self.assertEqual(record["init_sha256"], hashlib.sha256((output / "init.pt").read_bytes()).hexdigest())
            initial, fitted = (load_merger(p, TinyFeatures.width) for p in (output / "init.pt", path))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial.parameters(), fitted.parameters())))
            with self.assertRaises(ValueError):
                single_frame_input(root, "3B", False)
            with (output / "init.pt").open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaisesRegex(ValueError, "initialization changed"):
                single_frame_input(root, "3B", True)
            with path.open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                single_frame_input(root, "3B", True)
