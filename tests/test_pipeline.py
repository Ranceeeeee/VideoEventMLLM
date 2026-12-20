"""Offline integration checks for stage handoffs and inference guards."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from peft import PeftModel
from video_event import pipeline
from video_event.common import digest, read, single_frame_input, write
from video_event.infer import bundle
from video_event.model import full_precision_adapters
from video_event.train_lora import attach_adapter, save_adapter
from video_event.video import generate, use_fractional_time
from .test_stages import example, tiny_model


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def pretrain(self, scale, smoke):
        folder = self.root / "pretrain" / scale
        folder.mkdir(parents=True)
        path = folder / "best.pt"
        path.write_bytes(scale.encode())
        write(
            folder / "complete.json",
            dict(stage="single_frame", scale=scale, seed=17, smoke=smoke,
                 steps=1 if smoke else 2130, sha256=digest(path)),
        )
        return path

    def test_single_frame_provenance(self):
        root = self.root / "pretrain"
        path = self.pretrain("3B", True)
        self.assertEqual(single_frame_input(root, "3B", True)[0], path)
        with self.assertRaisesRegex(ValueError, "Full video training"):
            single_frame_input(root, "3B", False)
        args = SimpleNamespace(single_frame_root=root, output=self.root / "run", smoke=True)
        with self.assertRaises(FileNotFoundError):
            pipeline.run(args)
        self.assertFalse(args.output.exists())
        path = self.pretrain("7B", False)
        record = single_frame_input(root, "7B", False)[1]
        self.assertEqual(record["seed"], 17)
        marker = path.parent / "complete.json"
        for overrides in (dict(stage="stage1"), dict(scale="3B"), dict(steps=1), dict(seed=-1)):
            write(marker, dict(record, **overrides))
            with self.assertRaises(ValueError):
                single_frame_input(root, "7B", True)
        write(marker, record)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            single_frame_input(root, "7B", True)

    def test_adapter_inference(self):
        torch.manual_seed(43)
        model = tiny_model()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        tuned = attach_adapter(model)
        with torch.no_grad():
            for name, p in tuned.named_parameters():
                if p.requires_grad and "lora_B" in name:
                    p.normal_(std=0.01)
        folder = self.root / "adapter"
        save_adapter(tuned, folder, "3B")
        base = tiny_model()
        base.load_state_dict(state)
        with full_precision_adapters():
            merged = (
                PeftModel.from_pretrained(base, str(folder), is_trainable=False)
                .merge_and_unload()
                .eval()
            )
        use_fractional_time(merged)
        row = example(False)
        del row["rgb_frames"], row["event_frames"], row["labels"]
        with torch.no_grad():
            torch.testing.assert_close(
                merged(**row).logits, tuned.eval()(**row).logits, rtol=1e-4, atol=1e-5
            )
        # Stop at the first generated token to avoid a long synthetic continuation.
        merged.generation_config.eos_token_id = list(range(48))
        merged.generation_config.pad_token_id = 0
        decoder = SimpleNamespace(batch_decode=lambda ids, **kwargs: [str(ids.tolist())])
        engine = SimpleNamespace(visual=merged.model.visual, model=merged, width=32, processor=decoder)

        class Packet(dict):
            __getattr__ = dict.__getitem__

        features = torch.randn(576, 32)
        answers = [generate(engine, Packet(row), features) for _ in range(2)]
        self.assertEqual(*answers)
        with self.assertRaises(ValueError):
            generate(engine, Packet(row), features[:-1])

    def test_stage_order(self):
        # Substitute small artifacts for the separate CUDA jobs. Exercise actual exports and digest checks.
        def worker(command, check):
            self.assertTrue(check)
            stage = command[2].split(".")[-1]
            folder = Path(command[command.index("--output") + 1])
            folder.mkdir(parents=True)
            scale = command[command.index("--scale") + 1]
            stage1 = stage == "train_alignment" and command[command.index("--stage") + 1] == "stage1"
            self.assertEqual("--single-frame-root" in command, stage1 and seed == 43)
            if "--single-frame-root" in command:
                supplied = Path(command[command.index("--single-frame-root") + 1])
                self.assertEqual(supplied, (self.root / "pretrain").resolve())

            def emit(name):
                p = folder / name
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes((scale + name).encode())
                return digest(p)

            if stage == "train_alignment":
                record = dict(checkpoint="epoch01.pt", sha256=emit("epoch01.pt"))
                if command[command.index("--stage") + 1] != "stage1":
                    self.assertTrue(Path(command[command.index("--initial") + 1]).is_file())
            elif stage == "train_gate":
                self.assertEqual(scale, "3B")
                self.assertEqual(
                    command[command.index("--seed") + 1], "20261008" if seed == 42 else "43"
                )
                record = dict(sha256=emit("normal_balanced/best.pt"))
            elif stage == "train_lora":
                weights = Path(command[command.index("--weights") + 1])
                record = dict(
                    adapter_sha256=emit("lora/adapter_model.safetensors"),
                    config_sha256=emit("lora/adapter_config.json"),
                    gate_sha256=digest(weights / "shared/exposure_gate.pt"),
                    merger_sha256=digest(weights / scale / "kl_strong.pt"),
                )
            elif stage == "infer":
                record = dict(sha256=emit("predictions.jsonl"))
            else:
                raise AssertionError(command)
            write(folder / "complete.json", record)

        for scale in ("3B", "7B"):
            self.pretrain(scale, True)
        for seed in (42, 43):
            output = self.root / str(seed)
            args = SimpleNamespace(
                output=output, external=self.root, data=self.root, seed=seed, smoke=True,
                single_frame_root=self.root / "pretrain" if seed == 43 else None,
            )
            with patch.object(pipeline.subprocess, "run", side_effect=worker):
                pipeline.run(args)
                with self.assertRaises(FileExistsError):
                    pipeline.run(args)
            self.assertEqual(
                [x["stage"] for x in read(output / "history.json")],
                [
                    "3B/stage1",
                    "3B/strong",
                    "3B/medium",
                    "shared_gate",
                    "3B/mixed",
                    "3B/dsec",
                    "7B/stage1",
                    "7B/strong",
                    "7B/mixed",
                    "7B/dsec",
                ],
            )
            infer = SimpleNamespace(arm="ours", weights=output / "weights", scale="7B", smoke=True)
            self.assertEqual(len(bundle(infer)[1]), 4)
            infer.smoke = False
            with self.assertRaises(ValueError):
                bundle(infer)
            infer.smoke = True
            (infer.weights / "7B/kl_strong.pt").write_bytes(b"changed test fixture")
            with self.assertRaises(ValueError):
                bundle(infer)
