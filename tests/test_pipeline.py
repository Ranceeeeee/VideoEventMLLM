"""Offline integration checks for stage handoffs and inference guards."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from peft import PeftModel
from video_event import pipeline
from video_event.common import ROOT, digest, read, single_frame_input, write
from video_event.infer import bundle
from video_event.train_alignment import KL_WEIGHT
from video_event.train_gate import validate_bases
from video_event.fusion import FrameGate
from video_event.model import full_precision_adapters
from video_event.train_lora import attach_adapter, save_adapter
from video_event.video import generate, use_fractional_time
from .test_stages import example, tiny_model


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.cleanup_test_directory)
        self.root = Path(self.directory.name)

    def cleanup_test_directory(self):
        # On Windows a replaced marker can briefly remain pending deletion.
        for delay in (0.02, 0.05, 0.1, 0.2):
            try:
                self.directory.cleanup()
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) != 145:
                    raise
                time.sleep(delay)
        else:
            self.directory.cleanup()
        self.assertFalse(self.root.exists())

    def pretrain(self, scale, smoke):
        from single_frame.train import LOGGED, SPLITS

        folder = self.root / "pretrain" / scale
        folder.mkdir(parents=True)
        path = folder / "best.pt"
        path.write_bytes(scale.encode())
        write(
            folder / "complete.json",
            dict(stage="single_frame", scale=scale, seed=17, smoke=smoke,
                 steps=1 if smoke else 2130, epochs=1 if smoke else 30, lr=1e-4,
                 batch_size=2 if smoke else 32, workers=0 if smoke else 4,
                 validation_ratios=(LOGGED[0], 1.0, LOGGED[-1]) if smoke else LOGGED,
                 images=SPLITS, best_epoch=1 if smoke else 9, best_mean=0.125,
                 checkpoint=path.name, sha256=digest(path), init_sha256="a" * 64),
        )
        return path

    def test_single_frame_provenance(self):
        from video_event.common import RATIOS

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
        self.assertEqual(record, read(marker))
        self.assertFalse((path.parent / "init.pt").exists())
        write(marker, dict(record, validation_ratios=RATIOS, best_epoch=30))
        self.assertEqual(single_frame_input(root, "7B", False)[1], read(marker))
        for overrides in (
            dict(stage="stage1"), dict(scale="3B"), dict(steps=1), dict(seed=-1),
            dict(epochs=1), dict(batch_size=2), dict(workers=0), dict(lr=1e-3),
            dict(best_epoch=0), dict(best_epoch=31), dict(best_epoch=True), dict(best_mean=-0.1),
            dict(checkpoint="init.pt"), dict(init_sha256="g" * 64), dict(init_sha256=record["sha256"]),
            dict(validation_ratios=[0.05, 1, 20]), dict(images={}),
        ):
            with self.subTest(overrides=overrides):
                write(marker, dict(record, **overrides))
                with self.assertRaises(ValueError):
                    single_frame_input(root, "7B", True)
        write(marker, record)
        history = [{"epoch": i, "mean": 0.125 if i in (9, 10) else 1.0} for i in range(31)]
        history[0]["mean"] = 0.0  # The untrained checkpoint cannot win.
        write(path.parent / "history.json", history)
        self.assertEqual(single_frame_input(root, "7B", False)[1], record)
        write(marker, dict(record, best_epoch=10))
        with self.assertRaisesRegex(ValueError, "Best epoch mismatch"):
            single_frame_input(root, "7B", False)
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

    def test_released_gate_identity(self):
        target = self.root / "exposure_gate.pt"
        args = SimpleNamespace(seed=42, output=self.root / "output", pretrained_gate=target)
        bases = ["1" * 64, "2" * 64]
        gate = dict(state_dict=FrameGate().state_dict(), arm="normal_balanced",
                    supported_base_sha256=bases, base_sha256=bases[1])
        torch.save(gate, target)
        # Even a well-formed gate with the right arm must match the chosen run.
        with self.assertRaisesRegex(ValueError, "released paper"):
            pipeline.run(args)
        self.assertFalse(args.output.exists())
        files = {"paper/3B/stage1.pt": {"sha256": bases[0]},
                 "paper/3B/kl_medium.pt": {"sha256": bases[1]},
                 "paper/shared/exposure_gate.pt": {"sha256": digest(target)}}
        with patch.object(pipeline, "read", return_value={"files": files}):
            info = pipeline.released_gate(target, 42)
            self.assertEqual(info["training_bases"], bases)
            self.assertEqual(info["seed"], 20261008)
            files["paper/3B/stage1.pt"]["sha256"] = "3" * 64
            with self.assertRaisesRegex(ValueError, "different Stage 1"):
                pipeline.released_gate(target, 42)

    def test_published_training_and_inference_roles(self):
        manifest = read(ROOT / "checkpoints/manifest.json")
        files = manifest["files"]
        for run, seed, other in (("paper", 20261008, "seed43"), ("seed43", 43, "paper")):
            stage1 = f"{run}/3B/stage1.pt"
            medium = f"{run}/3B/kl_medium.pt"
            args = SimpleNamespace(stage1=Path(stage1), medium=Path(medium), seed=seed, scale="3B", smoke=False)
            with patch("video_event.train_alignment.digest", side_effect=lambda p: files[p.as_posix()]["sha256"]):
                self.assertEqual(validate_bases(args), [files[k]["sha256"] for k in (stage1, medium)])
                for wrong in (f"{run}/3B/kl_strong.pt", f"{other}/3B/kl_medium.pt", f"{run}/7B/stage1.pt"):
                    args.medium = Path(wrong)
                    with self.assertRaisesRegex(ValueError, "Wrong released head"):
                        validate_bases(args)
            for scale in ("3B", "7B"):
                spec = manifest["variants"][f"{run}/{scale}"]
                self.assertEqual(spec["merger"], f"{run}/{scale}/kl_strong.pt")
                self.assertEqual(spec["gate"], f"{run}/shared/exposure_gate.pt")
                self.assertEqual(spec["lora"], f"{run}/{scale}/lora")

    def test_gate_training_dependencies(self):
        def head(stage, initial):
            folder = self.root / stage
            folder.mkdir()
            path = folder / "epoch06.pt"
            path.write_bytes(stage.encode())
            write(folder / "complete.json", dict(
                stage=stage, seed=42, steps=900, scale="3B", sha256=digest(path),
                initial_sha256=initial, checkpoint=path.name,
                kl_weight=KL_WEIGHT.get(("3B", stage), 0.0),
            ))
            return path

        stage1 = head("stage1", "original MLP")
        medium = head("medium", digest(stage1))
        strong = head("strong", digest(stage1))
        args = SimpleNamespace(stage1=stage1, medium=medium, seed=20261008, scale="3B", smoke=False)
        self.assertEqual(validate_bases(args), [digest(stage1), digest(medium)])
        for change in (dict(seed=42), dict(seed=43), dict(scale="7B"), dict(medium=strong),
                       dict(medium=stage1), dict(stage1=medium, medium=stage1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_bases(SimpleNamespace(**{**vars(args), **change}))
        marker = medium.parent / "complete.json"
        record = read(marker)
        for change in (dict(steps=1, checkpoint="epoch01.pt"), dict(initial_sha256="other"),
                       dict(seed=43), dict(kl_weight=KL_WEIGHT["3B", "strong"]), dict(checkpoint="epoch05.pt")):
            write(marker, dict(record, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_bases(args)
        write(marker, record)
        stage1.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            validate_bases(args)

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
                p.write_bytes((folder.name + scale + name).encode())
                return digest(p)

            if stage == "train_alignment":
                head = command[command.index("--stage") + 1]
                record = dict(checkpoint="epoch01.pt", sha256=emit("epoch01.pt"), seed=seed, steps=1,
                              stage=head, scale=scale, kl_weight=KL_WEIGHT.get((scale, head), 0.0))
                if head != "stage1":
                    initial = Path(command[command.index("--initial") + 1])
                    self.assertEqual(initial, folder.parent / "stage1/epoch01.pt")
                    record["initial_sha256"] = digest(initial)
            elif stage == "train_gate":
                self.assertEqual(scale, "3B")
                self.assertEqual(
                    command[command.index("--seed") + 1], "20261008" if seed == 42 else "43"
                )
                args = SimpleNamespace(
                    seed=int(command[command.index("--seed") + 1]), scale=scale, smoke=True,
                    stage1=Path(command[command.index("--stage1") + 1]),
                    medium=Path(command[command.index("--medium") + 1]),
                )
                record = dict(sha256=emit("normal_balanced/best.pt"), training_bases=validate_bases(args),
                              arm="normal_balanced", smoke=True, seed=args.seed)
            elif stage == "train_lora":
                weights = Path(command[command.index("--weights") + 1])
                record = dict(
                    adapter_sha256=emit("lora/adapter_model.safetensors"),
                    config_sha256=emit("lora/adapter_config.json"),
                    gate_sha256=digest(weights / "shared/exposure_gate.pt"),
                    merger_sha256=digest(weights / scale / "kl_strong.pt"),
                )
            elif stage == "infer":
                weights = Path(command[command.index("--weights") + 1])
                config = SimpleNamespace(scale=scale, arm="ours", weights=weights, smoke=True)
                write(folder / "binding.json", dict(arm="ours", scale=scale, seed=0, weights=bundle(config)[1]))
                record = dict(sha256=emit("predictions.jsonl"))
            else:
                raise AssertionError(command)
            write(folder / "complete.json", record)

        for scale in ("3B", "7B"):
            self.pretrain(scale, True)
        for seed, reuse in ((42, False), (43, False), (42, True), (43, True)):
            output = self.root / f"run-{seed}-{reuse}"
            pretrained = self.root / "released.pt" if reuse else None
            if reuse:
                pretrained.write_bytes(f"Gate {seed}".encode())
            args = SimpleNamespace(
                output=output, external=self.root, data=self.root, seed=seed, smoke=True,
                single_frame_root=self.root / "pretrain" if seed == 43 else None,
                pretrained_gate=pretrained,
            )
            ref = dict(sha256=digest(pretrained), source="released") if reuse else None
            with patch.object(pipeline.subprocess, "run", side_effect=worker), \
                    patch.object(pipeline, "released_gate", return_value=ref) as resolve:
                pipeline.run(args)
                self.assertEqual(resolve.call_count, int(reuse))
                with self.assertRaises(FileExistsError):
                    pipeline.run(args)
            self.assertEqual(
                [x["stage"] for x in read(output / "history.json")],
                [
                    "3B/stage1",
                    "3B/strong",
                    *([] if reuse else ["3B/medium", "shared_gate"]),
                    "3B/mixed",
                    "3B/dsec",
                    "7B/stage1",
                    "7B/strong",
                    "7B/mixed",
                    "7B/dsec",
                ],
            )
            root = output / "weights"
            info = read(root / "shared/gate_source.json")
            self.assertEqual(info["source"], "released" if reuse else "trained")
            self.assertEqual(info["sha256"], digest(root / "shared/exposure_gate.pt"))
            self.assertEqual(read(output / "complete.json")["stages"], 8 if reuse else 10)
            for scale in ("3B", "7B"):
                inputs = read(root / scale / "inputs.json")["files"]
                self.assertEqual(inputs, {"shared/exposure_gate.pt": info["sha256"],
                                          f"{scale}/kl_strong.pt": digest(root / scale / "kl_strong.pt")})
            self.assertEqual((root / "3B/kl_medium.pt").exists(), not reuse)
            if not reuse:
                bases = validate_bases(SimpleNamespace(
                    scale="3B", seed=20261008 if seed == 42 else 43, smoke=True,
                    stage1=root / "3B/stage1.pt", medium=root / "3B/kl_medium.pt",
                ))
                self.assertEqual(bases, info["training_bases"])
            infer = SimpleNamespace(arm="ours", weights=output / "weights", scale="7B", smoke=True)
            selected = bundle(infer)[1]
            self.assertEqual(set(selected), {"7B/kl_strong.pt", "shared/exposure_gate.pt",
                                             "7B/lora/adapter_model.safetensors", "7B/lora/adapter_config.json"})
            infer.smoke = False
            with self.assertRaises(ValueError):
                bundle(infer)
            infer.smoke = True
            (infer.weights / "7B/kl_strong.pt").write_bytes(b"changed test fixture")
            with self.assertRaises(ValueError):
                bundle(infer)
