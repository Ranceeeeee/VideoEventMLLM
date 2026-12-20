"""Small CPU tests. The Qwen and LoRA modules use random weights and no downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from PIL import Image
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, TrainingArguments

from video_event.common import digest
from video_event.fusion import FeatureMergerMLP, FrameGate, load_gate, load_merger, blend
from video_event.instruction_data import collate
from video_event.train_alignment import alignment_loss, relations
from video_event.train_gate import coefficients, fit
from video_event.train_lora import MixedTrainer, attach_adapter, save_adapter
from video_event.video import video_pixels, use_fractional_time


def tiny_model():
    config = Qwen2_5_VLConfig(
        vision_config=dict(
            depth=1,
            hidden_size=32,
            num_heads=2,
            intermediate_size=64,
            out_hidden_size=32,
            fullatt_block_indexes=[],
            tokens_per_second=4,
        ),
        text_config=dict(
            vocab_size=48,
            hidden_size=32,
            num_hidden_layers=1,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            rope_scaling={"type": "default", "mrope_section": [2, 3, 3]},
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        ),
        image_token_id=10,
        video_token_id=11,
        vision_start_token_id=8,
        vision_end_token_id=9,
    )
    return Qwen2_5_VLForConditionalGeneration(config).requires_grad_(False)


def example(image):
    count = 1 if image else 4
    frames = [Image.new("RGB", (336, 336), (23, 45, 64))] * count
    ids = torch.tensor([[1, 8] + [10 if image else 11] * 144 * count + [9, 13, 15, 2]])
    labels = ids.clone()
    labels[:, :-2] = -100
    grid = torch.tensor([[count, 24, 24]])
    patches = torch.randn(576 * count, 3 * 2 * 14 * 14)
    item = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        labels=labels,
        rgb_frames=frames,
        event_frames=frames,
    )
    if image:
        item.update(image_grid_thw=grid, pixel_values=patches)
    else:
        item.update(video_grid_thw=grid, pixel_values_videos=patches, second_per_grid_ts=[1 / 6])
    return item


class Stages(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_alignment_and_reload(self):
        model = FeatureMergerMLP(8)
        args = torch.randn(12, 12, 8), torch.randn(12, 12, 8), torch.randn(12, 12, 768)
        target = torch.randn(12, 12, 8, requires_grad=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        for weight in (0, 0.12806071717117928, 0.42686905723726426):
            optimizer.zero_grad()
            pred = model(*args)
            loss = alignment_loss(pred, target, weight)
            loss.backward()
            self.assertIsNone(target.grad)
            self.assertGreater(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True), 0
            )
            optimizer.step()
            self.assertFalse(torch.equal(pred, model(*args)))
            path = self.root / "merger.pt"
            torch.save(model.state_dict(), path)
            self.assertTrue(torch.equal(model(*args), load_merger(path, 8)(*args)))
        logp = relations(target)
        self.assertEqual(logp.shape, (12, 11))
        torch.testing.assert_close(logp.exp().sum(1), torch.ones(12))

    def test_gate_both_arms(self):
        rgb, target, z1, z2 = torch.randn(4, 21, 9, 8)
        a, b, c = coefficients(rgb, target, [z1, z2])
        g = torch.rand(21)
        actual = sum((blend(rgb, z, g) - target).square().mean((1, 2)) for z in (z1, z2)) / 2
        torch.testing.assert_close(actual, a * g.square() + 2 * b * g + c)
        rows = dict(
            a=a,
            b=b,
            c=c,
            x=torch.randn(21, 773),
            ratio=torch.tensor([0.05, 0.2, 0.75, 1.0, 2.0, 5.0, 20.0] * 3),
        )
        args = SimpleNamespace(seed=43, bases=["stage1", "medium"], output=self.root, smoke=True)
        for arm in ("normal_balanced", "uniform"):
            self.assertGreater(fit(args, rows, rows, arm), 0)
        gate = load_gate(self.root / "normal_balanced" / "best.pt")
        self.assertTrue(torch.all((gate(rows["x"]) > 0) & (gate(rows["x"]) < 1)))
        with self.assertRaises(ValueError):
            load_gate(self.root / "uniform" / "best.pt")

    def test_time(self):
        model = tiny_model()
        use_fractional_time(model)
        row = example(False)
        pos, delta = model.model.get_rope_index(
            **{
                k: row[k]
                for k in ("input_ids", "video_grid_thw", "second_per_grid_ts", "attention_mask")
            }
        )
        self.assertEqual(pos[0, 0, 2:-4:144].tolist(), [2, 2, 3, 4])
        self.assertEqual(int(delta), int(pos.max()) + 1 - row["input_ids"].shape[1])
        self.assertEqual(video_pixels([1, 2], 6, True), ([1, 1, 2, 2], 12))
        self.assertEqual(video_pixels([1, 2], 6, False), ([1, 2], 6))
        with self.assertRaises(ValueError):
            video_pixels([1], 6, True)

    def test_mixed_update_and_export(self):
        base = tiny_model()
        engine = SimpleNamespace(
            width=32,
            visual=base.model.visual,
            merger=FeatureMergerMLP(32).requires_grad_(False),
            gate=FrameGate().requires_grad_(False),
            dino=torch.nn.Identity(),
            image_tokens=lambda x: torch.zeros(len(x), 144, 32),
            fused=lambda x, y: torch.ones(144 * len(x), 32),
        )
        model = attach_adapter(base)
        settings = TrainingArguments(
            output_dir=str(self.root),
            max_steps=1,
            learning_rate=2e-7,
            report_to=[],
            use_cpu=True,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            save_strategy="no",
            prediction_loss_only=True,
            eval_strategy="steps",
            eval_steps=1,
            remove_unused_columns=False,
            gradient_checkpointing=True,
            disable_tqdm=True,
        )
        data = [example(i != 2) for i in range(4)]
        trainer = MixedTrainer(
            model=model, engine=engine, args=settings, data_collator=collate, train_dataset=data,
            eval_dataset={"star": [example(False)], "image": [example(True)]},
        )
        trainer.train()
        for kind in ("star", "image"):
            key = f"eval_{kind}_loss"
            values = [r[key] for r in trainer.state.log_history if key in r]
            self.assertEqual(len(values), 1)
            self.assertTrue(torch.isfinite(torch.tensor(values[0])))
        self.assertEqual(trainer.counts, {"image": 3, "video": 1})
        self.assertEqual(set(trainer.gradients), {"image", "video"})
        path = self.root / "lora"
        self.assertEqual(save_adapter(model, path, "3B"), digest(path / "adapter_model.safetensors"))
        self.assertFalse(engine.visual._forward_hooks)


if __name__ == "__main__":
    unittest.main()
