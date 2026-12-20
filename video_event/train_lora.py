"""Language LoRA with a frozen fusion path and fixed 3:1 image/video updates."""

import argparse
from collections import Counter
from pathlib import Path
import random

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import Trainer, TrainingArguments

from .common import ROOT, RATIOS, brightness, check, common_options, digest, initialize, read, write
from .instruction_data import collate, datasets
from .model import Encoder, full_precision_adapters
from .video import use_fractional_time


def attach_adapter(model):
    use_fractional_time(model)
    model.gradient_checkpointing_enable()
    cfg = LoraConfig(
        r=128,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
        modules_to_save=["mm_projector"],
    )
    with full_precision_adapters():
        model = get_peft_model(model, cfg)
    for name, param in model.named_parameters():
        if ".visual." in name:
            param.requires_grad_(False)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    check(
        trainable and all("lora_" in n and ".visual." not in n for n in trainable),
        "Unexpected trainable parameters",
    )
    return model


class MixedTrainer(Trainer):
    def __init__(self, *args, engine, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine = engine
        self.counts = Counter()
        self.gradients = {}

    def _get_train_sampler(self, train_dataset=None):
        return torch.utils.data.SequentialSampler(
            self.train_dataset if train_dataset is None else train_dataset
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        rgb = inputs.pop("rgb_frames")
        event = inputs.pop("event_frames")
        is_image = "image_grid_thw" in inputs
        kind = "image" if is_image else "video"
        n = len(rgb)
        check(
            n == len(event) and (n == 1 if is_image else n >= 2 and n % 2 == 0), "Unpaired visual inputs"
        )
        grid = inputs[f"{kind}_grid_thw"]
        check(grid.tolist() == [[n, 24, 24]], "Expected one 336px input per temporal slot")
        token = model.config.image_token_id if is_image else model.config.video_token_id
        mask = inputs["input_ids"][0] == token
        check(
            mask.sum() == 144 * n and (inputs["labels"] != -100).any(), "Incorrect visual or answer mask"
        )
        engine = self.engine
        engine.visual.eval()
        if not is_image:
            pos, _ = model.get_base_model().model.get_rope_index(
                input_ids=inputs["input_ids"],
                video_grid_thw=grid,
                second_per_grid_ts=inputs["second_per_grid_ts"],
                attention_mask=inputs["attention_mask"],
            )
            tids = pos[0, 0, mask].reshape(n, 144)[:, 0]
            check(tids[-1] > tids[0], "Temporal position collapsed")
        low = brightness(rgb, random.choice(RATIOS))
        with torch.no_grad():
            replacement = engine.fused(low, engine.image_tokens(event))
        calls = 0

        def inject(module, args, out):
            nonlocal calls
            check(out.shape == replacement.shape == (n * 144, engine.width), "Visual shape mismatch")
            calls += 1
            return replacement.to(out)

        handle = engine.visual.register_forward_hook(inject)
        try:
            result = model(**inputs)
        finally:
            handle.remove()
        check(calls == 1 and torch.isfinite(result.loss), "Visual insertion or loss failed")
        if model.training:
            self.counts[kind] += 1
        return (result.loss, result) if return_outputs else result.loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        kind = "image" if "image_grid_thw" in inputs else "video"
        if kind in self.gradients:
            return super().training_step(model, inputs, num_items_in_batch)
        probes = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n][:3]
        before = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in probes]
        loss = super().training_step(model, inputs, num_items_in_batch)
        check(probes and all(p.grad is not None for p in probes), "Missing adapter gradients")
        deltas = [p.grad - b for p, b in zip(probes, before)]
        check(
            all(g.isfinite().all() for g in deltas) and any(g.abs().max() > 0 for g in deltas),
            "No finite gradient contribution",
        )
        for module in (self.engine.visual, self.engine.dino, self.engine.merger, self.engine.gate):
            check(
                all(not p.requires_grad and p.grad is None for p in module.parameters()),
                "Unexpected visual gradients",
            )
        self.gradients[kind] = [float(g.abs().max()) for g in deltas]
        return loss


def save_adapter(model, dest, scale):
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    config = read(dest / "adapter_config.json")
    config["base_model_name_or_path"] = f"Qwen/Qwen2.5-VL-{scale}-Instruct"
    write(dest / "adapter_config.json", config)
    target = dest / "adapter_model.safetensors"
    saved = load_file(str(target), device="cpu")
    live = get_peft_model_state_dict(model, save_embedding_layers=False)
    check(
        saved.keys() == live.keys()
        and all(torch.equal(v.detach().cpu(), saved[k]) for k, v in live.items()),
        "Exported adapter tensors differ",
    )
    return digest(target)


def train(args):
    initialize(args)
    root = args.weights or ROOT / "checkpoints" / ("paper" if args.seed == 42 else "seed43")
    merger = root / args.scale / "kl_strong.pt"
    gate = root / "shared" / "exposure_gate.pt"
    if root.name in ("paper", "seed43"):
        expected = read(ROOT / "checkpoints" / "manifest.json")["files"]
        check(
            root.name == ("paper" if args.seed == 42 else "seed43"), "Training seed and weights differ"
        )
        for p in (merger, gate):
            check(
                digest(p) == expected[p.relative_to(root.parent).as_posix()]["sha256"],
                f"Wrong weight at {p}",
            )
    else:
        inputs = read(root / args.scale / "inputs.json")
        check(
            inputs["seed"] == args.seed and (args.smoke or not inputs["smoke"]),
            "Incorrect training inputs",
        )
        for p in (merger, gate):
            check(
                digest(p) == inputs["files"][p.relative_to(root).as_posix()],
                f"Unexpected training weight at {p}",
            )
    engine = Encoder(args.external, args.scale, merger, gate, for_lora=True)
    model = attach_adapter(engine.model)
    train_data, validation = datasets(args.data, engine.processor, args.seed, args.smoke)
    steps = 2 if args.smoke else 1500
    settings = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=1,
        max_steps=steps,
        learning_rate=2e-7,
        weight_decay=0.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        logging_steps=1 if args.smoke else 10,
        save_strategy="no",
        eval_steps=500,
        eval_strategy="no" if args.smoke else "steps",
        prediction_loss_only=True,
        bf16=True,
        dataloader_num_workers=0 if args.smoke else 6,
        remove_unused_columns=False,
        report_to=[],
        optim="adamw_torch",
        gradient_checkpointing=True,
        seed=args.seed,
    )
    trainer = MixedTrainer(
        model=model,
        engine=engine,
        args=settings,
        data_collator=collate,
        train_dataset=train_data,
        eval_dataset=validation,
    )
    trainer.train()
    check(
        trainer.state.global_step == steps and trainer.counts == {"image": 3 * steps, "video": steps},
        "Mixed schedule was not consumed exactly once",
    )
    check(set(trainer.gradients) == {"image", "video"}, "Incomplete gradient checks")
    trainer.save_state()
    sha = save_adapter(model, args.output / "lora", args.scale)
    write(
        args.output / "complete.json",
        dict(
            steps=steps,
            consumed=trainer.counts,
            gradients=trainer.gradients,
            adapter_sha256=sha,
            config_sha256=digest(args.output / "lora" / "adapter_config.json"),
            merger_sha256=digest(merger),
            gate_sha256=digest(gate),
            schedule_seed=20261013 if args.seed == 42 else 43,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--seed", type=int, choices=[42, 43], default=42)
    parser.add_argument(
        "--weights", type=Path, help="Run directory containing shared/ and scale subdirectories"
    )
    train(parser.parse_args())
