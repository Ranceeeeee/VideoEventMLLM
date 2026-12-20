"""Frozen encoders. Each input frame yields a 12 by 12 grid of visual tokens."""

from contextlib import contextmanager
from unittest.mock import patch
import torch
from torchvision import transforms
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from .common import check
from .fusion import blend, gate_inputs, load_merger, load_gate


@contextmanager
def full_precision_adapters():
    """Keep PEFT on the dense path even on machines with optional quantizers installed."""
    from peft.tuners.lora import model

    with (
        patch.object(model, "is_bnb_available", return_value=False),
        patch.object(model, "is_bnb_4bit_available", return_value=False),
    ):
        yield


class Encoder:
    def __init__(self, external, scale, merger=None, gate=None, adapter=None, *, for_lora=False):
        base = external / "qwen" / scale
        self.device = torch.device("cuda:0")
        self.processor = AutoProcessor.from_pretrained(
            base, local_files_only=True, use_fast=not for_lora
        )
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
            )
            .eval()
            .requires_grad_(False)
        )
        self.width = self.model.config.hidden_size
        check(self.width == {"3B": 2048, "7B": 3584}[scale], "Qwen scale mismatch")
        self.visual = self.model.model.visual
        if merger is not None:
            # Preserve model construction order before the random LoRA initialization.
            self.merger = load_merger(merger, self.width).to(self.device)
            root = external / "dinov2"
            self.dino = torch.hub.load(
                str(root / "repo"), "dinov2_vitb14", source="local", pretrained=False
            )
            self.dino.load_state_dict(
                torch.load(root / "dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True),
                strict=True,
            )
            self.dino.to(self.device).eval().requires_grad_(False)
            self.transform = transforms.Compose(
                [
                    transforms.Resize((336, 336)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            if gate is not None:
                with torch.random.fork_rng(devices=[]):
                    self.gate = load_gate(gate).to(self.device)
        if adapter is not None:
            from peft import PeftModel

            with full_precision_adapters():
                self.model = (
                    PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False)
                    .merge_and_unload()
                    .eval()
                )
            self.visual = self.model.model.visual

    @torch.no_grad()
    def image_tokens(self, frames):
        tokens = []
        for frame in frames:
            inputs = self.processor(images=[frame], text=[""], return_tensors="pt", padding=True)
            features = self.visual(
                inputs.pixel_values.to(self.device), inputs.image_grid_thw.to(self.device)
            )
            check(features.shape == (144, self.width), "Unexpected image feature shape")
            tokens.append(features)
        return torch.stack(tokens).float()

    @torch.no_grad()
    def illumination(self, frames):
        batch = torch.stack([self.transform(frame) for frame in frames]).to(self.device)
        patches = self.dino(batch, is_training=True)["x_norm_patchtokens"].float()
        return patches.view(len(frames), 144, 4, 768).mean(2)

    @torch.no_grad()
    def fused(self, frames, event_tokens):
        rgb = self.image_tokens(frames)
        dino = self.illumination(frames)
        fused = self.merger(rgb, event_tokens, dino)
        if hasattr(self, "gate"):
            fused = blend(rgb, fused, self.gate(gate_inputs(frames, dino)))
        return fused.flatten(0, 1)
