"""Token-wise EventMLLM projection and shared exposure gate."""

import numpy as np
import torch
from torch import nn
from .common import check


class FeatureMergerMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.brightness_module = nn.Linear(768, width)
        self.event_module = nn.Linear(width, width)
        # Retain the sequential index in released checkpoint keys.
        self.feature_merge_module = nn.Sequential(nn.Linear(2 * width, width))
        self.output_module = nn.Linear(width, width)

    def forward(self, rgb, event, dino):
        check(rgb.shape == event.shape and rgb.shape[:2] == dino.shape[:2], "Unaligned patch grids")
        light = self.brightness_module(dino.flatten(0, 1))
        motion = self.event_module(event.flatten(0, 1))
        residual = self.feature_merge_module(torch.cat([light, motion], dim=1))
        return self.output_module(residual + rgb.flatten(0, 1)).view_as(rgb)


class FrameGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(773))
        self.register_buffer("scale", torch.ones(773))
        self.net = nn.Sequential(nn.Linear(773, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net((x.float() - self.center) / self.scale).sigmoid().squeeze(-1)


def gate_inputs(frames, dino):
    rows = []
    for frame in frames:
        a = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0
        y = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        rows.append(
            [y.mean(), y.std(), np.quantile(y, 0.1), (y < 0.05).mean(), (a.max(-1) >= 250 / 255).mean()]
        )
    stats = torch.tensor(rows, dtype=torch.float32, device=dino.device)
    return torch.cat([dino.mean(1), stats], dim=-1)


def blend(rgb, fused, weights):
    check(rgb.shape == fused.shape and weights.shape == (len(rgb),), "Gate/frame mismatch")
    w = weights[:, None, None]
    result = rgb + w * (fused - rgb)
    return torch.where(w == 0, rgb, torch.where(w == 1, fused, result))


def load_merger(path, width):
    state = torch.load(path, weights_only=True, map_location="cpu")
    for key in ("regressor_state", "projector_state", "model_state", "state_dict"):
        if key in state:
            state = state[key]
            break
    merger = FeatureMergerMLP(width)
    merger.load_state_dict(state, strict=True)
    return merger.eval().requires_grad_(False)


def load_gate(path, *, expected_bases=None):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    check(checkpoint["arm"] == "normal_balanced", "Expected shared normal_balanced exposure gate")
    if expected_bases is not None:
        check(checkpoint.get("supported_base_sha256") == expected_bases
              and checkpoint.get("base_sha256") == expected_bases[1],
              "Gate was trained with different Stage 1 or Medium weights")
    gate = FrameGate()
    gate.load_state_dict(checkpoint["state_dict"], strict=True)
    return gate.eval().requires_grad_(False)
