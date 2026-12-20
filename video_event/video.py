"""Qwen2.5-VL single-video interface with fractional frame intervals."""

from unittest.mock import patch
import torch
from .common import check


def video_pixels(frames, fps, per_frame):
    check(
        fps > 0 and len(frames) >= 2 and len(frames) % 2 == 0, "Expected paired frames with positive FPS"
    )
    if per_frame:
        # Each native temporal patch receives two copies of one frame.
        return [image for image in frames for _ in range(2)], 2 * fps
    return frames, fps


def use_fractional_time(model):
    """Correct the integer seconds cast in Transformers 4.57.1 on this instance."""
    core = model.model
    original = core.get_rope_index

    def positions(
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        attention_mask=None,
    ):
        args = dict(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            attention_mask=attention_mask,
        )
        if video_grid_thw is None or second_per_grid_ts is None:
            return original(**args)
        check(
            input_ids.shape[0] == 1 and image_grid_thw is None and video_grid_thw.shape == (1, 3),
            "Expected one video and one unpadded example",
        )
        check(attention_mask is None or attention_mask.all(), "Unexpected padding")
        ids, _ = original(**args)
        slots = torch.where(input_ids[0] == core.config.video_token_id)[0]
        groups, h, w = video_grid_thw[0].tolist()
        patches = h * w // core.config.vision_config.spatial_merge_size**2
        check(
            len(slots) == groups * patches and slots[-1] - slots[0] + 1 == len(slots),
            "Invalid video slots",
        )
        time = torch.arange(groups, dtype=torch.float32) * float(second_per_grid_ts[0])
        ticks = (time * core.config.vision_config.tokens_per_second).long().to(ids.device)
        ids[0, 0, slots] = ticks.repeat_interleave(patches) + slots[0]
        start = int(slots[-1]) + 1
        ids[:, 0, start:] = (
            ids[:, 0, slots].max() + 1 + torch.arange(input_ids.shape[1] - start, device=ids.device)
        )
        return ids, (ids.max() + 1 - input_ids.shape[1]).reshape(1, 1)

    core.get_rope_index = positions


def video_inputs(engine, frames, prompt, fps, per_frame):
    routed, rate = video_pixels(frames, fps, per_frame)
    user = {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}
    processor = engine.processor
    text = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], videos=[routed], fps=rate, return_tensors="pt", padding=True).to(
        engine.device
    )
    groups = len(routed) // 2
    grid = inputs.video_grid_thw.tolist()
    check(grid == [[groups, 24, 24]], "Video grid mismatch")
    interval = float(inputs.second_per_grid_ts[0])
    check(abs(interval - 2 / rate) < 1e-6, "Incorrect frame interval")
    pos, _ = engine.model.model.get_rope_index(
        input_ids=inputs.input_ids,
        video_grid_thw=inputs.video_grid_thw,
        second_per_grid_ts=inputs.second_per_grid_ts,
        attention_mask=inputs.attention_mask,
    )
    tokens = inputs.input_ids[0] == engine.model.config.video_token_id
    temporal = pos[0, 0, tokens].reshape(groups, 144)
    ticks = temporal - temporal[0, 0]
    expected = (
        torch.arange(groups, dtype=torch.float32, device=engine.device)
        * interval
        * engine.model.config.vision_config.tokens_per_second
    ).long()
    check(torch.equal(ticks, expected[:, None].expand_as(ticks)), "Temporal position mismatch")
    return inputs, dict(
        grid=grid,
        original_frames=len(frames),
        processor_frames=len(routed),
        sampled_fps=fps,
        processor_fps=rate,
        effective_temporal_patch=1 if per_frame else 2,
        second_per_grid_ts=interval,
        temporal_position_ids=ticks[:, 0].tolist(),
        input_tokens=inputs.input_ids.shape[1],
        visual_tokens=groups * 144,
        max_new_tokens=128,
    )


@torch.inference_mode()
def generate(engine, inputs, replacement):
    check(
        replacement.shape == (int(inputs.video_grid_thw.prod()) // 4, engine.width),
        "Token count mismatch",
    )
    calls = 0

    def inject(pixels, grid_thw, *args, **kwargs):
        nonlocal calls
        check(torch.equal(grid_thw, inputs.video_grid_thw), "Unexpected visual grid")
        calls += 1
        return replacement.to(next(engine.visual.parameters()))

    with patch.object(engine.visual, "forward", inject):
        ids = engine.model.generate(**inputs, do_sample=False, max_new_tokens=128)
    check(calls == 1, "Expected exactly one visual insertion")
    return engine.processor.batch_decode(
        ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
