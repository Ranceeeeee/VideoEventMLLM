"""Frozen image and STAR instruction data for mixed LoRA fine-tuning."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import annotation, check, read_frame
from .video import video_pixels


def sample_window(path, start, end):
    """Sample at 6 Hz, cap at 12 frames, then keep complete temporal pairs."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    times = []
    try:
        check(cap.isOpened(), f"Cannot open video {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        check(total > 0 and fps > 0, f"Invalid video metadata in {path}")
        duration = total / fps
        start = max(0.0, float(start))
        end = min(duration, float(end))
        if end <= start:
            end = min(duration, start + 3.0)
        timestamps = np.arange(start, end, 1.0 / 6, dtype=np.float64)
        if not timestamps.size:
            timestamps = np.array([start], dtype=np.float64)
        if timestamps.size > 12:
            indices = np.linspace(0, timestamps.size - 1, 12, dtype=np.int64)
            timestamps = timestamps[indices]
        for seconds in timestamps.tolist():
            index = min(round(seconds * fps), total - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(image.resize((336, 336), Image.Resampling.BICUBIC))
            times.append(index / fps)
    finally:
        cap.release()
    size = len(frames) // 2 * 2
    check(size >= 2, f"Fewer than two decoded frames in {path}")
    return frames[:size], times[:size]


def star_prompt(sample):
    lines = [
        "Answer the multiple-choice question using the video.",
        "Return only the option content, no explanation.",
        "Question:",
        sample["question"].strip(),
        "Options:",
    ]
    for i, choice in enumerate(sample["choices"]):
        lines.append(f"{chr(65 + i)}. {choice['choice']}")
    return "\n".join(lines)


def encode(processor, kind, prompt, answer, media):
    user = {"role": "user", "content": [{"type": kind}, {"type": "text", "text": prompt}]}
    assistant = {"role": "assistant", "content": [{"type": "text", "text": answer}]}
    prefix = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    text = processor.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
    prompt_inputs = processor(text=[prefix], return_tensors="pt", padding=True, **media)
    full = processor(text=[text], return_tensors="pt", padding=True, **media)
    ids = full["input_ids"]
    length = prompt_inputs["input_ids"].shape[-1]
    if kind == "image":
        check(torch.equal(ids[:, :length], prompt_inputs["input_ids"]), "Unexpected image prompt")
        keys = ("pixel_values", "image_grid_thw")
    else:
        keys = ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")
    labels = ids.clone()
    labels[:, :length] = -100
    check((labels != -100).any(), "No supervised answer tokens")
    item = {key: full[key] for key in keys}
    item.update(input_ids=ids, attention_mask=full["attention_mask"], labels=labels)
    return item


class InstructionDataset(Dataset):
    def __init__(self, root, processor, examples):
        self.root = root
        self.processor = processor
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        kind, sample = self.examples[index]
        if kind == "image":
            rgb = [read_frame(self.root / sample["rgb"])]
            event = [read_frame(self.root / sample["event"])]
            media = {"images": rgb}
            prompt = sample["prompt"]
        else:
            window = (sample["start"], sample["end"])
            rgb, times = sample_window(self.root / sample["rgb"], *window)
            event, _ = sample_window(self.root / sample["event"], *window)
            size = min(len(rgb), len(event))
            rgb, event = rgb[:size], event[:size]
            # Use the common decoded prefix and its actual RGB time span.
            duration = times[size - 1] - times[0]
            check(duration > 0, f"Invalid RGB frame interval for {sample['question_id']}")
            frames, fps = video_pixels(rgb, (size - 1) / duration, per_frame=True)
            media = {"videos": [frames], "fps": fps}
            prompt = star_prompt(sample)
        item = encode(self.processor, kind, prompt, sample["answer"], media)
        item.update(rgb_frames=rgb, event_frames=event)
        return item


def datasets(root: Path, processor, seed: int, smoke: bool):
    check(seed in (42, 43), "Expected training seed 42 or 43")
    schedule_seed = 20261013 if seed == 42 else 43
    schedule = annotation(root, f"training/schedule_{schedule_seed}.json")
    images = annotation(root, "training/image_train.json")
    videos = annotation(root, "training/star_train.json")
    val_images = annotation(root, "training/image_val.json")
    val_videos = annotation(root, "training/star_val.json")
    check(len(videos) == 8000 and len(val_videos) == 1000, "Unexpected STAR split")
    check(len(schedule) == 6000, "Expected 1,500 updates of four examples")
    sources = {"image": images, "video": videos}
    examples = []
    for start in range(0, len(schedule), 4):
        block = schedule[start : start + 4]
        kinds = sorted(kind for kind, _ in block)
        check(kinds == ["image", "image", "image", "video"], "Invalid mixed update")
        for kind, index in block:
            check(0 <= index < len(sources[kind]), f"Invalid {kind} schedule index")
            examples.append((kind, sources[kind][index]))
    train = InstructionDataset(root, processor, examples[:8] if smoke else examples)
    validation = {
        "star": InstructionDataset(root, processor, [("video", s) for s in val_videos]),
        "image": InstructionDataset(root, processor, [("image", s) for s in val_images]),
    }
    return train, validation


def collate(batch):
    check(len(batch) == 1, "Mixed LoRA requires a per-device batch size of one")
    return batch[0]
