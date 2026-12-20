# Train the image merger before video alignment

This stage initializes a fresh fusion MLP and learns to reconstruct normal-light RGB
tokens from an altered RGB image and its paired event representation. Qwen2.5-VL
and DINOv2 stay frozen. The output is an ordinary PyTorch state dictionary that
video Stage 1 can load. No language adapter or previous EventMLLM checkpoint is
required for this step.

## Choose the starting point

- To reproduce the published **video** initialization, supply the two original
  EventMLLM indicator checkpoints described in [external](../external/README.md)
  and run the [video pipeline](../video_event/TRAINING.md) with its defaults.
- To start earlier, follow this page. Training new image mergers creates a new
  experiment. Pass them to the video code with `--single-frame-root` and keep the
  published initializers separate.

## Inputs and checks

Run all commands from the repository root in the [project environment](../README.md).
Use the [EventMLLM dataset download instructions](https://github.com/CheungBH/EventMLLM#preparation).
Point `--data` at the extracted directory with this layout. An installation that
supplies these same files under a different path can use that path directly.

```text
datasets/EventMLLM/
  train/RGB/       train/event/
  val/RGB/         val/event/
```

The image-only step reads 2,241 training pairs and 237 validation pairs.
The instruction-tuning subset lacks some of these images. No QA files are read.
Each split is sorted by shared filename. Its SHA-256 covers UTF-8 rows of
`filename<TAB>rgb_sha256<TAB>event_sha256<LF>`. File hashes use raw bytes.
Both the check and training commands compare these fingerprints to the audited
copy. A mismatch stops the run.

Provide a trusted DINOv2 ViT-B/14 source tree and weights plus the selected
Qwen2.5-VL-Instruct model and processor using the [external layout](../external/README.md).
The following checks need no GPU. The external verifier's `ours` mode covers Qwen
and DINOv2 without requiring a pre-existing merger.

```sh
python -m unittest single_frame.test_train -v
python -m single_frame.train --check-only --data datasets/EventMLLM
python external/verify.py --scale 3B --mode ours
python external/verify.py --scale 7B --mode ours
```

## Run and connect to video training

Select one allocated GPU. Every command needs a new output directory. The short
run checks the complete image inventory, uses two pairs from each split, runs one
optimizer step and validates at the two endpoints and 1×. The last command loads
its checkpoint and exercises the video Stage 1 smoke path on the video dataset.

```sh
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
python -m single_frame.train --scale 3B --smoke --output runs/pretrain_check/3B
python -m video_event.train_alignment --scale 3B --stage stage1 --seed 42 --smoke \
  --single-frame-root runs/pretrain_check --output runs/stage1_check
```

For full training, run the two scales in order and pass their common parent to
the video pipeline. These commands use seed 42 as an explicit choice for the new
image runs. The video seed is independent. The video pipeline also requires the
remaining [video data](../datasets/README.md).

```sh
python -m single_frame.train --scale 3B --seed 42 --output runs/pretrain/3B
python -m single_frame.train --scale 7B --seed 42 --output runs/pretrain/7B
python -m video_event.pipeline --seed 42 --single-frame-root runs/pretrain --output runs/video
```

Each scale writes `run.json`, `init.pt`, `history.json`, `best.pt` and `complete.json`.
The history includes the initial diagnostic and per-epoch validation scores.
The completion record stores the selected epoch, actual validation grid, seed,
step count, image fingerprints and weight hashes. Video training verifies the
matching scale and checksum and rejects smoke initializations for full runs.

## Recipe and provenance

The implementation shares the [video merger](../video_event/fusion.py). It follows
the public [EventMLLM trainer](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/illumination_indicator/train_indicator.py)
and [image processing](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/illumination_indicator/dataset.py)
with the hyperparameters found in the archived indicator runs. The upstream
[code license](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/LICENSE)
is MIT, copyright 2026 Baoheng Zhang. Use the original providers' terms for
datasets and pretrained models.

| Setting | Image pretraining |
| --- | --- |
| Inputs | Apply OpenCV `convertScaleAbs` to RGB at source resolution, then resize each stream to 336 × 336 with bicubic interpolation and no padding. |
| Training brightness | Sample a factor independently per image from the uniform distribution on [0.1, 10). The teacher and event inputs retain their original brightness. |
| Features | Frozen bfloat16 Qwen produces 144 tokens per image. The DINOv2 branch averages consecutive groups of four normalized patch tokens to the same length. |
| Objective | Float32 mean squared error across all tokens and channels against the original RGB features. |
| Optimization | Adam at 0.0001, batch 32, four workers, 30 epochs. Keep the short final batch for 71 updates per epoch and 2,130 in total. |
| Selection | Average validation batch losses equally within each ratio, then average ratios equally. Save the first strict minimum among trained epochs. |

Both archived logs dated 2025-11-01 show 13 validation factors. The default
`--grid logged13` uses 0.05, 0.1, 0.125, 0.2, 0.5, 0.8, 1, 1.25, 2, 5, 8, 10 and 15.
The packaged brightness configuration lists 17 factors. Choose
`--grid packaged17` to use [that alternative grid](../video_event/common.py)
for validation. This changes checkpoint selection and leaves the continuous
training distribution unchanged.

The historical logs report the best 3B epoch as 28 and the best 7B epoch as 29.
Neither record preserves the original training seed. The original random
initializers and a historical per-image digest list were unavailable. The audits
identify the available image copy, and the code uses the current project processor
and local encoders. New runs can select different epochs and produce different
weights. Byte-for-byte reconstruction of the original checkpoints is unsupported.

For evaluation context, 77 left-camera validation pairs share nine source sequence
names with the right-camera DSEC evaluation set. A sequence-name match alone
does not establish that the images are identical.
