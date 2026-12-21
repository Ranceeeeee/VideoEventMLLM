# Train the image merger before video alignment

[Assets](../docs/ASSETS.md) · [Video training](../video_event/TRAINING.md) · [DSEC inference](../docs/INFERENCE.md)

## Choose the starting point

- **Paper video initialization.** Install the [original EventMLLM image
  mergers](../external/README.md) and go straight to the [video pipeline](../video_event/TRAINING.md#run-the-pipeline).
- **New image initialization.** Follow this page to train a fresh fusion
  MLP. The student uses a brightness-adjusted image and its paired event
  representation to reconstruct normal-light RGB tokens. Qwen2.5-VL and
  DINOv2 stay frozen. No previous merger or language adapter is needed.

## Inputs and checks

Run from the repository root in the [project environment](../README.md).
Provide the [external models](../docs/ASSETS.md#provide-the-external-models)
and extract the [EventMLLM dataset](https://github.com/CheungBH/EventMLLM#preparation).
Point `--data` to the directory containing both splits.

```text
datasets/EventMLLM/
  train/RGB/       train/event/
  val/RGB/         val/event/
```

The trainer checks **2,241 train pairs and 237 validation pairs**.
The instruction subset alone is incomplete. The following CPU checks
cover the trainer, all images and both scales. For a single model, run
only its corresponding external check.

```sh
python -m unittest single_frame.test_train -v
python -m single_frame.train --check-only --data datasets/EventMLLM
python external/verify.py --mode ours --scale 3B
python external/verify.py --mode ours --scale 7B
```

## Run and connect to video training

Choose one visible GPU with bfloat16 support and fresh output directories.
The short image run verifies the whole inventory, uses two pairs per split,
performs one update and validates at the grid endpoints and 1×.
The second command requires [DSEC training data](../datasets/README.md).

```sh
export HF_HUB_OFFLINE=1
python -m single_frame.train --scale 3B --seed 42 --smoke --output runs/pretrain_check/3B &&
python -m video_event.train_alignment --scale 3B --stage stage1 --seed 42 \
  --single-frame-root runs/pretrain_check --smoke --output runs/stage1_check
```

For full training run the following two commands. The image trainer
defaults to `datasets/EventMLLM`. The video pipeline needs the
[full training inputs](../docs/ASSETS.md#restore-the-full-workspace).

```sh
python -m single_frame.train --scale 3B --seed 42 --output runs/pretrain/3B &&
python -m single_frame.train --scale 7B --seed 42 --output runs/pretrain/7B
```

Pass the **parent of the scale directories** as the warm start.

```sh
python -m video_event.pipeline --seed 42 --single-frame-root runs/pretrain --output runs/video
```

Keep `best.pt` and `complete.json` together for each scale. Stage 1 checks
the scale, training budget, validation grid, image fingerprints, selected
epoch and checkpoint digest. Full runs reject smoke weights. The trainer
also writes `run.json`, `init.pt` and `history.json`. When present, the
initial weights and validation history are cross-checked at handoff.
See [video training](../video_event/TRAINING.md#inspect-individual-stages)
to continue one scale independently.

## Recipe and provenance

| Setting | Value |
| --- | --- |
| Inputs | Sample RGB brightness uniformly from [0.1, 10) per image. Apply OpenCV `convertScaleAbs` before resizing both streams to 336 × 336 with bicubic interpolation. Keep the teacher and event inputs unchanged. |
| Features | Qwen produces 144 tokens per image. Average each group of four DINOv2 patch tokens to the same length. |
| Loss | Float32 token MSE against normal-light RGB features. |
| Training | Adam at 1e-4, batch 32, four workers, 30 epochs × 71 updates = 2,130 updates. |
| Selection | Average batches equally per ratio, then ratios equally. Keep the earliest minimum over epochs 1–30. Epoch 0 is diagnostic. |

The default `--grid logged13` matches the recorded validation factors.
`--grid packaged17` uses the [17-factor grid](../video_event/common.py)
for validation. It can change the selected epoch without changing the
training distribution.

<details>
<summary>Image fingerprints, source and reproducibility limits</summary>

The [trainer](train.py) sorts pairs by exact filename and hashes the
concatenated UTF-8 rows `filename<TAB>rgb_sha256<TAB>event_sha256<LF>`.
Image hashes cover raw bytes. The fingerprints identify the available
copy. Seventy-seven left-camera validation pairs share nine sequence names
with right-camera DSEC evaluation clips. Names alone do not establish
identical images.

The original logs recorded best epochs 28 for 3B and 29 for 7B. The
original seed and random initial weights were unavailable. Seed 42 is an
explicit choice for new image runs. Results can differ from the released
mergers.

The implementation shares the [video merger](../video_event/fusion.py)
and follows the EventMLLM [trainer](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/illumination_indicator/train_indicator.py)
and [preprocessing](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/illumination_indicator/dataset.py).
The [upstream code license](https://github.com/CheungBH/EventMLLM/blob/1b5d7c78c261ad223b23f98023f6c54282b516bd/LICENSE)
is MIT, copyright 2026 Baoheng Zhang. Datasets and pretrained models
remain subject to their providers' terms.

</details>
