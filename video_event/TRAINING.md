# Video training

[Assets](../docs/ASSETS.md) · [Image training](../single_frame/README.md) · [DSEC inference](../docs/INFERENCE.md) · [STAR and MVBench](TRANSFER.md) · [Scoring](../evaluation/README.md)

Run from the repository root on **one visible GPU** with bfloat16 support.
Use a fresh output directory on a filesystem that supports hard links.
Prepare the [training assets](../docs/ASSETS.md#restore-the-full-workspace)
first. Both scales need Qwen2.5-VL, DINOv2, DSEC training and evaluation
clips, image instructions and paired STAR instruction videos. MVBench is
optional for training.

### Choose a starting point

| Starting point | What to do |
| --- | --- |
| Original EventMLLM image mergers | Install `external/eventmllm/{3B,7B}/best.pt` and [run the pipeline](#run-the-pipeline). |
| Fresh image pairs | [Train the image mergers](#start-with-newly-trained-single-frame-mergers) and pass their parent directory. |
| One scale or one component | [Run individual stages](#inspect-individual-stages). |
| Completed model | Go straight to [DSEC inference](../docs/INFERENCE.md). |

## Run the pipeline

The [runner](pipeline.py) processes **3B, then 7B**. It verifies each
checkpoint before passing it to the next stage. The default route checks
the original image mergers against [their SHA-256 hashes](../external/sha256.json).
It trains all video components locally.

```sh
# Keep the GPU assignment from your scheduler, or expose one allocated GPU.
export HF_HUB_OFFLINE=1
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
```

After `runs/check42/complete.json` reports ten stages, launch a full run.

```sh
python -m video_event.pipeline --seed 42 --output runs/full42
```

| Stage | Input | Pipeline output under `runs/full42/` |
| --- | --- | --- |
| Stage 1 | Matching image merger | `weights/<scale>/stage1.pt` |
| Stage 2 | Stage 1 for each independent branch | `weights/<scale>/kl_strong.pt` and 3B only `weights/3B/kl_medium.pt` |
| Shared gate | 3B Stage 1 and 3B Medium | `weights/shared/exposure_gate.pt` |
| Mixed LoRA | Matching Strong and shared gate | `weights/<scale>/lora/` and `weights/<scale>/export.json` |
| DSEC | Strong, gate and LoRA | `<scale>/dsec/predictions.jsonl` and full-run `scores.json` |

The runner fits the gate once during the 3B pass. It finishes 3B inference
before starting 7B Stage 1. Smoke runs use short training schedules and
produce 12 DSEC answers per scale. Full runs produce 3,876 per scale and
score them on CPU. Override the default roots with `--data datasets` and
`--external external`.

### Start with newly trained single-frame mergers

Follow the [image input checks](../single_frame/README.md#inputs-and-checks)
first. This alternative does not require the original EventMLLM checkpoints.
The image seed is independent of the video seed. Retraining the image
mergers creates a new experiment.

```sh
python -m single_frame.train --scale 3B --seed 42 --data datasets/EventMLLM --output runs/pretrain/3B &&
python -m single_frame.train --scale 7B --seed 42 --data datasets/EventMLLM --output runs/pretrain/7B &&
python -m video_event.pipeline --single-frame-root runs/pretrain --seed 42 --output runs/video
```

Keep `best.pt` and `complete.json` together under each scale. The pipeline
checks both before training. For a short test add `--smoke` to all three
commands and use separate paths. Full video runs require 2,130 image
updates per scale.

### Reuse a released gate

On the download host, unset `HF_HUB_OFFLINE` before fetching the gates.
Supply the matching gate file to **skip 3B Medium and gate fitting**.
The other eight stages still run. The pipeline checks the gate against
the selected release and records its source in `weights/shared/gate_source.json`.

```sh
python fetch.py --scope shared-gates --download
python -m video_event.pipeline --seed 42 \
  --pretrained-gate artifacts/model/paper/shared/exposure_gate.pt \
  --output runs/reuse42
```

For seed 43 use `--seed 43` with `artifacts/model/seed43/shared/exposure_gate.pt`
and a fresh output path. Both options also work with `--smoke` or
`--single-frame-root`. Omit `--pretrained-gate` to fit a gate from the new heads.

## Inspect individual stages

The following **smoke** examples test individual components. Stage 2 and
the gate consume the local Stage 1 output. The isolated LoRA example uses
a released Strong head and gate from `--scope all`. Use the pipeline to connect a new training
run through LoRA, export and evaluation.

### Stage 1 · Frame reconstruction

```sh
python -m video_event.train_alignment --scale 3B --stage stage1 --seed 42 \
  --smoke --output runs/parts/stage1
```

For a new image merger add `--single-frame-root runs/pretrain`.
Stage 1 trains on 900 clips and validates on 108, each with 12 paired
frames. It minimizes patch MSE against the normal-light RGB teacher.
Only the student RGB brightness varies. Each frame yields 144 tokens of
width 2,048 for 3B or 3,584 for 7B.

### Stage 2 · Temporal relation alignment

```sh
python -m video_event.train_alignment --scale 3B --stage strong --seed 42 \
  --initial runs/parts/stage1/epoch01.pt --smoke --output runs/parts/strong
python -m video_event.train_alignment --scale 3B --stage medium --seed 42 \
  --initial runs/parts/stage1/epoch01.pt --smoke --output runs/parts/medium
```

For **7B only**, change the scale and output paths for Stage 1 and Strong,
point `--initial` to that 7B Stage 1 file and skip Medium and gate fitting.
For full alignment, remove `--smoke`, choose new directories and pass
**`epoch06.pt`** from Stage 1 to each branch. Preserve the corresponding
`complete.json`. A matching released `<scale>/stage1.pt` is also valid.

<details>
<summary>Alignment schedule and loss</summary>

Both [alignment stages](train_alignment.py) use Adam at 1e-4 with six
clips per update, six epochs and 900 updates. Smoke mode uses two clips in
one update. Each saved epoch is reloaded and checked. Stage 1's `best.json`
tracks frame MSE plus 0.25 times mean temporal difference MSE at lags
1, 2 and 4. The final epoch feeds Stage 2 regardless of this diagnostic.

Stage 2 adds teacher-to-student KL over frame similarities, masking the
diagonal. Temperature is 0.005. The fixed coefficients are
0.42686905723726426 for 3B Strong, 0.12806071717117928 for 3B Medium and
0.4268691 for 7B Strong.

</details>

### Gate · Shared exposure control

```sh
python -m video_event.train_gate --scale 3B --seed 20261008 \
  --stage1 runs/parts/stage1/epoch01.pt --medium runs/parts/medium/epoch01.pt \
  --smoke --output runs/parts/gate
```

The [gate](train_gate.py) requires the exact 3B Stage 1 parent of Medium.
For a CPU check, replace `--output runs/parts/gate` with `--check-only`.
For a full fit, supply both `epoch06.pt` files and omit `--smoke`.
Both scales use `normal_balanced/best.pt`.

<details>
<summary>Gate objective and schedule</summary>

The gate uses pooled DINO features and five RGB statistics to minimize
mean reconstruction error across the two frozen heads. Two frames per
clip yield 6,300 training and 3,672 validation observations. The uniform
and normal-balanced objectives use matching batches for 60 epochs of
13 updates, or one epoch in smoke mode. Normal, near-normal and extreme
exposures receive weights of 0.4, 0.2 and 0.4 in the balanced objective.

</details>

### LoRA · Mixed image and video instructions

```sh
python -m video_event.train_lora --scale 3B --seed 42 --weights artifacts/model/paper \
  --smoke --output runs/parts/lora_3b
python -m video_event.train_lora --scale 7B --seed 42 --weights artifacts/model/paper \
  --smoke --output runs/parts/lora_7b
```

Choose either scale. `--weights` accepts a matching release root or the
pipeline's `weights/` with `<scale>/inputs.json`. The [trainer](train_lora.py)
freezes Strong and the gate, then writes the language adapter under `lora/`.
A standalone adapter requires the corresponding visual weights for inference.

<details>
<summary>LoRA schedule and inputs</summary>

Each of 1,500 updates accumulates three image questions and one STAR
question, for 4,500 image and 1,500 video examples. The adapter uses
rank 128, alpha 64, dropout 0.05 and AdamW at 2e-7 with a cosine schedule
and 3% warmup. Validation runs every 500 updates. Smoke mode runs two
updates without validation.

The slow processor handles image prompts and STAR windows sampled at
6 Hz with at most 12 paired frames. The actual RGB time span determines
the frame rate. The trainer checks both image and video gradients and
compares the saved adapter tensors with the trained ones.

</details>

## Seeds, outputs and evaluation

| Pipeline seed | Alignment and LoRA | Gate | Mixed schedule | Inference | Released weights |
| --- | ---: | ---: | ---: | ---: | --- |
| 42 | 42 | 20261008 | 20261013 | 0 | `artifacts/model/paper` |
| 43 | 43 | 43 | 43 | 0 | `artifacts/model/seed43` |

The pipeline sets all downstream seeds. Individual stages require
matching seeds and inputs from one row. A successful full run writes
`complete.json` and both per-scale DSEC score files. Use its `weights/`
for [DSEC inference](../docs/INFERENCE.md#4-deploy-a-trained-export-on-another-machine)
or [transfer](TRANSFER.md). Smoke exports support smoke inference only.

## If a stage stops

Preserve the failed directory and inspect the stage's `run.json` and the
pipeline's `history.json`, which lists completed stages. The runner has
no resume mode. Fix the input or environment issue and use a new output
directory. Keep hard-linked exports unchanged. A completed alignment
stage can supply a standalone retry. If only scoring failed,
[rescore the complete predictions](../docs/INFERENCE.md#inspect-outputs-and-recover-from-failures).
A manual rescore does not advance the pipeline.
