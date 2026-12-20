# Video training

[Assets](../docs/ASSETS.md) · [Single-frame training](../single_frame/README.md) · [DSEC inference](../docs/INFERENCE.md) · [Transfer](TRANSFER.md) · [Scoring](../evaluation/README.md)

Start with the [asset guide](../docs/ASSETS.md). The full pipeline uses
both Qwen2.5-VL scales, DINOv2, the paired DSEC training and evaluation
media, image instructions and STAR instructions with their paired media.
MVBench is only used for transfer evaluation.

Run commands from the repository root. Select one allocated CUDA device
with bfloat16 support. Keep any device assignment set by your scheduler.
Use a fresh directory for every run and a filesystem that supports hard links.

```sh
# export CUDA_VISIBLE_DEVICES=0  # Only if GPU 0 is assigned to you.
export HF_HUB_OFFLINE=1
```

### Choose a starting point

| Goal | Entry point |
| --- | --- |
| Reproduce the video training recipe | [Run the pipeline](#run-the-pipeline) with the original image mergers |
| Start with image pairs | [Train new image mergers](#start-with-newly-trained-single-frame-mergers), then supply their common parent directory |
| Test one scale or one stage | [Inspect individual stages](#inspect-individual-stages) |
| Evaluate downloaded checkpoints | [Run inference](../docs/INFERENCE.md) directly |

The examples use `datasets/` and `external/`. For different locations,
pass `--data` and `--external` to the video runner. The image trainer's
`--data` points one level deeper, at the paired EventMLLM image directory.

## Run the pipeline

The [runner](pipeline.py) starts each stage in its own process. It trains
3B first, evaluates it on DSEC, then trains and evaluates 7B with the same
exposure gate. This path trains all video components and passes the newly
generated weights to the next stage. A short check with real inputs
exercises all ten stages. It omits full DSEC scoring.

```sh
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
```

After checking `runs/check42/complete.json`, start a separate full run.

```sh
python -m video_event.pipeline --seed 42 --output runs/full42
```

The default starting points are the original EventMLLM mergers installed at
`external/eventmllm/{3B,7B}/best.pt`. Stage 1 checks each file against the
[reference hashes](../external/sha256.json). The paper video checkpoints
from `artifacts/model/` are useful for isolating stages below. The pipeline
can train without those video checkpoint files.

The table follows the actual process order. All paths in the right column
are relative to the pipeline output, such as `runs/full42/`.

| Step | Inputs | Artifact consumed downstream |
| --- | --- | --- |
| 1 · 3B Stage 1 | 3B image merger | `weights/3B/stage1.pt` |
| 2 · 3B Strong | 3B Stage 1 | `weights/3B/kl_strong.pt` |
| 3 · 3B Medium | The same 3B Stage 1 | `weights/3B/kl_medium.pt` |
| 4 · Shared gate | 3B Stage 1 and 3B Medium | `weights/shared/exposure_gate.pt` |
| 5 · 3B mixed LoRA | 3B Strong and the shared gate | `weights/3B/lora/` and `weights/3B/export.json` |
| 6 · 3B DSEC | Complete 3B export | `3B/dsec/predictions.jsonl` |
| 7 · 7B Stage 1 | 7B image merger | `weights/7B/stage1.pt` |
| 8 · 7B Strong | 7B Stage 1 | `weights/7B/kl_strong.pt` |
| 9 · 7B mixed LoRA | 7B Strong and the gate from step 4 | `weights/7B/lora/` and `weights/7B/export.json` |
| 10 · 7B DSEC | Complete 7B export | `7B/dsec/predictions.jsonl` |

### Start with newly trained single-frame mergers

Follow [single-frame training](../single_frame/README.md) to create new
image mergers. The following short runs test both handoffs.

```sh
python -m single_frame.train --scale 3B --data datasets/EventMLLM --seed 42 --smoke --output runs/image_check/3B
python -m single_frame.train --scale 7B --data datasets/EventMLLM --seed 42 --smoke --output runs/image_check/7B
python -m video_event.pipeline --single-frame-root runs/image_check --seed 42 --smoke --output runs/video_check
```

Keep each scale's `best.pt` and `complete.json` together. The runner checks
both scales before launching Stage 1. Stage 1 then verifies its own scale,
step count, seed metadata and checkpoint SHA-256. The image seed is recorded
independently of the video seed. Full video training requires a complete
2,130-step image run per scale. A one-step checkpoint is restricted to smoke
tests. Refitting the image model creates a new experiment because the
historical single-frame seed is unknown.

For a full experiment, train both image models at full budget and use the
following sequence. The three outputs are independent of the short runs.

```sh
python -m single_frame.train --scale 3B --data datasets/EventMLLM --seed 42 --output runs/pretrain/3B
python -m single_frame.train --scale 7B --data datasets/EventMLLM --seed 42 --output runs/pretrain/7B
python -m video_event.pipeline --single-frame-root runs/pretrain --seed 42 --output runs/video
```

## Inspect individual stages

These examples exercise each step in isolation. The Stage 2, gate and LoRA
commands use **downloaded reference inputs** from `artifacts/model/paper/`.
Use the runner above to connect newly trained outputs throughout.
The runner always trains both scales. The individual commands below
accept `--scale` to run just the stage you need.

### Stage 1 · Frame reconstruction

```sh
python -m video_event.train_alignment --scale 3B --stage stage1 --seed 42 --smoke --output runs/stage1
```

To test a fresh image merger, add `--single-frame-root runs/image_check`.
The 900 training clips and 108 validation clips each contain 12 paired
frames. Normal-light RGB supplies teacher features. Brightness changes
affect only the student RGB. The frozen encoders produce 144 tokens per
frame at width 2,048 for 3B or 3,584 for 7B. The merger minimizes patch
mean squared error (MSE).

Full training uses Adam at 1e-4 with six clips per update for six epochs of
150 updates each. Validation records frame MSE plus 0.25 times the mean
temporal difference MSE over lags 1, 2 and 4. The diagnostic `best.json`
tracks that score. **Stage 2 uses epoch 6.** A smoke run performs one update
on two clips and validates on one clip.

### Stage 2 · Temporal relation alignment

```sh
python -m video_event.train_alignment --scale 3B --stage strong --seed 42 --initial artifacts/model/paper/3B/stage1.pt --smoke --output runs/strong
python -m video_event.train_alignment --scale 3B --stage medium --seed 42 --initial artifacts/model/paper/3B/stage1.pt --smoke --output runs/medium
```

Both 3B branches start independently from the same Stage 1 head. The 7B
branch uses its own Stage 1 head and trains Strong only. To test a local
Stage 1 output, point `--initial` at its `epoch01.pt` for smoke or
`epoch06.pt` for full training and keep the matching `complete.json` beside it.

The [alignment loss](train_alignment.py) adds a teacher-to-student KL term
to patch MSE. Each row is a distribution over cosine similarities to the
other frames, excluding the frame itself. The temperature is 0.005. The
fixed KL coefficients are 0.42686905723726426 for 3B Strong,
0.12806071717117928 for 3B Medium and 0.4268691 for 7B Strong. Each
branch follows the Stage 1 update budget. Both stages reload every saved
epoch and check that the merger reproduces its output.

To check **only the 7B alignment path**, run the following pair. The second
command consumes the first command's new output. There is no 7B Medium
branch. For full training, change the output paths, remove both smoke flags
and use the new Stage 1 `epoch06.pt`.

```sh
python -m video_event.train_alignment --scale 7B --stage stage1 --seed 42 --smoke --output runs/align7b/stage1
python -m video_event.train_alignment --scale 7B --stage strong --seed 42 --initial runs/align7b/stage1/epoch01.pt --smoke --output runs/align7b/strong
```

### Gate · Shared exposure control

```sh
python -m video_event.train_gate --scale 3B --seed 20261008 --stage1 artifacts/model/paper/3B/stage1.pt --medium artifacts/model/paper/3B/kl_medium.pt --smoke --output runs/gate
```

The [gate](train_gate.py) trains on the mean reconstruction error of the
frozen **3B Stage 1 and 3B Medium** heads. It receives a pooled 768-dimensional
DINO feature and five RGB statistics. Two frames per clip from 450 training
and 108 validation clips yield 6,300 and 3,672 observations, respectively.
The code checks the scalar quadratic objective against direct token
reconstruction at five gate values.

The uniform and normal-balanced arms use matching batches for 60 epochs
of 13 updates. The balanced arm weights normal, near-normal and extreme
exposures by 0.4, 0.2 and 0.4. The runner shares its best validation
checkpoint, `normal_balanced/best.pt`, across both scales. Smoke mode
uses one training and one validation clip and 13 updates per arm.

For a local 3B handoff, train Medium using the local Stage 1 checkpoint
as `--initial`. Then give the gate the **same** Stage 1 file and the
resulting Medium file. Each stage directory must retain its completion
record. With `runs/stage1` from the earlier smoke command, use the following.

```sh
python -m video_event.train_alignment --scale 3B --stage medium --seed 42 --initial runs/stage1/epoch01.pt --smoke --output runs/medium_local
python -m video_event.train_gate --scale 3B --seed 20261008 --stage1 runs/stage1/epoch01.pt --medium runs/medium_local/epoch01.pt --smoke --output runs/gate_local
```

### LoRA · Mixed image and video instructions

```sh
python -m video_event.train_lora --scale 3B --seed 42 --weights artifacts/model/paper --smoke --output runs/lora
python -m video_event.train_lora --scale 7B --seed 42 --weights artifacts/model/paper --smoke --output runs/lora_7b
```

Choose either command independently. For 7B the loader takes
`7B/kl_strong.pt` and `shared/exposure_gate.pt` from the same reference
root. An isolated invocation writes `lora/adapter_model.safetensors`,
`lora/adapter_config.json` and a completion record under its output
directory. Inference requires a complete bundle. The pipeline assembles
the visual weights, adapter and checked export record automatically.

Each scale uses its **Strong** merger and the shared gate. All visual
modules stay frozen. The [trainer](train_lora.py) adapts the language model
with rank 128, alpha 64, dropout 0.05 and learning rate 2e-7. Each update
accumulates three image questions and one STAR question. The fixed schedule
consumes 4,500 image and 1,500 video examples over 1,500 updates. Both
validation pools run every 500 steps. The final adapter is exported and
compared tensor by tensor with the trained adapter. Smoke mode runs two
updates and skips validation.

Image questions use native image prompts. STAR windows are sampled at
6 Hz, capped at 12 frames and trimmed to an even common RGB/event prefix.
The actual RGB time span determines the frame rate. Each frame is duplicated
at the processor interface so the trainer can insert 144 fused tokens per
original frame. The trainer checks the answer masks and measures gradient
contributions from both types of example. LoRA training uses the slow image
processor. Alignment and inference use the fast processor.

## Seeds, outputs and evaluation

| Video run | Alignment and LoRA | Gate | Mixed schedule | Inference | Reference input root |
| --- | ---: | ---: | ---: | ---: | --- |
| Original | 42 | 20261008 | 20261013 | 0 | `artifacts/model/paper` |
| Second training run | 43 | 43 | 43 | 0 | `artifacts/model/seed43` |

Use `--seed 43` on the runner to switch all training seeds together.
Both schedules use the same underlying image and STAR pools. When testing
individual stages, keep the input run and all seeds in the same table row.
The LoRA training seed selects the schedule automatically.

```sh
python -m video_event.pipeline --seed 43 --smoke --output runs/check43
```

Each successful stage writes `complete.json`. The runner records
`history.json` and exports hard links under `weights/`. Keep the run
immutable. Full runs produce `3B/dsec/scores.json` and
`7B/dsec/scores.json`. Smoke exports only support smoke inference.
To reuse a completed pipeline's weights in a separate DSEC run, use a new
output directory and the exported `weights/` directory.

```sh
python -m video_event.infer --arm ours --scale 3B --weights runs/full42/weights --output runs/recheck_3b
python -m evaluation dsec --predictions runs/recheck_3b/predictions.jsonl --output runs/recheck_3b/scores.json
```

See [DSEC inference](../docs/INFERENCE.md) for deployment and ablations,
[transfer inference](TRANSFER.md) for STAR and MVBench, and
[scoring](../evaluation/README.md) for the counting denominators.

## If a stage stops

1. Preserve the output directory and error log. Check `history.json`
   for finished stages and the affected stage's `run.json` for arguments.
   The history first appears after a successful stage. A full run is
   complete only when the top-level `complete.json` exists and both
   per-scale score files are present.
2. Correct the input mismatch, missing media or environment error.
   The runner has no optimizer or pipeline resume option. Keep partial
   checkpoints separate. Use a new output directory for another run.
3. For an isolated retry, a completed Stage 1 can seed a new temporal
   branch. The gate also accepts completed, matching Stage 1 and Medium
   outputs. Preserve their `complete.json` files and avoid editing the
   hard-linked weights.
4. If only scoring failed, follow the [inference recovery steps](../docs/INFERENCE.md#inspect-outputs-and-recover-from-failures)
   for that completed prediction file. A manual rescore does not advance
   a stopped pipeline to the next scale.
