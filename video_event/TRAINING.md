# Video training

Start with the [asset guide](../docs/ASSETS.md). The full pipeline uses
both Qwen2.5-VL scales, DINOv2, the paired DSEC training and evaluation
media, image instructions and STAR instructions with their paired media.
MVBench is only used for transfer evaluation.

Run commands from the repository root. Select one allocated CUDA device
with bfloat16 support. The examples use GPU 0. Use a fresh directory for
every run and keep it on a filesystem that supports hard links.

```sh
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
```

## Run the pipeline

The [runner](pipeline.py) starts each stage in its own process. It trains
3B first, evaluates it on DSEC, then trains and evaluates 7B with the same
exposure gate. This path trains all video components and passes the newly
generated weights to the next stage. Use the first command for a short
end-to-end check with real inputs. The second starts the full budget.

```sh
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
python -m video_event.pipeline --seed 42 --output runs/full42
```

The default starting points are the original EventMLLM mergers installed at
`external/eventmllm/{3B,7B}/best.pt`. Stage 1 checks each file against the
[reference hashes](../external/sha256.json). The paper video checkpoints
from `artifacts/model/` are useful for isolating stages below. The pipeline
can train without those video checkpoint files.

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

## Inspect individual stages

These examples exercise each step in isolation. The Stage 2, gate and LoRA
commands use **downloaded reference inputs** from `artifacts/model/paper/`.
Use the runner above to connect newly trained outputs throughout.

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

### LoRA · Mixed image and video instructions

```sh
python -m video_event.train_lora --scale 3B --seed 42 --weights artifacts/model/paper --smoke --output runs/lora
```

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
Both schedules use the same underlying image and STAR pools. For isolated
7B runs change the scale and the input file paths to 7B for Stage 1,
Strong and LoRA. Keep the 3B gate. Remove `--smoke` for full training.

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

See [evaluation](../evaluation/README.md) for the separate DSEC counting
scopes and the paper's denominators.
