# Video training

[Assets](../docs/ASSETS.md) · [Image training](../single_frame/README.md) · [DSEC inference](../docs/INFERENCE.md) · [STAR and MVBench](TRANSFER.md) · [Scoring](../evaluation/README.md)

Run in Bash from the repository root. Expose **one GPU** with bfloat16
support for training. Give each run a fresh directory on a filesystem
that supports hard links.

### Choose a starting point

| Starting point | What to do |
| --- | --- |
| Original EventMLLM image mergers | Install `external/eventmllm/{3B,7B}/best.pt` and [run the pipeline](#run-the-pipeline). |
| Fresh image pairs | [Train the image mergers](#start-with-newly-trained-single-frame-mergers) and pass their parent directory. |
| Gate training only | [Download the two 3B heads and fit a new gate](#train-only-the-gate-from-released-heads). |
| Existing gate | [Reuse a released gate](#reuse-a-released-gate) while training the other components. |
| One scale or one component | [Run individual stages](#inspect-individual-stages). |
| Completed model | Go straight to [DSEC inference](../docs/INFERENCE.md). |

## Run the pipeline

Prepare the [training assets](../docs/ASSETS.md#restore-the-full-workspace)
with `--scope training`. The [runner](pipeline.py) processes **3B, then 7B**.
It needs both Qwen2.5-VL scales, DINOv2, DSEC training and evaluation
clips, image instructions and paired STAR instruction videos. The default
route checks the original image mergers against [their hashes](../external/sha256.json)
and trains all video components locally.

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

The runner fits one gate during the 3B pass. It reloads each scale's
export for frozen DSEC inference and checks the component hashes in
`<scale>/dsec/binding.json` against `weights/<scale>/export.json`. Smoke
runs generate 12 answers per scale. Full runs generate 3,876 per scale
and score them on CPU. To change the default roots, pass `--data` and
`--external`.

### Start with newly trained single-frame mergers

Follow the [image input checks](../single_frame/README.md#inputs-and-checks)
first. This alternative does not require the original EventMLLM checkpoints.
The image seed is independent of the video seed. Retraining the image
mergers creates a new experiment.

```sh
python -m single_frame.train --scale 3B --seed 42 \
  --data datasets/EventMLLM --output runs/pretrain/3B &&
python -m single_frame.train --scale 7B --seed 42 \
  --data datasets/EventMLLM --output runs/pretrain/7B &&
python -m video_event.pipeline --single-frame-root runs/pretrain --seed 42 \
  --output runs/video
```

Each image run trains only the merger and selects the lowest validation
loss over epochs 1–30. Keep `best.pt` and `complete.json` together under
each scale. The pipeline checks both before training. For a short test add
`--smoke` to all three commands and use separate paths. Full video runs
require 2,130 image updates per scale.

### Reuse a released gate

With the full training inputs ready, supply the matching published gate
to **skip 3B Medium and gate fitting**.
The other eight stages still run. The pipeline checks the gate against
the selected release and records its source in `weights/shared/gate_source.json`.

```sh
unset HF_HUB_OFFLINE
python fetch.py --scope shared-gates --download &&
python -m video_event.pipeline --seed 42 \
  --pretrained-gate artifacts/model/paper/shared/exposure_gate.pt \
  --output runs/reuse42
```

For seed 43 use `--seed 43` with `artifacts/model/seed43/shared/exposure_gate.pt`
and a fresh output path. Both options also work with `--smoke` or
`--single-frame-root`. Omit `--pretrained-gate` to fit a gate from the new heads.

## Inspect individual stages

These are the same programs the pipeline runs, with **separate output
directories**. The smoke examples connect Stage 1 to both Stage 2 branches
and the gate. The standalone LoRA example uses released visual weights.
The pipeline starts its own stages and builds the input and export records
needed to train and evaluate a new model end to end.

### Stage 1 · Frame reconstruction

Adapt the image merger to video. Only the merger learns. Frozen Qwen
provides the normal-light RGB target and the RGB and event tokens.
Frozen DINOv2 provides illumination features. Only the student's RGB
input varies in brightness. The loss is patch MSE.

Use the [DSEC alignment split](../datasets/README.md#dsec-training-and-validation)
with 900 training and 108 validation clips of 12 frame pairs each. The
`alignment` download supplies these clips. Supply the matching image
merger separately.

```sh
python -m video_event.train_alignment --scale 3B --stage stage1 --seed 42 \
  --smoke --output runs/parts/stage1
```

For a new image merger add `--single-frame-root runs/pretrain`. Check
`runs/parts/stage1/complete.json` for `stage1`, the image checkpoint's
`initial_sha256` and the saved `checkpoint`. Smoke selects `epoch01.pt`.
Full training passes **`epoch06.pt`** to Stage 2.

### Stage 2 · Temporal relation alignment

Start each branch independently from the same Stage 1 merger. Continue
training the merger on the same clips with both encoders frozen. A KL
loss teaches the student which frames resemble each other. **Strong**
feeds LoRA and inference. **Medium** supplies the second 3B gate input.

```sh
python -m video_event.train_alignment --scale 3B --stage strong --seed 42 \
  --initial runs/parts/stage1/epoch01.pt --smoke --output runs/parts/strong
python -m video_event.train_alignment --scale 3B --stage medium --seed 42 \
  --initial runs/parts/stage1/epoch01.pt --smoke --output runs/parts/medium
```

For full training, drop `--smoke`, use fresh directories and pass Stage 1's
`epoch06.pt` to each branch. A matching released `<scale>/stage1.pt` also
works. Check that each branch's `complete.json` records the correct
`stage` and that `initial_sha256` equals the Stage 1 `sha256`. Keep the
completion record alongside each local checkpoint.

For **7B only**, change the scale and output paths for Stage 1 and Strong,
point `--initial` to the 7B Stage 1 file and skip Medium and gate fitting.

<details>
<summary>Alignment schedule and loss</summary>

Each frame yields 144 tokens of width 2,048 for 3B or 3,584 for 7B.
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

The [gate](train_gate.py) learns one weight per frame to blend RGB and
fused tokens. Only the gate trains. Qwen, DINOv2 and both 3B heads stay
frozen. Medium must come from the exact Stage 1 checkpoint supplied here.

Use the local Stage 1 and Medium smoke outputs for a short fit.

```sh
python -m video_event.train_gate --scale 3B --seed 20261008 \
  --stage1 runs/parts/stage1/epoch01.pt --medium runs/parts/medium/epoch01.pt \
  --smoke --output runs/parts/gate
```

For a full fit from local heads, supply both `epoch06.pt` files, use a new
output and omit `--smoke`.

#### Train only the gate from released heads

Start here to fit a gate without running Stage 1 or Stage 2. Prepare
[Hub access](../docs/ASSETS.md) and [Qwen 3B and DINOv2](../docs/ASSETS.md#provide-the-external-models).
`gate-paper` supplies the two frozen heads and DSEC training and validation
clips. This route needs no single-frame initializer, instructions, 7B
model or DSEC evaluation media.

```sh
unset HF_HUB_OFFLINE
python fetch.py --scope gate-paper --download &&
python artifacts/dataset/tools/unpack.py --groups train val --output datasets &&
python datasets/verify.py datasets --alignment-only --paths &&
python external/verify.py --mode ours --scale 3B
```

The CPU check loads both heads and prints their hashes. The next command
performs the full GPU fit. For a one-epoch test add `--smoke` to the
command with `--output` and use a different output directory.

```sh
export HF_HUB_OFFLINE=1
python -m video_event.train_gate --scale 3B --seed 20261008 \
  --stage1 artifacts/model/paper/3B/stage1.pt \
  --medium artifacts/model/paper/3B/kl_medium.pt --check-only &&
python -m video_event.train_gate --scale 3B --seed 20261008 \
  --stage1 artifacts/model/paper/3B/stage1.pt \
  --medium artifacts/model/paper/3B/kl_medium.pt --output runs/gate42
```

Check `runs/gate42/complete.json` for both hashes in `training_bases`,
`arm=normal_balanced` and `smoke=false`. The selected weights are in
`runs/gate42/normal_balanced/best.pt`. For the second run, use
`gate-seed43`, change `paper` to `seed43` in both paths, pass `--seed 43`
to both Gate commands and write to `runs/gate43`.

This standalone fit ends at the gate. The pipeline's `--pretrained-gate`
checks for an exact released file. To train LoRA with a freshly fitted
gate, let the pipeline fit and pass it forward automatically.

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

Adapt Qwen's language layers to answer image and video questions. Only
the LoRA parameters learn. The base weights, Strong merger, DINOv2 and
gate stay frozen. For these standalone examples, prepare the
[instruction data and released weights](../docs/ASSETS.md#restore-the-full-workspace)
using `--scope all`.

```sh
python -m video_event.train_lora --scale 3B --seed 42 --weights artifacts/model/paper \
  --smoke --output runs/parts/lora_3b
python -m video_event.train_lora --scale 7B --seed 42 --weights artifacts/model/paper \
  --smoke --output runs/parts/lora_7b
```

Choose either scale. The [trainer](train_lora.py) accepts a matching release
root or the pipeline's `weights/` with `<scale>/inputs.json`. For a full run,
omit `--smoke` and use a fresh directory. Check `complete.json` for 1,500
steps, the two visual weight hashes and the adapter hashes. The adapter
and config are under `lora/`. Only the pipeline assembles a complete
[inference export](../docs/INFERENCE.md#4-deploy-a-trained-export-on-another-machine).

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
