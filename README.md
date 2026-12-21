<div align="center">

# V-EventMLLM

**Learning Robust Video Understanding under Extreme Illumination with Event Streaming**

[Model weights](https://huggingface.co/Rancesama/Video-Event-MLLM) · [Dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) · [Results](evaluation/README.md#dsec-results) · [Citation](docs/citation.bib)

</div>

V-EventMLLM pairs RGB video with synchronized events so Qwen2.5-VL can answer questions in dark or overexposed scenes.

| Original RGB | Darkened RGB · 0.2× | Synchronized events |
|:--:|:--:|:--:|
| ![Road near Interlaken](docs/brightness_1.png) | ![The same road in low light](docs/brightness_0.2.png) | ![Event rendering at the same instant](docs/event.png) |

**Use released checkpoints** → [Environment](#1-environment) · [Base models](#21-prepare-the-base-models) · [Download for DSEC](#22-download-a-released-model-for-dsec) · [Run and score](#3-benchmark-inference)

**Train your own model** → [Environment](#1-environment) · [Base models](#21-prepare-the-base-models) · [Prepare training data](#23-prepare-training-data) · [Train and export](#4-training)

## 1. Environment

Use Linux, Bash and **one visible GPU** with bfloat16 support. Run the examples from the repository root. Choose a filesystem that supports hard links and a fresh output directory for each run.

```sh
git clone https://github.com/Ranceeeeee/VideoEventMLLM.git
cd VideoEventMLLM
conda create -n vemllm python=3.10 pip -y
conda activate vemllm
python -m pip install -r requirements.txt
python -m pip check
```

## 2. Data and checkpoints

### 2.1 Prepare the base models

The [model weights](https://huggingface.co/Rancesama/Video-Event-MLLM) and [dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) are public. You can download them without a Hugging Face account. Signing in with `hf auth login` is optional.

Download Qwen2.5-VL-Instruct and DINOv2 separately. For the example below, use **Qwen 3B**. The full training pipeline needs **both 3B and 7B**.

<details>
<summary>Download Qwen2.5-VL-Instruct · choose 3B, 7B or both</summary>

**3B**

```sh
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir external/qwen/3B \
  --revision 66285546d2b821cf421d4f5eb2576359d3770cd3
```

**7B**

```sh
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir external/qwen/7B \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5
```

</details>

<details>
<summary>Download DINOv2 ViT-B/14 · shared by both scales</summary>

```sh
mkdir -p external/dinov2
git clone https://github.com/facebookresearch/dinov2.git external/dinov2/repo
git -C external/dinov2/repo checkout --detach 7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o external/dinov2/dinov2_vitb14_pretrain.pth
```

</details>

Verify the [external files](docs/ASSETS.md#provide-the-external-models) with `python external/verify.py --mode ours --scale 3B`. Use `7B` for the larger model or omit `--scale 3B` to check both. Native RGB needs only Qwen and uses `--mode native`.

### 2.2 Download a released model for DSEC

For **3B inference** (23.96 GB download, plus 22.68 GB for extraction), download the trained components and evaluation split, unpack the clips and verify both streams and the checkpoint hashes. You can skip all training data and go straight to [inference](#3-benchmark-inference).

```sh
python fetch.py --scope dsec-3b --download &&
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets &&
python datasets/verify.py datasets --dsec-only --media &&
python checkpoints/verify.py --root artifacts/model --variant paper/3B
```

- **Weights** land in `artifacts/model/paper/`. The loader reads `3B/kl_strong.pt`, `shared/exposure_gate.pt` and `3B/lora/`. Pass the **parent directory** `artifacts/model/paper` to `--weights`.
- **DSEC** uses `datasets/dsec/RGB/<segment_id>/` and `datasets/dsec/event/<segment_id>/`. Keep both folders intact. The [manifest](datasets/README.md#dsec-inference) pairs frames by `source_indices` even when the folder lengths differ.
- **Other models** use `dsec-7b` and `paper/7B` for 7B, `dsec-native` for evaluation data alone, or `dsec-all` for both scales and ablations. See [sizes and download options](docs/ASSETS.md#choose-a-download).

### 2.3 Prepare training data

For a **new training run**, begin here after [the base models](#21-prepare-the-base-models). The `training` download (50.36 GB) includes DSEC train, validation and evaluation data, schedules and preparation tools. Allow another 50.28 GB for extraction. You can skip the released video weights because the pipeline builds its own.

```sh
python fetch.py --scope training --download &&
python artifacts/dataset/tools/unpack.py --groups train val evaluation \
  --output datasets &&
python datasets/verify.py datasets --alignment-only --paths &&
python datasets/verify.py datasets --dsec-only --media
```

Prepare these additional inputs from their original providers before launching the full pipeline.

| Used by | What you supply | What to do next |
| --- | --- | --- |
| Stage 1 initialization | [EventMLLM](https://github.com/CheungBH/EventMLLM) image mergers or paired training and validation images | [Choose one warm start](#41-choose-the-single-frame-initialization) |
| Image LoRA | `train.json` and `train/{RGB,event}/` under `datasets/EventMLLM/` | Restore 9,318 training and 256 validation questions |
| Video LoRA | [STAR](https://github.com/csbobby/STAR_Benchmark) train and validation annotations plus paired RGB and event videos | Restore 8,000 training and 1,000 validation questions |

Both warm starts need the two LoRA inputs. Put `STAR_train.json` and `STAR_val.json` under `upstream/STAR/annotations/` and the paired videos under [`datasets/media/STAR/`](datasets/README.md#instructions-and-transfer). The label tools do not generate event videos.

```sh
python artifacts/dataset/tools/restore_image_qa.py datasets/EventMLLM datasets &&
python artifacts/dataset/tools/restore_video_labels.py \
  --star upstream/STAR/annotations --output datasets &&
python artifacts/dataset/tools/check_video.py \
  --code . --data datasets --groups instructions
```

See [stage-specific downloads and checks](docs/ASSETS.md#restore-the-full-workspace) if you only need alignment, gate fitting or LoRA.

## 3. Benchmark inference

### 3.1 Test the released checkpoint

After [`dsec-3b` setup](#22-download-a-released-model-for-dsec), run a short check. The model answers four questions twice on one clip at 0.05×, 1× and 20× brightness. The repeated answers must agree. Expect `complete.json` and 12 rows in `predictions.jsonl`.

```sh
python -m video_event.infer --scale 3B --arm ours --weights artifacts/model/paper \
  --smoke --output runs/check_3b
```

### 3.2 Run and score DSEC

Use a new directory for the full run. Each model produces **3,876 answers** from 57 segments × 17 brightness levels × 4 tasks. The second command scores the predictions on CPU.

```sh
out=runs/dsec/3B_ours
python -m video_event.infer --scale 3B --arm ours \
  --weights artifacts/model/paper --output "$out" &&
python -m evaluation dsec --predictions "$out/predictions.jsonl" \
  --output "$out/scores.json"
```

Run the **Native RGB baseline** on the same clips with the same Qwen scale. This uses the original Qwen weights.

```sh
out=runs/dsec/3B_native
python -m video_event.infer --scale 3B --arm native --output "$out" &&
python -m evaluation dsec --predictions "$out/predictions.jsonl" \
  --output "$out/scores.json"
```

In each `scores.json`, compare accuracy and F1 for the [three choice tasks](evaluation/README.md#dsec). For Counting, report MAE with the valid count for each model. The [paper results](evaluation/README.md#dsec-results) use the `gamma` development subset. Scores for `all57` and `v0` are reported separately.

For [7B inference](docs/INFERENCE.md#3-generate-and-score-a-full-run), download the matching bundle and change `3B` in the scale and output paths to `7B`.

### 3.3 Ablations and transfer benchmarks

| Experiment | Required inputs | Instructions |
| --- | --- | --- |
| DSEC ablations | `dsec-all` | [RGB LoRA, no temporal alignment, no gate, no LoRA](docs/INFERENCE.md#rgb-fine-tuning-and-component-ablations) |
| STAR · 519 questions, 8,823 answers per model | [STAR labels and paired videos](docs/ASSETS.md#star-and-mvbench) | [3B comparison](video_event/TRANSFER.md#full-star-comparison-at-3b) |
| MVBench · 3,786 of 4,000 questions, 64,362 answers per model | [MVBench and STAR media](docs/ASSETS.md#star-and-mvbench) | [7B comparison](video_event/TRANSFER.md#full-mvbench-comparison-at-7b) |

## 4. Training

### 4.1 Choose the single-frame initialization

Prepare [training data](#23-prepare-training-data) first. Choose **one** of the following starting points for Stage 1.

**Option A · Use the original image MLPs.** Place the two EventMLLM checkpoints at `upstream/EventMLLM_release/checkpoints/qwen{3b,7b}/indicator/checkpoints/best.pt`. The installer checks both files and copies them to `external/eventmllm/{3B,7B}/best.pt`.

```sh
python artifacts/model/tools/install_initializers.py \
  --upstream upstream/EventMLLM_release --code . &&
python external/verify.py
```

**Option B · Train new image MLPs.** Supply [2,241 training and 237 validation pairs](single_frame/README.md#inputs-and-checks) in `datasets/EventMLLM/{train,val}/{RGB,event}/`. With Qwen and DINOv2 frozen, the merger learns to reconstruct normal-light RGB tokens from altered RGB and synchronized events. Each scale trains for 30 epochs and keeps the lowest validation loss.

```sh
python -m single_frame.train --check-only --data datasets/EventMLLM &&
python -m single_frame.train --scale 3B --seed 42 --output runs/pretrain/3B &&
python -m single_frame.train --scale 7B --seed 42 --output runs/pretrain/7B
```

Keep `best.pt` and `complete.json` together under each scale. Seed 42 is a new [image training run](single_frame/README.md#recipe-and-provenance). Its weights can differ from the original release.

### 4.2 What each video stage learns

The [pipeline](video_event/TRAINING.md#run-the-pipeline) finishes **3B before 7B** and checks the saved weights between stages. Paths below are relative to the run's `weights/` directory.

1. **Stage 1 · Frame reconstruction.** Initialize the merger from the matching image MLP. Update only the merger on 900 DSEC clips, each with 12 paired frames, and validate on 108 clips. After six epochs (900 updates), `<scale>/stage1.pt` initializes Stage 2.

2. **Stage 2 · Temporal alignment.** Start each branch independently from Stage 1. Add a KL loss to match frame similarities over time and train for another 900 updates per branch. Both scales produce `<scale>/kl_strong.pt` for LoRA and inference. The 3B run also produces `3B/kl_medium.pt` for gate training.

3. **Shared exposure gate.** Freeze the 3B Stage 1 and Medium mergers. Train the gate to mix RGB and fused tokens per frame. Fit the uniform and exposure-balanced objectives for 60 epochs each and export the `normal_balanced` checkpoint as `shared/exposure_gate.pt`. The 7B run reuses this gate.

4. **Mixed LoRA.** Freeze the scale's Strong merger, the shared gate and the base model. Update only the rank-128 language adapters for 1,500 steps, each with three image questions and one STAR question. The pipeline saves `<scale>/lora/` and records the component hashes in `<scale>/export.json`.

5. **DSEC evaluation.** Reload Strong, the shared gate and LoRA from the export. Check the loaded hashes, generate predictions and score each full run.

For separate commands, see [individual stages](video_event/TRAINING.md#inspect-individual-stages), [train only the gate](video_event/TRAINING.md#train-only-the-gate-from-released-heads) or [reuse a released gate](video_event/TRAINING.md#reuse-a-released-gate).

### 4.3 Run the pipeline and check the export

Use the commands for your chosen initialization. Both options follow the [paper video training schedule](video_event/TRAINING.md#seeds-outputs-and-evaluation).

1. Run a **short check** with `--smoke`. Look for ten completed stages in `runs/check42/complete.json` and 12 DSEC answers per scale.
2. Launch **full training** with the second command, using a fresh output directory. Follow completed stages in `runs/full42/history.json`.

**Option A · Original image MLPs**

```sh
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
```

```sh
python -m video_event.pipeline --seed 42 --output runs/full42
```

<details>
<summary>Option B · Run the same steps with your newly trained image MLPs</summary>

Point `--single-frame-root` at the parent of `3B/` and `7B/`. Full training requires both full image runs.

```sh
python -m video_event.pipeline --seed 42 --single-frame-root runs/pretrain \
  --smoke --output runs/check42
```

```sh
python -m video_event.pipeline --seed 42 --single-frame-root runs/pretrain \
  --output runs/full42
```

</details>

A successful full run writes `runs/full42/complete.json` and `runs/full42/{3B,7B}/dsec/{predictions.jsonl,scores.json}`. To [deploy the trained model](docs/INFERENCE.md#4-deploy-a-trained-export-on-another-machine), keep the `weights/` tree intact. You can verify it with a new inference run.

```sh
python -m video_event.infer --scale 3B --arm ours --weights runs/full42/weights \
  --smoke --output runs/reload_3b
```

---

Images adapted from [DSEC](https://dsec.ifi.uzh.ch/) by Mathias Gehrig, Willem Aarents, Daniel Gehrig and Davide Scaramuzza (2021). Frames were sampled, resized and darkened, and events rendered under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
