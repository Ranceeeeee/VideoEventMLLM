# Data and checkpoints

[Environment](../README.md#1-environment) · [Inference](INFERENCE.md) · [Training](../video_event/TRAINING.md) · [Path reference](../datasets/README.md)

Run in Bash from the repository root. The [model](https://huggingface.co/Rancesama/Video-Event-MLLM) and [dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) repositories support anonymous downloads. On the download host, unset `HF_HUB_OFFLINE`. Signing in with `hf auth login` is optional. The plan and verification commands work offline.

## Choose a download

| `--scope` | Contents | Unpack groups | Download |
| --- | --- | --- | ---: |
| `dsec-native` | DSEC evaluation for Native at either scale or an existing export | `evaluation` | 22.70 GB |
| `dsec-3b` / `dsec-7b` | Evaluation and one paper inference bundle | `evaluation` | 23.96 / 24.44 GB |
| `dsec-all` | Evaluation and all released weights, including RGB LoRA and ablations | `evaluation` | 37.57 GB |
| `alignment` | DSEC alignment data only | `train val` | 27.67 GB |
| `gate-paper` / `gate-seed43` | Alignment data and the matching 3B Stage 1 and Medium heads | `train val` | 27.81 GB |
| `shared-gates` | Both fitted gates and provenance | None | 157 KB |
| `training` | All DSEC groups, instruction and transfer indexes, restoration tools and initializer installer | `train val evaluation` | 50.36 GB |
| `all` | Everything in `training` plus all released weights and model records | `train val evaluation` | 65.23 GB |

Set `scope` below. [fetch.py](../fetch.py) checks [pinned sizes and SHA-256](artifacts.json) and reuses matching files under `artifacts/{model,dataset}/` across scopes.

```sh
scope=dsec-3b
python fetch.py --scope "$scope" --plan &&
python fetch.py --scope "$scope" --download &&
python fetch.py --scope "$scope" --verify
```

Use a filesystem with hard links. The unpacker checks each selected shard and writes nine bundled annotations with any group. Allow 22.68 GB extra for evaluation, 27.62 GB for training and validation, or 50.28 GB for both, plus external models, upstream media and outputs.

**External inputs.** Supply Qwen, DINOv2 and any required EventMLLM checkpoints, images, STAR/MVBench videos and event renders separately. The six image and video QA files require upstream labels. **`training` includes the installer and indexes but no model weights.**

## Provide the external models

**Qwen2.5-VL.** Download the [3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) or [7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) snapshot for your scale. The two-scale training pipeline needs both.

```sh
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir external/qwen/3B \
  --revision 66285546d2b821cf421d4f5eb2576359d3770cd3
```

```sh
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir external/qwen/7B \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5
```

**DINOv2 ViT-B/14.** Skip for `native` and `rgb_lora`. For fusion, prepare the [source](https://github.com/facebookresearch/dinov2/tree/7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c) and weights once. Verify before running local PyTorch Hub code.

```sh
mkdir -p external/dinov2
git clone https://github.com/facebookresearch/dinov2.git external/dinov2/repo
git -C external/dinov2/repo checkout --detach 7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o external/dinov2/dinov2_vitb14_pretrain.pth
```

Check the selected scale. Use `--mode native` for Native or RGB LoRA, `--mode ours` for fusion or training without the original image mergers. Omit `--scale` to check both scales.

```sh
python external/verify.py --mode ours --scale 3B
```

## DSEC inference

After any `dsec-*` download, restore the 57 RGB/event segments. Both streams are checked even for Native.

```sh
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets &&
python datasets/verify.py datasets --dsec-only --media
```

Check a paper bundle below, switching to `paper/7B` for 7B. With `dsec-all` or `all`, omit `--variant` to verify every weight. Native skips this check.

```sh
python checkpoints/verify.py --root artifacts/model --variant paper/3B
```

Continue to [inference and scoring](INFERENCE.md) for `predictions.jsonl` and `scores.json` (3,876 answers per model). Skip the training steps.

## Restore the full workspace

For the [two-scale video pipeline](../video_event/TRAINING.md#run-the-pipeline), choose `training` or `all`, supply both Qwen scales and DINOv2, then complete A, B and the STAR instruction steps. MVBench is optional. For just one component, use the corresponding subsection.

### A. Before warm start · image MLP

Choose one route for Stage 1.

**Original initialization.** Obtain the [EventMLLM release](https://github.com/CheungBH/EventMLLM) and place both `checkpoints/qwen{3b,7b}/indicator/checkpoints/best.pt` files under `upstream/EventMLLM_release/`. The installer in `training`, `all` and `dsec-all` checks both sources and copies them to `external/eventmllm/{3B,7B}/best.pt`.

```sh
python artifacts/model/tools/install_initializers.py \
  --upstream upstream/EventMLLM_release --code . &&
python external/verify.py
```

With `alignment` alone, place the matching upstream file directly at `external/eventmllm/<scale>/best.pt` and run `python external/verify.py --mode training --scale 3B` or use `7B`.

**Train fresh image mergers.** This step alone needs no project Hub download. Supply the [EventMLLM image pairs](https://github.com/CheungBH/EventMLLM#preparation) in `datasets/EventMLLM/{train,val}/{RGB,event}/`. Check 2,241 training and 237 validation pairs, then [train the selected scales](../single_frame/README.md).

```sh
python -m single_frame.train --check-only --data datasets/EventMLLM
```

Keep `runs/pretrain/<scale>/{best.pt,complete.json}` together. Pass `--single-frame-root runs/pretrain` to Stage 1 or the pipeline. Skip the installer.

### B. After warm start · V-EventMLLM

**Full video pipeline** (`training` or `all`). Restore all DSEC groups, then prepare both LoRA inputs below. The pipeline produces `weights/` and per-scale DSEC predictions and scores under your run directory.

```sh
python artifacts/dataset/tools/unpack.py --groups train val evaluation \
  --output datasets &&
python datasets/verify.py datasets --alignment-only --paths &&
python datasets/verify.py datasets --dsec-only --media
```

**Alignment or gate fitting only** (`alignment`, `gate-paper`, `gate-seed43`). Restore 900 training and 108 validation clips. The check covers 12 ordered RGB/event pairs per clip.

```sh
python artifacts/dataset/tools/unpack.py --groups train val --output datasets &&
python datasets/verify.py datasets --alignment-only --paths
```

- For [alignment](../video_event/TRAINING.md#inspect-individual-stages), start from A. Full Stage 2 consumes Stage 1's `epoch06.pt` with its `complete.json`.
- For [gate fitting from released heads](../video_event/TRAINING.md#train-only-the-gate-from-released-heads), skip A. Use Qwen 3B, DINOv2 and `artifacts/model/<run>/3B/{stage1,kl_medium}.pt`. Pair `paper` with gate seed `20261008` or `seed43` with `43`. Check both heads with `--check-only` before fitting. Both scales use `normal_balanced/best.pt`.

**Reuse a gate.** `shared-gates` needs only the fetch verification above. Pass `artifacts/model/{paper,seed43}/shared/exposure_gate.pt` for the matching run to [`--pretrained-gate`](../video_event/TRAINING.md#reuse-a-released-gate). The remaining pipeline stages still require their training inputs.

**Mixed LoRA.** Both initialization routes need image QA and STAR instructions. Supply EventMLLM `train.json`, `train/RGB/` and `train/event/` under `datasets/EventMLLM/`. Restore `training/image_{train,val}.json` and 1,672 image pairs under `datasets/media/EventMLLM/{rgb,event}/`.

```sh
python artifacts/dataset/tools/restore_image_qa.py datasets/EventMLLM datasets &&
python artifacts/dataset/tools/restore_image_qa.py datasets/EventMLLM datasets \
  --verify-only
```

For [standalone LoRA](../video_event/TRAINING.md#inspect-individual-stages) with a released Strong head and gate, choose `all`. If skipping DSEC extraction, copy both schedules after restoring image QA. The trainer writes the adapter to `lora/` in the run directory.

```sh
cp -n artifacts/dataset/annotations/training/schedule_*.json datasets/training/
```

### STAR and MVBench

Use `training` for instructions, Native or an existing export. Choose `all` for transfer with released weights. The `dsec-*` scopes omit the label restoration tools.

- **STAR instructions or transfer.** Supply [STAR](https://github.com/csbobby/STAR_Benchmark) `STAR_train.json` and `STAR_val.json` in `upstream/STAR/annotations/`. Restore `training/star_{train,val}.json` and `star/questions.json`.
- **MVBench transfer only.** Supply 19 [task JSONs](https://huggingface.co/datasets/OpenGVLab/MVBench) in `upstream/MVBench/json/` to restore `mvbench/questions.json`.

```sh
# Run only the applicable command(s).
python artifacts/dataset/tools/restore_video_labels.py \
  --star upstream/STAR/annotations --output datasets
python artifacts/dataset/tools/restore_video_labels.py \
  --mvbench upstream/MVBench/json --output datasets
```

For transfer without DSEC extraction, also copy the matching manifest after restoring labels. Set `benchmark=mvbench` for MVBench.

```sh
benchmark=star
cp -n "artifacts/dataset/annotations/$benchmark/media_manifest.json" \
  "datasets/$benchmark/"
```

Supply the paired RGB and simulated event files at the [recorded paths](../datasets/README.md#instructions-and-transfer). Eleven MVBench questions use STAR media. **Restoring labels does not generate event videos.** Exact event reconstruction using `artifacts/dataset/VIDEO_SOURCES.md` remains unverified.

Choose the applicable CPU check. `instructions` verifies scheduled STAR training windows for both seeds and all validation windows. The transfer groups verify the selected benchmark's sampled frames before [inference](../video_event/TRANSFER.md).

```sh
python artifacts/dataset/tools/check_video.py \
  --code . --data datasets --groups instructions
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups star
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups mvbench
```

Only a complete installation with **all 15 manifests** and their media needs the combined checks.

```sh
python datasets/verify.py datasets --media &&
python artifacts/dataset/tools/check_video.py --code . --data datasets
```
