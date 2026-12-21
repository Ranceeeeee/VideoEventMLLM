# Data and checkpoints

[Environment](../README.md#1-environment) · [Inference](INFERENCE.md) · [Training](../video_event/TRAINING.md) · [Path reference](../datasets/README.md)

Run from the repository root. Sign in with `hf auth login` on the download host. The [model](https://huggingface.co/Rancesama/Video-Event-MLLM) and [dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) require access. Keep `HF_HUB_OFFLINE` unset until downloads finish.

## Choose a download

| `--scope` | What you get | Download |
| --- | --- | ---: |
| `dsec-native` | DSEC evaluation only, either RGB baseline | 22.70 GB |
| `dsec-3b` / `dsec-7b` | Evaluation and one paper model | 23.96 / 24.44 GB |
| `dsec-all` | Evaluation, both seeds and all ablations | 37.57 GB |
| `alignment` | DSEC train and validation clips | 27.67 GB |
| `gate-paper` / `gate-seed43` | Alignment data and both frozen gate inputs | 27.81 GB |
| `shared-gates` | Both trained gates with their provenance | 157 KB |
| `training` | DSEC, instruction indexes and restoration tools | 50.36 GB |
| `all` | All weights, data and tools | 65.23 GB |

```sh
scope=dsec-3b
python fetch.py --scope "$scope" --plan
python fetch.py --scope "$scope" --download
python fetch.py --scope "$scope" --verify
```

[fetch.py](../fetch.py) verifies [pinned files](artifacts.json) and reuses matching downloads. Use a filesystem with hard links. Allow an extra 22.68 GB to extract DSEC evaluation or 50.28 GB for all DSEC media, plus space for external inputs and outputs.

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
python external/verify.py --mode ours --scale 3B
```

Switch to `--scale 7B` for 7B. Use `--mode native` for Qwen alone. [File layout](../external/README.md)

## DSEC inference

After a `dsec-*` download, unpack the evaluation split and check the 57 synchronized segments. Then [run inference](INFERENCE.md). You can stop here for DSEC.

```sh
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets
python datasets/verify.py datasets --dsec-only --media
```

## Restore the full workspace

For both scales, download [Qwen and DINOv2](#provide-the-external-models) first. Use `training` for the pipeline or `all` to include published weights and ablations.

```sh
python fetch.py --scope training --download
```

### A. Before warm start · image MLP

Choose one [EventMLLM](https://github.com/CheungBH/EventMLLM) source. These upstream assets are separate from our Hub downloads.

- **Original MLPs** for the paper recipe. Place `checkpoints/qwen{3b,7b}/indicator/checkpoints/best.pt` under `upstream/EventMLLM_release/`. Run the installer below after the `training` or `all` download.
- **Fresh MLPs.** Put 2,241 train and 237 validation pairs in `datasets/EventMLLM/{train,val}/{RGB,event}/`. [Train both scales](../single_frame/README.md) and pass `--single-frame-root runs/pretrain`. Skip the installer.

```sh
python artifacts/model/tools/install_initializers.py --upstream upstream/EventMLLM_release --code .
python external/verify.py
```

### B. After warm start · V-EventMLLM

```sh
python artifacts/dataset/tools/unpack.py --output datasets
python datasets/verify.py datasets --alignment-only --paths
python datasets/verify.py datasets --dsec-only --media
```

**Alignment or gate only.** With `alignment`, `gate-paper` or `gate-seed43`, unpack using `--groups train val`. See the [clip and gate sampling rules](../datasets/README.md#dsec-training-and-validation) and [stage commands](../video_event/TRAINING.md#inspect-individual-stages).

**Mixed LoRA.** Provide `train.json`, `train/RGB/` and `train/event/` from EventMLLM in `datasets/EventMLLM/` for either initialization. This step restores a smaller instruction pool under `datasets/media/EventMLLM/{rgb,event}/`. Also prepare STAR below.

```sh
python artifacts/dataset/tools/restore_image_qa.py datasets/EventMLLM datasets
```

### STAR and MVBench

Place [STAR](https://github.com/csbobby/STAR_Benchmark) `STAR_train.json` and `STAR_val.json` under `upstream/STAR/annotations/`. For MVBench transfer add [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) task JSONs under `upstream/MVBench/json/`. Omit the corresponding flag if using just one source.

```sh
python artifacts/dataset/tools/restore_video_labels.py \
  --star upstream/STAR/annotations --mvbench upstream/MVBench/json --output datasets
```

Supply matching RGB and simulated event videos at the [recorded paths](../datasets/README.md#instructions-and-transfer). **Restoring labels does not create event videos.** See `artifacts/dataset/VIDEO_SOURCES.md` for the simulator settings. Exact reconstruction from RGB alone is unverified.

With all inputs installed, verify 15 manifests and decode the sampled videos before [training](../video_event/TRAINING.md) or [transfer](../video_event/TRANSFER.md).

```sh
python datasets/verify.py datasets --media
python artifacts/dataset/tools/check_video.py --code . --data datasets
```
