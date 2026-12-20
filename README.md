<div align="center">

# V-EventMLLM

**Learning Robust Video Understanding under Extreme Illumination with Event Streaming**

[Installation](#quick-start) · [Downloads](docs/ASSETS.md) · [Training](#training) · [Inference](docs/INFERENCE.md) · [Results](#dsec-results) · [Citation](docs/citation.bib)

Hugging Face · [Model weights](https://huggingface.co/Rancesama/Video-Event-MLLM) · [Dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) · **Access required**

</div>

V-EventMLLM pairs RGB video with synchronized events to understand scenes when the camera image is very dark or overexposed. A learned merger combines RGB, event and DINOv2 features. An exposure gate blends the fused features with RGB tokens before Qwen2.5-VL answers a question about the video.

| Original RGB | Darkened RGB · 0.2× | Synchronized events |
|:--:|:--:|:--:|
| ![A winding road near Interlaken with a roadside warning sign](docs/brightness_1.png) | ![The same road at one fifth of the RGB brightness](docs/brightness_0.2.png) | ![Event rendering at the same instant](docs/event.png) |

**Does the car enter a tunnel near the end?** No. The road bends left, then right, and the car passes a warning sign. At 0.2× the RGB-only 3B model also predicted a tunnel. V-EventMLLM 3B selected just the two correct statements. The images show one instant at 8 seconds. Both answers used the full 60-frame clip.

| Goal | Start here |
|---|---|
| Run a pretrained 3B or 7B model | [Download and verify the bundle](docs/ASSETS.md) → [Run inference](docs/INFERENCE.md) |
| Train from paired images | [Single-frame MLP](single_frame/README.md) → [Video warm start](video_event/TRAINING.md#start-with-newly-trained-single-frame-mergers) |
| Reproduce video training from the original MLP | [Reconstruction, temporal alignment, gate and LoRA](video_event/TRAINING.md) |
| Score a benchmark | [DSEC](docs/INFERENCE.md) · [STAR and MVBench](video_event/TRANSFER.md) · [Metrics and subsets](evaluation/README.md) |

The original experiment directories `data/`, `evaluate/`, `inference/`, `libs/`, `script/` and `train/` in the GitHub repository remain for reference. The commands here use `datasets/` for prepared data.

## Quick start

The two Hugging Face repositories are **private**. Downloads require access to the corresponding repositories. The [asset guide](docs/ASSETS.md) lists the separate Qwen, DINOv2, EventMLLM and video assets for each task. To inspect requirements or run unit tests, no Hub account or GPU is needed.

Use Linux with Python 3.10–3.12. The reference GPU environment uses PyTorch 2.9.0 with CUDA 12.8, torchvision 0.24.0 and Transformers 4.57.1. Keep the Transformers pin for the video time-position correction. If you already have the source, start at the virtual environment step from the repository root.

```sh
git clone https://github.com/Ranceeeeee/VideoEventMLLM.git
cd VideoEventMLLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -v
python checkpoints/verify.py --manifest-only
python fetch.py --scope dsec-3b --plan
```

### Check a 3B run on DSEC

Place the 3B backbone and DINOv2 files in [external/](external/README.md). The following commands download the 3B inference bundle and DSEC evaluation files at [pinned revisions](docs/artifacts.json). Allow 23.96 GB for the download or 46.64 GB with extracted files, plus space for external models, caches and outputs.

```sh
hf auth login
python fetch.py --scope dsec-3b --download
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets
python datasets/verify.py datasets --dsec-only --media
python checkpoints/verify.py --root artifacts/model --variant paper/3B
python external/verify.py --scale 3B --mode ours
```

Select one allocated GPU with bfloat16 support. Keep any device assignment set by your scheduler. Give each run a fresh directory. The short test repeats four tasks at 0.05×, 1× and 20× and checks the decoded pixels, timestamps and greedy answers.

```sh
# export CUDA_VISIBLE_DEVICES=0  # Use only when GPU 0 is allocated to you.
export HF_HUB_OFFLINE=1
python -c "import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()"
python -m video_event.infer --arm native --scale 3B --smoke --output runs/check_native
python -m video_event.infer --arm ours --scale 3B --weights artifacts/model/paper --smoke --output runs/check_ours
```

Use `dsec-7b` and `7B` for the larger backbone. Use `dsec-native` for a baseline-only download. Disable offline mode before any additional downloads.

## Training

| Step | Input and objective | Output |
|---|---|---|
| [Single-frame pretraining](single_frame/README.md) | Initialize a fresh merger for each scale. Reconstruct normal-light tokens using 2,241 training pairs and 237 validation pairs. | Best image MLP for each scale, 30 epochs |
| [Stage 1 · Video reconstruction](video_event/train_alignment.py) | Warm-start the merger from the matching image MLP. Reconstruct RGB features over video clips. | 3B and 7B heads, 900 updates each |
| [Stage 2 · Temporal alignment](video_event/train_alignment.py) | Start each KL branch from Stage 1 with the fixed coefficients. | Strong for both scales and an auxiliary 3B Medium, 900 updates each |
| [Exposure gate](video_event/train_gate.py) | Weight 3B Stage 1 and 3B Medium equally. Train both objectives for 60 epochs of 13 updates each. | One shared gate from the normal-balanced objective |
| [Mixed LoRA](video_event/train_lora.py) | Freeze the corresponding Strong head and shared gate. Train language adapters on three images and one video per update. | Rank 128, alpha 64, learning rate 2e-7, 1,500 updates |
| [DSEC evaluation](video_event/infer.py) | Reload Strong, the shared gate and the corresponding LoRA. | Predictions and full-run scores for each scale |

**The gate and the inference model use different temporal heads.** The shared gate is trained with the 3B Medium branch and 3B Stage 1. LoRA training and inference use the Strong branch of the selected scale.

Prepare the [full training inputs](docs/ASSETS.md) first. For the paper's video initialization, install the original EventMLLM image mergers, then run the [sequential pipeline](video_event/TRAINING.md). It processes 3B before 7B on one GPU.

```sh
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
python -m video_event.pipeline --seed 42 --output runs/full42
```

To **retrain the image mergers** first, use this alternative sequence. The original image seed was unrecorded. These runs use seed 42 and create new initializations. Add `--smoke` to all three commands for a short handoff test with separate output paths. Full video runs reject smoke weights.

```sh
python -m single_frame.train --scale 3B --seed 42 --output runs/pretrain/3B
python -m single_frame.train --scale 7B --seed 42 --output runs/pretrain/7B
python -m video_event.pipeline --seed 42 --single-frame-root runs/pretrain --output runs/video
```

Seed 42 selects the original video training recipe with gate seed 20261008 and instruction schedule 20261013. Seed 43 changes the training, gate and schedule seeds together. Dataset membership stays fixed. See the [training guide](video_event/TRAINING.md) for the individual commands, weight checks and output layout.

## Benchmarks

| Benchmark | Paired inputs | Answers per model at 17 brightness levels | Guide |
|---|---:|---:|---|
| DSEC | 57 clips × 4 questions | 3,876 | [Counting and choice tasks](evaluation/README.md) |
| STAR | 519 questions from 324 videos | 8,823 | [Transfer evaluation](video_event/TRANSFER.md) |
| MVBench | 3,786 of 4,000 official questions | 64,362 | [Media coverage](datasets/README.md) |

Only RGB brightness varies. Repeated exposures share a source video. Native uses the original RGB-only Qwen2.5-VL model. Full DSEC inference uses seed 0 and greedy decoding up to 128 new tokens.

```sh
python -m video_event.infer --arm native --scale 3B --output runs/native_3b
python -m video_event.infer --arm ours --scale 3B --weights artifacts/model/paper --output runs/ours_3b
python -m evaluation dsec --predictions runs/native_3b/predictions.jsonl --output runs/native_3b/scores.json
python -m evaluation dsec --predictions runs/ours_3b/predictions.jsonl --output runs/ours_3b/scores.json
python -m evaluation.brightness --predictions runs/ours_3b/predictions.jsonl --output runs/ours_3b/brightness.csv
```

The [checkpoint guide](checkpoints/README.md) covers the second training seed and ablations. The [scorer](evaluation/README.md) reports the full STAR set and the model-informed 415-question development subset separately. MVBench includes every available pair, with 445 questions from known instruction train or validation sources also broken out separately.

## DSEC results

Accuracy is in percent. Lower counting MAE is better. Values below follow the manuscript's counting protocol.

| Backbone | Method | Counting ↑ | MAE ↓ | Scene ↑ | Spatial ↑ | Temporal ↑ |
|---|---|---:|---:|---:|---:|---:|
| 3B | RGB only | 60.53 | 1.7339 | 52.73 | 34.47 | 24.97 |
| 3B | **V-EventMLLM** | **65.04** | **1.3147** | **66.25** | **41.49** | **35.60** |
| 7B | RGB only | 60.67 | 1.4450 | 67.18 | 50.67 | 40.45 |
| 7B | **V-EventMLLM** | **65.13** | **1.3145** | **76.47** | **52.63** | **47.88** |

Each choice task uses 969 clip–brightness pairs. Counting uses the model-informed Gamma development subset with 2,108 enabled category decisions across 50 clips. Count targets for 14 of the 57 clips differ from the original annotation before masking. MAE covers 2,108 valid decisions for each RGB baseline, 2,078 for our 3B model and 2,089 for our 7B model. The scorer also returns the original 57-clip and v0 results.

## Citation and credits

Use the [manuscript citation](docs/citation.bib). Our image pretraining follows [EventMLLM](https://github.com/CheungBH/EventMLLM). See [single-frame provenance](single_frame/README.md) for the reference implementation and its terms.

The three images above are adapted from [DSEC](https://dsec.ifi.uzh.ch/) by Mathias Gehrig, Willem Aarents, Daniel Gehrig and Davide Scaramuzza (2021). We sampled and resized frames, changed RGB brightness and rendered events. The images and their adaptations are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
