<div align="center">

# V-EventMLLM

**Learning Robust Video Understanding under Extreme Illumination with Event Streaming**

[Model weights](https://huggingface.co/Rancesama/Video-Event-MLLM) · [Dataset](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data) · [Results](evaluation/README.md#dsec-results) · [Citation](docs/citation.bib)

</div>

V-EventMLLM pairs RGB video with synchronized events so Qwen2.5-VL can answer questions in dark or overexposed scenes.

| Original RGB | Darkened RGB · 0.2× | Synchronized events |
|:--:|:--:|:--:|
| ![Road near Interlaken](docs/brightness_1.png) | ![The same road in low light](docs/brightness_0.2.png) | ![Event rendering at the same instant](docs/event.png) |

## 1. Environment

Use Linux and one GPU with bfloat16 support. Run commands from the repository root.

```sh
git clone https://github.com/Ranceeeeee/VideoEventMLLM.git
cd VideoEventMLLM
conda create -n vemllm python=3.10 pip -y
conda activate vemllm
python -m pip install -r requirements.txt
python -m pip check
```

## 2. Data and checkpoints

For **3B on DSEC**, first [download Qwen2.5-VL and DINOv2](docs/ASSETS.md#provide-the-external-models). Then sign in with access to both private Hugging Face repositories.

```sh
hf auth login
python fetch.py --scope dsec-3b --download
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets
python datasets/verify.py datasets --dsec-only --media
python external/verify.py --scale 3B --mode ours
```

For 7B, use `dsec-7b` and `7B`. See [download sizes and scopes](docs/ASSETS.md#choose-a-download), [checkpoint bundles](checkpoints/README.md) and [RGB/event paths](datasets/README.md).

## 3. Benchmark inference

Run a 12-answer check on one clip. For a full evaluation, omit `--smoke` and use a fresh output directory.

```sh
python -m video_event.infer --scale 3B --arm ours --weights artifacts/model/paper \
  --smoke --output runs/check_3b
```

| Benchmark | Coverage at 17 brightness levels | Commands |
| --- | --- | --- |
| DSEC | 57 clips × 4 tasks · 3,876 answers | [Native, Ours and scoring](docs/INFERENCE.md) |
| STAR | 519 questions · 8,823 answers | [Transfer](video_event/TRANSFER.md#full-star-comparison-at-3b) |
| MVBench | 3,786 of 4,000 questions · 64,362 answers | [Transfer](video_event/TRANSFER.md#full-mvbench-comparison-at-7b) |

**[Ablations](docs/INFERENCE.md#rgb-fine-tuning-and-component-ablations)** · Use `--scope dsec-all` for `rgb_lora`, `no_temporal`, `no_gate` and `no_lora`.

## 4. Training

Prepare [training inputs](docs/ASSETS.md#restore-the-full-workspace). Start with the original EventMLLM image MLPs or [train new ones](video_event/TRAINING.md#start-with-newly-trained-single-frame-mergers).

```sh
python -m video_event.pipeline --seed 42 --smoke --output runs/check42
python -m video_event.pipeline --seed 42 --output runs/full42
```

The [pipeline](video_event/TRAINING.md) runs video reconstruction → temporal alignment → shared exposure gate → mixed LoRA → DSEC. It finishes 3B before starting 7B. You can also [reuse the trained gate](video_event/TRAINING.md#reuse-a-released-gate).

---

Images adapted from [DSEC](https://dsec.ifi.uzh.ch/) by Mathias Gehrig, Willem Aarents, Daniel Gehrig and Davide Scaramuzza (2021). Frames were sampled, resized and darkened, and events rendered under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
