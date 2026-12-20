# Prepare the model and data files

Run these commands from the repository root after [installing the project](../README.md).
The [model repository](https://huggingface.co/Rancesama/Video-Event-MLLM)
and [dataset repository](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data)
are **private**. Downloads require an authenticated Hugging Face account with
read access to the relevant repositories. Use your local Hugging Face login.
Keep credentials out of the project tree and command arguments.

`fetch.py` uses the exact revisions, file sizes and SHA-256 digests in
[artifacts.json](artifacts.json). It writes regular files under
`artifacts/model/` and `artifacts/dataset/`. A repeat download checks existing
files before adding missing ones and stops on a conflict. The source tree's
`checkpoints/` directory contains the reference manifest and verifier.
Pass the downloaded **run** directory to inference, for example
`--weights artifacts/model/paper`.

## Choose a download

| Scope | Included | Approximate download |
| --- | --- | ---: |
| `dsec-native` | DSEC evaluation data only, suitable for either native RGB backbone | 22.70 GB |
| `dsec-3b` | Same data and the 3B paper inference bundle | 23.96 GB |
| `dsec-7b` | Same data and the 7B paper inference bundle | 24.44 GB |
| `all` | Both checkpoint sets, ablations, training and evaluation shards, indexes and restoration tools | 65.23 GB |

Sizes use decimal GB and exclude unpacked media, third-party files and run
outputs. The scopes share local files. `--plan` lists exact sizes without
network access or writes. `--verify` checks a local download offline.

## Provide the external models

Obtain the matching [3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
or [7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) Qwen2.5-VL-Instruct
snapshot under its upstream terms. Keep the complete model, tokenizer,
processor and chat template together under `external/qwen/3B/` or
`external/qwen/7B/`. The two-scale training pipeline needs both.

For fused inference and training, supply the reviewed
[DINOv2](https://github.com/facebookresearch/dinov2) source tree at
`external/dinov2/repo/` with `hubconf.py` at its root. Put the ViT-B/14 weights
at `external/dinov2/dinov2_vitb14_pretrain.pth`. PyTorch Hub executes the
local source. Check [the reference hashes](../external/sha256.json) before
loading. Native RGB inference uses Qwen alone.

## Minimal DSEC run

For the 3B paper model, use the following sequence. The unpacker checks the
bundled annotations and extracts only the evaluation shards. Only the four
DSEC evaluation manifests and their media are required by the DSEC verifier.

```sh
python fetch.py --scope dsec-3b --plan
python fetch.py --scope dsec-3b --download
python fetch.py --scope dsec-3b --verify
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets
python datasets/verify.py datasets --dsec-only --media
python external/verify.py --scale 3B --mode ours
python checkpoints/verify.py --root artifacts/model --variant paper/3B
python -m video_event.infer --arm ours --scale 3B --weights artifacts/model/paper --smoke --output runs/dsec_3b_check
```

Select one visible CUDA device for inference. For 7B, replace `dsec-3b`
with `dsec-7b`, `3B` with `7B` and use a fresh output directory.
For a native-only run, use the first five commands with `dsec-native` and
then run the following commands. A paper bundle already includes the same
evaluation data.

```sh
python external/verify.py --scale 3B --mode native
python -m video_event.infer --arm native --scale 3B --smoke --output runs/dsec_native_check
```

Neither route needs upstream EventMLLM, STAR or MVBench assets. Keep the
ordered frame directories intact, including clips whose two streams differ
by a frame. The verifier checks the sampled RGB, event and brightness pixels.

## Restore the full workspace

The complete download includes the DSEC evaluation, alignment training and
validation media. The upstream pretrained models, original image pairs,
third-party QA labels, source videos and matching simulated event videos
must be obtained separately under their respective terms.

```sh
python fetch.py --scope all --download
python fetch.py --scope all --verify
python checkpoints/verify.py --root artifacts/model
python artifacts/dataset/tools/unpack.py --output datasets
```

### EventMLLM initialization and image instructions

For the reference Stage 1 starting point, obtain the original
[EventMLLM release](https://github.com/CheungBH/EventMLLM) with the files
`checkpoints/qwen3b/indicator/checkpoints/best.pt` and
`checkpoints/qwen7b/indicator/checkpoints/best.pt` under
`upstream/EventMLLM_release/`. The installer verifies both files and copies
them to `external/eventmllm/3B/best.pt` and `external/eventmllm/7B/best.pt`.

```sh
python artifacts/model/tools/install_initializers.py --upstream upstream/EventMLLM_release --code .
python external/verify.py
```

For the mixed LoRA stage, extract the upstream image dataset to
`datasets/EventMLLM/`. It must contain `train.json`, `train/RGB/` and
`train/event/`. Restore the two fixed instruction pools and their image pairs.

```sh
python artifacts/dataset/tools/restore_image_qa.py datasets/EventMLLM datasets
```

Both pools come from the upstream training questions. Training a fresh
[single-frame merger](../single_frame/README.md) also needs the paired
`val/RGB/` and `val/event/` directories. That route uses
`python external/verify.py --mode ours` for the base models and supplies new
initializers via `--single-frame-root`.

### STAR and MVBench

Place the [STAR](https://github.com/csbobby/STAR_Benchmark) files
`STAR_train.json` and `STAR_val.json` in `upstream/STAR/annotations/`.
Place the [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) task
JSON files in `upstream/MVBench/json/`. Restore and check the four video
annotation files.

```sh
python artifacts/dataset/tools/restore_video_labels.py --star upstream/STAR/annotations --mvbench upstream/MVBench/json --output datasets
python datasets/verify.py datasets
```

The restoration tool accepts either source independently. The training
pipeline needs the STAR instruction pool. MVBench is only used for transfer
evaluation. The full verifier requires both sources.

Provide the paired media at the paths listed in the restored annotations,
relative to `datasets/`. STAR uses Charades 480p RGB and indexed event MP4s
under `media/STAR/`. MVBench uses `media/MVBench/` and 11 questions reference
the STAR copies. See `artifacts/dataset/VIDEO_SOURCES.md` for the exact
layout and historical simulator settings. **Restoring the labels does not
create event videos.** Reconstructing identical event pixels from upstream
RGB alone remains unverified. If the required media are unavailable, use the
DSEC-only route above.

### Verify the complete installation

```sh
python datasets/verify.py datasets --media
python artifacts/dataset/tools/check_video.py --code . --data datasets
```

The first command checks all 15 manifests, media paths, image instruction
hashes and DSEC evaluation pixels. The second decodes transfer clips and
scheduled STAR instruction windows, then compares them with the reference
records. Use `--groups instructions` on the second command to check just the
instruction windows. Investigate any mismatch before using the corresponding
results as a reproduction.

Continue with [video training](../video_event/TRAINING.md),
[transfer inference](../video_event/TRANSFER.md) or
[scoring](../evaluation/README.md).
