# Prepare the model and data files

Run these commands in Bash from the repository root after [installing the project](../README.md).
The [model repository](https://huggingface.co/Rancesama/Video-Event-MLLM)
and [dataset repository](https://huggingface.co/datasets/Rancesama/Video-Event-MLLM-Data)
are **private**. Downloads require an authenticated Hugging Face account with
read access to the relevant repositories. Use your local Hugging Face login.
Keep credentials out of the project tree and command arguments. Native inference
requires access only to the dataset repository.

## Prepare a Linux host

After connecting over SSH, activate the project environment on the download host.
Use a writable filesystem with hard links for `artifacts/` and enough free space
and inodes for the files below. If compute nodes are offline, use a shared
project directory or transfer the verified artifacts and external files to the
compute node. Keep the same paths relative to the code.

```sh
python --version
df -h .
df -i .
unset HF_HUB_OFFLINE
hf auth login   # Skip if already authenticated on this host.
```

`--plan` and `--verify` work offline without a login.

`fetch.py` uses the exact revisions, file sizes and SHA-256 digests in
[artifacts.json](artifacts.json). It writes regular files under
`artifacts/model/` and `artifacts/dataset/`. A repeat download checks existing
files before adding missing ones and stops on a conflict. The source tree's
`checkpoints/` directory contains the reference manifest and verifier.
Pass the downloaded **run** directory to inference, for example
`--weights artifacts/model/paper`.

## Choose a download

| Scope | Contents | Download | Download + extraction |
| --- | --- | ---: | ---: |
| `dsec-native` | Evaluation files for either RGB baseline | 22.70 GB | 45.38 GB |
| `dsec-3b` | Same data and the 3B paper inference bundle | 23.96 GB | 46.64 GB |
| `dsec-7b` | Same data and the 7B paper inference bundle | 24.44 GB | 47.12 GB |
| `all` | Both training runs, ablations, DSEC training and evaluation, indexes and restoration tools | 65.23 GB | 115.51 GB |

These are decimal GB of file contents from the inventories. Extraction adds
21,870 files for evaluation or 46,062 for all DSEC groups, plus nine annotations
in both cases. Reserve extra space for filesystem overhead, caches, external
models, upstream data and run outputs. `df -h` on Linux typically reports GiB.
Scopes share files. Reuse the same directory to avoid downloading the DSEC
shards twice. `--plan` reports exact bytes for the entire scope, including files
already present.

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
loading. Native RGB inference uses Qwen alone. The reference file list includes
model cards and configuration files. A newer upstream snapshot may differ.

## Minimal DSEC run

Choose one scope on the download host. Use `dsec-native` for either baseline,
`dsec-3b` for 3B fusion or `dsec-7b` for 7B fusion. A fusion download also
supports the baseline with the same Qwen model.

```sh
scope=dsec-3b
python fetch.py --scope "$scope" --plan
python fetch.py --scope "$scope" --download &&
python fetch.py --scope "$scope" --verify
```

After a transfer, rerun the verify command at the destination. Extract only
the evaluation group. The helper checks all nine bundled annotations and
the 13 evaluation shards. The DSEC verifier needs four manifests and the
paired evaluation media.

```sh
python artifacts/dataset/tools/unpack.py --groups evaluation --output datasets &&
python datasets/verify.py datasets --dsec-only --media
```

On the compute host, set `scale` to `3B` or `7B` and `arm` to `native` or
`ours`. Select exactly one allocated GPU with bfloat16 support. Keep the
scheduler's GPU assignment if it already exposes one device. Use a fresh
output directory every time.

```bash
scale=3B
arm=ours
# export CUDA_VISIBLE_DEVICES=0  # Only if GPU 0 is assigned to you.
infer=(python -m video_event.infer --scale "$scale" --arm "$arm")
if [[ "$arm" == ours ]]; then
    infer+=(--weights artifacts/model/paper)
fi
run="runs/dsec_${scale}_${arm}"
python external/verify.py --scale "$scale" --mode "$arm" &&
{ [[ "$arm" == native ]] || python checkpoints/verify.py --root artifacts/model --variant "paper/$scale"; } &&
HF_HUB_OFFLINE=1 "${infer[@]}" --smoke --output "${run}_check"
```

After all checks pass, use the same Bash session to run and score the complete
3,876 answers. The 12 smoke answers are only a repeatability check.

```bash
HF_HUB_OFFLINE=1 "${infer[@]}" --output "$run" &&
python -m evaluation dsec --predictions "$run/predictions.jsonl" --output "$run/scores.json"
```

Both routes work without upstream EventMLLM, STAR or MVBench assets. Native
feeds only RGB to Qwen but verifies both streams against the paired protocol.
Keep the ordered frame directories intact, including clips whose two streams
differ by a frame.

## Restore the full workspace

The complete download includes DSEC evaluation, alignment training and
validation media. The two repositories exclude Qwen and DINOv2, the original
EventMLLM initializers and image collection, the six third-party label files
described below, STAR and MVBench media and their simulated event videos.
Obtain the upstream resources under their respective terms. The packaged
indexes and tools rebuild the six label files locally.

```sh
unset HF_HUB_OFFLINE
python fetch.py --scope all --download &&
python fetch.py --scope all --verify &&
python checkpoints/verify.py --root artifacts/model &&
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
python artifacts/model/tools/install_initializers.py --upstream upstream/EventMLLM_release --code . &&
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
python artifacts/dataset/tools/restore_video_labels.py --star upstream/STAR/annotations --mvbench upstream/MVBench/json --output datasets &&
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
python datasets/verify.py datasets --media &&
python artifacts/dataset/tools/check_video.py --code . --data datasets
```

The first command checks all 15 manifests, media paths, image instruction
hashes and DSEC evaluation pixels. The second decodes transfer clips and
scheduled STAR instruction windows, then compares them with the reference
records. Use `--groups instructions` on the second command to check just the
instruction windows. Investigate any mismatch before using the corresponding
results as a reproduction.

## If a step fails

- **401 or 403.** Check read access for the selected repositories on the download
  host. A login on a laptop does not sign in a separate SSH host.
- **Interrupted transfer.** Repeat the same download command. Verified files
  are reused. A partial file may require a fresh transfer. For a checksum
  conflict, preserve the conflicting file and retry in a clean destination.
  If using `fetch.py --root PATH`, use that root consistently for download,
  verification and all paths shown as `artifacts/`.
- **Missing shard or index.** Use `--groups evaluation` with DSEC-only downloads.
  Add `--check-only` to the unpack command to validate without writing files.
  Use `--dsec-only` with the dataset verifier until the remaining labels exist.
- **Missing weights.** Use `--root artifacts/model` for checkpoint verification
  and `--weights artifacts/model/paper` for inference. Native skips both.

Continue with [video training](../video_event/TRAINING.md),
[transfer inference](../video_event/TRANSFER.md) or
[scoring](../evaluation/README.md).
