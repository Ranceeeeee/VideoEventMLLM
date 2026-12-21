# Run V-EventMLLM locally

[Assets](ASSETS.md) · [Training](../video_event/TRAINING.md) · [STAR and MVBench](../video_event/TRANSFER.md) · [Scoring](../evaluation/README.md)

The [DSEC runner](../video_event/infer.py) evaluates one model at a time.
Run the Bash commands from the repository root with **one visible GPU**
that supports bfloat16. Either scale can run independently.

## 1. Select the model and files

Follow the [asset guide](ASSETS.md) for download, extraction and external
models. You can download both weights and data without signing in. Every arm uses the
selected Qwen2.5-VL-Instruct model under `external/qwen/<scale>/`. Fused
arms also need DINOv2. All arms check the same RGB and event pixels, even
when the model consumes only RGB.

| Goal | Download scope | `--arm` | `--weights` |
| --- | --- | --- | --- |
| RGB baseline | `dsec-native` | `native` | Omit |
| Paper model | `dsec-3b` or `dsec-7b` | `ours` | `artifacts/model/paper` |
| Second training seed | `dsec-all` | `ours` | `artifacts/model/seed43` |
| RGB fine-tuning or ablations | `dsec-all` | [Choose below](#rgb-fine-tuning-and-component-ablations) | `artifacts/model/paper` |
| New training run | DSEC evaluation data from `dsec-native` | `ours` | e.g. `runs/full42/weights` |

Every scope listed here includes the DSEC evaluation files. Verify a paper bundle
below. For 7B, change both `3B` values to `7B`. For Native, use
`--mode native` and omit the checkpoint check.

```sh
python datasets/verify.py datasets --dsec-only --media &&
python external/verify.py --mode ours --scale 3B &&
python checkpoints/verify.py --root artifacts/model --variant paper/3B
```

## 2. Check the inference path

Use a new output directory for every run. After downloading the assets,
enable offline mode. Choose one or both checks.

```sh
export HF_HUB_OFFLINE=1
python -m video_event.infer --scale 3B --arm native --smoke --output runs/dsec/check_native
python -m video_event.infer --scale 3B --arm ours --weights artifacts/model/paper \
  --smoke --output runs/dsec/check_ours
```

Smoke mode asks four questions twice on the first clip at 0.05×, 1×
and 20×. Repeated answers must agree. The runner saves **12 rows**.
Scoring requires a full run.

## 3. Generate and score a full run

Run either block independently or both for a same-scale comparison.
Set `scale=7B` in the desired block to evaluate 7B. The second command
scores the predictions on CPU.

**Native RGB**

```sh
scale=3B
out="runs/dsec/${scale}_native"
python -m video_event.infer --scale "$scale" --arm native --output "$out" &&
python -m evaluation dsec --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

**V-EventMLLM**

```sh
scale=3B
run=paper
out="runs/dsec/${scale}_${run}"
python -m video_event.infer --scale "$scale" --arm ours --weights "artifacts/model/$run" --output "$out" &&
python -m evaluation dsec --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

Set `run=seed43` to evaluate the second training run. Inference always
uses seed 0 and greedy decoding with up to 128 new tokens. Each full run
contains **3,876 answers** from 57 clips × 17 RGB brightness levels ×
4 tasks. Brightness variants share the same source clip.

Report `mcq`, `spatial` and `temporal_comparison` alongside Counting.
For the paper's model-informed `gamma` subset, report MAE with its
per-model `valid` and expected `n`. Keep `all57` and `v0` separate.
[Accuracy and F1](../evaluation/README.md) are fractions.

<details>
<summary>Frame timing and alternate data paths</summary>

The [video interface](../video_event/video.py) checks the temporal grid,
fractional time intervals and position IDs. Native and RGB LoRA retain
Qwen's two-frame temporal patches. The fused path duplicates each input
frame and doubles the processor frame rate to insert 144 tokens per
original frame. Only RGB brightness changes.

For custom roots, set `--external` and `--data` on inference. Pass the
matching `--questions <data-root>/dsec/questions_original.json` to
evaluation. Keep `gamma.json` and `v0.json` next to the questions.

</details>

### RGB fine-tuning and component ablations

Use `--weights artifacts/model/paper` for all four arms. The
[manifest](../checkpoints/manifest.json) resolves the corresponding
components under `artifacts/model/`. Choose one `arm` value below.

| Arm | Visual path | Language adapter |
| --- | --- | --- |
| `rgb_lora` | Native RGB | RGB-only tuning |
| `no_temporal` | Stage 1 and shared gate | Retrained without temporal alignment |
| `no_gate` | Strong without gate | Retrained without gate |
| `no_lora` | Strong and shared gate | None |

```sh
scale=3B
arm=no_gate
out="runs/dsec/${scale}_${arm}"
python -m video_event.infer --scale "$scale" --arm "$arm" --weights artifacts/model/paper --output "$out" &&
python -m evaluation dsec --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

## 4. Deploy a trained export on another machine

Install the [project environment](../README.md) and prepare external models
and DSEC data on the destination. Copy the completed pipeline's `weights/`
tree to `deploy/weights/`. The following files suffice for 7B inference.

```text
deploy/weights/
  shared/exposure_gate.pt
  7B/
    export.json
    kl_strong.pt
    lora/
      adapter_config.json
      adapter_model.safetensors
```

The loader checks all four component hashes against `export.json`.
Only `ours` accepts a custom export. Its root must avoid the reserved
release names `paper` and `seed43`. A smoke export supports smoke only.
Inference with Strong requires neither Stage 1 nor Medium.

```sh
python -m video_event.infer --scale 7B --arm ours --weights deploy/weights \
  --smoke --output runs/dsec/deploy_check
```

## Inspect outputs and recover from failures

Each run records its arguments and GPU in `run.json`, and selected hashes,
scale, arm and seed in `binding.json`. The `predictions.jsonl` rows include
the prompt, answer, input hashes and timing. Check the row count and SHA-256
against `complete.json` before moving or rescoring predictions.

```sh
out=runs/dsec/3B_paper
wc -l "$out/predictions.jsonl"
sha256sum "$out/predictions.jsonl"
cat "$out/complete.json"
```

If `complete.json` is missing, preserve the partial run, fix the failure
and retry in a fresh directory. The runner cannot resume partial files.
If only evaluation failed, reuse the verified full predictions with a new
scores filename.
