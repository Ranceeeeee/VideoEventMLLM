# Run V-EventMLLM locally

[Assets](ASSETS.md) · [Training](../video_event/TRAINING.md) · [STAR and MVBench](../video_event/TRANSFER.md) · [Scoring](../evaluation/README.md)

Use the [DSEC runner](../video_event/infer.py) for offline batch inference
with the frozen questions and paired clips. One invocation runs one model
on one GPU. You can evaluate 7B directly without first running 3B. The
packaged 7B bundle uses the same trained exposure gate as 3B.

## 1. Select the model and files

Work from the repository root in the [project environment](../README.md#quick-start).
Prepare the [assets](ASSETS.md) first. Both Hugging Face repositories are
private. Use the matching local Qwen2.5-VL-Instruct model under
`external/qwen/3B/` or `external/qwen/7B/`. Fused runs also use DINOv2.
The default data root is `datasets/`.

| Goal | Download scope | `--arm` | `--weights` |
| --- | --- | --- | --- |
| RGB baseline, either scale | `dsec-native` | `native` | Omit |
| Paper model | `dsec-3b` or `dsec-7b` | `ours` | `artifacts/model/paper` |
| Second training seed | `all` | `ours` | `artifacts/model/seed43` |
| RGB fine-tuning or ablations | `all` | See below | `artifacts/model/paper` |
| A new pipeline export | DSEC evaluation data | `ours` | e.g. `runs/full42/weights` |

The paper download already contains the data for Native. For a 3B paper
run, verify the three inputs as follows. For 7B, change both occurrences
of `3B` to `7B`. For Native use `--mode native` and skip the checkpoint check.

```sh
python datasets/verify.py datasets --dsec-only --media
python external/verify.py --mode ours --scale 3B
python checkpoints/verify.py --root artifacts/model --variant paper/3B
```

Select one allocated CUDA device with bfloat16 support. Keep any device
assignment set by your scheduler. After downloading the assets, enable
offline operation.

```sh
# export CUDA_VISIBLE_DEVICES=0  # Only if GPU 0 is assigned to you.
export HF_HUB_OFFLINE=1
```

## 2. Check the inference path

Choose a command for the configuration you intend to evaluate. Each output
directory must be new.

```sh
python -m video_event.infer --scale 3B --arm native --smoke --output runs/dsec/check_3b_native
python -m video_event.infer --scale 3B --arm ours --weights artifacts/model/paper --smoke --output runs/dsec/check_3b_ours
python -m video_event.infer --scale 7B --arm ours --weights artifacts/model/paper --smoke --output runs/dsec/check_7b_ours
```

`--smoke` evaluates the first clip at 0.05×, 1× and 20×. It generates
each of four answers twice per brightness and checks agreement. The run
stores **12 rows** after the checks. These rows cannot be scored as a full
benchmark. Full mode generates each answer once.

Both arms check the paired 336 × 336 pixels. Native consumes RGB only.
The fused path encodes individual RGB and event frames, computes the DINOv2
illumination features and inserts 144 visual tokens per source frame. At the
processor interface each frame is repeated twice and the frame rate doubles.
This keeps one temporal slot per original frame. The
[video interface](../video_event/video.py) verifies grid shape, fractional
time intervals and temporal positions. Inference fixes seed 0 and uses greedy
decoding with up to 128 new tokens.

## 3. Generate and score a full run

Each pair of commands below is independent. Scoring runs on CPU. The
same commands work for either scale with a distinct output directory.

**3B paper model**

```sh
python -m video_event.infer --scale 3B --arm ours --weights artifacts/model/paper --output runs/dsec/3b_ours
python -m evaluation dsec --predictions runs/dsec/3b_ours/predictions.jsonl --output runs/dsec/3b_ours/scores.json
```

**7B native baseline**

```sh
python -m video_event.infer --scale 7B --arm native --output runs/dsec/7b_native
python -m evaluation dsec --predictions runs/dsec/7b_native/predictions.jsonl --output runs/dsec/7b_native/scores.json
```

**7B paper model**

```sh
python -m video_event.infer --scale 7B --arm ours --weights artifacts/model/paper --output runs/dsec/7b_ours
python -m evaluation dsec --predictions runs/dsec/7b_ours/predictions.jsonl --output runs/dsec/7b_ours/scores.json
```

**7B with training seed 43**

```sh
python -m video_event.infer --scale 7B --arm ours --weights artifacts/model/seed43 --output runs/dsec/7b_seed43
python -m evaluation dsec --predictions runs/dsec/7b_seed43/predictions.jsonl --output runs/dsec/7b_seed43/scores.json
```

For a paired comparison, run both arms at the **same** scale. Each full
run must contain 57 clips × 17 brightness levels × 4 tasks = **3,876
answers**. Only RGB brightness changes. Each group of 17 shares a clip.
The [scorer](../evaluation/README.md) returns accuracy and F1 as fractions.
Use `gamma` for the paper's model-informed Counting subset, with `valid`
and `n` for the MAE coverage. Keep `v0` and `all57` separate.

### RGB fine-tuning and component ablations

Use the [checkpoint manifest](../checkpoints/manifest.json) to identify
the files. Pass the same `--weights artifacts/model/paper` for each arm.
The loader resolves sibling directories for the appropriate adapter.

| Arm | Visual path | Language adapter |
| --- | --- | --- |
| `rgb_lora` | Native RGB | RGB-only fine-tuning |
| `no_temporal` | Stage 1 and shared gate | Retrained without temporal alignment |
| `no_gate` | Strong with no gate | Retrained without the gate |
| `no_lora` | Strong and shared gate | None |

For example, run and score the 3B gate ablation with the following commands.
For a different arm, change `--arm` and both output paths together.

```sh
python -m video_event.infer --scale 3B --arm no_gate --weights artifacts/model/paper --output runs/dsec/3b_no_gate
python -m evaluation dsec --predictions runs/dsec/3b_no_gate/predictions.jsonl --output runs/dsec/3b_no_gate/scores.json
```

## 4. Deploy a trained export on another machine

Install the same code and dependencies, then provide the base models and
the benchmark media on the destination machine. Copy the completed
pipeline's `weights/` tree, preserving the relative paths and file contents.
For a single-scale deployment, the inference loader reads these files
under that root, shown for 7B.

```text
weights/
  shared/exposure_gate.pt
  7B/
    export.json
    kl_strong.pt
    lora/
      adapter_config.json
      adapter_model.safetensors
```

The loader verifies all four component file hashes against `export.json`.
Keep the export root named `weights`. The names `paper` and `seed43`
select the reference manifest. Custom exports support `ours` only.
A smoke export can only run another smoke check. An isolated LoRA
directory lacks the visual components and export record.

For example, after placing the export at `deploy/weights/`, test the
installation using local models in `external/` and data in `datasets/`.

```sh
python -m video_event.infer --scale 7B --arm ours --weights deploy/weights --external external --data datasets --smoke --output runs/dsec/deploy_check
```

For a different data location, set `--data` on inference and
`--questions <data-root>/dsec/questions_original.json` on scoring. Keep
`gamma.json` and `v0.json` beside that question file.

## Inspect outputs and recover from failures

| File in the run directory | What to check |
| --- | --- |
| `run.json` | Requested arguments, data and weight roots, device UUID |
| `binding.json` | Scale, arm, inference seed, question and media digests, selected component hashes |
| `predictions.jsonl` | Sample ID, ratio, task, prompt, response, input fingerprints and time positions |
| `complete.json` | Answer count and SHA-256 of the finished prediction file |
| `scores.json` | Created by a separate successful scoring command when `--output` names this file |

Check a full output before moving it to a CPU scoring machine. The second
argument is the expected row count. Use 8,823 or 64,362 without the comma
for STAR or MVBench respectively.

```sh
python - runs/dsec/3b_ours 3876 <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
done = json.loads((root / "complete.json").read_bytes())
checksum = hashlib.sha256()
rows = 0
with (root / "predictions.jsonl").open("rb") as stream:
    for line in stream:
        checksum.update(line)
        rows += 1
if rows != int(sys.argv[2]) or rows != done["answers"] or checksum.hexdigest() != done["sha256"]:
    raise SystemExit("Prediction count or digest mismatch")
print("Verified", rows, "predictions")
PY
```

If inference stops, preserve the run directory. Check the last error,
verify the selected files and rerun in a **new** directory. The runner
does not resume a partial JSONL file. A missing `complete.json` means
the final checks did not finish. Do not combine smoke or partial rows.
If only scoring failed, verify the completed predictions and annotation
paths, then repeat the scoring command with a new output filename.
