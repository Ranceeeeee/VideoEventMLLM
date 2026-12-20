# STAR and MVBench inference

[Assets](../docs/ASSETS.md) · [Training](TRAINING.md) · [DSEC inference](../docs/INFERENCE.md) · [Scoring](../evaluation/README.md)

Run from the repository root with one visible CUDA device. Supply the paired
media and the frozen question and media manifests described in
[the dataset guide](../datasets/README.md). The data root defaults to
`datasets/`. It contains `media/`, `star/` and `mvbench/`. Each benchmark
directory needs both `questions.json` and `media_manifest.json`.
The runner verifies both files against `datasets/annotations.sha256.json`.

## Prepare paired videos

Follow [the restoration steps](../docs/ASSETS.md#star-and-mvbench) with
the full download and the corresponding upstream annotations. Supply the
source RGB videos or frame directories and the matching simulated event
videos under their respective access terms. The restoration tools rebuild
labels and indexes. They cannot regenerate the historical event pixels.
Native also verifies both streams to keep the two arms on the same inputs.

| Benchmark | Paired data | Full prediction rows per model |
| --- | --- | ---: |
| STAR | 519 questions on 324 source videos with simulated events | 8,823 |
| MVBench | 3,786 of 4,000 official questions across 19 tasks with paired media | 64,362 |

Use the following CPU checks to decode the selected media and compare
pixels and timing. Each command checks one benchmark independently.

```sh
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups star
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups mvbench
```

## Check frame selection on CPU

The following check uses recorded frame rates and durations. It tests
the sampling rules without loading weights or decoding media. The Python
environment still needs the dependencies for the inference module.

```sh
python - <<'PY'
from pathlib import Path
from video_event.transfer import QUESTIONS, annotation, sampling

root = Path("datasets")
for name, count in QUESTIONS.items():
    samples = annotation(root, f"{name}/questions.json")["samples"]
    records = annotation(root, f"{name}/media_manifest.json")["samples"]
    assert len(records) == count and list(records) == [s["id"] for s in samples]
    for sample in samples:
        record = records[sample["id"]]
        ref = record["media_sampling"]
        sources = zip(ref["durations"], ref["native_fps"])
        info = [(round(duration * fps), fps) for duration, fps in sources]
        actual = sampling(name, sample, *info)
        assert actual == ref and actual["effective_fps"] == record["fps"], sample["id"]
    print(name, count, "sampling records matched")
PY
```

## Run prediction

Use a fresh output directory for each invocation. Choose `3B` or `7B` and
`native` or `ours`. Use `--data` and `--external` to point to local assets.
For Ours, `--weights` defaults to `checkpoints/paper/` and should contain
the scale directories and `shared/`. The commands below specify the location
used by the [artifact downloader](../docs/ASSETS.md). The transfer runner
supports only the native RGB backbone and the full fused model. Use the
[DSEC runner](../docs/INFERENCE.md#rgb-fine-tuning-and-component-ablations)
for component ablations.

### Smoke checks

Choose an allocated GPU with bfloat16 support. Keep any device assignment
set by your scheduler.

```sh
# export CUDA_VISIBLE_DEVICES=0  # Only if GPU 0 is assigned to you.
export HF_HUB_OFFLINE=1
python -m video_event.transfer --benchmark star --scale 3B --arm native --smoke --output runs/star_check
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours --weights artifacts/model/paper --smoke --output runs/mv_check
```

Smoke mode repeats greedy generation for the first question at 0.05×,
1× and 20×. The two answers for each brightness must match. The output
contains three rows. Only full runs are eligible for scoring.

### Full STAR comparison at 3B

The two runs are independent. Each evaluates every question in manifest
order at all 17 brightness levels. Run one pair of commands to evaluate
one model, or both to compare the same backbone with and without fusion.

```sh
python -m video_event.transfer --benchmark star --scale 3B --arm native --output runs/star/3b_native
python -m evaluation star --predictions runs/star/3b_native/predictions.jsonl --output runs/star/3b_native/scores.json
```

```sh
python -m video_event.transfer --benchmark star --scale 3B --arm ours --weights artifacts/model/paper --output runs/star/3b_ours
python -m evaluation star --predictions runs/star/3b_ours/predictions.jsonl --output runs/star/3b_ours/scores.json
```

Read `overall` for all 519 questions. The 195 extra questions in
`additional_qa` share source videos with the original 324. The separate
`paper_selected415` result covers 415 questions from 255 videos and 7,055
answers. Historical performance and ranking constraints influenced this
development subset. Always submit the full 8,823 rows to the scorer.

### Full MVBench comparison at 7B

```sh
python -m video_event.transfer --benchmark mvbench --scale 7B --arm native --output runs/mvbench/7b_native
python -m evaluation mvbench --predictions runs/mvbench/7b_native/predictions.jsonl --output runs/mvbench/7b_native/scores.json
```

```sh
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours --weights artifacts/model/paper --output runs/mvbench/7b_ours
python -m evaluation mvbench --predictions runs/mvbench/7b_ours/predictions.jsonl --output runs/mvbench/7b_ours/scores.json
```

The `overall` result covers every available pair. The main set contributes
3,366 questions. The two supplemental batches contribute 409 and 11.
Repeated controls are omitted. The report separates the 445 questions
with known instruction training or validation source overlap from the
remaining 3,341. Preserve this coverage statement alongside the scores.

### Switch scales or training runs

Both benchmarks support either scale. Change the `--scale` argument and
all output paths together. For the second training run pass
`--weights artifacts/model/seed43`. For a completed local pipeline pass
`--weights runs/full42/weights`. Both options apply to `--arm ours`.
Inference uses seed 0 and up to 128 new tokens with greedy decoding.
When using a separate data root, pass `--questions` to the scorer with
the corresponding `star/questions.json` or `mvbench/questions.json` path.

## Sampling and troubleshooting

STAR samples at 6 Hz inside the annotated window, keeps at most 12
timestamps and rounds each stream separately. MVBench samples up to
eight RGB frames uniformly and locates the nearest event frame for each.
Only the 409 questions flagged `tail_inference` use the last shared frame
timestamp as an extra upper bound. Both protocols keep complete frame
pairs and derive effective FPS from the decoded RGB time span.

The runner checks the decoded 336 × 336 RGB and event pixel hashes for
both arms. Native consumes RGB only. Brightness changes affect RGB only.
The prediction rows record the prompt, timing and input hashes. If a
frame check fails, compare the media location, decoder and simulator
output with the stored reference. For the 11 Charades recovery questions,
follow the paths into STAR exactly as recorded. Preserve the frozen
manifests.

The runner writes the [same output files as DSEC](../docs/INFERENCE.md#inspect-outputs-and-recover-from-failures).
A missing `complete.json` indicates that inference did not finish.
Preserve partial files and retry in a new directory. For a scoring-only
failure, reuse the verified complete prediction file with a new scores
filename. See [evaluation](../evaluation/README.md) for score definitions.
