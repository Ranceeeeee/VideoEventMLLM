# STAR and MVBench inference

Run from the repository root with one visible CUDA device. Supply the paired
media and the frozen question and media manifests described in
[the dataset guide](../datasets/README.md). The data root defaults to
`datasets/`. It contains `media/`, `star/` and `mvbench/`. Each benchmark
directory needs both `questions.json` and `media_manifest.json`.
The runner verifies both files against `datasets/annotations.sha256.json`.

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
used by the [artifact downloader](../docs/ASSETS.md).

```sh
python -m video_event.transfer --benchmark star --scale 3B --arm native --smoke --output runs/star_check
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours --weights artifacts/model/paper --smoke --output runs/mv_check
python -m video_event.transfer --benchmark star --scale 3B --arm native --output runs/star_native
python -m evaluation star --predictions runs/star_native/predictions.jsonl
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours --weights artifacts/model/paper --output runs/mv_ours
python -m evaluation mvbench --predictions runs/mv_ours/predictions.jsonl
```

Smoke mode repeats greedy generation for the first question at 0.05×,
1× and 20×. The two answers for each brightness must match. Smoke results
are excluded from scoring. A full run follows the manifest order at all
17 brightness levels. STAR has 519 questions and 8,823 predictions.
MVBench covers 3,786 of 4,000 official questions with paired media and
64,362 predictions. The two supplemental MVBench batches contribute
409 and 11 questions respectively. Repeated control questions are omitted.

STAR samples at 6 Hz inside the annotated window, keeps at most 12
timestamps and rounds each stream separately. MVBench samples up to
eight RGB frames uniformly and locates the nearest event frame for each.
Only the 409 clips flagged `tail_inference` use the last shared frame
timestamp as an extra upper bound. Both protocols keep complete frame
pairs and derive effective FPS from the decoded RGB time span.

The runner checks the decoded 336 × 336 RGB and event pixel hashes for
both arms. Native consumes RGB only. Brightness changes affect RGB only.
The prediction rows record the prompt, timing and input hashes. A missing
`complete.json` indicates that the run did not finish its final checks.
See [evaluation](../evaluation/README.md) for score definitions.
