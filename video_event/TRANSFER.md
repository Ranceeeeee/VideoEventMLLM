# STAR and MVBench inference

[Assets](../docs/ASSETS.md) · [Training](TRAINING.md) · [DSEC inference](../docs/INFERENCE.md) · [Scoring](../evaluation/README.md)

Run in Bash from the repository root. The [transfer runner](transfer.py)
supports `native` and `ours` at 3B or 7B. Use the [DSEC runner](../docs/INFERENCE.md#rgb-fine-tuning-and-component-ablations)
for component ablations.

## Prepare paired videos

Follow [STAR and MVBench restoration](../docs/ASSETS.md#star-and-mvbench)
using the `all` download. Each benchmark requires `questions.json` and
`media_manifest.json` under `datasets/star/` or `datasets/mvbench/`.
Supply the upstream RGB and matching simulated event files under
`datasets/media/`, subject to their access terms. **Restoring labels
does not regenerate event videos.** Both arms verify paired pixels.
Native uses only RGB for prediction.

| Benchmark | Questions | Full answers per model |
| --- | ---: | ---: |
| STAR | 519 from 324 source videos | 8,823 |
| MVBench | 3,786 of 4,000 across 19 tasks | 64,362 |

## Check frame selection on CPU

Choose the applicable command. It decodes sampled frames and checks the
reference timing and pixel hashes.

```sh
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups star
python artifacts/dataset/tools/check_video.py --code . --data datasets --groups mvbench
```

## Run prediction

Use one visible GPU with bfloat16 support and the matching [external
models](../docs/ASSETS.md#provide-the-external-models). Choose fresh output
directories. Each full comparison runs Native first, then Ours. For one
model, run only its block.

### Smoke checks

```sh
export HF_HUB_OFFLINE=1
python -m video_event.transfer --benchmark star --scale 3B --arm native \
  --smoke --output runs/star_check
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours \
  --weights artifacts/model/paper --smoke --output runs/mv_check
```

The runner repeats the first question at 0.05×, 1× and 20× and verifies
identical answers. These three rows are for checking inference only.

### Full STAR comparison at 3B

```sh
out=runs/star/3b_native
python -m video_event.transfer --benchmark star --scale 3B --arm native --output "$out" &&
python -m evaluation star --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

```sh
out=runs/star/3b_ours
python -m video_event.transfer --benchmark star --scale 3B --arm ours \
  --weights artifacts/model/paper --output "$out" &&
python -m evaluation star --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

Submit all 8,823 rows. `overall` covers the original 324 questions and
195 additional questions from the same videos. `paper_selected415`
reports a model-informed development subset of 415 questions from
255 videos, or 7,055 answers. Prior performance and ranking constraints
influenced membership.

### Full MVBench comparison at 7B

```sh
out=runs/mvbench/7b_native
python -m video_event.transfer --benchmark mvbench --scale 7B --arm native --output "$out" &&
python -m evaluation mvbench --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

```sh
out=runs/mvbench/7b_ours
python -m video_event.transfer --benchmark mvbench --scale 7B --arm ours \
  --weights artifacts/model/paper --output "$out" &&
python -m evaluation mvbench --predictions "$out/predictions.jsonl" --output "$out/scores.json"
```

`overall` includes all 3,786 questions with paired media. The scorer
separately reports 445 questions with known instruction training or
validation source overlap and 3,341 without known overlap. State this
coverage when reporting MVBench scores.

### Switch scales or training runs

- Change `--scale` and `out` together. To compare models use the same
  scale and question set for both arms.
- For `ours`, substitute `--weights artifacts/model/seed43` or a completed
  pipeline export such as `--weights runs/full42/weights`. Use a new `out`.
- For another data root, set `--data` on inference and `--questions` on
  scoring to the matching `star/questions.json` or `mvbench/questions.json`.
  Set `--external` to relocate the base models.

## Sampling and troubleshooting

STAR samples at 6 Hz within the annotated window and keeps at most 12
timestamps. MVBench takes up to eight uniform RGB frames and matches the
nearest event times. Of the 3,786 questions, 3,366 use the main inputs,
409 cap the sampling window at the last shared frame timestamp and 11
use the recorded STAR copies of Charades media.

Both protocols keep an even number of paired frames and derive FPS from
the sampled RGB time span. They vary only RGB brightness, using 17
levels per question, seed 0 and greedy decoding up to 128 tokens.
The [scorer](../evaluation/README.md#star-and-mvbench) reports micro and
task-macro accuracy, task breakdowns and results by brightness.

If 336 × 336 pixel checks fail, verify media paths, decoding and simulator
output against the frozen manifest. Follow [prediction recovery](../docs/INFERENCE.md#inspect-outputs-and-recover-from-failures)
for partial files or scoring errors.
