# Data paths and checks

Run from the repository root. Paths below are relative to `datasets/` or your
chosen data root. See [asset preparation](../docs/ASSETS.md) for downloads,
extraction and third-party inputs.

| Stage | Records | Paired media |
| --- | --- | --- |
| [Single-frame pretraining](../single_frame/README.md) | 2,241 train / 237 val pairs, matched by filename | `EventMLLM/{train,val}/{RGB,event}/` |
| Video alignment and shared gate | `training/training_samples.json`, 900 train / 108 val clips | Left-camera frames under `media/dsec/` |
| DSEC inference | `dsec/{questions_original,media_manifest}.json`, 57 segments | `dsec/RGB/<id>/` and `dsec/event/<id>/` |
| Image LoRA | `training/image_{train,val}.json`, 9,318 / 256 questions | `media/EventMLLM/{rgb,event}/<filename>` |
| Video LoRA | `training/star_{train,val}.json`, 8,000 / 1,000 questions | STAR video paths below |
| Transfer | `{star,mvbench}/{questions,media_manifest}.json` | STAR and MVBench paths below |

## DSEC training and validation

Each 100-frame slice contributes two disjoint clips, `head2s` and `tail2s`.
Use the 12 ordered `rgb[i]` and `event[i]` paths in each clip. The slice number
and frame numbers use six digits. For example, the first pair in
`zurich_city_10_b_slice000012_vis-binary_max_tail2s` is

```text
media/dsec/OpenDataLab-DSEC-Semantic/DSEC-Semantic/TrainingData/zurich_city_10_b/images/left/rectified/001260.png
media/dsec/cache/dsec_autocached_event_vis_no_rectify/samples/zurich_city_10_b_slice000012_vis-binary_max/event_vis/frame_000060.png
```

The event offsets are `0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37` for a head.
Add 60 for a tail. RGB frame numbers add `100 × slice` to these offsets.
The gate uses slots 2 and 9 (zero-based) from 450 training and 108 validation
clips. The splits share one sequence, `zurich_city_10_b`, with disjoint frames.

## DSEC inference

The 57 right-camera segments come from 12 sequences held out of video alignment.
For each stream, sort images lexicographically and apply the same zero-based
`source_indices` from the manifest. The folders can differ in length. Keep their
original contents, including unselected frames. Both streams are checked even
for Native. Resize the selected 18–60 frames per segment to 336 × 336 with
bicubic interpolation. Apply Pillow brightness to RGB alone. Four questions
at 17 levels yield 3,876 responses per model.

Use `annotations.sha256.json` for the current questions. The media manifest's
`question_sha256` refers to an earlier revision. The counting development
snapshots `dsec/gamma.json` and `dsec/v0.json` each change 14 all-57 targets.
Score them separately (124 active entries on 50 segments and 142 on 51).

## Instructions and transfer

Each `training/schedule_{20261013,43}.json` selects 1,500 groups of three image
questions and one STAR question by zero-based training index. Both image pools
come from EventMLLM training QA. Restore these separately from single-frame data.

- STAR pairs `media/STAR/videos/Charades_v1_480/<id>.mp4` with
  `media/STAR/events_mp4_gpu{4,5}/<id>.mp4`. Follow the exact recorded folder.
  The 519 transfer questions use 324 videos outside both instruction pools.
- MVBench uses `media/MVBench/{video,events}/`, including TVQA RGB frame folders.
  Eleven questions reference STAR media. The release covers 3,786 of 4,000
  questions across 19 tasks, including 445 with known STAR instruction overlap.
  See [transfer protocols](../video_event/TRANSFER.md).

## Verify on CPU

```sh
python -m single_frame.train --check-only --data datasets/EventMLLM
python datasets/verify.py datasets --alignment-only --paths
python datasets/verify.py datasets --dsec-only --paths
python datasets/verify.py datasets --dsec-only --media
python datasets/verify.py datasets
python datasets/verify.py datasets --media
```

Run only the commands for installed stages. The last two require all 15
manifests. Without flags, the verifier checks metadata and annotation hashes.
`--paths` also checks the required files and sampled positions without decoding.
`--media` adds image QA hashes and all DSEC evaluation pixel hashes, including
17 RGB levels, using Pillow. For alignment and video files this command checks paths and sampled TVQA frame positions. The [asset guide](../docs/ASSETS.md) covers video decoding checks.
