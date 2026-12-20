# Data layout and verification

Use a single data root for training and evaluation. The code distribution contains checksums for 15 manifests and a CPU verifier. Supply the annotations and the corresponding media separately. The original datasets and the rendered event videos require their own distribution permissions.

```text
datasets/
  dsec/
    questions_original.json    # prompts and all-57 targets
    media_manifest.json        # ordered source indices, frame rates and pixel hashes
    gamma.json                 # counting development snapshot
    v0.json                    # earlier counting snapshot
    RGB/<segment>/             # original ordered image sequence
    event/<segment>/           # original ordered event visualization frames
  training/
    training_samples.json      # paired DSEC alignment clips
    image_{train,val}.json     # image QA pools
    star_{train,val}.json      # fixed video QA pools
    schedule_{20261013,43}.json
  star/{questions,media_manifest}.json
  mvbench/{questions,media_manifest}.json
  media/
    dsec/
    EventMLLM/{rgb,event}/
    STAR/
    MVBench/
```

DSEC evaluation folders are relative to `dsec/`. Training and cross-dataset media paths are relative to the data root. Place RGB and event files at the exact relative paths in each record. The event inputs are precomputed visualizations. A video directory containing stills is valid for some MVBench RGB sources.

Run these commands from the code root, replacing `DATA_ROOT` with your directory. The first checks metadata alone. The second requires Pillow and the media. It checks referenced files, compares the recorded image QA hashes and recomputes every DSEC benchmark RGB, event and brightness digest on CPU. Video file checks cover presence and nonzero length, with a directory-content check for frame sequences.

```sh
python datasets/verify.py DATA_ROOT
python datasets/verify.py DATA_ROOT --media
```

## DSEC protocol

For a benchmark-only installation, run `python datasets/verify.py datasets --dsec-only --media`.
This checks the four DSEC manifests and the source and brightness pixels.
See [getting the data](../docs/ASSETS.md) for the pinned downloads and extraction steps.

The evaluation comprises 57 segments from 12 source sequences, with four questions at each of 17 brightness levels. That yields 3,876 model responses. Brightness levels share source frames. Sort frame names lexicographically and apply `source_indices` to both streams. The sampled clips contain 18–60 frames. Resize to 336 × 336 with bicubic interpolation, then apply Pillow brightness to RGB alone. Hash the concatenated RGB pixel bytes in sampled order. The historical `question_sha256` inside the media manifest refers to an earlier question revision. Use `annotations.sha256.json` to identify the exact question file for this run.

The questions include model-informed development revisions. Keep the all-57 counting targets separate from the Gamma and v0 snapshots. Each snapshot has 14 segments whose targets differ from the all-57 file. Gamma scores 124 category entries across 50 segments and v0 scores 142 across 51 segments. A further enabled v0 segment has no active category. These snapshots affect counting only.

## Training and transfer

| Input | Training | Validation | Details |
| --- | ---: | ---: | --- |
| DSEC alignment | 900 | 108 | 12 RGB/event pairs per clip |
| Image QA | 9,318 | 256 | Fixed eligible records |
| STAR instruction QA | 8,000 | 1,000 | Fixed selection with seed 42 |

DSEC train and validation share one source sequence, `zurich_city_10_b`, with disjoint clip IDs and frame paths. All 12 benchmark source sequences are held out from alignment training and validation. Both LoRA schedules contain 1,500 groups of three image examples and one STAR example. Each schedule records the modality and zero-based index in its training pool.

The STAR evaluation has 324 original questions plus 195 extra questions on those same 324 videos. None of those videos appear in the two STAR instruction pools. The MVBench collection contains 3,786 of 4,000 official questions in 19 tasks. The three phases contribute 3,366, 409 and 11 questions after dropping repeated controls. The second phase uses the last shared frame timestamp as its upper sampling bound. The third uses matching Charades media in the STAR collection. The `known_star_trainval_overlap` field marks 445 questions, leaving 3,341 without known overlap.
