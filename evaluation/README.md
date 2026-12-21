# Evaluation

Run the following commands from the repository root with Python 3.8 or later.
Scoring uses only the standard library and runs on CPU. Each invocation scores
one model. Results are fractions in the range 0–1, except counts and MAE.

```sh
python -m unittest evaluation.test_metrics
python -m evaluation dsec --predictions runs/dsec/predictions.jsonl --output dsec_scores.json
python -m evaluation star --predictions runs/star/predictions.jsonl
python -m evaluation mvbench --predictions runs/mvbench/predictions.jsonl
```

The scorer prints JSON unless given a new file via `--output`. Point
`--questions` at a different copy of the manifest if needed. The DSEC
snapshots default to the directory of the questions and can also be set
individually with `--gamma` and `--v0`. All question files and counting
snapshots must match [the published annotation digests](../datasets/annotations.sha256.json)
byte for byte, including when passed by an explicit path.

| Benchmark | Default manifest | Questions or clips | Predictions |
|---|---|---:|---:|
| DSEC | `datasets/dsec/questions_original.json` | 57 clips × 4 tasks | 3,876 |
| STAR | `datasets/star/questions.json` | 519 questions | 8,823 |
| MVBench | `datasets/mvbench/questions.json` | 3,786 questions | 64,362 |

Each prediction must have a unique combination of sample ID, brightness and
task. Supply one complete JSONL file or a JSON array in a `.json` file. For example,

```json
{"sample_id":"interlaken_00_a-right-segment_0","ratio":1.0,"task":"counting","output":"1,0,0"}
```

The file may include extra fields. Missing, duplicated or unexpected keys fail
evaluation. A null or empty answer counts as an attempted response. Only full
predictions are eligible for scoring. Smoke runs and repeated control examples
must stay separate.

## DSEC

The four task names are `counting`, `mcq`, `spatial` and `temporal_comparison`.
The three choice tasks use all 969 clip–brightness pairs each. Accuracy means
exact agreement between option sets A–D. F1 is averaged over individual questions.

Counting uses the order motor vehicles, people, bicycles. Per-category accuracy
includes all enabled decisions in its denominator. Joint accuracy requires
every enabled category to match for that clip and brightness. Ambiguous counts
score zero accuracy. Each model's MAE uses its own parseable decisions. Report
`valid` alongside `n`. MAE is null if no answer parses.

| Counting scope | Ground truth and enabled categories | Decisions | Joint items |
|---|---|---:|---:|
| all57 | Original clip questions, all categories | 2,907 | 969 |
| v0 | `v0.json` | 2,414 | 867 |
| gamma | `gamma.json`, model-informed development subset | 2,108 | 850 |

The paper uses `gamma` for Counting. Its 50 active clips plus the 57 clips
for each of the other three tasks give 221 questions and 3,757
question–brightness pairs. The 850 Counting pairs contain 2,108 enabled
category decisions. Always generate all 3,876 responses so that the three
counting scopes can be evaluated on the same run.

Preserve each snapshot's own counting targets. In each snapshot, the count
vectors for 14 of 57 clips differ from those in the original questions before
applying the category masks. Differences across these scopes can reflect both
the annotation revision and the selected decisions.

### Export DSEC scores by brightness

Run [brightness.py](brightness.py) on one complete prediction file. It uses
the same frozen questions, counting snapshots and parsers as the pooled score.
The input must cover all 57 clips at the original 17 brightness levels, even
if you plan to plot only one task.

```sh
python -m evaluation.brightness --predictions runs/dsec/predictions.jsonl --output runs/dsec/brightness.csv
```

Use `--data PATH` to select another dataset root containing `dsec/`. Omit
`--output` to print CSV to stdout. An existing output file is never overwritten.
The CSV has 102 data rows, six per RGB brightness multiplier. The `brightness`
column uses 1 for the original RGB input. Each row reports `correct`, `n` and
`accuracy` as the fraction `correct / n`.

| `task` | `n` per brightness | Scoring unit |
| --- | ---: | --- |
| `mcq`, `spatial`, `temporal_comparison` | 57 each | Exact option set per clip |
| `all57` | 171 | All three counting categories for 57 clips |
| `gamma` | 124 | Enabled category decisions across 50 clips |
| `v0` | 142 | Enabled category decisions across 51 clips |

For counting, `valid` counts parseable enabled decisions. Invalid answers stay
in `n` and contribute no correct decisions. The `mae` field is blank when
`valid` is zero. Both fields are blank for option tasks. To pool MAE across
levels, weight each nonblank MAE by its own `valid` count. The script cross-checks
the sums of `correct` and `n` against the pooled score for each task. The same
clips recur across brightness levels.

## STAR and MVBench

Use `task="mcq"`. The historical option parser recognizes A–D for STAR and
A–E for MVBench. It accepts compact option lists and isolated option letters.
The report includes answer-weighted accuracy, unweighted mean task accuracy,
per-task scores and a breakdown by brightness. The source video count groups
all 17 brightness variants under their source ID.

STAR includes 324 original questions and 195 additional questions from the
same 324 videos. The report also scores each question group separately.
The primary `overall` result always covers all 519 questions.

For STAR, `paper_selected415` separately reproduces the model-informed
development subset in Table 6. The historical selection maximized pooled
correct answers across Native and Ours at both sizes under task quotas,
source-video grouping and model ranking constraints. Interpret these numbers
as exploratory results. This subset contains 40 feasibility, 195 interaction,
45 prediction and 135 sequence questions from 255 videos, evaluated at all
17 brightnesses (7,055 answers per model). The [fixed membership list](star_paper_sha256.json)
uses SHA-256 hashes of UTF-8 sample IDs. Scoring the full prediction file
reports both results without selecting again based on new predictions.

Reference STAR correct-answer totals for checking the two denominators are
shown below. Native uses the unmodified RGB backbone.

| Model | All 519 questions (8,823 answers) | Table 6 subset (7,055 answers) |
|---|---:|---:|
| 3B Native | 4,408 | 4,134 |
| 3B Ours | 4,684 | 4,359 |
| 7B Native | 5,067 | 4,664 |
| 7B Ours | 5,138 | 4,723 |

MVBench covers 3,786 of the 4,000 official questions for which paired media
were available. It reports the 445 questions with known instruction train
or validation overlap and the remaining 3,341 separately. The overlap flag
refers to the source video.

## DSEC results

Accuracy is in percent. Lower counting MAE is better. Values below follow the manuscript's counting protocol.

| Backbone | Method | Counting ↑ | MAE ↓ | Scene ↑ | Spatial ↑ | Temporal ↑ |
|---|---|---:|---:|---:|---:|---:|
| 3B | RGB only | 60.53 | 1.7339 | 52.73 | 34.47 | 24.97 |
| 3B | **V-EventMLLM** | **65.04** | **1.3147** | **66.25** | **41.49** | **35.60** |
| 7B | RGB only | 60.67 | 1.4450 | 67.18 | 50.67 | 40.45 |
| 7B | **V-EventMLLM** | **65.13** | **1.3145** | **76.47** | **52.63** | **47.88** |

Each choice task uses 969 clip–brightness pairs. Counting uses the model-informed Gamma development subset with 2,108 enabled category decisions across 50 clips. Count targets for 14 of the 57 clips differ from the original annotation before masking. MAE covers 2,108 valid decisions for each RGB baseline, 2,078 for our 3B model and 2,089 for our 7B model. The scorer also returns the original 57-clip and v0 results.
