# bench: measurement harnesses

The scripts behind the numbers in [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) and [docs/METRICS.md](../docs/METRICS.md):
Python and shell programs that run FOLO and Ultralytics side by side, check FOLO's evaluator and ONNX export against
reference tools, and keep the raw results. None of it is part of the cargo workspace. `cargo test` runs one script
from here: `crates/folo-cli/tests/onnx.rs` calls [`parity/onnx_check.py`](parity/onnx_check.py).

Three different things in this repository are called "bench":

| what | where | documented in |
|---|---|---|
| these measurement harnesses | `bench/` | [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) |
| vision benchmarks, the Studio and API feature (stress conditions, plans, leaderboards) | `crates/folo-bench`, `/api/bench/...` | [docs/BENCH.md](../docs/BENCH.md) |
| Rust speed benchmarks | `crates/<crate>/benches/*.rs`, run with `cargo bench -p <crate> --bench <name>` | [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) |

## Choosing an image size

[`sizing/fit.py`](sizing/fit.py) fits the optional [single-pass size selector](../docs/notes/auto-size.md)
using COCO train2017. It shares the RGB feature extractor with Rust prediction.

## World and Omni rollouts

[Motion feedback](motion/README.md) describes the optional learned RGB update,
how to collect frozen training windows, regenerate the readout and score
matched forecasts on new sequences.

[`forecast_controls.py`](forecast_controls.py) compares the five initialization
and solver controls from the [World forecast benchmark](../docs/notes/opposite-noise.md).
Pass one `--game NAME FILE.csv [FILE.csv ...]` group per simulator. The scorer
uses Python 3 and NumPy and matches methods by reset seed before bootstrapping.

[`rollouts.py`](rollouts.py) summarizes the paired CSVs from the Rust
[World](../docs/WORLD.md#measuring-feedback) and [Omni](../docs/OMNI.md#feedback-in-omni-rollouts)
feedback benchmarks. Run `python bench/rollouts.py pong.csv` using Python 3 and NumPy.
Pass several files to pool clips from the same experiment. Keep the same horizon, weights,
solver and resolution across files. Each file has its own seed space. Rows may arrive
out of order, but both modes must cover every frame or trajectory exactly once.

The summary compares mean PSNR with ordinary inference, display-only correction and copying
the most recent real frame. Moving-pixel PSNR pools squared errors and active channel counts.
The 95% percentile intervals use 4,000 paired resamples of entire trajectories with seed 2316.
They describe this sample. Multiple windows from the same video can be correlated.

[`forecast_boxes.py`](forecast_boxes.py) compares the original anticipated detections with
two simple controls and the [Omni forecast filter](../docs/OMNI.md#forecast-box-refinement)
on TeamTrack side-view sequences. See the [input recipe](../docs/OMNI.md#reproducing-the-comparison)
for the video crop, JSON Lines files, Python packages and arguments. It uses the official
pycocotools evaluator for pooled AP and optional breakdowns by lead time and clip.

## Folders

| folder | the question it answers | where the results are reported |
|---|---|---|
| [`baselines/`](baselines/README.md) | How accurate are [both YOLO26 heads](baselines/README.md#yolo26-accuracy)? How fast are prediction, forward passes and training? | [Prediction latency](../docs/BENCHMARKS.md#prediction-latency) and [original measurements](../docs/BENCHMARKS.md#results) |
| [`finetune/`](finetune/README.md) | Fine-tuned from their COCO weights on four small public datasets, how accurate are FOLO and YOLO26 under one scorer? | docs/BENCHMARKS.md, [Fine-tuning on small datasets](../docs/BENCHMARKS.md#fine-tuning-on-small-datasets) |
| [`parity/`](parity/README.md) | Does FOLO's mAP match pycocotools, how far is Ultralytics' mAP from it, and does `folo export --format onnx` compute what FOLO computes? | docs/METRICS.md, [Parity with pycocotools](../docs/METRICS.md#parity-with-pycocotools) and [Differences from Ultralytics' mAP](../docs/METRICS.md#differences-from-ultralytics-map); docs/CLI.md, [ONNX export](../docs/CLI.md#onnx-export) |
| [`trainer/`](trainer/README.md) | How long do `folo train` and `folo val` take (start-up, first epoch, sustained img/s), one build against another? | docs/BENCHMARKS.md, the hill-climb sections, e.g. [The trainer (row 10)](../docs/BENCHMARKS.md#the-trainer-row-10) |
| [`learn/`](learn/README.md) | Trained from scratch on the same COCO subset, how do FOLO and Ultralytics compare, and what do their augmentations produce? | [docs/notes/hill/learn.md](../docs/notes/hill/learn.md) |
| [`lut/`](lut/README.md) | How small can a detector file get? | Fit and verify [LUT1 weight blocks](../docs/FORMAT.md#packed-detector-weights) from unlabeled training images and prepare a single download for inference and fine-tuning |
| `fusion/` | Which post-processing (NMS variants, box fusion) scores best on FOLO's pre-NMS candidates? | [Post-processing comparisons](../docs/notes/hill/r3-fusion.md) and [fitting DFL-Rank](../docs/notes/rank-decoder.md) with `train_rank.py` (`--json` for runtime `--rank-table`). [Four-view refinement](../docs/notes/pyramid-readout.md) uses `train_pyramid.py`. [Single-pass box edges](../docs/notes/box-edges.md) uses `train_edges.py` (`--json` for runtime `--edge-table`) |
| [`motion/`](motion/README.md) | How well does the learned RGB feedback loop reduce rollout drift in World and Omni? | [Learned RGB feedback](../docs/notes/motion-feedback.md) |
| `sizing/` | Which single-pass input size gives the best accuracy/compute trade-off per image from RGB features? | [Single-pass sizing](../docs/notes/auto-size.md) (`sizing/fit.py`) |
| [`distill/`](distill/README.md) | Multi-model Weighted Boxes Fusion (WBF) pseudo-labeling (`pseudo_label.py`, `wbf_ensemble.py`, `make_pseudo_dataset.py`) plus legacy teacher-swap diagnostics | [bench/distill/README.md](distill/README.md), [docs/notes/hill/r4-distill.md](../docs/notes/hill/r4-distill.md) |
| [`_common.py`](_common.py) | Shared stdlib-only CLI, atomic JSON/JSONL, file locking, SHA-256, Ultralytics isolation, and COCO/YOLO helpers used across `bench/` harnesses | Shared utility module |
| [`_test_support.py`](_test_support.py) | Scratch directories (`TempDirCase`, `make_temp_dir`) under `FOLO_TEST_TMP` and subprocess helpers for `bench/` tests | Test helpers |

`fusion/` holds the post-processing and readout fitting scripts (originating from hill-climb 3). Each script's docstring says what
it does; the notebooks above say how they were used. `fusion/` reads the dump that
`cargo run -p folo-vision --example candidate_dump` writes, and `fusion/make_fixture.py` writes
`crates/folo-vision/tests/fixtures/fusion/dfl.json`, which `crates/folo-vision/tests/detect/nms_fusion.rs` reads.

## Conventions

- **Run from the repository root.** The usage lines and default output paths (`bench/baselines/results.json`,
  `crates/folo-vision/tests/fixtures/coco/`) are relative to it.
- **No pinned Python environment.** There is no requirements file; each folder's README lists the packages its
  scripts import. The scripts that drive Ultralytics confine its settings, downloads and runs to a `--work-dir` and
  turn off its auto-install and telemetry.
- **`D:/` paths are the maintainers' machine** (AGENTS.md, On the maintainers' machine). Where a usage line or a
  default has one, pass your own path; where a shell script hard-codes one, the folder's README says so.
- **Tests:** `baselines/`, `distill/`, `finetune/`, `fusion/`, `lut/` and `parity/` have `test_*.py` files, run with
  `python -m unittest discover -s bench/<folder> -p "test_*.py"`. The [Linux engine job](../docs/CI.md#rust-workspace)
  runs the baseline tests, including verification of the published timing records.
  CI also runs `parity/onnx_check.py` through `crates/folo-vision/tests/model/onnx.rs` (`rust (linux, engine)`) and
  `crates/folo-cli/tests/onnx.rs` (`rust (linux, apps)`) in `ci.yml`.
- **Scratch output** goes to `runs-bench/`, `runs/` and `datasets/`, which `.gitignore` excludes. Committed results
  are `baselines/results-*.json` and `finetune/results/`.

[Back to the repository README](../README.md)
