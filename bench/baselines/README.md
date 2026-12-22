# Detector benchmarks

See [YOLO26 accuracy](#yolo26-accuracy) for both detector heads and
[matched prediction latency](#matched-prediction-latency) for the current FOLO and YOLO26 downloads.
The original Ultralytics suite measures parameters, GFLOPs, GPU forward passes, the whole predictor, CPU time,
one training step and the whole trainer. See its [reproduction steps](../../docs/BENCHMARKS.md#reproduce),
[Method](../../docs/BENCHMARKS.md#method) and [Results](../../docs/BENCHMARKS.md#results).

| file | what it does |
|---|---|
| [`yolo26_coco.py`](yolo26_coco.py) | Evaluate one YOLO26 head on all 5,000 validation photos with unrounded predictions |
| [`test_yolo26_coco.py`](test_yolo26_coco.py) | Checks label conversion, COCO category IDs and full-precision predictions without a GPU or dataset |
| [YOLO26 COCO records](results-yolo26-coco.json) | Checkpoint and prediction digests, observed inputs, box counts and the full precision and recall metrics for all four runs |
| [`matched_predict.py`](matched_predict.py) | Runs the [Rust worker](../../crates/folo-vision/examples/matched_predict.rs) and the Ultralytics predictor in alternating blocks |
| [One CPU thread](results-matched-cpu1.json) | Individual prediction times, environment, file digests, round order, background CPU load and box counts |
| [`test_matched_predict.py`](test_matched_predict.py) | Checks the rotation, recomputes the statistics and compares them with the published table without loading either framework |
| [`ultralytics_bench.py`](ultralytics_bench.py) | the harness: runs the sections picked with `--sections` (`params`, `gpu_fwd`, `gpu_e2e`, `cpu`, `train_step`, `train`) and writes one results JSON |
| [`bench_timing.py`](bench_timing.py) | timing helpers and statistics: per-call latency and throughput (CUDA or host), training throughput, CPU use around a measurement |
| [`bench_workloads.py`](bench_workloads.py) | what is measured: the models (`yolo26n`, `yolo26s`, `yolo26m`; training `yolo26n` and `yolo26s`), 640 px, the predictor end to end, and the synthetic dataset (shapes on coloured noise, 3 classes, YOLO format) |
| [`render_tables.py`](render_tables.py) | Prints or updates the original suite’s tables or, with `--matched`, the current latency and round variation table |
| [`results-rtx4080s.json`](results-rtx4080s.json) | the raw November incumbent results in docs/BENCHMARKS.md ([Machine](../../docs/BENCHMARKS.md#machine)) |
| [`results-blackwell.json`](results-blackwell.json) | Original `packed_summary.json` from the [Blackwell campaign](../../docs/notes/coco-superkd-campaign.md). COCO scores in fractions, batch-32 wall time in seconds and packed model digests |
| [`results-colab.json`](results-colab.json) | [Matched Colab runs](../../docs/notes/colab-detection.md), with image IDs, file digests, latency summaries by round, memory, training and paired COCO differences |
| [`test_ultralytics_bench.py`](test_ultralytics_bench.py) | CPU-only tests of the harness's bookkeeping (no torch, no GPU, no Ultralytics import) |
| [`test_render_tables.py`](test_render_tables.py) | tests of `render_tables.py` (pure Python) |

## YOLO26 accuracy

The [accuracy table](../../docs/BENCHMARKS.md#one-pass-at-640-pixels) reports both heads of each
YOLO26 checkpoint. The end-to-end head selects its own detections. The alternative head uses
non-maximum suppression (NMS) at IoU 0.70. FOLO has [separate evaluation instructions](../../docs/BENCHMARKS.md#reproduce-the-accuracy-runs).

The December 22 runs used Windows 11, an RTX 4080 SUPER, Python 3.12, PyTorch 2.11.0 with CUDA,
torchvision, Ultralytics 8.4.198, NumPy, OpenCV, PyYAML and pycocotools 2.0.11. Set `COCO` to
the directory containing `val2017/` and `annotations/instances_val2017.json`. Set `WEIGHTS` to
the directory with [the official v8.4.0 checkpoints](https://github.com/ultralytics/assets/releases/tag/v8.4.0).
The script checks both the annotations and the weights by digest. Give each run a fresh output
directory. The script creates one subdirectory per model and head under `--work-dir`.

```sh
for model in yolo26n yolo26s; do
  for head in e2e nms; do
    python bench/baselines/yolo26_coco.py --coco "$COCO" --weights "$WEIGHTS" \
      --work-dir runs-bench/coco --model "$model" --head "$head"
  done
done
```

Each subdirectory contains the full-precision COCO predictions and `metrics.json`. The forward
hook checks the input shape, precision, head and sample count after warm-up. In `observed`
the two flags are the model’s end-to-end and training flags, in that order.
The recorded `wall` time in seconds includes validation and writing predictions.
Use the [separate CPU measurements](#matched-prediction-latency) for prediction latency.
When updating the [run records](results-yolo26-coco.json), put each metrics object under
its matching `runs` key, such as `yolo26n/e2e`. Keep the settings and hardware description
with the runs. Check [every displayed score](../../tools/charts/README.md#update-a-measurement)
against the source before publishing.

## Matched prediction latency

Use Python 3.12 with PyTorch, torchvision, NumPy, psutil, OpenCV and Ultralytics 8.4.198.
The [published comparison](../../docs/BENCHMARKS.md#prediction-latency) used FP32 on one
performance core of a Core i7-14700KF under Windows 11.
Put the [`models-v2` downloads](https://github.com/himent12/folo/releases/tag/models-v2)
(`folo-n.folo` and `folo-s.folo`) and the [Ultralytics checkpoints](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
(`yolo26n.pt` and `yolo26s.pt`) in one directory. Check the [file digests](../../docs/BENCHMARKS.md#model-provenance).
The script uses the 64 COCO val2017 image IDs in [the Colab record](results-colab.json).

From the repository root, set `COCO` to your COCO 2017 root and `WEIGHTS` to that directory.
On Windows append `.exe` to the worker filename. The example pins both runtimes to the
same logical CPU. Adjust the indices for your machine. Include all processors that
share the physical core in `--monitor-cpus`. Omit that flag for a host-wide load check.
For an eight-thread experiment, use `--threads 8` with at least eight CPUs in `--cpus`.

```sh
cargo build --release -p folo-vision --example matched_predict
worker="${CARGO_TARGET_DIR:-target}/release/examples/matched_predict"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python bench/baselines/matched_predict.py --worker "$worker" --weights "$WEIGHTS" \
  --images "$COCO/val2017" --work-dir runs-bench/matched --target cpu \
  --threads 1 --cpus 14 --monitor-cpus 14,15 --out runs-bench/cpu1.json
```

The worker decodes the images once and shares the pixels with Python. A timer starts inside each process,
so moving pixels or instructions between processes is outside the measurement. We check the actual input tensor
on a non-square photo during warm-up. The driver verifies the Rayon, OpenCV and PyTorch thread counts and waits
until each monitored logical processor is below 5% load. The `telemetry` entry for
each round records CPU use in cores for each block. It separates the predictors
(`ours`) from background work on the monitored processors (`monitored_others`)
and on the whole host including those processors (`others`).
On Linux, the background figure includes interrupts and CPU time taken by the hypervisor.
`round_ns` holds the individual wall times in nanoseconds, in image
order starting at index `(11 × round) mod 64` for zero-based rounds. `round_boxes` counts the returned boxes.
The [measurement protocol](../../docs/BENCHMARKS.md#prediction-latency) covers settings and limitations.

To refresh the published results, use a clean checkout and rebuild the worker. The table generator
rejects runs where the monitored background load exceeds 0.40 cores in any block or the slowest round
median exceeds the fastest by more than 10% for any configuration. These are publication
checks for this specific workload. Inspect the distribution and the ordering of the rounds
even when those checks pass. Retain the complete session, including slow calls.
Replace `results-matched-cpu1.json` with the new record. Review hardware, software
versions and the description of background load in the text, then run

```sh
python bench/baselines/render_tables.py --matched --update docs/BENCHMARKS.md
python -m unittest discover -s bench/baselines -p "test_*.py"
```

### Optional GPU runs

On a machine with one NVIDIA GPU and CUDA PyTorch, replace the CPU target and thread options (including `--cpus` and `--monitor-cpus`)
with `--target fp16` or `--target fp32` and use a separate output path. FP16 requests tensor
cores on FOLO. Both runtimes synchronize before the timer stops. TF32 is disabled for PyTorch.

The driver allows up to 120 seconds (`--wait`) for each preflight load check. A zero wait
requests one sample without retries. A positive budget must allow at least half a second
for CPU counters to advance. The matched benchmark refuses to start
if another GPU process exceeds the [original suite’s threshold](../../docs/BENCHMARKS.md#method)
or the GPU load is unknown. Each round records `nvidia-smi` clocks and a contention sample count.
Check `contention_samples`, `contention_errors` and `other_gpu_load_pct` before using a result.
A zero sample count means load was unobserved. On non-Windows hosts the monitor checks other
CUDA processes only. Treat runs with missing samples or contention as diagnostics.

## Original Ultralytics suite

- A Python with `torch`, `ultralytics`, `opencv-python`, `numpy` and `psutil` (the imports of the three scripts).
  docs/BENCHMARKS.md, Machine, lists the versions the committed results were measured with.
- An NVIDIA GPU with a CUDA build of torch for the GPU sections, and `nvidia-smi` on `PATH` (the script records the
  GPU's state with it). On Windows, the load of other processes on the GPU is read from the per-process
  "GPU Engine" performance counters through PowerShell; elsewhere `nvidia-smi` only says which processes use it.
- `yolo26n.pt`, `yolo26s.pt` and `yolo26m.pt` in `--weights-dir`. They are not committed, and the script exits if one
  is missing rather than let Ultralytics download it.

## Run it

From the repository root (the commands of [Reproduce](../../docs/BENCHMARKS.md#reproduce)):

```sh
python bench/baselines/ultralytics_bench.py --weights-dir <dir with yolo26n.pt, yolo26s.pt, yolo26m.pt> \
    --work-dir <work dir> --out bench/baselines/results-rtx4080s.json
python bench/baselines/render_tables.py bench/baselines/results-rtx4080s.json --update docs/BENCHMARKS.md
python -m unittest discover -s bench/baselines -p "test_*.py"
```

- `--work-dir` defaults to `D:/folo-bench` (the maintainers' machine): pass your own. Ultralytics' config dir,
  downloads and runs, and the synthetic dataset (`<work dir>/data-<train>-<val>-seed0`, 512 train and 64 val images by
  default) go there; the script writes nothing outside `--work-dir` and `--out`.
- `--out` defaults to `bench/baselines/results.json`. Re-running some sections merges them into an existing file;
  `--quick` is a smoke test with fewer iterations.
- `python bench/baselines/ultralytics_bench.py --help` lists every option.

[Up: bench/](../README.md)
