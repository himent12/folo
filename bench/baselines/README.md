# Detector benchmarks

Use [matched prediction latency](#matched-prediction-latency) for the current FOLO and YOLO26 downloads.
The original Ultralytics suite measures parameters, GFLOPs, GPU forward passes, the whole predictor, CPU time,
one training step and the whole trainer. See its [reproduction steps](../../docs/BENCHMARKS.md#reproduce),
[Method](../../docs/BENCHMARKS.md#method) and [Results](../../docs/BENCHMARKS.md#results).

| file | what it does |
|---|---|
| [`matched_predict.py`](matched_predict.py) | Runs the [Rust worker](../../crates/folo-vision/examples/matched_predict.rs) and the Ultralytics predictor in alternating blocks |
| [One CPU thread](results-matched-cpu1.json) and [eight CPU threads](results-matched-cpu8.json) | Individual prediction times, environment, file digests, round order, background CPU load and box counts |
| [`test_matched_predict.py`](test_matched_predict.py) | Checks the rotation, recomputes the statistics and compares them with the published table without loading either framework |
| [`ultralytics_bench.py`](ultralytics_bench.py) | the harness: runs the sections picked with `--sections` (`params`, `gpu_fwd`, `gpu_e2e`, `cpu`, `train_step`, `train`) and writes one results JSON |
| [`bench_timing.py`](bench_timing.py) | timing helpers and statistics: per-call latency and throughput (CUDA or host), training throughput, CPU use around a measurement |
| [`bench_workloads.py`](bench_workloads.py) | what is measured: the models (`yolo26n`, `yolo26s`, `yolo26m`; training `yolo26n` and `yolo26s`), 640 px, the predictor end to end, and the synthetic dataset (shapes on coloured noise, 3 classes, YOLO format) |
| [`render_tables.py`](render_tables.py) | Prints or updates the original suite’s tables or, with `--matched`, the current latency and round variation tables |
| [`results-rtx4080s.json`](results-rtx4080s.json) | the raw November incumbent results in docs/BENCHMARKS.md ([Machine](../../docs/BENCHMARKS.md#machine)) |
| [`results-blackwell.json`](results-blackwell.json) | Original `packed_summary.json` from the [Blackwell campaign](../../docs/notes/coco-superkd-campaign.md). COCO scores in fractions, batch-32 wall time in seconds and packed model digests |
| [`results-colab.json`](results-colab.json) | [Matched Colab runs](../../docs/notes/colab-detection.md), with image IDs, file digests, latency summaries by round, memory, training and paired COCO differences |
| [`test_ultralytics_bench.py`](test_ultralytics_bench.py) | CPU-only tests of the harness's bookkeeping (no torch, no GPU, no Ultralytics import) |
| [`test_render_tables.py`](test_render_tables.py) | tests of `render_tables.py` (pure Python) |

## Matched prediction latency

Use Python 3.12 with PyTorch, torchvision, NumPy, psutil, OpenCV and Ultralytics 8.4.198.
The [published runs](../../docs/BENCHMARKS.md#prediction-latency) used FP32 on an i7-14700KF.
Put the [`models-v2` downloads](https://github.com/himent12/folo/releases/tag/models-v2)
(`folo-n.folo` and `folo-s.folo`) and the [Ultralytics checkpoints](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
(`yolo26n.pt` and `yolo26s.pt`) in one directory. Check the [file digests](../../docs/BENCHMARKS.md#model-provenance).
The script uses the 64 COCO val2017 image IDs in [the Colab record](results-colab.json).

From the repository root, set `COCO` to your COCO 2017 root and `WEIGHTS` to that directory.
On Windows append `.exe` to the worker filename. The example makes both hardware threads of all
eight performance cores available to both runtimes in each session. Adjust `cpus` for your
machine's topology or drop `--cpus "$cpus"` for a local run with unrestricted OS scheduling.
For publication, use the same set of logical processors at both thread counts.

```sh
cargo build --release -p folo-vision --example matched_predict
worker="${CARGO_TARGET_DIR:-target}/release/examples/matched_predict"
cpus=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
for threads in 1 8; do
  python bench/baselines/matched_predict.py --worker "$worker" --weights "$WEIGHTS" \
    --images "$COCO/val2017" --work-dir runs-bench/matched --target cpu \
    --threads "$threads" --cpus "$cpus" --out "runs-bench/cpu$threads.json"
done
```

The worker decodes the images once and shares the pixels with Python. A timer starts inside each process,
so moving pixels or instructions between processes is outside the measurement. We check the actual input tensor
on a non-square photo during warm-up. The driver verifies the Rayon and PyTorch thread counts and waits
for less than 15% total CPU load before the timed rounds. The `telemetry` entry for each round records
CPU use in cores for each block, separating the predictors from the rest of the machine.
`round_ns` holds the individual wall times in nanoseconds, in image
order starting at index `(11 × round) mod 64` for zero-based rounds. `round_boxes` counts the returned boxes.
The [measurement protocol](../../docs/BENCHMARKS.md#prediction-latency) covers settings and limitations.

To refresh the published results, compare the distribution of calls and background load across
rounds. Replace `results-matched-cpu1.json` and `results-matched-cpu8.json` with runs from
the same machine, worker build and checkpoints. Review the hardware and software versions in the text, then run

```sh
python bench/baselines/render_tables.py --matched --update docs/BENCHMARKS.md
python -m unittest discover -s bench/baselines -p "test_*.py"
```

### Optional GPU runs

On a machine with one NVIDIA GPU and CUDA PyTorch, replace the CPU target and thread options (including `--cpus`)
with `--target fp16` or `--target fp32` and use a separate output path. FP16 requests tensor
cores on FOLO. Both runtimes synchronize before the timer stops. TF32 is disabled for PyTorch.

The driver allows up to 120 seconds (`--wait`) for each preflight load check. A zero wait
requests one sample without retries. The matched benchmark refuses to start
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
