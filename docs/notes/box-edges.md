# Box edges from one detector pass

`--refine-edges` is an optional host step for `predict` and `val`. It adjusts
the four coordinates of a detection using nearby RGB pixels. The detector
runs once. The adjuster keeps the classes, scores, order and number of
detections. It adds CPU work and learned coefficients. Both are separate
from the detector graph exported to ONNX.

```sh
folo predict --model folo-n sample.jpg --imgsz 640 --fusion sebf --iou 0.78 --score dfl-rank --refine-edges
folo val --model folo-n --data "$COCO" --imgsz 640 --coco --fusion sebf --iou 0.78 --score dfl-rank --refine-edges
```

The default is off. The commands above use the fitting resolution and
score rule. The adjustment accepts other sizes and score rules too.
Measure on your own data before enabling it. In particular, if the visual
boundary belongs to another overlapping object, contrast can pull the box
toward the wrong edge.

## How it works

1. Run the ordinary detector and postprocessing. Consider the first 32
   detections with their original ranks. Skip scores below 0.02, invalid
   boxes and boxes narrower or shorter than two network pixels after
   clipping to the resized image. The sampler never reads padding.
2. For each side, take 16 evenly spaced positions along it. At each
   position, sample 21 points across the boundary by bilinear interpolation.
   With `w` the box extent normal to the side, let `s = clamp(w, 32, 200)`.
   The outward distance for integer `k` from −10 to 10 is
   `s × k × (0.008 + 0.00095 × |k|)`. The measurement grid is finer
   near the proposed edge.
3. Summarize RGB contrast and luminance change across each of the 20
   intervals. Six statistics per interval plus 16 geometry, score, rank
   and strip statistics give 136 numbers per side. Standardize them and
   clamp to [−4, 4].
4. A shared 48-unit SiLU layer encodes each side. A 24-unit SiLU layer
   takes the current side, its opposite and the average of its two
   neighbors. Predict one signed displacement. Each side reads the same
   original box, so the calculation is independent of the update order.
5. Multiply the displacement clipped to [−2, 2] by `0.75 × s / 20`.
   Cap movement at 15% of the original clipped extent. Clip the result to
   the image and keep the original box if the adjusted box collapses.

The two large matrices use signed bytes and one F32 scale per output unit.
There are 10,425 stored values in 11,748 bytes, including normalization,
biases, scales and the readout. The matrices and readout use 40,032
multiply-adds per eligible box. These parameters ship in the runtime.
Include them in whole-system comparisons. Prediction reuses the original
RGB buffer if the image already has the detector's resize dimensions.
Otherwise it repeats the host resize for this step, without padding.
Prediction and validation both adjust boxes before converting them to
original coordinates. This avoids rounding across the two-pixel cutoff.
Validation keeps one U8 buffer per in-flight batch and returns it to the
loader's pool once the last edge has been sampled.

## Fitting

The experiment used a frozen compact Nano detector, COCO train2017 and
24 images per batch. It excluded the seeded 5,000-image development set,
the DFL-Rank fitting set and all five four-view fitting and audit lists.
The remaining population supplied 16,384 images selected by seed 2316208.
These are training images for the detector. The development scores measure
the effect of the adjustment, with no guarantee of generalization.

Take the best same-class non-crowd target with IoU at least 0.45. If crowd
overlap covers at least half the box, also require a unique non-crowd
match at IoU 0.50. Capture the original network coordinates before clipping
for the training features. Deployment starts at the visible box so the
prediction and validation paths can use the same rule. The fit produced
134,496 groups of four rows. The main loss penalizes displacement errors
on each side and errors in width and center. Three auxiliary outputs
provide localization-quality targets during training and are dropped
at export. The frozen weights come from update 3,600 of a schedule with
5,500 updates and seed 2316. No COCO val2017 labels enter the fit.

### Reproduce

Use NumPy for split generation and export, and CuPy for the reference fit.
Use the native Rust exporter on a GPU with F16 support. Set `COCO` to
the directory containing `train2017` and `annotations`. A new empty output
directory prevents mixing rows from different models.

```sh
export FOLO_EDGE_DIR="$PWD/edge-fit"
export FOLO_EDGE_IMAGES="$COCO/train2017"
export FOLO_EDGE_MODEL=/path/to/fused-nano.folo
export FOLO_GPU_TENSOR_CORES=1
python bench/fusion/train_edges.py split "$COCO" "$FOLO_EDGE_DIR"
cargo test --release -p folo-vision --lib export_rgb_edge_rows -- --ignored
python bench/fusion/train_edges.py fit "$FOLO_EDGE_DIR"
python bench/fusion/train_edges.py export "$FOLO_EDGE_DIR"
git diff --no-index crates/folo-vision/src/edges/weights.rs "$FOLO_EDGE_DIR/weights.rs"
```

If your development or DFL-Rank images differ from the reference lists,
pass each extra holdout to the split command. Each file contains one
COCO `train2017` filename per line, such as `000000000009.jpg`. The lists
written by `bench/fusion/make_traindev.py` work directly.

```sh
python bench/fusion/train_edges.py split "$COCO" "$FOLO_EDGE_DIR" \
  --exclude dev.txt --exclude rankfit.txt
```

Use this command in place of the original split above. It keeps the
reference exclusions and fills the 16,384 slots from the same seeded
order, skipping the union of the extra lists. Empty files, unknown
filenames and too few remaining images stop the split before it writes
`truth.json`. Omitting `--exclude` reproduces the published split.

The exporter uses a 640-square F16 forward with explicit division by 255
and DFL-Rank after SEBF with IoU 0.78 and a cap of 300. A CPU refit is
available with `fit --cpu`. Different detector weights, array libraries
and devices can change the rows and coefficients. The original fitting
checkpoint was the fused F16 export of the [compact head warm start](compact-nano.md).
The distributed checkpoint can be used for a new fit. SHA-256 identifiers
for the original experiment follow.

| Artifact | SHA-256 |
|---|---|
| Fused F16 Nano used for training | `ec195d8b42328486e815155578f354428f2e71cf4552545ddea2436d3a4c5514` |
| Sorted image list, LF | `944f144a5ea7540d55d38f13ecd4c60b42b61ba2a6f2784c69f8cd97ad25b634` |
| Training rows, little-endian F32 | `ac077737467bf64ffd74deba78e775638e173f5fbd82b085b7836728d22fa540` |
| Exported Rust weights, LF | `a275adaa783c4ff742e7ead41eb91cf73c62fad7400d5e0c7f978838999d3348` |

## Single-pass COCO results

We froze the edge weights before running these paired checks on COCO
val2017. We used the [published detectors](../BENCHMARKS.md#current-detector-downloads)
for both sides of each pair. Each row covers all 5,000 images, one square
forward per image, SEBF and DFL-Rank. The only change within a pair was
`--refine-edges`. The models have been evaluated on val2017 during
development, so these results measure performance on a familiar benchmark.

Run the following on a Google Colab T4 with `FOLO_GPU_TENSOR_CORES=1`.
Repeat with `--refine-edges`, saving to a different path. Repeat the pair
with `--imgsz 704` or `--half` at 640. Use `folo-s` to evaluate Small.

```sh
folo val --model folo-n --data "$COCO" --imgsz 640 --device gpu:0 \
  --batch 16 --workers 2 --conf 0.001 --max-det 300 --iou 0.78 \
  --fusion sebf --score dfl-rank --coco --save-json base.json --json
```

The table gives FOLO’s COCO AP in points. The small-object columns use the
standard COCO area range below 32 × 32 pixels.

| Model | Input | Precision | AP before | AP after | Small before | Small after |
|---|---:|---|---:|---:|---:|---:|
| Nano | 640 | F32 | 38.66 | 38.89 | 19.39 | 19.78 |
| Nano | 640 | F16 | 38.68 | 38.90 | 19.40 | 19.78 |
| Nano | 704 | F32 | 38.96 | 39.18 | 20.29 | 20.57 |
| Small | 640 | F32 | 43.56 | 43.67 | 24.74 | 25.03 |
| Small | 640 | F16 | 43.59 | 43.71 | 24.74 | 25.03 |
| Small | 704 | F32 | 43.91 | 44.02 | 26.38 | 26.53 |

All six pairs had identical image IDs, classes and scores in the same
order. At 640 in F32, the adjustment moved 111,465 of 1,096,832 Nano boxes
and 89,535 of 811,989 Small boxes. Among the Nano boxes that moved, the
median largest coordinate change was 1.03 original-image pixels. The
90th percentile was 5.82 pixels. Larger objects did not always benefit.
For Small at 640 in F32, large-object AP fell from 59.47 to 59.41.

### Cost of prediction

On a separate two-vCPU Colab Xeon, the median full prediction time at
640 in F32 went from 135.09 to 136.50 ms for Nano and from 403.14 to
402.35 ms for Small. The per-round medians overlap for each pair.
Treat those differences as small relative to the variation between runs.
The adjustment does extra work even when the full run happens to be faster.

These timings used one decoded RGB image at a time with confidence 0.25,
a 300-detection limit, square resizing and the same fusion and scoring rules
as the AP run. We sampled 64 paths from the sorted validation JPEGs with
Python's `random.Random(2316).sample`, warmed each configuration for 20
calls and alternated the order of each pair over eight rounds of 64 calls.
We pooled all 512 timings for each median. Timing included
resizing, the forward pass and postprocessing. It excluded file access,
JPEG decoding and model loading.

### Reusing RGB samples

Each side still uses the full 21 by 16 grid. The sampler computes 21
positions across the edge and 16 along it, then combines their indices and
interpolation weights. Opposite sides share the positions along the edge.
That takes 116 one-dimensional address calculations per box (4 × 21 across
and 2 × 16 along), down from 2,688. Both image layouts still interpolate
horizontally before interpolating vertically.

The six contrast statistics occupy separate arrays so that independent
positions can be processed together. Both hidden layers now apply each
weight to all four sides before reading the next weight. The order of
the additions for each feature and each output stays the same.

On a two-vCPU Google Colab Xeon at 2.20 GHz, the revised sampler cut
the median time spent on this step by 30–39%. This table measures edge
refinement alone, in microseconds per image.

| Detector | Input to the sampler | Original | Revised | Speedup |
|---|---|---:|---:|---:|
| Nano | Decoded RGB | 975.82 | 686.21 | 1.42× |
| Nano | Prepared planar bytes | 764.54 | 468.66 | 1.63× |
| Small | Decoded RGB | 918.28 | 624.79 | 1.47× |
| Small | Prepared planar bytes | 722.70 | 449.53 | 1.61× |

We held the detections fixed across both implementations. The two published
models produced 521 and 483 detections respectively on the same 64 COCO
images as the [Colab timing runs](colab-detection.md#what-a-prediction-costs).
We mapped the clipped detections back onto the 640 × 640 canvas before
timing. The RGB path includes resizing the image for sampling. The planar
path starts with the resized pixels already available. Neither includes
decoding JPEGs or running the detector.

We used two Rayon workers, two warm-up rounds and 16 timed rounds, alternating
which implementation ran first. Each entry is the median of the 16 times
for 64 images divided by 64. The revised implementation was faster in
every paired round. Classes, score bits and coordinate bits matched for
all 1,004 detections across both layouts.

To time the full predictor with this option, set `FOLO_BENCH_EDGES=1`,
`FOLO_BENCH_WEIGHTS` to the downloaded file and `FOLO_BENCH_IMAGES` to
a directory of JPEGs. Run `cargo bench -p folo-vision --bench cpu_e2e`.
This uses square 640-pixel inputs, SEBF, DFL-Rank and IoU 0.78.

### Sampling the scans together

With AVX2, one register lane holds one of the 16 scans, so an interval is
sampled on every scan at once. The remaining work follows from that layout.

- A tap reuses the pixels of its neighbor when both fall between the same
  two rows or columns. Around a small box that is most of the 21 taps.
- Opposite sides share their scan positions and interval weights.
- Contrast is transposed once, after which every sum runs in the same order
  as the portable code. No operation is fused. The features are therefore
  identical bit for bit, and so are the boxes.
- A side that reaches the last pixels of the buffer takes the portable path,
  because the vector loads read eight bytes at a time.

Edge refinement alone on one performance core of an i7-1360P, in
microseconds per image. The output bits matched in every row.

| Input to the sampler | Image | Boxes | Median before | Median after | Speedup | Fastest before | Fastest after |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU network input (F32 planes) | 640 × 640 | 1 | 30.3 | 11.1 | 2.7× | 22.9 | 7.4 |
| CPU network input (F32 planes) | 640 × 640 | 32 | 1,024.5 | 370.0 | 2.8× | 921.8 | 304.1 |
| CPU network input (F32 planes) | 1280 × 720 | 32 | 1,007.3 | 347.7 | 2.9× | 933.5 | 284.2 |
| Decoded RGB | 640 × 640 | 1 | 12.1 | 7.0 | 1.7× | 10.1 | 5.9 |
| Decoded RGB | 640 × 640 | 32 | 401.4 | 226.2 | 1.8× | 357.9 | 190.9 |
| Decoded RGB | 1280 × 720 | 32 | 720.8 | 556.6 | 1.3× | 638.7 | 437.8 |

The boxes are random, up to 256 pixels a side. For the 1280 × 720 RGB image
most of the remaining time is the resize. Prefetching the samples did not
help.

The gain depends on what else the machine is doing. No other build was
running when this session started, but one began before it ended. In two
sessions beside other builds, everything took about twice as long and 32
boxes gained 2.0× to 2.2× on the CPU network input and 1.1× to 1.7× on
decoded RGB. With all 16 threads, also beside other builds, they gained 1.6×
to 2.0× and 1.0× to 1.4×.

To repeat the comparison, build the benchmark once per version. The version
without the kernel is its parent commit plus `benches/readout.rs` and the
`[[bench]]` entry. Give each checkout its own target directory, because Cargo
can otherwise link one version's library into both binaries.

```sh
CARGO_TARGET_DIR=target/readout cargo bench -p folo-vision --bench readout --no-run
RAYON_NUM_THREADS=1 FOLO_BENCH_ROUNDS=41 taskset -c 2 ./readout-before
RAYON_NUM_THREADS=1 FOLO_BENCH_ROUNDS=41 taskset -c 2 ./readout-after
```

`--no-run` prints the path of the binary, copied here to `readout-before` and
`readout-after`. We ran them in ten pairs and swapped which build went first
in every pair. One run takes 41 samples per row, each the mean of enough
calls to fill about 0.4 ms. The median columns give the median of the ten
run medians, and the fastest columns the best of all 410 samples. The new
build had the lower median in all ten pairs of every row but the last, where
it had nine. Two binaries with the same library differed by up to 2% on an
idle machine.
