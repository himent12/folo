# One detector size per image

A close-up often works at a smaller size than a crowded street. With
`--auto-size`, FOLO samples the decoded RGB image, chooses one canvas and
runs the detector once. Adding `--tta-hflip` runs a second, mirrored view
on the same canvas. The choice comes before letterboxing. It needs no
pilot detections, labels or previous frames. The detector and downloaded
weights are unchanged.

```sh
folo predict --model folo-n photo.jpg --auto-size --refine-edges \
  --fusion sebf --score dfl-rank --iou 0.78 --json

folo val --model folo-s --data COCO --auto-size --refine-edges --batch 1 \
  --fusion sebf --score dfl-rank --iou 0.78 --conf 0.001 --max-det 300 --coco --json
```

The [CLI](../CLI.md) reports a histogram of actual inputs and the average
pixel count. For a hard per-image cap, choose [a fixed area](../VISION.md#fitting-one-view-to-a-pixel-budget)
or a fixed square. An average measured on COCO need not hold on another stream.

| Architecture | Candidate sizes in pixels | Longest edge | Maximum area |
|---|---|---:|---:|
| v1 Nano (`folo-n`) | 448, 544, 640, 800, 960 | 1,440 | 921,600 |
| v2 Small (`folo2-s`, published as `folo-s`) | 320, 384, 448, 512, 640 | 960 | 409,600 |
| v2 Large (`folo2-l`) | 448, 544, 640, 736, 896 | 1,344 | 802,816 |

All three support custom weights. Each fits a rectangle to the selected area
and trims whole strides of padding. Large takes Small's winning index and
uses the corresponding size in the Large row. For example, an image that
selects 512 on Small selects 736 on Large. A stream averaging around 640²
pixels can still need 896² for an individual image. There is no fixed mean.

The measurements below cover only the [published Nano and Small checkpoints](https://github.com/himent12/folo/releases/tag/models).
A different camera, training distribution, decoder or score rule can change
which size works best. Fixed shapes can also be faster on devices that cache
a separate execution plan for every shape.

## COCO measurements

We used all 5,000 COCO val2017 images on Google Colab. Each row uses one
detector pass per image, F32, batch one, SEBF, DFL-Rank, IoU 0.78 and
[edge refinement](box-edges.md). We kept up to 300 candidates at confidence
0.001. We scored original-image coordinates with pycocotools. The equivalent
side is the square root of the mean detector input area after any trimming.

| Model | Input rule | Equivalent side, px | Box AP |
|---|---|---:|---:|
| Nano | Fixed square 640 | 640.0 | 38.89 |
| Nano | RGB-selected square, control | 636.2 | 39.31 |
| Nano | Fixed area 640² | 632.9 | 39.24 |
| Nano | RGB-selected area | 628.0 | 39.71 |
| Small | Fixed square 448 | 448.0 | 39.86 |
| Small | RGB-selected square, control | 446.7 | 40.51 |
| Small | Fixed area 448² | 440.5 | 41.44 |
| Small | RGB-selected area | 440.4 | 42.04 |
| Small | Fixed square 640 | 640.0 | 43.67 |

Against a fixed area, the selector gained **0.47 AP** for Nano (95%
interval +0.23 to +0.72) and **0.60 AP** for Small (+0.23 to +0.91).
The gain was positive in 54 and 56 of the 80 classes respectively.
We resampled whole images 2,000 times with replacement, using the same
draws for each pair, seed 2316. The intervals are the 2.5th and 97.5th
percentiles of the AP differences. They describe image sampling, with
weights and settings held fixed.

For context, the [640 × 640 YOLO26n NMS run](colab-detection.md) scored
40.89 AP. Small with selected areas scored 1.16 points higher (+0.70 to
+1.62). Nano with selected areas scored 1.18 lower (−1.64 to −0.73).
The 640 × 640 YOLO26s run scored 48.50 AP. These comparisons use different
resolutions and architectures. Input area alone cannot predict latency.

The initial experiment grouped images by a frozen size assignment and
ran the dense CPU detector on each group, one image at a time. It removed
boxes with no remaining area after clipping. We checked all 10,000 size
decisions against the Rust selector. For Nano, the counts in ascending
size order were 308, 886, 3,196, 608 and 2. For Small they were 149,
1,654, 1,845, 1,259 and 93. The square controls use those same decisions
before fitting the area. We compared the canvas rules on val2017 during
development, so these comparisons are exploratory. For Nano, switching
from selected squares to selected areas gained 0.40 AP (+0.09 to +0.73).
We also tried higher Nano budgets. At a target of 768 the square control
reached 40.06 AP at an equivalent 765.9 pixels, spending about 43% more
pixels than a fixed 640 square. Area fitting reached 39.84 at an equivalent
690.7 pixels and 39.71 at 755.4 pixels. More pixels helped small objects
but hurt large objects.

We also held 3,072 train2017 images out of the selector fit and development
comparisons. The original detector had trained on this split. On these
images, selected Nano areas reached 46.35 AP at 630.6 equivalent pixels,
compared with 46.10 at 638.6 pixels for selected squares. The difference
was +0.25 AP (paired 95% interval −0.62 to +0.69). Increasing the target
to 768 with fitted areas gave 45.84 AP at 754.7 equivalent pixels. This
check gives little evidence for increasing Nano's default budget.

We repeated both 5,000-image val2017 runs with `folo val --auto-size` on Colab at
`61dfca0ec466`. The CLI chose the same shape histograms as the standalone
experiment, with 92 distinct rectangles for Nano and 80 for Small.
After clipping and excluding empty boxes, the image ID, class, score
and four F32 box values matched for all 1,101,169 Nano detections and
791,661 Small detections. The standard validation export keeps boxes
that collapse under clipping. This added 40 zero-area rows for Nano and
226 for Small. Scoring the full exports gave 39.70955 and 42.04428 AP in
both the Rust evaluator and pycocotools, within 0.00002 AP of the filtered
results.

## CPU latency

These measurements cover a warm prediction from a decoded RGB image to
final boxes, including size selection, letterboxing, detection and edge
refinement for FOLO. We also supplied each selected input shape directly
to an Ultralytics NMS predictor. The reference paid no time for choosing
the shapes. A separate fixed 640 run shows how much shape choice matters.

| Predictor | Shape | Median, ms | p90, ms |
|---|---|---:|---:|
| FOLO-n | Selected by Nano | 136.59 | 235.54 |
| YOLO26n | As selected by Nano | 183.75 | 284.17 |
| YOLO26n | Fixed square 640 | 177.12 | 271.99 |
| FOLO-s | Selected by Small | 179.76 | 322.27 |
| YOLO26s | As selected by Small | 254.93 | 400.40 |
| YOLO26n | As selected by Small | 106.66 | 162.81 |

We used a two-vCPU Colab host, F32, batch one and confidence 0.25.
The same 64 images ran in eight rounds with rotated execution order,
512 calls per predictor and setting. The Rust timing harness used
`31ca14f2b51c` with a standalone copy of the selector. These latency
measurements cover a smaller sample than the accuracy runs. In particular,
Small's median was close to YOLO26n at a fixed 640, but its p90 was
50.28 ms higher. With Small's input shapes, YOLO26n was faster at
both percentiles.

## How it chooses

1. Sample 48 × 48 locations on the source. In each of 36 regions,
   measure luminance, color contrast and horizontal and vertical
   differences at four radii. Pool the 24 measurements across regions
   and append four shape and texture features for 124 inputs.
2. Standardize and clip the inputs. A shared 48-unit SiLU layer predicts
   counts in nine size bins. It also predicts class-balanced counts,
   presence and counts by segmentation area. The network uses RGB alone
   at inference. Small and Large only need the first nine values.
3. For each of five sides, estimate how much detection quality the image
   would gain. Nano uses all 36 predictions and the 48 hidden values.
   Small uses nine counts. The fitted biases include the pixel cost.
   Large reuses all five Small scores, including those biases, without refitting.
   Take the highest score, choosing the smaller side on an exact tie.
4. Fit the rectangle at the chosen budget and trim padding.
   The choice costs 8,487 stored F32 values (33,948 bytes for all three models
   together, including normalization constants). These live in the runtime
   alongside the [edge](box-edges.md) and [ranking](rank-decoder.md) weights.

## Fitting the selector

Only COCO **train2017** enters the fit. The labels for the size predictor
come from 65,536 images. We compute the class frequencies for the
weighted targets across all 65,536. The first 61,440 in sorted order
supply the gradient updates. The last 4,096 select a training step using
the weighted Poisson objective. The development and check
sets contain 3,072 other images each. We reserved these outside the earlier
development, rank, pyramid and edge fitting subsets. The underlying
detectors have themselves trained on COCO. These are splits for the size
selector, and results on them cannot stand in for validation results.

On the development images we matched per-class detections from each of
five square sizes with pycocotools. The readout estimates the change in
precision-recall area from increasing one image's weight at one size.
It incorporates the effect on every lower-scoring prediction. We center
gains across sizes within each image, divide each class contribution by
its ground-truth count plus 250 and fit five ridge regressions. We used
five-fold comparisons on the development images to choose the features
and regularization. The final penalties are 2.0 for Nano and 0.1 for
Small after normalization. A single pixel price per model sets the
development mean area near 640² or 448². These fitted prices stay fixed
when processing new images.

The [fitter](../../bench/sizing/fit.py) implements the selected recipe
including the deterministic splits. Start from the repository root.
Use a new work directory, an unpacked COCO directory containing
`train2017/` and `annotations/instances_train2017.json`, and the two
published files under `$WEIGHTS`. Use absolute paths for all three.

```sh
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export FOLO_SIZING_WORK="$WORK" FOLO_TRAIN2017="$COCO/train2017"
export FOLO_SIZING_NANO="$WEIGHTS/folo-n.folo"
python bench/sizing/fit.py prepare "$COCO" "$WORK"
cargo test --release -p folo-vision --lib predict::auto_size::fit::export_auto_size -- \
  --ignored --exact --nocapture
cargo build --release -p folo-cli
python bench/sizing/fit.py small target/release/folo "$WEIGHTS/folo-s.folo" "$WORK"
python bench/sizing/fit.py fit "$WORK"
```

The calibration job generates a validation-shaped directory under
`$WORK/dev` containing only train2017 images. Rust writes descriptors using
the production extractor and the dense Nano detections. The Small run
uses the CLI at batch four. We used Python 3.13, NumPy 2.4.6, orjson
3.13.0 and pycocotools 2.0.11. Expect several hours of CPU work. The
script writes `$WORK/weights.rs` and leaves the repository untouched.
The [checked-in values](../../crates/folo-vision/src/predict/auto_size/weights.rs)
have LF SHA-256 `9835ae16ab10aa83f86f8dd2059de6327344348dd4f449fa2895717b0e6c9ce2`.
Floating-point differences between CPUs, BLAS implementations and
detector builds can change the coefficients.
