# Four image views for FOLO-n

A small sign is easier to see on a larger canvas, while a large vehicle
may fit the detector better on a smaller one. The width and height of a
long narrow object can favor different canvases. This optional mode uses
four passes through the same detector and lets each object choose how
much to trust each view.

## Run it

```sh
folo predict --model "$MODEL" photo.jpg --pyramid-sizes 576,640,832,1152 \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --json
folo val --model "$MODEL" --data "$COCO" --device gpu:0 --batch 8 \
  --pyramid-sizes 576,640,832,1152 --fusion sebf --score dfl-rank \
  --iou 0.78 --max-det 1000 --coco --save-json four.json --json
```

All four inputs are square. Use four multiples of 32 in 32..=8192.
This option replaces `--imgsz` and `--paired-imgsz` and conflicts with
tiling, `--tta` and their sub-options. The example processes 6.74 times
as many input pixels as one 640 square. Prediction at a single size can
also use a smaller rectangular canvas. For a lighter option, try
[paired views](paired-views.md). The ordinary prediction path stays
the default. Add [`--refine-pyramid`](pyramid-readout.md) to adjust the
scores and box sides after matching. All measurements below use the
original four-view merge without this extra step.
For a [selective fourth pass](pyramid-readout.md#selective-fourth-view),
use `--adaptive-pyramid` with the largest side last. It includes the learned
correction and reports how often the detector used the largest view.
For exactly two passes, [`--adaptive-pair`](pyramid-readout.md#choosing-the-second-view)
uses four strictly increasing sizes. The first pass determines the second
scale for each image. The two views use the same learned correction.

In Rust, pass the sides as `[u32; 4]` to `Predictor::predict_pyramid`,
`Predictor::predict_batch_pyramid` or
`folo_vision::val::validate_pyramid_detector`. The rule works with the
normal decoder as well as the optional [DFL-Rank](rank-decoder.md)
readout. Each view runs its own decoder and suppression before matching.

Validation reads the same images four times. Use a stable dataset.
The loaders divide the worker budget, assigning any remainder to the
last loaders. Each has its own prefetch window. A loader with zero
workers decodes inline. Lower `--batch` for large inputs. Before merging
a batch, the postprocessor checks source indices and original sizes.
It uses ground truth from the first view and reports boxes in original
pixels. The result includes `pyramid_sizes`. The first entry supplies
the reported `imgsz`.

## One vote per view

1. Flip the second and fourth canvases horizontally after letterboxing.
   Undo the reflection before removing padding. This order handles
   asymmetric padding. Clip detections to the original image.
2. Consider the first 128 detections of each view in descending score
   order. For each of the six view pairs, a detection chooses the
   same-class candidate with maximum `IoU⁴ × sqrt(candidate score)`
   at IoU of at least 0.375. An exact tie goes to the earlier candidate.
   Keep only positive matches in which the choice is mutual.
3. Process links from largest to smallest `IoU⁴ × sqrt(score₁ × score₂)`.
   Compute the affinity and sort it in F64 so that very small scores do
   not underflow when multiplied, even when the confidence cutoff is zero.
   Break ties by the two endpoint IDs, each ordered by view then rank.
   Merge two groups only when they have no view in common. The strongest
   links get priority when two nearby instances compete. A group can
   contain at most four boxes, while a list of 1,000 detections per
   view still produces at most 768 links across all six pairs.
4. Every detection beyond the matching window and every unmatched
   detection contributes as a singleton. The earliest member represents
   a group in the final stable sort.

For single-label prediction, each view collects down to the lower of
the requested threshold and 0.10, including per-class thresholds.
Reserve at least 128 detections per view. Apply the requested cutoffs
again after fusion, then sort and truncate to `max_det`. Filtering the
results of a lower-threshold run later can give different matches.
Ordinary multi-label evaluation keeps the full merged ranking up to the
final cap. Inclusive thresholds still apply when requested.

## Confidence and geometry

For an original-image length `L`, let `B` be the longer side of the
source image and `Sᵥ` the side of canvas `v`. A length of 112 canvas
pixels gives the peak weight. Compute this preference over all four
views, including those that missed the object.

```text
zᵥ(L, p) = −p × log²(Sᵥ × max(L, 0.0001) / (112 × B))
aᵥ(L, p, floor) = max(floor, exp(zᵥ − maxᵤ zᵤ))
```

For confidence, take the arithmetic mean of the members' square roots of
box area as `L`. Use `p = 1.25` and a floor of `10⁻²⁵`. Let `M` contain
the views that detected this object and `sᵥ` their scores.

```text
mass     = sum over M of aᵥ
coverage = mass / sum over all views of aᵥ
miss     = exp(sum over M of aᵥ × log(1 − sᵥ) / mass)
score    = (1 − miss) × coverage^(3/2)
```

A missing view counts less when the object is unlikely to be a good fit
at that resolution. When four equally confident detections agree, the
confidence stays the same. A single observation keeps its original
score times its coverage factor. For groups with multiple observations,
the logarithm uses at most the largest F32 score below one. `log1p` and
`expm1` preserve small scores.

Use the average width and average height separately for the two axes,
with `p = 2` and a floor of `1/31`. Average each pair of corners with
weights `aᵥ × sᵥ`. Then run two rounds in which each original weight
is multiplied by `max(0.01, IoU(current estimate, observation))⁴`.
The two ends of an axis always use the same weights. Accumulation uses
F64 and a collapsed estimate keeps its predecessor. Confidence and
group membership remain fixed through both rounds.

## Experiments

We chose the four sizes, reflection order, matching rule and weights on
5,000 train2017 images, the development split of the
[DFL-Rank study](rank-decoder.md#learning-and-folding-the-readout).
That split is disjoint from the images used to fit the score readout.
We fixed the rule before replaying the four views on val2017.
We already knew the validation results of earlier one- and two-view
experiments. The following are measurements of one COCO checkpoint.

An earlier experiment compared several sets of views.
Adding two more passes at 640 and 832 changed
development AP from 0.49863 to 0.50022 with that variant. We kept four
passes. With the final rule the 640 single view, 640 + 960 pair and
four-view setting reached 0.45826, 0.48788 and 0.49960 development AP
respectively.

### What matters in the merge

These controls replay the same four lists of detections per image in
original image coordinates. The two pooled controls concatenate the
lists and apply ordinary same-class greedy NMS. The neutral group uses
equal scale preferences, so coverage is simply the fraction of views
present. The next rows activate scale preferences for confidence and
for coordinates separately, then together. All three use the initial
corner estimate. The final two rows include both reweightings.

| Merge | Development AP | Validation AP | Validation AP50 | Validation AP75 |
|---|---:|---:|---:|---:|
| Pooled NMS at 0.78 | 0.46472 | 0.40950 | 0.56179 | 0.45233 |
| Pooled NMS at 0.60 | 0.47189 | 0.41623 | 0.58715 | 0.44841 |
| Neutral group | 0.48237 | 0.42388 | 0.59494 | 0.47249 |
| Size in confidence only | 0.48812 | 0.42914 | 0.60487 | 0.47836 |
| Width and height in coordinates only | 0.49256 | 0.43225 | 0.59530 | 0.47664 |
| Both, initial corners | 0.49918 | 0.43851 | 0.60498 | 0.48262 |
| Both, refined corners, coverage fixed to one | 0.48491 | 0.42683 | 0.58394 | 0.47146 |
| Both, refined corners and coverage | 0.49960 | 0.43912 | 0.60497 | 0.48262 |

The coverage factor contributed 1.23 AP points in this comparison.
The two reweightings contributed 0.06. The isolated 576, mirrored 640,
832 and mirrored 1152 views scored 0.38310, 0.39372, 0.39874 and
0.36191 validation AP. Across five replays on the validation detections,
the median time for the merge alone was 40.15 µs per image. That
excludes running the detector four times.


### Full detector on COCO

Run the release CLI on all 5,000 val2017 images with FOLO-n COCO v6
(SHA-256 `3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`)
on an RTX 4080 SUPER. The ordinary row uses the default decoder. The
other rows use SEBF, DFL-Rank, IoU 0.78 and a cap of 1,000. We evaluated
the same detector weights at each resolution, with F32 unless marked.
Use batch 16 for the first two rows, eight for pairs and four views,
and four for the 1664 and 640 + 1536 controls.

| View sizes | AP | AP50 | AP75 | Small | Medium | Large | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640, ordinary | 0.38263 | 0.54125 | 0.41188 | 0.18616 | 0.41283 | 0.55508 | 0.59552 |
| 640 | 0.39383 | 0.55688 | 0.42490 | 0.19826 | 0.42279 | 0.56605 | 0.62890 |
| 640 + 960 | 0.42694 | 0.59331 | 0.46839 | 0.25350 | 0.45853 | 0.57426 | 0.67818 |
| 640 + 1280 | 0.43294 | 0.59948 | 0.47602 | 0.27383 | 0.46040 | 0.56412 | 0.69121 |
| 1664 | 0.26731 | 0.42988 | 0.27623 | 0.25481 | 0.37887 | 0.21714 | 0.57428 |
| 640 + 1536 | 0.42608 | 0.59087 | 0.46846 | 0.27570 | 0.44872 | 0.55845 | 0.69002 |
| 576 + 640 + 832 + 1152 | 0.43911 | 0.60497 | 0.48262 | 0.26837 | 0.46768 | 0.58529 | 0.69726 |
| Four views, F16 | 0.43903 | 0.60494 | 0.48261 | 0.26868 | 0.46749 | 0.58472 | 0.69730 |

The four-view run saved 3,721,602 detections. Scoring the JSON with
`pycocotools` 2.0.11 reproduced AP, AP50 and AP75 to within 10⁻¹⁵.
The earlier replay in the ablation table uses cached, remapped boxes.
The release CLI measurement here is the one to use for comparisons.

At nearly equal input area, the 1664 square uses 2,768,896 pixels,
the 640 + 1536 pair uses 2,768,896 and four views use 2,760,704.
The large square loses substantial large-object AP. Distributing the
same pixel budget over several sizes recovers that loss. The 640 + 1280
pair still leads four views on small objects and uses fewer pixels.

We resampled 5,000 images with replacement 1,000 times, using the same
image counts across settings and recomputing all-area AP from the
per-image matches. These are percentile intervals on **AP points**, with
the score rule, checkpoint, classes and view sizes held fixed.

| Four views compared with | AP gain | 95% interval | AP50 gain | AP75 gain |
|---|---:|---:|---:|---:|
| 640 with DFL-Rank | +4.53 | +4.21 to +4.85 | +4.81 | +5.77 |
| 640 + 960 | +1.22 | +1.03 to +1.40 | +1.17 | +1.42 |
| 640 + 1280 | +0.62 | +0.41 to +0.82 | +0.55 | +0.66 |

Compared with 640 + 960, AP rose for 77 of 80 classes. The exceptions
were snowboard (−1.59 points), skis (−0.59) and bench (−0.05).
Against 640 + 1280, AP rose for 56 classes. These counts describe the
observed split. The intervals above cover variation from resampling
images and do not account for training or model selection.

### Other checkpoints

Use the [eleven fine-tuned checkpoints and splits](rank-decoder.md#transfer-to-other-weights)
from the earlier transfer check with the same decoder options. Values
are F32 mean COCO AP across the available seeds, two for Brain Tumor and
three for each other dataset.

| Dataset and split | Images | 640 | 640 + 960 | Four views |
|---|---:|---:|---:|---:|
| BCCD test | 72 | 0.63659 | 0.64316 | 0.64827 |
| Brain Tumor val | 223 | 0.40036 | 0.39192 | 0.39374 |
| Medical Pills val | 23 | 0.80921 | 0.80902 | 0.79912 |
| Signature val | 35 | 0.98573 | 0.98565 | 0.98523 |

BCCD benefits at all three seeds. A single view leads on the other
three means. The sets are small and these tests do not establish
clinical performance. Check a representative split before paying for
the extra passes.

### Single-image latency

These results predate the [GPU upload change](#shared-gpu-upload).

Run `folo predict` in release mode at confidence 0.25 on an i7-14700KF
and RTX 4080 SUPER with Vulkan. Use eight Rayon workers pinned as a
process to one hardware thread on each performance core. For each
setting start six processes. Warm each one with the first eight
lexicographic JPEG filenames of val2017. Give it the next unused block
of 64 files after those eight, with the same blocks across settings.
Alternate the order of the settings across blocks. The single-view
predictor may use a rectangular canvas. Multi-view passes are square.

Each cell is the median of the six within-block medians in milliseconds
per image. Total time includes JPEG decoding and excludes process
startup and JSON writing. Postprocessing includes per-view decoding,
suppression and the final merge.

| Input | CPU F32 | GPU F32 | GPU F16 | CPU post | GPU F32 post | GPU F16 post |
|---|---:|---:|---:|---:|---:|---:|
| 640, ordinary | 9.09 | 3.37 | 3.15 | 0.012 | 0.008 | 0.008 |
| 640, DFL-Rank | 9.35 | 4.21 | 3.28 | 0.036 | 0.036 | 0.028 |
| 640 + 960 | 28.95 | 5.74 | 5.39 | 0.081 | 0.072 | 0.057 |
| Four views | 57.34 | 9.84 | 9.49 | 0.169 | 0.154 | 0.124 |

The extra GPU passes cost more than the merge itself. On CPU the
640 + 960 pair runs in roughly half the time of four views. For a
tight budget, DFL-Rank at 640 keeps one backbone pass. These numbers
measure the CLI on a shared host. The validation AP table uses
square inputs, a lower candidate threshold and batched inference.

## Shared GPU upload

The predictor can use one copy of each input image for all four scales.
This reduces the source traffic for a 1280×720 RGB image from 10.55 MiB to
2.64 MiB before alignment. Each scale still needs a forward pass. A mirrored
view at output column `i` reads the original resize coefficients at
`resized_width − 1 − i`. It keeps the horizontal samples and their weights
in their original arithmetic order. The padding switches sides, so the GPU
can write the reflected canvas directly. The cache distinguishes normal
and reflected tables, even for equal sizes. See [prediction](../VISION.md#one-gpu-upload-for-two-or-four-views)
for the memory fallback.

### Measuring the change

Use the same harness at both revisions. For the reference, copy only
`crates/folo-vision/benches/gpu_trained.rs` from the revision with this
section to `264a570dc` before building. Point the two paths below at the
FOLO-n COCO v6 checkpoint and the val2017 image directory. Repeat for
`f16`, with cooperative matrices off in both cases.

```sh
RAYON_NUM_THREADS=8 FOLO_GPU_BACKEND=vulkan \
FOLO_BENCH_WEIGHTS=/models/folo-n-coco-v6.folo FOLO_BENCH_IMAGES=/coco/val2017 \
FOLO_BENCH_SCALES=n FOLO_BENCH_PRECISION=f32 FOLO_BENCH_IMAGES_N=32 \
FOLO_BENCH_VIEWS=1 FOLO_BENCH_ITERS=32 cargo bench -p folo-vision --bench gpu_trained
```

Use the first 32 images by sorted name, both as decoded and resized to
1280×720 before starting the clock. Predict with the pair (640, 960), the
four scales above, and those same four scales with learned refinement.
Every run uses DFL-Rank, SEBF, confidence 0.25, IoU 0.78 and a 1,000-box cap.
Cycle through complete batches. Warm up with eight calls, then time 32 with
a device synchronization before stopping the clock. This includes upload,
sampling, the detector, per-view postprocessing and merging. It excludes
JPEG decoding and the output fingerprint.

The RTX 4080 SUPER used Vulkan, with eight Rayon workers pinned to one
hardware thread per performance core of an i7-14700KF. Run six pairs of
processes in alternating order. Report the median across processes of each
within-process statistic, in milliseconds per image, reference → shared.
The final column counts pairs where the shared path had lower median
wall time. Preprocessing is the predictor's own timer, including the upload.
The 64-bit fingerprints include ordered class IDs, F32 scores, box coordinates
and detection counts per image. They matched for all 144 pairs.

| GPU | Source | Batch | Views | Median | p90 | Preprocessing | Median ratio | Wins |
|---|---|---:|---|---:|---:|---:|---:|---:|
| F32 | Original | 1 | Pair | 3.457 → 3.336 | 3.910 → 3.932 | 0.452 → 0.264 | 1.036× | 5/6 |
| F32 | Original | 1 | Four | 7.181 → 6.934 | 7.787 → 8.640 | 0.920 → 0.376 | 1.036× | 5/6 |
| F32 | Original | 1 | Refined | 7.200 → 6.870 | 7.795 → 7.891 | 0.901 → 0.355 | 1.048× | 5/6 |
| F32 | Original | 4 | Pair | 2.293 → 2.202 | 2.409 → 2.311 | 0.223 → 0.107 | 1.041× | 5/6 |
| F32 | Original | 4 | Four | 5.076 → 4.723 | 5.331 → 5.026 | 0.469 → 0.120 | 1.075× | 5/6 |
| F32 | Original | 4 | Refined | 5.059 → 4.645 | 5.188 → 4.796 | 0.457 → 0.117 | 1.089× | 6/6 |
| F32 | 720p | 1 | Pair | 3.922 → 3.494 | 4.126 → 3.649 | 0.764 → 0.359 | 1.122× | 6/6 |
| F32 | 720p | 1 | Four | 8.061 → 6.846 | 8.453 → 7.138 | 1.558 → 0.404 | 1.178× | 6/6 |
| F32 | 720p | 1 | Refined | 8.036 → 6.866 | 8.496 → 7.327 | 1.552 → 0.398 | 1.170× | 6/6 |
| F32 | 720p | 4 | Pair | 2.677 → 2.319 | 2.723 → 2.379 | 0.592 → 0.286 | 1.154× | 6/6 |
| F32 | 720p | 4 | Four | 5.835 → 4.820 | 6.006 → 4.927 | 1.187 → 0.299 | 1.211× | 6/6 |
| F32 | 720p | 4 | Refined | 5.818 → 4.848 | 5.987 → 4.994 | 1.189 → 0.298 | 1.200× | 6/6 |
| F16 | Original | 1 | Pair | 3.467 → 3.284 | 3.836 → 4.070 | 0.491 → 0.255 | 1.056× | 5/6 |
| F16 | Original | 1 | Four | 7.218 → 6.778 | 8.066 → 7.651 | 0.916 → 0.350 | 1.065× | 5/6 |
| F16 | Original | 1 | Refined | 7.180 → 6.891 | 8.039 → 8.378 | 0.899 → 0.357 | 1.042× | 4/6 |
| F16 | Original | 4 | Pair | 2.227 → 2.234 | 2.374 → 2.561 | 0.221 → 0.118 | 0.997× | 4/6 |
| F16 | Original | 4 | Four | 4.667 → 4.557 | 4.826 → 5.131 | 0.447 → 0.133 | 1.024× | 5/6 |
| F16 | Original | 4 | Refined | 4.734 → 4.410 | 4.832 → 4.545 | 0.452 → 0.118 | 1.073× | 6/6 |
| F16 | 720p | 1 | Pair | 3.823 → 3.408 | 4.013 → 3.584 | 0.771 → 0.362 | 1.122× | 6/6 |
| F16 | 720p | 1 | Four | 7.949 → 6.713 | 8.334 → 7.124 | 1.541 → 0.390 | 1.184× | 6/6 |
| F16 | 720p | 1 | Refined | 8.007 → 6.768 | 8.434 → 7.200 | 1.549 → 0.400 | 1.183× | 6/6 |
| F16 | 720p | 4 | Pair | 2.553 → 2.244 | 2.609 → 2.297 | 0.589 → 0.285 | 1.137× | 6/6 |
| F16 | 720p | 4 | Four | 5.491 → 4.540 | 5.662 → 4.661 | 1.186 → 0.297 | 1.209× | 6/6 |
| F16 | 720p | 4 | Refined | 5.490 → 4.550 | 5.626 → 4.683 | 1.184 → 0.297 | 1.207× | 6/6 |

The largest reductions came from reusing larger inputs. The 720p runs
improved median wall time in all 12 configurations. At the original sizes
the F16 pair at batch four was essentially tied. Across both source sizes,
23 of 24 medians improved, as did 17 of 24 p90s. The largest p90 regression
was the original-size F32 four-view run at batch one, from 7.79 to 8.64 ms.
Preprocessing improved in all 144 pairs. Timing the full predictor includes
other work whose variation can exceed the saving on small images.

### Individual JPEGs through the CLI

The same comparison through `folo predict --json` includes JPEG decoding.
Run six pairs per setting on the same GPU and checkpoint as above. Use
the first eight name-sorted COCO val2017 images for warm-up in each fresh
process, then successive disjoint groups of 64. Set `RAYON_NUM_THREADS=8`,
alternate revision order and rotate the three configurations between pairs.
Use `--device gpu:0 --precision f32` or `--device gpu:0 --precision f16`
with the scoring settings above. The pair uses `--imgsz 640 --paired-imgsz 960`.
The other two runs use `--pyramid-sizes 576,640,832,1152`, adding
`--refine-pyramid` for the learned correction.

Each time below is the median of six per-process statistics from the
reported `total_ms`, which excludes startup and printing JSON. The p90
uses linear interpolation at rank `0.90 × (64 − 1)`. All 36 pairs of
64-image runs matched exactly on the ordered list of boxes, labels and
scores, including the learned refinement.

| Storage | Views | Median ms before → after | p90 ms before → after | Median wins |
|---|---|---:|---:|---:|
| F32 | Pair | 5.300 → 5.203 | 6.079 → 7.524 | 4/6 |
| F32 | Four | 8.944 → 8.712 | 10.269 → 10.277 | 5/6 |
| F32 | Refined | 9.117 → 9.005 | 10.562 → 11.308 | 5/6 |
| F16 | Pair | 5.053 → 5.078 | 6.080 → 6.902 | 2/6 |
| F16 | Four | 9.223 → 8.464 | 11.543 → 10.095 | 6/6 |
| F16 | Refined | 9.181 → 8.678 | 10.921 → 11.795 | 5/6 |

In these runs the four-view medians improved in both precisions. The
pair was close in either direction. Five of the six p90s rose, with the
largest increase on the F32 pair. For that pair the median of the six
per-process **mean** latencies also rose from 5.34 to 5.62 ms. This
change is most useful on larger, already decoded images.
