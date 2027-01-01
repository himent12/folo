# How FOLO computes detection metrics

Implementation: `crates/folo-vision/src/metrics/` (`Evaluator`; the full COCOeval with crowd regions, area
buckets and AR is `CocoEval`, [below](#full-cocoeval-crowd-regions-area-buckets-ar)). Tests with hand-computed
answers and parity with pycocotools on 24 seeded scenarios:
`crates/folo-vision/tests/detect/metrics_coco.rs` (see [Parity with pycocotools](#parity-with-pycocotools)).

**Short version:** mAP follows **pycocotools** (`COCOeval`, `iouType="bbox"`, area range `all`, `maxDets=100`, no
crowd boxes), and matches it to f32 rounding (≤ 3e-8) for every box with area in `[0, 1e10]`. The one intentional
difference, pycocotools' upper area bound, is switched on by `EvalConfig::coco()` (`coco_compatible`), which then
matches it for every input. Precision, recall and F1 are reported the way Ultralytics reports them: at the one
confidence threshold that maximises the class-mean F1 at IoU 0.5. The confusion matrix follows Ultralytics'
conventions.

## Inputs

Per image: predictions `(box xyxy, score, class)` and ground truths `(box xyxy, class)` in the same coordinates (any
units; the evaluator only compares boxes with each other). Predictions normally come from the post-process with the
validation settings of `docs/MODEL.md` §8.7 / §9.3 (`NmsConfig::val()`: `conf > 0.001`, `iou 0.7`, multi-label,
class-aware, `max_det 300`); the trainer validates after every epoch in network-input pixels and uses `map50_95` as
its fitness. Of the up to 300 detections per image, step 2 keeps at most 100 per class. Images can be added
in any order, but score ties across images are broken by insertion order (see step 4), exactly like pycocotools
breaks them by image id order.

## 1. IoU

`IoU = intersection / union` of two boxes in `f64` (as pycocotools' `bbIou`); `0` if the boxes do not overlap. No
`+1` pixel convention.

IoU thresholds are `t ∈ {0.50, 0.55, …, 0.95}` computed exactly like `numpy.linspace(0.5, 0.95, 10)` (so the 9th one
is `0.8999999999999999`, not `0.9`; this matters only for IoUs that land exactly on a threshold).

## 2. Per-image matching (for each class and each threshold)

For one image and one class `k`:

1. Take the image's predictions of class `k`, sorted by descending score (stable: equal scores keep input order),
   and keep the first `max_dets_per_class` (default 100, COCO's `maxDets`; extra predictions are *dropped*, not
   counted as false positives).
2. For each threshold `t`, walk the predictions in that order. Each one is matched to the **not yet matched** ground
   truth of class `k` with the highest IoU, provided that IoU is `>= t` (ties: the later ground truth, as in
   pycocotools' loop). A matched prediction is a true positive (TP) at `t`, otherwise a false positive (FP).

`Evaluator` computes the overlaps for one prediction at a time and keeps only those at or above 0.50.
Each truth has one matched bit per threshold. With a single eligible truth, the prediction claims all
its still-free thresholds up to the IoU. With several, the greedy choice runs independently at each
threshold. For example, a higher-scoring prediction at IoU 0.60 can leave a duplicate at IoU 0.80
as a false positive at 0.50 and a true positive at 0.75.

Consequences: a duplicate detection of an already matched object is a FP; a prediction of the wrong class is a FP for
its class and the object is a miss for its own class; there is no "ignore" region (FOLO datasets have no crowd
boxes), so every unmatched prediction is a FP. (Except with `coco_compatible`, below.)

### Area range and `coco_compatible`

pycocotools' area range `all` is `[0, 1e5²]`, inclusive, so even "all" ignores some boxes:

- a ground truth whose `area` is outside it is *ignored*: it does not count in `npig`, ignored truths are scanned
  after the regular ones (a prediction that already has a regular match stops there, even if an ignored truth
  overlaps it better), and a prediction matched to an ignored truth is neither a TP nor a FP;
- an *unmatched* prediction whose area (`w * h`) is outside it is ignored rather than a FP. That includes a box
  inverted in exactly one axis (negative area).

FOLO's default leaves this out on purpose: its boxes can be in any unit (`Inputs` above), and a cut-off at a box area
of 10¹⁰ only means something in pixels. For pixel boxes the rule never fires (it needs a side over 100,000 px, or an
inverted box, which FOLO's post-process never makes), so both settings give identical reports.
`EvalConfig::coco()` (`coco_compatible: true`) applies the rule exactly as pycocotools does, using the box area
`(x2 - x1) * (y2 - y1)` in f64. (The original COCO annotation files store the *segment* area as `area`; FOLO only
has boxes, and for the "all" range the difference does not matter in practice.) `ClassReport::truths` then counts
only the regular truths, and a class whose truths are all ignored is not evaluated.

## 3. Counts

For class `k`, `npig` is the number of ground truths of class `k` over all images. Classes with `npig = 0` are
**excluded** from every average (pycocotools gives them AP `-1` and skips them); their predictions still appear in
the confusion matrix. A class with ground truth but no predictions has AP 0. If *no* class has ground truth,
pycocotools reports `-1` for every stat; FOLO reports `0` with an empty `per_class`.

## 4. AP: 101-point interpolation (pycocotools)

For class `k` and threshold `t`:

1. Concatenate all images' kept predictions of class `k` and sort by descending score, **stable** (pycocotools uses
   `mergesort`), so ties stay in image order.
2. Cumulative sums over that order: `tp_i`, `fp_i`.
   `recall_i = tp_i / npig`, `precision_i = tp_i / (tp_i + fp_i + ε)` with `ε = 2.22e-16` (`np.spacing(1)`).
3. Precision envelope, right to left: `precision_{i-1} = max(precision_{i-1}, precision_i)`.
4. For each recall point `r ∈ {0.00, 0.01, …, 1.00}` (101 points, `numpy.linspace(0, 1, 101)`), find the first `i`
   with `recall_i >= r` (`searchsorted(..., side="left")`); the sample is `precision_i`, or `0` if recall never
   reaches `r`.
5. `AP(k, t)` = mean of the 101 samples.

Then:

- `per_class[k].map50 = AP(k, 0.50)`, `per_class[k].map50_95 = mean_t AP(k, t)`, `per_class[k].ap = [AP(k, t)]`.
- `map50 = mean_k AP(k, 0.50)`, `map50_95 = mean_k mean_t AP(k, t)`, `map_per_iou[t] = mean_k AP(k, t)`.

### Worked example

One class, two ground truths, three predictions in score order: TP, FP, TP (IoU 1 each).
`recall = [0.5, 0.5, 1.0]`, `precision = [1, 0.5, 0.667]`, envelope `[1, 0.667, 0.667]`.
Recall points `0.00 … 0.50` (51 points) find `i = 0` → `1`; `0.51 … 1.00` (50 points) find `i = 2` → `0.667`.
`AP = (51 · 1 + 50 · 2/3) / 101 = 0.83498`.

## 5. Precision, recall, F1

At IoU 0.5 only. For a confidence threshold `c`, class `k` counts the kept predictions with `score >= c`:
`P_k(c) = TP / (TP + FP)` (`0` when there are none), `R_k(c) = TP / npig`, `F1_k(c) = 2PR / (P + R)` (`0` when
`P + R = 0`).

`c` runs over a grid `0.000, 0.001, …, 1.000`. `best_conf` (`best_f1_conf` in docs/API.md, `folo val --json` and
`folo.metrics`) is the grid value that maximises `mean_k F1_k(c)`; on ties
the highest such `c` is chosen. The report's `precision`, `recall` and `f1` (and each `per_class` entry's) are the
values at `best_conf`. (Ultralytics does the same selection but interpolates P and R linearly between prediction
scores and smooths the mean F1 curve before the argmax; FOLO uses the exact step functions and no smoothing.)

Every evaluation has its own `best_conf`: the trainer's validation after each epoch (every `Epoch.val` in
docs/API.md carries it, not only the best epoch's), `/eval`, `folo val` and `POST /api/val`. It is absent (`null`)
only when no class has ground truth.

## 6. Curves (for Studio charts)

`report.curves`:

- `recall`: the 101 recall points; `pr` in each curve set is the interpolated precision from step 4 at IoU 0.5 (the
  PR curve whose mean is AP50).
- `confidence`: `0.00, 0.01, …, 1.00`; `precision`, `recall`, `f1` in each curve set are `P_k(c)`, `R_k(c)`,
  `F1_k(c)` from step 5 at those points.
- `all` is the mean over classes with ground truth; `per_class` has one set per such class.

## 7. Confusion matrix

Ultralytics' convention, `(num_classes + 1)²`, indexed `matrix[predicted][true]`, with index `num_classes` meaning
background:

- Only predictions with `score > 0.25` take part (`EvalConfig::confusion_conf`).
- Per image, prediction–truth pairs with IoU `> 0.45` (`confusion_iou`), **regardless of class**, are matched
  greedily one-to-one in descending IoU order. A match adds 1 at `[pred class][true class]` (the diagonal when the
  classes agree).
- An unmatched ground truth adds 1 at `[background][true class]` (a miss); an unmatched prediction adds 1 at
  `[pred class][background]` (a false alarm).

These thresholds are the matrix's own: they are neither the NMS settings (`conf 0.001`, `iou 0.7`) nor `best_conf`,
so the matrix's diagonal is not the `precision` / `recall` of §5. The report keeps them with the matrix
(`ConfusionMatrix::conf` / `iou`), and docs/API.md's `/eval` returns the matrix (transposed: rows = truth) with them
as `confusion_conf` / `confusion_iou`, and with the dataset and split evaluated, so a view can label the matrix.

(Ultralytics 8.4.198 matches in a different order: predictions in descending confidence order each claim their best
unclaimed truth with IoU `> 0.45`. Earlier 8.x releases removed duplicate matches with two `np.unique` passes. Both
agree with FOLO's descending-IoU order whenever each prediction overlaps at most one truth above 0.45 and vice
versa; they can differ in crowded scenes.)

## Parity with pycocotools

`bench/parity/coco_reference.py` generates 24 seeded scenarios and runs pycocotools 2.0.11 `COCOeval` (bbox, area
`all`, `maxDets` 100) on each. It writes the inputs, the 12 `stats`, mAP per IoU threshold and per-class AP (per
threshold, AP50, AP50-95) to `crates/folo-vision/tests/fixtures/coco/*.json`. The scenarios: 1, 3, 5 and 80 classes;
a long low-confidence tail; images with no truths; images with no predictions; near and exact duplicates; tiny
(1/16 px) and huge (90,000 px) boxes; scores tied on 1 or 3 levels; a class with truths and no predictions and the
reverse; over 100 predictions per image, including a cap that cuts through a score tie; IoUs exactly on the
thresholds; crowded overlapping truths; perfect and all-wrong predictions; zero-area boxes; no truths at all; and
boxes outside the area range. Coordinates are multiples of a power of two and scores have three decimals, so both
sides see bit-identical inputs.

`crates/folo-vision/tests/detect/metrics_coco.rs` evaluates every fixture in both modes and compares mAP50-95, mAP50, AP75, mAP at each threshold and
every class's APs with a tolerance of 1e-7. The report's fields are f32, and rounding a value in `[0, 1]` to f32
costs at most 3e-8. Result: the largest difference in any scenario is **3.0e-8**, in both modes, except
`outside_area_range`, where the default is 0.07 off (as intended) and `coco_compatible` is again within 2e-8.
`no_truths_at_all` checks the `-1` / empty convention from step 3. The `Evaluator` does not compute the area-split
stats (`APs/m/l`) or AR; [`CocoEval`](#full-cocoeval-crowd-regions-area-buckets-ar) below does. Regenerate the
fixtures with `python -I bench/parity/coco_reference.py` (a Python with `pycocotools` and `numpy`).

## Full COCOeval: crowd regions, area buckets, AR

`crates/folo-vision/src/cocoeval.rs` (`CocoEval`) is a line-by-line port of pycocotools' `evaluateImg`, `accumulate`
and `summarize` for `iouType="bbox"`, for reporting on real COCO splits (`folo val --coco`, docs/CLI.md). It differs
from the `Evaluator` above in exactly the places COCO's own numbers depend on:

- **Crowd regions** (`iscrowd: 1`) are ground truths that are always ignored. A detection's IoU with a crowd is
  `intersection / area(detection)`, a crowd can be matched by any number of detections, and a detection matched to
  one is neither a TP nor a FP. (The dataset loader drops crowd annotations, so the `Evaluator` counts detections on
  crowds as FPs, which costs a little mAP on COCO.)
- **Area buckets** use the annotation's `area` field (the segmentation area for COCO instances, not the box area):
  all `[0, 1e10]`, small `[0, 32²]`, medium `[32², 96²]`, large `[96², 1e10]`, bounds inclusive. A truth outside the
  bucket is ignored, and so is an unmatched detection whose box area `w·h` is outside it.
- **AR@1/10/100**: matching runs once with the top 100 detections per image and class; `maxDets = m` then keeps each
  image's first `m` of them. AR is the final recall averaged over thresholds and classes.
- **Coordinates**: boxes are in original-image pixels (the predictions are mapped back from the letterbox and clipped
  to the image), as in a COCO results file; the `Evaluator` in the trainer compares in network-input pixels, with
  the predictions clipped to the letterboxed image there (`[pad, pad + size · ratio]` per axis), so a box reaching
  into the padding is scored as the COCO path scores it.
- Score ties across images are broken by image id (pass the COCO image id to `add_image`), then by rank in the image.

It returns the twelve `COCOeval.stats` (`AP`, `AP50`, `AP75`, `APs`, `APm`, `APl`, `AR1`, `AR10`, `AR100`, `ARs`,
`ARm`, `ARl`; `-1` when nothing qualifies) and per-class AP. `crates/folo-vision/tests/detect/metrics_coco.rs` checks all
twelve against pycocotools to **1e-12** on the 24 fixtures above and on three more in `tests/fixtures/coco_full/`
that have crowd regions and segmentation-like areas (`crowd_regions`, `bucket_edges` with areas exactly on 32² and
96², `crowd_only_class`), written by the same script. On a real split, `folo val --coco --save-json dets.json` also
writes the detections as a COCO results file, so pycocotools can be run on exactly the same boxes (examples/coco
does that cross-check on val2017).

To compare two such files on the same split, use the
[paired COCO AP harness](../bench/README.md#paired-coco-ap-from-saved-results).
It reports candidate minus original in AP points and a 95% percentile interval
by resampling whole images, including images where both models returned no detections.

## Mask and keypoint AP

Implementation: `crates/folo-vision/src/task_head/eval.rs`, behind `segment::SegEvaluator` and `pose::PoseEvaluator`.
Both also report the box metrics of the `Evaluator` above. Matching and AP are steps 2 to 4 with another overlap in place
of the box IoU:

- **Masks**: the IoU of the two masks, counted pixel by pixel at the size of the image. At most 100 detections per image
  and class count.
- **Keypoints**: OKS, the mean over the labelled keypoints of `exp(-d² / (2 (2σ)² area))`. At most 20 detections per image
  and class count. As in pycocotools, a truth without labelled keypoints is ignored and compared by the distance of each
  predicted keypoint from its box grown to three times its size, and crowd regions are ignored and can match any number
  of detections.
- **σ**: COCO's 17 values for `kpt_shape` `[17, 3]`, else `1 / K` for every keypoint, as in Ultralytics.
- **Area**: COCO uses the area of the outline. YOLO keypoint labels have none, so `PoseTruth::from_label` takes 0.53 times
  the area of the box, as Ultralytics does. With another area in `PoseTruth::area`, the result is COCO's. OKS mAP from
  YOLO labels is therefore close to, but not the same as, the number from COCO's annotation files.

`recall` in these reports is COCO's AR at the detection limit. Area buckets are not computed. The tests compare 16 images
of random poses and 16 of random masks, with ignored truths, crowds (poses only), score ties and too many detections, with
pycocotools 2.0.11 to 1e-6. `python -I bench/parity/task_reference.py` regenerates them.

## Mean IoU

Implementation: `semseg::SemSegEvaluator` (`crates/folo-vision/src/semseg/eval.rs`). It counts one confusion matrix over
all pixels of all images, at the size of each image. A pixel whose true value is the ignore index counts for nothing.
Then, with `n` pixels in total and, for one class, `t` true pixels, `p` predicted ones and `h` that are both:

- **IoU** of a class: `h / (t + p - h)`. A class that neither the true nor the predicted masks have has none.
- **`miou`**: the mean over the classes that have an IoU. Predicting a class that is nowhere in the truth therefore
  lowers it.
- **`fw_iou`**: the sum of `t / n * IoU`, which weights each class by how common it is.
- **`pixel_accuracy`**: the sum of all `h`, divided by `n`.
- **`mean_accuracy`**: the mean of `h / t` over the classes with true pixels.

The counts are exact, so the results do not depend on the batch size or the number of threads.

## Depth metrics

Implementation: `crates/folo-vision/src/depth/eval.rs` (`DepthEvaluator`). For an image with `n` usable pixels, predicted
depth `p`, measured depth `t` and `d = ln(p) - ln(t)` (Eigen et al. 2014):

| Metric | Definition |
|---|---|
| `abs_rel` | `mean(\|p - t\| / t)` |
| `sq_rel` | `mean((p - t)² / t)` |
| `rmse` | `sqrt(mean((p - t)²))` |
| `rmse_log` | `sqrt(mean(d²))` |
| `silog` | `100 sqrt(mean(d²) - mean(d)²)`, the scale-invariant log error of the KITTI benchmark |
| `delta1`, `delta2`, `delta3` | fraction of pixels with `max(p / t, t / p)` below `1.25`, `1.25²` and `1.25³` |

- A pixel is usable when its depth was measured (above 0 and finite) and lies in `[min_depth, max_depth]`. Predictions are
  clipped to that range. `in_range_share` is the fraction of the measured pixels that are usable. When it is low, the
  metrics say little about the rest of the scene.
- The metrics are computed per image and then averaged over the images, as in the usual evaluation code for NYU and
  KITTI. Images without a usable pixel are counted in `skipped`. `FoloDepthModel::validate` fails when that is all of
  them, for example because of a wrong `depth_scale`.
- `FoloDepthModel::validate` interpolates the prediction to the size of the measured map, so the metrics do not depend on
  the input size. No border crop (Eigen, Garg) is applied.
- With `median_scaling`, each prediction is first multiplied by `median(t) / median(p)`, for models that know depth only
  up to a scale. Numbers with and without it cannot be compared. A prediction whose median is not finite and above 0 is
  not scaled.

## Differences from Ultralytics' mAP

Measured against **ultralytics 8.4.198**. `bench/parity/ultralytics_port.py` is a numpy port of its `box_iou`,
`match_predictions`, `ap_per_class` and `compute_ap`, and `bench/parity/check_ultralytics_port.py` checks it against
the real package on every fixture: identical TP matrices and identical mAP. Since 8.4 the method is close to
pycocotools. Each image's detections are matched greedily in descending confidence order, each one to the best
unclaimed truth of its class, as COCO does. The integration also stops at the last recall reached: `compute_ap`
appends a zero-precision point there. What still differs:

1. **AP integration** is the trapezoidal integral of the precision envelope at 101 recall points
   (`np.trapezoid(np.interp(x, mrec, mpre), x)`), not the mean of 101 left-searched samples. So a perfect detector
   scores 0.995, because the last trapezoid averages 1 and 0, and other values move by about ±0.003.
2. **No per-image cap**: every prediction counts (Ultralytics' `max_det = 300` applies earlier, in NMS). Set
   `EvalConfig::max_dets_per_class = None` to match that part.
3. **No area range**, so huge and inverted boxes count normally, like FOLO's default.
4. **Precision details**: IoU is computed in f32 with `+1e-7` in the denominator, and the thresholds are f32, so an
   IoU exactly on a threshold can fall just below it. For sub-pixel boxes the `1e-7` itself is noticeable. Score
   ties across images are ordered by an unstable `np.argsort`, not by image order, and a detection that ties
   between two truths takes the first one, where COCO takes the last.

Ultralytics minus COCO on the 23 parity scenarios that have truths:

| | median | mean | mean \|Δ\| | range |
|---|---|---|---|---|
| mAP50-95 (8.4.198) | −0.0006 | −0.0003 | 0.005 | −0.027 … +0.045 |
| mAP50 (8.4.198) | +0.0002 | +0.0001 | 0.009 | −0.048 … +0.071 |
| mAP50-95 (legacy) | +0.035 | +0.029 | 0.029 | −0.005 … +0.059 |
| mAP50 (legacy) | +0.034 | +0.030 | 0.035 | −0.031 … +0.094 |

On ordinary detector output (`five_classes`, `eighty_classes`, `mixed_scales`, `crowded`, `low_conf_tail`), 8.4.198
is within 0.003 of COCO on mAP50-95. The larger gaps each have a cause from the list above:

- over 100 predictions per image (2): `max_dets_tie_cut` +0.045, `over_max_dets` +0.009;
- boxes outside COCO's area range (3): `outside_area_range` −0.027;
- exact duplicates tied on score (4): `exact_duplicates` −0.011;
- sub-pixel boxes (4): `tiny_boxes` −0.007;
- a perfect detector (1): `perfect` −0.005.

"Legacy" is the algorithm of earlier 8.x releases, still in the port for comparison. Matching used two `np.unique`
passes over the pairs above the threshold: each prediction kept its best-IoU truth, then each truth kept the
lowest-index (highest-confidence) prediction. The PR curve was extended straight from the last recall to `(1, 0)`,
which credits a class that tops out at recall `r` with precision `p` with about `p · (1 - r) / 2` of extra area. So
mAP50-95 numbers from those releases run about 0.03 above COCO's on the same predictions, and more when recall is
low (`empty_pred_images` +0.056).

COCO numbers (what papers report) are the pycocotools ones, which is why FOLO matches pycocotools.

## Tiny-object metrics and assignment diagnostics

Implementation: `crates/folo-vision/src/eval/tiny/mod.rs` (`TinyEvaluator`, `TinyEvalConfig`, `TinyEvalReport`,
`nwd_f64`) and `crates/folo-vision/src/eval/assign_diag/{mod.rs,accumulate.rs}` (`AssignDiagAccumulator`,
`AssignDiagConfig`, `AssignDiagReport`, `dfl_ceiling_iou`). Exposed for Omni models through
`folo omni diagnose` ([CLI.md](CLI.md#unified-vision-world-models-folo-omni)).

Standard IoU@0.50 mAP is unforgiving for 2–6 px targets where a 1–2 px shift drops IoU below `0.50` even
when localization is useful. `TinyEvaluator` pairs standard per-class AP@0.50 (identical to `Evaluator`'s
101-point COCO interpolation, capped by `max_dets_per_class`) with:

- **NWD-AP@0.50 and NWD-AP@0.50:0.95**: the same 10-threshold (`0.50:0.05:0.95`), 101-point COCO
  accumulation using Normalized Wasserstein Distance similarity
  `exp(-sqrt(Δcx² + Δcy² + 0.25·(Δw² + Δh²)) / C)` (`C = 12.8` by default).
- **1-to-1 center-distance matching** at `conf_thresh` (default `0.25`) within `center_radius_px`
  (default `8.0` px) over all surviving post-NMS detections with positive area: greedy score-descending
  matching to the nearest unmatched same-class GT, reporting `center_hits`, `center_fp`, `center_recall`,
  `center_precision`, `center_f1`, `mean_center_error_px`, `any_conf_center_hits` (recall over surviving
  post-NMS detections without the operating `conf_thresh` cutoff), `peak_pred_score`, and per-GT near-peak
  score quantiles (`DistSummary`: min, mean, p50, p90, p99, max).
- **Scale buckets on `sqrt(w · h)`**: `tiny` (`< 4 px`), `very_small` (`4–8 px`), `small` (`8–16 px`),
  and `normal` (`>= 16 px`), reporting IoU@0.50, NWD@0.50, and center recall per scale bucket so small-object
  progress and normal-object accuracy are tracked side by side.

`AssignDiagAccumulator` inspects raw head tensors (`box_raw`, `cls_raw`, optional `iou_raw`) with bit-exact
parity to `assign_batch` and reports:

- **Anchor and DFL geometry limits**: `gt_without_inside_anchor`, `nearest_anchor_dist_px`, and
  `dfl_ceiling_iou` (the maximum plain IoU representable under DFL's `[0, reg_max - 1]` simplex and
  piecewise `remove_dfl_margin` decode).
- **Assignment starvation and conflict stealing**: `gt_zero_candidates`, `gt_conflict_stolen` (GTs that had
  top-k candidates before conflict resolution but lost all anchors), `gt_stal_rescued`, `gt_starved`,
  `positives_per_gt`, `positives_by_stride`, and per-class `target_score_sum` (`tss`).
- **Supervision and pre-NMS scores**: positive-anchor distributions of replayed pixel-space `pos_plain_iou`
  (closely tracking `iou_quality_loss` on O2M positives; `iou_quality_loss` evaluates in grid units with a
  `1e-7` denominator epsilon and supervises the shared quality head on O2M positives), `pos_nwd`,
  `pos_tal_u`, `pos_soft_target`, `pos_p_cls`, `pos_p_iou`, and fused scores, plus global and GT-local
  pre-NMS `p_cls` vs fused score pass rates at `conf_thresh`.

## Per-image error diagnosis

Implementation: `crates/folo-vision/src/eval/mod.rs` (`ImageDiagnostics`, `diagnose_image`, `worst_images`) wired into
`Evaluator` via `EvalConfig`. Opt-in with zero overhead when off (`EvalConfig::with_diagnostics()` sets
`record_diagnostics: true`; thresholds default to `diag_conf = 0.25`, `diag_tp_iou = 0.50`, `diag_bg_iou = 0.10`).

- **Conservation-preserving error buckets:** for each evaluated image, `diagnose_image` filters finite predictions with
  `score >= diag_conf`, sorts in descending score order, matches each prediction greedily to the highest-IoU unmatched
  same-class ground truth at `IoU >= diag_tp_iou` (applying COCO area ignores when `coco_compatible` is set), and
  partitions every remaining false positive into exactly one mutually exclusive bucket:
  - `duplicate_errors`: overlaps an already-matched same-class ground truth at `IoU >= diag_tp_iou`.
  - `class_confusions`: overlaps a different-class ground truth (checked at `>= diag_tp_iou`, then `>= diag_bg_iou`
    after same-class localization).
  - `localization_errors`: overlaps a same-class ground truth with `diag_bg_iou <= IoU < diag_tp_iou`.
  - `background_fp`: overlaps no ground truth at `IoU >= diag_bg_iou`.
  Every record satisfies `num_truths == tp + fn_count`, `num_preds == tp + fp`, and
  `fp == localization_errors + class_confusions + duplicate_errors + background_fp`, along with per-image `f1`,
  `mean_tp_iou`, `precision()`, `recall()`, and `total_errors()` (`fp + fn_count`).
- **Worst-first ranking:** `worst_images(&diags, top_k)` (and `Evaluator::worst_images` / `EvalReport::worst_images`)
  returns up to `top_k` failing images (`total_errors() > 0`) ranked by descending `total_errors()`, ascending `f1`,
  descending `fn_count`, descending `fp`, ascending `mean_tp_iou`, and ascending `image_index`.

## Global and per-class F1 confidence threshold calibration

Implementation: `crates/folo-vision/src/eval/thresholds.rs` (`ThresholdCalibration`, `OperatingPoint`,
`ClassThreshold`, `validate_per_class_conf`), surfaced on validation outputs via `ValResult::thresholds()` and
`ValResult::per_class_conf()`.

- **Global operating point (`OperatingPoint`):** `ThresholdCalibration.global` records `{ best_conf, best_f1,
  precision, recall }` at IoU `0.50` on the evaluator's `0.001` confidence grid (maximising class-mean F1 across
  evaluated classes, choosing the highest `best_conf` on ties).
- **Per-class thresholds (`ClassThreshold`):** `ThresholdCalibration.per_class` lists one F1-optimal operating point
  `{ class, best_conf, best_f1, precision, recall, truths, preds }` in ascending class-index order for every class with
  `truths > 0`, together with `macro_f1` (the mean of each class's own `best_f1`).
- **Lookup and validation:** `ThresholdCalibration::per_class_map()` (and `ValResult::per_class_conf()`) builds a
  `BTreeMap<u32, f32>` ready for `NmsConfig::with_per_class_conf`, `threshold_for(class)` falls back to
  `global.best_conf` for uncalibrated classes, and `ThresholdCalibration::validate()` / `validate_per_class_conf(&map)`
  reject non-finite values, thresholds outside `0.0..=1.0`, or duplicate class entries.
