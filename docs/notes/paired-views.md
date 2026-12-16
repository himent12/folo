# Paired views for FOLO-n images

A second view can resolve a pedestrian that fills only a few cells on the
first feature map. The same zoom can make it harder to localize a truck that
already spans the frame. FOLO uses two resolutions and lets the estimated
width and height determine which view contributes more to each coordinate.

This is an optional accuracy setting. It runs the same weights twice. The
ordinary single-pass path is unchanged. The CLI examples below use the
[frozen feedback readout](rank-decoder.md), but the pairing rule itself
does not require new weights, DFL metadata or a particular class list.

## Running the pair

```sh
folo predict --model "$MODEL" photo.jpg --imgsz 640 --paired-imgsz 960 \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --json
folo val --model "$MODEL" --data "$COCO" --device gpu:0 --batch 8 \
  --imgsz 640 --paired-imgsz 960 --fusion sebf --score dfl-rank \
  --iou 0.78 --max-det 1000 --coco --save-json paired.json --json
```

Both sides must be multiples of 32 in 32..=8192. Equal sizes give an
ordinary and a mirrored view at one scale. A smaller second size reverses
the scale preference. The option uses square letterboxes even for a single
landscape image. It is mutually exclusive with tiled prediction and
`--tta`, including all options specific to either mode. Its two square passes can cost substantially more than ordinary
rectangular prediction. Lower the batch size if the larger view exceeds
the device memory budget.

In Rust use `Predictor::predict_paired`, `Predictor::predict_batch_paired`
and `folo_vision::val::validate_paired_detector`. Pass the second side in
pixels. Validation reads the dataset twice in the same order and requires
a stable dataset. The loaders split the `--workers` budget. The mirrored
view gets the extra worker when the count is odd. Each loader prefetches
separately, and a loader with zero workers decodes on its consumer thread.
The postprocessor pairs by batch position and checks
the dataset indices and original sizes. It retains only one batch of
first-view detections while waiting for the other view. Metrics, samples,
diagnostics, saved boxes and threshold estimation use the merged detections.

## Reciprocal matching

1. Letterbox to squares of sides `A` and `B`. Flip the second input tensor
   horizontally, including padding. Decode each view with the specified
   head and its own NMS, fusion and scoring. Invert each reflected box
   with `x1' = B − x2`, `x2' = B − x1` **before** removing the padding. An
   odd number of padding pixels makes the order significant.
2. Clip both sets of boxes to the original image and consider the first
   128 in each score-sorted list. For each candidate, find the same-class
   partner maximizing `IoU⁴ sqrt(partner_score)`, requiring IoU ≥ 0.375
   and positive affinity. Prefer the earlier partner on a tie.
3. A pair forms only when both endpoints choose each other. This makes the
   matching one-to-one without assigning a low-quality partner to every
   box. Unmatched candidates, including those below the matching window,
   contribute as singles. There is no second round of suppression.

Matching uses class bit masks and at most 16,384 IoU comparisons per image.
This bound applies after the two per-view decoders. Both reserve at least
128 slots regardless of the final detection limit. For prediction each
view collects evidence down to the lesser of its requested threshold and
0.10. The merged score is tested against the original class threshold,
including the inclusive boundary of a calibrated threshold file. Multi-label
validation uses its ordinary low candidate floor and retains the complete
calibrated ranking. Sort the combined list by score, keeping the original
order for ties, then apply the final `max_det`. This score distribution is
different from either single view. Use the same settings for calibration
and deployment.

## Geometry and confidence

Let `L` be the longer side of the original image. The pivot `P` is the
original length that occupies 112 pixels on a canvas of side `sqrt(A B)`.
For an object length `u` in original pixels define

```text
P = 112 L / sqrt(A B)
r = clamp(6 (B − A) / (A + B), −1, 1)
z(u) = r (P − u) / (P + u)
```

Positive values favor the reflected view. Equal resolutions or a length
equal to the pivot give zero. Interchanging the views reverses the sign.
The preference saturates at a 1.4× resolution ratio.

For matched scores `s` and `t`, take the mean of their two box widths
as `u` and set `b = clamp(1.5 z(u), −15/16, 15/16)`. Both horizontal
corners receive the same convex weight

```text
w = t (1 + b) / (s (1 − b) + t (1 + b))
x = x_A + w (x_B − x_A)
```

Repeat independently using mean height for the vertical corners. A narrow,
tall object can borrow its width from the higher resolution and its height
from the lower one. Using the same weight for both ends preserves their order.

For the score, use the mean of the two square roots of box area as `u`.
Start with `h = 1 − sqrt((1 − s)(1 − t))`, the complement of geometric
mean rejection. Compute it as `(s + t − s t) / (1 + sqrt((1 − s)(1 − t)))`
to preserve small probabilities. Interpolate from `h` toward the favored
view's score by `|z(u)|`. The score stays between `s` and `t`. A detection
seen only once receives `s (1 − z)/2` for the first view or `t (1 + z)/2`
for the mirrored view, using its own square root of area.

## Experiments

The sizes, matching window, pivot, interpolation and scoring rules were
chosen on the same 5,000 training images used for
[DFL-Rank development](rank-decoder.md). The pair was frozen before
running on COCO val2017. The checkpoint, calibration split and GPU are
identified there. These are measurements for one detector.

| First view | Mirrored view | Development AP |
|---:|---:|---:|
| 640 | none | 0.45826 |
| 640 | 640 | 0.46895 |
| 640 | 768 | 0.47932 |
| 640 | 896 | 0.48622 |
| 640 | 960 | 0.48788 |
| 640 | 1024 | 0.48738 |
| 640 | 1152 | 0.48625 |
| 640 | 1280 | 0.48433 |
| 640 | 1536 | 0.47675 |

The last two rows extend the sweep after the initial selection. All
design parameters are unchanged.

### Where the gain comes from

Replaying fixed detections from the two views on all 5,000 validation
images separates resolution from the merge. The NMS rows pool detections
and perform ordinary same-class greedy suppression in original pixels.
The neutral pair sets `r = 0`. The geometry and score rows enable only the
named part of the scale preference. All rows use the same per-view
DFL-Rank settings and up to 1,000 detections.

| Replay | AP | AP50 | AP75 |
|---|---:|---:|---:|
| First view alone | 0.39383 | 0.55688 | 0.42490 |
| Mirrored view alone | 0.38837 | 0.57276 | 0.41725 |
| Pooled NMS at 0.78 | 0.40812 | 0.56830 | 0.44641 |
| Pooled NMS at 0.60 | 0.41050 | 0.58743 | 0.43804 |
| Neutral pair | 0.41555 | 0.58729 | 0.46131 |
| Scale preference for scores | 0.41891 | 0.59320 | 0.46467 |
| Scale preference for coordinates | 0.42300 | 0.58740 | 0.46477 |
| Full pair | 0.42694 | 0.59331 | 0.46839 |

In 400 [paired resamples](loop-decoder.md) of the validation images, using
the same seed and draw order, the central 95% of gains was +3.04 to +3.60
AP points over the first view and +1.48 to +1.79 over pooled NMS at 0.60.
These intervals reflect image resampling at fixed weights and settings.

### Validation through the CLI

All rows below use the release CLI, the FOLO-n COCO v6 weights and
DFL-Rank with SEBF at IoU 0.78. Each row covers all 5,000 COCO val2017
images in F32 on an RTX 4080 SUPER. A second number is the size of the
mirrored view. The **640 + 960** row uses the pair chosen in development.
The other sizes show sensitivity to resolution. Treat comparisons among
these additional settings as exploratory.

| Input | AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| 640 | 0.39383 | 0.55688 | 0.42490 | 0.19826 | 0.42279 | 0.56605 |
| 960 | 0.38818 | 0.57329 | 0.41570 | 0.26205 | 0.44326 | 0.48197 |
| 1152 | 0.36185 | 0.55547 | 0.37918 | 0.26415 | 0.43675 | 0.40185 |
| 640 + 640 | 0.40506 | 0.56675 | 0.44068 | 0.21078 | 0.43826 | 0.57483 |
| 512 + 768 | 0.41456 | 0.57875 | 0.45265 | 0.22264 | 0.44649 | 0.58867 |
| 640 + 768 | 0.41479 | 0.57865 | 0.45369 | 0.22746 | 0.44948 | 0.57568 |
| 640 + 896 | 0.42284 | 0.58885 | 0.46259 | 0.24694 | 0.45350 | 0.57218 |
| 640 + 960 | 0.42694 | 0.59331 | 0.46839 | 0.25350 | 0.45853 | 0.57426 |
| 640 + 1152 | 0.43168 | 0.59859 | 0.47412 | 0.26951 | 0.46062 | 0.56724 |
| 640 + 1280 | 0.43294 | 0.59948 | 0.47602 | 0.27383 | 0.46040 | 0.56412 |
| 640 + 1536 | 0.42608 | 0.59087 | 0.46846 | 0.27570 | 0.44872 | 0.55845 |

At nearly equal input area, one 1152 square processes 1,327,104 pixels and
the 640 + 960 pair processes 1,331,200. Increasing the single resolution
improves small-object AP here but costs substantially more large-object AP
than the pair. A mirrored 640 at the same scale also helps. On validation the
highest AP here came from 640 + 1280, followed by 640 + 1152. Both scored
below 640 + 960 on the development split. The largest pair gave the best
small-object AP and weaker overall AP. Batch size was 16 for 640 alone,
4 for the two largest pairs, and 8 otherwise.

For the 640 + 960 pair, the reference pycocotools 2.0.11 evaluator read
the 2,995,841 detections from `--save-json`. With area `all` and the first
100 detections per class and image, AP, AP50 and AP75 matched the CLI to
within 1e-12. The same check on all 3,327,849 detections at 640 + 1280
also matched within 1e-12. For 640 + 960, recall at 1, 10 and 100
detections rose from 0.32541,
0.55615 and 0.62890 to 0.34179, 0.59167 and 0.67818. A separate `--half`
run at 640 + 960 yielded AP 0.42693, AP50 0.59331 and AP75 0.46853.

### Transfer

Use the [same eleven fine-tuned checkpoints and splits](rank-decoder.md#transfer-to-other-weights)
without fitting any additional parameters. Values are mean COCO AP across
the available seeds with DFL-Rank in F32. Single-view evaluation used
batch 16 and paired evaluation used batch 8.

| Dataset and split | Images | 640 | 640 + 640 | 640 + 960 |
|---|---:|---:|---:|---:|
| BCCD test | 72 | 0.63659 | 0.64121 | 0.64316 |
| Brain Tumor val | 223 | 0.40036 | 0.40331 | 0.39192 |
| Medical Pills val | 23 | 0.80921 | 0.81023 | 0.80902 |
| Signature val | 35 | 0.98573 | 0.98982 | 0.98565 |

Equal-size views improved the mean on these four small datasets. Increasing
the second resolution helped BCCD further and gave up the improvement on
the other three. These are small samples with two or three seeds each.
They do not establish clinical performance. Measure on a representative
split before choosing the extra view.

### Prediction cost

These timings predate [shared GPU uploads](pyramid-views.md#shared-gpu-upload).
The current predictor can sample the second view in reverse directly from
the same uploaded pixels, including the asymmetric padding case.

The release CLI processed the first 256 COCO val2017 filenames in
lexicographic order at confidence 0.25, with the same fusion, score and
detection cap as above. Each device ran all rows in table order, then
in reverse order. Drop the first eight timings per process. Times below
are means in milliseconds over the remaining 496 predictions per setting,
including JPEG decoding. CPU used eight Rayon workers on an i7-14700KF.
GPU used an RTX 4080 SUPER. Both ran F32. The single-view CLI can use a
rectangular canvas. Both views of a pair are square.

| Input | CPU total | GPU total | CPU postprocessing | GPU postprocessing |
|---|---:|---:|---:|---:|
| 640 | 13.47 | 3.98 | 0.046 | 0.045 |
| 640 + 640 | 30.48 | 6.17 | 0.098 | 0.087 |
| 512 + 768 | 31.58 | 6.17 | 0.099 | 0.091 |
| 640 + 960 | 43.89 | 6.82 | 0.111 | 0.104 |
| 640 + 1280 | 63.70 | 7.69 | 0.112 | 0.100 |

Most of the added latency is in the second forward pass and the square
canvases. Postprocessing here includes both decoders and the reciprocal
match. Its cost can be higher on crowded scenes and at lower thresholds.

### Context

[Weighted boxes fusion](https://arxiv.org/abs/1910.13302) uses confidence
to combine proposals. [Daoud et al.](https://arxiv.org/abs/2612.15425)
study local interaction strategies for box fusion. A
[controlled study of resolution and tiling](https://arxiv.org/abs/2611.12657)
motivates isolating the effect of a larger input. FOLO's reciprocal rule,
two-axis scale preference and paired score above are its own design.
