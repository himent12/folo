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
