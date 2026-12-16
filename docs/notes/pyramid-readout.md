# Learning from four views

FOLO-n can already [match objects across four square inputs](pyramid-views.md).
The matches contain two different clues. A small sign that appears only at
higher resolutions can be convincing. Two views that agree about the center of
a person can still disagree about the bottom edge. `--refine-pyramid` learns a
confidence correction for the group and an outward displacement for each side
of the box. It uses the four detections already in memory.

## Running the detector

```sh
folo predict --model "$MODEL" photo.jpg --pyramid-sizes 576,640,832,1152 \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --refine-pyramid --json
folo val --model "$MODEL" --data "$COCO" --device gpu:0 --batch 8 \
  --pyramid-sizes 576,640,832,1152 --fusion sebf --score dfl-rank --iou 0.78 \
  --max-det 1000 --refine-pyramid --coco --save-json refined.json --json
```

For the original four-view control, omit `--refine-pyramid` from these commands.
To save work, replace it with [selective inference](#selective-fourth-view)
to skip the fourth pass on some images or [choose a second view](#choosing-the-second-view)
to run exactly two passes per image. The second and fourth canvases are
mirrored. All four inputs together cost 6.74 times the pixels of a
single 640 square. The default stays single-view. Each of these options
requires `--pyramid-sizes` and keeps the decoder, side order and thresholds. Other
models and sizes use the same parameters, so check the operating point
on your own data. Use these scores to rank detections. For an estimate of the probability
that an object is present, calibrate the scores on your own data.

The Rust equivalents are `Predictor::predict_refined_pyramid`,
`Predictor::predict_batch_refined_pyramid` and
`folo_vision::val::validate_refined_pyramid_detector`. The optional work
runs on the CPU for all detector backends and uses no extra checkpoint
file. JSON reports `refine_pyramid: true` only when selected.

## Two corrections on one snapshot

Run per-view suppression, reciprocal matching and the two rounds of
[coordinate refinement](pyramid-views.md) as usual. Rank the resulting
proposals by their original fused score, breaking ties by the original
output index. Freeze the first 128 for this image. Corrections use only
this snapshot, so moving one box never changes another box's inputs.
A group is eligible if it came from the first 128 detections per view,
its fused score `p` is in (0.001, 1] and its area is positive and normal.
Outside the window its original score and coordinates pass through.

The first network has 50 inputs. The first 28 describe the group's
size, shape, position, per-view agreement and confidence, including
the covariance between score and log canvas side. The other 22 measure
competition from the snapshot's top 32 proposals, excluding the
receiver. For example, a neighbor scoring `q` contributes
`IoU × q/(p+q)` to the search for the strongest competitor. Same-class
and other-class competitors have separate statistics. A box hidden
inside another and a box containing another have different coverage
features. The network never receives a numeric class ID.

The second network has 31 inputs and shares its weights across all
four sides. For each view, express the displacements from the merged
box in fractions of its width or height, with positive values pointing
outward. For the left side, use the left displacement, the right
displacement and the sum of the two vertical ones. Rotate those roles
for each other side. Missing views supply zeros. For a dimension `D` in original pixels,
use `ln(D × geometric_mean(sides) / (112 × max(image_width, image_height)))`. For the exact order, see `Input::quality` and `Input::edge`
in `crates/folo-vision/src/tta/pyramid/readout/features.rs`.

Both readouts center and scale their inputs from the fitting set, using
a minimum standard deviation of 0.04. Clip at ±4, project to 16 SiLU
units, then project to a scalar. Call the confidence output `r` and a
side output `e`. The applied corrections are

```text
fade  = min(1, (p - 0.001) / 0.009)
shift = fade × clamp(7r/8 + 1, -1.25, 1.25)
p'    = p exp(shift) / (1 - p + p exp(shift))
delta = fade × clamp(e/20, -1/16, 1/16)
```

The odds calculation uses F64 and preserves an exact score of one.
The offset keeps the number of scores over 0.25 close to the control on
the development images. The cap and fade limit how far a marginal
detection can move. Multiply each delta by the appropriate box dimension
and move that edge outward. Clip to image bounds and keep the original
detection if the result collapses or the score is nonfinite. The normal
[thresholds and final cap](pyramid-views.md#one-vote-per-view) follow.
A lower prediction threshold can change which proposals supplied
evidence before the merge.

## Fitting without validation labels

We used the FOLO-n COCO v6 checkpoint from the
[weights release](https://github.com/himent12/folo/releases/tag/weights-v7),
SHA-256 `3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`.
The detector and [DFL-Rank](rank-decoder.md) stayed frozen.
From 118,287 COCO train2017 images, first exclude the development
set of 5,000 and DFL-Rank's 16,384 fitting images. Draw 20,480
distinct names from the sorted remainder using Python's
`random.Random(118301).sample`. Split in draw order into five lists of
4,096 and sort each list. Use the first four for training. Reserve
the last list for a one-time audit after choosing the model on the
development set. This split is independent of fitting the two new
readouts. The base detector was trained on train2017. Earlier FOLO
experiments have also reported results on val2017.

For each of ten IoU thresholds from 0.50 to 0.95, visit the merged
predictions in descending score order. Claim the best available
same-class non-crowd truth above or at the threshold. Discard a training
row if it misses at 0.50 and at least half its predicted area is covered
by a same-class crowd. Among 1,685,874 exported groups, 1,615,027
supply confidence targets. The 104,846 matches at 0.50 supply 419,384
signed side targets.

The score network learns four residual logits on the frozen score.
Binary cross-entropy trains the fraction of thresholds matched, the
0.50 and 0.75 match bits and the IoU of the 0.50 match (zero on a miss).
Only the first response is used at inference. The edge network minimizes
`sqrt(error² + 0.18²)` on targets scaled by 20. Both use AdamW with
seed 96283. Score training uses 10 epochs of 3,072 examples per batch.
Edge training uses 18 epochs of 768 sides per batch.

### Reproduce the coefficients

Use a fresh output directory, the COCO root containing `train2017/`
and `annotations/instances_train2017.json`, and the checkpoint above.
The reference fit used Python 3.12.10 and NumPy 2.5.5. The native exporter
runs GPU F32 using the one-to-many head, batch 16 for the first three
views and six for the last. It exports rows for the four fitting lists only.

```sh
python bench/fusion/train_pyramid.py select "$COCO" "$OUT"
export FOLO_PYRAMID_DIR="$OUT" FOLO_PYRAMID_DATA="$COCO" FOLO_PYRAMID_MODEL="$MODEL"
export FOLO_GPU_BACKEND=vulkan RAYON_NUM_THREADS=8
cargo test --release -p folo-vision --lib export_pyramid_training_rows -- --ignored --nocapture
python bench/fusion/train_pyramid.py fit "$OUT" "$OUT/weights.rs"
git diff --no-index --ignore-space-at-eol crates/folo-vision/src/tta/pyramid/readout/weights.rs "$OUT/weights.rs"
```

The selector verifies the SHA-256 of all five filename lists. To export
one shard per invocation set `FOLO_PYRAMID_SHARD` to 0, 1, 2 or 3.
The exporter refuses to replace a row file. Each row contains 67
little-endian F32 values, in the order written by `write_input` in
`readout/fit.rs`. Hardware, BLAS and compiler differences can affect
floating-point rounding and fitted coefficients.

On the reference machine we regenerated the four files from the JPEGs
and checked every byte against the fitting rows. The second fit reproduced
the Rust coefficients exactly. For a byte comparison, use UTF-8 with LF
line endings. SHA-256 digests of the raw row files and generated source
are given below.

| File | Rows | SHA-256 |
|---|---:|---|
| `rows-0.bin` | 417,554 | `d7ab803aadaad0b4560d0d3c78a2eaa501189b3f243d2663860aa1add93f2d2c` |
| `rows-1.bin` | 420,413 | `e621b239290f9e4d98c0154aabb8817de42031ba49433c61eec0a7331cd11c26` |
| `rows-2.bin` | 422,829 | `89b2f2bbcef5720b4cecfeead3f123aa2c013c75a4a3d65d5877058d3eee3cc4` |
| `rows-3.bin` | 425,078 | `743eae91f8fd21b838bc87c0d095bf984fa315ca0d0e92f56e6b7e97f2743b19` |
| `weights.rs` | — | `4a3ea8d3843b6ba8f7a41137ef6094190f08cc6f2477f2722b0b96de3f0fbe3e` |

## Controlled comparisons

The controls follow [Yang's study of test-time augmentation](https://arxiv.org/abs/2612.19701)
in separating changes to ranking from changes to geometry. Here the
detector is two-dimensional. Each row starts from the same cached
per-view detections and the same reciprocal matches. For an isolated
correction, restore the other quantity before sorting and applying the
1,000-box cap. We picked the shape and coefficients on development
images, required a gain of at least 0.12 AP points on both the development
and audit lists, and kept the validation labels out of the fit. The
locked prototype gained 0.305 and 0.253 points respectively. The
production implementation also clips moved edges to the image.

| Applied correction | Development AP | Audit AP | Validation AP | Validation AP75 |
|---|---:|---:|---:|---:|
| Neither | 0.49960 | 0.49739 | 0.43911 | 0.48262 |
| Edges only | 0.50040 | 0.49764 | 0.44015 | 0.48442 |
| Score only | 0.50193 | 0.49978 | 0.44045 | 0.48472 |
| Both | 0.50271 | 0.49998 | 0.44153 | 0.48651 |

On the audit images the main improvement came from rescoring. On
val2017 each correction helped on its own and the combination scored
highest. At a cutoff of 0.25 on the cached multi-label candidates,
the development counts changed from 47,089 to 47,145 and audit counts
from 38,489 to 38,479. These counts describe filtering the saved ranking.
Single-label prediction applies a separate per-view candidate threshold.

### Release CLI on all 5,000 COCO val2017 images

Use the commands above on the RTX 4080 SUPER, Vulkan, batch eight.
The first row is the ordinary single-view decoder from the
[previous comparison](pyramid-views.md#full-detector-on-coco).
The remaining rows use the same four views. Table entries are fractions.

| Setting | AP | AP50 | AP75 | Small | Medium | Large | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640, ordinary F32 | 0.38263 | 0.54125 | 0.41188 | 0.18616 | 0.41283 | 0.55508 | 0.59552 |
| Four views, F32 | 0.43911 | 0.60497 | 0.48262 | 0.26837 | 0.46768 | 0.58529 | 0.69726 |
| Refined, F32 | 0.44153 | 0.60616 | 0.48651 | 0.27082 | 0.47158 | 0.58764 | 0.69806 |
| Refined, F16 | 0.44154 | 0.60606 | 0.48646 | 0.27099 | 0.47148 | 0.58789 | 0.69812 |

Both F32 runs wrote 3,721,602 detections. Scoring the refined JSON with
`pycocotools` 2.0.11 matched AP, AP50 and AP75 to within 10⁻¹⁵. The F32 correction improved AP on 65 of 80 categories
relative to the unrefined four views. The largest observed gain was
carrot (+1.45 points). Hair drier lost 0.69 points on just 11 instances.
The validation summary's best F1 threshold shifted from 0.413 to 0.459.

For paired uncertainty estimates, resample 5,000 images with replacement
1,000 times using the same counts for both F32 settings. Recompute
all-area AP from their per-image matches with multiplicity. The 2.5th
and 97.5th percentiles describe image sampling variation at fixed
weights and choices. They exclude uncertainty from model selection,
other training runs and changes of domain.

| Refined minus four views | Gain in points | 95% interval | Nonpositive draws |
|---|---:|---:|---:|
| AP | +0.241 | +0.154 to +0.334 | 0 |
| AP50 | +0.119 | −0.012 to +0.225 | 38 |
| AP75 | +0.388 | +0.265 to +0.530 | 0 |

### Other datasets

We also ran the [eleven previous fine-tuned checkpoints](rank-decoder.md#transfer-to-other-weights)
with identical four-view settings, GPU F32 and batch eight. Each entry
averages COCO AP over the available seeds on that split.

| Dataset | Images | Four views | Refined | Seeds improved |
|---|---:|---:|---:|---:|
| BCCD test | 72 | 0.64827 | 0.64737 | 1 of 3 |
| Brain Tumor val | 223 | 0.39374 | 0.39900 | 2 of 2 |
| Medical Pills val | 23 | 0.79912 | 0.78977 | 0 of 3 |
| Signature val | 35 | 0.98523 | 0.98250 | 1 of 3 |

The mean fell on three of these four datasets. This is why the correction
is optional. The sets are too small to infer broad transfer, and these
benchmarks do not establish clinical performance.

### Single-image latency

We timed both paths in the same release executable with [the previous
protocol](pyramid-views.md#single-image-latency). Each run used the same
384 COCO images across six alternating pairs of processes, eight warm-up
images per process, a 0.25 cutoff and eight CPU workers on an i7-14700KF.
GPU runs used the RTX 4080 SUPER on Vulkan. The table shows the median
of the six block medians in milliseconds per image. Total time includes
JPEG decoding. Postprocessing includes all four decoders and the merge.

| Device | Four views | Refined | Four views post | Refined post |
|---|---:|---:|---:|---:|
| CPU F32 | 58.59 | 58.61 | 0.165 | 0.188 |
| GPU F32 | 9.95 | 9.83 | 0.139 | 0.160 |
| GPU F16 | 9.50 | 9.54 | 0.120 | 0.140 |

Refinement runs after the last detector pass. The change in
postprocessing time was below 0.03 ms in each comparison. Small changes in
total time can go in either direction as decoding and inference vary.
A separate CPU run with workspace tests active on the efficiency cores
measured 67.56 and 67.75 ms per image, respectively.

## Selective fourth view

For FOLO-n images with a mix of small objects and large subjects, the
first two predictions can help decide whether to pay for the largest
view. The first three passes always run. A scene with small proposals or
no confident result gets the fourth too. This option includes the learned
score and edge corrections above. Use `--refine-pyramid` alone with the
same sizes to run the full control.

```sh
folo predict --model folo-n-coco-v6.folo photo.jpg \
  --pyramid-sizes 576,640,832,1152 --adaptive-pyramid \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --json
folo val --model folo-n-coco-v6.folo --data coco --batch 8 \
  --pyramid-sizes 576,640,832,1152 --adaptive-pyramid \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 \
  --coco --save-json selective.json --json
```

Keep the fourth size strictly larger than the first three. The second
and fourth views are mirrored. Decisions use the top 128 detections
in each of the **first two** views after per-view suppression and
rescoring, mapped to original image pixels. Ignore boxes with zero area
after clipping away padding. With image long side `L`,
box area `A` and score `p`, compute

```text
r = 20 sqrt(A) / L
S = sum over both views, p > 0.10, of sqrt(p) / (1 + r³)
run view 4 if S > 1.25 or no score reaches 0.25
```

At a 640-pixel long side, a 32 × 32 box contributes half of its maximum
weight. The same object can contribute twice. This rewards repeated
small-object evidence without matching boxes across views. An empty scene or a
non-finite sum keeps the fourth pass. Changing the per-view decoder,
thresholds or sizes can change the decisions.

When stopping at three, the missing scale has zero weight in the consensus
denominator. An observed scale with no matching detection still counts
against agreement. The learned correction keeps its four original scale
coordinates, with the fourth observation absent. Both routes use the
same fitted weights. They were trained on complete groups, so the
three-view case is a change in the inputs seen by those networks.

Prediction runs the final view only on selected images and restores
input order. Validation can overlap the decision with the third pass.
It still loads and prepares the fourth batch on the host, then selects
just the rows to upload and send through the detector. The JSON summary reports
`adaptive_pyramid` and `refine_pyramid` as true plus `fourth_view_images`
as a count. For per-image decisions in Rust see
[the predictor and validation APIs](../VISION.md#four-image-views).

### Choosing the rule

On the 5,000-image training development subset, we compared size
thresholds, score powers and using one, two or three preliminary views.
We chose a simple rule near a 50% fourth-pass rate. Replaying saved
proposals gave 48.95 AP for always stopping at three, 50.25 for the rule
(2,517 fourth passes) and 50.27 for the full four. We froze the rule
before measuring it on the 4,096-image audit list above or val2017.
Both sets had already been used to evaluate the full readout. The audit
images are separate from the readout fit and come from the detector's
training set.

### Accuracy and cost

Matched release CLI runs used the COCO v6 weights above on an RTX 4080
SUPER at batch eight. AP, AP50 and AP75 are the COCO metrics on a
0–100 scale. Each row compares the full refined detector with the
selective version of that same detector.

| Images | Storage | Fourth passes | AP full → selective | AP50 | AP75 |
| --- | --- | ---: | ---: | ---: | ---: |
| Training audit | F32 | 2,041 / 4,096 | 49.998 → 49.905 | 67.191 → 67.115 | 55.015 → 55.020 |
| val2017 | F32 | 2,497 / 5,000 | 44.153 → 43.949 | 60.616 → 60.420 | 48.651 → 48.352 |
| val2017 | F16 | 2,498 / 5,000 | 44.154 → 43.944 | 60.606 → 60.403 | 48.646 → 48.348 |

F32 validation used 24.06% fewer detector input pixels, averaging
5.12 times the pixel count of one 640 square. Small, medium and large
AP went from 27.082, 47.158 and 58.764 to 26.865, 46.985 and 58.805.
With the same 1,000 paired image resamples as above, selective minus
full AP was −0.204 points with a 95% interval of [−0.268, −0.145].
The loss in accuracy is measurable. F32 batch one made the same count
of fourth passes and differed from batch eight by under 0.00001 AP
points. Precision and batch size can change detections near a threshold.

For timing, use the prediction command above at its default confidence
of 0.25. Sort val2017 JPEGs by file name. Start each process with the
first eight as warm-up, then use consecutive, disjoint blocks of 64
images starting at index eight. Alternate the order of full and selective
in six pairs. The table gives medians of the six per-process means and
90th percentiles of the reported per-image total in milliseconds.
Both runs in each pair used the same binary and images, eight Rayon
workers and one logical thread per performance core on an i7-14700KF.

| Device | Mean full | Mean selective | Ratio | p90 full | p90 selective |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU F32 | 62.01 | 48.08 | 1.29× | 65.29 | 64.89 |
| RTX 4080 SUPER F32 | 8.74 | 7.50 | 1.17× | 9.55 | 9.28 |
| RTX 4080 SUPER F16 | 9.03 | 8.18 | 1.10× | 10.60 | 10.26 |

Selective inference lowered the mean in all 18 comparisons. A second
run after excluding empty boxes in the padding also lowered the mean
in all 18 pairs. The ratios were 1.30× on CPU and 1.16× and 1.17× on
GPU F32 and F16. The repeated COCO F32 batch-eight predictions matched
the first run byte for byte, and all three validation rows above were
unchanged. Both timing runs used a shared workstation.

The slow tail changed little because hard images still run every view.
Use the full path for the best measured COCO AP. For latency-sensitive use,
measure your fraction of fourth passes and the tail at your own
confidence cutoffs. Other checkpoints and domains can change both.

## Choosing the second view

`--adaptive-pair` runs the detector twice per image. The first view uses a
small canvas. Its detections determine where the second pass can spend
pixels. A large, confident detection can use the smallest of three extra
views. Many small boxes justify a larger canvas. An empty or low-confidence
first pass gets another chance at the largest size.

```sh
folo predict --model folo-n-coco-v6.folo frame.jpg \
  --pyramid-sizes 576,640,832,1152 --adaptive-pair \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 --json

folo val --model folo-n-coco-v6.folo --data COCO_ROOT \
  --pyramid-sizes 576,640,832,1152 --adaptive-pair \
  --fusion sebf --score dfl-rank --iou 0.78 --max-det 1000 \
  --device gpu:0 --batch 8 --coco --json
```

Supply four strictly increasing sides A, B, C and D. Always evaluate A.
Compute the [small-object sum](#selective-fourth-view) using only A's
first 128 detections in original image coordinates. Only positive-area
boxes with score above 0.10 count. Use the first matching row.

| Condition | Second pass | Example |
| --- | --- | --- |
| No eligible score reaches 0.25, or the sum is non-finite | D, mirrored | 1,152 px |
| Sum above 2 | D, mirrored | 1,152 px |
| Sum above 0.25 | C, original | 832 px |
| Otherwise | B, mirrored | 640 px |

A mirrored view flips the whole letterbox, including any asymmetric
padding. Only the two evaluated scales contribute to the denominator
when measuring agreement. A missing match on an evaluated scale still
counts against agreement. The two views keep their original positions
in the four-view feature vector. The same learned score and edge
corrections run with two absent views. No weights were refitted. The
network saw all four views during fitting, which makes testing on other
weights or datasets especially important.

The [paired per-view thresholds](pyramid-views.md) apply. Changing the
confidence threshold can alter the candidates, the chosen view and the
final detections. `predict` reports `second_imgsz` per image. The JSON
summary for both commands includes `adaptive_pair` and `refine_pyramid`
set to true, plus `second_view_images` in B, C, D order. These counts
sum to the number of successful images. This mode conflicts with
`--adaptive-pyramid` and includes the refinement step.

The [batch APIs](../VISION.md#four-image-views) group images by the
selected side for inference and restore input order. Prediction resizes
only the two selected views. Validation prepares four candidate input
batches on the host. After A returns, it compacts the pixels of B, C
and D in source order before GPU upload. An unused scale sends no pixels.
For example, selecting two of eight 1,152 px images reduces that view's
RGB byte input from 30.375 to 7.594 MiB and its F32 input tensor from
121.5 to 30.375 MiB. These figures cover the inputs, excluding activations
and any padding or allocator overhead.

Validation waits for the decision and can split a large batch into three
smaller ones. Pixel savings measure input to the model, excluding
decoding, resizing, transfers and scheduling.

### How the two-pass rule was selected

We compared thresholds on saved detections from the same 5,000-image
train2017 development list used above. Replaying the rule gave 49.27 AP
at 1.095 million input pixels per image. Always choosing C gave 48.40 AP
at 1.024 million pixels, and always choosing D gave 48.83 AP at 1.659
million pixels. All three used the same four-slot readout. We fixed the
thresholds before replaying the rule on the 4,096-image training audit
and val2017. Both sets have been used to measure earlier decoders.

### Does the choice of scale help?

For a control with exactly the same pixel budget, keep the counts for
B, C and D but randomly assign the slots to images. Replay the same
cached proposals with the same matching and readout. On each split,
start with the sorted list of slot indices, B first. Use 16 independent
NumPy `Generator(PCG64(seed)).permutation` draws with seeds 2,316,000
to 2,316,015. The range is the minimum and maximum across draws.

| Split | Images | Random AP, mean | Random AP, range | Chosen AP |
| --- | ---: | ---: | ---: | ---: |
| Development | 5,000 | 47.882 | 47.637–48.188 | 49.268 |
| Training audit | 4,096 | 47.659 | 47.494–47.767 | 49.066 |
| val2017 | 5,000 | 41.652 | 41.496–41.855 | 42.999 |

Small-object AP on val2017 increased from 23.36 on average with random
allocation to 25.98 with the rule. This control isolates which image
receives which second view. The live comparison below changes more than
one thing, including the first scale and the decoder.

### Two passes on the released checkpoint

Compare the [fixed pair](paired-views.md) at 640 and 960 pixels with
the adaptive pair above. Replace
`--pyramid-sizes 576,640,832,1152 --adaptive-pair` with `--imgsz 640 --paired-imgsz 960` for the control.
Both use SEBF and DFL-Rank. The adaptive pair also uses the learned
correction. All rows use FOLO-n COCO v6 on an RTX 4080 SUPER with
batch eight and the 0.001 validation cutoff.

| Images | Storage | Second passes B / C / D | AP fixed → adaptive | AP50 | AP75 |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | F32 | 1,867 / 1,742 / 1,391 | 48.788 → 49.268 | 65.903 → 66.515 | 53.579 → 54.106 |
| Training audit | F32 | 1,525 / 1,420 / 1,151 | 48.566 → 49.066 | 65.939 → 66.541 | 53.602 → 54.114 |
| val2017 | F32 | 1,836 / 1,694 / 1,470 | 42.694 → 42.999 | 59.331 → 59.720 | 46.839 → 46.993 |
| val2017 | F16 | 1,843 / 1,685 / 1,472 | 42.693 → 42.984 | 59.331 → 59.706 | 46.853 → 46.975 |

F32 val2017 used 1,106,875 input pixels per image on average,
16.85% below 1,331,200 for the fixed pair. The largest route uses
1,658,880 pixels, 24.6% more than the fixed pair. Small, medium and
large AP changed from 25.35 / 45.85 / 57.43 to 25.98 / 45.74 / 58.16.
AP rose for 51 of 80 classes and fell for 29. The largest observed drop
was 4.04 points for snowboard. At batch one all three route counts
matched and overall AP changed by less than 0.0001 point.

The official Python COCO evaluator agreed with the Rust AP, AP50 and
AP75 to within 3 × 10⁻¹⁶ on the 2,854,834 exported detections. The
same paired image bootstrap as above, with 1,000 replicates, gave
a change of +0.305 AP points with a 95% interval of +0.060 to +0.533.
For AP75, the interval was −0.390 to +0.657, so this test does not
establish an improvement at the stricter overlap. These intervals
describe variation over images for this checkpoint and split.

### How latency changes

Use the same weights and flags with `predict`, one JPEG per inference
and the default 0.25 threshold. Alternate the fixed and adaptive pair
in six matched rounds. Each process warms up on the first eight
val2017 filenames in sorted order and times the next disjoint block
of 64, for 384 timed images per mode. The table shows the medians
of the six per-run means and 90th percentiles of CLI total time.
The CPU was an i7-14700KF with eight Rayon workers pinned to eight
performance cores. The GPU used Vulkan. A separate build was running on
the efficiency cores. GPU times include preprocessing and postprocessing.

| Device | Fixed mean ms | Adaptive mean ms | Faster rounds | Speedup |
| --- | ---: | ---: | ---: | ---: |
| CPU F32 | 41.109 | 33.790 | 6/6 | 1.22× |
| GPU F32 | 5.697 | 5.554 | 6/6 | 1.03× |
| GPU F16 | 5.633 | 5.495 | 5/6 | 1.03× |

| Device | Fixed p90 ms | Adaptive p90 ms | Lower p90 | Ratio |
| --- | ---: | ---: | ---: | ---: |
| CPU F32 | 43.388 | 49.915 | 0/6 | 0.87× |
| GPU F32 | 6.507 | 6.482 | 2/6 | 1.00× |
| GPU F16 | 6.377 | 6.642 | 1/6 | 0.96× |

CPU prediction selected B, C and D on 148, 145 and 91 timed images,
with mean times of 25.77, 33.07, and 48.77 ms. The selected scenes
differ in content as well as scale. The CPU mean improved in every
round, but the 90th percentile increased in every round. GPU mean
differences were small. Use representative inputs and measure the
tail when deciding which sizes to supply.

### A smaller maximum canvas

After seeing the slower tail, we changed only D to 960 px. This is a
follow-up measurement on the same data. The first pass and the choice
counts stayed fixed. F32 AP reached 48.949 on development and 48.725 on
the training audit, above the corresponding fixed pair on both.
On val2017 it reached **42.567**, a difference of −0.127 points from the
fixed pair with a 95% paired interval of −0.328 to +0.043. This setting
averaged 987,657 input pixels on val2017. Even the largest path now
uses 1,253,376 pixels, below the fixed pair's 1,331,200.

Separate alternating runs followed the same timing protocol. On the CPU
the mean fell from 39.10 to 30.37 ms, and p90 from 41.23 to 37.56 ms.
Both fell in all six rounds. On the GPU the F32 mean fell from 5.62 to
5.38 ms and p90 was nearly unchanged at 6.40 versus 6.38 ms. A smaller
maximum canvas can help the CPU tail at a cost in overall accuracy.
