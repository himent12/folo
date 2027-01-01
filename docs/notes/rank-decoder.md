# DFL-Rank for the FOLO-n image detector

A good classification score can sit on a poorly localized box. A second label at
the same location can also explain the pixels. `--score dfl-rank` uses a small
learned function to account for both after [four feedback rounds](loop-decoder.md).
It changes only scores and their order. It can change which boxes pass a
confidence cutoff. It adds no backbone pass and needs no extra weight file.

## What a detection reads

Compute DFL-Loop once. Freeze its probabilities and the final boxes after any
fusion. Keep the 24 highest probabilities above 0.002 among finite, positive-area
boxes, breaking ties by retained order. Every detection reads that same list and
skips itself. The cost of this extra neighborhood is at most 24 visits per
retained box. The earlier feedback graph still has a quadratic worst case.

The readout uses 25 inputs. No input is a class ID or an image coordinate.

| Positions (zero-based) | Evidence |
|---|---|
| 0–3 | Raw probability, loop probability, loop logit, change from the exclusive cluster prior |
| 4–7 | Log power-weighted support, mean DFL entropy, cross-stride mass fraction, winning anchor entropy |
| 8–9 | Log box size relative to stride, log stride relative to 16 |
| 10–14 | Mean overlap loss to the fused box, signed stride change in octaves, two log moment ratios of support, winner-to-fused overlap loss |
| 15–17 | Same-class shape agreement, strongest overlap vote, strongest confidence-weighted overlap vote |
| 18–19 | Log one plus other-label competition and confidence mass |
| 20–22 | Distance-weighted shape agreement, log one plus same-label mass and competition |
| 23–24 | Strongest other-label and same-label rival |

Cluster features use the original exclusive NMS owners and the same 0.75
membership test as DFL-Loop. Let `p` be the receiver probability, `q` the
sender probability, `d` the final box IoU and `u = q/(p+q)`. An overlapping
sender contributes `q d²` to mass and `u d⁴` to competition. Another class
contributes only when `d > 0.2`. A separate same-class instance contributes
`q sqrt(r_w r_h max(0,1−2d))` to shape support, with each `r` the shorter
side divided by the longer one along that axis. A local variant decays with
squared center distance relative to the sum of the two areas.

Missing entropy or stride data leaves the loop scores intact. The readout skips
invalid clusters and probabilities at or below 0.002. Between 0.002 and 0.01,
the correction turns on linearly. Inputs are centered, scaled and clipped to
[−3, 3]. The learned correction is clipped to ±1.5 before the fade and added
to the unclipped loop logit before rounding the output probability to F32.
The logit features for raw and loop scores use inputs clipped to
[1e−8, 0.999999]. A loop score equal to one stays unchanged. Assess this
ranking score's operating threshold on your own data before deploying it.

## Learning and folding the readout

The training data comes from 16,384 images from COCO train2017, sampled with
seed 2316 after excluding the 5,000 development images sampled with seed 0.
The base detector was already trained on COCO. This is a post-hoc fit on
training predictions. The development split is separate from the fit for this
readout. The score design, coefficients and offset were fixed before evaluating
COCO val2017.

For each image, run class-aware NMS, SEBF and DFL-Loop. In descending loop
score order match predictions to unused same-class ground truth independently
at IoUs 0.50, 0.55, …, 0.95. Each ground-truth instance carries ten occupancy
bits. For a candidate, walk its possible matches in descending IoU, taking
only available bits. A crowd region covering at least half the prediction
excludes a detection from training if it fails to match at IoU 0.50, even
if a higher threshold yields a match. Retain scores ≥0.01. Combining
multi-label candidates above 0.001 with single-label candidates above 0.10
produced 1,176,587 and 238,150 rows respectively.

Train one 32-unit SiLU layer and three outputs, each a residual on the loop
logit. The targets are the match at 0.50, the match at 0.75 and the fraction
of matched thresholds. Optimize binary cross-entropy on these targets with
Adam, 7,200 batches of 2,048 rows sampled with replacement. The seed,
normalization, regularization and learning-rate change are in the trainer.

At inference, combine the three output rows with weights 1/8, 1/8 and 3/4.
For preactivation `t` the identity

```text
SiLU(t) = t/2 + (t/2) tanh(t/2)
|SiLU(t) − t/2| ≤ t²/4
```

follows from `|tanh u| ≤ |u|`. For normalized input `x` augmented by 1,
the absolute logit error of replacing unit `j` by its linear part is at most
`|b_j| ‖a_j‖² ‖x‖² / 4`, where `a_j` includes the unit bias and `b_j` is
its combined output weight. Keep the 12 largest coefficients of this bound.
Fold the other 20 linear terms into one 25-element row and bias. Only 12
sigmoids remain in the hidden layer. The bound ranks units and does not
guarantee preservation of AP. The full and compact versions both gained
0.293 AP points on the current development checkpoint to three decimals.

The exported correction includes an offset of 1.036. Starting from +1, we
matched the number of single-label detections at DFL-Loop confidence 0.25
on four development checkpoints. The equivalent thresholds were 0.244966,
0.244643, 0.242485 and 0.240866. The average logit adjustment was +0.0364.
The fixed readout stores 350 learned coefficients and 50 normalization
constants (1,600 bytes in F32).

## Reproduce

Set `MODEL` to `folo-n-coco-v6.folo` (SHA-256
`3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`),
`COCO` to the 2017 dataset root and `OUT` to an absolute scratch directory.
The fitting tools need Python 3.10+ and NumPy. The recorded run used NumPy
2.5.5, F32, a 640-pixel square input and an RTX 4080 SUPER. Differences in
BLAS, NumPy or GPU reduction order can change the fitted weights.

```sh
mkdir -p "$OUT"
python bench/fusion/make_traindev.py "$COCO" "$OUT" --n 5000 --seed 0
python bench/fusion/make_traindev.py "$COCO" "$OUT" --n 16384 --name fit --seed 2316 --exclude "$OUT/traindev.txt"
cargo run --release -p folo-vision --example candidate_dump -- \
  --model "$MODEL" --data "$COCO" --split train --list "$OUT/fit.txt" \
  --out "$OUT/dump" --batch 32 --device gpu:0
export FOLO_RANK_DUMP="$OUT/dump" FOLO_RANK_TRUTH="$OUT/instances_fit.json"
export FOLO_RANK_ROWS="$OUT/rows.bin"
cargo test --release -p folo-vision --lib export_rank_training_rows -- --ignored
python bench/fusion/train_rank.py "$FOLO_RANK_ROWS" "$OUT/weights.rs"
git diff --no-index --ignore-space-at-eol crates/folo-vision/src/fusion/rank/weights.rs "$OUT/weights.rs"
```

The manual exporter requires a new rows file and streams one image at a
time. Its output is a little-endian F32 matrix of three targets and 25
features per row, in the order above. The reference run produced 1,414,737
rows with SHA-256
`6768fc3b11720891dbe751d9c646fa6d275fccabba112d47f43676d776d4b07f`. The ordinary build embeds the frozen
weights. Neither fitting nor NumPy is needed to run the detector.

```sh
for rule in dfl-cgr-diou dfl-loop dfl-rank; do
  folo val --model "$MODEL" --data "$COCO" --device gpu:0 --batch 16 --imgsz 640 \
    --coco --json --fusion sebf --iou 0.78 --max-det 1000 --score "$rule"
done
cargo bench -p folo-vision --bench post
```

## Replay one forward pass

To compare postprocessing settings, save the pre-NMS candidates once and
run `candidate_replay` once per setting. The example runs multi-label NMS,
SEBF and DFL-Rank on CPU, and can
[turn SEBF and DFL-Rank off](#measure-each-step). It reads the saved boxes,
scores, DFL logits and strides. [Box-Edges](box-edges.md) uses the saved
letterboxed RGB bytes.

From the repository root, set `MODEL` to a local COCO checkpoint, `COCO`
to the dataset root and `OUT` to a fresh scratch directory. Use Python 3.10+
with NumPy and pycocotools. Reserve the same train-dev images excluded
from the readout fits above. Keep them out of any new table fit with
`--exclude "$OUT/traindev.txt"` in `make_traindev.py` or `train_edges.py split`.

```sh
mkdir -p "$OUT"
python bench/fusion/make_traindev.py "$COCO" "$OUT" --n 5000 --seed 0
cargo run --release -p folo-vision --example candidate_dump -- \
  --model "$MODEL" --data "$COCO" --split train --list "$OUT/traindev.txt" \
  --device cpu --batch 4 --imgsz 640 --conf 0.001 --iou-alpha 0 --input --out "$OUT/dump"

split="$OUT/instances_traindev.json"
replay_candidates() {
  cargo run --release -p folo-vision --example candidate_replay -- \
    --dump "$OUT/dump" --annotations "$split" --conf 0.001 --max-det 1000 "$@"
}
replay_candidates --out "$OUT/base.json"
replay_candidates --refine-edges --out "$OUT/edges.json"
python bench/fusion/paired_ap.py "$split" "$OUT/base.json" "$OUT/edges.json" \
  --draws 300 --seed 2316 > "$OUT/paired.json"
```

- Use a fresh dump directory. The writer refuses to overwrite an existing
  dump or its partial files. Use one unaugmented square view.
  `--input` works on CPU and GPU and
  costs three bytes per canvas pixel (6.14 GB for this run). Omit it
  if no configuration uses `--refine-edges`.
- Pass the exact split, including images with no candidates. Replay uses
  unique image basenames, dimensions and category names to recover IDs.
  Only the [paired scorer](../../bench/README.md#paired-coco-ap-from-saved-results)
  uses target boxes. Give every result a new path.
- Saved pair scores are fixed. Replay applies the strict pre-NMS
  `score > conf` test, so `--conf` must be at least the dump threshold.
  Optional `--rank-table FILE` and `--edge-table FILE` load runtime JSON
  tables. The latter requires `--refine-edges`. A 27-feature rank table
  or positive `--iou-rank-blend` requires raw IoU logits and a dump made
  with `--iou-alpha 0`.
- Dumps from before IoU support can still use the built-in ranker. Without
  input bytes, leave off edge refinement. Replay checks that the anchor
  position and saved DFL logits explain each box to within 0.01 input
  pixel. Older dumps without `dfl_margin` must admit a single consistent
  margin across all images. Scoring uses the original saved boxes.
- The detector may have trained on these images. Use train-dev for
  selection and evaluate a fixed choice on untouched data before drawing
  conclusions about released weights.

### Measure each step

To see what the NMS threshold, SEBF and DFL-Rank each contribute, replay the
same dump with every combination, using `replay_candidates` from above:

```sh
for iou in 0.70 0.78; do for fusion in none sebf; do for score in none dfl-rank; do
  replay_candidates --iou "$iou" --fusion "$fusion" --score "$score" \
    --out "$OUT/$iou-$fusion-$score.json"
done; done; done
```

- The defaults are `--iou 0.78 --fusion sebf --fusion-iou 0.75 --score dfl-rank`.
  Turning a step off does not change `--iou`, so set it yourself. For an `o2m`
  head, `folo val --preset fast` uses 0.70, `none` and `none`.
- Only these fusion and score values work here. `folo val` has more.
- Replay uses only the dump and its own flags. `folo val` can use more:
  - It applies
    [tables stored in the checkpoint](../CLI.md#detector-calibration-tables).
    Replay does not see them and uses the built-in ones, so pass the same
    tables with `--rank-table` and `--edge-table`.
  - For a model with an IoU head, use the same `--iou-alpha` for
    `candidate_dump` and `folo val`. Validation normally uses 0.5.
    A 27-feature rank table or a positive `--iou-rank-blend` requires
    `--iou-alpha 0` for both commands, as in the dump above. When
    `folo val` uses an embedded 27-feature table and you omit the flag,
    it selects 0 automatically. Replay reads the value from the dump.
- A setting of a step that is off is an error: `--fusion-iou` needs
  `--fusion sebf`, and `--rank-table` or a positive `--iou-rank-blend` needs
  `--score dfl-rank`.
- Every combination is multi-label, like `folo val`: an anchor can give one
  candidate per class. The results do not describe `folo predict`, which by
  default keeps only the best class of each anchor.
- `--max-det` applies before ranking, so ranking never adds or removes a box in
  the results file. It can still change which boxes a scorer keeps under its own
  limit.
- Every combination needs a complete dump, also with both steps off, because
  replay always checks the boxes against their DFL logits.
- A test compares all eight combinations with the CPU postprocessing of
  `folo val` on one small synthetic image. It checks that they agree, not which
  one is more accurate.

## Validation

COCO val2017, 5,000 images. All three settings use the same checkpoint,
image size, SEBF geometry, IoU cutoff, candidate floor and maximum count.

| Score | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|
| DFL-CGR-DIoU | 0.39169 | 0.55026 | 0.42380 | 0.19527 | 0.42231 | 0.56636 |
| DFL-Loop | 0.39217 | 0.55440 | 0.42268 | 0.19610 | 0.42237 | 0.56652 |
| DFL-Rank | 0.39383 | 0.55688 | 0.42490 | 0.19826 | 0.42279 | 0.56605 |

On 400 [paired image resamples](loop-decoder.md) with the same seed and
draw order, the 2.5th and 97.5th percentiles of the gain over DFL-Loop were
+0.116 to +0.249 AP points, +0.168 to +0.365 AP50 and +0.151 to +0.334 AP75.
These intervals reflect resampling these images with fixed weights. The large
object AP and recall at one detection declined slightly. Three earlier
FOLO-n checkpoint replays gained 0.118 to 0.207 AP points on the same images.
These are correlated measurements on one dataset.

The release CLI returned 2,015,352 boxes for DFL-Rank. Replaying its
`--save-json` output through pycocotools 2.0.11 agreed on AP, AP50 and AP75
to within 1e-12. DFL-Loop and DFL-Rank respectively gave AR1 0.32659 and
0.32541, AR10 0.55534 and 0.55615, and AR100 0.62866 and 0.62890.

### Transfer to other weights

These are means across eleven available FOLO-n fine-tuning runs from the
[small dataset benchmark](../BENCHMARKS.md), with no refitting. The baseline
uses the CLI defaults. The two score columns share the SEBF settings above.
All three use F32, 640 pixels, batch 16 and COCO evaluation. Seeds are
0, 1 and 2 except for Brain Tumor, where only 1 and 2 were available.

| Dataset and split | Images | Default AP | DFL-Loop AP | DFL-Rank AP |
|---|---:|---:|---:|---:|
| BCCD test | 72 | 0.63076 | 0.63418 | 0.63659 |
| Brain Tumor val | 223 | 0.38649 | 0.39750 | 0.40036 |
| Medical Pills val | 23 | 0.80650 | 0.80967 | 0.80921 |
| Signature val | 35 | 0.98597 | 0.98573 | 0.98573 |

The first two improved on average. Medical Pills lost 0.046 AP points
against DFL-Loop, and Signature tied at the displayed precision. These are
small benchmarks, with too few seeds to separate all effects of fine-tuning
from score calibration. They do not establish clinical performance.

### Cost

The table gives median microseconds for the score functions in
`cargo bench -p folo-vision --bench post` on an i7-14700KF. Both receive
entropy and stride data. The dense last row deliberately disables
suppression to measure feedback graph construction.

| Input | Kept | Classes | DFL-Loop (µs) | DFL-Rank (µs) |
|---|---:|---:|---:|---:|
| 100 candidates | 20 | 4 | 2 | 8 |
| 2,500 candidates | 500 | 4 | 83 | 248 |
| 2,500 candidates | 500 | 1 | 86 | 311 |
| 1,000 overlapping candidates | 1,000 | 1 | 9,774 | 10,034 |

For real single-image prediction, pass the first 256 val2017 filenames in
lexicographic order to `folo predict` at 640, confidence 0.25 with the
settings above. Alternate Loop, Rank, Rank, Loop and drop the first eight
timings per process. With eight Rayon workers the mean postprocessing cost
was 0.041 vs 0.051 ms on CPU and 0.038 vs 0.048 ms on RTX 4080 SUPER.
Mean GPU end-to-end times including JPEG decode were 3.99 vs 4.00 ms. The
end-to-end difference is smaller than the run-to-run variation. The cost
is much more visible on dense detections and at low confidence thresholds.

## Related work

[Localisation-Aware Uncertainty for Pretrained Object Detection](https://arxiv.org/abs/2610.01409)
investigates learning post-hoc uncertainty with a frozen detector.
[Efficient Post-hoc Calibration in Object Detection without Held-Out Data](https://arxiv.org/abs/2612.01529)
examines the use of training predictions for calibration.
[IoU-aware calibration](https://arxiv.org/abs/2309.03110) motivates measuring
duplicates explicitly, and [box size confidence bias](https://arxiv.org/abs/2112.01901)
motivates including relative scale. The ten occupancy bits, frozen sender
statistics and SiLU compression above describe FOLO's implementation.
