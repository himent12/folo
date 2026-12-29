# Mixed-label COCO training at fixed detector size

December 2026 · Experimental checkpoints · One 640 × 640 pass

Starting from the [COCO Super-KD models](coco-superkd-campaign.md), we trained on human and pseudo labels,
then fine-tuned on human labels alone. All three selected models kept their
original fused parameter counts. Nano and Small benefited from the second phase. Large kept its mixed-data
checkpoint and gained another 0.13 AP from two postprocessing tables.

These are **research checkpoints**. The [published models](../BENCHMARKS.md) and the weights that
`folo weights pull` downloads have not changed. The [measurement record](../../bench/distill/coco-mixed-640.json)
contains the exact model and prediction file hashes, scores, intervals and timing summaries. The weights and
prediction files are held separately.

## Accuracy and deployment cost

We evaluated all 5,000 COCO `val2017` images on a Blackwell GPU in FP32 at batch 32. AP is COCO bounding-box
AP in points, averaged over IoU 0.50 through 0.95, with the evaluator's 100-detection limit.

| Detector | Fused parameters | Starting AP | Mixed AP | Selected AP | Change and 95% interval | AP50 | AP75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nano · `folo-n` | 2,358,736 | 40.44 | 40.94 | **41.13** | +0.69 [+0.49, +0.86] | 58.06 | 44.52 |
| Small · `folo2-s` | 8,170,025 | 45.92 | 46.71 | **46.81** | +0.89 [+0.64, +1.15] | 64.99 | 50.90 |
| Large · `folo2-l` | 27,428,237 | 49.91 | 51.72 | **51.72** | +1.81 [+1.49, +2.03] | 69.95 | 56.62 |

Nano and Small use the same scoring settings before and after training. The Large row combines a weight
change and a scoring change. With the starting model's built-in scoring, the new Large weights scored
**51.59 AP** on the A100 recheck, up about 1.68 points. The rank and edge tables add 53,029 bytes to the
51.72 AP configuration. Neither table changes the network.

We rescored each pair with `pycocotools` and estimated percentile intervals from 300 paired image resamples
with seed 2316. Each draw reuses the same image multiplicities for both models. These intervals measure
variation across images. They do not cover training seeds, selection among recipes or previous exposure
to evaluation data. The starting points are the prior unpacked models. The selected models also use
external supervision, so this comparison cannot isolate the contribution of a single training change.

### Single-image prediction

For latency we used an A100-SXM4-40GB with driver 580.82.07 at revision `fc182b56a`. All runs used
`folo predict --device gpu:0 --half --tensor-cores --square --imgsz 640 --batch 1 --conf 0.25` with
single-label output, `--fusion sebf --score dfl-rank --iou 0.78`, and the model-specific options in
[Checking the results](#checking-the-results). Nano and Small both used edge refinement. Only the Large
candidate with tables used edge refinement among the Large runs. The JSON record includes the flags for
each timed model. We measured the CLI's reported `total_ms` for preprocessing, inference and postprocessing.
The accuracy runs use a lower threshold and multi-label output.

| FP16 recipe | Starting median | Candidate median | Median change | Candidate p95 |
|---|---:|---:|---:|---:|
| Nano | 7.752 ms | 7.677 ms | −0.96% | 9.754 ms |
| Small | 9.468 ms | 9.527 ms | +0.62% | 12.134 ms |
| Large with rank and edge tables | 10.521 ms | 11.066 ms | +5.18% | 13.203 ms |
| Large with built-in scoring | 10.614 ms | 10.758 ms | +1.36% | 13.171 ms |

Each comparison used the first 128 validation JPEGs in filename order. We ran the original (A) and
candidate (B) in ABBAAB order, discarded the initial AB pair and excluded the first eight images of each
run. That leaves 240 timings per side. The two Large comparisons have independent timing runs. Small timing
differences can reflect run-to-run noise.

With [LUT1 initialization](../../bench/lut/README.md), the packed Nano, Small and Large files were
1,799,508, 4,885,252 and 15,323,144 bytes. Loading them for FP32 evaluation gave 40.97, 46.61 and 51.59 AP,
respectively, using the selected scoring settings. The Large file size excludes its tables.

## Training and selection

1. **Holdouts.** We set aside 1,024 images from COCO `train2017` for development with seed 2316. The other
   117,263 images provided human labels. We checked the latter, all 123,403 `unlabeled2017` images and
   545,277 Objects365 images against the 6,024 development and validation images. We removed two unlabeled
   duplicates, one matching by file bytes and the other by decoded RGB pixels. These checks can miss crops
   and near-duplicates.
2. **Pseudo labels.** We combined D-FINE-X and FOLO2-L detections using
   [Weighted Boxes Fusion](../../bench/distill/README.md). A 0.30 minimum confidence and a 100-box cap
   left 1,305,973 soft-scored pseudo boxes on 121,813 images after exclusions. The mixed split contained
   239,076 images. We used `loss.pseudo_weight_gamma=0.5`. For new D-FINE-X prediction runs, see
   [batched GPU inference and restart](../../bench/distill/README.md#batched-gpu-inference-and-restart).
3. **Supervision.** A separate 28,855,053-parameter fused FOLO2-L teacher used Objects365 pretraining and
   a COCO fine-tune. We averaged its EMA checkpoints from epochs 40, 41 and 42. The students received
   detector distillation with temperature 2, ground-truth verification for box distributions and DINOv2-L
   feature targets. The teacher and feature projections are training-only. The subsequent FOLO2-X
   experiments did not produce these checkpoints.
4. **Selection.** We scored the incoming model, per-epoch EMAs, averages of leading epochs and blends with
   the incoming model on development images. Nano and Small used the edge-refined scoring below. Large
   used a preliminary rank table for checkpoint selection. We then selected the readout on development
   images. The final Large ranking and edge fits used separate sets of 16,384 training images each,
   excluding development and validation.

The [starting checkpoints' prior exposure](coco-superkd-campaign.md) matters. Earlier Nano and Small
ancestors saw the development images during training. The legacy edge fit used 159 images from this
development split. Nano and Small used that built-in edge correction during checkpoint selection.
The final custom Large fits excluded those images. An earlier Nano ancestor was selected from two
candidates on `val2017`. The 5,000-image benchmark has also been used to report multiple experiments.
A fresh dataset is needed to measure generalization independently of that history.

### Mixed phase

All three students used batch 64, AMP, MuSGD, seed 0, a half-epoch warmup and a warmup–stable–decay
schedule with a 40% decay window and final learning-rate multiplier 0.02. We used weight decay 0.004,
`gauge_norm=true`, legacy EMA with run fraction 0.10, and capped the transfer bias rate at the initial
learning rate. Mosaic, MixUp, copy-paste and scale were 0.70, 0.05, 0.08 and 0.45. The supervised loss
used RPIoU with box gain 5.5, DFL gain 1.5, DFL transport weight 0.25 and a 16-pixel STAL minimum.

| Student | Epochs | Initial rate | Final epochs without mosaic | Class KD | DFL KD | BCKD gamma | Feature gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nano | 16 | 0.0018 | 4 | 1.50 | 2.50 | 1.5 | 0.25 |
| Small | 16 | 0.0016 | 4 | 1.25 | 2.00 | 1.5 | 0.25 |
| Large | 14 | 0.0012 | 3 | 0.90 | 1.25 | 1.0 | 0.15 |

Large also used IoU distillation with gain 0.2. Nano kept its compact box head. Small kept its IoU
head disabled. The Nano and Small starting blends included earlier checkpoints at epochs 113 and 65,
respectively, with weights of 15% and 30%. Large started from the prior 49.91 AP model.

| Student | Selected weights after mixed training | Selected weights after the human-label phase |
|---|---|---|
| Nano | 15% initial blend + 85% epoch 16 | 40% mixed + 60% mean of epochs 5, 7 and 8 |
| Small | Mean of epochs 15 and 16 | 70% mixed + 30% mean of epochs 1 and 2 |
| Large | 15% initial + 85% mean of epochs 12 and 13 | Kept mixed |

### Follow-up on human labels

Nano and Small ran 12 more epochs on 117,263 images without a teacher, mosaic, MixUp or copy-paste.
They kept batch 64 and MuSGD, used seed 2316, scale 0.20, legacy EMA run fraction 0.20 and a cosine
schedule from 0.0005 to 5% of that rate after a half-epoch warmup. Relative to the mixed models, Nano
gained 0.19 AP [+0.03, +0.27] and Small gained 0.09 AP [+0.01, +0.20]. Differences use unrounded scores.
The Large follow-up ran for ten epochs. Its runtime expired before we could archive the final training
state and scoring record. The table therefore uses the preserved 14-epoch mixed model for Large.

## Checking the results

With the matching weights and annotations, these commands give the FP32 comparison for Nano or Small.
Repeat the validation command with the starting weights to produce `original.json`.

```sh
folo val --model candidate.folo --data COCO_ROOT --split val --imgsz 640 --device gpu:0 \
  --batch 32 --workers 5 --conf 0.001 --max-det 300 --fusion sebf --score dfl-rank \
  --iou 0.78 --refine-edges --coco --save-json candidate.json --json
python bench/learn/coco_eval.py --gt COCO_ROOT/annotations/instances_val2017.json --dt candidate.json
python bench/fusion/paired_ap.py COCO_ROOT/annotations/instances_val2017.json \
  original.json candidate.json --draws 300 --seed 2316
```

For Large, replace `--refine-edges` with `--iou-alpha 0.0` for the original and the built-in candidate.
For the selected candidate, use `--iou-alpha 0.0 --rank-table rank_table.json --refine-edges`
and `--edge-table edge_table.json --edge-max-area-frac 1.0` together.

The independent A100 recheck used batch 8 with the same scoring rules. It returned 41.1275, 46.8048 and
51.7210 AP in FP32. Rounding at different batch sizes can change the last reported digit. The
[paired comparison instructions](../../bench/README.md) describe how to rescore saved predictions without
running either network.

### Overlap sensitivity diagnostic

A later overlap audit scanned a different 235,599-image training split (117,263 `train2017` images plus
118,336 D-FINE-X `unlabeled2017` images) against the 5,000 `val2017` images and 1,024 development images.
That active split had zero exact matches on `val2017` and one exact decoded-RGB duplicate on the
development split. A 64-bit difference hash scan at Hamming distance at most 4 flagged 30 distinct `val2017`
image IDs, including visually unrelated hash collisions alongside near-duplicates. Visual inspection
confirmed matching underlying photographs with different encoded pixels, including `train2017` 80010
matching `val2017` 140556 and `train2017` 215462 matching development image 209113. Adding the previously
excluded historic exact match `val2017` 521259 gives 31 excluded `val2017` image IDs (200 of 36,781
annotations removed, leaving 4,969 images and 36,581 annotations).

As a post-hoc diagnostic on the archived A100 FP32 batch-8 predictions of the already selected models, we
rescored each starting and candidate pair with `pycocotools` on both all 5,000 images and the 4,969-image
subset using 300 paired image resamples with seed 2316. The
[overlap sensitivity record](../../bench/distill/coco-mixed-640-overlap-sensitivity.json) holds all 31
excluded IDs, input and prediction SHA-256 digests, detailed metric breakdowns (including AP50, AP75 and
size splits) and reproduction steps.

| Detector | 5,000 AP (starting → candidate) | 5,000 paired gain [95% CI] | 4,969 AP (starting → candidate) | 4,969 paired gain [95% CI] | Gain shift |
|---|---:|---:|---:|---:|---:|
| Nano · `folo-n` | 40.44 → 41.13 | +0.69 [+0.49, +0.86] | 40.46 → 41.15 | +0.69 [+0.49, +0.87] | +0.0033 |
| Small · `folo2-s` | 45.92 → 46.80 | +0.89 [+0.64, +1.15] | 45.92 → 46.81 | +0.88 [+0.64, +1.15] | −0.0015 |
| Large · `folo2-l` | 49.91 → 51.72 | +1.81 [+1.49, +2.03] | 49.93 → 51.74 | +1.80 [+1.53, +2.02] | −0.0061 |

Excluding these images shifted the measured gain by less than 0.007 AP for each model. We calculated
differences before rounding. All three paired 95% intervals stayed above zero.

The original 239,076-image mixed-label training split was not rescanned. This diagnostic leaves open which
of the 31 IDs appeared in that earlier split and whether other overlaps exist. Removing the 31 images is a
post-hoc paired uncertainty diagnostic on fixed archived predictions and is never used for model selection.
The full 5,000-image `val2017` evaluation remains the primary benchmark, together with the earlier caveats
on ancestor exposure, edge-table calibration overlap and checkpoint selection.
