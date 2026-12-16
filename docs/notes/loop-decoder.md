# Four rounds of feedback for the FOLO-n image decoder

Two boxes can be good evidence for one object while also competing to represent it.
A greedy sweep gives the first winner no chance to learn from its neighbors. In
`--score dfl-loop`, each detection can receive support and suppress a duplicate in
the same pass. All detections read the previous pass before any score is written.
The same update runs four times. There are no additional learned parameters or
backbone evaluations.

## A fixed graph and a changing confidence

Use the original anchors and exclusive NMS ownership to compute the
[`dfl-repulse` starting logit](../MODEL.md) `bᵢ`. Its inputs are the class score,
the mass of nearby proposals, DFL entropy and agreement across strides. Set
`zᵢ = bᵢ` and `pᵢ = sigmoid(bᵢ)`.

Build a directed graph on the **final** boxes, after any box fusion. Only boxes of
the same class can exchange messages. For a receiver `i` and source `j`, let
`d = clamp(DIoU(i,j), 0, 1)`. Drop self edges and pairs with `d ≤ 3/8`. Keep
up to eight sources per receiver, ranked by `d³ √pⱼ`, breaking ties by original
NMS order. Large groups use conservative interval masks before exact DIoU.
The degree limit bounds the work in each pass. Initial graph construction can
still take quadratic time when all boxes of a class overlap.

Each round uses the current probability `qⱼ = sigmoid(zⱼ)`. For every incoming
edge compute a soft preference for the source over the receiver.

```text
gᵢⱼ = sigmoid(8 (zⱼ − zᵢ))
Sᵢ  = Σⱼ (1 − gᵢⱼ) d³ min(1, pⱼ / pᵢ)
Lᵢ  = Σⱼ gᵢⱼ log(max(10⁻⁴, 1 − d⁴ qⱼ^(1/4)))
uᵢ  = bᵢ + min(2, log(1 + Sᵢ)) + 4 Lᵢ
zᵢ' = zᵢ + (7/8) (uᵢ − zᵢ)
```

The support term favors the current leader. The ratio uses frozen evidence so
a low-confidence neighbor has little influence, and is one when `pⱼ ≥ pᵢ`
(including a numerically zero pair). The log-survival term penalizes a duplicate
more when the competing box is confident and shares its center. Equal logits
split the gate evenly. Every target starts from the original evidence. An
isolated detection keeps its calibrated score exactly. The target and every
iterate stay in `[bᵢ + 32 log(10⁻⁴), bᵢ + 2]`. Each of at most eight log
terms lies between `log(10⁻⁴)` and zero, support adds at most two, and the
update is a convex combination. This bounds drift without assuming
convergence. The output is `sigmoid(zᵢ)` after four passes.

## Choosing a budget

The search used cached detections on 5,000 images sampled from COCO `train2017`
with [the train-dev list generator](../../bench/fusion/make_traindev.py), seed 0.
Two FOLO-n checkpoints helped check sensitivity to the original score scale.
Voting among distant same-class boxes hurt precision. Restricting support to
nearby boxes and retaining the original evidence gave a more consistent gain.
On `folo-n-coco-v6`, eight incoming edges gave 0.455327 train-dev AP against
0.455329 with every eligible neighbor. Keeping the eight-edge budget, one, two, three and four rounds scored
0.455015, 0.455259, 0.455316 and 0.455327. The fourth pass added very little.
This split was used to choose the rule and is unsuitable for estimating
generalization.

## COCO validation

For the historical results use an archived `folo-n-coco-v6.folo`,
SHA-256 `3c2808a427c3ea038470f4a38917307796684fa3f92f40e485c4dc7ef8651a82`,
640 pixels, F32, batch 16 and a candidate threshold of 0.001. Pass a COCO
directory containing the standard `val2017` images and instances annotations.

```sh
folo val --model folo-n-coco-v6.folo --data "$COCO" --device gpu:0 --batch 16 --imgsz 640 --coco --json
folo val --model folo-n-coco-v6.folo --data "$COCO" --device gpu:0 --batch 16 --imgsz 640 --coco --json --fusion sebf --iou 0.78 --max-det 1000 --score dfl-cgr-diou
folo val --model folo-n-coco-v6.folo --data "$COCO" --device gpu:0 --batch 16 --imgsz 640 --coco --json --fusion sebf --iou 0.78 --max-det 1000 --score dfl-loop
```

The default uses IoU 0.70 and 300 boxes. The two SEBF runs differ only in the
score rule. The intermediate depths below are ablations on the same saved
predictions, evaluated with FOLO's COCO scorer. The CLI exposes the four-pass rule.
For a separate check, scoring the saved detections in `pycocotools` 2.0.11
with area `all` and `maxDets = 100` per class reproduced AP, AP50 and AP75
for default, DFL-CGR-DIoU and four passes to the precision shown.

| Setting | AP | AP50 | AP75 |
|---|---:|---:|---:|
| Default | 0.38263 | 0.54125 | 0.41188 |
| SEBF with DFL-CGR-DIoU | 0.39169 | 0.55026 | 0.42380 |
| SEBF with initial calibration only | 0.38998 | 0.54229 | 0.42499 |
| One pass | 0.39199 | 0.55256 | 0.42335 |
| Two passes | 0.39213 | 0.55397 | 0.42284 |
| Three passes | 0.39217 | 0.55431 | 0.42273 |
| Four passes | 0.39217 | 0.55440 | 0.42268 |

The gain over DFL-CGR-DIoU is small. AP50 improves and AP75 declines.
For applications that prioritize high-IoU matches, keep DFL-CGR-DIoU or
compare both rules on the target data. The default is unchanged.

On 400 paired image resamples of the same 5,000-image validation set, the
2.5th and 97.5th percentiles of the AP difference over DFL-CGR-DIoU were
**+0.015 to +0.074 AP points**. The corresponding AP50 interval was +0.371
to +0.455 points and AP75 was −0.163 to −0.075 points. This estimates
sensitivity to which images were sampled, with one frozen checkpoint and
configuration. It does not cover retraining, other datasets or other models.

For each draw, sample 5,000 image indices with replacement, keeping the
same indices for both rules and re-evaluating the matched predictions with
`CocoEval`. Use the image order of `instances_val2017.json`. Start with
`r = 2316`, discard the first 5,000 draws used to advance the state while
evaluating the unresampled pair, then take 400 groups of 5,000. Update
`r = (6364136223846793005 r + 1442695040888963407) mod 2⁶⁴` before each draw,
and map the upper 32 bits to `floor(5000 (r >> 32) / 2³²)`. Keep the source
image ID as the tie breaker and linearly interpolate quantiles over the 400
sorted differences. AP in the table is on the 0–1 scale. One AP point is 0.01.

On the earlier [landed FOLO-n checkpoint](hill/r3-fusion.md), the same comparison on
saved validation candidates moved AP from 0.34768 to 0.34800 and AP75 from
0.37599 to 0.37448. The two runs share the validation images. They compare
sensitivity to weights without testing generalization to a different dataset.

## What informed the design

- [DeepMind's AlphaEvolve repository](https://github.com/google-deepmind/alphaevolve)
  separates the search for candidate algorithms from programs that check them.
  Here a dense scalar implementation checks the sparse graph, and a separate
  validation split checks the rule chosen on train-dev.
- [OpenAI's November tensor-geometry manuscripts](https://github.com/openai/math/blob/main/history.md#november-24-2026)
  study asymptotic arithmetic complexity. For this decoder, a dense matrix of
  all pairwise affinities would still require quadratic storage. The measurements
  above test how much useful information survives a fixed incoming degree.
- [Anthropic's Lean formalization of 3SUM and APSP](https://github.com/anthropics/formal-math/tree/main/3sum-apsp)
  specifies precise graph problems and a computational model. FOLO uses floating
  point overlaps and weighted sums. The complexity bounds for integer min-plus
  products do not transfer to these updates.
- [DETRNN](https://arxiv.org/abs/2610.05191) trains a recurrent network over an
  ordered sequence of detector queries. This decoder uses a synchronous graph
  over surviving boxes, so a later slot can change the score of an earlier one
  without retraining the detector.
- [Research on injecting inputs into recurrent blocks](https://arxiv.org/abs/2611.31513)
  and [experiments with excessive loop depth](https://arxiv.org/abs/2611.37814)
  motivated the frozen evidence and explicit depth comparison. The update here
  is a detection-specific heuristic. Its coefficients were chosen empirically.
