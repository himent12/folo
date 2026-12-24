# Tiny-object detection diagnostics on TeamTrack basketball (#1131)

Baseline diagnostics for [issue #1131](https://github.com/himent12/folo/issues/1131) using the new
tiny-object metrics (`folo_vision::eval::tiny`), task-aligned assignment and pre-NMS diagnostics
(`folo_vision::eval::assign_diag`), and `folo omni diagnose`.

## Setup and verified splits

All measurements evaluate existing local `folo-omni-n` checkpoints (`iou_head = true`, `o2o_head = false`,
`reg_max = 16`, `strides = [8, 16, 32]`, `dfl_margin = 0`) trained on four Q2 TeamTrack basketball clips
(`Q2_side_{0-30,60-90,120-150,210-240}`) and evaluated on disjoint Q4 clips sampled every 5th frame
(`i = 0, 5, ..., 895`, 180 frames per clip) in the court ROI `[384, 3456) × [648, 1368)` of the 4K
`3840×2160` frame:

| split | clips | frames | total balls (4K primary denominator) | ball centers in ROI | clipped boxes in ROI | fully contained in ROI |
|---|---|---:|---:|---:|---:|---:|
| `primary3` (#1131) | `Q4_side_510-540`, `Q4_side_480-510`, `Q4_side_570-600` | 540 | **540** | 498 (42 out of ROI) | 499 | 497 |
| `clip4` (extra held-out) | `Q4_side_300-330` | 180 | **180** | 180 (0 out of ROI) | 180 | 180 |

At `320×96`, the basketball is roughly `3.0 × 3.6 px` (`sqrt(w·h) ≈ 3.3 px`, `tiny` bucket `< 4 px`) while
players are roughly `9.0 × 22.2 px` (`sqrt(w·h) ≈ 14.1 px`, `small` bucket `8–16 px`). At `640×192`, the
ball is `~6.0 × 7.2 px` (`very_small` `4–8 px`) and players are `~18 × 44 px` (`normal` `>= 16 px`).

### Measurement planes (canvas diagnostic vs exact 4K `#1131`)

Keep the two evaluation planes distinct:

- **Exact `#1131` source-frame plane (for direct comparison to issue #1131 and `overview.py`):**
  reproject each predicted box from the ROI canvas back into `3840×2160` source coordinates and match
  against **all** original unclipped source labels (`540` balls on `primary3`, `180` on `clip4`) using
  an isotropic `0.01 * 3840 = 38.4 px` Euclidean center radius and `IoU >= 0.50`. The `42/540` balls
  whose centers leave `[384, 3456) × [648, 1368)` are out-of-ROI misses in any overview-only ROI crop.
- **Canvas-space diagnostic plane (`folo omni diagnose` below):**
  scores predictions directly on the cropped model canvas against clipped in-ROI ground truths (`499`
  balls on `primary3`, `180` on `clip4`) using an isotropic pixel center radius (`4.5 px` at `320×96`,
  `9.0 px` at `640×192`). Because the `3072×720` ROI is resized anisotropically to `320×96` (`9.6×`
  horizontal vs `7.5×` vertical), a `38.4 px` circle in 4K projects to a `4.0 × 5.12 px` ellipse on
  `320×96` (`8.0 × 10.24 px` on `640×192`). The single `4.5 px` / `9.0 px` canvas radius is therefore an
  **approximate diagnostic radius**, not an exact match to `#1131`, and clipped in-ROI hit counts are
  never projected to the full `540` denominator.

## Baseline checkpoints diagnosed

- `court.folo`: `320×96`, trained 14 epochs (`--subcell-weight 1`, Omni default TAL: `eps_free = true`,
  `nwd_weight = 0.5`, `min_box_size = 16.0`, `stal_min_px = 0.0`, plain BCE, `iou_head = true`).
- `focus.folo`: `320×96`, fine-tuned with `12×12` expanded ball labels.
- `widefit.folo`: `640×192`, transferred and fine-tuned at 2× input resolution.

## Canvas-space diagnostic metrics (`folo omni diagnose`, in-ROI clipped targets, `conf = 0.25`)

All center-hit and FP counts in this table are measured on the cropped model canvas against clipped in-ROI
targets (`499` balls on `primary3`, `180` on `clip4`) using the approximate isotropic canvas radius
(`4.5 px` at `320×96`, `9.0 px` at `640×192`).

| model (input, `r_px`) | split | player AP50 | player ctr recall | player FP | ball AP50 | ball NWD-AP50 | ball in-ROI ctr hits (approx `r`) | ball FP | ball any-conf ctr | ball peak score | ball near-GT p50 / p90 / max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `court.folo` (`320×96`, `α=0.5`, `r=4.5`) | `primary3` | **0.9101** | 95.4% | 3029 | 0.0000 | 0.0082 | **0/499** | 0 | 283/499 | 0.222 | 0.009 / 0.039 / 0.141 |
| `court.folo` (`320×96`, `α=0.0`, `r=4.5`) | `primary3` | 0.9073 | 93.1% | 1469 | 0.0000 | 0.0083 | **0/499** | 0 | 77/499 | 0.085 | 0.000 / 0.002 / 0.041 |
| `court.folo` (`320×96`, `α=0.5`, `r=4.5`) | `clip4` | **0.9364** | 97.2% | 1011 | 0.0000 | 0.0127 | **0/180** | 0 | 110/180 | 0.247 | 0.011 / 0.042 / 0.176 |
| `focus.folo` (`320×96`, `α=0.5`, `r=4.5`) | `primary3` | 0.9112 | 95.6% | 3131 | 0.0000 | 0.0087 | **1/499** | 28 | 292/499 | 0.478 | 0.007 / 0.033 / 0.271 |
| `widefit.folo` (`640×192`, `α=0.5`, `r=9.0`) | `primary3` | **0.9433** | 99.1% | 2301 | 0.0000 | 0.0038 | **2/499** | 26 | 351/499 | 0.405 | 0.021 / 0.068 / 0.294 |
| `widefit.folo` (`640×192`, `α=0.0`, `r=9.0`) | `primary3` | 0.9332 | 98.3% | 1222 | 0.0000 | 0.0037 | **0/499** | 1 | 188/499 | 0.258 | 0.000 / 0.007 / 0.157 |
| `widefit.folo` (`640×192`, `α=0.5`, `r=9.0`) | `clip4` | **0.9765** | 99.2% | 808 | 0.0000 | 0.0024 | **0/180** | 13 | 129/180 | 0.447 | 0.022 / 0.077 / 0.211 |

## Replayed `O2m` assignment, geometry-ceiling, and pre-NMS diagnostics (`primary3`)

The numbers below replay the task-aligned assigner and pre-NMS head inspection on **frozen held-out
checkpoints** evaluated on `primary3` (`540` frames, `5379` in-ROI players, `499` clipped in-ROI balls).
Because these statistics are replayed at converged weights on held-out frames rather than logged online
during Q2 training, they reflect the post-training assignment regime (where player predictions are already
confident and accurate) rather than the exact early-epoch training trajectory.

| model & replayed TAL mode | class | GTs | pos/GT | starved | conflict-stolen (pre-rescue) | STAL rescued | no anchor inside GT | DFL ceiling IoU (min / p50 / mean) | pos plain IoU | pos TAL `u` | pos `t_soft` | `tss` share | pre-NMS max `p_cls` / fused |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `court.folo` (default TAL) | player | 5379 | 5.75 | 20 | 20 | 0 | 21 (0.4%) | 0.260 / 1.000 / 1.000 | 0.592 | 0.654 | 0.363 | **98.60%** | 0.976 / 0.952 |
| `court.folo` (default TAL) | **ball** | 499 | **2.09** | **163 (32.7%)** | **163 (32.7%)** | 0 | **400 (80.2%)** | 0.040 / 0.771 / **0.760** | **0.036** | **0.268** | **0.153** | **1.40%** | **0.085** / 0.222 |
| `court.folo` (`--stal-min-px 16`) | player | 5379 | 5.72 | 21 | 34 | **87** | 21 (0.4%) | 0.260 / 1.000 / 1.000 | 0.589 | 0.746 | 0.406 | **96.05%** | 0.976 / 0.952 |
| `court.folo` (`--stal-min-px 16`) | **ball** | 499 | **2.94** | **0 (0.0%)** | **145** | **226** | 400 (80.2%) | 0.040 / 0.771 / 0.760 | 0.035 | **0.497** | **0.350** | **3.95%** | 0.085 / 0.222 |
| `focus.folo` (default TAL) | player | 5379 | 5.76 | 23 | 23 | 0 | 21 (0.4%) | 0.260 / 1.000 / 1.000 | 0.606 | 0.666 | 0.375 | 98.67% | 0.968 / 0.947 |
| `focus.folo` (default TAL) | **ball** | 499 | 2.05 | 171 (34.3%) | 171 (34.3%) | 0 | 400 (80.2%) | 0.040 / 0.771 / 0.760 | 0.036 | 0.260 | 0.153 | 1.33% | 0.372 / 0.478 |
| `widefit.folo` (`640×192`, default) | player | 5379 | 9.49 | 7 | 7 | 0 | 1 (0.0%) | 0.521 / 1.000 / 1.000 | 0.739 | 0.742 | 0.531 | **99.24%** | 0.879 / 0.903 |
| `widefit.folo` (`640×192`, default) | **ball** | 499 | 3.27 | 59 (11.8%) | 59 (11.8%) | 0 | 162 (32.5%) | 0.104 / 1.000 / 0.970 | **0.106** | **0.263** | **0.128** | **0.76%** | 0.258 / 0.405 |

Notes on the replayed assignment numbers:

- Under `--stal-min-px 16`, total `gt_stal_rescued` across both classes is `313 = 226` balls + `87` distant
  players whose `sqrt(w·h) < 16 px` at `320×96`. For balls, pre-rescue conflict-stealing is `145/499`
  (compared to `163/499` under default TAL) and post-rescue starvation drops to `0/499`.
- Stride distribution of replayed ball positives on `court.folo` (`primary3`, default TAL):
  `stride 8: 787 (75.6%)`, `stride 16: 191 (18.3%)`, `stride 32: 63 (6.1%)` — `24.4%` of replayed ball
  positives land on P4/P5 cells `5–10×` wider than the ball because `min_box_size = 16.0` expands the
  candidate region across coarse pyramid levels.

## Diagnostic observations and hypotheses for follow-up ablations

These replayed validation diagnostics point to five concrete failure mechanisms to test with controlled
training and inference ablations in subsequent PRs (establishing causality requires measuring each change
after retraining on the Q2 split):

1. **Sub-stride anchor scarcity and DFL geometry ceiling (`no_in_anc = 80.2%`, per-GT best `ceil_iou` mean `0.760`):**
   At `320×96` with `strides = [8, 16, 32]` and `dfl_margin = 0`, `400/499` in-ROI balls (`99/499` inside)
   contain zero anchors under TAL's strict interior criterion (`px - x1 > eps` with `tal.eps = 1e-9`).
   Because nonnegative DFL forces every predicted box to enclose its anchor center, off-center balls face
   a geometric plain-IoU ceiling (mean of each GT's best achievable `dfl_ceiling_iou` across its candidate
   and nearest anchors is `0.760`, `min 0.040`) and replayed positives average only `pos_plain_iou = 0.036`.
   Using a boundary-inclusive grid check (`x1 <= px <= x2 && y1 <= py <= y2`), `109/499` in-ROI balls
   (`109/497` fully contained; the `10`-ball difference is balls whose scaled edge lands on a grid point
   within `1e-9`) touch a `[8, 16, 32]` offset-`0.5` grid point, versus `364/497` with an added stride-4
   level, `435/497` with `dfl_margin = 2`, and `497/497` with `dfl_margin = 3` (idealized geometric
   feasibility counts, not measured recall).
2. **Replayed conflict stealing (`163/499 = 32.7%` starved under default TAL):**
   In the replayed validation assignment, whenever a ball overlaps or passes near a player, the player's
   higher TAL alignment similarity `u` (`0.654` vs `0.268`) wins shared anchors in `resolve_flat_picks`.
   Nearly one third of in-ROI balls lose all positive anchors; if the same pattern holds during training,
   plain BCE supervises `cls[ball] = 0` directly at those ball locations. Replaying `--stal-min-px 16` on
   the same checkpoint drops ball starvation from `163` to `0`, rescues `226` balls (plus `87` small
   players), and raises replayed ball `t_soft` from `0.153` to `0.350` (`tss` share `1.40% → 3.95%`).
3. **Low replayed soft targets (`t_soft = 0.153` / `0.128`) and `tss` / plain-BCE imbalance:**
   On `widefit.folo` (`640×192`), `no_in_anc` drops to `32.5%` and `ceil_iou` rises to `0.970`, yet ball
   `AP50` remains `0.0000` and replayed ball `p_cls` averages `0.001`. A plausible hypothesis supported by
   the replayed numbers is loss-weighting imbalance: doubling resolution raised player positives
   (`5.75 → 9.49/GT`) and player `t_soft` (`0.363 → 0.531`), reducing the ball's share of the global `tss`
   normalizer from `1.40%` to `0.76%` while ball `t_soft` fell to `0.128` against `2,517` plain-BCE
   background anchors (`mal_gamma = 0`). Retraining ablations with STAL + MAL/VFL + `dfl_margin` will
   test this directly.
4. **In the evaluated checkpoints, raw `p_cls` is already collapsed (`<= 0.085`), not killed by `iou_head`:**
   Turning off `iou_head` fusion at inference (`--iou-alpha 0.0`) shows that replayed ball `p_iou` averages
   `0.569–0.631` while raw `p_cls` averages `0.000–0.001` (`max 0.085` on `court.folo`, `0.258` on
   `widefit.folo`). On these checkpoints, `sqrt(p_cls * p_iou)` actually raised peak ball scores
   (`0.085 → 0.222` on `court.folo`, `0.258 → 0.405` on `widefit.folo`) while roughly doubling player
   false positives (`1469 → 3029` on `court.folo`, `1222 → 2301` on `widefit.folo`).
5. **Sub-threshold signal exists below `conf = 0.25`:**
   Even on the unmodified `court.folo` baseline, `283/499` (`56.7%`) in-ROI balls (`110/180 = 61.1%` on
   `clip4`) have a sub-threshold detection within `4.5 px` (`any_conf_center_hits`), and `widefit.folo`
   reaches `351/499` (`70.3%` within `9.0 px`). This suggests bounded high-resolution crops and causal
   temporal confidence accumulation have weak native signal to build on alongside training improvements.

## Planned follow-up PRs

These diagnostic observations guide four focused follow-up PRs against `main`, each evaluated on the exact
reprojected 4K `#1131` split (`540` balls on `primary3`, `180` on `clip4` at `38.4 px`) as well as
`folo omni diagnose`:

1. **Sub-stride assignment & supervision:** opt-in `dfl_margin` in `FoloOmniModel`, STAL (`--stal-min-px`),
   and focal/MAL/VFL classification options (`--mal-gamma`, `--cls-loss`), plus controlled Q2→Q4 ablations.
2. **Opt-in stride-4 (`P2`) detection head:** lightweight `s2 + up(n3)` neck branch and 4-level `[4, 8, 16, 32]`
   head keeping dynamics at `H/8` and preserving `p3..p5` tensor names for clean `--transfer-from`.
3. **Motion-guided adaptive high-resolution crops:** bounded-cost (`<= K` crops/frame) crop selector driven by
   frame-to-frame motion salience (with static-distractor EMA discounting) + track predictions + sub-threshold
   cues, merged cleanly with full-frame player detections.
4. **Causal temporal confidence accumulation:** strictly causal log-odds / hysteresis evidence accumulator with
   kinematic continuity and stationary-distractor suppression.

## Limitations of this diagnostic step

- This PR introduces only evaluation metrics, assignment diagnostics, and `folo omni diagnose`; no model
  weights or training objectives were modified yet, so issue #1131 remains open.
- Assignment numbers above are replayed on frozen held-out Q4 checkpoints rather than logged online across
  Q2 training epochs; causal claims about training dynamics are deferred to the PR 2 and PR 3 retraining
  ablations.
- Canvas-space center-hit counts in `folo omni diagnose` use clipped in-ROI ground truths and an approximate
  isotropic canvas radius (`4.5 px` / `9.0 px`); direct `#1131` comparisons in PRs 2–5 will reproject every
  predicted box back to `3840×2160` and score against all `540` (`180` on `clip4`) original source truths
  at `38.4 px`.
- Wall-clock `latency_ms_per_image` numbers printed during diagnostic verification came from an unoptimized
  debug CLI binary while running full diagnostic host readbacks; release-mode throughput and latency
  comparisons belong to the runtime/architecture PRs that follow.

## Motion-guided adaptive high-resolution crops (end-to-end 4K TeamTrack measurement)

Evaluated `folo omni detect --stdin-rgb24 3840x2160` on the real TeamTrack 4K videos (`stride = 5`,
`180` samples/clip) reprojected and scored against all original unclipped `3840×2160` source labels at the
exact `#1131` circular `38.4 px` center radius (`IoU >= 0.50`, 101-point COCO AP50, `NWD-AP50(C=76.8)`).
Both `court.folo` (`320×96` overview, `["player", "ball"]`) and `spotter.folo` (`192×192` crop detector,
`["ball"]`, remapped cleanly into primary class `1`) were trained strictly on the four Q2 clips. Passing `--overview-roi 384,648,3456,1368` crops the `3072×720` (`4.27:1`) court band and stretches it
to `court.folo`'s `320×96` (`3.33:1`) training/inference input (matching `#1131`'s preprocessing) before
reprojecting overview boxes back to `3840×2160`, while `--adaptive-crops K --crop-size 480` searches all
`3840×2160` pixels (`1 + K` total detector passes per sample vs. `1 + 27 = 28` RGB-only or `1 + 54 = 55`
dual-pass workaround passes).

### Validation (`Q4_side_270-300`, 180 balls: 168 in-ROI + 12 OOR, 1,800 players; CPU `opt-level=3`)

| Configuration (`val`, full 4K + `--overview-roi`) | Crops / Passes | Player AP50 / Ctr / FP | Ball AP50 | Ball NWD50 (`76.8`) | Ball Ctr `@0.25` (`inROI`, `OOR`) | Ball FP `@0.25` | Any-conf Ctr | Rust timing (`prop` / `inf` / `step`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `court.folo` native (`K=0`) | 0 / 1 | 0.9196 / 1756/1800 / 1334 | 0.0000 | 0.0009 | 0/180 (0/168, 0/12) | 0 | 23/180 | `50.5 ms` |
| `K=4`, `--crop-track-crops 0` (pure motion) | 4 / 5 | 0.9218 / 1755/1800 / 1315 | 0.3023 | 0.3344 | 80/180 (74/168, 6/12) | 269 | 122/180 | `0.74` / `76.5` / `140.6 ms` |
| `K=4`, `--crop-track-crops 1` (causal track + motion) | 4 / 5 | 0.9218 / 1755/1800 / 1315 | 0.3378 | 0.3950 | 95/180 (86/168, 9/12) | 281 | 132/180 | `0.75` / `77.4` / `142.2 ms` |
| `K=6`, `--crop-track-crops 0` (pure motion) | 6 / 7 | 0.9218 / 1755/1800 / 1315 | 0.3144 | 0.3412 | 86/180 (77/168, 9/12) | 383 | 125/180 | `0.80` / `120.6` / `186.2 ms` |
| `K=6`, `--crop-track-crops 1` (causal track + motion) | 6 / 7 | 0.9218 / 1755/1800 / 1315 | 0.3388 | 0.3637 | 92/180 (81/168, 11/12) | 406 | 131/180 | `0.77` / `119.8` / `184.4 ms` |

Sweeping confidence cutoffs strictly on `val` (`K=4`, `track=1`) maximizes ball center F1 at **`@0.70`**
(`68/180` hits, `55` FP, `55.3%` precision, `F1 = 0.449`, `2.72 px` mean error); this cutoff was frozen
before evaluating holdouts. Running same-model `court.folo` without `--crop-model` on `480×480` crops
yielded `0/180` ball hits on `val` (`NWD50 = 0.0027`) because `court.folo` was trained exclusively on
wide `320×96` court views rather than crop-scale patches.

### Disjoint holdouts (`primary3` = 540 balls, untouched `clip4` = 180 balls; `K=4`, 5 total passes)

| Run (`K=4`, full 4K + `--overview-roi`) | Split | Cutoff | Player AP50 / Ctr | Ball AP50 | Ball NWD50 (`76.8`) | Ball Ctr (`inROI`, `OOR`) | Ball FP | Prec | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `court.folo` native (`K=0`, 1 pass) | `primary3` | `@0.25` | 0.9145 / 5150/5400 | 0.0000 | 0.0065 | 0/540 (0/498, 0/42) | 0 | 0.000 | 0.000 |
| `court.folo` native (`K=0`, 1 pass) | `clip4` | `@0.25` | 0.9419 / 1759/1800 | 0.0000 | 0.0004 | 0/180 (0/180, 0/0) | 0 | 0.000 | 0.000 |
| `K=4`, `track=0` (pure motion, 5 passes) | `primary3` | `@0.25` | 0.9158 / 5147/5400 | 0.2985 | 0.3358 | 246/540 (220/498, 26/42) | 771 | 0.242 | 0.316 |
| `K=4`, `track=0` (pure motion, 5 passes) | `primary3` | `@0.70` | 0.9158 / 5147/5400 | 0.2985 | 0.3358 | 177/540 (159/498, 18/42) | 106 | 0.625 | 0.430 |
| `K=4`, `track=1` (causal track + motion, 5 passes) | `primary3` | `@0.25` | 0.9158 / 5147/5400 | 0.3108 | 0.3530 | 258/540 (233/498, 25/42) | 801 | 0.244 | 0.323 |
| `K=4`, `track=1` (causal track + motion, 5 passes) | `primary3` | `@0.70` | 0.9158 / 5147/5400 | 0.3108 | 0.3530 | 181/540 (163/498, 18/42) | 125 | 0.592 | 0.428 |
| `K=4`, `track=0` (pure motion, 5 passes) | `clip4` | `@0.25` | 0.9412 / 1757/1800 | 0.2838 | 0.3279 | 70/180 (70/180, 0/0) | 295 | 0.192 | 0.257 |
| `K=4`, `track=0` (pure motion, 5 passes) | `clip4` | `@0.70` | 0.9412 / 1757/1800 | 0.2838 | 0.3279 | 48/180 (48/180, 0/0) | 24 | 0.667 | 0.381 |
| `K=4`, `track=1` (causal track + motion, 5 passes) | `clip4` | `@0.25` | 0.9412 / 1757/1800 | 0.3450 | 0.4059 | 89/180 (89/180, 0/0) | 319 | 0.218 | 0.303 |
| `K=4`, `track=1` (causal track + motion, 5 passes) | `clip4` | `@0.70` | 0.9412 / 1757/1800 | 0.3450 | 0.4059 | 55/180 (55/180, 0/0) | 27 | 0.671 | 0.420 |

Measured Rust proposal overhead on full `3840×2160` frames is `0.74–0.88 ms/frame` (`0.74–0.80 ms` on
`val`, `0.76–0.88 ms` on holdouts; `merge_ms = 0.07–0.08 ms/frame`),
player AP50 is preserved (`0.9158` vs. `0.9145` on `primary3`, `0.9412` vs. `0.9419` on `clip4`), out-of-ROI
high-arc/sideline balls are recovered (`25/42` at `@0.25`, `18/42` at `@0.70`), and causal track priors lift
ball hits by `+12` (`primary3`) / `+19` (`clip4`) at identical `K=4` cost. Without causal temporal confidence
filtering (measured next), `@0.25` still emits `801` (`primary3`) / `319` (`clip4`) false positives and
`@0.70` trades recall for precision (`181/540` vs. the 55-pass workaround's `421/540`), so issue #1131 stays open.

## Strictly causal temporal confidence accumulation + closed-loop crops (end-to-end 4K TeamTrack measurement)

Evaluated `folo omni detect --stdin-rgb24 3840x2160` on the exact same real TeamTrack 4K videos (`stride = 5`,
`180` samples/clip), using the production overview threshold `--conf 0.25` paired with
`--overview-roi 384,648,3456,1368 --adaptive-crops 4 --crop-size 480 --crop-model spotter.folo
--crop-classes ball --crop-track-crops <0|1> --temporal-confidence` (`TemporalConfidenceConfig::recommended()`,
auto-scoped to `target_classes = Some([1])` from `--crop-classes ball`, feeding confirmed moving
`active_predictions()` back into frame `t + 1` track-prior crops when `--crop-track-crops 1` while excluding
stationary distractors). Every configuration runs **5 total detector passes per sample** (`1` overview + `4`
crops vs. `55` passes for the dual-pass tiled workaround — **11× fewer passes**).

**Reproducibility and overview-threshold note:** To obtain full ball precision–recall curves (`Ball AP50` and
`NWD50(76.8)`), each run streams `--conf 0.25 --crop-conf 0.05` (with or without `--temporal-confidence`) and
evaluates the emitted ball scores post-hoc at `@0.25`, `@0.70`, and the val-frozen `@0.75` cutoff. With
`--temporal-confidence` enabled, `AdaptiveCropState` fixes the pre-temporal crop NMS floor at
`min(--crop-conf, 0.05) = 0.05` and applies `--crop-conf` strictly after `TemporalConfidenceFilter::update` to
crop-origin boxes while preserving `--conf 0.25` on overview-origin boxes (including fused overview+crop
clusters). On the verified `val` run at `@0.65` (where `court.folo` emits zero overview ball boxes above
`0.25`), passing `--conf 0.25 --crop-conf 0.65 --temporal-confidence` directly on the CLI reproduced the
post-hoc `@0.65` counts identically (`109/180` ball hits, `102` in-ROI + `7` OOR, `60` FP, `1755/1800` player
hits — exact single-box match); if an overview detector emits balls between `--conf` and `--crop-conf`, direct
`--crop-conf` retains those overview-origin balls at `--conf`, so the table cutoffs below are reproduced by
post-hoc filtering of the `--conf 0.25 --crop-conf 0.05` stream. Using production `--conf 0.25` instead of
`--conf 0.001` avoids feeding hundreds of sub-`0.25` overview
`ball` ghosts from `court.folo` (`320×96`) into Step-3 full-frame protection and temporal association, lifting
both adaptive-crops-only (`primary3` Ball AP50 `0.3108 → 0.4712`) and closed-loop temporal confidence
(`0.3718 → 0.5934`) while preserving exact `@0.25` player detections (`5147/5400`, `1757/1800`; player AP50
above `0.25` omits only the `0.001..0.249` recall tail: `0.9169` `val`, `0.9020` `primary3`, `0.9349` `clip4`).

### Validation (`Q4_side_270-300`, 180 balls: 168 in-ROI + 12 OOR, 1,800 players; `--conf 0.25`, crop NMS floor `0.05`, CPU `opt-level=3`)

| Configuration (`val`, `K=4`, `--conf 0.25`, pre-TC crop floor `0.05`) | Post-TC Ball Cutoff | Player Ctr `@0.25` | Ball AP50 | Ball NWD50 (`76.8`) | Ball Ctr (`inROI`, `OOR`) | Ball FP | Prec | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `@0.25` | 1755/1800 | 0.4670 | 0.5048 | 121/180 (110, 11) | 403 | 0.231 | 0.344 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `@0.70` | 1755/1800 | 0.4670 | 0.5048 | 90/180 (84, 6) | 61 | 0.596 | 0.544 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `@0.75` | 1755/1800 | 0.4670 | 0.5048 | 68/180 (66, 2) | 26 | 0.723 | 0.496 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `@0.25` | 1755/1800 | 0.4638 | 0.5009 | 99/180 (93, 6) | 247 | 0.286 | 0.376 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `@0.75` | 1755/1800 | 0.4638 | 0.5009 | 81/180 (77, 4) | 35 | 0.698 | 0.547 |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `@0.25` | 1755/1800 | **0.5731** | **0.6420** | **125/180 (117, 8)** | **250** | **0.333** | **0.450** |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `@0.70` | 1755/1800 | **0.5731** | **0.6420** | 107/180 (101, 6) | 50 | 0.682 | 0.635 |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `@0.75` | 1755/1800 | **0.5731** | **0.6420** | **102/180 (96, 6)** | **31** | **0.767** | **0.652** |

Sweeping post-TC ball cutoffs strictly on `val` (`--conf 0.25 --crop-conf 0.05 --crop-track-crops 1
--temporal-confidence`) maximizes ball center F1 at **`@0.75`** (`102/180` hits, `31` FP, `76.7%` precision,
`F1 = 0.652`, vs. adaptive-crops-only peak `@0.70`: `90/180`, `61` FP, `F1 = 0.544`). This cutoff was frozen
strictly on `val` before evaluating the disjoint holdouts below (with `@0.25` and `@0.70` reported alongside).

### Disjoint holdouts (`primary3` = 540 balls, untouched `clip4` = 180 balls; `K=4`, 5 total passes, `--conf 0.25`)

| Run (`K=4`, full 4K + `--overview-roi`, `--conf 0.25`, pre-TC crop floor `0.05`) | Split | Post-TC Ball Cutoff | Player Ctr `@0.25` | Ball AP50 | Ball NWD50 (`76.8`) | Ball Ctr (`inROI`, `OOR`) | Ball FP | Prec | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `primary3` | `@0.25` | 5147/5400 | 0.4712 | 0.5163 | 379/540 (353, 26) | 1282 | 0.228 | 0.344 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `primary3` | `@0.70` | 5147/5400 | 0.4712 | 0.5163 | 280/540 (261, 19) | 236 | 0.543 | 0.530 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `primary3` | `@0.75` | 5147/5400 | 0.4712 | 0.5163 | 243/540 (226, 17) | 134 | 0.645 | 0.530 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `primary3` | `@0.25` | 5147/5400 | 0.5135 | 0.5709 | 344/540 (316, 28) | 784 | 0.305 | 0.412 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `primary3` | `@0.70` | 5147/5400 | 0.5135 | 0.5709 | 275/540 (254, 21) | 107 | 0.720 | 0.597 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `primary3` | `@0.75` | 5147/5400 | 0.5135 | 0.5709 | 256/540 (235, 21) | 73 | 0.778 | 0.589 |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `primary3` | `@0.25` | 5147/5400 | **0.5934** | **0.6845** | **399/540 (361, 38)** | **794** | **0.334** | **0.460** |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `primary3` | `@0.70` | 5147/5400 | **0.5934** | **0.6845** | **326/540 (294, 32)** | **101** | **0.763** | **0.674** |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `primary3` | `@0.75` | 5147/5400 | **0.5934** | **0.6845** | **307/540 (276, 31)** | **75** | **0.804** | **0.666** |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `clip4` | `@0.25` | 1757/1800 | 0.5114 | 0.5698 | 130/180 (130, 0) | 456 | 0.222 | 0.339 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `clip4` | `@0.70` | 1757/1800 | 0.5114 | 0.5698 | 81/180 (81, 0) | 39 | 0.675 | 0.540 |
| Adaptive crops only (`--crop-track-crops 1`, no TC) | `clip4` | `@0.75` | 1757/1800 | 0.5114 | 0.5698 | 67/180 (67, 0) | 13 | 0.838 | 0.515 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `clip4` | `@0.25` | 1757/1800 | 0.4100 | 0.4642 | 99/180 (99, 0) | 306 | 0.244 | 0.338 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `clip4` | `@0.70` | 1757/1800 | 0.4100 | 0.4642 | 71/180 (71, 0) | 42 | 0.628 | 0.485 |
| `+ --temporal-confidence` (`--crop-track-crops 0`, no track crop) | `clip4` | `@0.75` | 1757/1800 | 0.4100 | 0.4642 | 68/180 (68, 0) | 24 | 0.739 | 0.500 |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `clip4` | `@0.25` | 1757/1800 | **0.5376** | **0.5986** | 124/180 (124, 0) | **295** | **0.296** | **0.414** |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `clip4` | `@0.70` | 1757/1800 | **0.5376** | **0.5986** | **98/180 (98, 0)** | 39 | **0.715** | **0.618** |
| `+ --temporal-confidence` (`--crop-track-crops 1`, closed-loop) | `clip4` | `@0.75` | 1757/1800 | **0.5376** | **0.5986** | **92/180 (92, 0)** | 30 | 0.754 | **0.609** |

Key takeaways from the production `--conf 0.25` holdout runs (`5` total passes, `propose_ms = 0.73–0.82 ms`,
`merge_ms = 0.02–0.07 ms`, negligible host temporal filter overhead):

- **Closed-loop guidance (`--crop-track-crops 1`, `active_predictions()` → causal `CropTrackHint`) + temporal
  confidence** delivers large, consistent gains across every split: `primary3` rises from `0.4712` to **`0.5934`
  Ball AP50** (`+0.1222`) and `0.5163` to **`0.6845` NWD50** (`+0.1682`), reaching **`399/540` (`73.9%` recall;
  `38/42 = 90.5%` OOR)** at `@0.25` while cutting false positives by `38.1%` (`1,282 → 794`), and **`307/540` at
  `75` FP (`80.4%` precision, `F1 = 0.666`)** at val-frozen `@0.75` (`+64` hits and `-44.0%` FP vs. adaptive crops
  alone at `@0.75`, and `+46` hits / `-57.2%` FP at `@0.70`: `326/540`, `101` FP, `F1 = 0.674`).
- **Untouched `clip4`** shows the same direction: Ball AP50 rises from `0.5114` to **`0.5376`** (`NWD50`
  `0.5698 → 0.5986`), `@0.25` cuts false positives by `35.3%` (`456 → 295`, `F1` `0.339 → 0.414`), `@0.70` gains
  `+17` hits (`81 → 98/180`) at identical `39` FP (`F1` `0.540 → 0.618`), and val-frozen `@0.75` gains `+25` hits
  (`67 → 92/180`, `30` FP, `75.4%` precision, `F1 = 0.609`).
- **Ablating track-prior crops (`--crop-track-crops 0`)** confirms that both components matter: post-merge
  temporal confidence alone lifts `primary3` Ball AP50 (`0.4712 → 0.5135`) and `@0.75` F1 (`0.530 → 0.589`), while
  closing the loop with confirmed moving `active_predictions()` adds another `+0.0799` AP50 on `primary3` and
  `+0.1276` AP50 on `clip4` (where pure-motion crops miss low-contrast intervals without track continuity).
- **Remaining gap:** At `K=4` (`5` total passes vs. the `55`-pass dual-pass tiled workaround — 11× fewer detector
  passes), `@0.25` recall (`399/540`, `124/180`) approaches but still trails the exhaustive workaround (`421/540`,
  `142/180`) while high-precision `@0.75` reaches `307/540` (`80.4%` prec) / `92/180` (`75.4%` prec), so issue
  #1131 remains open.

## Sub-stride assignment & `dfl_margin` ablations at native `320×96` (negative result)

To test whether sub-stride assignment and focal/MAL classification controls alone can recover the `320×96`
overview basketball without high-resolution cropping, we fine-tuned `court.folo` (`folo-omni-n`, `320×96`,
`context_len = 3`, single-pass native overview on `320×96` court-ROI crops `[384, 3456) × [648, 1368)` from
TeamTrack Q2 clips `Q2_side_{0-30,60-90,120-150,210-240}`) for `6` epochs (`536` optimizer steps, `batch = 8`,
default cosine `lr = 3e-4`, `seed = 0`, GPU AMP + tensor cores, `--subcell-weight 1.0`, unchanged Omni default
`--box-nwd-weight 0.5 --tal-nwd-weight 0.5 --min-box-size 16`, `--no-val` so `best.folo` selects the lowest
epoch `train_loss.total`: epoch `1` for `pr2_6ep_ctrl` and epoch `6` for `pr2_6ep_dfl3_mal2` and
`pr2_6ep_cand`). Each `best.folo` was evaluated with `folo omni detect --frames <320x96_roi_frames>
--predictive-fusion on --no-anticipate --no-reward-done --conf 0.001 --max-det 300 --json`, reprojected from
`[0, 320) × [0, 96)` back onto court ROI `[384, 3456) × [648, 1368)` in `3840×2160` source coordinates, and
scored against all original unclipped labels at `#1131`'s circular `38.4 px` center radius (`@0.25`):

| Run (`320×96` native, 1 pass, 6 ep Q2 fine-tune from `court.folo`; default `box/tal_nwd=0.5/0.5`, `subcell=1.0`) | Split | Transfer | Player AP50 / Ctr (`@0.25`) | Ball NWD50 (`76.8`) | Ball Ctr (`@0.25`) | Ball FP (`@0.25`) | Ball Prec | Ball Any-Conf Ctr | Peak Ball Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `court.folo` zero-shot ref | `val` | — | 0.9196 / 1756/1800 | 0.0009 | 0/180 | 0 | — | 23/180 | 0.172 |
| `pr2_6ep_ctrl` (defaults: `dfl_margin=0`, `stal=0`, `mal=0`) | `val` | 378/378 | 0.9141 / 1748/1800 | 0.0004 | 0/180 | 0 | — | 24/180 | 0.158 |
| `pr2_6ep_dfl3_mal2` (`--dfl-margin 3 --mal-gamma 2`) | `val` | 366/378 | 0.9134 / 1771/1800 | 0.0014 | 1/180 | 15 | 0.063 | 14/180 | 0.414 |
| `pr2_6ep_cand` (`--dfl-margin 3 --stal-min-px 12 --mal-gamma 2`) | `val` | 366/378 | 0.9001 / 1773/1800 | 0.0011 | 7/180 | 152 | 0.044 | 43/180 | 0.464 |
| `court.folo` zero-shot ref | `primary3` | — | 0.9145 / 5150/5400 | 0.0065 | 0/540 | 0 | — | 77/540 | 0.228 |
| `pr2_6ep_ctrl` (defaults: `dfl_margin=0`, `stal=0`, `mal=0`) | `primary3` | 378/378 | 0.9110 / 5134/5400 | 0.0015 | 0/540 | 0 | — | 83/540 | 0.232 |
| `pr2_6ep_dfl3_mal2` (`--dfl-margin 3 --mal-gamma 2`) | `primary3` | 366/378 | 0.9055 / 5264/5400 | 0.0013 | 2/540 | 72 | 0.027 | 59/540 | 0.537 |
| `pr2_6ep_cand` (`--dfl-margin 3 --stal-min-px 12 --mal-gamma 2`) | `primary3` | 366/378 | 0.8983 / 5263/5400 | 0.0014 | 11/540 | 520 | 0.021 | 115/540 | 0.574 |
| `court.folo` zero-shot ref | `clip4` | — | 0.9419 / 1759/1800 | 0.0004 | 0/180 | 0 | — | 24/180 | 0.220 |
| `pr2_6ep_ctrl` (defaults: `dfl_margin=0`, `stal=0`, `mal=0`) | `clip4` | 378/378 | 0.9413 / 1750/1800 | 0.0003 | 0/180 | 0 | — | 26/180 | 0.225 |
| `pr2_6ep_dfl3_mal2` (`--dfl-margin 3 --mal-gamma 2`) | `clip4` | 366/378 | 0.9362 / 1772/1800 | 0.0009 | 0/180 | 22 | 0.000 | 37/180 | 0.504 |
| `pr2_6ep_cand` (`--dfl-margin 3 --stal-min-px 12 --mal-gamma 2`) | `clip4` | 366/378 | 0.9377 / 1773/1800 | 0.0008 | 2/180 | 264 | 0.008 | 49/180 | 0.560 |

**Interpretation (negative result for the tested 6-epoch `320×96` recipes):** The transfer guard cleanly
skipped the `12` `box.{p3,p4,p5}.{out,iou_out}` tensors when changing `dfl_margin` from `0 → 3`
(`366/378 = 96.8%` loaded), and combining `--dfl-margin 3`, `--stal-min-px 12`, and `--mal-gamma 2` (with
Omni's unchanged `0.5/0.5` NWD defaults) lifted peak ball confidence (`0.232 → 0.574`) and unthresholded
center hits (`83 → 115/540`), confirming that the sub-stride assignment path operates end to end. However, at
`@0.25` these tested 6-epoch `320×96` recipes fell short, producing only **`11/540` hits at `520` false
positives (`2.1%` precision)** on `primary3` and **`2/180` at `264` false positives (`0.8%` precision)** on
untouched `clip4`, while slightly lowering player AP50 (`0.9110 → 0.8983` on `primary3`). At `~3.0×3.6 px`
effective ball resolution on a `320×96` input, these tested 6-epoch assignment recipes did not overcome the
low-resolution appearance ambiguity without higher-resolution features or crops. Accordingly, all `dfl_margin`,
STAL, NWD overrides, and focal/MAL knobs remain strictly **opt-in** with unchanged defaults, while the
adaptive-crop + causal temporal-confidence pipeline above delivers the measured 4K gains.

## Stride-4 `P2` head (`--p2-head`) ablation at native `320×96`

Using the exact same `320×96` TeamTrack Q2 court-ROI fine-tune setup from `court.folo` (`context_len = 3`,
`batch = 8`, `lr = 3e-4`, `seed = 0`, GPU AMP + tensor cores, `--subcell-weight 1.0`, unchanged defaults
`dfl_margin = 0`, `stal_min_px = 0`, `mal_gamma = 0`, `box/tal_nwd = 0.5/0.5`, `--no-val`), we enabled
`--p2-head` (`[4, 8, 16, 32]` current-frame strides, keeping `FuturePyramid` at `[8, 16, 32]`). Transfer
loaded all `378/407` (`92.9%`) existing `court.folo` tensors and initialized the `29` new P2 neck + head
tensors. Over `5` completed epochs (`446` optimizer steps), `best.folo` selected epoch `3` (`267` steps,
lowest `train_loss.total = 0.4146`) and was evaluated with the exact same `folo omni detect --conf 0.001` →
`3840×2160` source-coordinate `38.4 px` protocol alongside both zero-shot `court.folo` and the P2-off Q2
fine-tune control `pr2_6ep_ctrl` (`best.folo` at epoch 1 / step 87, lowest `train_loss.total = 0.3462`):

| Run (`320×96` native, 1 pass, Q2 fine-tune from `court.folo`) | Split | Transfer | Player AP50 / Ctr (`@0.25`) | Ball NWD50 (`76.8`) | Ball Ctr (`@0.25`) | Ball FP (`@0.25`) | Ball Prec | Ball Any-Conf Ctr | Peak Ball Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `court.folo` zero-shot ref (`[8,16,32]`) | `val` | — | 0.9196 / 1756/1800 | 0.0009 | 0/180 | 0 | — | 23/180 (12.8%) | 0.172 |
| `pr2_6ep_ctrl` (`p2_head=false`, ep 1 best) | `val` | 378/378 | 0.9141 / 1748/1800 | 0.0004 | 0/180 | 0 | — | 24/180 (13.3%) | 0.158 |
| `pr3_ep3_best` (`--p2-head`, `[4,8,16,32]`, ep 3) | `val` | 378/407 | 0.9178 / 1760/1800 | 0.0168 | 0/180 | 13 | 0.000 | **104/180 (57.8%)** | 0.307 |
| `court.folo` zero-shot ref (`[8,16,32]`) | `primary3` | — | 0.9145 / 5150/5400 | 0.0065 | 0/540 | 0 | — | 77/540 (14.3%) | 0.228 |
| `pr2_6ep_ctrl` (`p2_head=false`, ep 1 best) | `primary3` | 378/378 | 0.9110 / 5134/5400 | 0.0015 | 0/540 | 0 | — | 83/540 (15.4%) | 0.232 |
| `pr3_ep3_best` (`--p2-head`, `[4,8,16,32]`, ep 3) | `primary3` | 378/407 | **0.9161** / 5163/5400 | 0.0064 | 1/540 | 53 | 0.019 | **271/540 (50.2%)** | 0.451 |
| `court.folo` zero-shot ref (`[8,16,32]`) | `clip4` | — | 0.9419 / 1759/1800 | 0.0004 | 0/180 | 0 | — | 24/180 (13.3%) | 0.220 |
| `pr2_6ep_ctrl` (`p2_head=false`, ep 1 best) | `clip4` | 378/378 | 0.9413 / 1750/1800 | 0.0003 | 0/180 | 0 | — | 26/180 (14.4%) | 0.225 |
| `pr3_ep3_best` (`--p2-head`, `[4,8,16,32]`, ep 3) | `clip4` | 378/407 | **0.9456** / 1762/1800 | 0.0077 | 0/180 | 9 | 0.000 | **106/180 (58.9%)** | 0.341 |

**Interpretation (observed unthresholded lift, negative `@0.25` result alone on `320×96`):** Relative to both
zero-shot `court.folo` and the P2-off Q2 fine-tune control `pr2_6ep_ctrl`, the 3-epoch `--p2-head` fine-tune
preserved or slightly improved player AP50 (`0.9145 → 0.9161` on `primary3`, `0.9419 → 0.9456` on `clip4`)
and yielded **`3.3×–4.5×`** higher unthresholded ball center recall across every split (`23–24 → 104/180` on
`val`, `77–83 → 271/540` on `primary3`, `24–26 → 106/180` on `clip4`, and `18×–19×` `NWD50(76.8)` vs.
`court.folo` on `val` / `clip4`). Note that `pr2_6ep_ctrl` selected epoch 1 under lowest-train-loss selection
and per-level hit attribution (`P2` vs. `P3–P5`) was not logged separately, so this lift is reported as an
observed result of the P2 fine-tune rather than a per-level causal breakdown. Moreover, with plain BCE over
this short `320×96` fine-tune, confidence separation remained low at `@0.25` (**`1/540` hits at `53` FP** on
`primary3` and **`0/180` at `9` FP** on `clip4`). Therefore `--p2-head` ships strictly **opt-in**
(`p2_head = false` by default, bit-identical `.folo` compatibility) for deployments with higher input
resolution or longer small-object training recipes, while the adaptive-crop + causal temporal-confidence path
provides the primary 4K small-object gain today.
