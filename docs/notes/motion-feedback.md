# Learned RGB feedback for World and Omni

A predicted frame becomes an input to the next prediction. A small error
in the shape of a moving object can therefore affect much more than one
frame. The optional `--motion-feedback` step looks at two time differences
and the edges in a 3 × 3 neighborhood. It chooses how much of each of
eight candidate corrections to feed back. Each pixel needs one small
network evaluation, with 664 parameters shared across every location,
step, resolution and model.

Use this mode for a **point forecast** when the priority is the next few
RGB images. The simulator results below include a small increase in mean
reward error and a larger increase in termination error on Breakout. The
test measures pointwise fidelity. It does not establish realistic samples,
better planning, or better performance on arbitrary video.

```bash
folo world eval --model arena.folo --env arena --episodes 8 --horizon 16 \
  --denoise-steps 1 --motion-feedback --json
folo omni rollout --model court.folo --image court.jpg --actions 0,0,0 \
  --horizon 3 --denoise-steps 1 --motion-feedback --json
```

The Rust setting is `SampleConfig::with_motion_feedback(true)`. Absent
fields deserialize as false and the false field is omitted on write.
Code constructing every field of a `SampleConfig` literal must add
`motion_feedback: false` to keep the previous behavior. Both RGB
corrections require clamping and a three-channel identity codec. They
are mutually exclusive. Neither changes the checkpoint or adds a trainable
parameter to the flow model.

## What repeats

1. Use the same history and action as the ordinary sampler. Solve for
   the next frame. With [opposite noise](opposite-noise.md), average the
   endpoints before applying the correction once.
2. Keep the raw endpoint for diagnostics. The current reward, termination
   logits, memory and Omni future features have already been computed.
3. Correct the clamped image using a frozen snapshot of the prediction
   and the last two RGB inputs. With only one prior frame, use it twice.
4. Return the corrected frame and advance the context with it. Subsequent
   rewards, memory and anticipated boxes can change because the next solve
   sees a different history. The first forecast's boxes are unchanged.

The readout can be applied to each output independently for display. That
control leaves subsequent context untouched. The comparison below uses
identical raw inputs in the two display branches and re-runs the model
for the feedback branch.

## The update at one pixel

Let `p` be the clamped forecast at this pixel, `q` its predecessor and
`a` the frame before that. Use RGB units in [−1, 1]. Let `E(x) = x·x / 3`
and let angle brackets denote an average over valid neighbors, including
the center. Use four samples at a corner of an ordinary image. No padding
or wraparound contributes. Define

```text
F_j = p_j − p        G_j = q_j − q        H_j = a_j − a
M   = ⟨E(q_j − p_j)⟩
N   = q_k − p        k minimizes E(q_j − p), center first, then raster order
S   = ⟨F⟩ · 0.0036 / (0.0036 + ⟨E(F)⟩)
t   = max(0, 1 − E(S − N) / 0.0144)² · 0.0025 / (0.0025 + M)
B   = S + t (N − S)
```

`B` is the displacement from the analytic color rule, before the final
clamp. Each additional direction `v` is scaled to
`d = v · r / sqrt(r² + E(v))`. The independent limits keep large edges
from dominating the learned combination.

| Direction before scaling | What the direction measures | r |
|---|---|---:|
| q − p | Return to the previous color | 0.50 |
| N | Return to the closest nearby color in the previous frame | 0.23 |
| ⟨F⟩ | Local smoothing of the prediction | 0.28 |
| ⟨G⟩ | Spatial contrast in the previous frame | 0.35 |
| q − a | Previous color velocity | 0.30 |
| ⟨G − H⟩ | Change in local contrast over time | 0.30 |
| Weighted mean of F | Smooth with weights 0.005 / (0.005 + E(F)) | 0.20 |
| Weighted mean of G − F | Restore detail with weights 0.01 / (0.01 + E(G − F) + 0.5 E(F)) | 0.25 |

The [descriptor](../../crates/folo-world/src/sampler/motion/stencil.rs)
has 32 scalar entries. It includes log RMS values, channel means, chroma,
local flatness, and the alignment between successive changes and edges.
The gains may be negative. A pixel can sharpen an edge as well as smooth
one. Write `x` for this descriptor and `g` for its eight gains.

```text
g = SiLU(x W₁ + b₁) W₂ + b₂      W₁ is 32 × 16 and W₂ is 16 × 8
u = Σᵢ gᵢ dᵢ
y = clamp(p + B + u · 0.10 / max(0.10, sqrt(E(u))), −1, 1)
```

There are 512 + 16 + 128 + 8 = 664 scalars, or 2,656 bytes in F32.
Before storage rounding, the learned output and the analytic output for
the **same** inputs differ by at most 0.10 RGB RMS per pixel because
clamping cannot increase distance. This gives no bound on divergence
over an entire rollout. A nonfinite learned update falls back to the
clamped proposal. Evaluation also inspects the raw endpoint for divergence.

The CPU snapshots the frames before distributing output strips to workers.
A [single WGSL dispatch](../../crates/folo-gpu/src/shaders/motion_feedback.wgsl)
computes the descriptors, gains and final clamp in F32, with F32 or F16
storage. It embeds the same [fixed weights](../../crates/folo-gpu/src/kernels/vision/weights.rs)
as the CPU calculation. GPU plans distinguish the two corrections and
uncorrected mode. The correction is inference-only.

## Fitting and selection

Only the readout is fitted. Frozen World and Omni models generate RGB
histories, including their own errors. Future images supply supervision.
At inference, neither the target image nor the model identity is available
to the readout. No optical flow field, extra solver call or lookup by game
or clip is needed.

The target is the displacement remaining after the analytic correction.
For pixels with strong neighborhood motion we shrink it toward zero by
up to half. The loss combines a robust RGB term, a term for change in
prediction error since the last frame, and regularizers on the update and
gains. Camera examples additionally penalize per-channel RGB and temporal
errors. The [fit and evaluation recipes](../../bench/motion/README.md)
give split membership, sampling, hyperparameters and weight digests.

We tried wider hidden layers and several mixtures of game and camera
losses. Selection used two development seeds (247019 and 518396, 36 trials
per game each) and 20 windows from `Q4_side_300-330` at both resolutions.
The final weights, seeds, clips and primary comparison were fixed before
running the tests below. The checkpoints themselves are shared between
fit and evaluation. The tests ask whether the correction works on new
resets and clips of these models.

## World rollouts

The primary test uses a single Gaussian draw, one Euler step, no guidance,
and 16 predicted steps without teacher forcing. For each of four trained
64 × 64 models, use 48 resets at each seed (337971, 485293, 951041).
The same 576 resets and action sequences appear under each method. The
opposite-noise and zero runs reuse them. All results use F32 Vulkan on
an RTX 4080 SUPER. The nine combinations use eager inference so we can
give each correction the same explicit noise.

Average per-frame PSNR over a trajectory, then average trials within
games and give each game equal weight. A moving pixel has at least one
true channel change greater than 0.1 in magnitude. Pool squared error
over those pixels within each game before converting to dB. Temporal MAE
measures the absolute error in the change since the last frame. Use
the reward and end-probability definitions from the
[World comparison](opposite-noise.md#frame-quality-and-decision-heads).

| Game | Uncorrected dB | Color dB | Motion dB | Motion SSIM | Motion minus uncorrected, moving pixels (dB) |
|---|---:|---:|---:|---:|---:|
| Arena | 25.177 | 25.251 | 25.263 | 0.9024 | +0.102 |
| Breakout | 33.923 | 34.286 | 34.352 | 0.9792 | +0.068 |
| Pong | 28.295 | 28.336 | 28.526 | 0.9572 | +0.097 |
| Shooter | 23.459 | 23.552 | 23.995 | 0.8263 | +0.237 |
| Mean | 27.714 | 27.856 | 28.034 | 0.9163 | +0.126 |

| Metric with Gaussian noise | Uncorrected | Color | Motion |
|---|---:|---:|---:|
| Step 1 PSNR (dB) | 39.902 | 40.186 | 40.589 |
| SSIM | 0.89760 | 0.90473 | 0.91627 |
| Moving PSNR (dB) | 12.517 | 12.566 | 12.643 |
| Temporal MAE | 0.02053 | 0.01838 | 0.01751 |
| Reward MAE | 0.05529 | 0.05536 | 0.05564 |
| Termination Brier score | 0.00639 | 0.00633 | 0.00732 |

Motion beats the uncorrected PSNR on 503 of 576 trajectories and color on
442. Color still has better moving-pixel PSNR on Arena and lower temporal
error on Breakout. Breakout's termination Brier score increases from
0.02078 to 0.02449. Across 9,216 steps there are only nine true endings.
All three methods identify five of them under Gaussian noise. The
uncorrected model predicts 63 endings, color predicts 62 and motion 72.

| Start | Solves | Uncorrected dB | Color dB | Motion dB | Motion gain vs uncorrected, 95% interval | Motion gain vs color, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 1 | 27.714 | 27.856 | 28.034 | +0.321 [0.284, 0.358] | +0.178 [0.142, 0.210] |
| Opposite pair | 2 | 28.022 | 28.139 | 28.303 | +0.280 [0.242, 0.317] | +0.164 [0.129, 0.197] |
| Zero | 1 | 27.861 | 28.034 | 28.270 | +0.409 [0.371, 0.451] | +0.236 [0.204, 0.271] |

Zero plus motion reaches 25.164 dB on Shooter but drops to 24.842 dB
on Arena. Compare starts on the intended workload. A fixed zero start
removes noise diversity. The intervals use 10,000 paired bootstrap
resamples of trajectories within each game, with seed 126016. They
describe these models and resets only.

## Camera rollouts

Use the [six side-view segments and crop](opposite-noise.md#controlled-omni-rollouts)
and `Q2_side_450-480` (20 additional windows) for 132 windows per model.
None of these windows trained the readout. Six clips have been used in
earlier benchmark reports, and the cameras share the venue used in fitting.
The second set uses four other views held out until the weights were frozen,
with 12 windows each. The files are `1st_fisheye_0-30`, `D_20220220_1_0000_0030`,
`F_20200220_1_0000_0030` and `Q4_top_0-30`. Start at frame zero, take
every fifth frame up to 108 samples and use this FFmpeg crop before the
same area resize as the training recipe.

```text
crop='trunc(min(iw,ih*10/3)/2)*2':'trunc(min(ih,iw*3/10)/2)*2'
```

Each window starts from three observed frames. Forecast six frames at zero
action with one Gaussian draw and one Euler step. Use seed 8100 plus window
index within each clip. Weight windows equally and resample whole clips
for intervals, keeping their windows together. Four clips provide very
limited evidence of transfer.

| Checkpoint and view | Uncorrected dB | Color dB | Motion dB | Motion gain vs uncorrected, 95% interval | Windows improved |
|---|---:|---:|---:|---:|---:|
| Court 320 × 96, side | 28.936 | 29.062 | 29.347 | +0.411 [0.377, 0.448] | 131/132 |
| Widefit 640 × 192, side | 27.851 | 27.885 | 28.085 | +0.234 [0.204, 0.267] | 130/132 |
| Court, other | 31.603 | 32.236 | 32.971 | +1.368 [0.942, 1.729] | 48/48 |
| Widefit, other | 31.604 | 32.185 | 32.611 | +1.007 [0.642, 1.266] | 48/48 |

| Checkpoint and view | Moving PSNR, uncorrected / color / motion (dB) | Temporal MAE, uncorrected / color / motion |
|---|---|---|
| Court, side | 16.368 / 16.445 / 16.640 | 0.01869 / 0.01749 / 0.01735 |
| Widefit, side | 15.626 / 15.642 / 15.769 | 0.02178 / 0.02090 / 0.02096 |
| Court, other | 17.267 / 17.317 / 17.612 | 0.01460 / 0.01194 / 0.01087 |
| Widefit, other | 16.217 / 16.202 / 16.442 | 0.01478 / 0.01285 / 0.01273 |

Widefit's temporal MAE on the side camera is slightly worse than color.
For future boxes, use only the six previously labeled segments, steps
2–6 (560 target images per checkpoint), score above 0.001 and no box
refinement. Set `OMNI_BOXES` to a fresh JSONL file per clip and mode.
Use the [forecast scorer](../OMNI.md#reproducing-the-comparison) with the
matching feedback flag and read `pooled.raw`. Box improvements can come
only from the changed history. These AP values are on the 0–100 scale.

| Model | All-class AP, uncorrected / color / motion | Player AP50, uncorrected / color / motion |
|---|---|---|
| Court | 5.315 / 5.417 / 5.761 | 36.798 / 37.467 / 39.272 |
| Widefit | 7.056 / 7.164 / 7.435 | 42.767 / 43.303 / 44.516 |

These are short forecasts on a small set of cameras. All-class AP remains
low even when the player improves. No matching box evaluation is available
for the four other views.

## Does feeding the image back help?

This control uses the GPU rollout engines with a single Gaussian draw.
Compare uncorrected frames, applying the learned correction for display
only, and the same correction propagated through context. For World,
use the first test seed (192 trajectories). For each camera, use all
132 side-view windows. Read `corrected_db` on the uncorrected branch
of the benchmark for the display-only control.

| Workload | Uncorrected dB | Display only dB | Fed back dB |
|---|---:|---:|---:|
| Four games | 27.829 | 27.976 | 28.154 |
| Court | 28.936 | 29.124 | 29.347 |
| Widefit | 27.851 | 27.948 | 28.085 |

## Cost per forecast

The extra readout executes once per completed forecast. These are warm
median milliseconds per step, alternating uncorrected and feedback runs
in the same process. Use eight pinned performance cores on an i7-14700KF
and an RTX 4080 SUPER on Vulkan. The table excludes display, metrics and
initial compilation. The GPU columns were rerun with the explicit NaN guard.
GPU timing includes synchronization at the ends
of each sequence. Small GPU changes varied in sign between runs.

| Model | CPU uncorrected | CPU motion | GPU uncorrected | GPU motion |
|---|---:|---:|---:|---:|
| Arena | 7.336 | 7.905 | 1.061 | 1.066 |
| Breakout | 7.636 | 8.096 | 1.127 | 1.122 |
| Pong | 7.308 | 7.874 | 1.204 | 1.204 |
| Shooter | 8.019 | 8.186 | 1.411 | 1.412 |
| Court | 41.537 | 43.633 | 4.304 | 4.343 |
| Widefit | 160.191 | 164.037 | 9.509 | 9.535 |

For World, keep `FOLO_BENCH_MOTION=1` and seed 337971 but unset
`FOLO_BENCH_CONTROLS` and any export paths. Each row uses one warm-up
pair followed by 21 timed pairs of 16 steps, with 336 GPU plan replays
per method. Add `FOLO_BENCH_CPU=1` for CPU timing. For Omni, set
`OMNI_MOTION=1 OMNI_TIME_PAIRS=9` for one clip per invocation.
After one warm-up pair there are nine timed pairs of six steps, or
54 replays per GPU method per clip. The GPU figures give the median of
the seven per-clip medians in each column. The CPU alternative sets
`OMNI_CPU=1` and uses the first three windows of `Q1_side_30-60`.
The small timing differences on GPU are a cost check. The CPU cost is
measurable, especially for the small game models.
