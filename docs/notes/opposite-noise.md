# Opposite-noise forecasts in World and Omni

A rollout can sample one plausible future or make a point prediction for
the next frame. The choice matters because the model sees its own answer
on the next step. FOLO offers three initializations. They use the same
checkpoint and action inputs.

| `--forecast-noise` | Initial state | Solves per frame | What enters history |
|---|---|---:|---|
| `gaussian` (default) | A fresh normal draw | 1 | One prediction |
| `zero` | All zeros | 1 | A deterministic prediction |
| `antithetic` | The draw and its negative | 2 | The mean of two raw predictions, followed by the usual output processing |

```sh
folo world eval --model arena.folo --env arena --episodes 8 --horizon 16 \
  --solver euler --denoise-steps 1 --forecast-noise antithetic --json
folo omni rollout --model court.folo --image frame.jpg --actions 0,0,0 \
  --horizon 3 --denoise-steps 1 --forecast-noise antithetic --json
```

The example checkpoints accept the indicated discrete actions. Use
`world rollout` with the same option for an interactive trajectory.
With one Euler step the pair evaluates the network twice. With four
Midpoint steps it evaluates it 16 times before accounting for classifier-free
guidance. Guidance and opposite noise have different jobs. Guidance
changes the conditioning within each evaluation. Opposite noise changes
the initial state of the entire solve.

## What cancels

Hold the frame history, action history and incoming spatial memory fixed.
Let `F(z)` be any scalar output of a full flow solve, before output
constraints. Split it into its even and odd parts.

```text
E(z) = (F(z) + F(−z)) / 2
O(z) = (F(z) − F(−z)) / 2
F(z) = E(z) + O(z)
```

For symmetric noise and finite second moments, the odd part has mean
zero and zero covariance with the even part. The paired estimate keeps
the same one-step expectation as a single sample. It removes exactly the
variance of the odd part in real arithmetic. A mean of two independent
samples also preserves the expectation and halves the variance.
The opposite pair has lower variance than that independent mean only
when `Cov(F(z), F(−z)) < 0`. For an affine solve the pair equals `F(0)`.
For a nonlinear solve the even terms can make those two predictions
different.

These statements apply to fixed inputs before clamping. They do not
guarantee better images, object detections or decisions after the next
state update. An average of incompatible motion hypotheses can blur
objects. To explore multiple futures, keep separate branches. For
background, see [Jia et al., Antithetic Noise in Diffusion Models](https://arxiv.org/abs/2506.06185).
FOLO applies the pairing to a full recurrent transition and the features
used by its future detector.

## Where the trajectories meet

1. Draw one tensor `z`. Start the two solves at `z` and `−z`. Both read
   the same history and previous memory. World can share the action, time
   and context terms. Omni also prepares the visual prior once. The
   candidate and its velocity remain local to each trajectory.
2. Finish both integrations before averaging the state. Combine raw pixel or latent
   endpoints, symlog rewards, termination logits and next spatial memory
   component by component. A missing head must be missing on both
   trajectories. Paired tensors must agree on shape, device and dtype or the
   operation fails. F16 inputs are added in F32 and rounded once on
   output. When either F32 magnitude exceeds half the maximum finite value,
   halve both before addition. Otherwise add before halving to preserve tiny
   contributions on devices with gradual underflow.
3. In Omni each trajectory also produces the requested future maps at
   its usual conditioned evaluation. Average corresponding `f3`, `f4`
   and `f5` tensors and run the detection head on the resulting pyramid.
   Each detection comes from one joint readout. The two trajectories
   never exchange decoded boxes. Streaming detection also uses this pair
   for its speculative null-action prior, including one-step Euler and Heun.
   An observed action still uses the ordinary deterministic transition.
4. Apply the ordinary clamp and optional [local RGB feedback](../WORLD.md#local-rgb-feedback)
   once. Advance frame history and memory once. In a latent rollout the
   codec decodes the mean latent when a display frame is requested.
   Inverting symlog or computing termination probabilities happens
   after the mean. The raw diagnostic is the mean before these operations.

In Rust use `SampleConfig::new(OdeSolver::Euler, 1).with_antithetic_mean(true)`.
The sampler rejects simultaneous `deterministic_init` and `antithetic_mean`.
Calls that accept `z0` explicitly use that supplied tensor and its negative
when averaging is on. Existing serialized configs default to the old
behavior and omit the disabled field. Exhaustive Rust struct literals
must add `antithetic_mean: false` or use a constructor.

Omni already supports using opposite noise for **two separate futures**.
Combining that strategy with averaging inside each branch would give
both branches the same pair and collapse diversity. With more than one
future, the multi-future and diverse rollout APIs reject pairing across
branches when averaging is enabled. Independent branches remain available.

## Opposite starts on the GPU

For one World forecast, treat the initial state as two rows `X₀ = [z, −z]`.
Apply the same integration rule to both rows. For Euler this is
`Xᵢ₊₁ = Xᵢ + Δt V(Xᵢ, tᵢ, history, action, memory)`. Every row sees
the same history, action and incoming memory. Each keeps its own velocity.
Averaging the states after each step would discard the variance that a
nonlinear later step can turn into a change in the mean.

At each flow time the sampler computes one fused condition and copies it
to both rows before the FiLM or AdaLN projections. Each stem runs on its
own input. The expensive backbone blocks operate on both rows together.
The memory cell and the UNet output projection keep their original batch
size to preserve reduction order. The last evaluation runs each reward
and termination head separately and averages the two outputs and the two
next memories. They have no effect on the remaining integration. Only
after the final update does the sampler average the two raw frames.
Pixel feedback or latent decoding then runs once.

This path uses [World's two-lane batch](../WORLD.md#factored-ode-sampling)
on a GPU, in a native no-grad solve of at most eight steps with a single
input and no classifier-free guidance. It covers the Nano UNet on 64×64
grids from model spec 2 onward, and DiT with patch size at most 4,
at most 256 tokens and width at most 512. It holds two sets of backbone
activations at once. A guided solve uses the lanes for conditioned and
null actions instead. Other World layouts, custom routers, differentiable
calls and CPU keep both solves in sequence. For FOLO-Omni, eligible
single-batch unguided native GPU solves (`num_steps <= 8`, operating grid
`H_op * W_op <= 512 * 512` in F16/AMP or `<= 128 * 128` in F32) also batch `[z, -z]` across the hoisted
dynamics UNet backbone and `FuturePyramidAdapter` while keeping
`SpatialMemoryCell`, `MemoryWriteGate`, `OmniRewardDoneHead` and `out_conv`
at batch size 1 to preserve reduction order; see
[Mean forecast from opposite noise](../OMNI.md#mean-forecast-from-opposite-noise).

### Opposite-start timings

Trained Pong UNet and Shooter DiT, 64×64, RTX 4080 SUPER on Vulkan.
Both versions use the same two opposite starts. The control is the
sequential path at `6fab84f67` with only the updated benchmark applied.
The paired path is `82913ee65`. These were pre-merge builds with RGB
correction off. The [checkpoint table](#checkpoint-identity) gives
the hashes. Each run uses simulator seed 2316 and sampler seed 32.
The actions cycle through the discrete choices. Midpoint uses a context
noise level of 0.12. Timings were measured alongside background compilation on separate
CPU cores.

| Game | Storage | Solver | Sequential ms | Together ms | Speedup | Traced operations |
|---|---|---|---:|---:|---:|---:|
| Pong | F32 | Euler × 1 | 2.1490 | 1.7700 | 1.21× | 399 → 310 |
| Pong | F32 | Euler × 2 | 3.6755 | 3.0070 | 1.22× | 652 → 466 |
| Pong | F32 | Midpoint × 2 | 6.8995 | 5.4690 | 1.26× | 1156 → 776 |
| Shooter | F32 | Euler × 1 | 2.6710 | 1.8845 | 1.42× | 369 → 278 |
| Shooter | F32 | Euler × 2 | 4.5380 | 3.1340 | 1.45× | 610 → 422 |
| Shooter | F32 | Midpoint × 2 | 8.8340 | 5.9005 | 1.50× | 1090 → 708 |
| Pong | F16 | Euler × 1 | 2.0865 | 1.6975 | 1.23× | 381 → 292 |
| Pong | F16 | Euler × 2 | 3.8390 | 2.9380 | 1.31× | 634 → 448 |
| Pong | F16 | Midpoint × 2 | 6.9120 | 5.3590 | 1.29× | 1138 → 758 |
| Shooter | F16 | Euler × 1 | 2.5685 | 1.9195 | 1.34× | 349 → 258 |
| Shooter | F16 | Euler × 2 | 4.4725 | 3.0965 | 1.44× | 590 → 402 |
| Shooter | F16 | Midpoint × 2 | 8.4235 | 5.7160 | 1.47× | 1070 → 688 |

Each entry is the median of six runs with the order alternating. Each run
reports the median of seven synchronized 16-step sequences, all 112 steps
replaying the recorded plan. Speedup divides the two column medians.
The paired path was faster in all 72 comparisons. All 72 fingerprints
matched over the 16 frames, raw endpoints, rewards, termination logits
and recurrent memory when present. Additional single comparisons on
Arena and Breakout gave 1.07× to 1.41× and matched all 12 fingerprints.
Each comparison uses the same trajectory again for timing. These are
speed and parity checks on one device and seed, separate from the
[quality experiment](#controlled-world-rollouts).

```sh
FOLO_BENCH_OPPOSITE=1 FOLO_BENCH_GAMES=1 \
FOLO_BENCH_UNET="$PONG" FOLO_BENCH_DIT="$SHOOTER" \
cargo bench -p folo-world --bench guided
```

To reproduce the control in a separate checkout at the parent revision,
copy only `crates/folo-world/benches/guided.rs` from the newer tree.
Set `FOLO_BENCH_GAME=arena` or `breakout` and supply the corresponding
UNet for the other games. Omit `FOLO_BENCH_OPPOSITE` for the ordinary
and guided single-start cases.

### Averaging on the GPU

World and Omni can now average each pair of contiguous output tensors
in [one GPU dispatch](../GPU.md#forecast-midpoints). This happens after
both trajectories finish and before any clamp, RGB correction or decode.
It also works on the outputs of two sequential solves. It leaves the
number of model evaluations unchanged.

We isolated the change on the RTX 4080 SUPER by repeating the guided
benchmark command above with opposite starts already batched in both
builds. Compare to the [batched solver](https://github.com/himent12/folo/pull/1188)
using the same weights, drivers and arguments. Each entry is a median
in ms per step with the same alternating order, seven sequences per
run and 112 timed replays per run as above. A win means a shorter time
in that pair.

| Game | Storage | Solver | Composite | One dispatch per pair | Ratio | Wins |
|---|---|---|---:|---:|---:|---:|
| Pong | F32 | Euler × 1 | 2.0560 | 2.0160 | 1.020× | 2/6 |
| Pong | F32 | Euler × 2 | 3.6750 | 3.6070 | 1.019× | 6/6 |
| Pong | F32 | Midpoint × 2 | 6.7395 | 6.6545 | 1.013× | 6/6 |
| Shooter | F32 | Euler × 1 | 2.3800 | 2.2080 | 1.078× | 6/6 |
| Shooter | F32 | Euler × 2 | 3.8735 | 3.7955 | 1.021× | 6/6 |
| Shooter | F32 | Midpoint × 2 | 7.1280 | 7.0025 | 1.018× | 5/6 |
| Pong | F16 | Euler × 1 | 2.1445 | 2.0920 | 1.025× | 4/6 |
| Pong | F16 | Euler × 2 | 3.6435 | 3.5920 | 1.014× | 5/6 |
| Pong | F16 | Midpoint × 2 | 6.6735 | 6.5210 | 1.023× | 6/6 |
| Shooter | F16 | Euler × 1 | 2.3465 | 2.2380 | 1.048× | 6/6 |
| Shooter | F16 | Euler × 2 | 3.7980 | 3.7890 | 1.002× | 3/6 |
| Shooter | F16 | Midpoint × 2 | 6.7840 | 6.7350 | 1.007× | 4/6 |

All 72 rollout fingerprints matched. For one-step Euler, traced operations
fell from 310 to 266 on Pong and 278 to 234 on Shooter in F32. In F16 they
fell from 292 to 276 and 258 to 242. One-step latency fell in 18 of 24
pairs. The four ratios of median times ranged from 1.020× to 1.078×.
The longer solves ranged from 1.002× to 1.023×, with 41 wins in
48 pairs. Additional one-step checks on Arena and Breakout matched
all eight fingerprints and were faster in 5 of eight runs.
The averaging step is a small part of an entire solve.

For the Omni F32 comparison, run the [camera commands](#reproduce-the-omni-comparison)
with one Euler step, opposite starts and `OMNI_TIME_PAIRS=15` on each
of the six clips separately. Alternate build order by clip. Each mode
gets 90 timed replays per clip. Here both builds use Omni's sequential
solves. The reference predates the World-only batching change and has
the same Omni sampler as the control above.

| Camera | Learned motion | Composite ms | Fused ms | Faster clips |
|---|---|---:|---:|---:|
| Court | Off | 6.862 | 6.769 | 5/6 |
| Court | On | 6.836 | 6.774 | 6/6 |
| Widefit | Off | 17.369 | 17.722 | 2/6 |
| Widefit | On | 17.777 | 17.219 | 5/6 |

These are medians over different clips. Use `OMNI_MOTION=1` to select
learned feedback in the second column of each benchmark run. Court's
recorded frame metrics agreed exactly. Maximum per-frame PSNR change on
Widefit was 0.000023 dB or less, also seen on a repeat of the reference
build. The fused operation saves dispatches in each case. End-to-end
speed depends on the workload.

## Controlled World rollouts

Use the four trained [game checkpoints](../WORLD.md#cpu-game-rollouts)
with the same weights for all methods. Use GPU F32, discrete actions,
64 × 64 pixels, uniform time, no guidance or color feedback and zero
context noise. Each rollout uses real frames only at reset. The recorded
future observations are reserved for scoring.

We fixed the method, seed ranges, models, horizon and primary comparison
before the evaluation. The base reset seeds are 876042, 970193 and
362186. For each seed and game, collect the first 48 complete 16-step
windows with the benchmark's deterministic action and warm-up schedule.
This gives 576 paired windows. Windows ending before all 16 steps are
ineligible. The termination metric therefore has a restricted population.

The five methods are a one-step Gaussian solve, a one-step opposite
pair, two independent one-step solves with the same averaging logic, a
one-step zero start and one Gaussian trajectory with **two** Euler steps.
The independent and two-step controls have the same number of velocity
evaluations as the opposite pair. The first noise tensor is shared across
all stochastic methods for the same reset and step. An independent
second draw uses a seed offset of 2³².

The primary statistic averages per-frame PSNR over the 16 steps, then
over windows and equally over games. PSNR uses float RGB in [−1, 1] and
a peak-to-peak range of two. SSIM uses valid 7 × 7 windows per channel.
For moving-pixel PSNR, pool squared errors over pixels with an absolute
ground-truth change above 0.1 in any channel. Temporal error measures
mean absolute error in frame differences. The scorer resamples whole
windows within each game, preserving all five treatments, for 10,000
paired bootstrap draws. Intervals describe reset variation on these
specific games and checkpoints.

### Frame quality and decision heads

The opposite pair improved mean PSNR by **0.230 dB** over one
Gaussian draw. Its advantage over two independent draws was
+0.033 dB with a 95% interval of −0.047 to +0.115 dB. For the same number of
network evaluations, that interval includes zero. Independent draws led on
Breakout and Pong. Zero initialization gave the highest Shooter PSNR
and the best macro moving-pixel PSNR at the cost of one solve.

| Game | Gaussian | Zero | Two Euler steps | Independent mean | Opposite mean | 95% interval for opposite − Gaussian | Opposite wins |
|---|---:|---:|---:|---:|---:|---|---:|
| Arena | 24.894 | 24.608 | 23.719 | 25.081 | 25.192 | +0.193 to +0.407 | 102 / 144 |
| Breakout | 34.073 | 34.282 | 33.256 | 34.368 | 34.300 | −0.131 to +0.576 | 78 / 144 |
| Pong | 28.305 | 27.980 | 27.500 | 28.466 | 28.382 | −0.103 to +0.250 | 82 / 144 |
| Shooter | 23.573 | 24.486 | 23.453 | 23.721 | 23.893 | +0.239 to +0.401 | 114 / 144 |
| Mean | 27.711 | 27.839 | 26.982 | 27.909 | 27.942 | +0.124 to +0.333 | 376 / 576 |

Scores and differences are in dB. Each game has 144 windows. The macro
intervals for the opposite pair against zero and against a single
two-step trajectory were +0.021 to +0.183 and +0.782 to +1.141 dB.
The comparisons per game are descriptive, without a multiple-test correction.

| Initialization | Step 1 dB | SSIM | Moving dB | Temporal MAE | Reward MAE | Brier | Predicted ends | Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 39.853 | 0.89662 | 12.554 | 0.02052 | 0.05633 | 0.00579 | 59 | 7 |
| Zero | 39.948 | 0.90141 | 12.791 | 0.01913 | 0.05535 | 0.00620 | 64 | 7 |
| Two Euler steps | 39.602 | 0.89679 | 12.111 | 0.02064 | 0.05557 | 0.00511 | 48 | 5 |
| Independent mean | 40.131 | 0.89948 | 12.674 | 0.01955 | 0.05555 | 0.00666 | 69 | 8 |
| Opposite mean | 40.316 | 0.90123 | 12.686 | 0.01914 | 0.05535 | 0.00576 | 60 | 7 |

Higher is better for PSNR and SSIM. Lower is better for MAE and the
Brier score. Average the moving-pixel dB values equally across the
four games after pooling within each game. For rewards, invert symlog
before computing the error. For termination, use the probability of the
end class from the two logits. Count an end when its logit exceeds the
running logit. Among 9,216 scored steps only 11 are true endings. Both the
single Gaussian and the opposite pair detect 7 of them. These trials
support a pixel-quality comparison. They cannot establish better
gameplay or a reliable change in termination accuracy.

### Reproduce the World comparison

Run the following in a clean checkout with the specified weights.
Keep a single GPU adapter and F32. The benchmark runs eager controls
so that both mean estimators can use the same raw endpoint operation.
The CSV names below use the simulator name and the first reset seed.

```sh
# Set ARENA, BREAKOUT, PONG and SHOOTER to the corresponding local checkpoints.
export FOLO_BENCH_CONTROLS=1
for game in arena breakout pong shooter; do
  unset FOLO_BENCH_DIT FOLO_BENCH_UNET
  case "$game" in
    arena)    export FOLO_BENCH_UNET="$ARENA" ;;
    breakout) export FOLO_BENCH_UNET="$BREAKOUT" ;;
    pong)     export FOLO_BENCH_UNET="$PONG" ;;
    shooter)  export FOLO_BENCH_DIT="$SHOOTER" ;;
  esac
  for seed in 876042 970193 362186; do
    FOLO_BENCH_GAME=$game FOLO_BENCH_SEED=$seed \
      cargo bench -p folo-world --bench feedback > "$game-$seed.csv"
  done
done
python bench/forecast_controls.py --game arena arena-*.csv \
  --game breakout breakout-*.csv --game pong pong-*.csv \
  --game shooter shooter-*.csv
unset FOLO_BENCH_CONTROLS FOLO_BENCH_DIT FOLO_BENCH_UNET
```

Start in a clean directory for the CSV files. Leave `FOLO_BENCH_CPU`,
`FOLO_BENCH_CPU_CHECK` and `FOLO_BENCH_DATA` unset. The Python scorer
requires NumPy. In the CSV, `raw`, `rawmean`, `indraw`, `zero` and `two`
mean one draw, opposite pair, independent pair, zero and two Euler
steps respectively. The scorer checks seed coverage and reference counts
and resamples with NumPy seed 2316.

## Controlled Omni rollouts

We used the two [TeamTrack camera checkpoints](../OMNI.md#feedback-in-omni-rollouts)
trained on Q2. The six evaluation clips below use the same camera and venue.
They are separate from the earlier RGB feedback and forecast filter tests.
We fixed the clips, stride, comparison and metrics before scoring. Change
only the initialization or number of Euler steps. The measurements use one
F32 stream on an RTX 4080 SUPER with Vulkan. The two resolutions are 320 × 96
and 640 × 192. Feed three real frames and zero actions, then forecast six
frames without another observation or classifier-free guidance.

Take the first 180 available samples at stride five from frame zero.
Crop to 3072 × 720 at (384, 648) and scale by area. Use all complete,
non-overlapping nine-frame windows. Each Q1 clip provides 16 windows
and each Q4 clip provides 20, or 112 windows per model. Reset with seed
8100 plus the zero-based window index within each clip. Score the mean
per-frame PSNR over all windows and all six leads. The primary comparison
is against one Gaussian draw with one Euler step, RGB correction off.

| Clip | Opposite − Gaussian, 320 px (dB) | Opposite − Gaussian, 640 px (dB) |
|---|---:|---:|
| `Q1_side_30-60` | +0.048 | +0.041 |
| `Q1_side_90-120` | +0.037 | +0.031 |
| `Q4_side_210-240` | +0.059 | +0.037 |
| `Q4_side_330-360` | +0.103 | +0.073 |
| `Q4_side_450-480` | +0.067 | +0.043 |
| `Q4_side_570-600` | +0.089 | +0.056 |
| All windows | +0.069 | +0.048 |

The gain in mean PSNR was small but positive on all six clips at both
resolutions. The opposite pair won 97 and 98
of 112 windows respectively. It took about 1.62× and
1.80× as long. Those ratios matter when deciding
whether to spend the second solve. They exclude box decoding.
The windows share footage, so these observations cannot establish
transfer to another venue.

| Width | Start | Mean PSNR | With RGB feedback | Moving dB | Temporal MAE | ms/frame |
|---:|---|---:|---:|---:|---:|---:|
| 320 | Gaussian | 28.856 | 28.979 | 16.324 | 0.01886 | 4.70 |
| 320 | Zero | 28.725 | 28.859 | 16.299 | 0.01910 | 4.69 |
| 320 | Two steps | 28.748 | 28.864 | 16.290 | 0.01908 | 7.41 |
| 320 | Opposite | 28.925 | 29.036 | 16.360 | 0.01845 | 7.62 |
| 640 | Gaussian | 27.789 | 27.819 | 15.620 | 0.02198 | 11.35 |
| 640 | Zero | 27.696 | 27.738 | 15.616 | 0.02223 | 11.34 |
| 640 | Two steps | 27.401 | 27.451 | 15.367 | 0.02307 | 20.54 |
| 640 | Opposite | 27.836 | 27.857 | 15.651 | 0.02168 | 20.44 |

Only the fourth column uses [color feedback](../WORLD.md#local-rgb-feedback).
Time the two RGB settings in alternating order over five pairs of
six-frame windows per clip after a warm-up pair. Synchronize the device
around each window. Take the median per clip then the median over six
clips. The GPU plan replayed on every timed step. Timing excludes reset,
image readback and scoring.

### PSNR by forecast step

| Width | Start | 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 320 | Gaussian | 32.62 | 30.19 | 28.77 | 27.80 | 27.11 | 26.64 |
| 320 | Zero | 32.63 | 30.13 | 28.63 | 27.62 | 26.91 | 26.42 |
| 320 | Two steps | 32.46 | 30.05 | 28.66 | 27.71 | 27.04 | 26.56 |
| 320 | Opposite | 32.71 | 30.27 | 28.84 | 27.87 | 27.17 | 26.69 |
| 640 | Gaussian | 31.51 | 29.16 | 27.74 | 26.76 | 26.04 | 25.52 |
| 640 | Zero | 31.55 | 29.13 | 27.64 | 26.62 | 25.87 | 25.36 |
| 640 | Two steps | 31.01 | 28.72 | 27.35 | 26.40 | 25.71 | 25.22 |
| 640 | Opposite | 31.58 | 29.22 | 27.79 | 26.80 | 26.07 | 25.56 |

### Future detection

Score raw boxes on leads two to six, with RGB correction and
[box filtering](../OMNI.md#forecast-box-refinement) disabled.
Each comparison uses 560 frames, confidence strictly above 0.001
and the same 11 annotated tracks per frame. Use COCOeval with up
to 100 detections per class per frame. AP averages the player and
ball categories across IoU thresholds 0.50 through 0.95. All AP
values are in points.

| Width | Start | AP | AP50 | Player AP50 | Ball AP50 |
|---:|---|---:|---:|---:|---:|
| 320 | Gaussian | 5.315 | 18.399 | 36.798 | 0.000 |
| 320 | Zero | 5.261 | 18.407 | 36.814 | 0.000 |
| 320 | Two steps | 5.104 | 17.983 | 35.966 | 0.000 |
| 320 | Opposite | 5.449 | 19.040 | 38.080 | 0.000 |
| 640 | Gaussian | 7.056 | 21.401 | 42.767 | 0.035 |
| 640 | Zero | 6.524 | 20.837 | 41.668 | 0.006 |
| 640 | Two steps | 6.524 | 20.732 | 41.461 | 0.003 |
| 640 | Opposite | 7.027 | 21.605 | 43.208 | 0.002 |

Player AP50 improved at both resolutions. Overall AP improved at 320
and fell slightly at 640. Both models missed most tiny balls.
The more expensive setting offers no general guarantee of better detection.

### Reproduce the Omni comparison

Use [the video recipe](../OMNI.md#feedback-in-omni-rollouts) for the
listed clips. For each checkpoint and clip, choose four fresh output
prefixes. Leave `OMNI_CPU`, `OMNI_ZERO_INIT` and `OMNI_ANTITHETIC`
unset unless enabling the corresponding option. The benchmark tests
presence, so setting a variable to `0` still enables it.

```sh
# Set OMNI_WEIGHTS and OMNI_RGB for the model and clip, and OUT to a fresh prefix.
export OMNI_WEIGHTS OMNI_RGB OMNI_HORIZON=6 OMNI_TIME_PAIRS=5
forecast() {
  name=$1
  shift
  env "$@" OMNI_BOXES="$OUT-$name.jsonl" \
    cargo bench -p folo-omni --bench color_feedback > "$OUT-$name.csv"
}
forecast one  OMNI_STEPS=1
forecast zero OMNI_STEPS=1 OMNI_ZERO_INIT=1
forecast two  OMNI_STEPS=2
forecast anti OMNI_STEPS=1 OMNI_ANTITHETIC=1
```

Pool all six CSVs of one method and width with `python bench/rollouts.py`.
For the per-step numbers, group rows with `feedback=false` by the
zero-based column `j`. For detections, use the
[forecast replay and scorer](../OMNI.md#reproducing-the-comparison)
for all six JSONL files in the order shown above. Read the `pooled.raw`
entry. This bypasses any correction from the box filter.

## Checkpoint identity

All measurements used local trained weights. To check an exact match,
compare SHA-256 digests before replaying. Other weights can run the
same experiment but need their own evaluation.

| Checkpoint | SHA-256 |
|---|---|
| arena | `454b28eb68ffed497ec463c69f7178360380cff8571092fbb01c52c2e83d6ede` |
| breakout | `bcbffbee5c7efedd6bf13900c37f947e0c16326e723bdcf8d4f5c3427d1db447` |
| pong | `77c30fbdaa672b412d7fd1b71b5f29b9c7dfb6f9defcfb0700f70a4b0f517385` |
| shooter | `8d2dab52d848a815964d2e1fddc2f0f4c02822b4642c943dcf4aa9ed79ccdce2` |
| court | `ce5f98c4d1e5c7e56ce55b1550cb684fb69f9ffb47c5d970545e76dedf90d65e` |
| widefit | `145b17e1a2947a8e98f034623697cf2aed02bdf39f469cdd9649eb8d70dab211` |
