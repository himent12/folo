# Motion feedback experiments

World and Omni use the same fixed motion readout. This directory rebuilds
the readout from frozen rollouts and compares it with uncorrected frames
and the local color rule. The [model note](../../docs/notes/motion-feedback.md)
gives the equations, measurements and failure cases.

- [rows.rs](rows.rs) runs the production pixel descriptor on recorded
  forecasts. Ground truth enters only the sampling metadata and training targets.
- [train.py](train.py) fits the 664 parameters with NumPy and writes Rust source.
- [score.py](score.py) checks the paired CSV files and bootstraps PSNR differences.
  It needs only Python and NumPy.

The reference run used Python 3.12.10, NumPy 2.5.5, stable Rust and F32
inference on an RTX 4080 SUPER. See the [six local checkpoint digests](../../docs/notes/opposite-noise.md#checkpoint-identity).
The repository includes the fitted weights. Checkpoints, video and extracted
training data are separate inputs. Different checkpoints, GPU reductions or
video decoders can change the rows. Compare hashes only on identical inputs.

## Collect the training rows

Run the shell examples in Bash from the repository root. Set `OUT` to a fresh directory
on a drive with about 20 GB free in addition to the Cargo target. Set
`ARENA`, `BREAKOUT`, `PONG`, `SHOOTER`, `COURT` and `WIDEFIT` to the model
files and `VIDEO` to the directory of TeamTrack MP4s. Start without
`OMNI_*` or `FOLO_BENCH_*` overrides. Use absolute paths.

```bash
set -eu
mkdir "$OUT"
rustc --edition 2024 -O bench/motion/rows.rs -o "$OUT/rows"
game_model() {
  unset FOLO_BENCH_DIT FOLO_BENCH_UNET
  export FOLO_BENCH_GAME="$1"
  case "$1" in
    arena)    export FOLO_BENCH_UNET="$ARENA" ;;
    breakout) export FOLO_BENCH_UNET="$BREAKOUT" ;;
    pong)     export FOLO_BENCH_UNET="$PONG" ;;
    shooter)  export FOLO_BENCH_DIT="$SHOOTER" ;;
  esac
}
seeds=(319181 928402 762837 820748)
modes=(raw,rawmean,zero,raw-f,rawmean-f raw,rawmean,zero raw,rawmean,raw-f raw,zero)
for i in 0 1 2 3; do
  for game in arena breakout pong shooter; do
    game_model "$game"
    base="$OUT/temporal-$i-$game"
    FOLO_BENCH_SEED=${seeds[i]} FOLO_BENCH_MOTION_DUMP="$base.bin" \
      cargo bench -p folo-world --bench feedback > "$base.csv"
    "$OUT/rows" world "$base.bin" "$OUT/stencil-$i-$game.bin" "${modes[i]}"
  done
done
```

Each game export contains five blocks of 48 trajectories of 16 forecasts.
Each step stores the two most recent inputs, the clamped solver endpoint and
the true next frame in that order. All arrays here are little-endian
F32 in channel-first RGB order, scaled to [−1, 1]. The block order is
Gaussian, opposite-noise mean, zero, Gaussian with color feedback, and
opposite-noise mean with color feedback. The last two blocks expose the
readout to histories that have already received a correction. The row
builder takes the blocks named in `modes` for each seed in order. The third
seed uses color-corrected Gaussian histories in place of zero starts. The
fourth uses Gaussian and zero only. This selection reproduces the histories
used in the development captures without replaying discarded prototypes.

For the cameras, use the [TeamTrack video snapshot](https://huggingface.co/datasets/trackbench/teamtrack/tree/284b3fc7318da887b4eefbeb935c23f2605c4008/videos)
and FFmpeg. The reference capture used FFmpeg 9.0.2. Generate all three
starts for each of the three training segments at both resolutions.

```bash
for name in court widefit; do
  if [ "$name" = court ]; then
    export OMNI_WEIGHTS="$COURT"
    size=320:96
  else
    export OMNI_WEIGHTS="$WIDEFIT"
    size=640:192
  fi
  for t in 0 150 300; do
    export OMNI_RGB="$OUT/$name-$t.rgb"
    ffmpeg -v error -threads 2 -filter_threads 1 -nostdin -n \
      -i "$VIDEO/Q2_side_$t-$((t + 30)).mp4" -an \
      -vf "select='not(mod(n,5))',crop=3072:720:384:648,scale=$size:flags=area" \
      -frames:v 180 -fps_mode passthrough -pix_fmt rgb24 -f rawvideo "$OMNI_RGB"
    for mode in raw mean zero; do
      unset OMNI_ANTITHETIC OMNI_ZERO_INIT
      if [ "$mode" = mean ]; then export OMNI_ANTITHETIC=1; fi
      if [ "$mode" = zero ]; then export OMNI_ZERO_INIT=1; fi
      stem="$name-$t-$mode"
      OMNI_MOTION_DUMP="$OUT/$stem.bin" \
        cargo bench -p folo-omni --bench color_feedback > "$OUT/$stem.csv"
      "$OUT/rows" "$name" "$OUT/$stem.bin" "$OUT/stencil-$stem.bin"
    done
  done
done
unset OMNI_ANTITHETIC OMNI_ZERO_INIT
```

Each camera dump contains 20 windows of nine frames. The model sees three
context frames. The dump stores just the last two of those, followed by six
pairs of the forecast and the corresponding target. Each rollout starts at
seed 8100 plus the window index and uses zero actions.

## Fit and verify

The builder oversamples changing pixels using only the forecast and its
predecessor. Each row has 70 floats. Columns 0–31 hold the descriptors,
32–55 the eight RGB directions, 56–58 the displacement to truth, 59–61
the analytic correction, 62–64 the previous frame error, and 65–69 the
frame MSE, relative sampling factor, zero-based lead, trajectory index
and true motion flag. A true pixel change above 0.1 in any channel sets
the flag. None of columns 56–69 are supplied to the network.

```bash
python bench/motion/train.py "$OUT" "$OUT/weights.rs"
git diff --no-index --ignore-cr-at-eol \
  crates/folo-gpu/src/kernels/vision/weights.rs "$OUT/weights.rs"
```

Regenerating from the archived forecast arrays reproduced all 34 files,
or 17,218,913 rows before selection. A fresh Court capture also matched
byte for byte. On Pong, two fresh Vulkan runs matched exactly for the
first three starts. Some color-corrected histories differed by up to
0.00732 in [−1, 1] RGB units. Small changes can switch the nearest
color on a later step. The hashes below verify a fit on identical rows.
Fresh GPU captures may give different hashes.

The trainer uses leads 0–6 and excludes trials 40–47 of each game block.
It caps each game at 130,000 rows per seed and each camera resolution at
520,000 rows across clips and starts. Training uses seed 18731, 7,600 Adam
updates of 2,048 samples, and one BLAS thread. The export folds feature
centering and scaling into the first projection.

| Reference artifact | SHA-256 |
|---|---|
| 664 F32 values in input, hidden bias, output, output bias order | `87174f2fce3843cf9079806b21327c1793c04c55b1e0ce2a96077f4805dac666` |
| Rust source with LF endings | `1dcb3da5a89a7d440f9b62bd6b08429cc1420a12b0958c71dd6fc9738c7a8a87` |

## Score held-out rollouts

Use the same shell setup and `game_model` function. Evaluation requires
neither training rows nor Python in the model runtime.

```bash
for game in arena breakout pong shooter; do
  game_model "$game"
  for seed in 337971 485293 951041; do
    FOLO_BENCH_SEED=$seed FOLO_BENCH_CONTROLS=1 FOLO_BENCH_MOTION=1 \
      cargo bench -p folo-world --bench feedback > "$OUT/test-$game-$seed.csv"
  done
done
python bench/motion/score.py \
  --game arena "$OUT"/test-arena-*.csv --game breakout "$OUT"/test-breakout-*.csv \
  --game pong "$OUT"/test-pong-*.csv --game shooter "$OUT"/test-shooter-*.csv
```

For one camera checkpoint, set `OMNI_WEIGHTS` and `OMNI_RGB` for each
[held-out clip](../../docs/notes/motion-feedback.md#camera-rollouts).
Set `CLIP` to a unique output stem for the model and clip. Run once per clip.

```bash
unset OMNI_ANTITHETIC OMNI_ZERO_INIT OMNI_MOTION
cargo bench -p folo-omni --bench color_feedback > "$OUT/$CLIP-color.csv"
OMNI_MOTION=1 OMNI_TIME_PAIRS=9 \
  cargo bench -p folo-omni --bench color_feedback > "$OUT/$CLIP-motion.csv"
python bench/motion/score.py \
  --clip "$CLIP" "$OUT/$CLIP-color.csv" "$OUT/$CLIP-motion.csv"
```

Append one `--clip NAME COLOR.csv MOTION.csv` per additional clip to the
same scoring command. Group each resolution and camera set separately.
Each CSV pair contains the same uncorrected control. The scorer checks
the controls and target statistics before reporting paired differences.
A single clip has no between-clip uncertainty estimate. Use multiple
distinct clips to interpret the bootstrap interval.
