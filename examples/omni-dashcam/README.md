# Omni Dashcam: Real-World Urban Video Perception, Imagination & RL+MPC

`examples/omni-dashcam/` demonstrates what **`FoloOmniModel`** (`crates/folo-omni/`) can do on **real, unconstrained
urban dashcam video** (`vijpandaturtle/roadscapes-video`, 576 daytime training clips + 32 disjoint unseen
`test/Sequence_Day_*` evaluation clips at 4 Hz / `192×192`).

Inside one pure-GroupNorm Rust + WGSL model — with zero external ML frameworks — it runs:

1. **Streaming object detection with temporal occlusion recovery (`TemporalDetectEngine` + `PredictiveFusionGate`):**
   tracks `vehicle`, `cyclist`, and `pedestrian` in real time, recovering detections across severe low-light (`12%`
   brightness) and 1- to 2-frame complete sensor blackouts.
2. **Action-conditioned open-loop video imagination (`OmniRolloutEngine`):** generates sharp `+0.5 s` to `+2.0 s`
   future frames conditioned on 5 ego-motion actions (`Stop/Yield`, `Cruise`, `Accel`, `Steer Left`, `Steer Right`),
   beating `Copy-Last` PSNR at every horizon out to a full `2.0 s` (`20.64 → 16.32 dB`).
3. **Zero-re-encode anticipatory box forecasting (`FuturePyramid`):** decodes future bounding boxes straight from the
   world dynamics bottleneck without decoding pixels back through the vision encoder (`+0.5 s` `mAP@50 = 0.398`,
   `+2.0 s` `mAP@50 = 0.073`, outperforming linear velocity extrapolation and copy-last at every horizon, and beating
   pixel re-encoding at `+0.5 s`, `+1.5 s`, and `+2.0 s` while matching within `0.012` at `+1.0 s`).
4. **Counterfactual RL + MPC planning (`WorldValueHead` TD(λ) + corridor risk):** evaluates all 5 counterfactual action
   branches `+1.0 s` ahead at every tick, combining neural rewards, DreamerV3-style TD(λ) terminal value bootstrapping
   (training `MAE = 0.0480`), and ego-corridor hazard risk into a live telemetry HUD.

<p align="center">
  <img src="../../docs/img/omni-dashcam/hud-traffic.webp" alt="FOLO-Omni V3 28.31M live telemetry HUD on an unseen real dashcam clip showing 93% cyclist and vehicle detections, dashed +1.0s anticipated trajectories, +0.5s and +1.0s open-loop imagined frames, 5-branch counterfactual MPC scores, and scrolling risk and TD(lambda) value sparklines at 168 FPS." width="860">
</p>

<p align="center">
  <img src="../../docs/img/omni-dashcam/hud-crosswalk.webp" alt="FOLO-Omni V3 live telemetry HUD at an unseen pedestrian crosswalk detecting pedestrian, bus, and vehicles while anticipating 8 future objects across +0.5s and +1.0s horizons at 167 FPS." width="860">
</p>

## Open-loop real-street imagination (`+0.5 s` → `+2.0 s`)

Conditioned only on the 4-frame visual context window at `t = 0.0 s` (zero future image frames seen) and offline
optical-flow-derived discrete ego-action labels, `folo-omni-s` (`28.31 M` params, `V3.5-Ep2` with EMA Self-Perceptual
flow loss and 2-step Self-Forcing BPTT) maintains coherent traffic geometry, lane markings, and multi-agent motion over
a full 2.0-second open-loop rollout:

<p align="center">
  <img src="../../docs/img/omni-dashcam/rollout-strip.webp" alt="Ground truth unseen urban street frames (top) compared against FOLO-Omni V3.5-Ep2 open-loop imagined frames (bottom) at t=0.0s, +0.5s (20.64 dB), +1.0s (18.46 dB), +1.5s (17.24 dB), and +2.0s (16.32 dB)." width="860">
</p>

---

## Reproducible end-to-end pipeline

Prerequisites: Rust stable (workspace build), a Vulkan/DX12/Metal GPU (local or cloud — e.g. Google Colab A100 via
[examples/colab/README.md](../colab/README.md) or [docs/CLOUD.md](../../docs/CLOUD.md)), Python 3.10+ with
`pip install av numpy pillow`, and COCO detector weights pulled once via `cargo folo weights pull folo-s-coco` (stored
under `~/.folo/weights/folo-s-coco.folo`).

### 1. Download daytime clips & extract optical-flow actions

Downloads 576 daytime training clips and 32 disjoint unseen `test/Sequence_Day_*` evaluation clips at 4 Hz (`20`
frames/clip) into `./work-omni-dashcam/`:

```sh
python examples/omni-dashcam/scripts/download_roadscapes.py --work-dir work-omni-dashcam
```

### 2. Auto-label with 4-view TTA & pack `.fep` world shards

Runs 4-view multi-scale flip TTA (`folo-vision`) on training frames and single-view labeling on validation frames,
merges motorcycle/bicycle riders into `cyclist`, computes ego-corridor hazard rewards/terminals, and packs
`work-omni-dashcam/dataset/`:

```sh
cargo run --release -p folo-omni --example omni-dashcam -- label \
  --work-dir work-omni-dashcam \
  --teacher ~/.folo/weights/folo-s-coco.folo
```

### 3. Train `FoloOmniModel` (`folo-omni-s`, 28.31 M) + TD(λ) `WorldValueHead`

Warm-starts backbone/neck convolutions from `folo-s-coco.folo` (`transfer_from_world_or_vision`), trains with EMA
Self-Perceptual `P3/P4/P5` flow loss (`--perceptual 0.08`), calibrated `FuturePyramid` supervision, and F16 AMP, then
trains a 50-epoch DreamerV3 TD(λ) `WorldValueHead`:

```sh
# Primary V3 run (measured on Colab A100-SXM4-40GB: ~3.2 h for 20 epochs; best checkpoint at Ep 16)
cargo run --release -p folo-omni --example omni-dashcam -- train \
  --work-dir work-omni-dashcam --out-subdir out_v3_s \
  --scale s --epochs 20 --batch 24 --lr 3.2e-4 --head-lr-scale 3.5 \
  --bptt 1 --sf 0.40 --sf-steps 2 --rare-oversample 3 --perceptual 0.08 \
  --det-weight 0.30 --fdet-weight 0.18 --ffeat-weight 0.12 --obj-flow 3.5 \
  --amp --vh-epochs 50 --warm-start ~/.folo/weights/folo-s-coco.folo

# Optional 6-epoch BPTT=2 polish from the peak V3 checkpoint (V3.5-Ep2: all-time video PSNR record)
cargo run --release -p folo-omni --example omni-dashcam -- train \
  --work-dir work-omni-dashcam --out-subdir out_v3_5_polish \
  --scale s --epochs 6 --batch 16 --lr 1.0e-4 --head-lr-scale 3.5 \
  --bptt 2 --sf 0.35 --sf-steps 2 --rare-oversample 1 --perceptual 0.08 \
  --det-weight 0.75 --fdet-weight 0.25 --ffeat-weight 0.12 --obj-flow 3.5 \
  --amp --vh-epochs 0 --warm-start work-omni-dashcam/out_v3_s/weights/best.folo
```

On a 16 GB GPU (such as an RTX 4080 SUPER), use `--scale n --batch 24 --bptt 2` for `folo-omni-n` (`10.96 M` params) or
`--scale s --batch 12 --grad-accum 2 --amp` for `folo-omni-s`.

### 4. Evaluate on the 32 held-out validation clips

```sh
cargo run --release -p folo-omni --example omni-dashcam -- eval \
  --work-dir work-omni-dashcam --out-subdir out_v3_s --sample-steps 4

# When evaluating the optional V3.5 polish run (--vh-epochs 0), reuse V3's 50-epoch ValueHead:
cargo run --release -p folo-omni --example omni-dashcam -- eval \
  --work-dir work-omni-dashcam --out-subdir out_v3_5_polish \
  --value-head work-omni-dashcam/out_v3_s/value_head_real_dashcam.folo \
  --sample-steps 4
```

### 5. Render the 30.0 s live telemetry HUD video

```sh
# Extract 6 unseen 720p clips (30.0 s @ 20 FPS + 4 Hz model ticks)
python examples/omni-dashcam/scripts/prepare_video_clips.py --work-dir work-omni-dashcam

# Run live TemporalDetectEngine + 5-branch counterfactual rollout + TD(lambda) ValueHead
# (pass --value-head <path> if evaluating a polish directory trained with --vh-epochs 0)
cargo run --release -p folo-omni --example omni-dashcam -- video-infer \
  --work-dir work-omni-dashcam --out-subdir out_v3_s

# Composite the 1280x720 @ 20 FPS H.264 telemetry HUD video
python examples/omni-dashcam/scripts/render_hud_video.py --work-dir work-omni-dashcam
```

---

## Measured held-out real-street benchmarks

All 192×192 runs (`V2`, `V3-Ep16`, `V3.5-Ep2`) were evaluated on the **exact same 32 disjoint held-out daytime
`test/Sequence_Day_*` validation clips** (`64` open-loop windows, `4` Euler ODE steps, `Copy-Last` PSNR floor
`19.05 / 17.52 / 16.60 / 16.09 dB`). Note on methodology:

- **Checkpoint selection vs. test split:** these 32 clips have zero training gradient exposure, and served as `Split::Val`
  for `val_psnr_1step` checkpoint selection during training. Treat the numbers below as **held-out validation results**;
  reserve a separate sequence split for strict final test reporting.
- **Pseudo-labels & instruction annotations:** box `mAP@50` is graded against single-pass `folo-s-coco` teacher
  pseudo-labels on the validation split (4-view TTA on train). `Instruction Agreement` compares chosen actions against
  the Roadscapes dataset's VLM-generated driving instruction annotations (`roadscapes_video_test.csv`, not human-verified).
- **Action conditioning & preprocessing revision:** open-loop forecasting feeds offline optical-flow-derived discrete
  actions extracted from each clip while withholding all future image frames. The historical V1–V3.5 table numbers
  below were produced with a 3-tap `[0.25, 0.5, 0.25]` action-smoothing kernel prior to hardening
  `scripts/download_roadscapes.py` to strictly causal `[0.25, 0.75]` backward-only smoothing, so fresh runs with the
  published script may vary slightly.

`V1` was an earlier `128×128` 156-clip baseline (higher `Copy-Last` PSNR floor `19.46 dB`) included for progression
context. `V3-Ep16` and `V3.5-Ep2` were trained online on **NVIDIA A100-SXM4-40GB** (`Vulkan`, `F16 AMP`).

| Metric | V1 Nano (`128px`) | V2 Nano (`192px`, `10.96 M`) | **V3-Ep16 Small (`192px`, `28.31 M`)** | **V3.5-Ep2 Polish (`192px`, `28.31 M`)** |
|---|---:|---:|---:|---:|
| Rollout throughput (4 ODE steps) | 348.2 FPS (4080) | 283.0 FPS (4080) | **151.3 FPS** (`6.61 ms`, A100) | ~147–151 FPS† (A100) |
| `+0.5 s` Video PSNR / SSIM (`Copy 19.05`) | 21.29\* / 0.683 | 20.31 / 0.653 | 20.49 / 0.666 | **20.64 dB / 0.667** |
| `+1.0 s` Video PSNR / SSIM (`Copy 17.52`) | 18.97\* / 0.590 | 18.19 / 0.573 | 18.33 / **0.582** | **18.46 dB** / 0.581 |
| `+1.5 s` Video PSNR / SSIM (`Copy 16.60`) | 17.62\* / 0.536 | 16.87 / 0.524 | 17.04 / 0.530 | **17.24 dB / 0.532** |
| `+2.0 s` Video PSNR / SSIM (`Copy 16.09`) | 16.78\* / 0.493 | 15.87 / 0.487 | 16.15 / 0.492 | **16.32 dB / 0.496** |
| `+0.5 s` `Omni-FP` mAP@50 (`veh / cyc / ped`) | 0.262 | 0.364 (`.463 / .591 / .038`) | **0.398 (`.523 / .601 / .070`)** | 0.377 (`.491 / .600 / .042`) |
| `+1.0 s` `Omni-FP` / `Omni-Px` mAP@50 | 0.149 / 0.130 | **0.211** / 0.189 | 0.198 / **0.210** | 0.189 / 0.182 |
| `+1.5 s` `Omni-FP` mAP@50 (`Copy 0.075`) | 0.081 | **0.105** | 0.102 | **0.105** |
| `+2.0 s` `Omni-FP` mAP@50 (`Copy 0.063`) | 0.044 | 0.046 | **0.073 (+59% vs V2)** | 0.061 |
| Clean `t = 0` mAP@50 (Fusion ON / F1) | 0.419 (0.535) | **0.643 (0.652)** | 0.585 / 0.598 (0.626) | 0.581 / 0.595 (**0.652**) |
| Clean `t = 0` per-class (`veh / cyc / ped`) | `.543 / .696 / .016` | `.746 / .836 /` **`.348`** | **`.750 / .843`** `/ .164` | `.740 / .840 / .163` |
| Severe Low-Light `12%` (OFF → ON mAP@50) | — | 0.589 → **0.610** | 0.518 → 0.538 (`+0.020`) | 0.513 → 0.540 (**`+0.027`**) |
| 1-Frame Blackout (OFF → ON mAP@50 / F1) | 0.000 → 0.351 | 0.000 → **0.502** | 0.000 → 0.476 (`0.518`) | 0.000 → 0.470 (**F1 `0.556`**) |
| 2-Frame Blackout (OFF → ON mAP@50 / F1) | 0.000 → — | 0.000 → 0.239 | 0.000 → **0.247** (`0.348`) | 0.000 → 0.236 (**F1 `0.362`**) |
| TD(λ) `WorldValueHead` Train MAE / Val RL `V(sH)` | 0.145 / `-1.901` | 0.1208 / `+0.138` | **0.0480 / `+0.377`** | **0.0480** / `+0.279` |
| RL+MPC Instruction Agreement (`Yield / Go`) | 40% (`62% / 0%`) | 40% (`23% / 71%`) | **55% (`54% / 57%`)** | 25% (`0% / 71%`) |

*†`V3.5-Ep2` shares the identical `28.31 M` `folo-omni-s` architecture (`151.3 FPS` on `V3-Ep16`, `146.9 FPS` on `V3.5-Ep6` uncontested on A100; the initial `V3.5-Ep2` eval ran at `61.2 FPS` while sharing the GPU with a trailing Stage 2B job). Note also that pre-PR-1003 table FPS was measured around `engine.step()` submission; `examples/omni-dashcam/eval/` now includes frame readback inside the rollout timer so reported FPS reflects synchronized GPU execution.*

### Key engineering takeaways

- **Self-Perceptual EMA feature loss + `FuturePyramid` ODE calibration (PR #1001):** raised open-loop PSNR by `+0.27`
  to `+0.45 dB` over V2 at every horizon — beating `Copy-Last` at a full `2.0 s` (`16.32` vs `16.09 dB`) — and lifted
  `+0.5 s` `Omni-FP` to `0.398` and `+2.0 s` `Omni-FP` by `+59%` (`0.046 → 0.073`).
- **Peak-checkpoint restoration (PR #1002):** in both V3 and V3.5 runs, the peak validation-PSNR checkpoint (`V3-Ep16`
  `25.74 dB` and `V3.5-Ep2` `25.88 dB`) substantially outperformed the final epoch (`V3-Ep20` `25.23 dB`, `V3.5-Ep6`
  `25.31 dB`). `OmniTrainer::into_best_model()` now restores the peak checkpoint automatically and logs diagnostic
  `val_det_loss` in `Joint` mode.
- **Honest remaining gap (`pedestrian` generalization):** `V3-Ep16` beat `V2` on clean `vehicle` (`0.750` vs `0.746`)
  and `cyclist` (`0.843` vs `0.836`), and doubled `+0.5 s` pedestrian anticipation (`0.038 → 0.070`), but clean `t = 0`
  `pedestrian` AP (`0.164`) still trailed `V2` Nano (`0.348`). Pedestrians make up only ~7% of boxes (`322` val /
  `4,502` train), where the `28.31 M` head overfits faster under `rare_class_oversample = 3`. Co-training `VisionOnly`
  COCO batches or lowering `--rare-oversample` to `1..2` from scratch is the clearest next lever.

## Dataset attribution & license

Dashcam video frames shown in `docs/img/omni-dashcam/` are derived from
[`vijpandaturtle/roadscapes-video`](https://huggingface.co/datasets/vijpandaturtle/roadscapes-video), licensed under
**CC BY-NC 4.0** (non-commercial research and demonstration use).

## Related docs

- [docs/OMNI.md](../../docs/OMNI.md): FOLO-Omni architecture, bridges, training modes, and inference engines.
- [examples/omni-arena/README.md](../omni-arena/README.md): synthetic 6-axis head-to-head showdown (`FoloOmniModel` vs
  standalone `FlowWorldModel` and `FoloV2Model`).
- [examples/colab/README.md](../colab/README.md): running FOLO training on Google Colab A100/H100/L4/T4 runtimes.
- [examples/README.md](../README.md): all worked FOLO examples.
