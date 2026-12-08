# Omni Arena: 6-Axis Head-to-Head Vision + World SOTA Showdown

`examples/omni-arena/` runs an honest, apples-to-apples 6-axis benchmark pitting the unified **`FoloOmniModel`** (`folo-omni-n`) directly against standalone **`FlowWorldModel`** (`folo-world-n`) and standalone **`FoloV2Model`** (`folo2-n`) on the exact same training data, held-out test episodes, and closed-loop environments — with zero external downloads:

1. **Synthesize** deterministic box-annotated `arena` and `breakout` splits (`WorldSynthConfig { include_boxes: true, .. }`) and export the exact same frames to YOLO format (`export_world_split_to_yolo`).
2. **Train** all 3 matched `Nano` models on identical data (`--lr 1e-3`, AdamW, WSD schedule, EMA, 12 epochs, batch size 32).
3. **Evaluate Axes 1–5** on the exact same 24 held-out test episodes via `folo_bench::omni::evaluate_omni_entry` (including a `PredictiveFusionGate` ON vs OFF ablation).
4. **Evaluate Axis 6** via real closed-loop MPC rollouts (`OmniPlanner` with Object-Aware + NeuralReward objectives vs reward-only `WorldPlanner` vs `Random Policy`, 16 episodes × 48 steps).

## Commands

```sh
# Full GPU 6-axis showdown on both `arena` and `breakout` (64×64, Nano, 200 train eps, 12 epochs)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env both

# Fast smoke run (`folo-omni-tiny`, 24 train eps, 4 epochs)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env arena --fast-smoke

# Standalone GPU speed microbenchmarks (`detect_image`, `OmniRolloutEngine`, `TemporalDetectEngine`,
# `BatchedOmniRolloutEngine`, `OmniPlanner` vs standalone baselines)
cargo bench -p folo-omni --bench omni_speed
```

## Flags

| flag | default | description |
|---|---|---|
| `--device` / `--gpu` / `--cpu` | `gpu` | Execution device (`gpu` or `cpu`) |
| `--env` | `both` | Environment(s): `arena`, `breakout`, or `both` |
| `--scale` | `folo-omni-n` | Model scale (`folo-omni-tiny`, `folo-omni-n`, `folo-omni-s`, `folo-omni-m`) |
| `--size` | `64` | Square resolution (must be `>= 64` and divisible by `32`) |
| `--train-episodes` | `200` | Training episodes per environment (`+10%` val split) |
| `--episode-steps` | `32` | Max transitions per synthesized training episode |
| `--test-episodes` | `24` | Held-out test episodes for Axes 1–5 |
| `--horizon` | `16` | Autoregressive rollout horizon `H` |
| `--mpc-episodes` / `--mpc-steps` | `16` / `48` | Closed-loop MPC episodes and max steps (Axis 6) |
| `--epochs` | `12` | Shared epoch budget across all 3 models (or override via `--omni-epochs`, `--world-epochs`, `--vision-epochs`) |
| `--batch-size` / `--lr` | `32` / `1e-3` | Batch size and peak learning rate |
| `--amp` / `--no-amp` | `--no-amp` | Optional F16 AMP training toggle |
| `--json-out` | *(none)* | Write full machine-readable JSON report to path |
| `--fast-smoke` | *(off)* | Tiny fast verification preset |

---

## Measured RTX 4080 SUPER Benchmarks

All numbers below were freshly measured on **NVIDIA GeForce RTX 4080 SUPER** (`Vulkan`, `shader_f16 = true`, `--release`) on the final code.

### GPU Speed Microbenchmarks (`cargo bench -p folo-omni --bench omni_speed`)

Model parameter counts (`64×64`, `context=4`, `discrete=9`, `4` classes, `reward/done=true`): `folo-omni-tiny`: **1.65 M**, `folo-omni-n`: **10.96 M**, `folo-omni-s`: **28.31 M**, `folo-omni-m`: **60.21 M** (vs `folo-world-n`: **5.94 M**, `folo2-n`: **2.56 M**).

#### 1. Single-Image Detection (`FoloOmniModel::detect_image` vs `FoloV2Model`, Nano)

| Precision & Size | `FoloOmniModel` | `FoloV2Model` | Throughput Ratio |
|---|---:|---:|---:|
| F32 `64×64` | **1.210 ms** (826.6 FPS) | 0.928 ms (1077.9 FPS) | 0.77× |
| F16 `64×64` | **1.226 ms** (815.4 FPS) | 0.983 ms (1017.3 FPS) | 0.80× |
| F32 `256×256` | **3.051 ms** (327.8 FPS) | 1.040 ms (961.7 FPS) | 0.34× |
| F16 `256×256` | **2.909 ms** (343.7 FPS) | 0.999 ms (1000.5 FPS) | 0.34× |

#### 2. Autoregressive Rollout @ `64×64` (`ForwardPlans::run_many`, Nano)

| Precision & Solver | `OmniRolloutEngine` | Standalone `RolloutEngine` | Plan Replays |
|---|---:|---:|---:|
| F32 1-step Euler | **2.493 ms** (401.1 FPS) | 1.341 ms (745.5 FPS) | 30/30 |
| F32 3-step Euler | **5.465 ms** (183.0 FPS) | 4.117 ms (242.9 FPS) | 30/30 |
| F16 1-step Euler | **2.364 ms** (423.1 FPS) | 1.310 ms (763.5 FPS) | 30/30 |
| F16 3-step Euler | **5.241 ms** (190.8 FPS) | 3.866 ms (258.7 FPS) | 30/30 |

#### 3. Streaming `TemporalDetectEngine` @ `64×64` (Nano)

| Precision & Mode | Latency | Throughput |
|---|---:|---:|
| F32 `fusion = ON` | 5.578 ms/frame | **179.3 FPS** |
| F32 `fusion = OFF` | 4.010 ms/frame | **249.4 FPS** |
| F16 `fusion = ON` | 6.376 ms/frame | **156.8 FPS** |
| F16 `fusion = OFF` | 5.649 ms/frame | **177.0 FPS** |

#### 4. Batched Parallel Rollouts (`B = 16`, 1-step Euler @ `64×64`, Nano)

| Engine & Mode | Precision | Latency/Step | Branches/sec | Plan Replays |
|---|---|---:|---:|---:|
| `BatchedOmniRolloutEngine` (`step_batch`) | F32 | 7.78 ms | **2,056 br/s** | 0/20 (>256 MiB cap) |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F32 | 8.82 ms | **1,814 br/s** | — |
| `BatchedRolloutEngine` (World baseline) | F32 | 5.72 ms | 2,800 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`step_batch`) | F16 | 7.56 ms | **2,117 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F16 | 8.48 ms | **1,888 br/s** | — |
| `BatchedRolloutEngine` (World baseline) | F16 | 5.61 ms | 2,850 br/s | 20/20 |

#### 5. GPU MPC Planning (`horizon = 6`, 1-step Euler @ `64×64`, Nano)

| Strategy | Precision | `OmniPlanner` (Rew) | `OmniPlanner` (Obj+Rew) | `WorldPlanner` |
|---|---|---:|---:|---:|
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F32 | 47.86 ms (20.9 Hz) | 54.80 ms (18.2 Hz) | 37.39 ms (26.7 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F32 | 96.07 ms (10.4 Hz) | 115.02 ms (8.7 Hz) | 74.09 ms (13.5 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F32 | 90.98 ms (11.0 Hz) | 102.08 ms (9.8 Hz) | 74.11 ms (13.5 Hz) |
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F16 | **47.46 ms (21.1 Hz)** | **53.18 ms (18.8 Hz)** | 38.24 ms (26.2 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F16 | **93.63 ms (10.7 Hz)** | **111.40 ms (9.0 Hz)** | 74.40 ms (13.4 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F16 | **89.25 ms (11.2 Hz)** | **101.85 ms (9.8 Hz)** | 74.00 ms (13.5 Hz) |

---

### 6-Axis Head-to-Head Showdown: `arena` (`64×64`, 200 train eps, 12 epochs, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | **0.9922** | **0.9699** | **0.9996** | **0.9862** | **0.9929** | **1.39** |
| `folo2-n` (vision) | 0.9887 | 0.9637 | 0.9979 | 0.9833 | 0.9905 | 2.40 |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress & Occlusion Recovery (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | 0.6350 | **0.7633** | **+0.1283** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.9900 | **0.9900** | +0.0000 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.9910** | **0.9889** | -0.0021 |
| `folo-omni-n` (fusion=OFF) | `occlusion` | 0.6350 | 0.6350 | +0.0000 |
| `folo2-n` (vision) | `occlusion` | 0.5678 | 0.5678 | +0.0000 |
| `folo2-n` (vision) | `noise` | 0.9844 | 0.9844 | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.2793 | 0.2793 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9922** | **0.9796** | **0.9419** | **0.6948** | **0.4523** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **40.23** | **24.96** | **0.9932** | 0.8855 | **+7.17** | **0.9663** | 0.0255 | **0.0294** | **1.000** | **1.000** | 164.1 |
| `folo-world-n` | 39.31 | 24.84 | 0.9924 | **0.8873** | +7.04 | 0.9653 | **0.0252** | 0.0361 | **1.000** | — (n/a) | 212.8 |

#### Axis 6 — Closed-Loop MPC Control (`16` episodes × `48` steps, `CEM H=6`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| **`OmniPlanner` (Obj+Rew)** | **+3.062** | 48.00 | 209.43 | 4.8 |
| `WorldPlanner` (Rew-only) | +1.000 | 48.00 | 118.24 | 8.5 |
| `Random Policy` | +0.500 | 48.00 | 0.00 | — |

---

### 6-Axis Head-to-Head Showdown: `breakout` (`64×64`, 200 train eps, 12 epochs, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | 0.9054 | **0.7139** | 0.9839 | 0.8969 | 0.9372 | 1.69 |
| `folo2-n` (vision) | **0.9430** | 0.6022 | **0.9928** | **0.9401** | **0.9650** | **1.41** |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | **0.8406** | **0.8346** | -0.0059 |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.8988 | 0.8960 | -0.0027 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | 0.8898 | **0.8899** | +0.0001 |
| `folo2-n` (vision) | `occlusion` | 0.5578 | 0.5578 | +0.0000 |
| `folo2-n` (vision) | `noise` | **0.9427** | **0.9427** | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.1144 | 0.1144 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9218** | **0.9097** | **0.9229** | **0.6249** | **0.6721** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **49.98** | **34.91** | **0.9985** | **0.9741** | **+14.70** | **0.9978** | **0.0009** | **0.0292** | **1.000** | **1.000** | 154.0 |
| `folo-world-n` | 27.33 | 21.92 | 0.9512 | 0.8616 | +1.71 | 0.9565 | 0.0029 | 0.7155 | **1.000** | — (n/a) | 205.1 |

#### Axis 6 — Closed-Loop MPC Control (`16` episodes × `48` steps, `BeamSearch H=6, W=5`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| **`OmniPlanner` (Obj+Rew)** | **+2.812** | **48.00 / 48.00** | 74.48 | 13.4 |
| `WorldPlanner` (Rew-only) | +1.750 | 43.06 / 48.00 | 38.89 | 25.7 |
| `Random Policy` | +0.625 | 31.00 / 48.00 | 0.00 | — |

---

## Hill-Climb Summary (Before vs After on RTX 4080 SUPER)

Diagnosing and fixing the initial bottlenecks inside `crates/folo-omni/` yielded dramatic, general improvements across both speed and accuracy:

| Bottleneck Diagnosed | Root Fix in `crates/folo-omni/` | Measured RTX 4080 SUPER Gain |
|---|---|---|
| Single-image `detect_image` overhead in F16 | Added `vision_plans: ForwardPlans` to `FoloOmniModel` for cached GPU command replay | F16 `64×64`: `134.7 → 815.4 FPS` (**6.1×**) |
| Duplicate `2×B` perception encoding per rollout step | Cached `prev_n3` in `OmniRolloutState` & `BatchedOmniState` (carried inside `ForwardPlans::run_many` & `select_branches`) | `OmniRolloutEngine` F32 1-step: `198.1 → 401.1 FPS` (**2.02×**); `B=16` F16: `1,245 → 2,117 br/s` (**1.70×**) |
| Weak occlusion recovery (`+0.0138`) & negative `gamma` drift | Entity-targeted true `-1.0` black occlusions (`corrupt_target_frames_with_boxes`), action-conditioned causal prior in `TemporalDetectEngine::detect_next`, and `[0, 1]` convex projection of `predictive_gate.*.gamma` | `arena` occlusion recovery: `+0.0138 → +0.1283` (`0.4790 → 0.7633`, beating `folo2-n` `0.5678` by `+0.1955`) |
| Multi-task loss imbalance dragging world PSNR behind `folo-world-n` | Rebalanced default `OmniObjectiveConfig` loss weights (`det: 0.12`, `future_feat: 0.05`, `future_det: 0.03`, `temporal_det: 0.05`, `reward: 0.12`, `grad_clip: 5.0`) | `arena` PSNR@1: `37.28 → 40.23 dB` (+0.92 dB vs `folo-world-n`); `breakout` PSNR@1: `25.73 → 49.98 dB` (+22.65 dB vs `folo-world-n`!) |
| Small-object Breakout detection collapse (`0.0000 mAP` on `4×4` ball / `15×4` paddle / `8×3.5` bricks) | Localized geometric DFL box bias prior (`bias[bin] = -bin`) in `OmniDetectHead::reset_priors()` + `tal.eps_free = true`, `R-PIoU`, `OT-DFL`, and scale-adaptive `NWD` (`0.5`) in `OmniObjectiveConfig::default()` | `breakout` mAP@0.50: `0.0000 → 0.9054`, mAP@0.50:0.95: `0.0000 → 0.7139` (**+0.1117** over `folo2-n`!), MPC return `+1.125 → +2.812` with **100% survival** |

## Related docs

- [crates/folo-omni/README.md](../../crates/folo-omni/README.md): crate architecture, module map, and tests.
- [examples/world-arena/README.md](../world-arena/README.md): standalone flow world-model walkthrough.
- [examples/README.md](../README.md): all worked examples.
