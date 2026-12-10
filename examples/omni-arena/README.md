# Omni Arena: 6-Axis Head-to-Head Vision + World SOTA Showdown

`examples/omni-arena/` runs an honest, apples-to-apples 6-axis benchmark pitting the unified **`FoloOmniModel`** (`folo-omni-n`) directly against standalone **`FlowWorldModel`** (`folo-world-n`) and standalone **`FoloV2Model`** (`folo2-n`) on the exact same training data, held-out test episodes, and closed-loop environments — with zero external downloads:

1. **Synthesize** deterministic box-annotated `arena` and `breakout` splits (`WorldSynthConfig { include_boxes: true, .. }`) and export the exact same frames to YOLO format (`export_world_split_to_yolo`).
2. **Train** all 3 matched `Nano` models on identical data (`--lr 1e-3`, AdamW, WSD schedule, EMA, 12 epochs, batch size 32; `FoloOmniModel` trained with `OmniObjectiveConfig::sota()` and `OmniBestMetric::joint_balanced()`), plus a native DreamerV3/TD-MPC2 **`OmniActorCritic`** trained inside the frozen `FoloOmniModel` (`OmniRlTrainer`, 50 imagination iterations on GPU).
3. **Evaluate Axes 1–5** on the exact same 24 held-out test episodes via `folo_bench::omni::evaluate_omni_entry` (including a `PredictiveFusionGate` ON vs OFF ablation).
4. **Evaluate Axis 6** via real closed-loop control across **5 controllers** on identical seeds (16 episodes × 48 steps): **Omni Imagination RL Actor** (`OmniActorCritic::select_action`), **Omni Policy-Guided MPC** (`OmniPlanner` + `OmniActorCritic`), **Omni Object-Aware MPC** (`OmniPlanner`), **World Reward-Only MPC** (`WorldPlanner`), and **Random Policy**.

## Commands

```sh
# Full GPU 6-axis showdown on both `arena` and `breakout` (64×64, Nano, 200 train eps, 12 epochs)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env both

# Fast smoke run (`folo-omni-tiny`, 24 train eps, 4 epochs)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env arena --fast-smoke

# Standalone GPU inference & MPC speed microbenchmarks (`detect_image`, `OmniRolloutEngine`,
# `TemporalDetectEngine`, `BatchedOmniRolloutEngine`, `OmniPlanner` vs standalone baselines)
cargo bench -p folo-omni --bench omni_speed

# Standalone GPU training & in-loop validation throughput microbenchmarks
cargo bench -p folo-omni --bench omni_train_speed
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
| `--rl-iters` | `50` (GPU) / `8` (CPU) | DreamerV3/TD-MPC2 `OmniRlTrainer` imagination iterations inside the frozen `FoloOmniModel` |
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

| Precision & Size | `FoloOmniModel` | `FoloV2Model` | Throughput Ratio | Plan Replays |
|---|---:|---:|---:|---:|
| F32 `64×64` | **1.199 ms** (834.0 FPS) | 0.930 ms (1075.8 FPS) | 0.78× | 40/40 |
| F16 `64×64` | **1.199 ms** (834.1 FPS) | 0.959 ms (1042.8 FPS) | 0.80× | 40/40 |
| F32 `256×256` | **2.680 ms** (373.1 FPS) | 1.037 ms (963.9 FPS) | 0.39× | 40/40 |
| F16 `256×256` | **2.442 ms** (409.5 FPS) | 1.006 ms (994.2 FPS) | 0.41× | 40/40 |

#### 2. Autoregressive Rollout @ `64×64` (`ForwardPlans::run_many`, Nano)

| Precision & Solver | `OmniRolloutEngine` | Standalone `RolloutEngine` | Plan Replays |
|---|---:|---:|---:|
| F32 1-step Euler | **2.483 ms** (402.7 FPS) | 1.360 ms (735.3 FPS) | 30/30 |
| F32 3-step Euler | **5.048 ms** (198.1 FPS) | 4.033 ms (247.9 FPS) | 30/30 |
| F16 1-step Euler | **2.369 ms** (422.2 FPS) | 1.307 ms (765.0 FPS) | 30/30 |
| F16 3-step Euler | **5.015 ms** (199.4 FPS) | 3.993 ms (250.4 FPS) | 30/30 |

#### 3. Streaming `TemporalDetectEngine` @ `64×64` (Nano)

| Precision & Mode | Latency | Throughput | Plan Replays |
|---|---:|---:|---:|
| F32 `fusion = ON, ant = ON` | 3.940 ms/frame | **253.8 FPS** | 25/25 |
| F32 `fusion = OFF, ant = ON` | 3.104 ms/frame | **322.1 FPS** | 25/25 |
| F32 `fusion = ON, ant = OFF` (`--no-anticipate`) | **2.156 ms/frame** | **463.9 FPS** | 25/25 |
| F16 `fusion = ON, ant = ON` | 3.997 ms/frame | **250.2 FPS** | 25/25 |
| F16 `fusion = OFF, ant = ON` | 2.973 ms/frame | **336.3 FPS** | 25/25 |
| F16 `fusion = ON, ant = OFF` (`--no-anticipate`) | **2.366 ms/frame** | **422.6 FPS** | 25/25 |

#### 4. Batched Parallel Rollouts (`B = 16`, 1-step Euler @ `64×64`, Nano)

| Engine & Mode | Precision | Latency/Step | Branches/sec | Plan Replays |
|---|---|---:|---:|---:|
| `BatchedOmniRolloutEngine` (`step_batch`) | F32 | 7.82 ms | **2,047 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F32 | 8.22 ms | **1,945 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F32 | 5.74 ms | 2,785 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`step_batch`) | F16 | **7.56 ms** | **2,117 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`lat+future_det`) | F16 | **8.05 ms** | **1,988 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F16 | 5.65 ms | 2,832 br/s | 20/20 |

#### 5. GPU MPC Planning (`horizon = 6`, 1-step Euler @ `64×64`, Nano, 100% plan replays)

| Strategy | Precision | `OmniPlanner` (Rew) | `OmniPlanner` (Obj+Rew) | `WorldPlanner` |
|---|---|---:|---:|---:|
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F32 | 48.50 ms (20.6 Hz) | **51.71 ms (19.3 Hz)** | 37.56 ms (26.6 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F32 | 94.90 ms (10.5 Hz) | **102.20 ms (9.8 Hz)** | 75.49 ms (13.2 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F32 | 92.27 ms (10.8 Hz) | **99.29 ms (10.1 Hz)** | 81.25 ms (12.3 Hz) |
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F16 | 49.01 ms (20.4 Hz) | 53.64 ms (18.6 Hz) | 37.45 ms (26.7 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F16 | **93.67 ms (10.7 Hz)** | **100.45 ms (10.0 Hz)** | 75.17 ms (13.3 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F16 | **87.69 ms (11.4 Hz)** | **94.09 ms (10.6 Hz)** | 74.34 ms (13.5 Hz) |

### GPU Training & Validation Throughput (`cargo bench -p folo-omni --bench omni_train_speed`)

| Workload (`folo-omni-n` Joint) | Latency / Step | Throughput | Notes |
|---|---:|---:|---|
| `64×64` `B=8` F32 `bptt=1` | **44.94 ms/step** | **178.0 samples/s** | `skip=0` |
| `64×64` `B=4` F32 `bptt=2, mem=16, SF=1` | 84.77 ms/step | 94.4 samples/s | `skip=0` |
| `128×128` `B=4` F32 `bptt=1` | 66.82 ms/step | 59.9 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1` | 51.98 ms/step | 153.9 samples/s | F16 autocast + `GradScaler` |
| `64×64` `B=8` AMP `bptt=1, SF=1 (k=2)` | 59.84 ms/step | 133.7 samples/s | 2-step Self-Forcing |
| `64×64` `B=4` AMP `bptt=2, mem=16, SF=1` | 92.74 ms/step | 86.3 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1, perc=0.2` | **51.31 ms/step** | **155.9 samples/s** | frozen EMA self-perceptual |
| `64×64` `B=4×2` AMP `grad_accum=2` | 96.19 ms/step | 83.2 samples/s | accumulated window |
| `128×128` `B=4` AMP `bptt=1` | 74.38 ms/step | 53.8 samples/s | `skip=0` |
| In-Loop Joint Val (`64×64`, 4 eps, `H=8`, 4-step) F32 / AMP | **< 50 ms/val** | — | zero-clone batched PSNR + zero-extra-forward `val_det_loss` / `val_map50` |

---

### 6-Axis Head-to-Head Showdown: `arena` (`64×64`, 200 train eps, 12 epochs SOTA + 50 RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | **0.9876** | **0.9673** | 0.9979 | **0.9878** | **0.9928** | 1.62 |
| `folo2-n` (vision) | 0.9848 | 0.9609 | **0.9991** | 0.9819 | 0.9904 | **1.54** |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress & Occlusion Recovery (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | 0.7105 | **0.9125** | **+0.2019** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.9876 | **0.9888** | **+0.0013** |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.9887** | **0.9870** | -0.0016 |
| `folo-omni-n` (fusion=OFF) | `occlusion` | 0.7105 | 0.7105 | +0.0000 |
| `folo2-n` (vision) | `occlusion` | 0.5643 | 0.5643 | +0.0000 |
| `folo2-n` (vision) | `noise` | 0.9825 | 0.9825 | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.4556 | 0.4556 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9917** | **0.9845** | **0.9625** | **0.7396** | **0.4583** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **40.87** | **25.23** | **0.9936** | **0.8881** | **+7.44** | **0.9710** | **0.0263** | **0.0292** | **1.000** | **1.000** | 149.8 |
| `folo-world-n` | 39.66 | 24.60 | 0.9927 | 0.8835 | +6.80 | 0.9673 | 0.0280 | 0.0295 | **1.000** | — (n/a) | 202.4 |

#### Axis 6 — Closed-Loop RL & MPC Control (`16` episodes × `48` steps, `CEM H=6`, RL 50 iters in 9.4 s)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.125 | 48.00 | **3.68** | **272.1** |
| **`Omni Policy-Guided MPC`** | **+2.875** | 48.00 | 342.06 | 2.9 |
| **`Omni Object-Aware MPC`** | **+2.938** | 48.00 | 164.43 | 6.1 |
| `World Reward-Only MPC` | +1.000 | 48.00 | 114.98 | 8.7 |
| `Random Policy` | +0.500 | 48.00 | 0.00 | — |

---

### 6-Axis Head-to-Head Showdown: `breakout` (`64×64`, 200 train eps, 12 epochs SOTA + 50 RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | 0.9051 | 0.7411 | 0.9831 | 0.8966 | 0.9368 | 1.41 |
| `folo2-n` (vision) | **0.9334** | **0.8001** | **0.9957** | **0.9293** | **0.9600** | **1.37** |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | **0.8487** | **0.8461** | -0.0026 |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.8953 | 0.8955 | +0.0001 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | 0.8869 | **0.8897** | **+0.0029** |
| `folo2-n` (vision) | `occlusion` | 0.5766 | 0.5766 | +0.0000 |
| `folo2-n` (vision) | `noise` | **0.9301** | **0.9301** | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.3498 | 0.3498 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9253** | **0.9121** | **0.9253** | **0.6859** | **0.7543** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **52.37** | **37.36** | **0.9989** | **0.9835** | **+17.16** | **0.9987** | **0.0005** | **0.0350** | **1.000** | **1.000** | 166.8 |
| `folo-world-n` | 23.48 | 20.19 | 0.9390 | 0.8785 | -0.02 | 0.9883 | 0.0160 | 0.5581 | 0.312 | — (n/a) | 200.8 |

#### Axis 6 — Closed-Loop RL & MPC Control (`16` episodes × `48` steps, `BeamSearch H=6, W=5`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.500 | 28.88 | **3.25** | **307.4** |
| **`Omni Policy-Guided MPC`** | **+2.562** | **48.00 / 48.00** | 66.17 | 15.1 |
| **`Omni Object-Aware MPC`** | **+2.688** | **48.00 / 48.00** | **50.88** | **19.7** |
| `World Reward-Only MPC` | +0.500 | 29.38 | 36.27 | 27.6 |
| `Random Policy` | +0.625 | 31.00 | 0.00 | — |

---

## Hill-Climb Summary (Before vs After on RTX 4080 SUPER)

Diagnosing and fixing the initial bottlenecks inside `crates/folo-omni/` yielded dramatic, general improvements across both speed and accuracy:

| Bottleneck Diagnosed | Root Fix in `crates/folo-omni/` | Measured RTX 4080 SUPER Gain |
|---|---|---|
| Single-image `detect_image` overhead in F16 | Added `vision_plans: ForwardPlans` to `FoloOmniModel` + in-plan `detect_candidates` (#998, #1007) | F16 `64×64`: `134.7 → 834.1 FPS` (**6.2×**); F16 `256×256`: `343.7 → 409.5 FPS` (**+19.1%**) |
| Duplicate `2×B` perception encoding & F32 `B=16` plan spill | Cached `prev_n3` in `OmniRolloutState` & `BatchedOmniState` + `ForwardPlans` replay across `step_batch` and `FuturePyramid` decoding (#998, #1007) | `OmniRolloutEngine` F32 1-step: `198.1 → 402.7 FPS` (**2.03×**); `B=16` F32 replays `0/20 → 20/20`; `lat+future_det` `1,888 → 1,988 br/s` (`20/20`) |
| Streaming `TemporalDetectEngine` per-frame dispatch overhead | Compiled hot streaming frames into cached `ForwardPlans::run_many` + added `set_emit_anticipated(false)` (`--no-anticipate`; #1007) | F32 `fusion=ON, ant=ON`: `179.3 → 253.8 FPS` (**+41.6%**); F16 `fusion=ON, ant=ON`: `156.8 → 250.2 FPS` (**+59.6%**); `ant=OFF`: **463.9 FPS** F32 / **422.6 FPS** F16 (**2.6–2.7×**) |
| Weak occlusion recovery (`+0.0138`) & long-horizon drift | Entity-targeted occlusions, `OmniObjectiveConfig::sota()` (motion-aware flow, V-JEPA cosine + frozen EMA teacher target, 2-frame `context_corrupt_prob`, EMA self-perceptual sharpening), and `OmniBestMetric::joint_balanced()` (#998, #1004) | `arena` occlusion recovery: `+0.0138 → +0.1283 →` **+0.2019** (`0.4790 → 0.7633 →` **0.9125**, beating `folo2-n` `0.5643` by **+0.3482**); `breakout` PSNR@1 `25.73 → 49.98 →` **52.37 dB**, `h=16` forecast `0.6721 →` **0.7543** |
| Small-object Breakout detection collapse (`0.0000 mAP`) | Localized geometric DFL box bias prior (`bias[bin] = -bin`) + `eps_free` TAL, `R-PIoU`, `OT-DFL`, and `NWD` (`0.5`) (#998, #1004) | `breakout` mAP@0.50:0.95: `0.0000 → 0.7139 →` **0.7411**, MPC `BeamSearch` **19.7 Hz** (+32% faster) with **100% survival** (`48/48`) |
| No sub-ms reflex policy or policy-guided MPC | Native DreamerV3/TD-MPC2 `OmniActorCritic` & `OmniRlTrainer` + TD-MPC2 Policy-Guided `OmniPlanner` (#1005) | RL trained 50 imagination iters in **7.5–9.4 s** on GPU; reflex Actor runs at **272–307 Hz** (`3.25–3.68 ms/step`) |

## Related docs

- [crates/folo-omni/README.md](../../crates/folo-omni/README.md): crate architecture, module map, and tests.
- [examples/world-arena/README.md](../world-arena/README.md): standalone flow world-model walkthrough.
- [examples/README.md](../README.md): all worked examples.
