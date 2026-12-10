# Omni Arena: 6-Axis Head-to-Head Vision + World SOTA Showdown

`examples/omni-arena/` runs an honest, apples-to-apples 6-axis benchmark pitting the unified **`FoloOmniModel`** (`folo-omni-n`) directly against standalone **`FlowWorldModel`** (`folo-world-n`) and standalone **`FoloV2Model`** (`folo2-n`) on the exact same training data, held-out test episodes, and closed-loop environments — with zero external downloads:

1. **Synthesize** deterministic box-annotated `arena` and `breakout` splits (`WorldSynthConfig { include_boxes: true, .. }`) and export the exact same frames to YOLO format (`export_world_split_to_yolo`).
2. **Train** all 3 matched `Nano` models on identical data (`--lr 1e-3`, AdamW, WSD schedule, EMA, 12 epochs, batch size 32; `FoloOmniModel` trained with `OmniObjectiveConfig::sota_v2()`, `adaptive_task_balance: true`, and `OmniBestMetric::joint_balanced()`), plus a native DreamerV3/TD-MPC2 **`OmniActorCritic`** (`OmniActorCriticConfig::sota_for_model` — `GeoSpatial` features + `SimNorm-8` + 65-bin Twin `Q`-Critics + `OmniRlTrainConfig::sota()` with Exact Expected-Q, PPO clipping, critic-ensemble epistemic disagreement curiosity, and PER) trained inside the frozen `FoloOmniModel` (`OmniRlTrainer`, 200 imagination iterations on GPU).
3. **Evaluate Axes 1–5** on the exact same 24 held-out test episodes via `folo_bench::omni::evaluate_omni_entry` (including a `PredictiveFusionGate` ON vs OFF ablation).
4. **Evaluate Axis 6** via real closed-loop control across **5 controllers** on identical seeds (16 episodes × 48 steps): **Omni Imagination RL Actor** (`OmniActorCritic::select_action`), **Omni Policy-Guided MPC** (`OmniPlanner` with `fast_future_prior = true` and `fast_future_rl_features = true` + `OmniActorCritic`), **Omni Object-Aware MPC** (`OmniPlanner` with `fast_future_prior = true`), **World Reward-Only MPC** (`WorldPlanner`), and **Random Policy**.

## Commands

```sh
# Full GPU 6-axis showdown on both `arena` and `breakout` (64×64, Nano, 200 train eps, 12 epochs, 200 RL iters, Tensor Cores)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env both --tensor-cores

# Fast smoke run (`folo-omni-tiny`, 24 train eps, 4 epochs)
cargo run --release -p folo-omni --example omni-arena -- --device gpu --env arena --fast-smoke

# Standalone GPU inference & MPC speed microbenchmarks (`detect_image`, `OmniRolloutEngine`,
# `TemporalDetectEngine`, `BatchedOmniRolloutEngine`, `OmniPlanner` vs standalone baselines)
cargo bench -p folo-omni --bench omni_speed -- --tensor-cores

# Standalone GPU training & in-loop validation throughput microbenchmarks
cargo bench -p folo-omni --bench omni_train_speed -- --tensor-cores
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
| `--rl-iters` | `200` (GPU) / `8` (CPU) | SOTA DreamerV3/TD-MPC2 `OmniRlTrainer` imagination iterations inside the frozen `FoloOmniModel` |
| `--batch-size` / `--lr` | `32` / `1e-3` | Batch size and peak learning rate |
| `--amp` / `--no-amp` | `--no-amp` | Optional F16 AMP training toggle |
| `--tensor-cores` / `--no-tensor-cores` | `--no-tensor-cores` | Opt into Vulkan cooperative-matrix (`coop_f16`) Tensor Cores for GPU F16/AMP kernels |
| `--json-out` | *(none)* | Write full machine-readable JSON report to path |
| `--fast-smoke` | *(off)* | Tiny fast verification preset |

---

## Measured RTX 4080 SUPER Benchmarks

All numbers below were freshly measured on **NVIDIA GeForce RTX 4080 SUPER** (`Vulkan`, `shader_f16 = true`, `tensor_cores = true` via `--tensor-cores`, `--release`) on the combined Wave-1 + Wave-2 stack.

### GPU Speed Microbenchmarks (`cargo bench -p folo-omni --bench omni_speed -- --tensor-cores`)

Model parameter counts (`64×64`, `context=4`, `discrete=9`, `4` classes, `reward/done=true`): `folo-omni-tiny`: **1.65 M**, `folo-omni-n`: **10.96 M**, `folo-omni-s`: **28.31 M**, `folo-omni-m`: **60.21 M** (vs `folo-world-n`: **5.94 M**, `folo2-n`: **2.56 M**).

#### 1. Single-Image Detection (`FoloOmniModel::detect_image` vs `FoloV2Model`, Nano)

| Precision & Size | `FoloOmniModel` | `FoloV2Model` | Throughput Ratio | Plan Replays |
|---|---:|---:|---:|---:|
| F32 `64×64` | 2.735 ms (365.6 FPS) | 1.386 ms (721.5 FPS) | 0.51× | 40/40 |
| F16 `64×64` | **1.093 ms (915.0 FPS)** | 0.720 ms (1388.2 FPS) | 0.66× | 40/40 |
| F32 `256×256` | **2.069 ms (483.4 FPS)** | 1.374 ms (728.0 FPS) | 0.66× | 40/40 |
| F16 `256×256` | **1.159 ms (862.6 FPS)** | 0.867 ms (1154.1 FPS) | **0.75×** | 40/40 |

#### 2. Autoregressive Rollout @ `64×64` (`ForwardPlans::run_many`, Nano)

| Precision & Solver | `OmniRolloutEngine` | Standalone `RolloutEngine` | Plan Replays |
|---|---:|---:|---:|
| F32 1-step Euler | 3.745 ms (267.0 FPS) | 1.196 ms (836.1 FPS) | 30/30 |
| F32 3-step Euler | 6.013 ms (166.3 FPS) | 3.604 ms (277.5 FPS) | 30/30 |
| F32 3-step CFG 1.5 (batched CFG) | **6.827 ms (146.5 FPS)** | 7.241 ms (138.1 FPS) | 30/30 |
| F16 1-step Euler | **1.619 ms (617.7 FPS)** | 0.823 ms (1214.7 FPS) | 30/30 |
| F16 3-step Euler | **3.773 ms (265.1 FPS)** | 3.152 ms (317.2 FPS) | 30/30 |
| F16 3-step CFG 1.5 (batched CFG) | **3.692 ms (270.9 FPS)** | 5.571 ms (179.5 FPS) | 30/30 |

#### 3. Streaming `TemporalDetectEngine` @ `64×64` (Nano)

| Precision & Mode | Latency | Throughput | Plan Replays |
|---|---:|---:|---:|
| F32 `fusion = ON, ant = ON, rd = ON` | 7.064 ms/frame | 141.6 FPS | 25/25 |
| F32 `fusion = ON, ant = ON, rd = OFF` (`--no-reward-done`) | 6.171 ms/frame | 162.0 FPS | 25/25 |
| F32 `fusion = OFF, ant = ON, rd = ON` | 5.804 ms/frame | 172.3 FPS | 25/25 |
| F32 `fusion = ON, ant = OFF, rd = OFF` | 4.814 ms/frame | 207.7 FPS | 25/25 |
| F16 `fusion = ON, ant = ON, rd = ON` | 3.749 ms/frame | **266.7 FPS** | 25/25 |
| F16 `fusion = ON, ant = ON, rd = OFF` (`--no-reward-done`) | **3.132 ms/frame** | **319.3 FPS** | 25/25 |
| F16 `fusion = OFF, ant = ON, rd = ON` | 2.756 ms/frame | **362.8 FPS** | 25/25 |
| F16 `fusion = ON, ant = OFF, rd = OFF` | **2.154 ms/frame** | **464.4 FPS** | 25/25 |

#### 4. Batched Parallel Rollouts (`B = 16`, 1-step Euler @ `64×64`, Nano)

| Engine & Mode | Precision | Latency/Step | Branches/sec | Plan Replays |
|---|---|---:|---:|---:|
| `BatchedOmniRolloutEngine` (`FullEncode step`) | F32 | 7.95 ms | 2,013 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`FutureReuse step`) | F32 | **6.40 ms** | **2,499 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`FullEnc lat+det`) | F32 | 9.07 ms | 1,764 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`FutReuse lat+det`) | F32 | **7.75 ms** | **2,064 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F32 | 6.06 ms | 2,641 br/s | 20/20 |
| `BatchedOmniRolloutEngine` (`FullEncode step`) | F16 | 3.37 ms | **4,744 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`FutureReuse step`) | F16 | **2.70 ms** | **5,929 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`FullEnc lat+det`) | F16 | 4.35 ms | **3,674 br/s** | 20/20 |
| `BatchedOmniRolloutEngine` (`FutReuse lat+det`) | F16 | **3.65 ms** | **4,383 br/s** | 20/20 |
| `BatchedRolloutEngine` (World baseline) | F16 | 2.40 ms | 6,656 br/s | 20/20 |

#### 5. GPU MPC Planning (`horizon = 6`, 1-step Euler @ `64×64`, Nano, 100% plan replays)

| Strategy | Precision | `OmniPlanner` (Rew) | `OmniPlanner` (Obj+Rew) | `OmniPlanner` (PolObj) | `OmniPlanner` (PolFast) | `WorldPlanner` |
|---|---|---:|---:|---:|---:|---:|
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F32 | 53.05 ms (18.9 Hz) | 59.28 ms (16.9 Hz) | 76.84 ms (13.0 Hz) | **60.09 ms (16.6 Hz)** | 40.98 ms (24.4 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F32 | 103.45 ms (9.7 Hz) | 116.10 ms (8.6 Hz) | 147.84 ms (6.8 Hz) | **117.86 ms (8.5 Hz)** | 83.74 ms (11.9 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F32 | 98.26 ms (10.2 Hz) | 110.60 ms (9.0 Hz) | 141.41 ms (7.1 Hz) | **99.94 ms (10.0 Hz)** | 81.61 ms (12.3 Hz) |
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F16 | **25.72 ms (38.9 Hz)** | **29.98 ms (33.4 Hz)** | 45.01 ms (22.2 Hz) | **37.60 ms (26.6 Hz)** | 21.08 ms (47.4 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F16 | **53.29 ms (18.8 Hz)** | **64.19 ms (15.6 Hz)** | 93.71 ms (10.7 Hz) | **68.17 ms (14.7 Hz)** | 39.65 ms (25.2 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F16 | **48.40 ms (20.7 Hz)** | **58.19 ms (17.2 Hz)** | 79.27 ms (12.6 Hz) | **59.35 ms (16.8 Hz)** | 39.92 ms (25.1 Hz) |

### GPU Training & Validation Throughput (`cargo bench -p folo-omni --bench omni_train_speed -- --tensor-cores`)

| Workload (`folo-omni-n` Joint) | Latency / Step | Throughput | Notes |
|---|---:|---:|---|
| `64×64` `B=8` F32 `bptt=1` | **40.25 ms/step** | **198.8 samples/s** | `skip=0` (+11.7% vs 178.0 samples/s) |
| `64×64` `B=8` F32 `sota()` | 57.77 ms/step | 138.5 samples/s | `skip=0` |
| `64×64` `B=8` F32 `sota_v2()` | 72.18 ms/step | 110.8 samples/s | Laplacian + straightness + small-entity knockout |
| `64×64` `B=4` F32 `bptt=2, mem=16, SF=1` | 141.34 ms/step | 56.6 samples/s | `skip=0` |
| `128×128` `B=4` F32 `bptt=1` | 66.87 ms/step | 59.8 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1` | **44.47 ms/step** | **179.9 samples/s** | F16 Tensor Cores + `GradScaler` (+16.9% vs 153.9) |
| `64×64` `B=8` AMP `sota()` | **54.52 ms/step** | **146.7 samples/s** | AMP faster than F32 `sota()` |
| `64×64` `B=8` AMP `sota_v2()` | **61.92 ms/step** | **129.2 samples/s** | AMP 16.6% faster than F32 `sota_v2()` (`skip=0`) |
| `64×64` `B=8` AMP `bptt=1, SF=1 (k=2)` | **48.34 ms/step** | **165.5 samples/s** | 2-step Self-Forcing (+23.8% vs 133.7) |
| `64×64` `B=4` AMP `bptt=2, mem=16, SF=1` | 99.08 ms/step | 80.7 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1, perc=0.2` | **47.02 ms/step** | **170.1 samples/s** | frozen EMA self-perceptual (+9.1%) |
| `64×64` `B=4×2` AMP `grad_accum=2` | 97.23 ms/step | 82.3 samples/s | accumulated window |
| `128×128` `B=4` AMP `bptt=1` | **60.63 ms/step** | **66.0 samples/s** | `skip=0` (+22.7% vs 53.8) |
| `128×128` `B=4` AMP `sota_v2()` | **68.76 ms/step** | **58.2 samples/s** | full `sota_v2()` @ `128×128` |
| In-Loop Joint Val (`64×64`, 4 eps, `H=8`, 4-step) AMP | **62.00 ms/val** | — | total epoch `721.5 ms` (-14.1% vs `839.9 ms`) |

---

### 6-Axis Head-to-Head Showdown: `arena` (`64×64`, 200 train eps, 12 epochs `sota_v2` + 200 SOTA RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | **0.9875** | **0.9683** | 0.9965 | **0.9901** | **0.9932** | **2.73** |
| `folo2-n` (vision) | 0.9826 | 0.9622 | **0.9970** | 0.9852 | 0.9910 | 2.94 |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress & Occlusion Recovery (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | 0.7041 | **0.9249** | **+0.2209** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.9875 | **0.9893** | **+0.0018** |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.9892** | **0.9893** | **+0.0001** |
| `folo-omni-n` (fusion=OFF) | `occlusion` | 0.7041 | 0.7041 | +0.0000 |
| `folo2-n` (vision) | `occlusion` | 0.5633 | 0.5633 | +0.0000 |
| `folo2-n` (vision) | `noise` | 0.9802 | 0.9802 | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.5048 | 0.5048 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9918** | **0.9851** | **0.9518** | **0.7519** | **0.4713** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **41.18** | **25.67** | **0.9936** | **0.8965** | **+7.87** | 0.9655 | **0.0213** | 0.0408 | **1.000** | **1.000** | 153.5 |
| `folo-world-n` | 40.04 | 24.64 | 0.9931 | 0.8829 | +6.85 | **0.9659** | 0.0275 | **0.0254** | **1.000** | — (n/a) | 240.6 |

#### Axis 6 — Closed-Loop RL & MPC Control (`16` episodes × `48` steps, `CEM H=6`, SOTA RL 200 iters in 22.6 s, `critic_loss = 1.6948`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.125 | 48.00 | **3.96** | **252.5** |
| **`Omni Policy-Guided MPC`** (`GeoSpatial + Q + Fast`) | **+3.875** | 48.00 | **154.74** | **6.5** |
| **`Omni Object-Aware MPC`** (`Fast`) | **+3.812** | 48.00 | **136.95** | **7.3** |
| `World Reward-Only MPC` | +0.688 | 48.00 | 117.29 | 8.5 |
| `Random Policy` | +0.500 | 48.00 | 0.00 | — |

---

### 6-Axis Head-to-Head Showdown: `breakout` (`64×64`, 200 train eps, 12 epochs `sota_v2` + 200 SOTA RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean Single-Frame Detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | 0.9055 | 0.7055 | 0.9810 | 0.8990 | 0.9372 | **2.81** |
| `folo2-n` (vision) | **0.9337** | **0.8001** | **0.9923** | **0.9362** | **0.9619** | 4.10 |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal Stress (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | **0.8057** | **0.8204** | **+0.0147** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.8985 | 0.8960 | -0.0025 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.8895** | **0.8893** | -0.0001 |
| `folo2-n` (vision) | `occlusion` | 0.5760 | 0.5760 | +0.0000 |
| `folo2-n` (vision) | `noise` | **0.9301** | **0.9301** | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.4369 | 0.4369 | +0.0000 |

#### Axis 3 — Anticipatory Future Detection (`FuturePyramid`, Zero Pixel Re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9377** | **0.9235** | **0.9400** | **0.7157** | **0.7105** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence & Counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **52.88** | **38.32** | **0.9992** | **0.9863** | **+18.12** | **0.9989** | **0.0007** | **0.0173** | **1.000** | **1.000** | 147.7 |
| `folo-world-n` | 27.07 | 24.02 | 0.9457 | 0.8725 | +3.82 | 0.9682 | 0.0012 | 0.8887 | **1.000** | — (n/a) | 238.1 |

#### Axis 6 — Closed-Loop RL & MPC Control (`16` episodes × `48` steps, `BeamSearch H=6, W=5`, SOTA RL 200 iters in 22.3 s, `critic_loss = 1.9436`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| **`Omni Imagination RL Actor`** (`GeoSpatial + Q`) | **+1.000** | 38.69 | **4.30** | **232.3** |
| **`Omni Policy-Guided MPC`** (`GeoSpatial + Q + Fast`) | **+2.312** | 47.12 / 48.00 | **60.42** | **16.6** |
| **`Omni Object-Aware MPC`** (`Fast`) | **+2.875** | **48.00 / 48.00** | **50.11** | **20.0** |
| `World Reward-Only MPC` | +0.688 | 31.88 | 39.50 | 25.3 |
| `Random Policy` | +0.625 | 31.00 | 0.00 | — |

---

## Hill-Climb Summary (Before vs After on RTX 4080 SUPER)

Diagnosing and fixing bottlenecks across `crates/folo-gpu/`, `crates/folo-nn/`, and `crates/folo-omni/` yielded dramatic, general improvements across speed, accuracy, and RL/MPC control:

| Bottleneck Diagnosed | Root Fix | Measured RTX 4080 SUPER Gain |
|---|---|---|
| Single-image `detect_image` overhead in F16 | `vision_plans: ForwardPlans` + in-plan `detect_candidates` (#998, #1007) + Vulkan cooperative-matrix F16 Tensor Cores, fused `GroupNorm`/`SiLU`, and GPU `det_box` (#1013, #1014, #1016) | F16 `64×64`: `134.7 → 834.1 →` **915.0 FPS** (**6.8×**); F16 `256×256`: `343.7 → 409.5 →` **862.6 FPS** (**2.51×**, ratio `0.75×` of `folo2-n`) |
| Duplicate `2×B` perception encoding, sequential CFG & per-step weights hashing | Cached `prev_n3` (#998, #1007), batched 2× CFG (`#1010`), `BatchedPriorMode::FuturePyramidReuse` + O(1) epoch-cached `future_pyramid_weights_sig`, and F16 Tensor Cores (#1013, #1014, #1016) | `OmniRolloutEngine` F16 1-step: `422.2 →` **617.7 FPS** (**1.46×**); F16 3-step CFG 1.5: **270.9 FPS** (**1.51× faster** than standalone `FlowWorldModel`); `B=16` F16 `FutureReuse`: `2,117 →` **5,929 br/s** (**2.80×**); `lat+future_det`: `1,988 →` **4,383 br/s** (**2.20×**) |
| Streaming `TemporalDetectEngine` per-frame dispatch & unused reward/done work | Cached `ForwardPlans::run_many` + `--no-anticipate` (#1007) + `--no-reward-done` (`with_emit_reward_done(false)`, #1010) + F16 Tensor Cores | F16 `fusion=ON, ant=ON, rd=OFF`: **319.3 FPS** (+19.7% throughput / -16.5% latency vs `rd=ON` `266.7 FPS`); F16 `ant=OFF, rd=OFF`: **464.4 FPS** (**2.96×** vs #998 F16) |
| MPC planning latency & Policy-Guided MPC re-encoding overhead | `fast_future_prior` + `fast_future_rl_features` (`FuturePyramid` RL features) + O(1) tag caching + F16 Tensor Cores (#1010, #1013, #1016) | F16 `BeamSearch` `H=6`: Rew `20.4 →` **38.9 Hz** (**1.91×**), Obj `18.6 →` **33.4 Hz** (**1.79×**), PolFast **26.6 Hz**; `CEM` Rew `10.7 →` **18.8 Hz** (**1.76×**), PolFast **14.7 Hz** (+37% vs PolObj); `arena` `Omni Policy-Guided MPC` latency `342.1 →` **154.7 ms** (**2.21× faster**) |
| Training step overhead under AMP / Self-Forcing / `128×128` | Fused `GroupNorm` + `SiLU` + Tensor Core small-N + fused `dx` transpose (#1013, #1014, #1016) | `64×64 B=8` F32 `178.0 →` **198.8 samples/s** (+11.7%), AMP `153.9 →` **179.9 samples/s** (+16.9%), AMP `SF=1` `133.7 →` **165.5 samples/s** (+23.8%), `128×128 B=4` AMP `53.8 →` **66.0 samples/s** (+22.7%) |
| Weak occlusion recovery, high-frequency blur & multi-task gradient conflict | `OmniObjectiveConfig::sota_v2()` (multi-scale Laplacian flow, 2-step straightness, `prior_grad_scale`, small-entity knockout) + 2-task EMA loss-scale `adaptive_task_balance` (#1004, #1011) | `arena` occlusion recovery: `+0.0138 → +0.2019 →` **+0.2209** (`0.9249` vs `folo2-n` `0.5633`, **+0.3616**); `arena` PSNR@1 **41.18 dB** (`PSNR@1..16` **25.67 dB**); `breakout` PSNR@1 **52.88 dB** (`PSNR@1..16` **38.32 dB**, `Rew-MAE` `0.0350 →` **0.0173** = **2.02×** lower) |
| Slow 255-bin RL critic warmup & pooled spatial blindness in RL/MPC | `GeoSpatial` 2-D spatial RL features + `SimNorm-8` + **65-bin** Twin `Q`-Critic + Exact Expected-Q + PPO + critic-ensemble epistemic disagreement curiosity + PER wired into `OmniPlanner` & `collect_env_episodes` (#1005, #1009, #1012) | 200-iter RL converges in **22.3–22.6 s** (`critic_loss` `~5.2 →` **1.69–1.94**); `breakout` reflex Actor **2.0× return** (`+0.500 → +1.000`, survival `28.9 → 38.7`, **232.3 Hz**); `arena` `Omni Policy-Guided MPC` **+3.875** (#1 overall, **+34.8%** vs `+2.875`, **5.63×** vs `WorldPlanner`) |

## Related docs

- [crates/folo-omni/README.md](../../crates/folo-omni/README.md): crate architecture, module map, and tests.
- [examples/world-arena/README.md](../world-arena/README.md): standalone flow world-model walkthrough.
- [examples/README.md](../README.md): all worked examples.
