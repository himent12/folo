# FOLO World Models (`folo-world`)

`folo-world` implements FOLO's from-scratch, action-conditioned flow-matching world models in Rust
(`crates/folo-world/`). It sits alongside [`folo-vision`](VISION.md) as a sibling engine crate built
directly on `folo-core`, `folo-nn`, `folo-gpu`, `folo-data`, and `folo-api` — with no external ML
frameworks and full `wasm32-unknown-unknown` compatibility for its inference and rollout runtime.

## Architecture (`FlowWorldModel`)

`FlowWorldModel` is a 4-level conditional UNet operating on spatial resolutions `H`, `H/2`, `H/4`,
and `H/8` (requiring width and height `>= 8` and divisible by `8`):

```text
[x_t (3), context_0..L-1 (3*L)] ──► Conv3x3 (3*(1+L) -> c0)
                                        │
   ┌────────────────────────────────────┼────────────────────────────────────┐
   ▼                                    │                                    ▼
Encoder (4 levels: H, H/2, H/4, H/8)    │      CondEmbed(t, tau, action) ──► cond [B, cond_dim]
  per level: B × AdaGnResBlock          │      (Sinusoidal t & tau + Discrete/Continuous action)
             save skip                  │                                    │
             Conv3x3 stride=2 (lvl 0..2)│                                    │
   │                                    │                                    │
   ▼                                    │                                    │
Bottleneck (H/8, c3)                    │                                    │
  mid.res1 (AdaGnResBlock) ─────────────┼──► optional RewardDoneHead (GAP + cond -> symlog r, done[2])
  M × BottleneckAttnBlock               │
      (GroupNorm + MultiHeadAttention   │
       with QK-RMSNorm & RoPE2d + skip) │
  mid.res2 (AdaGnResBlock)              │
   │                                    │
   ▼                                    │
Decoder (4 levels: H/8 -> H/4 -> H/2 -> H)
  per level: cat([feat, skip], dim=1)
             B × AdaGnResBlock (first: 2*c -> c)
             Upsample(2) + Conv3x3 (lvl 3..1)
   │
   ▼
GroupNorm -> FiLM(AdaGN, zero-init) -> GELU -> Conv3x3(c0 -> 3, zero-init) = delta
   │
   ▼
x1_hat = (1 - tau) * c_last + delta,   v_theta = (x1_hat - x_t) / max(1 - t, 0.05)
```

### Key building blocks

- **Spatial codec boundary (`SpatialCodec`):** `PixelIdentityCodec` maps RGB pixels `[0, 1]` ↔ `[-1, 1]`
  (`latent_channels = 3`, `spatial_downsample = 1`). Samplers and `RolloutEngine` program against the
  `SpatialCodec` trait so latent-space VAEs or tokenizers drop in without rewriting the ODE loop.
- **Joint conditioning (`CondEmbed`):** Encodes flow time `t` and context noise level `tau` (each scaled
  by `1000.0`) via `folo_nn::SinusoidalTimeEmbedding` (precomputed `"freqs"` buffers — zero GPU uploads
  during forward) plus two-layer GELU MLPs, summed with the action encoder:
  - *Discrete:* `Embedding(num_actions + 1, cond_dim)` initialised at `std = 0.5` to match sinusoidal
    MLP scale; index `num_actions` is the classifier-free guidance (CFG) null token.
  - *Continuous:* `Linear(dim + 1, cond_dim) -> GELU -> Linear(cond_dim, cond_dim)`; a trailing
    conditioning-present flag (`1.0` for real actions, `0.0` for unconditional CFG dropout) keeps genuine
    zero actions distinct from dropped conditioning. Callers may pass either `[B, dim]` (implicitly
    conditioned) or `[B, dim + 1]` (explicit `[action, cond_flag]`).
  The sum passes through a 2-layer GELU fusion MLP to produce `cond [B, cond_dim]`.
- **AdaGN residual blocks (`AdaGnResBlock`):**
  `GroupNorm -> GELU -> Conv3x3 -> GroupNorm -> FiLM(AdaGN, zero-init) -> GELU -> Conv3x3 + skip`
  (1×1 skip projection whenever `in_ch != out_ch`).
- **Bottleneck 2-D spatial attention (`BottleneckAttnBlock`):**
  `GroupNorm -> MultiHeadAttention(qk_norm = true)` with precomputed `RoPE2d` tables (registered as
  `Module` buffers so `to_device` transfers them once) plus residual addition.
- **Rectified-Flow x1-residual output:** The zero-initialised output `Conv3x3` predicts the clean frame
  delta `delta = x1_hat - (1 - tau) * c_last` and converts analytically to velocity
  `v_theta = (x1_hat - x_t) / max(1 - t, 0.05)`. At initialisation (`delta = 0`, `tau = 0`), trajectories
  flow directly to the last context frame `c_last` rather than white noise, and the UNet only models the
  noise-free physical transition `x1 - c_last` instead of pushing raw i.i.d. Gaussian noise through
  `GroupNorm -> GELU`.
- **Optional symlog reward & done head (`RewardDoneHead`):** Taps `mid.res1`, applies global average
  pooling over `(H/8, W/8)`, concatenates `cond`, and predicts `reward_symlog [B, 1]` and
  `done_logits [B, 2]` (`[running, done]`) through separate linear heads (so each output is a distinct
  contiguous GPU buffer under `ForwardPlans::run_many`). Scalar and tensor `symlog` / `symexp` helpers
  (`sign(x) * ln(1 + |x|)` and `sign(y) * (exp(|y|) - 1)`) compress multi-order reward scales.
- **Activation checkpointing:** Setting `WorldModelConfig::grad_checkpoint = true` wraps every
  `AdaGnResBlock` and `BottleneckAttnBlock` in `folo_nn::checkpoint_module` during training.

## Model scales

Parameter counts measured with `context_len = 4`, `image_size = [64, 64]`, `Discrete { num_actions: 9 }`,
`predict_reward_done = false`:

| scale | `folo.arch` | channels `[c0, c1, c2, c3]` | blocks/level | attn layers | heads | `time_dim` | `cond_dim` | GN groups | params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TinyTest` | `folo-world-tiny` | `[16, 32, 64, 64]` | 1 | 1 | 2 | 32 | 64 | 4 | 821,587 |
| `Nano` | `folo-world-n` | `[32, 64, 128, 256]` | 1 | 1 | 4 | 64 | 128 | 8 | 7,976,355 |
| `Small` | `folo-world-s` | `[64, 128, 192, 256]` | 2 | 1 | 4 | 128 | 256 | 8 | 16,272,259 |
| `Medium` | `folo-world-m` | `[96, 192, 256, 384]` | 2 | 2 | 6 | 128 | 384 | 8 | 35,246,563 |

## Rectified Flow objective (`FlowObjective`)

Given clean target frame `x1 [B, 3, H, W]` and stacked context `c [B, 3 * L, H, W]` in `[-1, 1]`:

1. **Logit-normal flow time:** Sample `u ~ N(mu, sigma^2)` (`default mu = 0.0, sigma = 1.0`) and map
   `t = clamp(sigmoid(u), 1e-4, 0.95)`.
2. **Linear interpolant & velocity target:** Sample `z0 ~ N(0, I)` on device via Philox
   (`Tensor::randn_on`), form `x_t = (1 - t) * z0 + t * x1`, and target `v* = x1 - z0`.
3. **Context noise augmentation:** With probability `context_noise_prob` (default `0.5`), sample
   `tau ~ U(0, min(cfg.max_context_noise, model.max_context_noise))` and corrupt the context
   `c_tilde = (1 - tau) * c + tau * eps_c`; otherwise `tau = 0`. Conditioning on `tau` prevents
   autoregressive rollout drift when predicted frames replace ground-truth frames.
4. **CFG action dropout:** With probability `cfg_drop_prob` (default `0.1`), replace the discrete
   action with the null token `num_actions` (or zero out continuous action coordinates and set the trailing
   conditioning flag to `0.0`, keeping real zero actions distinct).
5. **Losses (computed in `F32` with autocast disabled):**
   - Velocity MSE: `mean((v_pred - v*)^2)`
   - Optional symlog reward MSE: `reward_loss_weight * mean((r_pred - symlog(r_target))^2)`
   - Optional 2-class terminal CE: `done_loss_weight * mean(-log_softmax(done_logits)[y_done])`

## Training recipe (`WorldTrainer`)

`WorldTrainer` (native-only, `#[cfg(not(target_arch = "wasm32"))]`) drives `folo_data::world::SequenceLoader`
with `FrameNormalize::NegOneToOne`:

- **Parameter groups:** `folo_nn::optim::StandardGroups::from_module` (zero weight decay on `GroupNorm`,
  `RmsNorm`, and all biases).
- **Optimizer:** `AdamW` (default, `lr0 = 3e-4`, `weight_decay = 1e-2`) or `MuSgd`.
- **Schedule:** Warmup-Stable-Decay (`DecayKind::Wsd`, cosine tail over the final 20%) with
  `warmup_bias_lr = 0.0`.
- **EMA:** `PC-PEMA` (`ModelEma::with_power`, updated via `update_with_lf` coupled to the schedule LR factor).
- **AMP:** Optional `folo_core::autocast` + `GradScaler` + `GradAccumulator::unscale_clip`, skipping
  optimizer/EMA/schedule updates on non-finite gradients.
- **Checkpointing & resume:** Saves `weights/last.folo` (full checkpoint including optimizer, schedule,
  EMA, RNG streams, and optional `folo.amp` scaler) and `weights/best.folo` (EMA weights). Resuming via
  `WorldTrainer::resume` is bit-exact on CPU for both `AdamW` and `MuSgd`.
- **Streaming & cancellation:** Accepts an event callback receiving `folo_api::WorldEvent` (`Step`, `Epoch`)
  and an `Arc<AtomicBool>` stop flag.

## ODE sampler & rollout engine (`sampler`, `rollout`)

- **Solvers (`OdeSolver`):** `Euler` (1 NFE/step), `Midpoint` (2 NFE/step), and `Heun` (2 NFE/step on
  interior steps, explicit Euler on the final step at `t = 1`).
- **Classifier-free guidance:** When `cfg_scale != 1.0`, evaluates conditioned and null-action passes and
  combines `v = v_uncond + cfg_scale * (v_cond - v_uncond)`.
- **Zero-upload GPU execution:** Timesteps `t_k`, context noise `tau`, and CFG null actions are created
  with on-device `Tensor::full_with` / `Tensor::zeros_with`, initial noise `z0` is generated on-device via
  Philox `Tensor::randn_on`, and discrete actions (`0..num_actions`) are pre-cached on device by
  `RolloutEngine::new`.
- **Command-list replay (`ForwardPlans::run_many`):** `RolloutEngine::step` compiles the entire multi-step
  ODE integration plus context-window shift (`[frame_1..L-1, next_frame]`) into one cached GPU command
  list keyed by `(solver, num_steps, cfg_scale, tau, clamp_output, context_len, has_reward_done)`.
- **Counterfactual branching:** `RolloutState` holds an immutable device-resident context tensor, step
  count, and Philox counter; `fork_state()` and `restore_state()` are O(1) with zero GPU copies.

## `.folo` world format (`TaskKind::World`)

World weights and checkpoints use the `folo.task = "world"` v1 extension documented in [FORMAT.md](FORMAT.md):

- `folo.task = "world"` (rejected cleanly by detection `ModelFile::open` with `Error::Metadata`).
- `folo.arch`: `"folo-world-tiny"`, `"folo-world-n"`, `"folo-world-s"`, or `"folo-world-m"`.
- `folo.config`: JSON object of `WorldWeightsMeta` containing `"family": "folo-world"`, `"spec": 1`,
  `model` (`WorldModelConfig`), `default_solver`, `default_denoise_steps`, and optional `action_space`.
- `export_world_f16` writes unfused `F16` weights (`fuse = false`, leaving `folo.fused` unset since
  `FlowWorldModel` uses `GroupNorm`, not `BatchNorm`).
- `load_world_weights_from_bytes` and `write_world_weights_to_bytes` are `wasm32`-clean for in-browser
  WebGPU/CPU execution.

## Evaluation (`WorldEvaluator` & `folo-bench`)

`WorldEvaluator` evaluates any `RolloutEngine<W>` against built-in deterministic environments
(`arena`, `breakout`, `drive`) or held-out `WorldDataset` splits, returning `folo_api::WorldEvalReport`
(per-horizon PSNR/SSIM/MSE/motion delta, `copy_last_delta_psnr`, counterfactual `acs_acc` & `acs_div`,
`step_ms`, `fps`, optional `reward_mae` & `done_f1`) plus entity tracking metrics.

For standardised 4-axis benchmarking, wrap `RolloutEngine<FlowWorldModel>` in `folo_bench::world::WorldEntry`
(as shown in [examples/world-arena/main.rs](../examples/world-arena/main.rs) and
`crates/folo-world/tests/convergence.rs`).

## Benchmarks (RTX 4080 SUPER)

Measured with `cargo bench -p folo-world --bench rollout` on **NVIDIA GeForce RTX 4080 SUPER**
(Vulkan, `shader_f16 = true`), `folo-world-n` (7,976,355 params) at **64×64**, `context_len = 4`,
`batch = 1`, 30 timed steps after 4 warmup steps (with `ForwardPlans::run_many` achieving 30/30 plan
replays in every mode):

| precision & solver | mode | ms / step | interactive FPS | `ForwardPlans` replays |
|---|---|---:|---:|---:|
| F32 1-step Euler | eager | 1.379 | 724.9 | 0/30 |
| F32 1-step Euler | `ForwardPlans` | **1.168** | **856.4** | 30/30 |
| F32 3-step Euler | eager | 3.520 | 284.1 | 0/30 |
| F32 3-step Euler | `ForwardPlans` | **3.420** | **292.4** | 30/30 |
| F32 2-step Midpoint | eager | 4.716 | 212.0 | 0/30 |
| F32 2-step Midpoint | `ForwardPlans` | **4.646** | **215.2** | 30/30 |
| F16 1-step Euler | eager | 1.453 | 688.1 | 0/30 |
| F16 1-step Euler | `ForwardPlans` | **1.291** | **774.4** | 30/30 |
| F16 3-step Euler | eager | 3.938 | 254.0 | 0/30 |
| F16 3-step Euler | `ForwardPlans` | **3.793** | **263.6** | 30/30 |
| F16 2-step Midpoint | eager | 6.118 | 163.5 | 0/30 |
| F16 2-step Midpoint | `ForwardPlans` | **5.084** | **196.7** | 30/30 |

## CPU CI convergence gate

`crates/folo-world/tests/convergence.rs` trains `folo-world-tiny` deterministically from scratch on
synthetic 32×32 `arena` episodes in **< 5 s** on CPU and evaluates it via
`folo_bench::world::evaluate_world_entry("arena", ...)`:

- Flow loss drops by ~45% (`0.0971 -> 0.0537`),
- 2-step rollout PSNR reaches `19.27 dB` vs copy-last `18.64 dB` (`copy_last_delta_psnr = +0.63 dB > 0`),
- Counterfactual action sensitivity reaches `acs_accuracy = 1.0` (`>= 0.5`) with `acs_divergence = 0.0111 > 0`.

## Further reading

- [crates/folo-world/README.md](../crates/folo-world/README.md): file-by-file module map.
- [examples/world-arena/README.md](../examples/world-arena/README.md): runnable synth → train → rollout → eval walkthrough.
- [FORMAT.md](FORMAT.md): `.folo` `TaskKind::World` container spec.
- [ARCHITECTURE.md](ARCHITECTURE.md): crate graph and dependency rules.
