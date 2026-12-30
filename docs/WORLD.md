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
  mid.res1 (AdaGnResBlock)              │                                    │
  optional mid.memory (SpatialMemoryCell│                                    │
      ConvGRU on [mid1, h_{t-1}] -> h_t)┼──┐                                 │
  M × BottleneckAttnBlock               │  │                                 │
      (GroupNorm + MultiHeadAttention   │  │                                 │
       with QK-RMSNorm & RoPE2d + skip) │  │                                 │
  mid.res2 (AdaGnResBlock)              │  │                                 │
   │                                    │  │                                 │
   ▼                                    │  │                                 │
Decoder (4 levels: H/8 -> H/4 -> H/2 -> H) │                                 │
  per level: cat([feat, skip], dim=1)   │  │                                 │
             B × AdaGnResBlock (2*c->c) │  │                                 │
             Upsample(2) + Conv3x3 (3..1)  │                                 │
   │                                    │  │                                 │
   ▼                                    │  │                                 │
GroupNorm -> FiLM(AdaGN) -> GELU ───────┼──┼──► optional RewardDoneHead      │
   │                                    │       (multi-scale GAP+GMP of      │
   ▼                                    │        mid.res1 + out_feat + cond  │
Conv3x3(c0 -> 3, zero-init) = delta     │        -> symlog r, done[2])       │
   │
   ▼
x1_hat = (1 - tau) * c_last + delta,   v_theta = (x1_hat - x_t) / max(1 - t, 0.05)
```

### Key building blocks

- **Native Diffusion Transformer backbone (`DiTWorldModel`, `LatentDiTWorldModel`):** Alongside the 4-level
  UNet (`FlowWorldModel`), `crates/folo-world/src/model/dit/` provides a Diffusion Transformer backbone
  (`DiTScale::{TinyTest, Nano, Small, Medium}`) implementing the exact same `WorldModel` and `Module` traits.
  It uses a `Conv2d` patchify stem (`kernel = stride = patch_size`), `CondEmbed`, `depth × DiTBlock`
  (zero-initialised `AdaLNZero`, non-affine `LayerNorm`, QK-RMSNorm `MultiHeadAttention` with precomputed
  `RoPE2d`, and bias-free `SwiGluFfn`), optional midpoint `SpatialMemoryCell` or `DeltaMemoryCell` on the patch grid, optional
  token-pooled `DiTRewardDoneHead`, and a zero-initialised `FiLM` + unpatchify head using the same
  Rectified-Flow `x1`-residual parameterization — compiling cleanly to `wasm32-unknown-unknown` and replaying
  under `ForwardPlans::run_many`. Three strictly opt-in, `.folo`-backward-compatible flags on `DiTWorldConfig`
  (omitted on JSON serialisation when at their defaults so existing configs stay byte-identical) unlock
  frontier architectural upgrades:
  - `diff_attn: bool` (default `false`): replaces standard self-attention with `folo_nn::DiffMultiHeadAttention`
    (paired Q/K subspaces of width `head_dim / 2`, depth-scheduled `lambda_init`, per-head `subln`, and
    2-D RoPE sized to `qk_head_dim`; requires `head_dim >= 8` divisible by 8).
  - `mhc_streams: usize` (default `0`; valid `0` or `2..=8`): lifts token activations to `S` parallel residual
    streams routed across every attention and SwiGLU sub-layer via Birkhoff-constrained
    `folo_nn::ManifoldHyperConnect` (`H_post = 1.0` with zero-init `AdaLNZero` gates for exact step-0
    identity without a `0 × 0` gradient saddle point; all routing biases/gates and DiffAttn `lambda_*`
    vectors stay in `StandardGroups::bn` with zero weight decay and no Muon orthogonalisation).
  - `loop_steps: usize` (default `1`; valid `1..=8`): weight-shared recurrent loop depth over the transformer
    stack modulated per step by zero-init `folo_nn::LoopedStepModulator` (zero extra parameters when `== 1`).
- **WebGPU-portable fused GPU inference kernels (`src/model/fused_ops.rs`):** Under `!is_grad_enabled()` on
  GPU (`FOLO_NO_FUSED_WORLD_OPS=1` disables for paired A/B benchmarking), `FlowWorldModel` (`AdaGnResBlock`,
  `BottleneckAttnBlock`, `out_norm`) and `WorldVae` route `GroupNorm + optional AdaGN/FiLM + optional GELU`
  through single-dispatch 6-buffer `folo_gpu::group_norm_film_act` (`adagn_act`, zero stats-buffer allocation,
  32-wide subgroup reductions on register-cached groups with a balanced zero-subgroup portable tree on streaming
  groups and WebGPU adapters) on register-cached layers (`units <= 1024`), high-occupancy batches (`B * G >= 64`),
  non-subgroup adapters, and 6-buffer WebGPU adapters (keeping multi-workgroup spatial-split `gn_film_fwd` on
  huge single-stream desktop layers). `DiTWorldModel` (`DiffMultiHeadAttention`) dispatches
  `folo_gpu::qk_rmsnorm_rope2d` for both `Q` and `K` (`4 → 2` dispatches per block) on every GPU with
  `max_storage_buffers >= 7`, while standard `MultiHeadAttention` (`DiTBlock` & `BottleneckAttnBlock`) keeps
  1-dispatch packed `qkv_qk_norm_rope2d` on `>= 10`-buffer GPUs and automatically routes through 7-buffer
  `folo_gpu::qk_rmsnorm_rope2d` on 7–9 buffer WebGPU adapters. On single-stream `DiTWorldModel` (`mhc_streams < 2`)
  with `autocast_dtype().is_none()`, every block pipelines `out_proj.bias + gate + residual + next LayerNorm/AdaLN`
  into 8-buffer `folo_gpu::try_norm_residual_adaln` (`norm_res_fwd`, skipping `x_out` writeback on `final_norm`),
  and uses 5-buffer `folo_gpu::try_gated_residual_add` (`gated_res_add`) at loop/memory boundaries.
- **Spatial codec boundary (`SpatialCodec`, `WorldVae`, `LatentFlowWorldModel`):** `PixelIdentityCodec`
  maps RGB pixels `[0, 1]` ↔ `[-1, 1]` (`latent_channels = 3`, `spatial_downsample = 1`), while
  `WorldVae` implements a compact ResNet-style convolutional VAE (`4×` or `8×` spatial downsampling,
  arbitrary `latent_channels`, runtime `latent_scale`, selectable decoder 2× upsampling via
  `VaeUpsample::{Nearest, PixelShuffle}` with `Nearest` default commuting `norm1` and the `1×1` skip
  before `conv2d_up2x` and `PixelShuffle` using `Conv3x3(in_ch -> 4 * out_ch) -> pixel_shuffle(2)` +
  `VaeResBlock`, fused residual `conv2d_add`, zero-copy `mu`-only inference encoding, and smooth
  `tanh` / `(tanh(x) + 1) / 2` RGB output via `SpatialCodec::{encode_neg_one, decode_neg_one}`)
  satisfying the same `SpatialCodec` trait with zero host uploads and full
  `ForwardPlans::run_many` + `wasm32` support. `WorldVaeTrainer` trains `WorldVae` with a composite `F32`
  objective (`VaeLossConfig`: Charbonnier L1 `1.0`, MSE `1.0`, spatial-gradient `0.5`, differentiable
  valid-window `5×5`/`3×3` patch `1 - SSIM` `0.25`, 2nd-order `d2x`/`d2y` Charbonnier Laplacian `0.25`,
  and KL `1e-5`; legacy configs omitting `loss` or the new weights deserialise `ssim_weight = 0.0` and
  `laplacian_weight = 0.0`), linear KL warmup (`kl_warmup_epochs = 2`, legacy serde `0`, with fixed-KL
  fallback checkpoint ranking when no validation split is attached), `PC-PEMA` (`use_ema`), optional `f16`
  AMP + `GradScaler` (`amp`), optional RAM episode caching (`cache_ram` via `WorldRamCache`), per-epoch
  progress callbacks (`WorldVaeEpochEvent`), opt-in deterministic training-only domain-generalization
  augmentation (`WorldVaeTrainConfig::augment` / `VaeAugmentConfig`: horizontal flip, photometric
  brightness/contrast/white-balance jitter, and encoder-only denoising sensor noise via
  `augment_vae_pair` / `augment_vae_batch`, all `0.0` by default; unseen-venue robustness evaluated via
  `evaluate_vae_domain_shift` on CPU `F32` / native GPU and `evaluate_vae_domain_shift_async` on WebGPU),
  and deterministic post-training
  `latent_scale = (1.0 / std(mu)).clamp(0.05, 20.0)` calibration (`calibrate_latent_scale`, default `true`)
  so saved `.folo` weights produce unit-std latents matching Rectified Flow's `z0 ~ N(0, I)`. `FlowWorldModel` accepts arbitrary `WorldModelConfig::latent_channels` (default `3`,
  omitted on serialisation when `== 3` for byte-compatibility) and `WorldModelConfig::latent_space` (default
  `false`, required `true` for latent backbones), and `LatentFlowWorldModel` pairs a `FlowWorldModel` with
  an owned `WorldVae` (cloneable via `WorldVae::clone_weights`) so samplers and `RolloutEngine` execute
  high-resolution 256×256+ latent rollouts directly without clipping Gaussian latents to `[-1, 1]`.
- **Joint conditioning (`CondEmbed`):** Encodes flow time `t` and context noise level `tau` (each scaled
  by `1000.0`) via `folo_nn::SinusoidalTimeEmbedding` (precomputed `"freqs"` buffers — zero GPU uploads
  during forward) plus two-layer GELU MLPs, summed with the `context_len`-step action-history encoder
  (`slot_dim = max(cond_dim / context_len, 16)`):
  - *Discrete:* `Embedding(num_actions + 1, slot_dim)` initialised at `std = 0.5` followed by
    `Linear(context_len * slot_dim, cond_dim)`; index `num_actions` is the CFG / missing-history null token.
    Accepts `[B, L]` (full action history `[a_{t-L+1}..a_t]`) or `[B]` / `[B, 1]` (left-padded with null
    tokens on-device).
  - *Continuous:* `Linear(dim + 1, slot_dim) -> GELU -> flatten -> Linear(context_len * slot_dim, cond_dim)`;
    a trailing per-step conditioning-present flag (`1.0` real action, `0.0` CFG dropout or absent pre-reset
    history) keeps genuine zero actions distinct from dropped conditioning. Accepts `[B, L, dim]`,
    `[B, L, dim + 1]`, `[B, dim]`, or `[B, dim + 1]`.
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
- **Optional multi-scale symlog reward & done head (`RewardDoneHead`):** In `spec = 3`, taps **both**
  `mid.res1` (`H/8`, `GAP + GMP`, `2 * c3`) **and** the full-resolution decoder output feature map `feat`
  right after `out_film.modulate_4d(&feat, &cond).gelu()` before `out_conv` (`H×W`, `GAP + GMP`, `2 * c0`)
  concatenated with `cond` (`2 * c3 + 2 * c0 + cond_dim -> cond_dim`), preserving both global context and
  fine 2-px object-boundary contact events with zero extra convolutions, and predicts `reward_symlog [B, 1]`
  and `done_logits [B, 2]` (`[running, done]`) through separate linear heads (so each output is a distinct
  contiguous GPU buffer under `ForwardPlans::run_many`). Legacy `spec = 2` (bottleneck GAP+GMP) and
  `spec = 1` (bottleneck GAP-only) heads remain supported for loading, rollout, and resume. Scalar and
  tensor `symlog` / `symexp` helpers (`sign(x) * ln(1 + |x|)` and `sign(y) * (exp(|y|) - 1)`) compress
  multi-order reward scales.
- **Optional recurrent spatial bottleneck memory (`SpatialMemoryCell` & `DeltaMemoryCell`, opt-in via
  `WorldModelConfig::memory_channels` and `WorldModelConfig::memory_kind`):**
  When `memory_channels > 0` (default `0` = stateless Markov, with `memory_kind = MemoryKind::ConvGru`
  omitted on serialisation when default for 100% weight and JSON compatibility with existing `.folo` files),
  either of two bottleneck memory cells operates at `mid.res1` (UNet) or the midpoint transformer grid (DiT):
  - *`MemoryKind::ConvGru` (`SpatialMemoryCell`, default):* compact 2-D ConvGRU on `[B, C_mem, H/8, W/8]`
    (e.g., `8×8 × 64 = 16 KB` at 64×64): `feat_proj = proj_in(GroupNorm(feat))`,
    `[r, z] = sigmoid(gates_conv(cat([feat_proj, h_prev])))` (update gate bias initialised to `-1.5` for
    long-horizon gradient retention), `h_cand = tanh(cand_conv(cat([feat_proj, r * h_prev])))`,
    `h_next = (1 - z) * h_prev + z * h_cand`, and residual injection `feat_out = feat + fuse_out(GroupNorm(h_next))`
    with a **zero-initialised** `Conv1x1` `fuse_out` so step-0 behaviour matches the stateless baseline.
  - *`MemoryKind::DeltaNet` (`DeltaMemoryCell`):* matrix-valued Gated DeltaNet + Titans/MIRAS associative
    memory maintaining a resolution-independent state `S_t` packed as `[B, C_mem, head_dim, 1]`
    (`C_mem = H_heads * head_dim`, reshaped to `[B, H_heads, d, d]`). Per-head spatial salience pooling
    projects normalized bottleneck features to L2-normalized spatial queries `q_t` and unit keys `k_t`,
    values `v_t`, chrono-initialized retention decay `alpha_t = sigmoid(w_alpha)` (near `1` across fast-to-slow
    heads), and conservative Householder write rate `beta_t = sigmoid(w_beta)`. In strict `F32` (never
    quantized under AMP `F16`), computes decayed surprise `e_t = v_t - (alpha_t * S_{t-1}) k_t`, applies the
    strictly contractive rank-1 Householder erasure + write
    `S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t * v_t k_t^T`, retrieves spatially via
    `o_t = S_t q_t`, and injects residually through `GroupNorm` + zero-initialised `Conv1x1` `fuse_out`
    (exact step-0 identity).
- **Activation checkpointing:** Setting `WorldModelConfig::grad_checkpoint = true` wraps every
  `AdaGnResBlock` and `BottleneckAttnBlock` in `folo_nn::checkpoint_module` during training.

## Model scales

Parameter counts measured with `context_len = 4`, `image_size = [64, 64]`, `Discrete { num_actions: 9 }`,
`predict_reward_done = false`:

| scale | `folo.arch` | channels `[c0, c1, c2, c3]` | blocks/level | attn layers | heads | `time_dim` | `cond_dim` | GN groups | params |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TinyTest` | `folo-world-tiny` | `[16, 32, 64, 64]` | 1 | 1 | 2 | 32 | 64 | 4 | 825,267 |
| `Nano` | `folo-world-n` | `[64, 96, 128, 192]` | 1 | 1 | 4 | 64 | 128 | 8 | 5,861,827 |
| `Small` | `folo-world-s` | `[64, 128, 192, 256]` | 2 | 1 | 4 | 128 | 256 | 8 | 16,336,131 |
| `Medium` | `folo-world-m` | `[96, 192, 256, 384]` | 2 | 2 | 6 | 128 | 384 | 8 | 35,391,523 |

## Rectified Flow objective (`FlowObjective`)

Given clean target `x1 [B, C_z, H_z, W_z]` and stacked context `c [B, C_z * L, H_z, W_z]` (`C_z = 3` RGB
in `[-1, 1]` for pixel-space models, or `C_z = latent_channels` in scaled codec latent space):

1. **Shifted logit-normal + boundary flow time:** With probability `t_zero_prob` (default `0.20`), set
   `t = 0.0` so step-0 of 1-step and few-step Euler rollouts is densely supervised; otherwise sample
   `u ~ N(mu, sigma^2)` (default `mu = -0.55, sigma = 1.0`) and map `t = clamp(sigmoid(u), 1e-4, 0.95)`.
2. **Linear interpolant & velocity target:** Sample `z0 ~ N(0, I)` on device via Philox
   (`Tensor::randn_on`), form `x_t = (1 - t) * z0 + t * x1`, and target `v* = x1 - z0`.
3. **Context noise augmentation:** With probability `context_noise_prob` (default `0.15`), sample
   `tau ~ U(0, min(cfg.max_context_noise, model.max_context_noise))` (default `max_context_noise = 0.10`)
   and corrupt the context `c_tilde = (1 - tau) * c + tau * eps_c`; otherwise `tau = 0`. Conditioning on
   `tau` prevents autoregressive rollout drift without degrading clean-context sprite detail.
4. **Zero-sync CFG action dropout:** With probability `cfg_drop_prob` (default `0.1`), replace all `L` action
   history slots on device (no GPU→CPU download) via `Tensor::stack` + `gather` with the discrete null token
   `num_actions` (or zero out continuous action coordinates and set the trailing conditioning flags to `0.0`,
   keeping real zero actions distinct). Padded start-of-episode slots also receive null tokens via
   `SequenceBatch::step_mask`.
5. **Losses (computed in `F32` with autocast disabled):**
   - Balanced `x1`-space flow MSE (`x1_loss_weighting = true`, default):
     `x1_err = (v_pred - v*) * (1 - t) == x1_hat - x1`, minimising `mean(x1_err^2)` to eliminate the
     `1 / (1 - t)^2` (up to 400×) gradient skew near `t = 0.95` while keeping unweighted velocity MSE
     selectable via `x1_loss_weighting = false`.
   - Smooth zero-anchored Charbonnier L1 (`l1_loss_weight = 0.10`, default; `0.0` legacy serde):
     `mean(sqrt(x1_err^2 + 1e-4) - 1e-2)` for crisp sprite boundaries without static-background chatter.
   - Edge-preserving spatial-gradient MSE (`edge_loss_weight = 0.20`, default; `0.0` legacy serde):
     `0.5 * (mean(dx(x1_err)^2) + mean(dy(x1_err)^2))` using linear finite differences on `x1_err`.
   - Optional Rectified-Flow Self-Consistency / Shortcut distillation (`shortcut_consistency_weight`,
     default `0.0` disabled; `shortcut_dt` in `(0.0, 0.5]`, default `0.25`; `shortcut_batch_fraction`
     in `(0.0, 1.0]`, default `0.25`): on a deterministic leading sub-batch slice (`ceil(B * fraction)`),
     samples `t_sc ~ U[0, min(1 - 2 * dt, 0.95 - dt))` (or exact `0.0` when `dt == 0.5`) on device, runs two detached
     `no_grad()` half-steps of size `dt` through the teacher (EMA shadow model when available, else the
     current model detached) to form the straight-line chord target `v_target = 0.5 * (v_1 + v_2)`, and
     minimises `mean((v_pred - v_target)^2)` on the differentiable student pass — straightening ODE
     trajectories for 1–2 step real-time rollouts on both `FlowWorldModel` and `DiTWorldModel` with
     zero GPU sync stalls and zero `.folo` format changes.
   - Optional Split-MeanFlow algebraic interval-splitting consistency (`meanflow_weight`, default `0.0`
     disabled and omitted on serialisation; `meanflow_batch_fraction` in `(0.0, 1.0]`, default `0.25`;
     `meanflow_split_ratio` in `(0.0, 0.5]`, default `0.25` sampling `lambda ~ U[0.25, 0.75]`): on a
     deterministic leading sub-batch slice, samples macro-intervals `[r, t]` (`0 <= r < t <= 0.95`,
     `t - r >= 0.05`) and midpoint `m = r + lambda * (t - r)` on device, evaluates the detached teacher
     (`no_grad()`) across `(r, m)` and `(m, t)` along the flow trajectory, and enforces the exact
     first-order algebraic interval-additivity identity
     `u_target(z_r, r, t) = ((m - r)/(t - r)) * u_stop(z_r, r, m) + ((t - m)/(t - r)) * u_stop(z_m, m, t)`
     (`split_meanflow_target`) with zero JVP overhead, full `wgpu`/`wasm32` compatibility, and zero `.folo`
     format changes — directly straightening macro-intervals for sharp 1-NFE and 2-NFE rollouts.
   - Optional low-`t`-weighted (`aux_low_t_weighting = true`, default; `false` legacy serde) auxiliary heads:
     per-sample `(1 - t)` weighting suppresses high-`t` ground-truth `x1` leakage into `RewardDoneHead` so
     reward & termination predictions are accurate at `t = 0.0` and low `t`:
     - Symlog reward MSE: `reward_loss_weight` (default `0.05`).
     - Positive-weighted 2-class terminal CE: `done_loss_weight` (default `0.02`) with `done_pos_weight`
       (default `1.0`, paired with `terminal_oversample = 4` in `WorldTrainer` so rare terminations receive
       a 4× positive-class odds lift via oversampling rather than compounding a 16× shift from stacking
       loss weighting on top; binary one-hot targets are built purely on device via `ne(0.0)` with zero
       GPU→CPU readbacks, and rollout evaluates the raw logit ordering).

## Paired exploration

When a simulator has inertia, changing direction every step can leave most of the track
unseen. Try `--policy paired` with `world synth` or `omni synth` to cover longer paths
while varying each control. The default remains `mixed`.

```bash
folo omni synth --env drive --continuous --policy paired --episodes 220 --steps 32 --size 64 --seed 781325 --out ./drive-pairs
```

For each continuous axis, draw a base command once per episode. In normalized coordinates,
draw independent uniform samples from `[-1, 1]`, using a fresh `u` per axis and a fresh `v`
per axis and pair.

```text
b = (0.25 + 0.75 |u|) × (−1 if u < 0 else 1)
d = 0.5 (1 − |b|) v
actions = b + d, b − d
```

Map both actions to the recorded bounds. The average of each complete pair is `b`.
The perturbation shrinks near either limit so neither action needs clipping. An episode
can end after the first action of a pair. On a discrete space the policy samples one
uniform action per pair and repeats it. Neither mode needs expert actions.

Use this for collecting training data. Long runs in one direction can push a paddle
against the edge or move an agent away from a goal. Check coverage and evaluate the
trained policy on fresh starts. In Rust, use `PolicyKind::Paired` and reset the
`ScriptedPolicy` at each episode boundary.

## Training recipe (`WorldTrainer`)

`WorldTrainer` (native-only, `#[cfg(not(target_arch = "wasm32"))]`) drives `folo_data::world::SequenceLoader`
with `FrameNormalize::NegOneToOne` for pixel-space runs, or `LatentEpisodeCache` for VAE latent-space runs:

- **Latent-space training & pre-encoded cache (`WorldTrainer::new_latent`, `LatentEpisodeCache`):** Passing a
  frozen `WorldVae` to `WorldTrainer::new_latent` (or reusing a pre-built `LatentEpisodeCache`) encodes every
  training episode once up front in `no_grad` batches sized automatically by `auto_latent_encode_batch` to stay
  within the 64 MiB GPU binding budget (optionally pre-encoding horizontally flipped frames when `augment.flip_lr > 0`).
  The CPU pool decodes the frames of a batch in parallel while the GPU still encodes up to three earlier ones.
  Subsequent epochs slice compact host `f32` latent tensors directly without re-running `WorldVae::encode`. A
  deterministic 64-bit FNV-1a VAE fingerprint covering config, `latent_scale`, and every parameter tensor is verified
  on cache reuse and checkpoint resume so mismatched VAEs or recalibrated scales are rejected early.
- **In-RAM episode cache (`WorldRamCache`, `WorldTrainConfig::cache_ram`):** For pixel-space training, setting
  `cache_ram = true` decodes and resizes training episodes once into host RAM under FOLO's process-wide 80% memory
  budget (`world_ram_cache_bytes`), eliminating per-epoch PNG/JPEG decode overhead on disk-backed datasets.
- **Temporally consistent sequence augmentation (`SequenceAugmentConfig`, `infer_flip_action_map`):**
  `WorldTrainConfig::augment` applies consistent per-window HSV color jitter, brightness/contrast & white-balance
  color-temperature LUTs, grayscale, 3×3 blur, Irwin-Hall sensor noise, pre-resize zoom/crop, constant-padded
  translation (with exact `FrameBox` remapping/clipping), and action-mapped horizontal flips (`FlipActionMap`,
  automatically inferred from discrete action names or continuous steering axes via
  `folo_data::world::import::infer_flip_action_map`) to training windows only (never validation).
  `SequenceAugmentConfig::domain_generalization()` provides a non-destructive unseen-venue preset. Latent-space
  pre-encoded training supports `flip_lr` with `flip_action_map` and rejects pixel-space augmentations.
- **Custom dataset importers (`folo_data::world::import`):** Real-world and custom RL/robotics recordings can be
  imported into packed `.fep` shards or loose `frames/` datasets via `import_frames_with_log` (single or multi-episode
  `frames/` + CSV/JSONL action logs with timestamp alignment), `import_video_with_log` (MP4/MKV/WebM/AVI via system
  `ffmpeg` with optional fixed-length episode chunking), and `import_episodes_jsonl` (Gymnasium/Atari/LeRobot exports).
  When opening loose World or Omni episodes, `open_world` collects file sizes as it lists the images in each
  `frames/` directory. It sorts frames by filename, so use zero-padded numbers for chronological order.
  The split byte count includes frame files (following symlinks), `steps.jsonl` and any `meta.json`.
- **Terminal-transition oversampling:** `terminal_oversample` (`1..=64`, default `4` when
  `predict_reward_done && train_ds.has_dones()`, legacy serde default `1`) deterministically repeats
  windows containing a `DoneFlag::Terminated` rollout transition in `SequenceLoader` without modifying
  validation.
- **Autoregressive Self-Forcing:** `self_forcing_prob` (default `0.20`, legacy serde default `0.0`) activates
  after `warmup_iters` for both single-step (`bptt_steps == 1`) and multi-step truncated BPTT (`bptt_steps > 1`)
  training, with an optional linear curriculum ramp `self_forcing_ramp_epochs` (default `0` = immediate post-warmup
  switch; when `> 0`, linearly ramps effective Self-Forcing probability from `0.0` at `step == warmup_iters` to
  `self_forcing_prob` over `self_forcing_ramp_epochs * steps_per_epoch` optimizer steps). Detached (`no_grad`)
  1-step `t = 0` model predictions (clamped to `[-1, 1]` in pixel space, unclamped when `latent_space = true`,
  skipping left-padded/terminal/truncated predecessors) replace the trailing context slot(s) so the UNet,
  `SpatialMemoryCell`, and `RewardDoneHead` train directly on the model's own autoregressive rollout distribution:
  - *Single-step (`bptt_steps == 1`):* controlled by `self_forcing_steps` (`1..=context_len`, default `1`, ignored
    when `bptt_steps > 1`). Requests `K = self_forcing_steps` preceding context frames (`T = L + K + 1`, keeping
    `rollout_len = 1` so 100% of episode-final terminal transitions remain included) and chains `K` detached
    1-step `t = 0` predictions through the sliding context window to substitute slots `[L - K .. L]` on each lane's
    contiguous non-boundary suffix (`step_mask != 0 && dones == 0`). Multi-step chains (`K > 1`) also reset
    sliding contexts to `RepeatFirst` and null pre-reset actions across interior episode boundaries so frames never
    leak across episodes, while `K == 1` preserves bit-exact legacy checkpoint continuity. When
    `memory_channels > 0`, both the generated predecessors and supervised transition start from zero recurrent state.
    Direct `WorldTrainer::step_batch` calls keep `prefix_offset = 0` (first-target supervision without single-step
    Self-Forcing) for backward compatibility with external batch callers.
  - *Multi-step BPTT (`bptt_steps > 1`):* on each unroll step `k = 1..bptt_steps`, samples a deterministic
    per-lane Bernoulli subset using the effective (ramped) Self-Forcing probability over eligible non-boundary,
    unpadded lanes (`step_mask != 0 && dones == 0` at step
    `k - 1`), compacts only the selected lanes via `index_select` for the detached `t = 0` prediction from step
    `k - 1`'s context, action, and detached incoming recurrent state, and merges the predicted frames into
    slot `L - 1` (keeping older context slots `0..L-2` at ground truth while letting consecutive selected steps
    chain through step `k - 1`'s self-forced newest slot) and preserving differentiable BPTT memory threading
    `h_0 -> ... -> h_{K-1}`. Interior episode boundaries (`dones != 0`) reset `h`, pad pre-boundary context slots
    with `RepeatFirst` and null action tokens, and skip substitution so predictions never leak across episodes;
    setting `self_forcing_prob == 0.0` (or staying within `warmup_iters`) incurs zero extra forward passes.
    Legacy BPTT checkpoints omitting the `"bptt_self_forcing"` marker resume in their original teacher-forced
    mode for bit-exact continuity.
- **Diffusion Forcing per-frame context noise (`WorldTrainConfig::context_noise_std`, `apply_context_noise`):**
  Opt-in per-context-frame zero-mean Gaussian noise augmentation (`default 0.0` disabled). When `> 0.0`,
  draws an independent on-device Philox noise level `u_{b, k} ~ U[0, 1)` for every sample `b` and context
  slot `k in 0..context_len` and adds `(u_{b, k} * context_noise_std) * eps` (`eps ~ N(0, I)`) to the
  conditioned context frames across single-step, BPTT memory, and latent training (clamping to `[-1, 1]` in
  pixel space while keeping latent Gaussian scales unclamped). Targets (`x1`), reward/done labels, and
  Self-Forcing ground truth remain clean, reducing long-horizon autoregressive rollout drift with zero host-GPU
  syncs and zero checkpoint format changes.

- **Parameter groups:** `folo_nn::optim::StandardGroups::from_module` (zero weight decay on `GroupNorm`,
  `RmsNorm`, and all biases).
- **Optimizer:** `AdamW` (default, `lr0 = 3e-4`, `weight_decay = 1e-2`) or `MuSgd`.
- **Schedule:** Warmup-Stable-Decay (`DecayKind::Wsd`, cosine tail over the final 20%) with
  `warmup_bias_lr = 0.0`.
- **EMA:** `PC-PEMA` (`ModelEma::with_power`, updated via `update_with_lf` coupled to the schedule LR factor).
- **AMP:** Optional `folo_core::autocast` + `GradScaler`, skipping optimizer/EMA/schedule updates on
  non-finite gradients.
- **Host waits:** The losses and the finite check of the gradients come back in
  [one readback per optimizer step](#one-readback-per-optimizer-step), also with gradient accumulation.
- **Truncated BPTT (`WorldTrainConfig::bptt_steps`):** Default `1` (single-step Markov). Setting
  `bptt_steps > 1` (e.g. `4`–`9`) configures `SequenceLoader` with `rollout_len = bptt_steps` and unrolls
  `FlowObjective::compute_loss_with_memory` sequentially across consecutive steps, threading autograd
  gradients through `h_0 -> h_1 -> ... -> h_{K-1}`, resetting hidden states and severing BPTT gradients at
  episode boundaries (`dones != 0`), applying per-lane BPTT Self-Forcing on unroll steps `k > 0` when
  `self_forcing_prob > 0.0` after warmup, and averaging the loss across the unroll window.
- **Checkpointing & resume:** Saves `weights/last.folo` (full checkpoint including optimizer, schedule,
  EMA, RNG streams, and optional `folo.amp` scaler) and `weights/best.folo` (EMA weights). Resuming via
  `WorldTrainer::resume` is bit-exact on CPU for both `AdamW` and `MuSgd` (including recurrent BPTT runs).
- **Streaming & cancellation:** Accepts an event callback receiving `folo_api::WorldEvent` (`Step`, `Epoch`)
  and an `Arc<AtomicBool>` stop flag.

## ODE sampler & rollout engine (`sampler`, `rollout`)

- **Solvers (`OdeSolver`) & schedules (`TimeSchedule`):** `Euler` (1 NFE/step), `UniPc2` (2nd-order
  variable-step Adams-Bashforth / UniPC multi-step predictor at strictly **1 NFE/step**: explicit Euler on
  step `0`, then `x_{k+1} = x_k + dt_k * (v_k + 0.5 * (dt_k / dt_{k-1}) * (v_k - v_{k-1}))` on steps `k >= 1`,
  achieving `O(dt^2)` convergence on uniform and non-uniform schedules at half the NFEs of `Midpoint`/`Heun`),
  `Midpoint` (2 NFE/step), and `Heun` (2 NFE/step on interior steps, explicit Euler on the final step at
  `t = 1`), evaluated along `TimeSchedule::Uniform` (`t_k = k / N`, default), `TimeSchedule::Shifted(s)`
  (`t(u) = s * u / ((1 - u) + s * u)` for finite `s > 0`, allocating finer steps near `t = 1` when `s > 1`),
  or `TimeSchedule::Cosine` (`0.5 * (1 - cos(pi * u))`).
- **Classifier-free guidance & variance rescaling:** When `cfg_scale != 1.0`, evaluates conditioned and
  null-action passes and combines `v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)`. Optional
  `cfg_rescale` (`phi` in `[0.0, 1.0]`, default `0.0`; Lin et al., 2024) rescales each sample's guided
  velocity in `F32` on device to match `std(v_cond)` (`v_rescaled = v_cfg * (std_cond / std_cfg)` when
  `std_cfg > 1e-6`, falling back to `v_cfg` on degenerate zero-variance fields, blended as
  `phi * v_rescaled + (1 - phi) * v_cfg`) to prevent over-saturation at high CFG scales.
- **Deterministic zero-noise init:** Setting `SampleConfig::deterministic_init = true` (default `false`)
  starts the ODE at `z0 = 0` instead of Gaussian noise `N(0, I)` (leaving the RNG stream untouched in
  `sample_next_frame*` and yielding seed-independent deterministic ODE trajectories in `RolloutEngine` and
  `BatchedRolloutEngine`, while caller-supplied `sample_next_frame_from_noise*` always honors `z0`).
- **[Opposite-noise forecasts](notes/opposite-noise.md).** `SampleConfig::with_antithetic_mean(true)`
  solves from the same draw and its negative with the same incoming memory. It averages
  raw endpoints, symlog rewards, termination logits and next memory before any correction.
  The pair advances history once. It doubles the velocity evaluations and is incompatible
  with `deterministic_init`. Each trajectory follows the same solver and guidance rules.
- **[Local RGB feedback](#local-rgb-feedback).** Optionally correct the final frame before inserting it into the next context. This leaves the current solve and its raw endpoint available for diagnostics.
- **Factored velocity evaluation.** In a no-grad solve with repeated forwards, the UNet, DiT and
  their latent wrappers keep all `K` evaluations and `G` branches per evaluation (`1` normally,
  `2` with CFG). Only the frame trajectory depends on the preceding velocity.
  - Across the solve, encode the context noise level `U(tau)` once and each action history `A(a)`
    once, keeping separate real and null entries. Compute the residual base `(1 - tau) * c_last`
    once in the output dtype. Predict reward and done only on the last conditioned forward.
  - Within a CFG pair, both branches see the same `x_t` and `t`. Compute the input convolution,
    `T(t) + U(tau)` and `max(1 - t, 0.05)` once per pair. Each branch still runs the fusion MLP on
    `(T(t) + U(tau)) + A(a)`, preserving floating-point addition order. Heun can visit the same time
    with a different state, so every new evaluation gets a fresh stem.
  - For eligible single-stream GPU solves of up to eight steps, form a row for each time and branch,
    `C[i,g] = MLP((T(t_i) + U(tau)) + A(a_g))`. Each block projects the whole table once.
    At stage `i`, a view selects the corresponding FiLM scales and shifts or the six AdaLN-Zero
    parameters. Euler, UniPc2, and Heun need `N` times for `N` steps, including Heun's final Euler step.
    A Heun corrector and the next predictor read the same row. Midpoint interleaves each start
    time and its midpoint for `2N` times. No future frame or memory state is predicted ahead.
  - [Batched GPU rollouts](#conditioning-in-four-parallel-rollouts) also project the table once
    when `B > 1` and `B × times × G ≤ 16`. The sampler encodes the common time and noise level
    once and combines them with each sample's own action history. Rows are ordered by time,
    then by guidance branch, then by sample. Each evaluation reads `B` consecutive rows.
    The frame model still processes `B` samples at a time, even for guidance and opposite starts.
    Larger tables keep per-evaluation projections.
  - With CFG, use the table and a two-lane batch together on the 64×64 Nano UNet (spec 2 or 3)
    and DiT grids up to 256 tokens, width 512 and patch size 4. Both lanes start from the same
    stem. The conditioned lane comes first and alone supplies the heads and next memory.
    Run the recurrent cell and the UNet output convolution separately per lane because increasing
    the batch can change how the GPU splits and sums the convolution. Other guided geometries,
    longer solves, CPU and multi-stream batches retain serial branch evaluation with shared terms.
  - [Opposite starts on the GPU](notes/opposite-noise.md#opposite-starts-on-the-gpu) can use
    the same two lanes when guidance is off. Both trajectories use the same conditioning at
    each time, but each has its own input projection, solver state and velocity. The last
    evaluation contributes two sets of heads and next memory. Only their mean advances the
    environment. With guidance on, pair the two actions and run the trajectories in sequence.
    Both paths can [average the outputs on the GPU](notes/opposite-noise.md#averaging-on-the-gpu) in one dispatch per tensor pair.
  - [Scratch tensors](../crates/folo-world/src/model/sampling.rs) live inside a single sampler call.
    No model parameters or checkpoint fields change. Training, differentiable solves and single-forward
    sampling use the ordinary path.
    A solve selects one `WorldModel::native_sampler` before it creates its caches. The CLI planner and
    browser rollout wrappers delegate to their single native model. Custom models keep full forwards by
    default. A router that can select a different backbone for each branch must keep that default.
- **Zero-upload GPU execution (discrete actions):** Timesteps `t_k`, context noise `tau`, and CFG null
  actions are created with on-device `Tensor::full_with` / `Tensor::zeros_with`, initial noise `z0` is
  generated on-device via Philox `Tensor::randn_on` (or `Tensor::zeros_with` when `deterministic_init = true`),
  and discrete actions (`0..num_actions`) are pre-cached on device by `RolloutEngine::new`
  (continuous-action rollouts upload only the small current-step action vector per step).
- **Command-list replay (`ForwardPlans::run_many`):** `RolloutEngine::step` compiles the entire multi-step
  ODE integration plus the context-window shift (`[frame_1..L-1, next_frame]`), the device-resident
  action-history ring shift (`[act_1..L-1, action]`) when `context_len > 1` and
  `WorldModel::supports_action_history()` is `true`, and the recurrent memory update `h_{t-1} -> h_t` when
  `WorldModel::memory_shape(...)` is `Some(...)` into one cached GPU command list keyed by
  `(solver, num_steps, cfg_scale, tau, clamp_output, color_feedback, motion_feedback, schedule, cfg_rescale, deterministic_init, antithetic_mean, context_len,
  has_reward_done, use_history, has_memory)`.
  During multi-step ODE integration (`Euler`, `UniPc2`, `Midpoint`, `Heun`, with or without CFG), every ODE substep
  reads the **same** incoming `h_{t-1}` and only the final conditioned evaluation's `memory_out` becomes
  `h_t`, so recurrent state advances exactly once per environment step.
- **Counterfactual branching & step helpers:** `RolloutState` holds immutable device-resident `context`,
  `action_history`, and optional `memory` tensors, step count, and Philox counter; `fork_state()` and
  `restore_state()` are O(1) with zero GPU copies (with strict shape/dtype/device validation on restore).
  Each returned `RolloutStep` exposes `frame_image()` / `frame_image_checked()`, `reward()`, `done()` (hard
  argmax `DoneFlag`), and numerically stable `done_prob()` / `RolloutStep::done_prob_from_logits()` (2-class
  softmax `P(terminated)` in `[0.0, 1.0]` for MPC/tree-search planners and async WebGPU readback).
- **Batched parallel MPC rollout (`batched_rollout`):** `BatchedRolloutEngine<W>` evaluates `B` parallel
  counterfactual action trajectories in one batched ODE/UNet GPU pass (`wasm32`-clean, zero changes to
  `RolloutEngine`):
  - `reset_broadcast(frames, context_actions, seed)` encodes the shared visual context once and tiles it
    across `B` branches on device; `reset_from_rollout_state(&state)` broadcasts an existing single-stream
    `RolloutState` (including action history, recurrent memory, and Philox counters) across `B` branches
    with zero pixel re-encoding; `BatchedRolloutState::branch_state(b)` extracts a winning branch back to
    `RolloutState`, and `select_branches(&indices)` resamples/prunes branches on device for beam search or
    SMC.
  - `BatchedNoiseMode::Shared` (default, Common Random Numbers) tiles one `[1, C_z, H_z, W_z]` Philox
    draw across all `B` branches for exact parity against `B` independent `RolloutEngine` streams and
    zero inter-branch Monte Carlo variance; `BatchedNoiseMode::Independent` draws `[B, C_z, H_z, W_z]`
    for stochastic ensemble rollouts.
  - `step_batch_latents(&actions)` advances all `B` trajectories in latent space **without** invoking
    `SpatialCodec::decode` (returning `frames: None` with identical `raw_latents`, `rewards()`,
    `done_probs()`, `dones()`, and state progression), while `decode_latents(&z)` (using the active
    `SampleConfig`) and `decode_latents_with_config(&z, &cfg)` decode selected branches on demand.
  - `BatchedRolloutStep` provides single-transfer `rewards()` (rejecting non-finite predictions and
    `symexp` overflows), numerically stable `f64`-computed 2-class softmax `done_probs()` and `dones()`
    (rejecting non-finite logits cleanly), `frame_image(branch)`, `frame_image_checked(branch)`, and
    single-transfer `frame_images()`. On browser WebGPU (`wasm32`), blocking GPU→CPU readback is
    unsupported: transfer `step.reward_tensor`, `step.done_logits`, `step.frames`, and `step.raw_latents`
    (both `frames` and `raw_latents` when calling `frame_image_checked()`) asynchronously to CPU via
    `folo_gpu::download_many_async`, then call these decoding helpers on the returned CPU tensors.
- **GPU MPC planner suite (`planner`):** `WorldPlanner<W>` layers four `wasm32`-clean real-time
  planners (`PlannerKind::{Exhaustive, BeamSearch, Cem, Mppi}`) directly over `BatchedRolloutEngine<W>`
  using VAE-skipping `step_batch_latents`, Common Random Numbers (`BatchedNoiseMode::Shared` by default),
  discounted survival-weighted return scoring (`return_b += gamma^t * (surv_b * r - terminal_penalty *
  surv_b * done_prob)`, `surv_b *= 1 - done_prob`), `action_repeat >= 1`, optional custom `BranchScorer`
  callbacks/closures (supporting models without reward/done heads or latent-distance shaping), on-device
  `select_branches` pruning in `BeamSearch`, and receding-horizon warm-start shifting (`step t <- step t+1`)
  across consecutive `plan_from_state` / `plan_from_context_frames` calls (`plan_from_state` carries
  recurrent spatial memory forward, while `plan_from_context_frames` initializes memory to zero).
  On native GPUs the built-in backbones [batch score readbacks](#batched-planner-score-readbacks)
  when using model rewards. Shared handles forward the wrapped model's
  `WorldModel::supports_deferred_scoring` flag. This defaults to false for custom models, even
  if they delegate `native_sampler`. Opt in only if subsequent forwards leave both score tensors
  intact and can safely run ahead of validation. Custom scorers still receive each transition
  immediately, with its post-step context and raw latents.
  The planners also [run only distinct states](#one-lane-per-distinct-state) if the model accepts any batch
  size. `WorldModel::supports_variable_batch` defaults to false for custom models too.
  `WorldPlanner` compiles cleanly to `wasm32-unknown-unknown` and executes synchronously on native
  CPU/GPU and `wasm32` CPU tensors; on browser WebGPU (`wasm32` + GPU tensors), blocking GPU→CPU readbacks
  of `reward_tensor`/`done_logits` are unsupported, so browser WebGPU callers should drive
  `BatchedRolloutEngine::step_batch_latents` asynchronously with `folo_gpu::download_many_async` and pass
  decoded slices into `TrajectoryAccumulator::accumulate_values`.
- **DreamerV3 symlog two-hot value estimation & terminal MPC bootstrapping (`WorldValueHead`,
  `ValueHeadTrainer`, `ValueBootstrappedScorer`):**
  - `SymlogTwoHot` encodes arbitrary scalar returns across many orders of magnitude into sparse
    two-hot weights over `num_bins` (default `255`, odd so `0.0` is an exact center) uniformly spaced
    bins in `[-max_symlog, +max_symlog]` (default `20.0`), decodes expectations in `F32` via
    `symexp(sum_k softmax(logits)_k * bin_k)`, and computes AMP-safe `F32` two-hot cross-entropy loss.
  - `WorldValueHead` (`wasm32`-clean) maps `[B, in_channels, H, W]` latent or pixel frames through
    strided `Conv3x3 + GroupNorm + SiLU` blocks, global average + max pooling, and an MLP with a
    zero-initialised output layer (initial predicted value `0.0` for stable early TD bootstrapping),
    persisted in standalone `folo.task = "world-value"` `.folo` files (`save_folo`/`load_folo` and
    `wasm32`-safe `to_bytes`/`from_bytes`) with zero breaking changes to world-model `.folo` files.
  - `ValueHeadTrainer` (native) computes exact episode-aware DreamerV3 TD(λ) targets via
    `compute_lambda_returns` (distinguishing `DoneFlag::Running`, `DoneFlag::Terminated` with
    `cont = 0.0`, and `DoneFlag::Truncated` bootstrapping directly from `V(s_{t+1})` without a death
    penalty) using a slow EMA target critic (`target_ema_decay = 0.98`), AdamW, cosine/constant LR,
    and optional `F16` AMP over any `WorldDataset` (with optional `SpatialCodec`) or `LatentEpisodeCache`.
  - `ValueBootstrappedScorer` (`wasm32`-clean `BranchScorer`) wraps model heads or an inner scorer
    and, on the final rollout step `H - 1` (`rollout_step + 1 == horizon * action_repeat`), slices
    the trailing `in_channels` from the post-step clamped rollout context (supporting both
    single-frame and multi-frame `context_len <= world_context_len` critics), evaluates
    `value_head.predict_value` under `no_grad()`, and accumulates the terminal contribution
    separately in `f64` (`gamma^H * S_H * value_weight * V(s_H)` when `survival_weighting = true`,
    or unweighted `gamma^H * value_weight * V(s_H)` when `survival_weighting = false`, preserving
    full `f64` survival probabilities without `f32` cancellation) across `Exhaustive`, `BeamSearch`,
    `Cem`, and `Mppi`.

### Learned motion feedback

Use `--motion-feedback` on `folo world eval` or `folo world rollout`, or call
`SampleConfig::with_motion_feedback(true)`. This optional
[image correction](notes/motion-feedback.md) runs once per output frame,
after the solver has finished and any opposite-noise trajectories have
been averaged. At each pixel, a small fixed network mixes eight local
changes extracted from the forecast and the last two context frames.
If the context contains one frame, it fills both history positions.

Use either learned motion feedback or analytic color feedback. Both
require clamped RGB pixel models, preserve the raw solver endpoint and
feed the corrected frame into the next step. Both default to off.
Include `motion_feedback: false` in exhaustive Rust struct literals or
use `..Default::default()`. Serialized configurations can omit the field.

### Local RGB feedback

`SampleConfig::with_color_feedback(true)` enables a correction at the end
of each solve. The corrected frame becomes the next observation. This is
an experiment for clamped RGB pixel models under inference, disabled by
default. It needs the most recent frame already in the context and
introduces no additional learned parameters or model evaluations.
World and Omni reject incompatible training configurations before
training begins, including latent models with three channels. The
setting applies to validation rollouts and leaves the training loss
unchanged.

A design concern is the error caused by reusing old information in a
moving region. [MotionCache](https://arxiv.org/abs/2605.01725) and
[WorldCache](https://arxiv.org/abs/2603.22286) study motion when caching
video model features. FOLO keeps every solver evaluation and uses the
following rule on the final RGB endpoint. The explicit motion diagnostic
below checks whether smoothing a static background masks errors elsewhere.

For pixel `i`, let `p` be the final RGB prediction clamped to `[-1,1]`,
`H` the newest frame of the incoming history and `W` the valid positions
of a 3×3 window centered at `i`. Include the center once and drop out-of-bounds
positions. Choose a **single RGB triple** `v = H[j]` minimizing
`||p[i] − H[j]||²` over `W`. Start at the center and replace it only for a
strictly smaller distance, scanning in row order. Compute all means over `W`.

```text
E = mean_j ||p[j] − p[i]||² / 3
M = mean_j ||p[j] − H[j]||² / 3
s = p[i] + 0.06² / (0.06² + E) · mean_j (p[j] − p[i])
u = ||s − v||² / (3 · 0.12²)
g = 0.05² / (0.05² + M) · max(0, 1 − u)²
q[i] = clamp(s + g · (v − s), −1, 1)
```

The first update smooths low-contrast regions. The second favors local
colors seen in the prior observation. Motion weakens that pull, and a
color farther than 0.12 RMS from `s` exerts none. All pixels read the
same two immutable images. Both CPU and [GPU](GPU.md#kernels) use F32
arithmetic with F32 or F16 storage. The GPU folds the clamp and both
updates into one dispatch, with a separate plan key for the option.

Both updates solve small least-squares problems with the weights frozen
at the start of that update. Write `μ` for the window mean. The first
minimizes `E ‖s − p[i]‖² + 0.06² ‖s − μ‖²`. After selecting the prior
sample and computing `g`, the second minimizes
`(1 − g) ‖q − s‖² + g ‖q − v‖²` over the RGB cube. Its unconstrained
minimizer is the weighted average, so the per-channel clamp is the exact
constrained solution. Picking one previous RGB triple keeps the channels
together. The nearest-sample decision can switch abruptly across ties.

**Single-step bound.** For finite inputs in exact arithmetic, measure
an RGB vector by its root mean square across channels. Cauchy–Schwarz
bounds the first displacement by `0.06² √E / (0.06² + E) ≤ 0.03`.
For the second, maximize `0.12 √u (1 − u)²` on `[0,1]`. The maximum
is `16 · 0.12 / (25 √5)` at `u = 1/5`. Clamping cannot increase the
distance to `p[i]`. Thus the combined correction is at most 0.06435 RMS,
or about 8.21 on an 8-bit scale. This bound applies to one correction
against the same clamped endpoint. It does not control rollout drift
or the largest individual channel change.

**State and compatibility.** The raw solver output remains available
for finite checks and diagnostics. Reward, termination, recurrent memory
and [Omni's anticipated features](OMNI.md#feedback-in-omni-rollouts)
are computed before this update. They can change on later steps when the
corrected context reaches the model. Decoding a bare `raw_latents` tensor
has no access to the prior frame. Read `frames` or the newest context
channels to recover the corrected RGB, including after a latents-only step.
The option rejects latent codecs, unclamped solves and gradient recording
through differentiable inputs. Existing serialized configs omit the
disabled option and deserialize with it off. Rust callers initializing
every `SampleConfig` field explicitly must include `color_feedback: false`, `motion_feedback: false`, and `antithetic_mean: false`
or use a constructor with the builder.

#### Measuring feedback

Use a trained 64×64 discrete-action pixel model. Supply the corresponding
checkpoint using `FOLO_BENCH_UNET` or `FOLO_BENCH_DIT` and one environment
at a time. For example, in a POSIX shell

```sh
FOLO_BENCH_UNET=/path/to/pong.folo FOLO_BENCH_GAME=pong \
  FOLO_BENCH_SEED=871261 FOLO_BENCH_STEPS=1 \
  cargo bench -p folo-world --bench feedback > pong.csv
```

Run `python bench/rollouts.py pong.csv` with NumPy for the paired summary.
Set `FOLO_BENCH_DATA` to a compatible dataset to sample its validation split
instead. `FOLO_BENCH_CPU=1` selects CPU. Set `FOLO_BENCH_ZERO_INIT=1`
to start both solves at zero noise. Omit it for Gaussian initialization,
which we used for the main measurements. Each CSV row summarizes one
16-frame rollout. Both modes receive the same context, actions, seed
and ODE schedule. After reset the model only sees its own predicted frames.
Timing uses a separate warm-up pair and 21 pairs in alternating order,
synchronized on the GPU, excluding reset, transfers for scoring and metrics.

PSNR uses range two and is averaged in dB over frames. SSIM uses uniform
7×7 valid windows on each channel in `[0,1]` with population moments.
Moving-pixel PSNR pools squared errors over all channels of pixels where
any target channel changed by more than 0.1 on the `[-1,1]` scale since
the preceding ground truth. Temporal MAE measures the absolute error in
frame differences. For reward MAE divide the summed absolute error by
the count of reward observations, where available.

The `copy_db` column repeats the last real frame for the entire sequence.
The `corrected_db` column measures what the viewer would see if both modes
showed corrected frames. On the baseline trajectory the projected frame
never enters the engine. On the feedback trajectory it is the actual
engine output and also the next observation. The difference between these
columns across modes isolates the effect of changing the context.

#### Trained trajectories

We fixed the three scales before the fresh runs. Development used
Arena and Breakout validation episodes, Pong and Shooter seeds starting
at `700212`, and an exploratory camera clip. We kept the training
weights fixed. The SHA-256 prefixes of the local checkpoints are
`454b28eb68ffed49` (Arena), `bcbffbee5c7efedd` (Breakout),
`77c30fbdaa672b41` (Pong) and `8d2dab52d848a815` (Shooter).
The first three use a UNet and Shooter uses a DiT. Reproducing the exact
numbers requires these weights.

The main test used one Euler step, F32 on an RTX 4080 SUPER and
48 fresh simulator rollouts per game, starting at seed `871261`.
The benchmark generates a deterministic discrete action sequence,
varies the warm-up from 0 to 31 actions and skips episodes ending before
the complete window. Each run predicts 16 frames after the real context.
Four Euler steps on separate seeds starting at `895024` give a second
test. Both modes see identical actions, context and noise in each pair.

The primary measure is the mean of the 16 frame PSNRs. We also checked
motion, SSIM and errors in frame differences and rewards. Intervals
are 95% paired percentile intervals over 4,000 resamples of complete
episodes (NumPy `default_rng(2316)`). All changes are feedback minus
ordinary prediction. Higher PSNR and SSIM are better, lower MAE is better.

**One Euler step**

| Game | Mean PSNR, dB | Change [95% interval] | ΔSSIM | Moving Δ (dB) | Temporal MAE Δ | Reward MAE Δ |
|---|---:|---:|---:|---:|---:|---:|
| Arena | 25.290 → 25.361 | +0.071 [+0.026, +0.116] | +0.00394 | +0.132 | −0.00071 | −0.000048 |
| Breakout | 34.568 → 34.854 | +0.286 [+0.204, +0.388] | +0.00791 | +0.044 | −0.00068 | +0.000097 |
| Pong | 28.950 → 29.004 | +0.054 [+0.032, +0.075] | +0.00214 | +0.022 | −0.00266 | +0.000025 |
| Shooter | 23.326 → 23.409 | +0.083 [+0.064, +0.102] | +0.01493 | +0.013 | −0.00449 | −0.000062 |

**Four Euler steps**

| Game | Mean PSNR, dB | Change [95% interval] | ΔSSIM | Moving Δ (dB) | Temporal MAE Δ | Reward MAE Δ |
|---|---:|---:|---:|---:|---:|---:|
| Arena | 23.977 → 23.995 | +0.018 [−0.030, +0.062] | +0.00136 | +0.072 | −0.00030 | +0.000251 |
| Breakout | 33.799 → 33.978 | +0.179 [+0.050, +0.305] | +0.00569 | −0.004 | −0.00047 | +0.000316 |
| Pong | 27.411 → 27.398 | −0.014 [−0.135, +0.061] | +0.00043 | −0.014 | −0.00134 | +0.000166 |
| Shooter | 22.575 → 22.657 | +0.082 [+0.029, +0.134] | +0.00790 | +0.010 | −0.00220 | −0.002484 |

Feedback improved mean PSNR on 157 of 192 one-step rollouts, including
43 of 48 in Breakout. The four-step result was less consistent. The
intervals for Arena and Pong crossed zero, and moving pixels lost a
little PSNR in two games. SSIM rose and temporal error fell in all eight
comparisons. Reward changes went in both directions. These episodes
support a modest improvement in visual quality for these models.
They do not establish an improvement in planning or game score.

**Is it worth feeding the correction back?** Compare with applying it
only for display. Positive values favor feedback. The last two columns
show median GPU time per generated frame, in ms, with feedback off → on.
Each timed mode replayed 336 of 336 steps per game and solver.

| Game | One step, extra dB [95% interval] | Four steps, extra dB [95% interval] | One step, ms | Four steps, ms |
|---|---:|---:|---:|---:|
| Arena | +0.035 [−0.010, +0.080] | −0.017 [−0.064, +0.027] | 1.220 → 1.363 | 3.868 → 3.856 |
| Breakout | +0.177 [+0.098, +0.273] | +0.089 [−0.042, +0.211] | 1.279 → 1.363 | 3.821 → 3.840 |
| Pong | −0.0003 [−0.023, +0.021] | −0.053 [−0.174, +0.020] | 1.351 → 1.433 | 4.196 → 4.155 |
| Shooter | +0.025 [+0.008, +0.043] | +0.039 [−0.013, +0.090] | 1.483 → 1.530 | 4.734 → 4.744 |

At one step, Breakout and Shooter showed an advantage over display-only
correction. The other intervals include zero. Tiny timing differences
can reflect GPU scheduling and clocks. The extra work is one dispatch
per frame regardless of the number of solver evaluations.

As a sensitivity check, we repeated the 48 episodes per game at one Euler step
with zero initial noise (`FOLO_BENCH_ZERO_INIT=1`). The first change
compares zero to Gaussian initialization with feedback off. The last
column isolates the feedback effect with zero initialization. All values
are in dB.

| Game | Zero − Gaussian | Zero, off → on | Feedback change [95% interval] |
|---|---:|---:|---:|
| Arena | −0.671 | 24.619 → 24.625 | +0.007 [−0.038, +0.047] |
| Breakout | +0.501 | 35.069 → 35.371 | +0.301 [+0.206, +0.396] |
| Pong | −0.569 | 28.381 → 28.517 | +0.136 [+0.102, +0.171] |
| Shooter | +0.962 | 24.288 → 24.493 | +0.204 [+0.175, +0.234] |

The choice of initialization had a larger effect on mean PSNR than the
feedback update on these models, and the sign depended on the game.
The default remains Gaussian.

As a separate check, run `folo world eval --model <unet.folo> --env arena
--episodes 48 --horizon 16 --eval-batch-size 4 --denoise-steps 1
--solver euler --seed 938574 --device gpu --json` with and without
`--color-feedback`. Repeat at four steps and use the corresponding
checkpoint for `breakout` and `pong`. These runs used the three UNet checkpoints.
The built-in evaluator chooses its own trajectories and computes entity
positions on decoded colors.

| Game | Steps | Centroid error, px | Presence recall, % | Motion error |
|---|---:|---:|---:|---:|
| Arena | 1 | 1.7241 → 1.7288 | 91.980 → 91.884 | 0.01181 → 0.01149 |
| Arena | 4 | 2.8127 → 2.8043 | 92.243 → 92.195 | 0.01397 → 0.01369 |
| Breakout | 1 | 0.2791 → 0.2967 | 99.819 → 99.866 | 0.00254 → 0.00226 |
| Breakout | 4 | 0.3220 → 0.3269 | 99.965 → 99.965 | 0.00318 → 0.00298 |
| Pong | 1 | 1.8980 → 1.9183 | 97.352 → 97.266 | 0.00652 → 0.00508 |
| Pong | 4 | 2.2588 → 2.2347 | 96.832 → 96.745 | 0.00579 → 0.00512 |

Motion error fell in all six runs. Centroid and presence errors were
mixed, with up to 0.021 px more centroid error and a drop of up to 0.096
percentage points in recall. Counterfactual action accuracy stayed at
100% in these six runs, but the mean divergence between actions fell
by 2–6%. Pong's termination F1 fell from 0.600 to 0.571 with one step
and from 0.400 to 0.393 with four. The other two games did not report
termination F1. For goals based on entities, rewards or episode endings,
check those metrics on the target task before enabling feedback.

## `.folo` world format (`TaskKind::World`)

World weights and checkpoints use the `folo.task = "world"` v1 extension documented in [FORMAT.md](FORMAT.md):

- `folo.task = "world"` (rejected cleanly by detection `ModelFile::open` with `Error::Metadata`).
- `folo.arch`: `"folo-world-tiny"`, `"folo-world-n"`, `"folo-world-s"`, or `"folo-world-m"`.
- `folo.config`: JSON object of `WorldWeightsMeta` containing `"family": "folo-world"`, `"spec": 3`
  (legacy `"spec": 2` bottleneck-only GAP+GMP `RewardDoneHead` and `"spec": 1` single-action / GAP-only /
  `[32, 64, 128, 256]` Nano files remain fully supported for loading, rollout, and resuming), `model`
  (`WorldModelConfig`), `default_solver`, `default_denoise_steps`, and optional `action_space`.
- `export_world_f16` writes unfused `F16` weights (`fuse = false`, leaving `folo.fused` unset since
  `FlowWorldModel` uses `GroupNorm`, not `BatchNorm`).
- `load_world_weights_from_bytes` and `write_world_weights_to_bytes` are `wasm32`-clean for in-browser
  WebGPU/CPU execution.
- Standalone `WorldVae` weights use `folo.task = "world-vae"`, `folo.arch = "folo-world-vae-d<ds>c<cz>"`,
  and `folo.config` (`WorldVaeMeta`) carrying `"family": "folo-world-vae"`, `"spec": 1`, and `vae`
  (`WorldVaeConfig`, including optional `"upsample": "pixel_shuffle"` omitted when `Nearest` for
  byte-identical v1 `.folo` headers and validated against `dec.up.{i}.up_conv.weight` shapes on load),
  with `wasm32`-clean `write_world_vae_to_bytes` / `load_world_vae_from_bytes` plus native `save_world_vae`,
  `load_world_vae`, `inspect_world_vae_meta`, and `export_world_vae_f16`.
- Standalone `WorldValueHead` weights use `folo.task = "world-value"` (`WORLD_VALUE_TASK`),
  `folo.arch = "folo-world-value-c<in_channels>b<num_bins>"`, and `folo.config` (`WorldValueHeadMeta`) carrying
  `"family": "folo-world-value"` (`WORLD_VALUE_FAMILY`), `"spec": 1` (`WORLD_VALUE_FORMAT_SPEC`), and `value_head`
  (`WorldValueHeadConfig`), with `wasm32`-clean `WorldValueHead::{to_bytes, to_bytes_with_metrics, from_bytes}` and
  native `inspect_world_value_head_meta`.

## Evaluation (`WorldEvaluator` & `folo-bench`)

`WorldEvaluator` evaluates any `RolloutEngine<W>` against all 10 built-in deterministic environments
(`ALL_ENV_NAMES`: `arena`, `breakout`, `drive`, `pong`, `snake`, `shooter`, `pacman`, `fps3d`, `flight3d`, `racer3d`)
or held-out `WorldDataset` splits, returning `folo_api::WorldEvalReport`
(per-horizon PSNR/SSIM/MSE/motion delta, `copy_last_delta_psnr`, counterfactual `acs_acc` & `acs_div`,
`step_ms`, `fps`, optional `reward_mae` & `done_f1`) plus entity tracking metrics. On held-out datasets
with termination labels (`ds.has_dones()`) and a model that predicts terminations
(`config().predict_reward_done` or emitting `done_logits` in the initial rollout), episodes whose first
natural `DoneFlag::Terminated` transition occurs past the initial `0..context_len + horizon` rollout window
also run a dedicated terminal-aligned `horizon`-step probe rollout ending on that transition (cold-starting
recurrent memory at zero for stateful models, matching truncated BPTT windows) so `done_f1` and `reward_mae`
capture late-episode terminations without altering horizon visual metrics or double-counting overlapping
transitions; when no natural terminations occur or are predicted, `done_f1` is reported as `None`.

In Studio, the **World Models** rollout charts leave a gap when an evaluation reports
[`null` PSNR](API.md#world-models), for example when the prediction error is exactly zero.
The gap stays visible when a long run is downsampled. Epochs without a scheduled rollout
evaluation leave the line between measurements intact.

`WorldEvalConfig::eval_batch_size` (default `4`, serde-backwards-compatible) batches multi-episode rollouts,
counterfactual ACS pairs (with exact per-pair Common Random Numbers), 1-step dataset ACS probes, and
latent-only (`decode_frames = false`) terminal-aligned probes over `BatchedRolloutEngine`'s shared GPU core
while preserving exact per-episode Philox noise parity with `eval_batch_size = 1`.

For standardised 4-axis benchmarking, wrap `RolloutEngine<FlowWorldModel>` in `folo_bench::world::WorldEntry`
(as shown in [examples/world-arena/main.rs](https://github.com/himent12/folo-examples/blob/main/world-arena/main.rs) and
`crates/folo-world/tests/convergence.rs`).

## CPU game rollouts

The [eight-query path](CORE.md#eight-query-self-attention) accelerates a repeated operation in the
diffusion Transformer. Each Shooter evaluation has six blocks with four 64-wide heads attending
over 256 tokens. The three U-Nets spend most of their time in convolutions. All entries use
trained local 64×64 checkpoints, F32 inference, one stream, and one Euler step without guidance
or color feedback. These latency measurements concern the full recurrent step.

| Simulator | Model | Previous ms | Eight-query ms | Faster pairs | 128-step fingerprint |
|---|---|---:|---:|---:|---|
| Shooter | DiT | 70.612 | 21.922 | 4/4 | `5e3ed9d5b694dce9` |
| Pong | U-Net | 24.255 | 23.833 | 3/4 | `af614e017cc0f327` |
| Arena | U-Net | 24.099 | 23.661 | 4/4 | `b4d16d757ce53c02` |
| Breakout | U-Net | 23.775 | 23.169 | 4/4 | `bb9d06e2a8366801` |

Eight performance cores of an i7-14700KF on Windows, eight Rayon workers. Each number is the
median of four process medians, alternating which revision went first in each pair. Each process
timed seven 16-step windows after warmup. Engine reset, simulator work, hashing and file I/O are
outside the timer. The control was built from the tree of `15a9b0516`. The machine had other
work running. Shooter was 3.22× faster by ratio of medians. For the U-Nets the changes
are within the variation between processes.

The frames, raw latent endpoints, optional reward and termination tensors, and recurrent memory
when present were also compared byte for byte between builds. They matched on eight 16-step
windows per game and on two more windows each for Shooter and Pong with two Euler steps at
guidance 2. The same code produces these fingerprints from the F32 values in step order.

The checkpoints are local. Use these SHA-256 digests to identify the files for the published fingerprints.

| Simulator | Checkpoint SHA-256 |
|---|---|
| Shooter | `8d2dab52d848a815964d2e1fddc2f0f4c02822b4642c943dcf4aa9ed79ccdce2` |
| Pong | `77c30fbdaa672b412d7fd1b71b5f29b9c7dfb6f9defcfb0700f70a4b0f517385` |
| Arena | `454b28eb68ffed497ec463c69f7178360380cff8571092fbb01c52c2e83d6ede` |
| Breakout | `bcbffbee5c7efedd6bf13900c37f947e0c16326e723bdcf8d4f5c3427d1db447` |

To repeat the comparison, copy [the feedback benchmark](../crates/folo-world/benches/feedback.rs)
into the control checkout as well. For example, on each revision run

```bash
RAYON_NUM_THREADS=8 FOLO_BENCH_CPU_CHECK=1 FOLO_BENCH_GAME=shooter \
  FOLO_BENCH_SEED=865117 FOLO_BENCH_STEPS=1 FOLO_BENCH_DIT=shooter.folo \
  cargo bench -p folo-world --bench feedback
```

Set `FOLO_BENCH_CPU_CHECK=8` for the fingerprints in the table. The count selects how many
complete simulator windows to hash before timing. For the guided check use `FOLO_BENCH_CPU_CHECK=2`,
`FOLO_BENCH_STEPS=2` and `FOLO_BENCH_CFG=2`. For Pong, Arena or Breakout, change the game and replace
`FOLO_BENCH_DIT` with `FOLO_BENCH_UNET`. The games use real simulator frames at reset, the same
actions on both revisions and no ground truth after reset. The table predates the
current attention and GELU kernels, which round differently and give other fingerprints, and so
may different training runs or arithmetic targets. The [standalone attention benchmark](CORE.md#eight-query-self-attention)
needs no checkpoint.

### CPU flow blocks

World and Omni share a native F32 inference path for the residual blocks. Both normalizations
use [row-wise conditioned normalization](CORE.md#conditioned-normalization-on-cpu). Large
3×3 convolutions also reuse Winograd F(4×4) filter transforms across evaluations and frames.
The second convolution adds the residual in place on its own output. The encoder skip stays
available to later blocks. Spent activations, consumed skip connections, and per-block
normalisation/convolution intermediates are dropped immediately after their last consumer across
`FlowWorldModel`, `DiTWorldModel`, `WorldVae`, and recurrent memory cells so the CPU buffer pool
and GPU `ForwardPlans` reuse buffers without waiting for `forward` to return. The same shape and
overflow guards apply as in the
[Omni CPU forecast](OMNI.md#cpu-inference-in-the-flow-loop). Cached filters cost memory and
change rounding. The DiT uses the AdaLN path without these convolutions. Gradients, lower
precision, GPU and WebAssembly keep their respective original implementations.

Use the [CPU rollout protocol](#cpu-game-rollouts) and checkpoint hashes above. The following
figures compare against `f530919c6` with eight-query attention already enabled. They come from a new
series of alternating process pairs on the same eight performance cores. Machine load differed
between series. Compare within each table. Numbers are milliseconds per frame at one Euler step.

| Simulator | Previous | Shared blocks | Speedup | Faster pairs | Peak frame error | Frame RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Shooter | 10.502 | 10.184 | 1.03× | 4/4 | 0 | 0 |
| Pong | 12.089 | 10.107 | 1.20× | 4/4 | 6.44e-4 | 4.20e-6 |
| Arena | 12.044 | 9.531 | 1.26× | 4/4 | 3.00e-4 | 2.65e-6 |
| Breakout | 12.130 | 9.899 | 1.23× | 4/4 | 2.22e-4 | 1.00e-6 |

All four games were faster in all four process pairs. The smallest gain was on the Transformer.
On the one-step runs the first frame differed by at most 3.22e-6 in the pixel range `[-1,1]`.
The peak below 6.44e-4 on Pong after repeated predictions is about 0.082 of an 8-bit level
before quantization. Mean 16-frame PSNR against the simulator changed by less than 0.000006 dB
per game. In a separate 64-step check with guidance 2 and two Euler steps, the peak frame
difference was 3.28e-5 on Pong. All compared Shooter outputs were bit-identical in both checks.
Longer trajectories and different weights can amplify rounding differences.

To check drift, use the same version of `benches/feedback.rs` on both revisions. Set
`FOLO_BENCH_CPU_CHECK=8` and `FOLO_BENCH_CPU_DUMP` to a different new file for each revision.
The benchmark writes the validation frames in window, step, channel, row, column order as
little-endian F32 before starting the timer. Compare both files elementwise, subtracting in F64.
The table reports the maximum absolute difference and the square root of the mean squared
difference over all 128 frames per game. The timing runs used `FOLO_BENCH_CPU_CHECK=1` without
the dump option.

### CPU decoder projections

The three upsampling stages now share a [nearest-neighbor decoder](CORE.md#nearest-neighbor-decoder-products) with
Omni. They use the original weights and skip connections. DiT has no such stages.

Measured against `b32fe5441` using the [CPU game protocol](#cpu-game-rollouts), with both revisions
using cached residual filters. The table reports the median of six process medians,
in milliseconds per frame with one Euler step. Each process timed seven 16-frame windows
after the check window. The same eight performance cores ran each pair in alternating order.

| Simulator | Previous | Shared decoder | Speedup | Faster pairs | Peak frame error | Frame RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Shooter | 7.625 | 7.986 | 0.95× | 2/6 | 0 | 0 |
| Pong | 7.895 | 6.592 | 1.20× | 6/6 | 1.16e-3 | 6.56e-6 |
| Arena | 6.927 | 6.564 | 1.06× | 5/6 | 2.55e-4 | 1.70e-6 |
| Breakout | 6.860 | 6.530 | 1.05× | 5/6 | 1.05e-4 | 6.16e-7 |

The numerical comparison uses eight 16-frame windows per game. The peak first-frame
difference was 2.62e-6 in `[-1,1]`. The largest absolute change to a game's mean PSNR
was 1.01e-5 dB. In a separate 64-frame check with guidance 2 and two Euler
steps the peak frame difference was 4.08e-5. Shooter gave bit-identical outputs
in both comparisons. The timing change on this control suggests some run-to-run variability.

The U-Nets were faster in 16 of 18 process pairs. Before the cumulative rounding checks,
the same three models won 31 of 36 pairs. The DiT control ran about 6% slower
in that earlier series despite bypassing the decoder. The full dumps agreed byte for byte across all
576 simulated steps between the two versions of the scale checks.

### CPU feed-forward windows

The [CPU SwiGLU implementation](CORE.md#token-windows-for-cpu-swiglu) groups
feed-forward work by token. Shooter uses this path in each of its six DiT blocks.
Pong has a U-Net and serves as a control for variation across runs. Each timed
window starts from the same simulator reset. The [CPU game rollout](#cpu-game-rollouts)
command, checkpoint digests, single Euler step and eight-worker setup above apply.
The control uses the tree of `ad83242d6`. Times are medians of 24 process medians
in milliseconds per step. Each pair alternates which revision runs first. Each
process times seven windows of 16 recurrent steps after warmup.

| Game | Backbone | Previous ms | Windowed ms | Ratio | Faster pairs |
|---|---|---:|---:|---:|---:|
| Shooter | DiT | 8.661 | 8.372 | 1.035× | 17/24 |
| Pong | U-Net | 7.648 | 7.991 | 0.957× | 8/24 |

The initial six pairs split 3–3 for Shooter. After 18 more pairs, the
median of the 24 within-pair speedups was 1.030× for Shooter and 0.986×
for Pong. The table instead divides the two process medians. The unchanged
U-Net moved by a comparable amount in the opposite direction, so treat
the small end-to-end gain as tentative. The repeated layer measurements
give a clearer result.

The output dumps were byte-identical between builds for all 576 steps. This
includes 128 one-step Euler predictions for each of the four games and 32 more
per game for Shooter and Pong at two Euler steps and guidance 2. Only Shooter
exercises the new path. Packing is paid on the first call to each projection.
The [layer benchmark](CORE.md#token-windows-for-cpu-swiglu) reports that cost separately.

### Scheduling a CPU step

On native CPUs, `RolloutEngine::step` and `step_with_config` run a built-in UNet or DiT
step in the [dedicated CPU pool](CORE.md#the-dedicated-pool). The same worker starts
each parallel kernel, from noise generation through the ODE solve, optional VAE decode
and context update. Kernels still divide their work among the workers. A caller already
on a Rayon worker stays there. Custom models and their codecs stay on the calling thread,
including wrappers that delegate to a native sampler. GPU, browser and batched rollouts
keep their existing execution paths.

On an i7-14700KF running Windows, the pooled step was faster in 93 of 120 paired
one-step Euler windows across the four trained 64×64 games above. The median
within-pair speedup was 1.080×. Both versions of `folo-world` were linked into one
process using Rust 1.100.0, optimization level 3 and the same cached dependencies.
The control was `88e1b7cfb`. Each pair used the same simulator reset, seed and actions,
alternating which version ran first. Only `RolloutEngine::step` was timed.

The [Windows benchmark helper](../tools/bench-ab.ps1) used High priority and eight
Rayon workers on eight performance cores. The first series used 16 pairs of 12 frames
per game. A second series used 16 pairs of eight frames on Arena and Breakout and
12 pairs of four frames on Pong and Shooter. Each cell gives the median of the paired
latency ratios (control divided by pooled) and the number of wins.

| Game | Euler 1, first series | Euler 1, second series | Heun 2, second series | Euler 4, second series |
|---|---:|---:|---:|---:|
| Arena | 1.095× (13/16) | 1.048× (13/16) | — | — |
| Breakout | 1.027× (8/16) | 1.070× (13/16) | — | — |
| Pong | 1.101× (16/16) | 1.060× (8/12) | 1.030× (7/12) | 0.989× (6/12) |
| Shooter | 1.085× (14/16) | 1.072× (8/12) | 1.046× (11/12) | 1.042× (9/12) |

The gain depends on contention. With concurrent builds at normal process priority,
one-step Euler won 74 of 128 pairs at eight workers (1.025× median) and 25 of 48
at 28 workers (1.030×). The latter result is inconclusive. The two revisions agreed
bit for bit on frame, raw latent, context, action history, available heads, memory
and counters across 128 Euler steps per game and 32 steps each of Heun 2, Euler 4
and guided Euler 2 on Pong and Shooter.

To compare revisions, use the [CPU game protocol](#cpu-game-rollouts) with the same
`feedback` benchmark source in each checkout. For two-step Heun, set
`FOLO_BENCH_CPU_HEUN=1` and `FOLO_BENCH_STEPS=2`. This makes three velocity evaluations
because the final interval uses Euler. For the default four-step Euler solve, unset
`FOLO_BENCH_CPU_HEUN` and set `FOLO_BENCH_STEPS=4`.

## Benchmarks (RTX 4080 SUPER)

Post-fusion numbers below were measured on **NVIDIA GeForce RTX 4080 SUPER** (Vulkan, `shader_f16 = true`,
quiet desktop ~36 °C idle, 3.4 GiB VRAM baseline, 3-run medians) on engine commit `05683d2bd` plus PR
#985's benchmark additions (`dit_rollout` and the `PixelShuffle` AMP `WorldVae` training case),
incorporating `ForwardPlans` buffer aliasing (#967), fused F16/F32 `GroupNorm` & native F16
`LayerNorm`/`RMSNorm` (#969), fused `GroupNorm + FiLM + GELU/SiLU` (#977), fused `LayerNorm + AdaLN` &
`SwiGLU` (#981), `PixelShuffle`/SSIM `WorldVae` (#966), GPU MPC `WorldPlanner` (#974), and batched
`WorldEvaluator` (#976). Baseline columns quote the committed historical single-run PR tables as they
stood at `1b3a1d579` (#948 `rollout`, #949 `latent_rollout`, #950 `mem=64`, #963 `batched_rollout`), plus
the pre-#977 PR tables for `planner` (#974) and `eval_batched` (#976); throughput deltas (`+X%`) are
computed directly from `old_ms / new_ms - 1`.

### Pixel-space 64×64 UNet rollout (`FlowWorldModel`)

Measured with `cargo bench -p folo-world --bench rollout` on `folo-world-n` (5,861,827 params,
`[64, 96, 128, 192]`) at **64×64**, `context_len = 4`, `batch = 1`, 30 timed steps after 4 warmup steps
(with `ForwardPlans::run_many` achieving 30/30 plan replays including the device-resident action-history
ring shift in every mode):

| precision & solver | mode | historical #948 baseline (ms / FPS) | post-fusion (ms / FPS) | delta | `ForwardPlans` replays |
|---|---|---:|---:|---:|---:|
| F32 1-step Euler | eager | 1.562 / 640.3 | 1.530 / 653.6 | +2.1% | 0/30 |
| F32 1-step Euler | `ForwardPlans` | 1.575 / 634.8 | **1.431 / 698.8** | **+10.1%** | 30/30 |
| F32 3-step Euler | eager | 4.460 / 224.2 | 4.434 / 225.5 | +0.6% | 0/30 |
| F32 3-step Euler | `ForwardPlans` | 4.332 / 230.8 | **4.023 / 248.6** | **+7.7%** | 30/30 |
| F32 2-step Midpoint | eager | 5.890 / 169.8 | 5.764 / 173.5 | +2.2% | 0/30 |
| F32 2-step Midpoint | `ForwardPlans` | 5.782 / 172.9 | **5.377 / 186.0** | **+7.5%** | 30/30 |
| F16 1-step Euler | eager | 1.587 / 630.0 | 1.330 / 751.9 | **+19.3%** | 0/30 |
| F16 1-step Euler | `ForwardPlans` | 1.542 / 648.6 | **1.346 / 742.9** *(best 1.228 / 814.6)* | **+14.6%** | 30/30 |
| F16 3-step Euler | eager | 4.770 / 209.6 | 4.075 / 245.4 | **+17.1%** | 0/30 |
| F16 3-step Euler | `ForwardPlans` | 4.684 / 213.5 | **3.945 / 253.5** | **+18.7%** | 30/30 |
| F16 2-step Midpoint | eager | 6.350 / 157.5 | 5.380 / 185.9 | **+18.0%** | 0/30 |
| F16 2-step Midpoint | `ForwardPlans` | 6.233 / 160.4 | **5.135 / 194.7** | **+21.4%** | 30/30 |

### December 2026 rollout measurements

On 2026-12-13 we reran the [pixel rollout benchmark](../crates/folo-world/benches/rollout.rs)
at `4d5f0383d` on a Windows desktop with an RTX 4080 SUPER (Vulkan, driver 621.01, Rust 1.100.0).
Run `cargo bench -p folo-world --bench rollout` three times. These are the `ForwardPlans` rows
for `folo-world-n` without recurrent memory or reward and termination heads.

The benchmark uses seeded random weights and input, a four-frame context, nine discrete actions,
64×64 pixels and batch 1. The [timing loop](../crates/folo-world/benches/common/mod.rs) warms up for four
steps, synchronizes the GPU, advances 30 frames and synchronizes again. All 30 steps replayed cached
commands in each run. Frames stay on the GPU. This measures simulation throughput and excludes frame
readback and display.

One FP16 Euler step advanced the simulation at 968.4 frames/s. With three steps it ran at
320.1 frames/s. These runs measure speed with random weights and say nothing about forecast quality.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="img/charts/world-rollout-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="img/charts/world-rollout-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="img/charts/world-rollout-dark.svg">
    <img src="img/charts/world-rollout-light.svg" alt="Frames per second with FP16 and FP32 on an RTX 4080 SUPER. Euler with one step reached 968.4 and 890.6, three steps reached 320.1 and 313.6, and midpoint with two steps reached 240.6 and 235.3." width="800">
  </picture>
</p>

Each run column gives mean milliseconds per frame. The last two columns give the median run's time and
throughput, rounded independently. The runs used a shared desktop, so these timings alone cannot
establish a speedup over the earlier measurements.

| Precision and solver | Run 1 | Run 2 | Run 3 | Median ms/frame | Frames/s |
|---|---:|---:|---:|---:|---:|
| FP32 1-step Euler | 1.252 | 1.123 | 1.006 | **1.123** | 890.6 |
| FP32 3-step Euler | 3.111 | 3.189 | 3.249 | **3.189** | 313.6 |
| FP32 2-step Midpoint | 4.249 | 4.171 | 4.260 | **4.249** | 235.3 |
| FP16 1-step Euler | 1.033 | 1.072 | 0.993 | **1.033** | 968.4 |
| FP16 3-step Euler | 3.084 | 3.272 | 3.124 | **3.124** | 320.1 |
| FP16 2-step Midpoint | 4.157 | 4.156 | 4.200 | **4.157** | 240.6 |

### Factored ODE sampling

Run [the sampler benchmark](../crates/folo-world/benches/sampling.rs) with
`cargo bench -p folo-world --bench sampling`. The [reference](../crates/folo-world/tests/common/full_forward.rs)
calls the full model on every branch. Both graphs use the same model instance, frame history, actions,
initial noise and schedule. The Nano UNet and Nano DiT (patch size 4) use seeded synthetic weights with
nonzero decoder and modulation projections, 64×64 pixels, batch 1, four context frames and no recurrent
memory. Euler takes four steps with CFG disabled. Midpoint takes two steps with CFG scale 1.8 and
`tau = 0.12`. The Heads column indicates whether the model predicts reward and termination.

These measurements predate the batched conditioning and guidance changes below.
On a shared Windows RTX 4080 SUPER (Vulkan, Rust 1.100.0), each time is the median of seven rounds
of 16 plan replays, alternating which graph runs first. All 112 timed calls per graph replayed.
GPU operations count dispatches, copies and clears from a separate eager trace. Times exclude
warmup, input generation, readback and environment state updates.

| Model | Precision | Heads | Solver | Full ms | Factored ms | Speedup | GPU operations |
|---|---|---|---|---:|---:|---:|---:|
| UNet-N | F32 | No | Euler × 4 | 4.813 | 4.650 | 1.035× | 706 → 658 |
| DiT-N | F32 | No | Euler × 4 | 5.742 | 5.466 | 1.050× | 618 → 570 |
| UNet-N | F32 | Yes | Euler × 4 | 5.162 | 4.778 | 1.080× | 778 → 676 |
| UNet-N | F32 | Yes | Midpoint × 2 | 10.512 | 9.245 | 1.137× | 1555 → 1252 |
| DiT-N | F32 | Yes | Euler × 4 | 6.207 | 5.623 | 1.104× | 670 → 583 |
| DiT-N | F32 | Yes | Midpoint × 2 | 12.543 | 11.020 | 1.138× | 1339 → 1067 |
| UNet-N | F16 | No | Euler × 4 | 4.819 | 4.599 | 1.048× | 730 → 673 |
| DiT-N | F16 | No | Euler × 4 | 5.768 | 5.456 | 1.057× | 642 → 585 |
| UNet-N | F16 | Yes | Euler × 4 | 5.098 | 4.669 | 1.092× | 810 → 693 |
| UNet-N | F16 | Yes | Midpoint × 2 | 10.277 | 8.980 | 1.144× | 1619 → 1269 |
| DiT-N | F16 | Yes | Euler × 4 | 6.398 | 5.670 | 1.128× | 698 → 599 |
| DiT-N | F16 | Yes | Midpoint × 2 | 12.730 | 10.746 | 1.185× | 1395 → 1083 |

The maximum absolute difference was zero for raw and clamped frames and all enabled heads.
These measurements test numerical agreement and sampler latency on fixed inputs. They do not
measure trained rollout quality. Effects vary with GPU load and the fraction of time spent in
the backbone. A single unguided Euler step has no repeated work to remove.

### Batched conditioning and guidance in a recurrent rollout

Run [the whole-step benchmark](../crates/folo-world/benches/guided.rs) with
`cargo bench -p folo-world --bench guided`. Its default Nano models have seeded weights and nonzero
modulation, decoder and memory projections. To exercise trained discrete-action pixel models, set
`FOLO_BENCH_UNET` and/or `FOLO_BENCH_DIT` to local weights files. The DiT loader reads the
`dit` configuration from the file and loads it directly into `DiTWorldModel`.

The table compares release builds of the same workload on `aead1dfb3` (already using factored
sampling) and with the batched projections and guidance above. Both used trained 64×64 Nano
weights, two context frames, 24 memory channels, reward and done heads, and two solver steps.
The UNet used Pong weights and the DiT used Shooter weights with patch size 4. Both start from
seeded synthetic context, cycle through the action IDs and draw fresh Philox noise on each step.
Midpoint uses `tau = 0.12`, Euler uses zero. CFG 1 disables guidance.

Each time is the median of seven synchronized rounds of 16 consecutive `RolloutEngine::step`
calls on a shared RTX 4080 SUPER (Windows, Vulkan, Rust 1.100.0). All 112 timed calls per case
replayed the plan. Timing includes noise, action and frame history updates, both heads and memory.
It excludes reset, warmup and downloads. Operation counts come from a separate eager trace.

| Model | Precision | Solver | CFG | Previous ms | Batched ms | Speedup | GPU operations |
|---|---|---|---:|---:|---:|---:|---:|
| UNet | F32 | Euler | 1 | 2.726 | 2.489 | 1.095× | 381 → 343 |
| UNet | F32 | Euler | 1.8 | 4.887 | 3.342 | 1.462× | 691 → 397 |
| UNet | F32 | Midpoint | 1.8 | 9.753 | 6.195 | 1.574× | 1337 → 707 |
| DiT | F32 | Euler | 1 | 3.175 | 2.899 | 1.095× | 340 → 310 |
| DiT | F32 | Euler | 1.8 | 5.680 | 3.483 | 1.631× | 612 → 358 |
| DiT | F32 | Midpoint | 1.8 | 11.387 | 6.441 | 1.768× | 1184 → 642 |
| UNet | F16 | Euler | 1 | 2.978 | 2.581 | 1.154× | 392 → 351 |
| UNet | F16 | Euler | 1.8 | 4.906 | 3.290 | 1.491× | 702 → 405 |
| UNet | F16 | Midpoint | 1.8 | 9.769 | 6.169 | 1.584× | 1354 → 715 |
| DiT | F16 | Euler | 1 | 3.188 | 2.905 | 1.097× | 350 → 317 |
| DiT | F16 | Euler | 1.8 | 5.825 | 3.580 | 1.627× | 622 → 365 |
| DiT | F16 | Midpoint | 1.8 | 11.310 | 6.411 | 1.764× | 1200 → 649 |

All 12 cases matched their baseline's 64-bit fingerprint of the raw and clamped frames, reward,
done logits and recurrent state over a separate 16-step rollout. This checks numerical agreement
on these trajectories. It does not measure game accuracy or guarantee identical rounding on
other devices. Timings vary with GPU load.

#### Starting from game frames

Set `FOLO_BENCH_GAMES=1` with a discrete Pong UNet checkpoint and a discrete Shooter DiT
checkpoint to replace the synthetic context with built-in simulator frames. To compare an
earlier checkout, copy `benches/guided.rs` and the corresponding `[[bench]]` entry into
its `folo-world` crate. Each game starts at seed 2316. The two-frame context contains the
initial state and one transition with action 0. The model receives that action history.
The next 16 actions cycle through the game's discrete IDs starting from zero. The simulator
and model get the same actions. Only the model's own predictions feed back into its context.

PSNR here is `10 log10(4 / MSE)` over all 16 clamped RGB frames in [−1, 1], compared with
the simulator. Rendering and scoring occur outside the timed region. The table gives the
median of four process medians per revision in A-B-B-A-A-B-B-A order on the same GPU,
with the same weights and solver settings as above. A is `aead1dfb3`, B uses batched
conditioning. Each median covers seven rounds of 16 steps. The reported PSNR agreed to
five decimal places between revisions on all 12 trajectories.

| Game | Precision | Solver | CFG | Previous ms | Batched ms | PSNR (dB) |
|---|---|---|---:|---:|---:|---:|
| Pong | F32 | Euler | 1 | 2.671 | 2.497 | 22.948 |
| Pong | F32 | Euler | 1.8 | 4.997 | 3.452 | 22.909 |
| Pong | F32 | Midpoint | 1.8 | 9.888 | 6.409 | 21.137 |
| Shooter | F32 | Euler | 1 | 3.165 | 2.945 | 21.284 |
| Shooter | F32 | Euler | 1.8 | 5.993 | 3.638 | 22.007 |
| Shooter | F32 | Midpoint | 1.8 | 11.880 | 6.786 | 20.633 |
| Pong | F16 | Euler | 1 | 2.723 | 2.516 | 22.949 |
| Pong | F16 | Euler | 1.8 | 5.034 | 3.397 | 22.896 |
| Pong | F16 | Midpoint | 1.8 | 9.871 | 6.397 | 21.156 |
| Shooter | F16 | Euler | 1 | 3.178 | 2.918 | 21.284 |
| Shooter | F16 | Euler | 1.8 | 5.827 | 3.597 | 22.039 |
| Shooter | F16 | Midpoint | 1.8 | 11.494 | 6.544 | 20.635 |

The F32 Shooter Midpoint fingerprint varied across runs on **both** revisions. A separate
diagnostic replayed that trajectory 96 times in each of two processes per revision and
compared the unrounded frame, raw output, heads and memory with the first rollout in each
process. The first dumps matched across all four processes. The largest absolute difference
from the first rollout was 1.26e-4 on both revisions. Treat the fingerprints as a diagnostic.
A single game seed cannot establish average prediction
quality or planning performance.

### Head-to-head SOTA comparison (`arena64` & `breakout64`, RTX 4080 SUPER)

Measured on the same 16 held-out 64×64 validation episodes (`context_len = 4`, 16-step autoregressive
rollout) on **NVIDIA GeForce RTX 4080 SUPER**, comparing `folo-world-n` (`spec = 3`, 5.9M params, trained
with `--amp --reward --done`; evaluated at ~438–442 FPS F32 with reward/done heads before #969/#977, while
the separate `cargo bench -p folo-world --bench rollout` F16 `ForwardPlans` microbenchmark on
`predict_reward_done = false` measured `1.542 ms/step` = 648.6 FPS in #948, `1.488 ms/step` = 672.1 FPS in
#951, and `1.346 ms/step` = 742.9 FPS median / 814.6 FPS best post-fusion) against official
**DIAMOND-Atari** (`eloialonso/diamond`, 4.4M params, 3-step EDM) and the third-party PyTorch **DreamerV3**
reproduction (`NM512/dreamerv3-torch`, 15.7M params, RSSM) trained on the exact same `.fep` splits:

| benchmark & model | solver / steps | 1-step PSNR | mean 16-step PSNR | 1-step SSIM | mean 16-step SSIM | val reward MAE | 40-step env `done_f1` |
|---|---|---:|---:|---:|---:|---:|---:|
| `arena64` — `dreamerv3-torch` (15.7M) | RSSM | 18.84 dB | 18.72 dB | 0.6909 | 0.6961 | **0.0473** | — |
| `arena64` — DIAMOND-Atari (4.4M) | 3-step EDM | 39.00 dB | 23.42 dB | 0.9915 | 0.8650 | — | — |
| `arena64` — **`folo-world-n` (5.9M)** | 3-step Euler | 38.74 dB | 23.51 dB | 0.9935 | 0.8654 | 0.0510 | — |
| `arena64` — **`folo-world-n` (5.9M)** | **1-step Euler** | **40.08 dB** | **25.38 dB** | **0.9944** | **0.8816** | 0.0476 | — |
| `breakout64` — `dreamerv3-torch` (15.7M) | RSSM | 27.03 dB | 25.08 dB | 0.9293 | 0.9194 | 0.0634 | — |
| `breakout64` — DIAMOND-Atari (4.4M) | 3-step EDM | 47.78 dB | 34.94 dB | 0.9964 | **0.9825** | — | — |
| `breakout64` — **`folo-world-n` (5.9M)** | 3-step Euler | 49.13 dB | 33.59 dB | **0.9986** | 0.9719 | 0.0308 | 0.737 |
| `breakout64` — **`folo-world-n` (5.9M)** | **1-step Euler** | **50.46 dB** | **35.79 dB** | **0.9986** | 0.9750 | **0.0245** | **0.800** |

### Diffusion Transformer rollout (`DiTWorldModel` & `LatentDiTWorldModel`)

Measured with `cargo bench -p folo-world --bench dit_rollout` (added in PR #985) on **NVIDIA GeForce RTX
4080 SUPER** (Vulkan, `shader_f16 = true`), capturing the fused `LayerNorm + AdaLN` and `SwiGLU` GPU
kernels (#981), `context_len = 4`, `Discrete { num_actions: 9 }`, median of 3 timed rounds (30
single-stream / 15 batched steps each, 4 warmup steps):

- **Parameter counts (`no reward/done`):** `folo-dit-tiny` (`D=128, L=2, H=4`: 764,144 pixel `p=4` / 751,840
  latent `p=2`), `folo-dit-n` (`D=256, L=6, H=4`: 7,682,992 / 7,658,400), `folo-dit-s` (`D=384, L=8, H=6`:
  22,511,344 / 22,474,464), `folo-dit-m` (`D=512, L=12, H=8`: 58,855,216 / 58,806,048).

| model & workload (256 tokens) | precision & solver | mode | latency | throughput | `ForwardPlans` replays |
|---|---|---|---:|---:|---:|
| `folo-dit-n` 64×64 pixel (`p=4`, `B=1`) | F32 1-step Euler | eager / `ForwardPlans` | 1.901 / **1.659 ms/step** | 526.0 / **602.9 FPS** | 0/90 / **90/90** |
| `folo-dit-n` 64×64 pixel (`p=4`, `B=1`) | F32 3-step Euler | `ForwardPlans` | **4.773 ms/step** | **209.5 FPS** | **90/90** |
| `folo-dit-n` 64×64 pixel (`p=4`, `B=1`) | F16 1-step Euler | eager / `ForwardPlans` | 2.028 / **1.685 ms/step** | 493.2 / **593.4 FPS** | 0/90 / **90/90** |
| `folo-dit-n` 64×64 pixel (`p=4`, `B=1`) | F16 3-step Euler | `ForwardPlans` | **5.169 ms/step** | **193.5 FPS** | **90/90** |
| `folo-dit-s` 64×64 pixel (`p=4`, `B=1`) | F32 1-step Euler | eager / `ForwardPlans` | 3.057 / **2.849 ms/step** | 327.1 / **351.0 FPS** | 0/90 / **90/90** |
| `folo-dit-s` 64×64 pixel (`p=4`, `B=1`) | F32 3-step Euler | `ForwardPlans` | **8.507 ms/step** | **117.5 FPS** | **90/90** |
| `folo-dit-s` 64×64 pixel (`p=4`, `B=1`) | F16 1-step Euler | eager / `ForwardPlans` | 3.083 / **2.935 ms/step** | 324.3 / **340.7 FPS** | 0/90 / **90/90** |
| `folo-dit-s` 64×64 pixel (`p=4`, `B=1`) | F16 3-step Euler | `ForwardPlans` | **8.879 ms/step** | **112.6 FPS** | **90/90** |
| `folo-dit-n` + `WorldVae d8c8` 256×256 (`p=2`, `B=1`) | F32 / F16 1-step Euler | `ForwardPlans` | **4.195 / 4.362 ms/step** | **238.4 / 229.3 FPS** | **90/90** |
| `folo-dit-n` + `WorldVae d8c8` 256×256 (`p=2`, `B=1`) | F32 / F16 3-step Euler | `ForwardPlans` | **7.603 / 8.113 ms/step** | **131.5 / 123.3 FPS** | **90/90** |
| `folo-dit-s` + `WorldVae d8c8` 256×256 (`p=2`, `B=1`) | F32 / F16 1-step Euler | `ForwardPlans` | **5.371 / 5.610 ms/step** | **186.2 / 178.2 FPS** | **90/90** |
| `folo-dit-s` + `WorldVae d8c8` 256×256 (`p=2`, `B=1`) | F32 / F16 3-step Euler | `ForwardPlans` | **11.211 / 11.772 ms/step** | **89.2 / 84.9 FPS** | **90/90** |
| `folo-dit-n` `BatchedRolloutEngine` (`B=16`, r/d) | F32 / F16 1-step Euler (64×64 pixel) | `ForwardPlans` | **5.141 / 5.289 ms/b16** | **3,113 / 3,025 br/s** | **45/45** |
| `folo-dit-n` `BatchedRolloutEngine` (`B=16`, r/d) | F32 / F16 1-step Euler (32×32×8 latents-only) | `ForwardPlans` | **5.169 / 5.282 ms/b16** | **3,095 / 3,029 br/s** | **45/45** |
| `folo-dit-s` `BatchedRolloutEngine` (`B=16`, r/d) | F32 / F16 1-step Euler (64×64 pixel) | `ForwardPlans` | **11.517 / 11.370 ms/b16** | **1,389 / 1,407 br/s** | **45/45** |
| `folo-dit-s` `BatchedRolloutEngine` (`B=16`, r/d) | F32 / F16 1-step Euler (32×32×8 latents-only) | `ForwardPlans` | **11.364 / 11.473 ms/b16** | **1,408 / 1,395 br/s** | **45/45** |

### Latent 256×256 rollout (`LatentFlowWorldModel` + `WorldVae`)

Measured with `cargo bench -p folo-world --bench latent_rollout` on **NVIDIA GeForce RTX 4080 SUPER**
(Vulkan, `shader_f16 = true`), `folo-world-n` (`latent_channels = 8`, 5,879,112 params) + `WorldVae`
(`downsample = 8`, `latent_channels = 8`, `base_channels = 32`, `Nearest` 1,879,315 params / `PixelShuffle`
2,782,067 params) at **256×256 → 32×32×8 latent**, `context_len = 4`, `batch = 1`, 30 timed steps after
4 warmup steps (compiling the full latent ODE integration, context/action-history ring shift, and 256×256
VAE decode into one `ForwardPlans::run_many` command list):

| precision & solver | mode | historical #949 baseline (ms / FPS) | post-fusion (ms / FPS) | delta | `ForwardPlans` replays |
|---|---|---:|---:|---:|---:|
| F32 1-step Euler | eager | 8.203 / 121.9 *(cold)* | 3.572 / 280.0 | *see note* | 0/30 |
| F32 1-step Euler (`Nearest`) | `ForwardPlans` | 3.396 / 294.4 | 3.499 / 285.8 | −2.9% *(noise)* | 30/30 |
| **F32 1-step Euler (`PixelShuffle`)** | `ForwardPlans` | — | **3.227 / 309.9** | *new (#966)* | **30/30** |
| F32 3-step Euler | eager | 5.555 / 180.0 | 5.371 / 186.2 | +3.4% | 0/30 |
| F32 3-step Euler | `ForwardPlans` | 5.475 / 182.7 | **5.307 / 188.4** | +3.2% | 30/30 |
| F32 2-step Midpoint | eager | 6.683 / 149.6 | 6.469 / 154.6 | +3.3% | 0/30 |
| F32 2-step Midpoint | `ForwardPlans` | 6.560 / 152.4 | **6.308 / 158.5** | +4.0% | 30/30 |
| F16 1-step Euler | eager | 7.433 / 134.5 *(cold)* | 3.487 / 286.8 | *see note* | 0/30 |
| F16 1-step Euler (`Nearest`) | `ForwardPlans` | 4.076 / 245.4 | **3.480 / 287.4** | **+17.1%** | 30/30 |
| **F16 1-step Euler (`PixelShuffle`)** | `ForwardPlans` | — | **3.235 / 309.1** | *new (#966)* | **30/30** |
| F16 3-step Euler | eager | 6.194 / 161.5 | 5.472 / 182.7 | **+13.2%** | 0/30 |
| F16 3-step Euler | `ForwardPlans` | 6.204 / 161.2 | **5.368 / 186.3** | **+15.6%** | 30/30 |
| F16 2-step Midpoint | eager | 8.847 / 113.0 | 6.421 / 155.7 | **+37.8%** | 0/30 |
| F16 2-step Midpoint | `ForwardPlans` | 7.404 / 135.1 | **6.358 / 157.3** | **+16.5%** | 30/30 |

*Note: in the historical #949 baseline, the first eager row of each dtype (`F32 1-step Euler eager` `8.203 ms`
and `F16 1-step Euler eager` `7.433 ms`) ran slower than 3-step eager (`5.555` / `6.194 ms`) due to a
cold-start / transient-load spike, so raw ratios against those two rows are omitted.*

Standalone `WorldVae` microbenchmarks and 16-epoch 256×256 `arena` training (`d8c8`, `base_channels = 32`,
`batch_size = 8`, `lr0 = 2e-3`, `use_ema = true`, 3-run medians on quiet RTX 4080 SUPER):

- **256×256 standalone `WorldVae::decode` (`B = 1`):** `Nearest` **2.469 ms** (`405.0 FPS`, F32) /
  **2.456 ms** (`407.2 FPS`, F16); `PixelShuffle` **2.254 ms** (`443.7 FPS`, F32) / **2.218 ms**
  (`450.9 FPS`, F16 — 10% faster than `Nearest`).
- **256×256 forward + loss + backward train step (`B = 8`):** `Nearest` + legacy loss **47.20 ms/step**
  (F32), `Nearest` + SOTA SSIM/Laplacian loss **49.53 ms/step** (F32, `+4.9%`), `PixelShuffle` + SOTA loss
  **47.92 ms/step** (F32) / **43.35 ms/step** (AMP, `-9.5%` vs F32).
- **16-epoch 256×256 `arena` `WorldVae` training & recon PSNR:**
  - *Historical #949 baseline (`Nearest` + legacy L1/MSE/grad, F32, no preceding step-bench shader warmup):*
    `16.87 s`, loss `0.2491 -> 0.0294`, `25.08 dB` train / **24.96 dB** best val PSNR.
  - *Post-fusion (`Nearest` + SOTA SSIM/Laplacian + `kl_warmup_epochs = 2`, F32, pre-warmed by the step
    microbenchmarks in `latent_rollout`):* **8.89 s** wall time, loss `0.3702 -> 0.0410`, **25.34 dB** train /
    **25.25 dB** best val PSNR (**+0.29 dB** over the legacy-loss run).
  - *Post-fusion (`PixelShuffle` + SOTA SSIM/Laplacian + `kl_warmup_epochs = 2`, AMP, added in PR #985):*
    **8.51 s** wall time, loss `0.6145 -> 0.0656`, `22.66 dB` train / `22.54 dB` best val PSNR *(observed
    PSNR at this 16-epoch AMP schedule with 48% more parameters — 2.78M vs 1.88M — and higher initial loss;
    `PixelShuffle` decodes ~10% faster at inference while trailing `Nearest` F32 at 16 epochs)*.

### Recurrent spatial memory overhead (`memory_channels = 64`)

With opt-in recurrent spatial memory (`memory_channels = 64`, `6,108,547` params = `+246,720` params,
16 KB bottleneck state `[1, 64, 8, 8]`, `ForwardPlans::run_many` including `h_{t-1} -> h_t`), paired
back-to-back in `cargo bench -p folo-world --bench rollout` (3-run medians):

| precision & solver | historical #950 `mem=64` (ms / FPS) | post-fusion stateless (ms) | post-fusion `mem=64` (ms / FPS) | overhead vs stateless | delta vs #950 | `ForwardPlans` replays |
|---|---:|---:|---:|---:|---:|---:|
| F32 1-step Euler | 1.639 / 610.2 | 1.431 | **1.517 / 659.2** | +0.086 ms | **+8.0%** | 30/30 |
| F32 3-step Euler | 4.780 / 209.2 | 4.023 | **4.293 / 232.9** | +0.270 ms | **+11.3%** | 30/30 |
| F16 1-step Euler | 1.755 / 569.6 | 1.346 | **1.431 / 698.8** | +0.085 ms | **+22.6%** | 30/30 |
| F16 3-step Euler | 5.047 / 198.2 | 3.945 | **4.092 / 244.4** | +0.147 ms | **+23.3%** | 30/30 |

### Batched parallel MPC rollout (`BatchedRolloutEngine`, `B = 16` vs `16× B = 1`)

Measured with `cargo bench -p folo-world --bench batched_rollout` on **NVIDIA GeForce RTX 4080 SUPER**
(Vulkan, `shader_f16 = true`), `folo-world-n` (`context_len = 4`, `predict_reward_done = true`) at `B = 16`
parallel counterfactual trajectories vs `16×` sequential `RolloutEngine` (`B = 1`) steps (15 timed batch
steps after 4 warmup steps, 3-run medians):

| workload & mode | historical #963 *(~2× GPU load)* `16× B=1` / `B=16` | post-fusion `16× B=1` (ms) | post-fusion `B=16` (ms / br/s) | vs `16× B=1` | `ForwardPlans` replays |
|---|---:|---:|---:|---:|---:|
| F32 64×64 1-step Euler | 50.71 / 13.04 ms *(0/15)* | 23.10 | **5.99 ms / 2,671 br/s** | 3.86× | **15/15** *(was 446 MiB)* |
| F32 64×64 3-step Euler | 146.85 / 39.69 ms *(0/15)* | 68.81 | **18.08 ms / 885 br/s** | 3.81× | **15/15** *(was 447 MiB)* |
| F16 64×64 1-step Euler | 54.50 / 13.38 ms *(0/15)* | 22.46 | **6.01 ms / 2,662 br/s** | 3.74× | **15/15** *(was 464 MiB)* |
| F16 64×64 3-step Euler | 162.32 / 41.35 ms *(0/15)* | 66.63 | **17.70 ms / 904 br/s** | 3.76× | **15/15** *(was 465 MiB)* |
| F32 256×256 latent (`step_batch`, decoded) | 109.52 / 58.87 ms *(2.47 GiB)* | 57.71 *(decoded)* | **23.32 ms / 686 br/s** | 2.47× | 0/15 *(1.28 GiB > 256 MiB)* |
| F16 256×256 latent (`step_batch`, decoded) | — | 58.33 *(decoded)* | **20.16 ms / 794 br/s** | 2.89× | 0/15 *(653 MiB > 256 MiB)* |
| **F32 256×256 latent (`step_batch_latents`)** | 109.52 / 5.43 ms *(15/15)* | 57.71 *(decoded)* | **2.66 ms / 6,015 br/s** | **21.70×** *(vs decoded)* | **15/15** |
| **F16 256×256 latent (`step_batch_latents`)** | 116.72 / 28.74 ms *(15/15)* | 58.33 *(decoded)* | **2.43 ms / 6,584 br/s** | **24.00×** *(vs decoded)* | **15/15** |

*Provenance & load-invariant gains:* The historical PR #963 table was measured under ~2× shared-GPU
contention (its `16× B=1` controls took `50.71 ms` / `109.52 ms` vs `23.10 ms` / `57.71 ms` on our quiet
GPU), so raw cross-run latency ratios against #963 are not quoted. Three load-invariant gains stand out:
1. **Plan-footprint reduction & replay unlock:** Cumulatively, `ForwardPlans` buffer aliasing (#967) and
   fused `GroupNorm + FiLM + GELU` (#977) dropped 64×64 `B = 16` plans from `446–465 MiB` below the
   256 MiB cap (with #977 crossing the F32 threshold from `275 MiB` to `15/15` replays), and halved 256×256
   decoded F32 plan footprint (`2.47 GiB -> 1.28 GiB`).
2. **F16-vs-F32 convergence on `step_batch_latents`:** In #963, F16 `step_batch_latents` was **5.29× slower**
   than F32 (`28.74 ms` vs `5.43 ms`); after native F16 `GroupNorm` (#969) and fused AdaGN (#977), F16 is
   **9.5% faster** than F32 (`2.43 ms` vs `2.66 ms`, **6,584 branches/s** — `~19.4 ms` for an 8-step
   16-branch lookahead), a **5.79× relative F16 speedup** independent of background load.
3. **Combined batching + VAE-skipping speedup:** The `21.70×` / `24.00×` ratios compare `step_batch_latents`
   against `16×` sequential decoded `RolloutEngine` steps (`16× B=1, decoded`), capturing both batching and
   skipping all 16 per-step 256×256 VAE decodes during MPC lookahead.

### Conditioning in four parallel rollouts

Run `FOLO_BENCH_CONDITIONING=1 cargo bench -p folo-world --bench batched_rollout`.
For a comparison across revisions, use the same [benchmark](../crates/folo-world/benches/batched_rollout.rs)
on both. It measures one `BatchedRolloutEngine::step_batch` over four 64×64 trajectories.
The Nano UNet and Nano DiT (patch size 4) have four context frames, nine discrete actions,
24 memory channels and reward and termination heads. The seeded weights include nonzero
modulation, output and memory projections. The four samples start with the same context,
share each Philox noise draw and receive different actions at each step.

Euler uses four steps without guidance. Midpoint uses one step with guidance 1.8 and
`tau = 0.12`. Both fit 16 conditioning rows. Each process times seven synchronized
rounds of eight steps after warmup. Each round synchronizes before the first step and
after the eighth, so host work can overlap GPU execution. The table reports amortized
milliseconds per batch step, including noise generation, action upload, ODE integration,
both heads and state updates. It excludes reset, hashing and downloads.

The control uses `c587e162e`. Each time is the median of four process medians in milliseconds
on a shared Windows RTX 4080 SUPER (Vulkan, Rust 1.100.0). The four pairs alternate which
build goes first. The operation counts come from a separate trace of the first step.

| Model | Precision | Solver | Previous ms | Packed ms | Latency reduction | GPU operations |
|---|---|---|---:|---:|---:|---:|
| UNet | F32 | Euler | 7.937 | 7.410 | 6.6% | 698 → 582 |
| UNet | F32 | Midpoint | 7.799 | 7.382 | 5.4% | 668 → 576 |
| DiT | F32 | Euler | 7.596 | 6.988 | 8.0% | 645 → 553 |
| DiT | F32 | Midpoint | 7.616 | 7.094 | 6.9% | 613 → 545 |
| UNet | F16 | Euler | 7.800 | 7.316 | 6.2% | 715 → 590 |
| UNet | F16 | Midpoint | 7.718 | 7.416 | 3.9% | 679 → 584 |
| DiT | F16 | Euler | 7.377 | 6.874 | 6.8% | 661 → 560 |
| DiT | F16 | Midpoint | 7.215 | 6.816 | 5.5% | 623 → 552 |

All 32 paired comparisons favored the packed table. Every timed step replayed the plan.
For each case, both builds produced the same eight-step fingerprint of the raw endpoints,
RGB frames, rewards, termination logits and recurrent memory. This checks agreement on
these inputs. Timings depend on machine load and the weights are synthetic.

### GPU MPC planner decision latency (`WorldPlanner`, `folo-world-n`, 1-step Euler)

Measured with `cargo bench -p folo-world --bench planner` on **NVIDIA GeForce RTX 4080 SUPER**
(Vulkan, `shader_f16 = true`), `folo-world-n` (`context_len = 4`, `predict_reward_done = true`, 4 discrete
actions, horizon `H = 4`, batch `B = 16`, 10 timed decisions after 2 warmup decisions, 3-run medians),
comparing pre-#977 PR #974 numbers against post-fusion (`05683d2bd`):

| workload & planner | pre-#977 #974 (ms / Hz) | post-fusion (ms / Hz) | delta | branches / steps | `ForwardPlans` replays |
|---|---:|---:|---:|---:|---:|
| F32 64×64 pixel — `BeamSearch` (`W=4, B=16`) | 30.62 / 32.7 *(0 rep)* | **26.20 / 38.2** | **+16.9%** | 52 / 52 | **40 / 40** |
| F32 64×64 pixel — `CEM` (`N=16, E=4, it=2`) | 59.28 / 16.9 *(0 rep)* | **53.11 / 18.8** | **+11.6%** | 32 / 128 | **80 / 80** |
| F32 64×64 pixel — `MPPI` (`N=16, it=1`)† | 30.17 / 33.1 *(16/64)* | **44.57 / 22.4** | *+1 cond. br* | 17 / 68 | **68** |
| F16 64×64 pixel — `BeamSearch` (`W=4, B=16`) | 38.72 / 25.8 | **26.05 / 38.4** | **+48.6%** | 52 / 52 | **40 / 40** |
| F16 64×64 pixel — `CEM` (`N=16, E=4, it=2`) | 60.40 / 16.6 | **52.50 / 19.0** | **+15.0%** | 32 / 128 | **80 / 80** |
| F16 64×64 pixel — `MPPI` (`N=16, it=1`)† | 31.11 / 32.1 *(16/64)* | **44.79 / 22.3** | *+1 cond. br* | 17 / 68 | **68** |
| **F32 256×256 latent (`32×32×8`) — `BeamSearch`** | 13.04 / 76.7 | **11.91 / 84.0** | **+9.5%** | 52 / 52 | **40 / 40** |
| **F32 256×256 latent (`32×32×8`) — `CEM`** | 27.19 / 36.8 | **23.43 / 42.7** | **+16.0%** | 32 / 128 | **80 / 80** |
| **F32 256×256 latent (`32×32×8`) — `MPPI`†** | 13.41 / 74.6 *(16/64)* | **18.94 / 52.8** | *+1 cond. br* | 17 / 68 | **64** |
| F16 256×256 latent (`32×32×8`) — `BeamSearch` | 15.13 / 66.1 | **12.30 / 81.3** | **+23.0%** | 52 / 52 | **40 / 40** |
| F16 256×256 latent (`32×32×8`) — `CEM` | 28.15 / 35.5 | **24.58 / 40.7** | **+14.5%** | 32 / 128 | **80 / 80** |
| F16 256×256 latent (`32×32×8`) — `MPPI`† | 13.80 / 72.5 *(16/64)* | **19.80 / 50.5** | *+1 cond. br* | 17 / 68 | **64** |

*† In #974 review, `MPPI` added a conditional consensus-sequence verification pass for multimodal honesty:
whenever the synthesized mode sequence is not already among the 16 samples, `MPPI` evaluates one extra
4-step branch (`17` branches / `68` steps on the final timed decision here, vs `16 / 64` in the initial
pre-review table). Because that extra 4-step pass is skipped on mode hits, 10 timed decisions execute
between 40 and 80 total GPU plan steps (`64` and `68` replays reflect 100% plan replay, not missed plans).
Fused `GroupNorm + FiLM + GELU` (#977) also reduced F32 64×64 plan footprint below the 256 MiB cap
(`0 -> 40/80` replays).*

### Batched planner score readbacks

The next rollout step consumes device-resident state. Only the search needs host scores.
[WorldPlanner](../crates/folo-world/src/planner/scoring.rs) groups up to 16 transitions into
one `download_many` submission. CEM and MPPI drain the scores at each candidate chunk
boundary. Beam search drains before pruning, so it can group action repeats and the two heads
of a single transition. MPPI still verifies an unsampled nominal sequence.

[Exhaustive search](../crates/folo-world/src/planner/exhaustive.rs) imagines each distinct
action prefix once under shared noise, because a state then depends only on the actions that led
to it. Four actions over four steps take `4 + 16 + 64 + 256 = 340` branch steps, not `4 × 256 = 1024`.
It drains the scores after each step of the tree. Searches over one step or that fit in one batch drain at
chunk boundaries and share their prefixes [as CEM and MPPI do](#one-lane-per-distinct-state). Independent
noise and custom scorers still roll every sequence out in full. `PlanResult::imagined_steps` counts the transitions of all evaluated sequences
either way, 1024 here.

Each queued pair contains the symlog reward and two termination logits. With batch width
`B`, the queue holds at most `16 × 3 × B` F32 elements (6 KiB at B=32), excluding allocator
rounding, staging buffers and host copies. A narrow view can keep a whole head alive.
Only active lanes are transferred. The queue retains no frames, action histories or memory.
The CPU decodes scores in transition order, keeping separate F64 probabilities for termination
and survival. A bad prediction can be detected after later steps have run, but an error
restores the previous rollout state and leaves the warm start unchanged.

A custom model may write its next memory into an output buffer it has already returned, also when every
branch views the same buffer. Every planner copies the memory of a state it returns to: the root, a prefix
before it branches, a beam that waits for the next step and the state restored after an error. Within one
solve, the sampler copies the incoming memory before the first of several velocity evaluations, and the
memory it returns when guidance or `antithetic_mean` still runs evaluations after it. Built-in models return
fresh memory, so their solves skip both copies.

Run `FOLO_GPU_BACKEND=vulkan cargo bench -p folo-world --bench planner` for decision latency,
waits, submissions and replays. The counts cover all ten timed decisions. The standard
benchmark runs one revision at a time. The following paired measurements used
the benchmark's Nano models with four discrete actions, H=4, B=16, one Euler step, shared
noise and seed 42. Pixel inputs were 64×64 and the 256×256 latent model ran at 32×32×8.
Each revision ran two warmup decisions, then eight alternating rounds of five decisions
on a Windows RTX 4080 SUPER (Vulkan). Values are medians of round means in ms per decision.
The local harness linked both versions of `folo-world` (Rust 1.100.0, opt-level 3) into
one process with the same cached debug dependencies. These timings measure seeded
`plan_from_state` calls in that build, excluding checkpoint loading, context encoding,
CLI overhead and execution of the chosen action.

To repeat the paired comparison, initialize both planners as in
[`benches/planner.rs`](../crates/folo-world/benches/planner.rs). Use seed 42 for the model,
engine and planner, seed 11 for the VAE and seed 7 for the initial Gaussian context
(standard deviation 0.5). Keep each planner's warm start across rounds and plan from the
same root on every call. Alternate which version goes first. Synchronize before each timed
round and compare decisions and state outside the timer. For the extra continuous cases
below, use two action dimensions bounded by [−1, 1] and replace parameters matching `out_conv.`,
`film.proj.` or `fuse_out.` in parameter order with zero-mean Gaussian samples
(standard deviation 0.01, one RNG seeded with 19) before converting the model precision.

| Planner | Input | Precision | Before (`debe1cd0e`) | Batched | Faster rounds |
|---|---|---|---:|---:|---:|
| CEM, 2 rounds of 16 samples, 4 elites | Pixel | F32 | 47.65 | 41.04 | 8/8 |
| CEM | Pixel | F16 | 46.27 | 40.01 | 8/8 |
| CEM | Latent | F32 | 26.41 | 20.13 | 8/8 |
| CEM | Latent | F16 | 27.24 | 20.36 | 8/8 |
| MPPI, 16 samples | Pixel | F16 | 33.02 | 29.58 | 8/8 |
| MPPI | Latent | F32 | 19.21 | 15.68 | 8/8 |
| Beam, width 4 | Pixel | F32 | 24.05 | 23.65 | 6/8 |
| Beam, width 4 | Latent | F32 | 13.23 | 12.16 | 7/8 |

CEM went from 16 waits to 2 per decision, with the same 8 plan replays. Beam search
went from 8 waits to 4. The small pixel beam difference is inconclusive on a shared GPU.
With three actions and H=3, exhaustive search over 27 sequences in batches of 16 took
17.60 → 14.82 ms (latent F32, 8/8), before it shared prefixes. A separate continuous control case used two action
dimensions, 24 recurrent channels and nonzero output, modulation and memory projections.
With H=6 and three CEM rounds of 32 samples (8 elites), pixel F16 took 174.70 → 161.30 ms
and latent F32 took 95.83 → 82.81 ms (eight rounds of three decisions each, 36 → 3 waits).
Both versions agreed on every action sequence, return, survival probability and branch
count, and on warm starts and rollout state fingerprints after each round.

Prefix sharing was measured separately with the exhaustive cases of the same benchmark (four actions,
H=4, 256 sequences). `WorldPlanner::new` picks a batch of 64 for this search. The `9df079155` and
current executables alternated for six rounds of ten decisions. Times are medians in ms per decision,
and the change is the median of per-round ratios. Every return was identical.

| Input | Precision | Batch | Full rollouts | Shared prefixes | Change | Faster rounds |
|---|---|---:|---:|---:|---:|---:|
| Pixel | F32 | 64 | 340.99 | 154.01 | −55% | 6/6 |
| Pixel | F16 | 64 | 292.01 | 141.66 | −52% | 6/6 |
| Latent | F32 | 64 | 128.86 | 61.66 | −50% | 6/6 |
| Latent | F16 | 64 | 108.80 | 61.56 | −42% | 6/6 |
| Pixel | F32 | 16 | 370.06 | 154.17 | −56% | 6/6 |
| Pixel | F16 | 16 | 334.25 | 152.79 | −54% | 6/6 |
| Latent | F32 | 16 | 155.78 | 87.56 | −50% | 6/6 |
| Latent | F16 | 16 | 153.69 | 83.81 | −45% | 6/6 |

The search waits more often because it reads the scores of every tree step: 7 times per decision
instead of 4 at batch 64, and 22 instead of 16 at batch 16. The code of the other planners did not
change, yet their results moved between −10% and +14% in the same runs. The cause is unknown, so treat
changes of that size as inconclusive.

### One lane per distinct state

A planner used to step its full batch every time, even when lanes held equal states or no trajectory used
them. Under shared noise a state depends only on the actions that led to it, so
[`lanes.rs`](../crates/folo-world/src/planner/lanes.rs) runs each distinct state once:

- All searches start from one state, so with discrete actions the first step needs one lane per action.
- CEM and MPPI samples share a lane until their discrete actions differ. The more the samples agree, the
  fewer lanes run. Continuous samples share none.
- Partial batches run only the lanes they use. MPPI checks its final sequence in one, and beam search
  expands each beam in one when its candidates do not fit in a single batch.

Each trajectory still accumulates its own scores. After the search the engine holds the full batch again, with
trajectory `i` in lane `i`.

This needs shared noise, no custom scorer (scorers see whole batches) and a model that returns true from
`WorldModel::supports_variable_batch`. The UNet, the DiT and their latent and shared wrappers do. Other models
keep full batches by default, because they may own buffers of a fixed batch size.

A GPU records one plan per batch size and keeps its buffers, so the number of lanes is rounded up to a power of
two there, up to the engine's batch size. The batch sizes of all plans then add up to less than three times
the engine's. The largest measured increase in plan memory is the CEM search with B=32 on F32 pixels, from
194 to 380 MiB. Allowing `3 × 2^k` lanes as well made that search about 15% faster but took 681 MiB.

Two limits follow from this:

- A context keeps plans up to a quarter of the VRAM on a discrete GPU, at least 1 GiB and at most 4 GiB, and
  1 GiB on other GPUs. If the plans of all batch sizes do not fit, it drops the least recently used ones and
  records them again later. Results stay correct, but the search can lose its speedup.
- The first two steps at a new batch size do not replay a plan and are slower. With CEM and MPPI the batch
  sizes depend on the samples, so a new one can first appear after many decisions. In one run of the CEM search
  with B=16 on pixels, 4 of the 80 steps after the warmup did not replay. The slowest decision took 53 ms (F32)
  and 56 ms (F16), the median one 21 ms. `max` in the benchmark shows this. The medians below do not.

On the CPU, all actions, returns, survival probabilities and final rollout states in the runs below were
identical to those of full batches. GPU kernels can round differently at another batch size. Engines with different
batch sizes already differed that way. The return of the last decision moved by at most 7.2e-7 (F32) and
6.1e-4 (F16). Every F32 action sequence stayed the same. In 5 of the 22 F16 cases a sequence with
nearly the same return won at least once, or a continuous action moved by rounding.

`benches/planner.rs` ran on an RTX 4080 SUPER (Vulkan, Windows) and an i7-14700KF, on this version and
`12a827df8` in alternating order, five rounds each. The models have four discrete actions and one Euler step.
Each round takes the median of ten decisions (three on the CPU) from the same root after two warmup decisions.
Cells show the median time per decision in ms before and after, then the median change per round and the
number of faster rounds. Other work shared the machine, so treat changes below about 10% as inconclusive.

| Planner | Pixel F32 | Pixel F16 | Latent F32 | Latent F16 | Latent F32, CPU |
|---|---:|---:|---:|---:|---:|
| Beam, H=4, width 4, B=16 | 22.8 → 19.9 (−13%, 5/5) | 23.4 → 19.6 (−16%, 5/5) | 10.9 → 9.9 (−13%, 3/5) | 10.7 → 9.6 (−5%, 3/5) | 107 → 101 (−11%, 4/5) |
| CEM, H=4, 2 rounds of 16, B=16 | 44.3 → 23.1 (−48%, 5/5) | 44.9 → 23.0 (−49%, 5/5) | 19.6 → 14.2 (−28%, 4/5) | 19.6 → 14.5 (−26%, 5/5) | 218 → 115 (−47%, 5/5) |
| MPPI, H=4, 16 samples, B=16 | 43.9 → 23.1 (−48%, 5/5) | 43.2 → 22.8 (−47%, 5/5) | 18.9 → 12.1 (−36%, 4/5) | 19.1 → 12.2 (−33%, 5/5) | 113 → 89.2 (−24%, 5/5) |
| CEM, H=4, no warm start, B=16 | 44.6 → 38.1 (−15%, 5/5) | 47.3 → 37.3 (−21%, 5/5) | 19.9 → 17.1 (−14%, 4/5) | 19.6 → 16.8 (−16%, 5/5) | 221 → 165 (−24%, 5/5) |
| Beam, H=6, width 8, B=32 | 66.0 → 52.5 (−21%, 5/5) | 64.5 → 55.9 (−13%, 5/5) | 26.3 → 22.2 (−18%, 5/5) | 27.1 → 23.6 (−13%, 5/5) | 329 → 267 (−26%, 5/5) |
| CEM, H=6, 3 rounds of 32, B=32 | 202 → 90.4 (−54%, 5/5) | 194 → 87.9 (−54%, 5/5) | 77.0 → 42.4 (−44%, 5/5) | 76.1 → 42.2 (−45%, 5/5) | 906 → 451 (−50%, 5/5) |
| Exhaustive, H=4, B=16 | 141 → 135 (−4%, 4/5) | 132 → 128 (−3%, 5/5) | 62.5 → 58.3 (−8%, 4/5) | 59.2 → 59.5 (−2%, 3/5) | 632 → 636 (−1%, 3/5) |
| Exhaustive, H=4, B=64 | 158 → 125 (−24%, 5/5) | 139 → 108 (−23%, 5/5) | 53.6 → 42.4 (−20%, 5/5) | 54.0 → 43.2 (−20%, 5/5) | 611 → 520 (−16%, 5/5) |

Planning from one root with a warm start makes CEM samples agree more from decision to decision. The
row without a warm start shows less of that effect. With two continuous actions, CEM has nothing to share:

| Planner, 2 continuous actions | Pixel F32 | Pixel F16 |
|---|---:|---:|
| Beam, H=4, width 4, B=16 | 83.2 → 53.6 (−35%, 5/5) | 77.4 → 50.5 (−34%, 5/5) |
| CEM, H=4, 2 rounds of 16, B=16 | 46.3 → 45.6 (−1%, 3/5) | 44.8 → 44.4 (−1%, 4/5) |
| MPPI, H=4, 16 samples, B=16 | 46.9 → 28.3 (−41%, 5/5) | 46.2 → 27.0 (−43%, 5/5) |
| CEM, H=4, no warm start, B=16 | 46.4 → 47.1 (−1%, 3/5) | 44.2 → 44.2 (+1%, 2/5) |
| Beam, H=6, width 8, B=32 | 475 → 162 (−66%, 5/5) | 441 → 163 (−64%, 5/5) |
| CEM, H=6, 3 rounds of 32, B=32 | 198 → 197 (0%, 2/5) | 182 → 180 (−1%, 3/5) |

### One readback per optimizer step

A training step used to wait for the GPU twice: for its losses, then for the finite check of the
gradients. The value head also waited for every target/eval batch and the latent cache for every chunk and
each VAE weight. Now:

- [`window.rs`](../crates/folo-world/src/train/window.rs) keeps the losses of all microbatches on the
  device and reads them together with the finite flag of the unscaled gradients. Clipping runs while the
  host waits. If a loss or gradient is not finite, the step is skipped and the AMP scale backs off as before.
- The backward pass frees each activation once it has been used, which lowers peak memory.
- The VAE trainer, value head and latent cache decode the frames of a batch on the CPU pool.
- VAE evaluation, value targets and the latent cache leave up to three results in flight while the
  next batch is prepared. The VAE fingerprint reads all weights in one submission and keeps its value.

`benches/training.rs` ran on an RTX 4080 SUPER (Vulkan, tensor cores on, Windows), alternating
executables of `0a8e25f21` and this change for six pairs per case. Values are medians of the runs' median ms
per optimizer step or batch, including data loading. The new version was faster in all six pairs of every case.

| Case | Before, ms | After, ms | Change | Peak memory, MiB | Waits per step |
|---|---:|---:|---:|---:|---:|
| Latent cache, 256×256, B=8, PNG frames | 7.96 | 4.50 | −44% | 180 → 180 | 11.8 → 0.5 |
| Latent cache, raw frames | 6.89 | 4.39 | −36% | 180 → 180 | 11.8 → 0.8 |
| VAE evaluation, 256×256, B=4, F32, PNG | 5.80 | 3.35 | −42% | 131 → 131 | 1.0 → 0.9 |
| VAE evaluation, raw | 5.21 | 3.34 | −36% | 131 → 131 | 1.0 → 0.9 |
| VAE training, 256×256, B=4, AMP, PNG | 10.90 | 9.36 | −14% | 391 → 343 | 2.3 → 1.3 |
| VAE training, 256×256, B=4, AMP, raw | 9.75 | 8.72 | −11% | 391 → 343 | 2.3 → 1.3 |
| VAE training, 64×64, B=16, F32 | 7.08 | 6.62 | −6% | 199 → 161 | 2.3 → 1.3 |
| VAE training, 64×64, B=16, AMP | 4.48 | 4.13 | −8% | 138 → 113 | 2.3 → 1.3 |
| Value head, 64×64, B=32, F32 | 6.32 | 5.92 | −6% | 24 → 20 | 5.7 → 1.5 |
| Value head, AMP | 6.31 | 5.79 | −8% | 16 → 15 | 5.7 → 1.5 |
| UNet Nano, 64×64, B=16, F32 | 24.79 | 23.77 | −4% | 563 → 473 | 2.0 → 1.0 |
| UNet Nano, AMP | 15.24 | 13.71 | −10% | 398 → 336 | 2.0 → 1.0 |
| UNet Nano, AMP, 2 × B=8 accumulated | 16.65 | 15.30 | −8% | 288 → 251 | 3.0 → 1.0 |
| UNet Nano, AMP, B=8, memory, `bptt_steps = 2` | 17.20 | 16.30 | −5% | 403 → 323 | 2.0 → 1.0 |
| UNet Nano on 32×32×8 latents, B=16, AMP | 8.47 | 7.84 | −7% | 248 → 196 | 2.0 → 0.9 |

Earlier rounds ran next to other builds and GPU jobs and were too noisy to show the UNet's gain: the new
version won 37 of 60 pairs. GPU kernels take most of that step, so on a busy computer expect the lower
memory use but not a visible speedup.

A pipelined case still waits once per batch when the GPU is slower than the CPU, but the two then work at
the same time.

Losses and final weights were bit-identical in every VAE, value-head and cache run, and for all three
trainers on the CPU. GPU UNet training differs from run to run in both versions, so there the unit tests
compare the new readback with separate ones bit for bit.

### Batched GPU evaluation (`WorldEvaluator`, `eval_batch_size = 1` vs `4` vs `8`)

Measured with `cargo bench -p folo-world --bench eval_batched` on **NVIDIA GeForce RTX 4080 SUPER**
(Vulkan, `shader_f16 = true`), `folo-world-n` (`context_len = 4`, `predict_reward_done = true`, 3-step
Euler, 8 episodes, horizon 8, 4 counterfactual pairs; dataset includes late-terminating terminal-aligned
probes; 3-run medians), comparing the pre-#977 branch of PR #976 against post-fusion (`05683d2bd`):

| workload & precision | pre-#977 #976 `B=8` wall (ms) | `B=1` wall (ms) | `B=4` wall (ms) | post-fusion `B=8` wall (ms) | `B=8` vs pre-#977 | `B=1 → B=8` step FPS |
|---|---:|---:|---:|---:|---:|---:|
| F32 64×64 `evaluate_env` | 173.1 | 475.7 | 204.4 | **162.1** (`2.93×`) | **−6.4%** | 212.5 → **699.5** |
| F32 64×64 `evaluate_dataset` | 191.9 | 486.6 | 203.1 | **181.4** (`2.68×`) | **−5.5%** | 212.8 → **673.0** |
| F16 64×64 `evaluate_env` | 193.0 | 482.1 | 207.0 | **159.6** (`3.02×`) | **−17.3%** | 214.0 → **680.5** |
| F16 64×64 `evaluate_dataset` | 214.6 | 507.7 | 211.5 | **180.1** (`2.82×`) | **−16.1%** | 210.3 → **660.0** |
| F32 256×256 latent `evaluate_dataset` | 445.8 | 805.2 | 383.0 | **355.0** (`2.27×`) | **−20.4%** | 145.0 → **351.7** |
| F16 256×256 latent `evaluate_dataset` | 450.7 | 872.6 | 385.5 | **352.6** (`2.47×`) | **−21.8%** | 133.4 → **376.4** |

### DeltaNet + Split-MeanFlow + UniPC-2 A/B (Tesla T4 Vulkan)

Measured with `cargo bench --profile dev -p folo-world --bench deltanet_ab` on **NVIDIA Tesla T4**
(Vulkan, `shader_f16 = true`):

- **Synthetic `arena` 32×32 (`folo-world-n`, 20 epochs / 920 steps, `bptt_steps = 2`, `amp = true`, `memory_channels = 32`):**
  Baseline (`ConvGru` + standard flow, 229.05 s) vs Upgraded (`DeltaNet` + Split-MeanFlow `w = 0.25`, 222.02 s),
  all configurations replaying 100% (`34/34`) under `ForwardPlans::run_many`:

  | Config | 1-step PSNR | 4-step PSNR | 8-step PSNR | ms/step | Hz |
  |---|---:|---:|---:|---:|---:|
  | Baseline + Euler 1-NFE | 28.71 dB | 20.26 dB | 16.74 dB | 10.22 | 97.8 |
  | Upgraded + UniPc2 1-NFE | 28.39 dB | 19.94 dB | 16.55 dB | 10.35 | 96.7 |
  | Baseline + Euler 2-NFE | 28.75 dB | 19.96 dB | 16.77 dB | 19.28 | 51.9 |
  | Baseline + UniPc2 2-NFE | 28.70 dB | 19.72 dB | 16.49 dB | **19.11** | **52.3** |
  | Upgraded + UniPc2 2-NFE | 28.70 dB | 19.78 dB | 15.79 dB | **19.53** | **51.2** |
  | Baseline + Midpoint 2-step (4-NFE) | 28.54 dB | 19.28 dB | 15.84 dB | 37.96 | 26.3 |
  | Baseline + Euler 4-NFE | 28.70 dB | 19.66 dB | 16.09 dB | 38.56 | 25.9 |
  | Upgraded + UniPc2 4-NFE | 28.28 dB | 17.83 dB | 14.91 dB | 37.82 | 26.4 |

  `UniPc2` at 2 steps runs **1.94×–1.99× faster** than 2-step `Midpoint` while improving 1-step (`+0.16 dB`)
  and 4-step (`+0.44` to `+0.50 dB`) PSNR, and `DeltaNet` adds only `+0.13 ms/step` over `ConvGru` at 1-NFE.
- **4-Cue spatial associative recall (`folo-world-tiny`, 16×16, `gap = 8 >> context_len = 2`, `bptt_steps = 10`, 120 epochs):**

  | Variant | Wall time | Final loss | Recall PSNR | Cue accuracy |
  |---|---:|---:|---:|---:|
  | Stateless (`mem = 0`) | 90.43 s | 0.01027 | 15.89 dB | 1/4 |
  | `ConvGru` (`mem = 16`) | 67.51 s | 0.00086 | 17.12 dB | 3/4 |
  | **`DeltaNet` (`mem = 16`)** | **68.53 s** | 0.00531 | **32.22 dB** (`+15.10 dB` vs `ConvGru`) | **4/4** |

### Fused WGSL `adagn_act` & `qk_rmsnorm_rope2d` End-to-End Rollout (Tesla T4 Vulkan)

Measured with `cargo bench -p folo-world --bench fused_world_e2e` on an idle **NVIDIA Tesla T4** (Vulkan,
`shader_f16 = true`, `max_storage_buffers = 524288`, release `bench` profile, 5 alternated paired rounds,
median ms/step, 4 warmup steps, perturbed non-zero modulation/output weights):

**1. `DiTWorldModel` (`folo-dit-n`, `diff_attn = true`, 1-step Euler) — Unfused `RmsNorm + RoPE2d` vs Fused `folo_gpu::qk_rmsnorm_rope2d` (`-12` dispatches/step):**

| Workload & mode | Precision | Unfused (ms / Hz) | Fused (ms / Hz) | Speedup | Dispatches | Max err |
|---|---|---:|---:|---:|---:|---:|
| `64×64` `p=4` eager | F32 | 4.403 / 227.1 | **4.206 / 237.7** | **1.05×** | 313 → 301 | 2.38e-6 |
| `64×64` `p=4` eager | F16 | 4.507 / 221.9 | **4.242 / 235.7** | **1.06×** | 379 → 367 | 3.91e-3 |
| `64×64` `p=4` `ForwardPlans` | F32 | 4.253 / 235.1 | **4.011 / 249.3** | **1.06×** | 313 → 301 | 2.38e-6 |
| `64×64` `p=4` `ForwardPlans` | F16 | 4.316 / 231.7 | **4.039 / 247.6** | **1.07×** | 379 → 367 | 3.91e-3 |
| `192×192` `p=8` eager | F32 | 8.751 / 114.3 | **8.205 / 121.9** | **1.07×** | 314 → 302 | 3.34e-6 |
| `192×192` `p=8` eager | F16 | 8.581 / 116.5 | **8.035 / 124.5** | **1.07×** | 380 → 368 | 7.81e-3 |
| `192×192` `p=8` `ForwardPlans` | F32 | 8.651 / 115.6 | **8.055 / 124.1** | **1.07×** | 314 → 302 | 3.34e-6 |
| `192×192` `p=8` `ForwardPlans` | F16 | 8.367 / 119.5 | **7.813 / 128.0** | **1.07×** | 380 → 368 | 7.81e-3 |

**2. `FlowWorldModel` (`folo-world-n`, 1-step Euler) — Hardware-Aware `folo_gpu::group_norm_film_act` (`adagn_act`):**

| Workload & mode | Precision | Baseline (ms / Hz) | Fused `adagn_act` (ms / Hz) | Ratio | Dispatches | Max err |
|---|---|---:|---:|---:|---:|---:|
| `64×64` `ForwardPlans` (`B=1`) | F32 | 3.296 / 303.4 | 3.311 / 302.1 | 1.00× | 169 → 169 | 5.72e-6 |
| `64×64` `ForwardPlans` (`B=1`) | F16 | 3.094 / 323.2 | 3.094 / 323.2 | 1.00× | 175 → 175 | 7.81e-3 |
| `192×192` `ForwardPlans` (`B=1`) | F32 | 16.435 / 60.8 | **16.345 / 61.2** | **1.01×** | 177 → 177 | 0.00e0 |
| `192×192` `ForwardPlans` (`B=1`) | F16 | 14.523 / 68.9 | **14.393 / 69.5** | **1.01×** | 183 → 183 | 0.00e0 |
| `320×96` `ForwardPlans` (`B=1`) | F32 | 13.894 / 72.0 | 13.919 / 71.8 | 1.00× | 177 → 177 | 0.00e0 |
| `320×96` `ForwardPlans` (`B=1`) | F16 | 12.269 / 81.5 | **12.256 / 81.6** | **1.01×** | 183 → 183 | 0.00e0 |
| `64×64` `BatchedRollout` (`B=16`) | F32 | 32.403 ms (494 br/s) | **32.001 ms (500 br/s)** | **1.01×** | 153 → 152 | 1.50e-5 |
| `64×64` `BatchedRollout` (`B=16`) | F16 | 29.212 ms (548 br/s) | **28.925 ms (553 br/s)** | **1.01×** | 159 → 158 | 1.07e-2 |

*Notes:* On desktop Vulkan (`max_storage_buffers = 524288`, hardware subgroups enabled), `FlowWorldModel`
already used fused `gn_film_fwd` (with multi-workgroup 2-pass spatial split on large `M > 4096` L0/L1 layers),
so routing `adagn_act` on register-cached layers (`units <= 1024`) and high-occupancy batches (`B * G >= 64`)
eliminates `STATS` buffer allocations/writes with zero single-stream regression and `+1%` batched MPC speedup,
while 6-buffer / non-subgroup WebGPU adapters route 100% of layers through `adagn_act` (`6 → 1` dispatches vs
unfused fallback). Similarly, standard `DiTWorldModel` keeps 1-dispatch packed `qkv_qk_norm_rope2d` on
`>= 10`-buffer GPUs (`3.091 ms / 323.5 Hz` F16 at `64×64`, `5.285 ms / 189.2 Hz` F16 at `192×192`) and routes
through 7-buffer `folo_gpu::qk_rmsnorm_rope2d` on 7–9 buffer WebGPU adapters.

## CPU CI convergence & memory recall gates

- `crates/folo-world/tests/convergence.rs` trains `folo-world-tiny` deterministically from scratch on
  synthetic 32×32 `arena` episodes in **~5 s** on CPU and evaluates it via
  `folo_bench::world::evaluate_world_entry("arena", ...)`:
  - `x1`-space + Charbonnier L1 + spatial-gradient flow loss drops by ~35% (`0.0415 -> 0.0270`),
  - 2-step rollout PSNR reaches `19.42 dB` vs copy-last `18.64 dB` (`copy_last_delta_psnr = +0.78 dB > 0`),
  - Counterfactual action sensitivity reaches `acs_accuracy = 0.75` (`>= 0.5`) with `acs_divergence = 0.0046 > 0`.
- `crates/folo-world/tests/memory/` (`delayed_cue_memory_recall_beats_stateless_and_passes_pure_memory_control`) trains
  `folo-world-tiny` on a 10-frame delayed-cue task (`f0` = RED/BLUE cue, `f1..f6` = 6 identical neutral gray
  frames exceeding `context_len = 2`, `f7` = cue reveal) with truncated BPTT (`bptt_steps = 9`) on CPU:
  - Stateless (`memory_channels = 0`) hits the information-theoretic floor (`loss = 0.0457`, frame-7 MSE `0.1029`,
    PSNR `9.88 dB`, `R-B` channel gap `+1.0 / +1.5`),
  - Recurrent (`memory_channels = 16`) recalls the cue across all 6 neutral frames (`loss = 0.0046`, frame-7
    MSE `0.0080`, PSNR `20.96 dB` = **+11.08 dB**, `R-B` channel gap `+191.4 / -168.7`).
  - Training stops at the first step whose model passes both the rollout and the pure-memory check, and the test fails
    if none does within 250 epochs. A fixed length does not work: until the memory is used, the model predicts the
    mean of both cues, and 1 ULP of noise in the gradients moves the way out by dozens of epochs (58 to 116 were
    measured). `tests/deltanet_meanflow_unipc/` holds `DeltaMemoryCell` to the same gate.

## Further reading

- Guo and Liu, [Reflex](https://arxiv.org/abs/2607.14695) (2026), examine timestep invariance in flow
  policies. In FOLO the first convolution already sees the evolving frame, which limits stem reuse to a CFG pair.
- Gupta and Pow, [Cache or Denoise Less?](https://arxiv.org/abs/2611.19709) (2026), test how schedule and
  noise affect cross-cycle reuse. FOLO keeps the solver and its noise fixed and drops all cached values at the
  end of each solve.
- [crates/folo-world/README.md](../crates/folo-world/README.md): file-by-file module map.
- [examples/world-arena/README.md](https://github.com/himent12/folo-examples/blob/main/world-arena/README.md): runnable synth → train → rollout → eval walkthrough.
- [FORMAT.md](FORMAT.md): `.folo` `TaskKind::World` container spec.
- [ARCHITECTURE.md](ARCHITECTURE.md): crate graph and dependency rules.
