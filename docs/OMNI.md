# FOLO-Omni: Unified Vision + World Models (`folo-omni`)

**FOLO-Omni** (`crates/folo-omni/`) unifies real-time object detection and action-conditioned Rectified Flow world
modeling inside a single, pure-**GroupNorm** Rust and WGSL engine (`FoloOmniModel` & `LatentOmniModel`, using SiLU in
perception and GELU in the AdaGN dynamics residual blocks).
Instead of running a separate vision detector and world simulator with duplicate backbones and pixel-level handoffs,
FOLO-Omni shares one perception pyramid across both tasks and couples them through two learned, zero-initialised
bridges:

- **Vision → World (`ObjectPriorInjector`):** injects multi-scale object features, class saliency maps, temporal
  feature motion, and global scene descriptors into the world dynamics bottleneck and AdaGN conditioning — raising
  rollout fidelity and object persistence while preserving exact step-0 Rectified Flow identities.
- **World → Vision (`FuturePyramidAdapter` + `PredictiveFusionGate`):** projects imagined future physics from the
  dynamics bottleneck straight into a 3-scale `FuturePyramid` (`{f3, f4, f5}`) that drives both **zero-pixel-re-encode
  anticipatory box decoding** (measured across `h = 1..16` steps ahead) and **streaming temporal occlusion/stress
  recovery**, while feeding an **Object-Aware GPU MPC Planner** (`OmniPlanner`) that scores imagined detections directly
  from `FuturePyramid` without decoding future pixels for the box head.

All inference, rollout, temporal detection, batched counterfactual evaluation, Object-Aware MPC planning, and byte-level
`.folo` container loading compile cleanly to `wasm32-unknown-unknown`. In the browser
([WASM.md](WASM.md#foloomni-unified-vision--world-models)), single-frame detection, autoregressive rollout, and
streaming `detectNext` run on **WebGPU** (async readback) or **WASM SIMD128 CPU**, while `planAndStep` (and native
synchronous batched detection decoding / `TemporalDetectEngine::anticipate`) currently require `{ backend: "cpu" }` on
`wasm32` (both CPU and native GPU support the full planner and batched stack).

## Architecture (`FoloOmniModel` & `LatentOmniModel`)

```mermaid
flowchart LR
    Frame["Input Frame / Context ([-1, 1] RGB or WorldVae Latent)"] --> Enc["OmniPerceptionEncoder (s0..p5 + SPPF + 2D-RoPE)"]
    Enc --> Neck["OmniNeck (PAN-FPN + SPD-P2 -> P3)"]
    Neck --> Gate["PredictiveFusionGate (Zero-init Gated Residual)"]
    Gate --> Head["OmniDetectHead (HeadOutputV2, iou_head, PeakSuppress O2O)"]

    Neck --> Ctx["OmniPerceptionContext (n3..n5, s3..s5, delta_n3, scene_vec)"]
    Neck -->|"Raw-Neck Saliency (cls_maps)"| Ctx
    Ctx --> Prior["ObjectPriorInjector (Vision -> World, Zero-init)"]

    Noisy["x_t, Context Ring, Action, t, tau"] --> Dyn["OmniDynamicsCore (4-level AdaGN + 2D-RoPE UNet + SpatialMemoryCell)"]
    Prior --> Dyn
    Dyn --> Vel["x1-Residual Velocity + Next Frame"]
    Dyn --> Rew["OmniRewardDoneHead (Object-Grounded Symlog Reward & Done)"]
    Dyn --> FPA["FuturePyramidAdapter (d3 + cond -> FuturePyramid f3, f4, f5)"]

    FPA -->|"Anticipatory Future Boxes (Zero Pixel Re-encode)"| Head
    FPA -->|"Causal t=0, z0=0 Physics Prior"| Gate

    Vel --> Rollout["OmniRolloutEngine (ForwardPlans + prev_n3 Cache)"]
    Gate --> Temporal["TemporalDetectEngine (Streaming Fusion + O(1) Fork Anticipate)"]
    Dyn --> Batched["BatchedOmniRolloutEngine (B-Branch Parallel GPU Rollouts)"]
    Batched --> Planner["OmniPlanner (Exhaustive / Beam / CEM / MPPI)"]
    FPA --> Planner
    Rew --> Planner
```

### Key building blocks

- **Pure GroupNorm + SiLU perception (`OmniPerceptionEncoder` + `OmniNeck`):** eliminates BatchNorm train/eval drift
  at `B = 1` streaming and autoregressive rollout batch sizes. `OmniPerceptionEncoder` extracts a 6-level pyramid
  `s0..p5` (strides `1, 2, 4, 8, 16, 32`) with lightweight `OmniSppf` and 2-D RoPE QK-RMSNorm global self-attention
  (`p5_attn`) at `p5`, plus a pooled `scene_vec = cat[GAP(p5), GMP(p5)]`. `OmniNeck` fuses `(s2, p3, p4, p5)` via a
  PAN-FPN neck with lossless `space_to_depth_2x2` (`SPD-P2 -> P3`) injection for small-object fidelity, plus an opt-in
  stride-4 top-down branch (`p2_head = true`, default `false`: `out2_proj` using fused algebraic `conv_gn_silu_up_split`
  over `(n3, s2)` → `out2_res` emitting `n2` at `[B, c2, H/4, W/4]` while leaving dynamics/JEPA/priors at `H/8`).
- **Anchor-free decoupled head (`OmniDetectHead`):** operates over `{n3, n4, n5}` (or `{n2, n3, n4, n5}` with strides
  `[4*ds, 8*ds, 16*ds, 32*ds]` when `p2_head = true` and `n2` is present) and emits exact
  `folo_vision::model::v2::HeadOutputV2` compatible with FOLO's decoding, NMS, IoU score fusion, and detection losses
  ([VISION.md](VISION.md)). Includes an optional geometric localization-quality branch (`iou_head`, default `true`), an
  optional NMS-free one-to-one classification branch (`o2o_head` with `PeakSuppress`, default `false`), a localized
  geometric DFL box bias prior (`bias[bin] = -bin`) in `reset_priors()` so initial predicted boxes match each stride's
  native scale (preventing small-object collapse on 4 px sprites), and zero-redundant `forward_with_cls_maps` /
  `forward_cls_maps_only` entry points. When `p2_head = true`, `FuturePyramid` decoding (`n2: None`) continues running
  3-level P3–P5 detection cleanly alongside 4-level P2–P5 current-frame detection (`cls_maps` remains `[p3, p4, p5]`,
  and `--transfer-from` loads all existing 3-level `p3..p5` weights).
- **Vision → World bridge (`OmniPerceptionContext` + `ObjectPriorInjector`):** `OmniPerceptionContext` bundles
  `{n3, n4, n5}`, class saliency maps `{s3, s4, s5} = sigmoid(cls_logits)`, temporal P3 feature motion
  `delta_n3 = n3_last - n3_prev` (zeros when `context_len == 1`), and `scene_vec` — extracted **once** per environment
  step outside the ODE substep loop. `ObjectPriorInjector` feeds `cat[n3, s3, delta_n3]` into the `H/8` dynamics
  bottleneck (`spatial_proj`) and `cat[GAP(n4), GAP(s4), GAP(n5), GAP(s5), scene_vec]` into the AdaGN conditioning
  vector (`cond_fc2`). Both output projections are **zero-initialised** so initial trajectories preserve
  `x1_hat == (1 - tau) * c_last` identically.
- **4-level Rectified Flow dynamics (`OmniDynamicsCore` + `SpatialMemoryCell` + `OmniRewardDoneHead`):** reuses
  `folo-world`'s `CondEmbed`, `AdaGnResBlock`, `BottleneckAttnBlock` (2-D RoPE + QK-RMSNorm) — or opt-in
  `DiffBottleneckAttnBlock` (`OmniModelConfig::diff_attn = true`, default `false` and omitted on serde, backed by
  `folo_nn::DiffMultiHeadAttention` with per-subspace 2-D RoPE + QK-RMSNorm and per-head `subln`) — and opt-in ConvGRU
  `SpatialMemoryCell` (`memory_channels > 0`) on the `H/8` bottleneck grid ([WORLD.md](WORLD.md)). When
  `predict_reward_done = true`, `OmniRewardDoneHead` concatenates multi-scale `mid.res1` (`GAP + GMP`), full-resolution
  decoder `out_feat` (`GAP + GMP`), `cond`, and (when `object_prior = true`) object-grounded
  `[GAP(s3), GMP(s3), GAP(|delta_n3|)]` features to predict contiguous `reward_symlog [B, 1]` and `done_logits [B, 2]`.
- **World → Vision bridge (`FuturePyramidAdapter` + `PredictiveFusionGate`):** `FuturePyramidAdapter` modulates the
  dynamics bottleneck `d3` with `cond` via `GroupNorm -> FiLM -> SiLU` and projects it into a 3-scale
  `FuturePyramid { f3, f4, f5 }` matching `{n3, n4, n5}` shapes exactly. `FuturePyramid` feeds:
  1. `decode_future_head()` directly into `OmniDetectHead` for anticipatory detections at `t + 1..H` with zero pixel
     decoding or encoder re-execution, and
  2. `PredictiveFusionGate`, which blends the causal prior into current neck features via
     `gate = sigmoid(Conv1x1(cat[n_l, f_l, |n_l - f_l|]))` and `fused = n_l + gamma_l * gate * (f_l - n_l)`. Each
     per-channel `gamma_l` is zero-initialised (so step-0 `fused == n_l` bit-identically), placed in the no-decay
     parameter group, and projected onto `[0, 1]` during training to enforce stable convex blending.
- **Looped Bidirectional Equilibrium Bridge (`bridge_loops` + opt-in `bridge_step_mod`):** setting opt-in
  `OmniModelConfig::bridge_loops > 1` (`1..=MAX_BRIDGE_LOOPS`, default `1` = bit-exact legacy behavior and omitted on
  serde, requiring `object_prior` and `predictive_fusion`, adding **zero** extra parameters) iterates Krasnoselskii-Mann
  damped fixed-point relaxation `n^{(k+1)} = n^{(k)} + omega_k * (gate_fuse(n^{(k)}, f^{(k)}) - n^{(k)})` with
  `omega_k = 1 / (k + 1)` across `ObjectPriorInjector -> causal dynamics bottleneck -> FuturePyramidAdapter -> PredictiveFusionGate`
  (`FoloOmniModel::refine_bridge_equilibrium`, `refine_bridge_equilibrium_with_loops`, `forward_vision_equilibrium`).
  Optionally enabling `OmniModelConfig::bridge_step_mod = true` (default `false`, omitted on serde, requires
  `bridge_loops > 1`) attaches [`BridgeStepModulator`](../crates/folo-omni/src/model/bridge_mod.rs) (three zero-init
  `folo_nn::LoopedStepModulator` layers across `{n3, n4, n5}`) to apply learned per-step FiLM modulation across loop
  iterations while preserving exact step-0 bit identity at initialization.
- **WebGPU-portable fused WGSL inference (`adagn_act` & `qk_rmsnorm_rope2d`):** during GPU inference (`!is_grad_enabled()`,
  non-differentiable tensors), `FoloOmniModel` dispatches single-kernel `folo_gpu::group_norm_film_act` (`adagn_act`, 6
  storage buffers, zero stats-buffer allocation, zero-copy strided `[B, 2*C]` FiLM views) across GroupNorm + FiLM +
  SiLU/GELU blocks (register-cached `units <= 1024` on subgroup-capable native GPUs, keeping wide-SM 2-pass spatial split
  above `1024` when the adapter exposes subgroups and enough storage slots, and all spatial sizes on non-subgroup or
  constrained 6/7-buffer WebGPU adapters) and `folo_gpu::qk_rmsnorm_rope2d` (7 storage buffers,
  zero `rstd` allocation) on Q/K in `DiffBottleneckAttnBlock` on all GPUs and in standard `MultiHeadAttention` on
  7–9-buffer WebGPU adapters. Composes bit-identically with `ForwardPlans` replay and two-lane `OdePairMode::Antithetic`;
  set `FOLO_NO_FUSED_OMNI_OPS=1` (or `set_fused_omni_ops_enabled(false)`) for paired A/B testing on the same binary.
- **Drop-in `WorldModel` compatibility & activation checkpointing:** `FoloOmniModel` implements both `folo_nn::Module`
  and `folo_world::WorldModel`, working directly with `folo-world` evaluators and rollout infrastructure. Setting
  `OmniModelConfig::grad_checkpoint = true` wraps encoder and dynamics residual/attention blocks in
  `folo_nn::checkpoint_module` during training.

### Coarse projections for 2× decoder stages

The three dynamics decoder upsampling stages and the two `pixel_perception` future-pyramid refinements
share a native F32 CPU inference path for nearest-neighbor expansion followed by a padded 3×3 convolution.
The shared [nearest-neighbor decoder](CORE.md#nearest-neighbor-decoder-products) caches the filter transform and uses two
ways to evaluate the same layer. For grids with pairs of sites in both dimensions the paired
route computes 25 channel dot products for a 2×2 coarse tile. Where that route does not fit,
the original nine-projection formula remains available.

At each coarse site `(r,s)`, a single pointwise layer computes all nine channel projections
`Q[o,i,j,r,s] = sum_c W[o,c,i,j] X[c,r,s]`. Each projection contributes to the 2×2 output box starting
at `(2r+1-i, 2s+1-j)`, clipped to the fine grid. Adjacent phases share a boundary sum. Bias enters once
per output, before any normalization or activation.

Both formulas preserve the 3×3 weights and checkpoint keys. They change accumulation order.
Grids below 64 coarse sites, failed memory or numerical checks, gradient recording, reduced
precision, WebAssembly and GPU retain the regular convolution.

For background, see [Colbert et al. on equivalent upsampling operators](https://arxiv.org/abs/2107.07647),
[Hayami et al. on cascaded 2× video decoding](https://arxiv.org/abs/2609.23555) and
[Andersen on measuring arithmetic savings against memory traffic](https://arxiv.org/abs/2612.03052).
The nine projections and shared boundary sums here follow directly from Omni's nearest-neighbor geometry.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-omni --bench future_pyramid` to compare the complete Nano
d4 pixel-perception adapter with explicit resize and convolution. The benchmark uses the same seeded
weights and synthetic features for both paths, alternates their order and reports medians over 21 pairs
after three warm-up pairs. This earlier table covers the original nine-projection implementation.
It reports medians of five such runs on a shared i7-14700KF, with
speedup computed from the two reported times.

| Pixel size | Batch | Explicit (ms) | Coarse (ms) | Speedup | Max absolute feature error | Relative L2 error |
|---|---:|---:|---:|---:|---:|---:|
| 256×256 | 1 | 1.033 | 0.839 | 1.23× | 3.82e-6 | 5.17e-7 |
| 512×288 | 1 | 1.674 | 1.299 | 1.29× | 3.58e-6 | 5.25e-7 |
| 640×384 | 1 | 2.667 | 1.811 | 1.47× | 3.10e-6 | 5.12e-7 |
| 512×288 | 4 | 6.019 | 3.154 | 1.91× | 3.58e-6 | 5.19e-7 |

Errors cover all three output levels together. Speed depends on grid size, worker count and machine load.
These timings isolate the adapter. They do not measure training throughput, full rollouts, detection
accuracy or the accumulation of rounding error over a long trajectory.

### CPU inference in the flow loop

Each velocity evaluation in Nano passes through ten adaptive GroupNorm residual blocks. The feature maps
change with every evaluation, while the convolution filters stay fixed. For native F32 CPU inference,
the blocks use the core inference convolution for 3×3 layers on grids with at least 1,024 sites and
both sides at least 24. Input width must be 32–1,024 channels and output width 64–1,024 channels.
This conservative range selects the F(4×4) path, which checks the transformed weights and
recomputes overflowed tiles directly. Narrow grids keep direct convolution. The core can
reuse Winograd filter transforms across evaluations and
frames at the cost of extra memory for cached filters. Each residual sum writes into the fresh
convolution output so the original skip stays intact.

The [normalization kernel](CORE.md#conditioned-normalization-on-cpu) also handles the blocks
and the final decoder normalization. On eligible grids it gathers the input directly into the
output buffer and applies the channel affine transform, optional FiLM pair and GELU in place.
For standardized input `z`, the order before GELU is
`((z * gamma[c] + beta[c]) * (1 + scale[n,c])) + shift[n,c]`. The first normalization in each block
uses just the inner affine transform. The same [residual block](WORLD.md#cpu-flow-blocks) now
serves both World and Omni. Spent encoder pyramid taps, decoder skips, and per-block residual
intermediates are released immediately after their last consumer so the CPU buffer pool and GPU
`ForwardPlans` recycle buffers throughout perception and dynamics inference.
Winograd changes the summation order, so small differences can accumulate across frames.
GPU, wasm, reduced precision and gradient recording retain the original graph.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-omni --bench forecast` for an untrained 320×96 Nano
with initialization seed 2316 and a three-frame context. Set `OMNI_WEIGHTS` to use a trained
pixel-space checkpoint. The benchmark runs F32 arithmetic after loading, including when the file
stores F16 weights. Optionally set `OMNI_RGB` to a file
containing exactly `context_len` consecutive packed RGB24 frames at model resolution, oldest first.
Without a file the benchmark generates seeded inputs. Change `OMNI_HORIZON` to vary the number of
predicted frames (default 3). It starts each forecast from the same
state, with Gaussian noise seeded at 42, zero actions, and one or four Euler evaluations per frame.
The timed region includes perception, flow integration, the future feature pyramid, any reward and
done outputs, and the rolling state update. It excludes loading, reset, validation and box decoding.

To time a revision predating the benchmark, copy only `crates/folo-omni/benches/forecast.rs` to that
checkout and append a `[[bench]]` table with `name = "forecast"` and `harness = false` to the crate's
`Cargo.toml`. Use the same build profile, worker count, benchmark source and inputs on both revisions.
For cross-revision comparisons, set `OMNI_DUMP_DIR` to a fresh empty directory for each checkpoint and
revision. The warm-up writes `euler-1.f32` and `euler-4.f32` as little-endian floats. Each frame contributes
the clamped RGB tensor, raw output, F3/F4/F5 and any reward and done logits in that order, followed
after all frames by any final recurrent memory. The benchmark checks finite values and repeatable
fingerprints within each run. Keep these outputs local when the inputs are private.

These earlier CPU measurements used three trained Nano checkpoints and consecutive frames from the
same local video resized to each checkpoint's resolution. On a shared i7-14700KF with eight Rayon
workers, the run order was baseline, optimized, optimized, baseline. Both release binaries used the
same timing loop. The baseline was `aead1dfb3`, including the coarse decoder projection above.
Each process warmed up once per solver setting and timed three rollouts. Times are the median of
six rollout averages in milliseconds per forecast frame.

| Resolution | Context | Euler steps | Baseline (ms) | Optimized (ms) | Speedup | Max absolute RGB error | Future relative L2 error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 320×96 | 3 | 1 | 98.8 | 72.7 | 1.36× | 1.73e-6 | 1.53e-6 |
| 320×96 | 3 | 4 | 356.0 | 249.8 | 1.43× | 1.67e-6 | 9.59e-7 |
| 192×192 | 4 | 1 | 143.9 | 104.6 | 1.38× | 0 | 3.87e-6 |
| 192×192 | 4 | 4 | 495.4 | 388.5 | 1.28× | 0 | 3.42e-6 |
| 640×192 | 3 | 1 | 619.1 | 462.3 | 1.34× | 1.19e-6 | 1.03e-6 |
| 640×192 | 3 | 4 | 2428.2 | 1971.4 | 1.23× | 2.62e-6 | 9.58e-7 |

RGB errors cover all three frames in `[-1,1]`. Future errors combine all three levels across the rollout.
Only the 192×192 checkpoint emitted reward and done outputs. Their maximum absolute error was below
9e-7. Shared-machine load varied, with baseline 320×96 four-step samples ranging from 331 to 465 ms.
The source video and checkpoints are local. The seeded fixture exercises the same benchmark independently.

With the three trained models, a separate 24-frame comparison used seeded starting contexts,
six workers and the same two Euler settings. The maximum absolute RGB differences over all frames
were 7.06e-4 at 320×96, zero at 192×192 and 7.36e-4 at 640×192. This is up to 0.094 of an
8-bit intensity step before quantization. These measurements quantify drift from the direct path.
They do not measure accuracy against future video, establish a bound for other trajectories or measure GPU speed.

#### Shared normalization and residual blocks

This comparison starts from `f530919c6`, with the cached filters already present. It tests the
[shared World implementation](WORLD.md#cpu-flow-blocks) on the same trained checkpoints.
Court and Widefit start with local video frames. Motionfit starts with the seeded benchmark
RGB context. Use the forecast command above with default horizon 3. Each entry is the median of
18 full rollout averages over six process pairs in alternating order on eight performance cores
of the i7-14700KF. Values are milliseconds per frame. Compare only within this table.

| Model | Resolution | Euler steps | Previous | Shared blocks | Speedup | Faster pairs |
|---|---|---:|---:|---:|---:|---:|
| court | 320×96 | 1 | 53.12 | 51.81 | 1.03× | 3/6 |
| court | 320×96 | 4 | 169.83 | 169.94 | 1.00× | 2/6 |
| motionfit | 192×192 | 1 | 62.17 | 62.93 | 0.99× | 3/6 |
| motionfit | 192×192 | 4 | 201.03 | 201.83 | 1.00× | 1/6 |
| widefit | 640×192 | 1 | 196.62 | 196.58 | 1.00× | 4/6 |
| widefit | 640×192 | 4 | 887.73 | 760.39 | 1.17× | 6/6 |

Widefit at four steps was faster in all six process pairs. The other five median
changes were within 2.5% in either direction. Motionfit at four steps was slightly
slower in five of six pairs. An earlier implementation at `414d29734` allocated a
separate residual sum on small grids. Court at one step slowed from 45.70 to 51.47 ms
in that series. The in-place version above split those pairs evenly. System load varied
between series, so these runs cannot isolate the effect of that allocation.

All fingerprints matched across revisions. Comparing the first paired dumps element by element
also gave identical F32 bits for the three RGB frames, raw endpoints, future feature maps and
any reward and termination outputs on these six workloads. Both versions used the same guarded
Winograd path on these grids. This check concerns numerical consistency on short rollouts.

#### Shared decoder projections

Against `b32fe5441` the main change is replacing nine independent projections per coarse site
with 25 per group of four where the grid permits. Both versions already have the shared
residual blocks. The trained comparison follows the six-pair forecast protocol above.
Times are milliseconds per frame. Most of each rollout runs outside the decoder.

| Model | Euler steps | Previous | Shared decoder | Speedup | Faster pairs | Peak frame error | Relative feature L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| court | 1 | 40.86 | 40.32 | 1.01× | 4/6 | 1.56e-6 | 4.42e-7 |
| court | 4 | 124.39 | 122.42 | 1.02× | 5/6 | 3.34e-6 | 5.23e-7 |
| motionfit | 1 | 49.30 | 48.73 | 1.01× | 4/6 | 0 | 0 |
| motionfit | 4 | 151.64 | 149.56 | 1.01× | 6/6 | 0 | 0 |
| widefit | 1 | 155.41 | 143.02 | 1.09× | 6/6 | 1.79e-6 | 8.01e-7 |
| widefit | 4 | 613.43 | 484.25 | 1.27× | 6/6 | 4.83e-6 | 9.68e-7 |

Peak frame error is the maximum absolute difference in `[-1,1]` over the first paired
three-frame dumps. Feature error compares the concatenated future pyramid outputs.
The largest change to a raw solver endpoint was 4.83e-6. The auxiliary outputs
changed by at most 6.85e-7.

At 640×192 the last decoder stage has 64 output channels on a 96×320 coarse
grid. Nine full projection planes would take 67.5 MiB, exceeding the previous
64 MiB cap. The shared implementation uses strips at that size.
Widefit was faster in all six pairs at both step counts.
Court and Motionfit changed by less than 2% in these runs. Earlier measurements
with a single-roundoff screen gave a 2.5% slowdown on Motionfit. Both sets
of measurements suggest a small effect in either direction on these two models.

A second comparison reused each starting context for 24 autoregressive frames.
Peak absolute RGB differences across both Euler settings were 3.07e-4 on Court,
zero on Motionfit and 2.05e-4 on Widefit. These comparisons use the previous
implementation as reference. They do not measure accuracy against future video.

The standalone `future_pyramid` benchmark compares Nano d4 adapter outputs with an
explicit upsample followed by convolution. To isolate the effect of sharing, compare
the optimized column from each revision. Times below are milliseconds per full adapter,
using the median of six process medians of 21 alternating pairs on the same machine.
A third build kept the same arithmetic and rounding checks while processing images one
at a time. The six process groups span all six launch orders of the three builds.

| Batch and image | Previous, 8 | Shared, 8 | Speedup | Previous, 1 | Shared, 1 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| B=1 256×256 | 0.531 | 0.472 | 1.13× | 1.151 | 1.073 | 1.07× |
| B=1 512×288 | 0.839 | 0.659 | 1.27× | 2.325 | 2.019 | 1.15× |
| B=1 640×384 | 1.087 | 0.957 | 1.14× | 3.773 | 3.542 | 1.07× |
| B=4 512×288 | 2.018 | 1.752 | 1.15× | 9.698 | 8.258 | 1.17× |

At batch four and eight workers the serial image loop took 2.287 ms per batch,
compared with 1.752 ms when samples shared the scratch budget. The single-image
forecast and operator timings above were taken before this scheduling change.
They use the same per-image code.

Peak absolute and relative L2 errors against explicit convolution were approximately
3.815e-6 and 5.519e-7 respectively across the three builds and both worker counts.
These tests check numerical stability on the inputs shown. Longer forecasts
or other weights can amplify rounding differences.

On eight workers the three batch-one cases improved. At batch four the median was
2.2% slower and only one of four process pairs improved. At one worker all four
medians improved.

### Pixel-space (`FoloOmniModel`) vs latent-space (`LatentOmniModel`)

| property | pixel-space `FoloOmniModel` | latent-space `LatentOmniModel` (`WorldVae`) |
|---|---|---|
| `latent_space` | `false` (default) | `true` (`OmniModelConfig::with_latent(c_z, ds)`) |
| `SpatialCodec` | `PixelIdentityCodec` (`[-1, 1]` RGB) | owned `folo_world::WorldVae` (e.g. `d4` or `d8`) |
| operating channels `C_z` | `3` | `WorldVae::config().latent_channels` (e.g. `4` or `8`) |
| resolution constraints | `W, H >= 32`, divisible by `32` | `W, H` divisible by `ds`; `W/ds, H/ds >= 32` and divisible by `32` (e.g. `256×256` with `d8` → `32×32` latent); with `pixel_perception = true` (`d4` only), this relaxes to `W, H >= 32` and divisible by `32` (latent `W/4, H/4 >= 8` and divisible by `8`) |
| detection strides (pixels) | `[8, 16, 32]` (`[4, 8, 16, 32]` with `p2_head`) | `[8 * ds, 16 * ds, 32 * ds]` (`[4 * ds, 8 * ds, 16 * ds, 32 * ds]` with `p2_head`); native `[8, 16, 32]` (`[4, 8, 16, 32]` with `p2_head`) when `pixel_perception = true` (`d4`) |
| single-frame `detect_image` | `FoloOmniModel::detect_image` (cached via `vision_plans`) | `LatentOmniModel::detect_image` (encodes via `WorldVae` then runs `forward_vision`) |
| high-res tiled `detect_image_tiled` | `OmniModel::detect_image_tiled` / `folo_omni::detect_image_tiled` (SAHI overlapping tiles + optional full frame) | `OmniModel::detect_image_tiled` / `folo_omni::detect_image_tiled` (batches `WorldVae::encode` + `forward_vision`) |
| motion-guided adaptive crops `AdaptiveCropRunner` | `folo_omni::AdaptiveCropProposer` + `AdaptiveCropRunner` + `merge_full_and_crop_detections` (`<= K` crops/frame, full-frame protection) | `folo_omni::AdaptiveCropRunner` (uniform `OmniModel` dispatch over pixel or latent crop models, optional class remapping) |
| multi-scale & flip TTA `detect_image_tta` | `folo_omni::detect_image_tta` (centered zoom crops + horizontal flip + crop-aware WBF) | `folo_omni::detect_image_tta` (uniform `OmniModel` dispatch over `WorldVae` + `forward_vision`) |

Both `FoloOmniModel` and `LatentOmniModel` implement the `OmniModel` trait, so `OmniRolloutEngine`,
`TemporalDetectEngine`, `BatchedOmniRolloutEngine`, and `OmniPlanner` work uniformly over both pixel and VAE latent
checkpoints.

## Model scales

Architecture hyperparameters from `crates/folo-omni/src/config.rs` and verified parameter counts measured at `64×64`,
`context_len = 4`, `Discrete { num_actions: 9 }`, `num_classes = 4`, `predict_reward_done = true` (vs `folo-world-n`:
**5.94 M**, `folo2-n`: **2.56 M**):

| scale | `folo.arch` | encoder `[s0..p5]` | neck `[n3..n5]` | `c_box` / `c_cls` | dynamics `[H..H/8]` | blocks / lvl | attn layers / heads | `time` / `cond` | GN groups | params |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `TinyTest` | `folo-omni-tiny` | `[16, 24, 32, 48, 64, 64]` | `[48, 64, 64]` | `16` / `24` | `[16, 32, 48, 64]` | 1 | 1 / 2 | `32` / `64` | 4 | **1.65 M** |
| `Nano` | `folo-omni-n` | `[32, 48, 64, 96, 128, 192]` | `[96, 128, 192]` | `32` / `64` | `[64, 96, 128, 192]` | 1 | 1 / 4 | `64` / `128` | 8 | **10.96 M** |
| `Small` | `folo-omni-s` | `[48, 64, 96, 128, 192, 256]` | `[128, 192, 256]` | `32` / `64` | `[64, 128, 192, 256]` | 2 | 1 / 4 | `128` / `256` | 8 | **28.31 M** |
| `Medium` | `folo-omni-m` | `[64, 96, 128, 192, 256, 384]` | `[192, 256, 384]` | `48` / `96` | `[96, 192, 256, 384]` | 2 | 2 / 6 | `128` / `384` | 8 | **60.21 M** |

## Unified `.folo` format (`folo.task = "omni"`)

FOLO-Omni stores weights and full resumable checkpoints in the safetensors-compatible `.folo` v1 container documented in
[FORMAT.md](FORMAT.md#unified-vision-world-metadata-folotask--omni):

- **`folo.task = "omni"`** (`TaskKind::Other("omni")`, `folo_omni::omni_task_kind()`): cleanly distinguished from
  detection (`TaskKind::Detect`) and standalone world (`TaskKind::World`) files.
- **`folo.arch`:** `"folo-omni-tiny"`, `"folo-omni-n"`, `"folo-omni-s"`, or `"folo-omni-m"`.
- **`folo.config` (`OmniWeightsMeta`):** JSON object containing `"family": "folo-omni"`, `"spec": 1`
  (`OMNI_FORMAT_SPEC`), `model` (`OmniModelConfig` including `class_names`, `context_len`, `action`, `memory_channels`,
  `memory_horizon_steps`, `memory_object_gating`, `dfl_margin`, `iou_head`, `o2o_head`, `p2_head`, `object_prior`,
  `normalize_scene_prior`, `predictive_fusion`, `bridge_loops`, `bridge_step_mod`, `diff_attn`, `action_prior_head`,
  `spd_stem`, `attn_window`, `pixel_perception`, and latent settings), `default_solver`, `default_denoise_steps`
  (default `4`), optional `action_space`, and optional `calibration` (`OmniCalibration`).
- **Sentinel validation & EMA preference:** `load_omni_weights` / `load_omni_weights_from_bytes` verify 6 core sentinel
  tensor shapes (`encoder.stem_spd.conv.weight` when `spd_stem = true`, else `encoder.stem_conv.conv.weight`;
  `encoder.p5_rope.cos_h`, `detect_head.cls.p3.out.weight`, `detect_head.box.p3.out.weight`, `dynamics.in_conv.weight`,
  `dynamics.out_conv.weight`) plus conditional sentinels for `p2_head` (`neck.out2_proj.conv.weight`,
  `detect_head.cls.p2.out.weight`, `detect_head.box.p2.out.weight`, and `detect_head.o2o.p2.cls.out.weight` when
  `o2o_head = true`), `bridge_step_mod` (`bridge_step_mod.n3.step_embed.weight`, `bridge_step_mod.n3.proj.weight`),
  `diff_attn` (`dynamics.mid.rope2d.cos_h`, `dynamics.mid.attn.0.attn.lambda_q1`), and `action_prior_head`
  (`action_prior.fc1.weight` plus `action_prior.logits_out.weight` for discrete or `action_prior.mean_out.weight` for
  continuous actions) before instantiating weights and automatically load `ema.*` tensors for inference when present.
- **Unfused F16 export & browser bytes:** `export_omni_f16` writes unfused `F16` weights (`fuse = false`, leaving
  `folo.fused` unset since `FoloOmniModel` has zero BatchNorm layers). `write_omni_weights_to_bytes` and
  `load_omni_weights_from_bytes` are 100% `wasm32`-clean; native checkpoints (`weights/last.folo`) additionally record
  `folo.omni.best_from_val` (`"true"` / `"false"`), `folo.omni.objective_rev`, and optional `folo.omni.best_step`,
  `folo.omni.best_hash`, `folo.omni.vae_fingerprint`, `folo.omni.vae_latent_scale`, `folo.omni.aux_vision_state`,
  `folo.omni.task_balance_state`, and `folo.omni.teacher_fingerprint` alongside standard `folo.train`, `folo.optim`,
  `folo.sched`, optional `folo.ema` (when `use_ema = true`), `folo.rng`, `folo.epoch`, `folo.best`, and optional
  `folo.amp`.

## Bidirectional training objective & `OmniTrainer`

### Multi-task objective (`OmniObjective`)

`OmniObjective` (`crates/folo-omni/src/objective/`) computes all reductions in strict `F32` with autocast disabled and
zero duplicate encoder/neck passes:

1. **Object- + Motion-Aware Rectified Flow, Multi-Scale Laplacian, Straightness & Self-Perceptual loss:** samples shifted
   logit-normal flow time (`logit_mean = -0.55`, `logit_std = 1.0`, `t_zero_prob = 0.20`), context noise
   (`context_noise_prob = 0.15`, `max_context_noise = 0.10`), and zero-sync CFG action dropout (`cfg_drop_prob = 0.10`).
   Combines `x1`-space flow MSE, zero-anchored Charbonnier L1 (`0.10`), spatial-gradient edge MSE (`0.20`), optional
   **multi-scale Laplacian pyramid flow loss** (`laplacian_flow_weight`, `0.25` in `OmniObjectiveConfig::sota_v2()`) for
   crisp high-frequency edges/sprites, and optional **2-step velocity straightness regularization**
   (`flow_straightness_weight`, `0.15` in `sota_v2()`) to straighten ODE trajectories for high-accuracy 1-step rollouts —
   weighted by a per-batch mean-normalized importance map `W(y, x)` (`mean_all(W) == 1.0`) built from combined `t` and
   `t + 1` ground-truth boxes (`obj_flow_weight = 2.0`, `obj_mask_feather_px = 2.0`) — or detached P3 class saliency in
   `WorldSelfSupervised` — optionally combined additively with detached per-pixel motion salience `|x1 - c_last|`
   (`motion_flow_weight`, `0.0` by default; `2.0` in `sota()` / `sota_v2()`) to boost small moving sprites and road
   users in both `Joint` and `WorldSelfSupervised` modes. `prior_grad_scale` (default `1.0`, `0.25` in `sota_v2()`)
   scales gradients flowing back from dynamics into the perception backbone via `ObjectPriorInjector` to prevent
   world-loss gradient interference on detection features. For pixel-space models, setting `perceptual_loss_weight > 0.0`
   (default `0.0`, `0.05` in `sota()` / `sota_v2()`; requires `use_ema = true` in `OmniTrainer`) additionally matches
   multi-scale `P3 + P4 + P5` features of reconstructed `x1_pred = x_t + (1 - t) * v_pred` against detached clean `x1`
   through a frozen independent EMA `teacher.encoder` (Charbonnier L1 + epsilon-normalized cosine direction distance
   `0.5 * ||p_hat - q_hat||^2` weighted by `0.25 + 0.75 * t` in strict `F32`), sharpening world rollouts while flowing
   gradients only through `x1_pred` (never differentiating `model.encoder` or `teacher.encoder` as the perceptual
   feature extractor).
2. **Single-pass shared perception detection (`det_loss_weight = 0.12`, `iou_loss_weight = 0.25`):** extracts
   `OmniPerceptionContext` and `HeadOutputV2` in one encoder+neck pass and applies FOLO's detection losses configured by
   default with `eps_free` TAL (`tal.eps_free = true`, `tal.nwd_weight = 0.5`), **`R-PIoU`** box regression
   (`BoxLossKind::Rpiou`), **`OT-DFL`** (`dfl_ot_weight`), scale-adaptive **`NWD`** (`0.5`) for tiny objects, plus
   optional `iou_quality_loss` and dual `o2m`/`o2o` loss.
   Opt-in sub-stride supervision and assignment controls (100% backward-compatible when omitted / at defaults):
   - **`dfl_margin`** (`OmniModelConfig::dfl_margin`, `0..=4`, default `0`, omitted from `.folo` JSON when `0`; CLI
     `--dfl-margin`): expands ground-truth boxes symmetrically by `dfl_margin` pixels (unclipped at canvas borders,
     matching `folo-vision`) inside `compute_heads_detection_losses_batched` and `compute_head_detection_loss_host`
     for both box/cls assignment and `iou_quality_loss`, and shrinks predicted boxes back via `remove_dfl_margin` across
     eager `HeadOutputV2` decoding and planned GPU candidate decoding (`detect_image`, `TemporalDetectEngine`,
     `OmniReflexRunner`). Caller ground-truth boxes stay unexpanded so `subcell`, `build_object_weight_map`,
     temporal occlusion knockout, and validation `mAP@50` always see true object extents.
   - **STAL & classification loss overrides** (`LossConfig::tal.{stal_min_px, min_box_size, nwd_weight}`,
     `LossConfig::{cls_loss, mal_gamma, vfl_alpha, vfl_gamma, qfl_beta, nwd_weight}`, and `iou_loss_weight`; CLI
     `--stal-min-px`, `--min-box-size`, `--cls-loss bce|vfl|qfl`, `--mal-gamma`, `--vfl-alpha`, `--vfl-gamma`,
     `--qfl-beta`, `--box-nwd-weight`, `--tal-nwd-weight`, `--iou-loss-weight`): lifts sub-stride targets via STAL
     (running natively on-device via GPU TAL + STAL when `stal_min_px > 0`; note
     that STAL tests the geometric mean of the `dfl_margin`-expanded box dimensions `sqrt((w + 2*m) * (h + 2*m))`, so
     choose `stal_min_px` relative to expanded box sizes when pairing with `dfl_margin > 0`) and
     supports BCE/MAL, VFL, and QFL classification losses.
   In `Joint` and `VisionOnly` training, `subcell_weight` (default `0`) adds a location loss to the current
   image's detection term. Small boxes can miss every anchor center even when their location matters for control.
   For each class present in an image, include it only if every box has both dimensions below the finest stride.
   Deposit each center bilinearly on the neighboring P3 anchor centers, clamping to the grid at the edges. Average
   those distributions over the class's `n` boxes to get `q`. With `p` the spatial softmax of that class's P3 logits,
   the contribution is `max(0, KL(q || p) − ln(4)) / n`. Divide the sum by the number of present image-class
   pairs, including skipped pairs. The margin stops sharpening a well-localized class and the count reduces
   the influence of crowded rows. The term can improve relative position features even when box AP falls.
   It leaves the temporal and future heads, model format and inference unchanged.
3. **Calibrated V-JEPA `future_feat` (`0.05`) & anticipatory `future_det` (`0.03`):** aligns `FuturePyramid` with
   detached clean next-frame neck features (from `model.encoder + neck` by default, or from the frozen EMA
   `teacher.encoder + neck` when `jepa_use_ema_target = true` — reusing `teacher.encoder(&x1)` directly when
   `perceptual_loss_weight > 0` is also active) via Pseudo-Huber magnitude loss plus optional epsilon-normalized channel
   cosine direction distance `0.5 * ||p_hat - q_hat||^2` (`jepa_cosine_weight`, `0.0` by default; `0.5` in `sota()`),
   per-sample weighted by `(1 - t).max(0.5)`. Supervises `decode_future_head(future_pyramid)` against `t + 1`
   ground-truth boxes across the full `t in [0, 0.95]` range (batch-mean detection loss scaled by
   `mean((1 - t).max(0.5))`): low-`t` (`t <= 0.5`) rows reuse the main dynamics pass, while high-`t` (`t > 0.5`) rows
   run a strictly causal, decoder-skipping bottleneck pass on self-generated
   `x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()` (reusing `TemporalOcclusionTraining`'s `t = 0, z0 = 0`
   prediction with zero `x1` leakage).
4. **Zero-leakage causal multi-frame `TemporalOcclusionTraining` (`temporal_corrupt_prob = 0.50`,
   `context_corrupt_prob = 0.0` / `0.25` in `sota()` & `sota_v2()`, `small_entity_knockout_prob = 0.0` / `0.35` in
   `sota_v2()`, `temporal_det_weight = 0.05`):** computes a strictly causal detached **`t = 0, z0 = 0`**
   `FuturePyramid` (never using `x_t` with `t > 0`, guaranteeing zero `x1` leakage and sharing the deterministic
   known-action prior policy used by `TemporalDetectEngine`; unknown-action calls use the active `SampleConfig`),
   optionally also corrupting the immediately preceding context frame `c_last` on target-corrupted samples
   (`context_corrupt_prob`) so `PredictiveFusionGate` learns sustained 2-frame blackout and persistent low-light
   recovery, applies entity-targeted occlusions (with optional `small_entity_knockout_prob` targeting the smallest
   visible entities, `-1.0` black or `0.0` gray fills in pixel space; `0.0` in VAE latent space), Gaussian noise, or
   low-light dimming (`corrupt_target_frames_with_boxes_in_space`), and supervises `forward_vision_with_prior` through
   `PredictiveFusionGate`.
5. **Optional Shortcut distillation & auxiliary reward/done:** supports two-half-step detached Rectified Flow shortcut
   self-consistency distillation (`shortcut_consistency_weight`, `shortcut_dt = 0.25`, `shortcut_batch_fraction = 0.25`)
   and low-`t`-weighted (`(1 - t)`) symlog reward MSE (`0.12`) plus 2-class terminal done cross-entropy (`0.05`).

### Training modes & `OmniTrainer`

`OmniTrainer` (`crates/folo-omni/src/train/`) supports three modes (`folo_api::OmniTrainMode`):

| mode | dataset type | active losses |
|---|---|---|
| `Joint` (default) | Box-annotated `.fep` world dataset (`WorldSynthConfig { include_boxes: true }`), or box-free / partially-labeled pixel `.fep` video paired with an attached `FrozenVisionTeacher` (`OmniTrainConfig::vision_teacher.enabled = true`) | Object-Aware Flow + optional perceptual + current detection + calibrated JEPA `future_feat` + `future_det` + `TemporalOcclusionTraining` + reward/done + optional shortcut |
| `VisionOnly` | Any standard YOLO / COCO / synthetic `folo_data::Dataset` | Shared encoder/neck/head detection (`R-PIoU` + `OT-DFL` + `NWD` + optional `iou_head`/`o2o_head`) |
| `WorldSelfSupervised` | Unlabeled `.fep` world dataset (no bounding boxes) | Pseudo-saliency-weighted Object-Aware Flow + optional perceptual + `ObjectPriorInjector` + self-supervised calibrated JEPA `future_feat` + reward/done + optional shortcut |

For a fixed 16:9 camera feed, `folo omni train --mode vision-only --dataset ./frames --size 512x288`
fits each frame into a 512×288 canvas. Both dimensions must be multiples of 32 from 32 to 1024.
In Rust, `OmniTrainer::new_vision` uses the model's `image_size` in width-first order for training and
validation. `with_aux_vision_dataset` also uses that size for static images during joint training.
See [rectangular batches and caching](DATA.md#dataloader-and-determinism).

Training recipe highlights:
- **Optimizer, adaptive task balancing, warm-start protection & schedule:** `AdamW` (default `lr0 = 3e-4`,
  `weight_decay = 1e-2`, `grad_clip = 5.0`) or `MuSgd`, with `predictive_gate.*.gamma` excluded from weight decay and
  Muon orthogonalization and projected into `[0, 1]` after each step; opt-in **2-task EMA loss-scale balancing**
  (`adaptive_task_balance = true`, CLI `--adaptive-task-balance`, tracked in `train/trainer/balance.rs`, scaling
  current-frame `det` relative to `flow` via `det_scale = clamp((det_ema / flow_ema) * init_ratio, 0.5, 2.5)`);
  differential LR multipliers (`head_lr_scale` for `detect_head.*`, `encoder_lr_scale` for `encoder.*` / `neck.*`,
  `dynamics_lr_scale` for `dynamics.*` / `future_adapter.*` / `object_prior.*`); `freeze_encoder_epochs` to freeze
  `encoder.*` + `neck.*` bitwise unchanged during early warmup while preserving resume parameter layout;
  Warmup-Stable-Decay (`DecayKind::Wsd`, cosine tail over the final 20%); and `PC-PEMA` shadow weights
  (`use_ema = true`).
- **Multi-dataset co-training & latent-space training:**
  - `OmniTrainer::with_aux_vision_dataset(ds, augment)` interleaves full YOLO-augmented static-image vision batches
    every `aux_vision_every` world optimizer steps (scaled by `aux_vision_weight`) in `Joint` or `WorldSelfSupervised`
    mode, strengthening shared `encoder + neck + detect_head` generalization on rare classes.
  - `OmniTrainer::with_vision_teacher(teacher)` attaches a strictly frozen `FrozenVisionTeacher` (isolated copy of a
    `FoloV2Model` with `VisionTeacherConfig`) during pixel-space `Joint` training to auto-label unlabeled or
    partially-labeled `.fep` video on clean frames before Self-Forcing/Diffusion Forcing. Real human annotations are
    preserved unless `override_ground_truth = true`, mixed batches apply `pseudo_label_weight` strictly per pseudo row
    while keeping `adaptive_task_balance` on the raw unscaled loss, and checkpoints persist
    `folo.omni.teacher_fingerprint` so resuming enforces reattaching the exact same teacher weights, head mode, class
    order, and config.
  - `OmniTrainer::new_latent` / `new_latent_from_cache` / `resume_latent` / `into_best_latent_model` train
    `LatentOmniModel` (`latent_space = true` paired with a frozen `WorldVae`) in both `Joint` (with synchronized
    `WorldBoxSidecar` boxes and `flip_lr` mirroring) and `WorldSelfSupervised` modes over `folo_world::LatentEpisodeCache`.
- **Stability & long-horizon rollouts:** optional `F16` AMP + `GradScaler`, truncated BPTT (`bptt_steps > 1`) through
  `SpatialMemoryCell`, single-step and BPTT Self-Forcing (`self_forcing_prob = 0.2`, `self_forcing_steps`,
  `self_forcing_ramp_epochs`), Diffusion Forcing per-context-frame noise (`context_noise_std`), `terminal_oversample`
  (default `4`), `rare_class_oversample` (`1..=16`, default `1` = disabled; CLI `--rare-class-oversample`; applies only
  to `Split::Train` splits in `Joint` mode and deterministically repeats training windows containing minority-class
  boxes up to `rare_class_oversample`× based on supervised-frame class counts with zero validation leakage), and
  `cache_ram` (`WorldRamCache`).
- **Validation, `val_map50`, composite checkpoint selection & resuming:** `Joint` and `VisionOnly` validation compute
  both `val_det_loss` and `val_map50` (via `folo_vision::Evaluator` over the exact same forward pass — zero extra
  forwards) alongside autoregressive pixel-space `val_psnr_1step` (through `WorldVae` in latent mode).
  `OmniTrainConfig::best_metric` (`OmniBestMetric::{ValPsnr, ValDetLoss, JointComposite { psnr_weight, map50_weight }}`)
  controls `weights/best.folo` selection (default `ValPsnr` for full backward compatibility;
  `OmniBestMetric::joint_balanced()` balances both rollout PSNR and detection `mAP@50`). `OmniTrainer::into_best_model()`
  restores the best-epoch weights from `weights/best.folo` (committed via two-phase staging with `folo.omni.best_hash`
  verification when `run_dir` is set) or from a CPU-resident snapshot (when `run_dir` is `None`, zero extra GPU VRAM),
  preserving verified pre-resume peak weights across checkpoint resumes and falling back cleanly to eval-mode EMA/live
  weights if no recoverable peak artifact exists.
  Checkpointing writes `weights/last.folo` (bit-exact CPU resume on epoch-boundary checkpoints for
  `AdamW` and `MuSgd`; mid-epoch CLI `--steps` stops run through `OmniTrainer::run_steps` with identical loader
  geometry, Self-Forcing prefix, and gradient accumulation, preserving exact model/optimizer/EMA/step state and
  restarting the unfinished epoch from its first batch) and `weights/best.folo` (EMA weights when `use_ema = true`, else
  live weights).
  On a resume, `--steps N` runs up to N more steps from the checkpoint. `--epochs N` is the length of the whole run,
  finished epochs included, and cannot be smaller than before. `--steps` alone does not make the learning-rate schedule
  longer, and an epoch that it cut short starts again, so a run can take more steps than its schedule has. It then
  goes on at a constant rate. A resume that starts at or past the end of the schedule says so and prints the base rate,
  before `--encoder-lr-scale` and `--dynamics-lr-scale`. Pass a larger `--epochs` as well to make the schedule longer.
  `transfer_from_world_or_vision(model, path)` transactionally stages, preflight-checks, and transfers
  shape-compatible weights (preferring `ema.*` when present, rolling back all writes on any error) from:
  - standalone `folo-vision` detectors (`folo.task = "detect"`, `FoloModel` v1 / `FoloV2Model` v2 — both unfused
    `Conv2d + BatchNorm2d` / `WsQARepConv3x3` and already-fused `Conv2d` files, validating expected BN and `gamma_id`
    tensors against `folo.fused`): folds `BatchNorm2d` into effective `Conv2d` weights (`w_eff = w * gamma /
    sqrt(var + eps)`) and maps shape-compatible backbone/neck convolutions into `encoder.*` and `neck.*` (plus v2
    `LazyAlignHead` layers into `detect_head.*`, skipping `box.*.out` and `box.*.iou_out` whenever source and
    destination `dfl_margin` differ) while leaving `GroupNorm`, attention/RoPE, bridge, and dynamics layers untouched;
  - standalone `folo-world` (`FlowWorldModel` / `LatentFlowWorldModel` into `dynamics.*`); or
  - existing `folo-omni` checkpoints (skipping `detect_head.box.*.{out,iou_out}.{weight,bias}` when source and
    destination `dfl_margin` differ so fresh priors are preserved) — with zero partial mutation on failure. When matched tensor coverage
    (`TransferReport::coverage()`) falls below **25%** (for example, warm-starting a pure-`GroupNorm` `FoloOmniModel`
    from a `BatchNorm2d` v1 `folo-n.folo` checkpoint), `TransferReport::low_coverage_warning` records an explicit
    diagnostic (surfaced by `folo omni train` in both human and `--json` output) so low-coverage transfers never
    succeed silently.

## Inference engines & Object-Aware GPU MPC planning

### `OmniRolloutEngine` (autoregressive world rollouts + anticipated boxes)
Extracts `OmniPerceptionContext` **once** per environment step outside the ODE substep loop, caches `prev_n3` inside
`OmniRolloutState` to halve perception encoding across consecutive steps, pre-caches discrete actions and the CFG null
token on device, batches conditioned and unconditioned CFG branches into a single `2×` dynamics forward pass (beating
standalone `FlowWorldModel` **1.51×** on F16 3-step CFG 1.5), emits `FuturePyramid` once on the last conditioned ODE
evaluation with `t <= 0.5` (aligning multi-step `num_steps = 4, 8` flow-time conditioning with the dense low-`t`
training regime with zero extra ODE evaluations), and compiles the full step into one cached GPU command list via
`folo_gpu::ForwardPlans::run_many` (while `FoloOmniModel::detect_image` uses its own `vision_plans` cache).
`fork_state()` and `restore_state()` are O(1) with zero GPU copies, and `OmniRolloutStep::anticipated_detections()`
decodes next-frame boxes directly from `FuturePyramid` with zero pixel re-encoding.

### Mean forecast from opposite noise

`folo omni rollout --forecast-noise antithetic` and
`SampleConfig::with_antithetic_mean(true)` request a single
[point forecast from two solves](notes/opposite-noise.md). Both trajectories
share the prepared observation features, action and incoming memory.
The sampler averages raw endpoints and recurrent outputs before updating
history and averages the two future pyramids before detection. A
[GPU midpoint kernel](GPU.md#forecast-midpoints) combines each pair
of contiguous outputs in a single dispatch. Usual
clamping and optional RGB feedback run once. `gaussian` remains the default,
and `zero` runs one deterministic solve.

On native GPUs (`no_grad`, `B == 1`, `cfg_scale == 1.0`, `num_steps <= 8`, and
operating grid `H_op * W_op <= 512 * 512` in F16/AMP or `<= 128 * 128` in F32), `sample_next_frame_omni` executes
both opposite-noise trajectories together via two-lane GPU batching
(`OdePairMode::Antithetic` in `src/model/dynamics/ode_hoist.rs` &
`src/engine/sampler.rs`):
- `OmniPerceptionContext` and `ObjectPriorInjector` are computed once at
  `B = 1`, and `in_conv`'s context branch (`W_ctx * context + bias`),
  `CondEmbed` static/action/prior terms, and `(1 - tau) * c_last` are hoisted
  once at `B = 1` before the ODE loop.
- `[z, -z]` (`B = 2`) runs batched through the dynamics UNet backbone and
  `FuturePyramidAdapter`, while `SpatialMemoryCell`, `MemoryWriteGate`,
  `OmniRewardDoneHead`, and `out_conv` stay at `B = 1` per lane to preserve
  split-K reduction order.
- Paired raw endpoints, `FuturePyramid` (`f3, f4, f5`), reward, done logits,
  and next memory combine through `trajectory_midpoint`
  (`folo_gpu::try_forecast_midpoint`), recording and replaying cleanly inside
  both `OmniRolloutEngine` and `TemporalDetectEngine` GPU `ForwardPlans`.
  CPU, differentiable calls, CFG (`cfg_scale != 1.0`), larger batches/grids,
  and `wasm32` fall back transparently to sequential opposite-noise solves.

Measured on **Tesla T4** (Vulkan, `shader_f16 = true`, Nano `context_len = 3`,
`memory_channels = 16`, `reward_done = true`, `object_prior = true`,
`predictive_fusion = true`) via `cargo bench -p folo-omni --bench twolane_bench`
(9 alternating paired A/B iterations, 4 reps each):

| Grid | Storage | Solver | Sequential ms | Two-Lane ms | Speedup | Max diff (`raw` / `f3` / `mem`) |
|---|---|---|---:|---:|---:|---|
| 64×64 | F32 | Euler × 1 | 22.256 | 17.865 | 1.25× | `1.07e-6` / `3.58e-6` / `1.49e-7` |
| 64×64 | F32 | Euler × 2 | 39.800 | 33.479 | 1.19× | `0.00e0` / `0.00e0` / `0.00e0` |
| 64×64 | F32 | Midpoint × 2 | 75.208 | 64.767 | 1.16× | `0.00e0` / `0.00e0` / `0.00e0` |
| 64×64 | F16 | Euler × 1 | 14.104 | 10.425 | 1.35× | `1.95e-3` / `4.88e-3` / `4.88e-4` |
| 64×64 | F16 | Euler × 2 | 24.956 | 18.129 | 1.38× | `0.00e0` / `0.00e0` / `0.00e0` |
| 64×64 | F16 | Midpoint × 2 | 46.686 | 33.914 | 1.38× | `0.00e0` / `0.00e0` / `0.00e0` |
| 192×192 | F16 | Euler × 1 | 43.850 | 39.183 | 1.12× | `1.95e-3` / `5.86e-3` / `4.88e-4` |
| 192×192 | F16 | Euler × 2 | 83.894 | 74.695 | 1.12× | `1.95e-3` / `6.84e-3` / `4.88e-4` |
| 192×192 | F16 | Midpoint × 2 | 163.847 | 145.976 | 1.12× | `4.88e-3` / `5.86e-3` / `4.88e-4` |
| 320×96 | F16 | Euler × 1 | 37.117 | 33.252 | 1.12× | `2.93e-3` / `6.84e-3` / `4.88e-4` |
| 320×96 | F16 | Euler × 2 | 71.626 | 63.103 | 1.14× | `1.95e-3` / `4.88e-3` / `4.88e-4` |
| 320×96 | F16 | Midpoint × 2 | 139.764 | 122.326 | 1.14× | `4.88e-3` / `6.84e-3` / `9.77e-4` |

Full `OmniRolloutEngine` 1-step Euler `ForwardPlans` replays (`10/10` replays,
`refusal = None`): `15.232 ms/frame` (`64×64` F16), `28.693 ms/frame` (`64×64`
F32), `39.248 ms/frame` (`320×96` F16), and `43.701 ms/frame` (`192×192` F16).
Note that on NVIDIA Vulkan F32 at larger grids (`192×192`: `0.92×`, `320×96`:
`0.92×–0.93×`), `folo-gpu`'s `conv_halo` direct 3×3 kernel (now generalized to
batched `N * m_tiles <= 65,535`, with its F32 spatial threshold still gating
dispatch) already saturates level-1 (`H/2 * W/2 >= 3840`) at `B = 1`, so the
sampler caps two-lane F32 batching at `128×128` pixels while keeping `512×512`
for F16/AMP where Tensor Core cooperative convolutions (`coop::encode_conv`)
accelerate both `B = 1` and `B = 2` (`1.12×–1.38×`).

Averaging differs from drawing separate futures with opposite noise.
With multiple futures, combining the two would duplicate paired branches.
The multi-future forecaster rejects that combination for `Antithetic`.
Diverse rollouts reject it for `Antithetic` and `AntitheticOrthogonal`.
Independent branches remain available.

### Feedback in Omni rollouts
Pixel-space RGB forecasts support two optional corrections. Choose
`folo omni rollout --color-feedback` for [local color matching](WORLD.md#local-rgb-feedback)
or `--motion-feedback` for [learned motion and texture correction](notes/motion-feedback.md).
Both run after any opposite-noise averaging and before updating history.
The returned image and the newest context frame include the correction.
The current reward, termination, recurrent state and anticipated feature
maps all come from the unmodified solve. Later steps can change as the
corrected frame moves through the shared context. Both options default to
off and require a pixel model without `--vae`. The detector still scores
boxes in the same way. A multi-future forecast returns the
corrected RGB frames with either detection source. Its spread statistic
still compares raw solver endpoints. When enabled in the training
configuration, one-step pixel validation checks the raw endpoint for
non-finite values and scores the corrected frame.

Use a pixel-space checkpoint and tightly packed RGB24 video at its
native width and height. For example, from a POSIX shell

```sh
OMNI_WEIGHTS=/path/to/model.folo OMNI_RGB=frames.rgb \
  OMNI_STEPS=1 OMNI_HORIZON=6 OMNI_TIME_PAIRS=21 \
  cargo bench -p folo-omni --bench color_feedback > forecasts.csv
```

Summarize with `python bench/rollouts.py forecasts.csv` using NumPy.
The benchmark uses F32 inference and a zero action. Set `OMNI_CPU=1`
for CPU. Set `OMNI_ZERO_INIT=1` to start both solves at zero noise or
omit it to reproduce the main Gaussian runs. Split the file into consecutive
windows of context length
plus horizon, dropping the incomplete tail. Both runs start with the
same context and seed, `8100 + window index`. The engine never sees
a target after reset. The CSV also evaluates a copy of the last real frame
and a display-only control, which applies the correction to each ordinary
prediction without changing the next input. Optional timing pairs must
have a positive odd count. The benchmark warms both modes, alternates
their order, synchronizes the GPU around each rollout and excludes reset,
scoring and explicit downloads for metrics.

#### Same-venue forecast check

We used the two Nano checkpoints trained with a flow loss, with
three input frames at 320×96 and 640×192 respectively. Their SHA-256
prefixes are `ce5f98c4d1e5c7e5` and `145b17e1a2947a8e`.
The 192×192 detector in [the CPU speed test](#cpu-inference-in-the-flow-loop)
had no flow objective and is excluded from quality comparisons.
The local weights are required to reproduce these exact numbers.

Video comes from the side view of [TeamTrack](https://atomscott.github.io/TeamTrack/)
at [TrackBench revision 284b3fc731](https://huggingface.co/datasets/trackbench/teamtrack/tree/284b3fc7318da887b4eefbeb935c23f2605c4008/videos).
The model training split used Q2. We froze the rule before evaluating
`Q1_side_60-90`, `Q1_side_150-180`, `Q4_side_60-90` and
`Q4_side_150-180`. The exploratory clip `Q4_side_300-330` is excluded.
The four videos share the court and camera setup, so this comparison
cannot establish transfer to another venue.

Select every fifth frame starting at frame zero and stop at 180 frames.
Crop the 3840×2160 video to the same court region as training. For
the wider checkpoint, change the scale to `640:192`.

```sh
ffmpeg -i Q1_side_60-90.mp4 -an \
  -vf "select='not(mod(n,5))',crop=3072:720:384:648,scale=320:96:flags=area" \
  -frames:v 180 -fps_mode passthrough -pix_fmt rgb24 -f rawvideo frames.rgb
```

Q1 runs at 23.98 fps and Q4 at 29.97 fps. The files supply 144, 145,
180 and 180 sampled frames. Pooling complete windows gives 72 six-frame
rollouts and 22 longer rollouts of 24 predicted frames per checkpoint.
We also checked Q1 with stride four to match Q4's six samples per second.
All moving-pixel errors use the [World definition](WORLD.md#measuring-feedback).

The main runs used F32 on an RTX 4080 SUPER. Each row pairs complete
windows. The interval is a 95% percentile interval from 4,000 paired
resamples of windows. Windows from one video can be correlated. A win
is a higher mean PSNR in that window. The last two columns are changes
in moving-pixel PSNR and in mean PSNR relative to display-only correction.

| Input | Euler steps | Horizon | Mean PSNR, dB | Change [interval] | Wins | Moving Δ | vs display only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 320×96 | 1 | 6 | 28.780 → 28.895 | +0.115 [+0.106, +0.125] | 72/72 | +0.074 | +0.061 |
| 320×96 | 1 | 24 | 25.865 → 26.111 | +0.246 [+0.191, +0.298] | 20/22 | +0.092 | +0.203 |
| 320×96 | 4 | 6 | 28.011 → 28.148 | +0.137 [+0.129, +0.147] | 72/72 | +0.092 | +0.064 |
| 320×96 | 4 | 24 | 24.991 → 25.250 | +0.259 [+0.211, +0.308] | 22/22 | +0.093 | +0.207 |
| 640×192 | 1 | 6 | 27.654 → 27.682 | +0.028 [+0.017, +0.039] | 53/72 | +0.017 | +0.007 |
| 640×192 | 1 | 24 | 24.636 → 24.666 | +0.030 [−0.044, +0.099] | 13/22 | −0.012 | +0.012 |
| 640×192 | 4 | 6 | 26.777 → 26.854 | +0.077 [+0.066, +0.087] | 68/72 | +0.058 | +0.027 |
| 640×192 | 4 | 24 | 23.786 → 23.904 | +0.118 [+0.054, +0.180] | 17/22 | +0.047 | +0.086 |

In clip order as listed above, the six-frame changes at one Euler step
were +0.088, +0.120, +0.127 and +0.122 dB at 320×96 and +0.017, +0.046,
+0.023 and +0.028 dB at 640×192. Each window contributes equally to the pooled mean.

At 320×96, the recurrent update helped beyond the display correction
in all four settings. At 640×192 the extra benefit was less clear with
one Euler step. For six predicted frames the interval against display
only was [−0.001, +0.015] dB. For 24 frames the moving-pixel change
was −0.012 dB [−0.036, +0.011]. Temporal MAE fell in all eight rows.
The Q1 stride-four check (40 windows, one Euler step, horizon six)
gave +0.112 dB and +0.041 dB at the two sizes. In this experiment a
single Euler step gave higher mean PSNR than four steps in every
matched row, with or without feedback.

As a sensitivity check, we repeated the 72 six-frame windows with one
Euler step and zero initial noise (`OMNI_ZERO_INIT=1`). The first change
compares zero to Gaussian initialization with feedback off. The last
column isolates the feedback effect with zero initialization. All values
are in dB.

| Input | Zero − Gaussian | Zero, off → on | Feedback change [95% interval] |
|---|---:|---:|---:|
| 320×96 | −0.150 | 28.629 → 28.757 | +0.127 [+0.117, +0.139] |
| 640×192 | −0.076 | 27.578 → 27.616 | +0.038 [+0.026, +0.049] |

#### Anticipated objects

To measure downstream effects on the two-class future head, set
`OMNI_BOXES` to a **new** JSON Lines path when running the video benchmark.
Each row holds the mode, window seed, zero-based input-file frame index,
one-based prediction step and expected detections in model pixels.
This diagnostic runs outside the timing loop. It uses `conf=0.001`
and the same decoding and NMS defaults as Omni rollout (IoU 0.70).

We scored against [the annotations for the same revision](https://huggingface.co/datasets/trackbench/teamtrack/blob/284b3fc7318da887b4eefbeb935c23f2605c4008/annotations/boxes.parquet).
Match the source frame by multiplying the RGB file index by five.
Ignore rows marked `ignore`. On these four sequences, tracks 0–9 are
players and track 10 is the ball. We checked that exactly this last
track was shorter than 64 pixels in the source frames. Apply the same
crop and scale to the annotations, clip both sets of boxes to the image
and discard empty boxes. Evaluate using `pycocotools` bbox AP, all
areas, at most 100 boxes per class per frame. The two classes receive
equal weight.

The correction runs after the first raw solve. The main comparison
pools steps 2–6 from the short windows
(360 images). The longer check pools steps 7–24 from the 22 long windows
(396 images). All AP values use a 0–100 scale.

| Input | Euler steps | Forecast steps | AP | AP50 | Player AP50 |
|---|---:|---:|---:|---:|---:|
| 320×96 | 1 | 2–6 | 5.594 → 5.616 | 18.389 → 18.552 | 36.777 → 37.104 |
| 320×96 | 1 | 7–24 | 0.467 → 0.512 | 2.205 → 2.348 | 4.410 → 4.697 |
| 320×96 | 4 | 2–6 | 5.173 → 5.151 | 17.683 → 17.606 | 35.366 → 35.211 |
| 320×96 | 4 | 7–24 | 0.397 → 0.434 | 1.838 → 1.937 | 3.675 → 3.874 |
| 640×192 | 1 | 2–6 | 7.531 → 7.611 | 22.341 → 22.436 | 44.680 → 44.871 |
| 640×192 | 1 | 7–24 | 0.441 → 0.447 | 2.044 → 1.984 | 4.088 → 3.968 |
| 640×192 | 4 | 2–6 | 6.694 → 6.747 | 20.582 → 20.743 | 41.164 → 41.486 |
| 640×192 | 4 | 7–24 | 0.374 → 0.379 | 1.692 → 1.748 | 3.382 → 3.495 |

Ball AP50 stayed below 0.004 points in these rows. Both models struggle
with the tiny ball and with longer forecasts. The improvement in RGB
quality did not reliably transfer to predicting object positions.

At the first step of the short windows, AP and AP50 matched to three
decimals for both sizes and solvers. Individual GPU values can vary.
Across the 376 first-frame comparisons, 69 were not bit-identical.
After matching two reordered near-ties, maximum differences were
6.11×10⁻⁵ px and 8.35×10⁻⁷ in score. Running ordinary inference twice
on a 36-window subset also changed 19 first frames, with a maximum
coordinate difference of 6.11×10⁻⁵ px. No windows were dropped for drift.

#### Feedback cost

Median ms per forecast frame, before → after enabling the option. Each
pair starts from the same window in `Q1_side_60-90`. These are six-frame
rollouts with one Euler step. The CPU used eight Rayon workers on an
i7-14700KF and nine timed pairs. The RTX 4080 SUPER used 21 pairs with
126 of 126 timed steps replaying per mode. Other machine activity can
affect these timings. Compare the two modes within a row.

| Device | Input | Time, ms | Extra time |
|---|---:|---:|---:|
| CPU | 320×96 | 116.147 → 117.909 | 1.5% |
| CPU | 640×192 | 713.046 → 723.721 | 1.5% |
| GPU | 320×96 | 5.157 → 5.303 | 2.8% |
| GPU | 640×192 | 12.832 → 13.239 | 3.2% |

### Forecast box refinement

`folo omni rollout --refine-forecast-boxes` uses the boxes at the preceding
forecast step to adjust the current ones. This is optional, off by default,
and works on decoded post-NMS predictions. It leaves frame generation,
features, rewards, episode endings and the first forecast untouched.
Either pixel or latent models can use it, independently of RGB feedback.
It cannot recover an object that the future head missed.

In Rust, create one `ForecastBoxFilter::default()` per trajectory and batch
lane. Drop decoded boxes with zero or negative width or height, as the
CLI and replay benchmark do. Pass each remaining vector from
`OmniRolloutStep::anticipated_detections` to
`filter.update(&mut boxes)?`, including empty vectors. Call `filter.reset()`
when a new observation or a different trajectory starts. The filter validates
finite coordinates, positive extents and probabilities before advancing.
It returns boxes in descending score order. Clip them to the image when
rendering. The CLI applies `--conf` twice, when decoding inputs and after
refinement. Lowering the first threshold can introduce additional support
in the next frame.

The model's class scores can remain high even as localization deteriorates.
We check earlier predictions for compatible positions and sizes. Recent
work on [reliability in trajectory forecasts](https://arxiv.org/abs/2608.30899)
and [localization uncertainty](https://arxiv.org/abs/2610.01409) motivates
testing these signals separately. The following heuristic uses no additional
learned weights. It assigns neither track IDs nor statistical coverage levels.

#### Association and state

Each step saves at most 64 boxes, chosen by raw score. Compare each of
the current top 64 to the previous set, within class. Use center `c`,
full extent `w` and raw probability `p`. A previous state has center
`C`, unexpanded extent `W` and local score `P`. The first step saves
`(c, w, p)`. For each candidate compute

```text
E = sum over x,y of ((c − C)² + (w − W)² / 4) / ((w + W) / 2)²
q = √P / (1 + 2E)
```

The numerator is the mean of the two squared edge displacements on
that axis. The normalization makes matching invariant to independent
rescaling of the two coordinate axes. Choose the largest `q`, breaking
ties in previous input score order. Several boxes may consult the same
state. With no match take `q = 0` and use the current geometry as the prior.
Compute the next state before sorting, clipping each axis separately.

```text
C' = c + q/8 · clamp(C − c, −w/2, w/2)
W' = clamp(w + 3q/4 · (W − w), 0.8w, 1.25w)
P' = p · (3 + q) / 4
```

Sizes usually change more slowly than centers. In one update the center
can move at most 1/16 of the current extent. Neither the output expansion
nor the horizon adjustment below feeds into the next state.

#### Readout

```text
width shown = min(1.5w, W' · (1 + 0.25 √(1 − √(p q))))
score shown = P' · (24 + a) / (24 + 3a),  a = forecast step − 1
```

Center the displayed interval on `C'`. The radius has a simple geometric
interpretation. Suppose the true 1D interval has width `W'` and its center
could be off by up to `r < W'/2`. The width maximizing worst-case IoU is
`W' + 2r`. Until that point the worst-case IoU increases as we extend the
prediction. Once it covers every possible interval, further extension adds
only union. In two dimensions the product of axis IoUs lower-bounds box
IoU, since the product of the two union lengths covers the box union.
Here we choose `r = W' √(1 − √(p q)) / 8` as a heuristic and cap the result.
If the adjusted corners would overflow or collapse in F32, keep the original
corners.

The time factor equals `1/3 + (2/3) · 8/(8+a)`. The second term uses the
mean of `exp(−λa)` when `λ` has an exponential distribution of mean `1/8`.
The floor lets stationary high-confidence objects survive long forecasts.
Scores never increase. Boxes after the first 64 keep their coordinates
and use the same score formula with zero support. Even the smallest
multiplier in the first 64 equals the tail multiplier, so only the first
64 need reordering for sorted inputs. There are at most 4,096 pair comparisons
per frame, plus a linear pass over the input.

Use this readout on raw anticipated detections. Applying
`OmniCalibration::horizon_reliability` as well would discount time twice.

#### Forecast evaluation

The [same-venue camera protocol](#same-venue-forecast-check) describes
the two weights, crop, frame extraction and video revision. We used
those four evaluation clips for development of **this** readout. We then
froze the formula, coefficients and tests before running six separate
clips. Each of Q1 and Q4 contributed its side-view videos from 0–30,
120–150 and 180–210 seconds. They share one camera and venue. They
cannot establish transfer to unrelated tasks.

We ran both models with zero actions, Gaussian initialization, F32 on
an RTX 4080 SUPER and the [same object labels](#anticipated-objects).
Our main result uses one Euler step, with RGB feedback off. Use the
ordinary future head at confidence 0.001, then apply each method and
filter again at 0.001. The first step only initializes state. We pool
steps 2–6 from 108 forecasts (540 frames). All AP values use a 0–100
scale. The controls are ordinary detections, the existing exponential
horizon discount with rate 0.08, and the same exponential discount
plus a fixed 10% increase in each side length around the original
center. These controls were chosen on development clips.

| Input | Euler | Forecast steps | RGB feedback | Raw AP | Age AP | Fixed AP | Filter AP | Player AP50, raw → filter |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 320×96 | 1 | 2–6 | Off | 4.928 | 6.271 | 7.153 | 7.306 | 32.949 → 43.406 |
| 640×192 | 1 | 2–6 | Off | 6.198 | 7.974 | 8.761 | 8.739 | 38.608 → 48.607 |
| 320×96 | 4 | 2–6 | Off | 4.567 | 5.958 | 6.759 | 7.029 | 31.493 → 41.785 |
| 640×192 | 4 | 2–6 | Off | 5.735 | 7.388 | 8.108 | 8.225 | 36.664 → 46.756 |
| 320×96 | 1 | 2–6 | On | 4.971 | 6.275 | 7.118 | 7.281 | 33.095 → 43.093 |
| 640×192 | 1 | 2–6 | On | 6.286 | 8.004 | 8.805 | 8.764 | 38.985 → 48.678 |
| 320×96 | 1 | 7–24 | Off | 0.478 | 0.644 | 0.787 | 0.786 | 4.103 → 6.088 |
| 640×192 | 1 | 7–24 | Off | 0.451 | 0.621 | 0.770 | 0.779 | 3.762 → 6.297 |

For the longer comparison we use 33 separate windows from the same clips,
pooling 594 predictions at steps 7–24. Accuracy was low at those leads
even after adjustment. The ball head remained ineffective throughout.
Overall AP averages the two classes equally.

A common time multiplier changes ranking across lead times. To isolate
effects within one lead, we also scored each of steps 2–6 separately.
These are equally weighted means of player AP, using one Euler step
and RGB feedback off. The win columns count leads with higher two-class
AP for the filter.

| Input | Raw | Fixed | Filter | vs raw | vs fixed |
|---|---:|---:|---:|---:|---:|
| 320×96 | 11.182 | 12.811 | 13.264 | 5/5 | 5/5 |
| 640×192 | 14.436 | 15.894 | 15.815 | 5/5 | 3/5 |

The filter improved AP over the raw head at all ten individual leads,
and on 11 of the 12 pooled clip/size combinations. A large part of the
pooled gain came from the horizon discount alone. The simple fixed
control was competitive, slightly ahead on pooled AP at 640×192 with
one Euler step. The filter had higher player AP50 in both primary runs.
The scores are ranking heuristics. Test at the confidence threshold,
cadence and horizon of the application before adopting them.

#### Confidence and runtime

For the main comparison we also replayed the first six steps with the
CLI default cutoff of 0.25. We removed boxes at or below the cutoff
both before the update and on output. The table pools steps 2–6.
It shows player precision, recall and F1 in percent at IoU 0.50, with
the same per-frame cap of 100 detections per class. At 640×192 the filter
found 14 fewer matches than the raw head and emitted 790 fewer player
boxes.

| Input | Precision, raw → filter | Recall, raw → filter | F1, raw → filter | Fixed F1 |
|---|---:|---:|---:|---:|
| 320×96 | 35.33 → 40.15 | 54.22 → 54.85 | 42.78 → 46.36 | 46.14 |
| 640×192 | 39.16 → 43.07 | 60.56 → 60.30 | 47.56 → 50.25 | 50.28 |

On one performance core of an i7-14700KF the median CPU cost was
10.02 µs/frame with 300 input boxes per frame.
At the 0.25 cutoff the median was 1.00 µs/frame with
16.0 boxes. These are medians of 31-pass medians per file,
covering both RGB settings in 36 full dumps and 12 short one-step Euler
dumps respectively. Timings include filter resets, matching and sorting.
They exclude inference, thresholding, restoring inputs and JSON I/O.

#### Reproducing the comparison

Set `OMNI_BOXES` to a new file for each clip when running the
[`color_feedback` benchmark](#feedback-in-omni-rollouts) with the same
model and settings. The file has separate runs with RGB feedback off
and on. Replay a dump through the CPU filter without a model or GPU.

```sh
OMNI_BOXES=raw.jsonl OMNI_FILTERED=filtered.jsonl \
  cargo bench -p folo-omni --bench forecast_boxes
python bench/forecast_boxes.py --width 320 --annotations boxes.parquet \
  --clip Q1_side_0-30 raw.jsonl filtered.jsonl --breakdown
```

Use a new `OMNI_FILTERED` path. Repeat `--clip NAME RAW FILTERED` for
the other five clips in one scorer invocation. Use Q1 then Q4, in time
order. Supply the matching width, add `--horizon 24` for longer files
or `--feedback` to score the trajectories with RGB feedback. The scorer
recovers the original F32 values before computing IoU, since the two
JSON writers can print different decimal representations. It requires Python 3.10+, DuckDB, NumPy and pycocotools.

For the operating point comparison, set `OMNI_BOX_CONF=0.25`
for the replay and add `--conf 0.25` to the scorer. Use the original
0.001 dump and a new output path. The scorer checks matching frame IDs,
first-step detections, output threshold and labeled track sets.

### Information-filter temporal box fusion (`kalman_fusion`)

To fuse current-frame observed detections `(b_obs, Sigma_obs)` (derived from 4-side DFL spread
`CalibratedDetection::box_std_px` via `GaussianBox::from_calibrated` or from detection confidence via
`GaussianBox::from_detection_confidence`) with world-imagined `FuturePyramid` anticipated detections
`(b_pred, Sigma_pred)` (with optional dynamics dispersion inflation via `GaussianBox::from_predicted_detection`),
`crates/folo-omni/src/uncertainty/kalman_fusion.rs` provides a `wasm32`-clean precision-weighted Gaussian
Information-Filter (`KalmanBoxFusionConfig`, `fuse_gaussian_box_pair`, `fuse_temporal_gaussian_boxes`,
`fuse_temporal_detections`):

```text
Lambda_obs  = Sigma_obs^{-1},   Lambda_pred = Sigma_pred^{-1}
Lambda_post = Lambda_obs + Lambda_pred
b_post      = Lambda_post^{-1} (Lambda_obs * b_obs + Lambda_pred * b_pred)
```

- **Mahalanobis chi-squared teleportation gating:** each candidate same-class pair computes the 4-DOF Mahalanobis
  squared innovation distance `d_M^2 = (b_obs - b_pred)^T (Sigma_obs + Sigma_pred)^{-1} (b_obs - b_pred)` and the
  closed-form diagonal 2-Wasserstein distance `W_2^2`. Pairs exceeding `tau_gate` (default `CHI2_4DOF_99 = 13.2767`,
  matching the 99% chi-squared quantile; `CHI2_4DOF_95` and `CHI2_4DOF_999` are also exported) are gated out so sudden
  genuine motion or teleportation is never smeared into a ghost midpoint box.
- **Occlusion coasting & positive-area preservation:** when `emit_unmatched_priors` is enabled (default `true`),
  unmatched anticipated priors whose decayed score meets `min_coast_score` coast through full occlusions with score
  multiplied by `occlusion_coast_score_decay` and variance inflated by `1 / occlusion_coast_score_decay`, and any
  extreme asymmetric per-side variance falls back cleanly to equalized axis precision so fused boxes always maintain
  strict positive area (`x1 < x2`, `y1 < y2`).

### Class-specific confidence in GPU inference

Use `NmsConfig::with_per_class_conf` to lower the threshold for a hard-to-see class while
keeping the default cutoff for other classes. For example, `NmsConfig::default().with_per_class_conf([(1, 0.14)].into())`
keeps the default 0.25 for classes other than class 1. These values illustrate the API. Choose
cutoffs on labeled validation data for the environment.

Single-label detection, reflex, temporal and future prediction can reuse GPU plans with
class-specific cutoffs. The shader extracts candidates at a shared lower bound. The host applies
the individual thresholds in the normal NMS or top-k order. Changing that lower bound selects
a different plan. Multi-label decoding, box fusion, score adjustments and unsupported cutoffs
(including zero) keep the reference path.

Without IoU fusion, plans can also reuse inclusive cutoffs. With IoU fusion, compact decoding uses
the same eligibility rules as the vision model. Inclusive cutoffs, nondefault exponents, very
small thresholds and soft or matrix suppression on the one-to-many head use reference scoring.
This preserves exact boundary decisions, including scores lifted by a small fusion exponent.
The exponent is validated even when the model has no IoU head.

Run `cargo bench -p folo-omni --bench omni_speed -- --reflex-thresholds`
to compare planned and eager execution.

### High-resolution tiled detection (`detect_image_tiled`)

To detect small objects in large frames (720p, 1080p, 4K) without stretching or losing detail to downsampling, call
`folo_omni::detect_image_tiled(&model, &image, &nms, iou_alpha, &tile_cfg)` (or the convenience method
`model.detect_image_tiled(&image, &nms, iou_alpha, &tile_cfg)` on either `FoloOmniModel` or `LatentOmniModel`):

```rust,ignore
use folo_omni::{OmniTileConfig, detect_image_tiled};
use folo_vision::nms::NmsConfig;

let tile_cfg = OmniTileConfig::for_model(model.config())
    .with_overlap(0.2, 0.2)
    .with_full_image(true)
    .with_batch_tiles(4);
let out = detect_image_tiled(&model, &frame_1080p, &NmsConfig::default(), 0.5, &tile_cfg)?;
// `out.detections` are merged and clipped to `[0, frame.width] x [0, frame.height]`.
```

- **Tile size & config serialization:** `OmniTileConfig` flattens `folo_vision::tile::TileConfig` (`tile_width`,
  `tile_height`, `overlap_x`, `overlap_y`, `full_image`, `tile_batch`, `merge_metric`, `merge_threshold`,
  `merge_fusion`, `class_agnostic`, `max_det`) alongside `pad_value` (default `114`). `OmniTileConfig::default()`
  inherits `TileConfig`'s fixed `640×640` tile size; prefer `OmniTileConfig::for_model(model.config())` so interior
  tiles match `model.config().image_size` 1:1 with zero resizing loss.
- **Aspect-preserving letterboxing, padding exclusion, and adaptive GPU batching:** Non-matching tiles and the optional
  full-frame global pass are letterboxed without distortion; padding-only candidates are excluded before per-view NMS,
  score rules and `max_det`, so the boxes of a tile do not depend on the others in its batch; boxes cut off at an edge
  between tiles are merged last, as in [folo-vision](VISION.md#tiled-inference-sahi), for which the `max_det` of
  `NmsConfig`, the limit per tile, should stay at 300 or more; oversized GPU chunks
  automatically split in half on GPU OOM or `wgpu` buffer-limit errors; and exact-size single-tile pixel images reuse
  `FoloOmniModel::detect_image` directly (`vision_plans` cached, `full_frame_included = false`).
- **Output & `wasm32` support:** `OmniTiledOutput` returns deterministically sorted detections in original-image pixel
  coordinates `[0, width] x [0, height]` (with `unmap_tile_detections` available as a standalone helper), the evaluated
  `tiles` grid, `tile_count`, `full_frame_included`, and `image_size`. On `wasm32-unknown-unknown`, CPU-resident models
  run synchronously while GPU (WebGPU) models return `OmniError::Invalid` because synchronous GPU readbacks are
  unsupported.

### Motion-guided adaptive high-resolution crops (`AdaptiveCropRunner`)

When small moving targets (such as balls or distant vehicles) shrink below a single P3 stride in full-frame video,
running full SAHI tiling every frame can be too expensive. `folo_omni::engine::adaptive_crop` pairs a strictly causal,
zero-steady-state-allocation motion proposer (`AdaptiveCropProposer`, `wasm32`-clean) with bounded batched crop
execution (`AdaptiveCropRunner`, reusing `tiled.rs` batch packing, GPU OOM chunk halving, and letterbox unmapping) and
full-frame-preserving merging (`merge_full_and_crop_detections`):

```rust,ignore
use folo_omni::{AdaptiveCropConfig, AdaptiveCropRunner};
use folo_vision::nms::NmsConfig;

let cfg = AdaptiveCropConfig::default()
    .with_max_crops(4)
    .with_crop_size([480, 480])
    .with_crop_classes(Some(vec![1]));
let mut runner = AdaptiveCropRunner::new(cfg)?;
let out = runner.run_on_frame(&model, &orig_frame, &full_frame_dets, &prev_tracks, &NmsConfig::default(), 0.5)?;
// `out.proposals.len() <= 4`, `out.detections` preserves full-frame large boxes while adding tiny crop hits.
```

- **Strictly causal bounded proposals (`<= max_crops` in `1..=16`):** Uses only frames `<= t` and track hints from
  `<= t - 1`. Downsamples RGB24 to strided integer BT.601 luma, computes two-frame (`|L_t - L_{t-1}|`) or three-frame
  minimum (`min(|L_t - L_{t-1}|, |L_t - L_{t-2}|)`) per-cell motion energy, subtracts a causal EMA background model to
  suppress stationary flickering, applies surround-contrast compactness boosting, places causal `TrackPrior` crops
  (clearing their inner-core residuals so motion crops cover distinct hotspots), selects `MotionSalience` crops via
  inner-core submodular max-coverage, and fills any remaining budget (or cold starts / static frames) round-robin via
  `SweepFallback`.
- **Full-frame large-object protection & interior-edge filtering:** `merge_full_and_crop_detections` drops large
  truncated boxes touching interior crop borders (`max(bw/cw, bh/ch) > crop_edge_max_frac`) while preserving tiny
  objects near interior crop borders and boxes at the true outer image border; deduplicates overlapping crops via
  class-aware `merge_tiled_detections`; and suppresses cropped fragments (`area(c) < full_frame_protect_area_ratio *
  area(f)` with `IoS(f, c) >= merge_threshold`) so higher-confidence partial crops never replace or shrink complete
  full-frame detections.
- **Dedicated subset crop detectors & decoupled overview ROI:** Attach a specialized crop detector via
  `AdaptiveCropRunner::with_class_remap` (or `folo omni detect --crop-model <PATH>`) to remap subset or
  reordered crop class tables (such as `["ball"]` → `["player", "ball"]`) cleanly into the primary model's
  class space before merging. On fixed cameras whose overview detector was trained on a sub-region,
  `--overview-roi X1,Y1,X2,Y2` crops only the primary overview pass and reprojects its boxes back into full
  source coordinates while `--adaptive-crops` searches the full source frame (`--crop-track-crops 0`
  disables track-prior crops for pure-motion ablations).

### Multi-scale & horizontal-flip Test-Time Augmentation (`detect_image_tta`)

To improve recall and box localization on unfamiliar real-world frames without retraining, call
`folo_omni::detect_image_tta(&model, &image, &nms, iou_alpha, &cfg)` over either `FoloOmniModel` or
`LatentOmniModel`:

```rust,ignore
use folo_omni::{OmniTtaConfig, detect_image_tta};
use folo_vision::nms::NmsConfig;

let cfg = OmniTtaConfig::default() // flip_lr=true, crop_scales=[1.0, 0.85], fusion_iou=0.55
    .with_min_view_votes(2);
let out = detect_image_tta(&model, &frame, &NmsConfig::default(), 0.5, &cfg)?;
```

- **Centered zoom crops & flip views:** Because `FoloOmniModel` operates on a fixed `RoPE2d` grid (`image_size`),
  multi-scale TTA extracts centered crops (`crop_scales` in `(0.25, 1.0]`), stretch-resizes (`ResizeMode::Stretch`)
  each view to `model.config().image_size`, and optionally mirrors each view horizontally (`flip_lr`). For directional
  classes (e.g. `left_arrow` ↔ `right_arrow`), set `flip_class_map` to an involution (`map[map[c]] == c`) so flipped
  detections, `nms.classes`, and `nms.per_class_conf` remap symmetrically.
- **Crop-visibility-aware Weighted Box Fusion:** `fuse_tta_views_with_crops` gives each view at most one geometric vote
  per cluster (its highest-scoring box), normalizes cluster confidence by the effective visible views covering the box
  (so border detections outside zoomed crops stay calibrated), caps `min_view_votes` per cluster to covering views, and
  discards interior-crop-edge truncated boxes when a full-frame view is active.
- **Single-view fast path & `wasm32`:** `OmniTtaConfig::single_view()` matches `detect_image` at native resolution
  after clipping boxes to `[0, W] x [0, H]` and sorting deterministically (`cmp_detection_desc`). On
  `wasm32-unknown-unknown`, CPU models are supported synchronously while GPU (WebGPU) models return
  `OmniError::Invalid`.

### `TemporalDetectEngine` (streaming predictive detection & anticipation)
Streams live frames through `FoloOmniModel` or `LatentOmniModel`, compiling hot streaming steps into split-stage
cached `folo_gpu::ForwardPlans::run_many` command lists (`detect_plans` for Stage 2 perception + predictive fusion +
in-plan `Tensor::detect_candidates`, plus `dynamics_plans` for Stage 1 action-transition prior and Stage 3 speculative
null-action anticipation, with decoder-skipping action transitions, velocity-skipping 1-step prior evaluation, and
batched `folo_gpu::download_many` readbacks). Splitting detection and dynamics plans eliminates plan-cache eviction when
interleaving `detect_next(Some)`, `detect_next(None)`, and `anticipate(&actions)` (monitored via `plan_replays()` /
`plan_refusal()` and `dynamics_plan_replays()` / `dynamics_plan_refusal()`). Maintains a fast 1-step deterministic
(`t = 0, z0 = 0`) action-conditioned world prior fused via `PredictiveFusionGate`. Exposes
`set_use_predictive_fusion(bool)` (and builder `with_predictive_fusion(bool)`) for clean A/B benchmarking,
`set_emit_reward_done(bool)` / `with_emit_reward_done(false)` (CLI `--no-reward-done`) to skip unused reward/done head
projection (**319.3 FPS** F16 with `fusion=ON, ant=ON`), `set_emit_anticipated(bool)` (CLI `--no-anticipate`) to skip
speculative null-action next-frame decoding (**464.4 FPS** F16 with `rd=OFF`), plus O(1)-forked multi-step
`anticipate(&actions)` returning `Vec<AnticipatedStep>` without mutating live stream state.

With `pixel_perception = true`, the d4 VAE and the perception encoder share one normalized RGB tensor
per observed frame. On GPU this saves a second upload. Only VAE latents enter the rolling context.
A one-frame context keeps the new latent directly. GPU plans encode the frame before replay.
Resets, scene cuts, reliability gating, ranking options and unsupported candidate decoding use the same
shared input during eager execution.

Clearing the pending detection prior with `set_pending_prior(None)` preserves recurrent memory
predicted for a passive observation, including when anticipation used sampled noise. Both execution
paths reject non-finite or overflowing rewards before advancing the stream.

Run `cargo bench -p folo-omni --bench temporal_stream` to compare eager and planned `detect_next`
on seeded Arena sequences at 256×256 and 512×288. The benchmark alternates action inputs with passive
observations, checks detections and final state before timing, then reports median milliseconds per frame
over nine pairs of runs in alternating order. Each run skips four warmup frames and times the next 24.
The seeded weights exercise inference and do not measure trained detection accuracy.

Both `TemporalDetectEngine` and `OmniReflexRunner` also support an opt-in streaming scene-cut auto-reset guard via
`with_scene_cut_guard(SceneCutGuardConfig::recommended())` / `set_scene_cut_guard(...)` (disabled by default, skipping
pixel reads and heap allocations for bit-identical outputs). Powered by `StreamCutGuard`
(`crates/folo-omni/src/engine/cut_guard.rs`), it scores consecutive RGB24 frames directly on CPU (normalised L1 delta,
3×16-bin RGB marginal histogram total-variation distance, deterministic 8-frame rolling median adaptive ratio,
`min_shot_len` flash cooldown, and optional `reset_on_resolution_change`) with zero GPU syncs and transactional
`evaluate`/`commit` safety. When a hard cut triggers, temporal state (`context`, `memory`, `pending_prior`, `prev_n3`,
cached reflex priors) is cleared before the post-cut frame executes (taking the shared eager cold-start path on the cut
frame on `TemporalDetectEngine`, while subsequent frames resume GPU `ForwardPlans` replays) so its output matches a
freshly `reset()` engine bit-for-bit; `OmniReflexRunner` also supports switching to a matching-resolution model across
resolution boundaries (whereas `TemporalDetectEngine` rejects frames whose resolution differs from its bound model) and
provides `observe_external_frame(&frame)` for dual-rate System-2 → System-1 handoffs without spurious cuts on the next
reflex tick. Inspect events via `last_scene_cut()` and `scene_cut_count()`.

#### Strictly causal temporal confidence accumulation (`temporal_confidence`)
`TemporalDetectEngine` also supports an opt-in, strictly causal (frame `t` depends only on observations `<= t`),
`wasm32`-clean, zero-`unsafe` host-side confidence filter (`TemporalConfidenceFilter`,
`crates/folo-omni/src/engine/temporal_confidence/`) attached via
`with_temporal_confidence(TemporalConfidenceConfig::recommended())` or `set_temporal_confidence(...)` (and on the CLI
via `folo omni detect --temporal-confidence`). Disabled by default (`None` / `enabled = false`) for bit-identical
outputs and zero GPU syncs or `ForwardPlans` invalidation.

- **Motion- and stationary-gated Bayesian log-odds & hysteresis:** maintains per-class constant-velocity tracks in
  `f64` with score-aware greedy association (`min_assoc_conf`, `assoc_cost_score_weight`, `spawn_conf`) so sub-threshold
  clutter cannot hijack active tracks. Matched moving tracks combine positive prior log-odds carry (`prior_decay`),
  weighted observation log-odds (`obs_weight * logit(clamp(score))`), and proximity continuity boost
  (`continuity_gain * (1 - dist / gate)`) while subtracting `tentative_penalty` until confirmation (`min_confirm_hits`
  or `strong_confirm_score`). With `require_motion_for_boost = true` (default), small stationary-eligible objects must
  actually move beyond `stationary_radius` (`d_pos > stationary_radius`) to receive prior carry, continuity boost, or
  hit confirmation — preventing zero-displacement distractors from peaking during grace frames. Unmatched tracks coast
  up to `max_coast_frames` with decaying log-odds and expanding kinematic gates (`base_radius_frac + gap *
  gap_radius_frac`).
- **Area-gated stationary-distractor suppression & scope:** checks a bounded rolling history ring (`stationary_window`,
  strictly frames `<= t - 1`, committed only after scoring frame `t`) for same-class repeats within
  `stationary_radius_frac * max(W, H)`. Excess repeats beyond `stationary_grace` incur a capped log-odds penalty, gate
  off both prior carry and continuity boost, block track hijacking (`repeats <= stationary_grace + 1`), and retire the
  stationary track. Only detections satisfying `box_area / (W * H) <= stationary_max_area_frac` (default `Some(0.0005)`)
  receive or accumulate stationary penalties, exempting normal/large stationary objects (e.g. standing players or parked
  vehicles) without hardcoding class names; optional `max_area_frac` and `target_classes` can additionally scope the
  entire filter to small objects or selected classes while passing all other detections through bit-identically.
- **Causal track hints, closed-loop adaptive cropping & clean resets:** `TemporalConfidenceFilter::active_predictions()`
  (exposed on the engine as `temporal_confidence_predictions()` in model input coordinates `image_size`) returns
  deterministic 1-step-ahead `PredictedTrackHint` centers for confirmed tracks that have demonstrated frame-to-frame
  motion (`d_pos > stationary_radius`, excluding stationary or single-frame zero-velocity objects). On
  `TemporalDetectEngine` standalone, the filter runs in model input coordinates before `OmniTracker` / persistence
  updates and `unmap_detections`, resetting automatically on `TemporalDetectEngine::reset()`, automatic `StreamCutGuard`
  scene cuts, and input resolution changes. When `folo omni detect` combines `--temporal-confidence` with
  `--adaptive-crops K`, the filter runs post-merge in full source-frame pixel coordinates (auto-scoping
  `target_classes` to `--crop-classes` or strict-subset `--crop-model` classes so large overview classes stay untouched,
  keeping overview detections gated at `--conf` before merge and crop candidates reachable down to `min(--crop-conf,
  0.05)` before post-filter `--crop-conf` / `--conf` provenance cutoffs), feeds its confirmed moving
  `active_predictions()` back into `AdaptiveCropRunner` as strictly causal frame `t + 1` track-prior crop hints
  (excluding stationary distractors), and resets cleanly on clip boundaries, source scene cuts, and source resolution
  changes.

### `BatchedOmniRolloutEngine` (parallel counterfactual branches)
Evaluates `B` counterfactual action trajectories in a single batched GPU pass with `ForwardPlans::run_many`, Common
Random Numbers (`BatchedNoiseMode::Shared`, default) or independent noise, cached `prev_n3` propagated across both
`step_batch` and on-device `select_branches(&indices)`, opt-in `BatchedPriorMode::FuturePyramidReuse` (reusing the
previous step's `FuturePyramid` directly as the next-step object prior with O(1) `storage_write_epoch`-cached weight
signatures — reaching **5,929 br/s** F16 at `B = 16`, **2.80×** over the pre-Tensor-Core `2,117 br/s` baseline and
**1.25×** over same-table F16 `FullEncode` `4,744 br/s`), pixel-skipping
`step_batch_latents()`, and single-pass batched `decode_branch_detections()` directly from `FuturePyramid` (zero pixel
decode).

### Variance-reduced diverse multi-future sampling (`diverse_rollout`)
When real-time compute budgets restrict multi-future forecasting to small ensembles (`K = 4` or `K = 8`), i.i.d.
Gaussian draws (`z_k ~ N(0, I)`) suffer small-sample Monte-Carlo clumping. `sample_diverse_noise` and
`sample_diverse_futures` (`crates/folo-omni/src/engine/diverse_rollout.rs`, pure IEEE arithmetic with zero `libm` and
zero `unsafe`; standalone noise generation and CPU rollouts work on `wasm32`, while browser WebGPU rejects synchronous
readback) inject structured variance-reduced initial noise `[K, C_z, H_op, W_op]` and roll out all `K` trajectories in
a single batched pass per horizon step on CPU or native GPU with zero model weight changes (note that variance reduction
depends on the measured functional: antithetic pairing reduces variance for odd, monotonic, and many smooth nonlinear
functionals, whereas purely even functionals such as `z_0^2` do not benefit):

- **`DiverseNoiseStrategy::Independent`**: standard i.i.d. `N(0, I)` baseline.
- **`DiverseNoiseStrategy::Antithetic`**: exact negated pairs `(z, -z)` (with an independent final draw when `K` is
  odd), giving exact zero sample mean across branches for even `K`.
- **`DiverseNoiseStrategy::Orthogonal`**: two-pass Modified Gram-Schmidt orthonormalization in `f64` across blocks of
  up to `D = C * H * W` rows, rescaling each orthonormal direction by the original finite Gaussian vector's L2 norm
  `||g_k||_2` so every branch preserves marginal `N(0, I)` radial statistics in exact arithmetic (subject to float
  rounding and degenerate-direction fallbacks) while any two branches in the same block satisfy `cos(z_i, z_j) == 0`.
- **`DiverseNoiseStrategy::AntitheticOrthogonal`** *(default in `DiverseFutureConfig`)*: generates `m = K.div_ceil(2)`
  blockwise orthogonal Gaussian vectors via `Orthogonal` and pairs each `v_i` with `-v_i` to fill `K` slots — achieving
  both exact zero sample mean for even `K` and orthogonality across distinct pairs within each block of up to `D` base
  vectors.

`sample_diverse_futures` works uniformly over both `FoloOmniModel` and `LatentOmniModel`, supports passive unconditioned
rollouts (`actions = None`, using the model's null action token) and action-conditioned rollouts (`actions = Some(...)`),
shares `B = 1` root perception on step 0, carries `prev_n3` and optional `SpatialMemoryCell` state across `horizon`,
decodes all `K` branches' detections from `FuturePyramid` in one batched pass (skipping pixel decode unless
`decode_frames = true`), and reports `DiverseFutureMetrics` (`mean_pairwise_l2`, `mean_noise_abs_cosine`, and
`box_centroid_dispersion`).

### `OmniPlanner` & `ObjectAwareBranchScorer` (Object-Aware & Policy-Guided GPU MPC)
Layers all four MPC search algorithms (`PlannerKind::{Exhaustive, BeamSearch, Cem, Mppi}`) directly over
`BatchedOmniRolloutEngine` with discounted survival-weighted accumulation, receding-horizon warm-start shifting,
zero-shot goal switching via `set_objectives()` (changing goals without touching model weights), automatic fast-path
skipping of `decode_future_head` when only `NeuralReward` is active, opt-in `fast_future_prior` (`--fast-future-prior`)
and `fast_future_rl_features` (`--fast-future-rl`, extracting RL features straight from `FuturePyramid` with zero pixel
re-encoding for both `LegacyPool` and `GeoSpatial` policies), optional terminal `WorldValueHead` or `OmniActorCritic`
(`V`-critic or `Q`-critic) value bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`), opt-in **Quasi-Monte-Carlo
(randomized Halton) action sampling** (`OmniPlannerConfig::with_qmc_sampling(true)`, default `false` and omitted on
serde for bit-exact backward compatibility — using prime-base radical-inverse Halton sequences with Cranley-Patterson
random shift and Acklam inverse-normal CDF mapping for continuous `Cem` and `Mppi` to reduce planning variance at the
same rollout budget), TD-MPC2 policy-guided
candidate proposals (`policy_prior_fraction`, default `0.25` when an `OmniActorCritic` is attached), and policy-prior
`BeamSearch` guidance (`policy_prior_weight * log_pi(a | s)`, default `0.15`).

**When the search waits for the GPU.** A blocking readback drains the queue, so the planner reads scores only when
a decision needs them. Rewards, done logits and candidate boxes of an open-loop rollout stay on the device and share
one `download_many` with the terminal critic ([`deferred.rs`](../crates/folo-omni/src/planner/deferred.rs)). The queue
holds 16 batched steps or about 64 MiB of candidates and is emptied before the step that would exceed that. So CEM and
MPPI wait once for a candidate set of up to 16 batched steps, counted across its chunks and action repeats, and once
more for every further 16. Beam search waits at least once per level, and a prefix-sharing search at least once per
batch of tree children. A policy-guided rollout also waits for the actor at each step, because the next action depends on
it. NMS and objective scoring then run on the CPU in the original order, and only the running returns are kept. A
non-finite score can surface after later steps have run, but the search still fails, restores the previous rollout state
and keeps its warm start.

**Exhaustive search shares prefixes.** Under shared noise a state depends only on the actions that led to it, so
`Exhaustive` rolls out each distinct prefix once. Four actions over three steps take `4 + 16 + 64 = 84` branch steps, not
`3 × 64 = 192`. Independent noise still rolls out every full sequence, and so does a search over one step or one that
fits in one batch.

A group of branches with one parent is encoded once at batch size one, as in beam search. GPU kernels can round
differently at another batch size, so the returns of such a group can differ slightly from full rollouts. The largest
differences measured so far are `1.6e-5` in F16 and `3.6e-7` in F32. They are observations, not a guaranteed bound.

### Unsupervised test-time venue adaptation (`venue_adapt`)
Because `FoloOmniModel`, `LatentOmniModel`, and `WorldVae` use pure `GroupNorm` (zero `BatchNorm2d` layers), adapting
to unseen lighting, camera white balance, exposure, or visual domain shift with **zero labeled frames** uses two
GroupNorm-native, `wasm32`-clean utilities in `crates/folo-omni/src/engine/venue_adapt/`:

- **Zero-backprop photometric calibration (`VenueColorProfile`, `VenueColorCalibrator`):**
  `VenueColorProfile::from_frames(&frames)` computes exact per-channel RGB `(mean, std)` in `[0.0, 1.0]` using a
  256-bin integer histogram and two-pass `f64` statistics (pure IEEE arithmetic + `f64::sqrt`, zero `libm`).
  `VenueColorCalibrator::fit(source, target_frames, blend_alpha, max_gain)` aligns target venue frames toward `source`
  with Bayesian shrinkage `blend_alpha in (0.0, 1.0]`, gain clamping to `[1.0 / max_gain, max_gain]`, and safe unit-gain
  handling on flat channels (`std < 1e-3`). `apply()` / `apply_all()` run a precomputed `3 × 256` `u8` LUT in
  `O(pixels)` with zero weight mutation and zero GPU syncs.
- **GroupNorm-affine entropy adaptation (`VenueAdaptConfig`, `NormAffineSnapshot`, `VenueAdaptReport`, `adapt_group_norm_affine`):**
  takes `&mut M` (preventing concurrent inference/adaptation races) and adapts **only** targeted `GroupNorm` affine
  `.weight` and `.bias` parameters (`encoder.*` and `neck.*` by default, or also reachable encoder/bottleneck
  `dynamics.down.*` and `dynamics.mid.*` layers when `adapt_dynamics = true`, excluding decoder `dynamics.up.*` and
  `dynamics.out_norm`; `< 0.5%` of weights, 100% `.folo` spec-1 compatible) over unlabeled frames via clipped F32 SGD
  (`with_grad` + `with_autocast(false)`, maintaining F32 master copies for F16 weights). The objective minimizes
  confidence-weighted binary Shannon entropy `-p ln(p) - (1 - p) ln(1 - p)` (`p = sigmoid(cls_logits)` clamped to
  `[1e-6, 1 - 1e-6]` with explicit non-finite logit guarding and batch-size-invariant dataset entropy reporting,
  weighted by `clamp(p_det / min_conf_margin, 0, 1)` when `min_conf_margin > 0`) plus an EATA-style L2 anchor term
  `anchor_l2 * sum ||theta - theta_0||^2` toward the source `GroupNorm` weights. All non-target parameters (every
  `Conv2d`, `Linear`, `detect_head`, bridge, dynamics decoder, and `WorldVae` in latent mode, where frames are encoded
  once under `no_grad()`) remain bit-identical. `NormAffineSnapshot::capture` / `restore` snapshot and restore targeted
  `GroupNorm` affine tensors directly on device with zero host readback and pre-write writability checks; any error or
  non-finite loss/gradient/parameter rolls back weights, `requires_grad` flags, and `train`/`eval` mode transactionally.
  On `wasm32-unknown-unknown`, `adapt_group_norm_affine` runs directly on CPU models and rejects WebGPU models (which
  do not support synchronous scalar readbacks).

### Native DreamerV3 / TD-MPC2 Imagination Actor-Critic RL (`folo_omni::rl`)
`crates/folo-omni/src/rl/` trains an object- and memory-aware Actor-Critic (`OmniActorCritic`) directly inside
`FoloOmniModel` / `LatentOmniModel` imagination rollouts (`BatchedOmniRolloutEngine`).

The trainer with `use_future_pyramid_features = false` and policy-guided `OmniPlanner` rollouts with
`fast_future_rl_features = false` (the default) share one encoding of each intermediate frame between the
policy and the next dynamics step
([`policy.rs`](../crates/folo-omni/src/engine/batched/policy.rs)). This applies to frozen pixel-space
`FoloOmniModel` rollouts with `FullEncode` and an object prior, on CPU F32 and on native GPUs. On a GPU
the shared pass is one recorded plan. Policy features are pooled with the updated memory, and only the
prepared prior and the exact P3 needed for motion are kept while the next action is sampled. Root policy
features come from replay. The final frame supplies bootstrap and optional curiosity features without
preparing another dynamics prior.

Predicted rewards, done logits, candidate boxes, curiosity, target critic values and the bootstrap values of
the offline critic batch share one download after a horizon of up to 16 steps, or about 64 MiB of candidates.
A longer horizon adds a download for each full queue. Sampled actions are still read at each step, with one
download for the mean and spread of a continuous policy. Logged value traces go through the target critic in
chunks of 1,024 frames. Every chunk is uploaded and encoded before the shared download, so long episodes queue
several chunks at once.

Each critic and actor step waits for the GPU once: its loss, its reported value or entropy and the finite
check of its gradients share one download, and its graph is freed as the backward pass consumes it. A step
whose loss or gradients are not finite is still skipped. Q critics evaluate the rollout policy once per
iteration and share it between the critic and actor steps. On a GPU, `use_future_pyramid_features = true`
records the feature pooling as one plan and replays it.

For batch size `B` and horizon `H`, sharing reduces full perception rows per iteration from
`2 × B × H` to `B × (H + 1)`, excluding the unchanged reset P3 pass. Horizon one saves no work.
The SOTA preset already takes policy features from the future pyramid.

- **Shared perception & memory features (`OmniRlFeatures`, `OmniRlFeatureMode`):** supports `LegacyPool` (global
  GAP/GMP pooling over `n3`, `s3`, `|delta_n3|`, `n5`, and optional `memory`) and SOTA **`GeoSpatial`** (default in
  `OmniActorCriticConfig::sota_for_model`, CLI `--feature-mode geospatial`), which adds **squared-saliency mass-gated
  spatial moments** (`s3^2 / (sum(s3^2) + eps)`) for 2-D `(x, y)` centroids and spreads per class saliency channel,
  spatial quadrant pooling, signed motion dipole coordinates, and pairwise relational geometry directly from
  `OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or `FuturePyramid` (enabling zero-re-encode
  `fast_future_rl_features` inside `OmniPlanner` and `collect_env_episodes`).
- **Actor, `SimNorm` & Twin/Ensemble Distributional Critics (`V`-Critic or `Q`-Critic):** `OmniPolicyHead` (LayerNorm +
  SiLU MLP with optional TD-MPC2 **`SimNorm`** simplicial latent normalization `simnorm_groups = 8`, small-gain output
  init, DreamerV3 `unimix` categorical or bounded tanh-Gaussian with exact Jacobian log-prob) paired with either
  state-value `V(s)` or action-value **`OmniQCriticEnsemble`** (`Q(s, a)`, default in `sota_for_model`, CLI
  `--q-critic`) `SymlogTwoHot` distributional critics (`Min` or `Mean` aggregation, zero-init output layers) and
  slow-EMA target critics. `OmniActorCriticConfig::sota_for_model` defaults to **65-bin** `SymlogTwoHot`
  (`DEFAULT_RL_SOTA_TWOHOT_BINS = 65`) for rapid critic convergence in short imagination budgets while keeping legacy
  `for_model` at 255 bins.
- **SOTA Imagination Trainer & Dyna collection (`OmniRlTrainer`, `OmniRlTrainConfig::sota()`, native CPU/GPU/AMP):**
  rolls out `B` parallel imagined trajectories of length `H`, scores steps via neural rewards and/or zero-shot
  `OmniPlanObjective`s, computes survival-weighted TD(λ) returns with DreamerV3 5th/95th percentile `ReturnNormalizer`,
  supports **exact discrete Expected-Q** actor gradients (`expected_q_actor_loss`), **PPO clipped surrogate** updates,
  **critic-ensemble epistemic disagreement curiosity** (`curiosity_beta * std_k(V_k(s))`) intrinsic exploration bonuses,
  **Prioritized Experience Replay (PER)**, optional **MPC policy distillation**
  from `OmniPlanner`, slow-target critic regularization + optional offline real-dataset TD(λ) grounding
  (`offline_critic_weight`), optional behavior-cloning anchor (`bc_weight`), fast SOTA LRs (`critic_lr = 2e-3`,
  `actor_lr = 5e-4`, `critic_ema_tau = 0.05`), and Dyna-style online rollouts via `collect_env_episodes` (Actor or
  Policy-Guided `OmniPlanner` across all three feature layouts).
- **CPU actor initialization.** For a short experiment on a small replay buffer, use
  `OmniRlTrainer::new_with_calibrated_actor` in place of `new`. It measures each feature over
  the training frames and folds centering and scaling into the new actor’s first linear layer.
  The scale is the population standard deviation with a floor of `max(0.001, abs(mean) / 32)`.
  This limits rounding error for nearly constant features. Calibration never reads evaluation
  frames, action labels or rewards. The actor still accepts ordinary features during optimization
  and deployment. This option requires a CPU F32 model and leaves critic initialization unchanged.
- **Real replay.** The trainer encodes each recorded frame once when adding an episode. It reuses the
  same features for motion and optional object scoring. A transition at `t` uses the action at `t`
  and scores the frame at `t + 1`. For logged actions the Q critics use one-step Expected SARSA,
  `r + gamma * sum_a pi(a|s') Q_target(s', a)`, with one batch of successor states per update.
  True terminals use `r` alone. Time limits keep the bootstrap. State-value critics use the configured
  TD(λ) trace within each episode. They evaluate the suffix from the earliest sampled step in
  each episode, packing those frames into shared critic batches before computing each trace.
- **Offline action values.** When a teacher can score every discrete action in each state, use
  `OmniActorCritic::distill_action_values(&features, &values, temperature, weights)` to warm-start a
  Q policy. Pass `[B, D]` features and a finite `[B, A]` table in reward units on the model device.
  Each row must cover the whole action space in checkpoint order. A logged choice and reward alone
  give no information about untried actions. Use the existing behavior cloning or offline TD path
  for those logs. Never fill the unknown columns with zeros.
  - The method returns two differentiable losses. The actor learns the distribution
    `softmax(values / temperature)`. Each live critic learns a symlog two-hot target for each action,
    averaged across actions and ensemble members. Choose a positive temperature in reward units.
  - Optional finite, nonnegative weights of shape `[B]` multiply each example before the batch mean.
    Validate returns and weights when preparing data. The teacher and weights are detached, while
    gradients can reach the feature extractor. Detach features for a frozen encoder. Combine the
    losses, step the live actor and critics, then call `ema_update_targets` for the slow critics.
  - If you train on standardized features, fit the means and positive, floored scales **only on
    training episodes**. On CPU in F32, call `with_folded_input_normalization(&mean, &std)` once
    before export. It returns an independent copy with each first projection changed to
    `W' = W / std` (columnwise) and `b' = b - W' mean`. The copy accepts raw features in the
    existing checkpoint format. Export rejects nonfinite coefficients and checks each first
    projection at the training mean for F32 cancellation (tolerance `1e-4 * (1 + |bias|)`).
    This is a spot check. Compare the two policies on representative inputs at deployment
    precision, especially before using F16, where a folded weight or bias can overflow. Keep
    the original model and statistics to continue training or to normalize inputs explicitly.
- **Unified `.folo` persistence (`folo.task = "omni-rl"`):** `wasm32`-clean byte IO (`write_omni_actor_critic_to_bytes`
  / `load_omni_actor_critic_from_bytes`) and native atomic save/load/inspect persisting live actor, live `V`/`Q`
  critics, slow-EMA target critics, `feature_mode`, `simnorm_groups`, `twohot` bin config, `ActionSpace`, and
  `ReturnNormalizer` state (also loadable directly in browser `FoloOmni` via `loadPolicyFromBytes`, backed by Rust
  `OmniRuntime::load_policy_from_bytes`).

`ObjectAwareBranchScorer` validates class names up front and scores all five `folo_api::OmniPlanObjective` variants
deterministically in `f64`:

| `OmniPlanObjective` variant | CLI `--objective` spec | scoring rule per imagined step |
|---|---|---|
| `NeuralReward { weight }` | `neural-reward[:weight]` | `weight * reward` from `OmniRewardDoneHead` (skips `decode_future_head` if no object objective is active) |
| `Approach { actor_class, target_class, weight }` | `approach:<actor>:<target>[:weight]` | `weight * (1 - dist / sqrt(2))` between highest-score actor and nearest target in normalized `[0, 1]` centers |
| `Avoid { actor_class, hazard_class, min_dist_norm, penalty }` | `avoid:<actor>:<target>[:weight\|<min_dist>:<penalty>]` | `-abs(penalty) * ((min_dist_norm - dist) / min_dist_norm)` for every hazard within `min_dist_norm` of the actor |
| `AlignAxis { actor_class, target_class, axis, weight }` | `align-axis:<actor>:<target>:<x\|y>[:weight]` | `weight * (1 - abs(actor_coord - target_coord))` along `x` or `y` |
| `KeepVisible { class_name, bonus }` | `keep-visible:<class>[:bonus]` | `+bonus` whenever at least one instance of `class_name` is detected |
| *(planner survival penalty)* | `survive[:weight]` | CLI shorthand adding `weight` (default `1.0`) to `terminal_penalty` on predicted `done_prob` |

### Ranking actions from the same state

Use `folo omni rl-train --ranked` with a trained detector when the right action depends on nearby objects.
For example, an actor chasing a target can compare going left, going right and waiting from the same frame.

```sh
folo omni rl-train --ranked --weights ./runs/arena-omni/weights/best.folo --dataset ./arena-omni \
  --output ./runs/arena-omni/ranked.folo --iterations 200 --amp \
  --objective neural-reward --objective approach:player:star:0.55 --objective avoid:player:obstacle:0.16:0.25
```

In Rust, pair `OmniActorCriticConfig::ranked_for_model` with `OmniRlTrainConfig::ranked_for_model`.
For either action space, the preset uses a 128-wide actor, 48 branches, two imagined steps and discount 0.95.
The batch size must be a multiple of the group size. Each sampled state gets one replay
priority, the mean absolute TD error across its branches.

**Discrete actions.** Each group tries three distinct first actions drawn uniformly without
replacement, or both actions for a binary policy. The default batch covers 16 states in a game
with at least three actions. The actor uses Q critics and an imitation weight of 0.1.
Use `--bc-weight 0` when the replay actions are unsuitable for imitation.
`OmniRlTrainConfig::ranked()` keeps these defaults.

**Continuous controls.** Use the same `--ranked` flag with continuous weights and replay. The
default batch covers 24 states. For each state, draw one standard normal vector `z` and try the
two controls `u± = μ ± σ z` before applying tanh and mapping to the action bounds. Both samples
have the policy's usual Gaussian distribution. Each pair tests opposite changes from the same
mean, even when the controls have asymmetric bounds. The preset uses state-value critics and
defaults to no imitation. Set `--bc-weight` explicitly to imitate the recorded actions.

**How the comparison works.** After the first action, each branch follows the actor. Branches
share world noise. At each later step, siblings use the same random quantile for discrete
actions or the same standard normal vector for continuous controls. Each branch applies that
draw to its own policy distribution.
For branch `i`, let `G_i` be its discounted sum of predicted rewards, weighted by the probability of
reaching each step. Only the configured objectives enter the comparison. We compute the labels
before adding any exploration bonus, so critic disagreement cannot break a tie. The critic
update keeps the curiosity bonus and its bootstrapped TD(λ) targets.

- Compute `a_i = max(G_i - mean(G), 0)` within a group. Normalize the positive values to sum to one.
- Let `d = max(G) - min(G)`. Weight the group by `d / (d + mean_batch(d) / 4)`. An exact tie gives
  zero comparison loss. An offset common to the group's returns or a positive rescaling of the
  whole batch leaves these labels unchanged.
- Minimize cross-entropy over first actions. For discrete actions use the policy conditioned
  on the sampled actions. For a continuous pair, use the two scores
  `log π_new(u_i | s) - log π_rollout(u_i | s)`. The shared transformation to bounded controls
  cancels in each log ratio. Both scores start at zero, so saturation near an action bound
  cannot favor one control before the update.
- Add 0.05 times the usual actor loss (Expected-Q for discrete actions, PPO by default for
  continuous controls), including its entropy term, plus any configured imitation losses.

**What the actor sees.** `--feature-mode relations` selects `OmniRlFeatureMode::ObjectRelations`.
It keeps each class's position, spread and four quadrant means. The class map uses all three
detector levels. This matters for objects such as a wide paddle that may disappear at stride 8.
Starting at the coarsest level, upsample by nearest neighbor, multiply by
`0.5 × 0.01 / (0.01 + peak_fine)` per class, and take the maximum with the next finer map.
Halving the score compensates for copying a cell four times before squaring. The remaining factor
keeps a confident fine location from being diluted by coarser evidence.

To estimate the direction from class `i` to `j`, weight each location `x` on the normalized
`[-1, 1]` grid by `s_j(x)^2 / (0.08 + ||x - center_i||²)^2`. Take the weighted mean displacement
from `center_i`. Combine that estimate with the negated reverse direction. Weight each anchor
by `1 / (0.02 + variance_x + variance_y)`
so a scattered class has less influence as an anchor. Let `g_i = max(s_i) / (max(s_i) + 0.1)` and
`r` be the length of the combined displacement. The policy gets `3 g_i g_j (dx, dy, r) / (0.1 + r)`
for every pair among the first 12 classes. Four classes give 50 inputs. The layout omits backbone,
motion and memory pools. It depends on useful class maps and can lose information when velocity
or background cues matter.

The checkpoint stores the layout as `object_relations` in the existing v2 policy format. Load it with
a build that supports that layout. The ranking objective is training-only. Pass `--ranked` again to
continue ranking with `--resume`. The saved policy can act greedily without any rollouts.

For greedy control use `OmniActorCritic::select_action` or `select_actions_batched` with
`greedy = true`. To run the same actor alongside detection, call
`OmniReflexRunner::set_actor_only(true)` before stepping the runner. This skips the critics and
returns discrete log probabilities or continuous tanh means in `policy_scores`, with
`is_q_values = false` and no `state_value`. For discrete actions, take the highest score.

The default runner evaluates the critic. With Q critics it returns action values instead
(`is_q_values = true`). Their argmax can differ from the actor's choice because only the actor
learns the ranking objective. Call `set_actor_only(false)` to restore the default.

**Measure the policy.** Run `cargo bench -p folo-omni --bench omni_rl -- arena /path/to/arena-nano.folo`
on an AMP-capable GPU. The benchmark also accepts `breakout` and `pong`. Supply a matching 64×64 pixel
world with four context frames and no recurrent memory. The model selects the action space. The
benchmark generates mixed-policy replay, trains both controllers with the same rollout budget and
reports real episode returns as JSON.
Evaluation uses 256 fresh starts with three common warm-up actions and up to 48 scored decisions.
The controller receives only pixels. Environment rewards determine the score.

In a discrete run on an RTX 4080 SUPER (optimized dev build, AMP and tensor cores), each game had one
frozen Nano world trained for 12 epochs with the joint objective. Four policy seeds shared the same
256 evaluation starts (seed `1947421`). The baseline used `GeoSpatial`, SimNorm-8 and Expected-Q. Both methods had the
same 128-unit width, 200 updates, 48 branches, two steps, 0.1 imitation weight, mixed replay with
`expert_prob = 0.45`, and task-specific object objectives alongside neural reward.

| Game | Uniform random | Matched baseline | Ranked | Scripted expert |
| --- | ---: | ---: | ---: | ---: |
| Arena | 0.43 | 0.28 | **4.14** | 4.61 |
| Breakout | 0.68 | 0.90 | **2.59** | 2.80 |
| Pong | −0.89 | −1.40 | **2.00** | 2.00 |

Values are mean episode returns. The scripted expert sees simulator state. Ranking and the new
feature layout changed together, and the gains held for each of the four controller seeds. The
test does not measure variation across world models. Median training time per 200 updates was
17.2–19.3 s across games and methods, excluding preparation and evaluation.

For continuous controls we trained a separate world per game with the same setup. Both actors
used PPO, state-value critics and zero imitation weight. The baseline kept `GeoSpatial` with
SimNorm-8. The ranked actor used mirrored pairs and `ObjectRelations` without SimNorm. Four
controller seeds shared 256 starts (seed `8397177`). The replay still included expert actions.

| Game | Uniform random | Matched PPO | Mirrored pairs | Scripted expert |
| --- | ---: | ---: | ---: | ---: |
| Arena | 0.36 | 0.28 | **4.45** | 4.73 |
| Breakout | 0.58 | 0.99 | **2.57** | 2.87 |
| Pong | −0.83 | −1.39 | **2.00** | 2.00 |

The mean return improved for all 12 game and controller seed combinations. As in the discrete
comparison, this measures the combined effect of the loss and representation on a fixed world
per game. It does not isolate the benefit of pairing alone.

### Fit an actor from recorded motion and rewards

When random play sometimes succeeds, even a failed attempt tells you what an action moves. For
example, a paddle can miss the ball and still travel in the direction requested. The native
`OmniActorCritic::fit_from_motion` method estimates which relative positions predict high returns
and which actions move objects toward those positions. It fits a greedy policy in one pass through
replay. It needs neither a reward head nor a hand-written object objective.

With a trained world and a replay dataset that includes rewards, fit and save a policy directly.

```sh
folo omni rl-fit --weights ./runs/arena-omni/weights/best.folo --dataset ./arena-omni \
  --output ./runs/arena-omni/motion.folo --device auto --json
```

For a latent world, include the matching `--vae`. Save the policy outside loose replay split
folders. The loader treats each subfolder of a split as an episode. The final record describes the input data,
the saved policy and the elapsed fit time. In Rust, use the following calls instead.

```rust
world.eval();
let policy = OmniActorCritic::fit_from_motion(&world, &dataset.train)?;
save_omni_actor_critic("actor.folo", &policy, dataset.train.action_space(), None)?;
```

Use the same world for inference. Choose greedy actions or call
`OmniReflexRunner::set_actor_only(true)`. The saved file is an ordinary v2 `ObjectRelations`
actor-critic with one hidden layer. The value head remains at its zero initialization.
The actor's scale and continuous exploration variance are uncalibrated for stochastic control.

**Requirements.** Use a frozen model with at least two detected classes, and at least two training
episodes with logged rewards. Include each discrete action or vary every continuous control
within trajectories. Supply the same action ordering and bounds used to train the world.
The fit returns an error if it cannot form a nonzero score. It processes one episode at a time
and retains episode summaries and a bounded sample of discrete transitions.

**How the fit works.** Use the class centers and pair features from
[the object layout](#ranking-actions-from-the-same-state), with pairs among the first 12 classes.
For each transition, use the features *before* the action. Accumulate the observed return
`G_t = reward_t + 0.84 G_(t+1)` backward, stopping at terminations, truncations and episode ends.

1. For each absolute pair feature `x` (horizontal, vertical or radial), let `v` be its variance.
   With global means and `N` transitions, each episode contributes
   `c_e = sum_e((x - mean(x)) (G - mean(G))) / N`. Set `c = sum_e(c_e)`. Use the slope
   `b = c max(c² - sum_e(c_e²), 0) / ((v + 0.001) (1.15 v + 0.0015))`.
   Removing the terms where an episode multiplies itself favors agreement across trajectories.
   Compute centered moments and ignore agreement at floating-point roundoff so a constant
   return cannot turn into a preference when the scores are normalized.
2. Measure the change in each center coordinate, clipped to ±0.16 to limit jumps. Skip
   transitions ending in a reset. For discrete actions, subtract the overall mean change
   from the mean change under each action. For continuous controls, regress the change
   separately on each control scaled to `[-1, 1]`. Scale each coordinate's effects by
   `sqrt(clamp(explained_variance / (variance + 0.00001), 0, 1))`. Call the result `M`.
3. For each pair `i, j` and axis, multiply its signed relation by
   `(b_axis + b_radial) (M_j - M_i)`. Sum these contributions per action or control.
   Opposite hidden units encode the score using `SiLU(x) - SiLU(-x) = x`. Layer normalization
   applies a common positive scale. A discrete policy picks the highest score. A continuous
   policy applies tanh and maps to the recorded action bounds.

This estimates associations across the replay. Control variation can be within or between
trajectories. For example, one randomly assigned control per episode is valid. If a control
is always assigned on runs with a specific drift, the fit can mistake drift for the effect
of that control. Correlated controls and detection errors can also distort the estimate. The policy cannot infer velocity, remember a
previous frame, plan around a wall or identify an unseen outcome. Check performance on new
starts before using it for control.

**Tracking along one axis.** When a controller only moves horizontally, the
vertical approach of another object can dominate its radial distance. A high
return when that object is far away can then encourage the controller to move
sideways *away* from it. Fit the horizontal gap alone when replay identifies this
geometry. The same rule works with the axes swapped.

Use discrete actions or one continuous control, with at least 32 nonterminal
moves and at least four per action on average. For each coordinate, multiply
its explained variance by the squared reliability from step 2. One coordinate
must account for over 90% of the sum, with squared reliability above 1/3.
A different object must dominate perpendicular movement. Its variance in
step 2 must exceed twice the sum of the other perpendicular variances plus
a variance floor, `2 (sum_others + 0.00001)`.

For the gap along the controlled axis, require a nonzero slope and
`c² > 2 sum_e(c_e²)`. Use its sign and the controller's measured motion,
ignoring the other slopes and the apparent response of the tracked object.
The four-direction and reversal rules below take precedence. A moving
distractor can still mislead this fit.

**Sparse rewards at contact.** A collected object may reappear somewhere else
as soon as the reward arrives. Its average distance from the controlled object can
then be a weak guide to the next action. The replay fit looks for a jump in the
object's position at the time of the reward.

Use at least four discrete commands or two continuous controls. Among nonterminal
moves, require at least 32 observations, no negative rewards and at least two
positive rewards on at most a tenth of the moves. On each axis, one class must
account for over two thirds of the total explained variance weighted by squared
reliability. Require the same class on both axes and squared reliability above 0.1
on each. This identifies the object under control.

For each class, measure the length `d` of the clipped displacement and compare
the mean of `d / (0.04 + d)` on rewarded and unrewarded moves. The largest
difference must reach 1/3 and exceed 1.5 times the runner-up. The winning class
must differ from the controlled one. Require their measured separation to increase
on average at the reward. If the checks pass, direct the controlled object toward
that class. A different object that jumps at the same time can still mislead the fit.

For discrete commands, estimate momentum on each axis. Let `v` be the preceding
displacement (zero after a reset) and `u` the current displacement. Subtract the
means conditioned on the current action from both to give residuals `v′` and `u′`.
Estimate `ρ = clamp(sum(v′ u′) / (sum(v′²) + 0.00001 N), 0, 1)`. Use each action's
mean of `u − ρ v` minus its overall mean. This separates the command's effect from
motion carried into a turn. For two continuous controls, retain the estimates in
step 2. Divide each two-axis effect by its length with a floor of 70% of the largest
length. This keeps a nearly neutral command from becoming a full-strength one.
The single-axis, four-direction and reversal rules take precedence.

**Dense feedback on movement.** In a discrete replay, the sign of a reward can
identify a goal more clearly than the return at a fixed position. For example,
moving closer to an object may earn a small reward well before reaching it.

For each pair, measure the change in relative position `v` from the clipped center
shifts. Estimate the change in Manhattan distance per unit of motion as
`u = (sign(dx) vx + sign(dy) vy) / (0.01 + ‖v‖)`. Use the non-reset transitions to
correlate `u` with the sign of the immediate reward, adding `1e-5` to the variance of
`u`. Consider only the strongest pair, and only for absolute correlation above 0.5.

A second check asks whether one member of this pair has reliable controls. For
each direction, distinguish an active turn from continuing along the previous path.
Count movement on the dominant axis when its magnitude exceeds 0.01. A turn is a
move onto the other axis. The first step and any step after a reset or negligible
movement give no turn evidence.

For the `n` uses of an action, let `h` count moves in the candidate direction, `b`
moves in either direction on its axis, `m` opportunities to turn onto that axis
and `t` turns into the candidate direction. Discard directions with no hits.
Rank the actions by the product of three smoothed rates

```text
((h + 0.5) / (n + 2)) × ((b + 1) / (n + 2)) × ((t + 1) / (m + 2))
```

This favors commands with a consistent axis even when the object sometimes moves
backwards. Require distinct winners with at least three observations each. Across
the `N` uses of those four actions, require more than `N/4 + 3√(3N/16)` raw moves
in the corresponding direction. This is a selection heuristic. Correlated
observations and the choice of the winners limit its statistical interpretation.

If exactly one object passes, use these four unit directions as its effects,
give other controls zero movement and use the correlation as the pair's only
radial preference. Negative values favor getting closer. Reversal detection then
uses the fitted directions. All other cases retain the original fit. Directional
control can be a poor approximation for unequal speeds or several competing goals.

#### Learning when a movement reverses

Some actions behave differently depending on nearby objects. Snake, for example, can
ignore a requested turn and continue moving in the opposite direction. The fit looks for
this pattern in discrete replay. It receives no action names, object names or game rules.

Keep a uniform sample of up to 4,096 non-reset transitions. For each ordered pair, consider
moves where the action's usual direction for the first object points toward the second.
Use the dominant signed axis of each direction, skipping weak actions (at most 20% of
the largest response magnitude) and pair radii at most 0.05. Let `d` be the raw
displacement along that signed axis. First check the same command when the second object
lies in another direction. Require `sum(d) > 3 sqrt(sum(d²))` on those moves. This prevents
a slower rightward command from counting as a reversed leftward command just because
its mean displacement is below average. Pool the supported commands on moves toward
the second object and compute the margin
`(-sum(d) - 3 sqrt(sum(d²))) / count`. Keep only the pair with the largest positive margin.
This heuristic needs repeated evidence of motion in the opposite direction. Adjacent
transitions can be correlated.

When the dense feedback fit identifies four directions, the fit can share
evidence across them. This requires `sum(d) > 2 sqrt(sum(d²))` for each action
when the neighbor lies elsewhere and net reversed motion toward the neighbor
in at least three directions. Use all four directions for the same pooled margin
test. If the test passes, smooth an ambiguous direction with two observations
at the mean displacement of the other three. Only do this when it has actually
moved backwards and its nonnegative total satisfies `sum(d)² ≤ 2 sum(d²)`.
A slowdown alone cannot trigger the penalty. This assumes that the same turn
constraint can apply in different directions. It may fail for asymmetric dynamics.

When a pair passes this check, the fit adds ten hidden units to the saved actor. For each
of four signed axes `v`, use the pair displacement `z` and radius `r` to form
`v·z - r/2` and its negative. If `t` is the first projection after normalization, subtract
`0.5 SiLU(8t)` from the action score in units of the original gain. Weight each axis by
the positive part of its dot product with the action's usual unit direction. Only
supported directions with negative total displacement toward the neighbor after
any smoothing receive this penalty. The final two units apply a penalty of half the normalized radius to actions
without a clear direction.
The network runs through the same actor path at inference.

This reversal check leaves continuous controls and fits without a detected reversal unchanged.
The extra term models a single relation. It cannot prevent every collision, especially
when the object representing a constraint is poorly detected.

**Random-play results before the discrete movement corrections.** I trained a 64×64 Nano world for each game with RGB, box annotations,
actions and rewards. Each world used 200 training episodes and 20 validation episodes of random
play with a 0.2 chance to repeat the last action. Each episode lasted up to 32 steps. The actor fit
used only the training split. There was no imitation or task-specific objective.

I saved and reloaded each actor, then evaluated greedy pixel-only actions on 512 fresh starts
per game (seed `37191293`), with three common unscored moves and up to 48 scored decisions.
The table reports mean total reward in the real simulator. The scripted expert sees game state.
The size column excludes the world.

| Game | Uniform random | Fitted actor | Scripted expert | Policy file |
| --- | ---: | ---: | ---: | ---: |
| Arena | 0.41 | **4.38** | 4.57 | 31.0 KiB |
| Breakout | 0.75 | **2.52** | 2.73 | 14.2 KiB |
| Pong | −0.75 | **2.00** | 2.00 | 14.2 KiB |
| Snake | −0.96 | **−0.08** | 6.41 | 14.3 KiB |

Snake exposes a limitation. It can ignore a requested reversal and ends on a collision.
The original average motion estimate cannot anticipate that constraint. Each row
measures one fit with one world and replay dataset. Test on the intended task and detector.

With only the reversal correction, the fit identified one relation in Snake. With the same detector, replay
and 512 evaluation starts, mean return improved from −0.08 to 4.27. The actor averaged
4.01 apples per run, up from 0.83. Wall collisions fell from 492 to 124. Body collisions
rose from 12 to 52 as runs grew longer. Arena, Breakout and Pong produced byte-identical
policies with and without this check.

Repeating both replay generation and world training with two more seeds raised Snake
return from −0.94 to 1.94 and from −1.00 to 1.91. All three comparisons used the same
evaluation starts. In those two runs, the actor averaged about two apples per game.
The size of the gain depends on the world and the recorded trajectories.

**Adding the directional fit.** After selecting the rule on the first three worlds, I
generated three more recordings and trained a new Nano world on each. Each fit used
200 training episodes. I evaluated the saved actors on 512 new starts shared across
the three worlds (seed `63824519`), with the same warm-up and 48-move limit.

| Replay and world seed | Original | Reversal only | With learned directions | Mean apples, before → after directions |
| --- | ---: | ---: | ---: | ---: |
| 112319 | −0.90 | 2.22 | 3.99 | 2.25 → 3.80 |
| 81171 | −0.40 | 3.55 | 4.37 | 3.41 → 4.10 |
| 5007107 | −0.16 | 3.88 | 4.38 | 3.68 → 4.13 |

Mean return rose from 3.22 with reversal handling alone to 4.25. The gain was 1.03
(95% paired bootstrap interval 0.91 to 1.15). I averaged the three paired differences
for each start before resampling starts 5,000 times. This interval treats the three
worlds as fixed. Runs with no apples fell from 10.7% to 3.1% and wall collisions fell
from 19.7% to 17.0%. Body collisions rose from 18.9% to 20.1%.

### Control directly from a FOLO detector

A trained FOLO or FOLO2 detector can also supply the positions for the
[motion fit](#fit-an-actor-from-recorded-motion-and-rewards). On native builds,
`DetectorMotionPolicy` keeps both the class and box heads and fits a small greedy policy.
It needs frames, actions and rewards. No world model, box annotations on replay, critic
or optimizer steps are required.

```rust
use folo_nn::Module;
use folo_omni::DetectorMotionPolicy;
use folo_vision::model::Detector;

let model = Detector::open("arena.folo")?;
model.eval();
let policy = DetectorMotionPolicy::fit(&model, &dataset.train, &[0, 1, 2])?;
let bytes = serde_json::to_vec(&policy)?;
let saved: DetectorMotionPolicy = serde_json::from_slice(&bytes)?;
let actions = saved.actions(&model, &frames)?;
```

Select 2–12 distinct detector class indices. Keep the exact same detector weights alongside
the JSON. The policy checks image size, DFL margin, and the selected class indices and names,
but two compatible files can still produce different predictions. Use `action_space()` to
check the order and bounds against the live environment. Each RGB image can have its own size.
The detector sees the usual letterboxed input and the controller works in its coordinates.

Every one-to-many anchor votes at its **decoded center** with weight equal to the squared
class score, including IoU fusion when enabled. A class with peak score `p` gets confidence
`p / (p + 0.1)`. For a pair, measure each class from the other's centroid, weighting its
votes by `1 / (distance² + 0.08)²`. Blend the two estimates in the same direction, giving
more weight to the reference class with lower spatial variance. The result tracks nearby
instances and preserves motion within one grid cell. Both confidences gate the pair.
The replay fit uses the same action effects, return slopes and discrete movement
corrections as above. A discrete policy evaluates the scores and any reversal penalty
directly from the offsets and radii, then takes the highest score. A continuous policy
scales its scores by the
root mean square of the contributions before cancellation and maps them through `tanh`
to the recorded bounds.

Use this when relative position is informative and action effects have consistent directions.
Occlusion, changing camera geometry, strong action correlations or a turn constraint can
break those assumptions. Only the current frame is available at inference. A fit with
missing action coverage or no usable reward signal returns an error.

```sh
cargo bench -p folo-omni --bench detector_control -- arena arena.folo 42 4
cargo bench -p folo-omni --bench detector_control -- pong pong.folo 42 16 continuous
```

The CPU benchmark uses every class, collects random actions held for three steps and
reloads the serialized policy. It reports fit and evaluation time, policy bytes and
returns from 64 held-out starts with one warm-up action and 48 scored decisions each.

### Learning which objects matter from replay

With sparse rewards a short rollout often ends before any action pays off. Use
`--relation-weight` to learn a preference for moving objects closer together or farther apart.
This works best with a trained detector and exploratory logs where the agent tries each control
in many different states. For random replay, turn off imitation.

```sh
folo omni rl-train --weights ./arena-nano.folo --dataset ./arena-random \
  --output ./policy.folo --ranked --relation-weight 3 --bc-weight 0 --iterations 30 --amp
```

In Rust, use `OmniRlTrainConfig::ranked().with_bc_weight(0.0).with_relation_weight(3.0)`.
The extra loss requires `ObjectRelations` and at least two classes. It works with or without
ranking. The default weight is zero. The trainer fits these estimates once per replay pool
and refreshes them after Dyna collection.

**Discrete actions.** Use a policy with at least two choices.

1. Score the real transitions using the configured objectives. For `NeuralReward`, use the
   recorded rewards. Compute a short return `G_t = r_t - mean(r) + min(gamma, 0.8) G_{t+1}`
   over scored episodes. Both termination and truncation cut the trace after the current reward.
2. For each class pair and axis, let `d` be the signed difference of the gated class centroids.
   Estimate the effect of each action as its mean `d_t - d_{t+1}` minus the overall mean change.
   Omit reset transitions and actions with fewer than two remaining observations. Let `C` be
   the fraction of motion variance explained by action, less `(A - 1) / (M - 1)`, floored at
   zero for `A` supported actions and `M` motion samples.
3. Average `-corr(abs(d), G)` across the two axes with weights `C`. This lets a paddle learn
   to line up with a ball on the axis it controls. For the resulting correlation `q`, multiply
   each action effect by `sqrt(C) sign(q) max(q² - 1/(N - 1), 0)` over `N` scored transitions.
   Pairs without evidence contribute zero.
4. Some commands depend on the current pose. In Snake, for example, the game ignores commands
   that would reverse the snake. For the pair with the strongest weighted action effects,
   try each local pair direction as a cue for motion. First center the motion and cue within
   each action, then fit a common slope by least squares. Use any single varying axis.
   When both vary, check their correlation and skip nearly collinear cues. This lets a
   small independent axis explain shared drift. Fit separate ridge slopes for the
   remaining motion. Subtracting the common slope before regularization keeps different cue
   ranges from turning shared drift into a command effect. Keep the best cue only when the drop
   in the weighted ridge objective exceeds a quarter of the action effect energy and
   `2 (A - 1) ln(M) / M` times the residual motion energy.
5. For a retained cue, center the fitted correction for each action on the cue mean for that
   action and subtract the replay-weighted average correction. Scale each action by
   `3 / max(its original norm, half the largest original norm)`. Score the resulting motion
   against the local pair directions at each real root. The only extra inputs to the score
   are four products of the two goal and two cue coordinates.
6. Train the actor with cross-entropy between the softmax of these scores and its logits
   restricted to the supported actions, before unimix. Weight each root by
   `min(1, max(score) - min(score))` so ties contribute no loss.

**Continuous controls.** Use the same return and distance estimates. For each control, map its
recorded bounds to `[-1, 1]` and call the result `u`. Require two or more nonterminal observations
on each side of zero and a variance above `0.000001`. Estimate the effect on each axis as
`cov(u, d_t - d_{t+1}) / var(u)`. Sum the squared correlations with motion across the supported
controls, cap at one, subtract `D / (M - 1)` and floor at zero to get `C`, with `D` supported
controls. Use the reward weights from step 3 and the normalization from step 5. The pose
correction applies only to discrete actions.

A normalized row can exaggerate a weak effect. Before using a control, evaluate its proposed
command `v = tanh(score)` at the nonterminal replay states. Sum `v²` separately for positive
and negative commands. Keep this control only if twice the smaller sum reaches
`min(sum((u - mean(u))²), M / 3)`. This requires a signal in both directions, with the threshold
capped at the variance of uniform exploration. Correlated controls can still be mistaken for
each other. Check the policy on fresh starts.

For each retained control, use the two scores `[score, -score]` as the target logits and
`[mean, -mean]` as the actor logits. Their softmax probabilities differ by the tanh of the
corresponding scalar. The cross-entropy gradient with respect to the actor mean is
`tanh(mean) - tanh(score)`, before averaging and weighting by `min(1, 2 abs(score))`. This
uses the same normalized command as greedy action selection. The auxiliary loss gives no
gradient to the log standard deviations or the outputs of unsupported controls.

The prior changes only actor training. The saved actor uses the same features and inference path.
`report.relation_prior_active` is false when guidance is disabled or replay gives no usable signal.
Logged associations can be misleading if different actions occur in very different situations, or if
the goal depends on velocity, a particular distance, or an object outside the first 12 classes.

**A greedy policy without optimizer updates.** A native trainer can turn this fitted guide
directly into a separate actor. For example, run the following before the first training step.

```rust
let arch = OmniActorCriticConfig::ranked_for_model(world.config());
let config = OmniRlTrainConfig {
    device: world.device(),
    relation_weight: 1.0,
    bc_weight: 0.0,
    offline_critic_weight: 0.0,
    ..OmniRlTrainConfig::ranked_for_model(world.config())
};
let mut trainer = OmniRlTrainer::new(world, arch, config, &dataset.train)?;
if let Some(actor) = trainer.relation_actor()? {
    save_omni_actor_critic("guide.folo", &actor, trainer.action_space(), None)?;
}
```

The guide uses the trainer's scored replay, including its configured objectives. A positive
`relation_weight` enables the fit. The weight's magnitude only scales the training loss.
If any output lacks support or the guide is unavailable, `relation_actor()` returns `None`.
The trainer can still use partial guidance during normal training. The method leaves its policy,
critic and optimizer state alone. It uses the same cached fit as training and refreshes it after
replay grows. The trainer keeps its replay in memory.

The saved policy has the usual one-layer `ObjectRelations` actor and a zero-initialized value
head. Use greedy evaluation with the same world. Opposite hidden units encode linear terms
using `SiLU(z) − SiLU(−z) = z`. For a pose correction, let `E(z) = SiLU(z) + SiLU(−z)`.
Then `E(z) = z tanh(z/2)`, so a coordinate product `xy` is approximately
`(E(t(x+y)) − E(t(x−y))) / (2t²)` for `t = 1/16`. Two constant hidden units at
`±sqrt(hidden_dim/2)` keep the LayerNorm scale close to one. The approximation can
change a close decision. Neither the stochastic policy nor the value function has been fitted.

Run `cargo bench -p folo-omni --bench omni_rl -- snake ./snake-nano.folo --direct 241`
to compare the saved and reloaded policies. Append a training episode count to vary the
replay budget, for example `--direct 241 16` instead of the default 200 episodes.
With the same four seeds, frozen worlds, random replay and evaluation starts as below,
the two direct fits gave these mean returns before the discrete movement corrections.

| Discrete game | `fit_from_motion` | `relation_actor` |
| --- | ---: | ---: |
| Snake | −0.681 | **3.819** |
| Arena | 4.481 | 4.518 |
| Breakout | 2.541 | 2.542 |
| Pong | 2.000 | 2.000 |

The largest difference was on Snake, where the fitted command response depended on pose.
Positive returns increased from 210 to 1,002 out of 1,024 evaluations. The four training seeds
reuse the same 256 evaluation starts and a single frozen world for each game. On four more
Snake replay seeds (9029, 10319, 31759, 55381) with a fresh set of 256 starts
(`DISCRETE_SEED = 29_631_847`), mean return rose from −0.420 to 3.676. The new policy
won 954 paired starts, tied 36 and lost 34.

For continuous actions, the earlier motion fit scored higher on both games where the new
fit had full support. With seeds 241, 382, 709 and 886, the two means were 4.419 versus
4.291 on Arena and 1.992 versus 1.979 on Pong. Check both policies on fresh starts before
choosing one. These comparisons concern direct fits without policy optimization.

**Random replay benchmark.** Append `--sparse SEED` to the `omni_rl` benchmark above. For example,
`cargo bench -p folo-omni --bench omni_rl -- arena ./arena-nano.folo --sparse 241`.
Each seed draws 200 training episodes with random actions (stickiness 0.2), without box labels.
Both arms use the ranked actor and critic, `NeuralReward`, no imitation and the same replay,
initialization and update budget. Only `relation_weight` changes, from 0 to 3.

| Mean real return | 30 updates | 30 with guidance | 200 updates | 200 with guidance |
| --- | ---: | ---: | ---: | ---: |
| Arena | 0.49 | **4.18** | 0.54 | **4.47** |
| Breakout | 0.84 | **2.54** | 0.69 | **2.54** |
| Pong | 1.21 | **2.00** | 1.42 | **2.00** |

The runs used seeds `241`, `382`, `709`, `886` and the same frozen Nano worlds and 256 evaluation
starts per game as the discrete benchmark above. Each seed varies both policy initialization and replay. At 200 updates
guidance improved ten of the twelve paired means and tied twice on Pong. Median training time
across the twelve runs was 18.4 s without guidance and 18.1 s with it, excluding setup and evaluation.
The GPU was shared and timings include first-use costs, so treat the small timing difference as noise.
The detector had already learned the object classes during joint training. This comparison measures
policy learning with those worlds fixed.

**Commands that depend on pose.** In a separate Snake run the same four random replay seeds
and 256 starts per seed gave the following mean returns. The detector was frozen throughout
policy training. Its Nano world had been trained separately on 200 labeled Snake episodes
at 64 × 64, with context four, batch 16 and 800 attempted joint training steps.

| Updates | No guidance | Mean action effect | With the learned cue |
| ---: | ---: | ---: | ---: |
| 30 | −0.963 | −0.203 | **0.641** |
| 200 | −0.855 | −0.306 | **2.940** |

The fit selected head-to-body direction as a cue for how each action moves the head relative
to the apple. At 200 updates, 943 of 1,024 evaluations had positive return, up from 360 with
the mean effect alone. The policy sees only the detector features at evaluation.
Run `cargo bench -p folo-omni --bench omni_rl -- snake ./snake-nano.folo --sparse 241` for a
paired comparison with guidance off and on. The middle column used the earlier trainer with
only the mean effects. On a repeat of seed 241 in Arena, Breakout and Pong, all 1,536
individual scores at 30 and 200 updates matched those of the earlier guide.

**Continuous random replay.** The same `--sparse SEED` comparison accepts a continuous world.
Each game used one frozen 64 × 64 Nano model trained separately for 800 attempted joint updates
on 200 box-labeled episodes. The policies used 200 new episodes of random actions and recorded
rewards per seed, without boxes or demonstrations. Each evaluation used 256 starts with three
unscored warmup moves and up to 48 scored decisions. The table gives mean returns across seeds
`241`, `382`, `709`, `886`, `9029` and `10319`. I reserved the last two seeds until after choosing
the two-direction condition.

| Game | 30 updates | 30 with guidance enabled | 200 updates | 200 with guidance enabled | Active fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arena | 0.379 | **4.132** | 0.322 | **3.894** | 6/6 |
| Pong | −1.520 | **1.983** | −1.531 | **1.984** | 6/6 |
| Breakout | 1.051 | 1.051 | 1.051 | 1.051 | 0/6 |
| Drive | −1.534 | −1.533 | 0.145 | 0.149 | 0/6 |

All twelve active fits improved the 200-update mean. Breakout and Drive did not support
a sufficiently strong signal in both directions. Both Breakout arms matched on every
start for every seed. The small Drive difference is run-to-run variation with guidance
inactive. In development, dropping the two-direction check hurt both of those games.
These results cover one world per game and reuse the evaluation starts across training seeds.

### Learning to steer from simulator rewards

When a continuous control changes *heading*, its immediate effect on position can cancel
across turns. A native `OmniSteeringPolicy` can try actions in a resettable simulator,
identify a turning object from pixels and compare a feedback controller and a steady
command with a greedy `ObjectRelations` actor. This is an active search. It needs a
simulator with reproducible seeded resets, matching resolution and one to six controls.

```rust
world.eval();
let actor = OmniActorCritic::fit_from_motion(&world, &replay)?;
let found = OmniSteeringPolicy::search(&world, &actor, &*env, 93, seed)?;
if let Some(policy) = found {
    let bytes = serde_json::to_vec(&policy)?;
    let mut state = OmniSteeringState::default();
    // One step. Keep state across frames, then reset it at the next episode.
    let action = policy.action(&env.action_space(), &row, &mut state)?;
    env.step(&action);
}
```

Keep the actor when the search returns `None`. Otherwise save the policy as JSON and
reuse the same frozen world, class order and control bounds. For `row`, pass one CPU
`f32` row from `actor.extract_features_from_ctx(&ctx, None)?`. A steady policy accepts
an empty row. Each stream needs its own state. A steering policy has no critic and does
not replace an actor checkpoint for further PPO training.

1. Use 75 trials to compare normalized steady commands at `0`, `±0.5` and `±0.999`.
   For two or more controls a 25-command grid covers every pair of control levels.
   Retest the five commands with the best individual outcomes and take the best mean.
2. With one or two controls, compare the object tracks from opposite commands. Score
   clockwise and counterclockwise circular fits after subtracting mean position, with
   evidence discounted for short tracks. Require the direction to reverse with the
   command. If the evidence is weak, keep only the steady candidate.
3. For feedback, rotate a running velocity estimate with the fitted turn rate and
   update it from observed positions by exponentially weighted least squares. Add a
   scaled, damped sine of the angle between that velocity and a local target offset
   to the steady command. Try up to 12 target and gain choices and retest the top three.
4. Compare the finalists with the actor on 16 new shared starts. A replacement must
   improve mean return by more than two paired standard errors. This heuristic can
   still pick the wrong policy. Evaluate it again on independent seeds.

The search runs 107–195 trials, including final comparisons. Each begins with
`context_len - 1` random warm-up moves followed by at most the requested number of
scored actions. Warm-ups use the same sticky random sampler as replay collection.
It interpolates in double precision if a draw would fall outside the control bounds,
including when the span overflows in single precision.
The search reads frames, rewards and termination flags. It requires
neither ground-truth positions nor an expert policy. Ambiguous detections, camera
rotation and changing turn rates can break the single-turn model.

Run `cargo bench -p folo-omni --bench omni_rl -- drive ./drive-nano.folo --steer 9719`.
This compares a motion fit on 256 random episodes with one on the first 61 episodes
plus up to 195 active trials. The benchmark reloads the selected policy and reports
returns on the same 256 fresh starts for all three policies. Each evaluation uses
three warm-up actions and up to 96 scored actions.

On Drive, three frozen Nano worlds trained on paired exploration were each evaluated
with two policy training seeds (9719 and 44017). Mean return on 256 new starts
(seed 86107349) rose from −2.260 for 256 random episodes to 6.534 with search.
The 61-episode actor alone scored −2.184. All six searches chose visual feedback.
The selected policy beat the 256-episode fit on 1,498 of 1,536 matched evaluations.
The six comparisons share the same starts and some select identical policies.

In a single-seed check on Racer3D, the selected **steady** command scored 2.026,
compared with −2.821 for the 256-episode fit. The same search kept the 61-episode
actor in Arena, Breakout and Pong. The short replay can itself produce a weaker
actor. Treat the selection rule as a budget tradeoff and measure it on your task.

### Agent-generated RL environments & universal base-model RL

To train RL policies across custom visual tasks without hand-coding Rust simulators, FOLO pairs a declarative
procedural environment engine in `folo-data` with coding-agent environment synthesis and a universal base-model RL
pipeline in `folo-server` (`/api/rl`, [API.md](API.md#reinforcement-learning--agent-generated-environments-apirl)):

- **Declarative procedural engine (`ProceduralEnvSpec` / `ProceduralEnv` in `crates/folo-data/src/world/env/procedural/`):**
  compiles pure JSON specifications into deterministic, zero-`libm`, SplitMix64-seeded, `wasm32`-safe 2D visual
  `Environment`s supporting discrete or continuous action spaces (`VelocityXy`, `SteerThrottle`), 6 backdrop styles
  (`grid`, `arena`, `road`, `corridor`, `space`, `plain`), up to 24 solid/deadly walls, up to 12 entity archetypes with
  10 autonomous motion policies (`static`, `patrol`, `wander`, `chase_player`, `flee_player`, `orbit`, `scroll_down`,
  `scroll_left`, `bounce`, `sine_wave`), projectiles, dense potential/avoidance/alignment shaping, contact effects,
  exact screen-space `FrameBox` output matching `class_names()`, and an 8-step `smoke_test()` gate.
- **Agent-authored environment curricula (`POST /api/rl/envs/generate`):** reuses FOLO's **Codex**, **Antigravity**,
  and **Claude Code** connections (`GET /api/rl/agents`, optionally attaching up to 4 sample domain JPEGs from the base
  model's dataset) to design progressively challenging batches (`easy`, `medium`, `hard`, `adversarial`) matched to the
  target base model's semantic classes, resolution, and action space. Every candidate is normalized, validated,
  smoke-tested, and saved with deterministic PNG previews (`GET /api/rl/envs/{id}/preview`).
  In RL Studio, generated environments join your training selection automatically. If you switch base models,
  change the selection, or leave the Studio tab while generation is running, you can pick the new environments
  from the gallery when they are ready.
- **Universal base-model RL (`POST /api/rl/runs`):** trains `OmniActorCritic` policies across any selection of built-in,
  custom, or agent-generated environments sharing an action space, seeded from **any** FOLO base train
  (`GET /api/rl/base-models`):
  - **`omni:<id>`** (`FoloOmniModel` or `LatentOmniModel` + `WorldVae`): enters `OmniRlTrainer` + online Dyna rollout
    collection directly (`ready_for_direct_rl = true`).
  - **`detect:<id>`** (v1/v2 vision detector) and **`world:<id>`** (`FlowWorldModel`): automatically instantiates a
    matched `FoloOmniModel`, transfers shape-compatible perception or dynamics tensors via
    `transfer_from_world_or_vision` (reporting `RlTransferSummary`), collects multi-environment exploration trajectories,
    and runs `WorldSelfSupervised` dynamics adaptation (`adapt_epochs`) before entering Dyna imagination RL and greedy
    per-environment evaluation.
  - **`omni-rl:<id>`**: resumes an existing `OmniActorCritic` policy checkpoint paired with its persisted parent Omni
    model (and optional VAE).
  Every completed run exports a loadable `folo.task = "omni-rl"` `.folo` policy (`GET /api/rl/policies/{id}/weights`).
  RL Studio waits for every selected environment to load before enabling **Start RL training**. If the gallery
  refresh fails, choose **Retry** to reload it without losing your selection or generating another batch.

## CLI quickstart (`folo omni`)

Every `folo omni` subcommand supports `--json` (NDJSON stdout, progress on stderr) and is self-described via
`folo describe omni`. Full flags and output schemas live in [CLI.md](CLI.md#unified-vision-world-models-folo-omni):

```sh
# 1. Synthesize a box-annotated world dataset (.fep shards + *_boxes.json sidecars)
folo omni synth --env arena --out ./arena-omni --episodes 32 --steps 32 --size 64

# 2. Train FoloOmniModel jointly with SOTA v2 objectives + 2-task EMA loss-scale balance + composite checkpointing
#    (also supports --mode vision-only / world-self-supervised, --aux-vision, --vae, --freeze-encoder-epochs, --transfer-from, --resume, --tensor-cores)
folo omni train --dataset ./arena-omni --output ./runs/arena-omni --scale nano --mode joint \
  --sota-v2 --adaptive-task-balance --best-metric joint-composite --epochs 12 --val-every 1 --tensor-cores

# 3. Train a SOTA GeoSpatial + SimNorm + 65-bin Q-Critic OmniActorCritic policy inside the frozen world model
folo omni rl-train --weights ./runs/arena-omni/weights/best.folo --dataset ./arena-omni \
  --output ./runs/arena-omni/policy.folo --sota --objective neural-reward:1.0 --objective approach:player:star:0.5 \
  --iterations 200 --tensor-cores

# 4. Run streaming temporal predictive detection + 4-step anticipation (add --vae <WorldVae> for latent checkpoints;
#    add --no-reward-done / --no-anticipate for max FPS)
folo omni detect --model ./runs/arena-omni/weights/best.folo --dataset ./arena-omni \
  --predictive-fusion on --anticipate 4 --no-reward-done --tensor-cores

# 5. Roll out action-conditioned futures with anticipated boxes and PNG frames (add --vae <WorldVae> for latent checkpoints)
folo omni rollout --model ./runs/arena-omni/weights/best.folo --env arena --actions up,right,down \
  --horizon 8 --out-dir ./rollout-frames --tensor-cores

# 6. Run Fast Object-Aware + Policy-Guided MPC planning over zero-shot object objectives (add --vae <WorldVae> for latent checkpoints)
folo omni plan --model ./runs/arena-omni/weights/best.folo --policy ./runs/arena-omni/policy.folo \
  --env arena --strategy beam --horizon 4 --fast-future-prior --fast-future-rl --tensor-cores \
  --objective approach:player:star:2.0 --objective avoid:player:obstacle:1.5

# 7. Grade on the deterministic 6-axis folo-bench::omni suite (add --vae <WorldVae> for latent checkpoints;
#    pass --mpc-episodes > 0 for Axis 6 closed-loop MPC)
folo omni bench --model ./runs/arena-omni/weights/best.folo --env arena --episodes 4 --horizon 8 --mpc-episodes 4 --out ./omni-report.json

# 8. Export unfused F16 inference weights (or pass --info to inspect metadata)
folo omni export --model ./runs/arena-omni/weights/best.folo --dtype f16 --output ./arena-omni-f16.folo
```

## In the browser (`FoloOmni` WebGPU & WASM SIMD128)

`crates/folo-wasm` exports `FoloOmni` for running pixel-space `FoloOmniModel` and paired `WorldVae` + `LatentOmniModel`
(`options.vaeBytes`) checkpoints directly in the browser on WebGPU (with batched `download_many_async` readbacks and
optional `f16`) or WASM SIMD128 CPU — covering `detect`, `resetEnv` / `resetRgba`, `step`, `detectNext`
(`usePredictiveFusion`), O(1) `fork` / `restore`, byte-level v1/v2 `GeoSpatial + SimNorm + Q-Critic` `OmniActorCritic`
policy loading (`loadPolicyFromBytes`, `clearPolicy`, `hasPolicy`, `selectPolicyAction`), and `planAndStep` (including
`valueWeight`, `policyPriorFraction`, `policyPriorWeight`, `fastFuturePrior`, and `fastFutureRlFeatures`; note: on
`wasm32`, `planAndStep` and `selectPolicyAction` require `{ backend: "cpu" }` because browser WebGPU forbids blocking
synchronous batched readbacks inside the planner/policy loop; check `omni.info().supportsPlanning`). See the full
JS/TS API reference in [WASM.md](WASM.md#foloomni-unified-vision--world-models).

## Verified RTX 4080 SUPER benchmarks

All tables below are verified measurements from **NVIDIA GeForce RTX 4080 SUPER** (`Vulkan`, `shader_f16 = true`,
`tensor_cores = true` via `--tensor-cores`, `--release`) reported in
[examples/omni-arena/README.md](https://github.com/himent12/folo-examples/blob/main/omni-arena/README.md).

At four steps ahead, `folo-omni-n` reached 0.9518 mAP@0.50 on Arena and 0.9400 on Breakout.
By step sixteen those scores had fallen to 0.4713 and 0.7105. The [forecast overview](HOME.md#forecasting-objects-with-folo-omni)
summarizes the occlusion tests alongside these forecasts.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (max-width: 639px)" srcset="img/charts/omni-forecast-narrow-dark.svg">
    <source media="(max-width: 639px)" srcset="img/charts/omni-forecast-narrow-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="img/charts/omni-forecast-dark.svg">
    <img src="img/charts/omni-forecast-light.svg" alt="Forecast mAP at IoU 0.50 for 1, 2, 4, 8 and 16 steps ahead. Arena scores 0.9918, 0.9851, 0.9518, 0.7519 and 0.4713. Breakout scores 0.9377, 0.9235, 0.9400, 0.7157 and 0.7105." width="800">
  </picture>
</p>

The chart plots the two Axis 3 tables below.
The [evaluator](../crates/folo-bench/src/omni/eval/mod.rs) supplies the simulator's action sequence one step
at a time. Each value is mAP@0.50 for predicted boxes at that specific future step, measured against the
simulator's boxes.

Reproducible commands:

```sh
# GPU inference & MPC speed microbenchmarks (detect_image, OmniRolloutEngine, TemporalDetectEngine,
# BatchedOmniRolloutEngine, OmniPlanner vs standalone folo2-n and folo-world-n)
cargo bench -p folo-omni --bench omni_speed -- --tensor-cores

# GPU resolution-scaling latency & isolated VRAM microbenchmark (pixel vs latent-d4 vs latent-d8 across 256×256..640×384)
cargo bench -p folo-omni --bench omni_res_scaling -- --tensor-cores

# GPU training & in-loop validation throughput microbenchmarks (Joint F32/AMP, sota(), sota_v2(), BPTT, Self-Forcing)
cargo bench -p folo-omni --bench omni_train_speed -- --tensor-cores

# Full 6-axis + 5-way RL/MPC head-to-head showdown on arena and breakout (run from https://github.com/himent12/folo-examples)
cargo run --release --bin omni-arena -- --device gpu --env both --tensor-cores
```

### GPU speed microbenchmarks (`omni_speed -- --tensor-cores`, Nano)

#### 1. Single-image detection (`FoloOmniModel::detect_image` vs `FoloV2Model`, Nano)

| Precision & Size | `FoloOmniModel` | `FoloV2Model` | Throughput Ratio | Plan Replays |
|---|---:|---:|---:|---:|
| F32 `64×64` | 2.735 ms (365.6 FPS) | 1.386 ms (721.5 FPS) | 0.51× | 40/40 |
| F16 `64×64` | **1.093 ms (915.0 FPS)** | 0.720 ms (1388.2 FPS) | 0.66× | 40/40 |
| F32 `256×256` | **2.069 ms (483.4 FPS)** | 1.374 ms (728.0 FPS) | 0.66× | 40/40 |
| F16 `256×256` | **1.159 ms (862.6 FPS)** | 0.867 ms (1154.1 FPS) | **0.75×** | 40/40 |

#### 2. Autoregressive rollout @ `64×64` (`ForwardPlans::run_many`, Nano)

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

#### 4. Batched parallel rollouts (`B = 16`, 1-step Euler @ `64×64`, Nano)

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

#### 5. GPU MPC planning (`horizon = 6`, 1-step Euler @ `64×64`, Nano, 100% plan replays)

| Strategy | Precision | `OmniPlanner` (Rew) | `OmniPlanner` (Obj+Rew) | `OmniPlanner` (PolObj) | `OmniPlanner` (PolFast) | `WorldPlanner` |
|---|---|---:|---:|---:|---:|---:|
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F32 | 53.05 ms (18.9 Hz) | 59.28 ms (16.9 Hz) | 76.84 ms (13.0 Hz) | **60.09 ms (16.6 Hz)** | 40.98 ms (24.4 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F32 | 103.45 ms (9.7 Hz) | 116.10 ms (8.6 Hz) | 147.84 ms (6.8 Hz) | **117.86 ms (8.5 Hz)** | 83.74 ms (11.9 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F32 | 98.26 ms (10.2 Hz) | 110.60 ms (9.0 Hz) | 141.41 ms (7.1 Hz) | **99.94 ms (10.0 Hz)** | 81.61 ms (12.3 Hz) |
| `BeamSearch` (`H=6, W=4, A=4 -> B=16`) | F16 | **25.72 ms (38.9 Hz)** | **29.98 ms (33.4 Hz)** | 45.01 ms (22.2 Hz) | **37.60 ms (26.6 Hz)** | 21.08 ms (47.4 Hz) |
| `CEM` (`H=6, N=16, E=4, it=2`) | F16 | **53.29 ms (18.8 Hz)** | **64.19 ms (15.6 Hz)** | 93.71 ms (10.7 Hz) | **68.17 ms (14.7 Hz)** | 39.65 ms (25.2 Hz) |
| `MPPI` (`H=6, N=16, it=1`) | F16 | **48.40 ms (20.7 Hz)** | **58.19 ms (17.2 Hz)** | 79.27 ms (12.6 Hz) | **59.35 ms (16.8 Hz)** | 39.92 ms (25.1 Hz) |

#### 6. Shared readbacks, prefixes and perception in MPC and imagination RL

`benches/imagination.rs` measures whole decisions and training iterations with object-aware rewards or a policy. The
table compares `9df079155` with the version that [keeps scores on the device](#omniplanner--objectawarebranchscorer-object-aware--policy-guided-gpu-mpc),
shares action prefixes and shares perception with the policy. Values are medians in ms on an RTX 4080 SUPER (Vulkan,
Windows). The change is the median of per-round ratios, so it can differ from the ratio of the two medians.

| Case (Nano, `64×64`) | F16 before | F16 after | Change | Faster rounds | F32 change | Faster rounds | Waits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exhaustive (`H=3`, 4 actions, batch 16), objects | 107.15 | 54.77 | **−48%** | 7/7 | −50% | 5/5 | 24 → 6 |
| MPPI, objects | 116.75 | 82.95 | **−29%** | 6/7 | −30% | 5/5 | 18 → 1.5 |
| CEM, objects | 185.16 | 87.28 | **−23%** | 7/7 | −17% | 5/5 | 24 → 2 |
| CEM, 4 × 16 samples, objects | 233.97 | 191.20 | **−18%** | 7/7 | −17% | 5/5 | 48 → 2 |
| CEM, objects and policy | 203.63 | 164.58 | −18% | 5/7 | −14% | 5/5 | 35 → 13 |
| CEM, reward and policy | 206.37 | 186.51 | −14% | 4/7 | −12% | 3/5 | 23 → 13 |
| RL iteration, objects | 109.81 | 86.90 | **−21%** | 7/7 | −17% | 5/5 | 32 → 16 |
| RL iteration, reward | 91.40 | 80.45 | −11% | 6/7 | −10% | 5/5 | 16 → 16 |
| Beam, objects | 67.18 | 67.00 | 0% | 3/7 | −6% | 4/5 | 12 → 6 |
| RL iteration, future-pyramid features | 85.08 | 87.07 | +2% | 3/7 | 0% | 2/5 | 16 → 16 |
| CEM, reward (control) | 157.38 | 152.65 | −2% | 5/7 | −10% | 4/5 | 2 → 2 |

For CEM with objects, the median over all rounds fell from 185.16 to 87.28 ms, but the median round was only 23% faster.
Go by the change, which compares runs made next to each other.

The control dispatches the same GPU work in both versions and still moved by −10% in F32. The cause is unknown. Treat
changes of that size as inconclusive, along with beam search and the reward-and-policy case. Two shorter F16 rechecks of
four rounds again favored exhaustive search (−49% both times), CEM (−39% and −24%) and MPPI (−24% and −15%). The
reward-only RL iteration read +7% and −12%, and the control −19% and −1%. F16 beam search won 12 of 33 rounds overall,
with medians between 0% and +11%, so it may be slightly slower. Plans, returns and trained actors were bit-identical in
every round. On the CPU with four threads, exhaustive search took 2417 → 1198 ms (4/4 rounds). CEM with a policy took
2653 → 2549 ms (3/4), which is inconclusive.

To repeat it, copy `benches/imagination.rs` and its `[[bench]]` entry to the older revision and build both with
`cargo bench --profile fast --no-run -p folo-omni --bench imagination`. Run one case at a time with
`--only "F16 cem objects" --samples 4` and alternate which executable goes first. Wait for an idle GPU before each pair.
Each run makes three warmup calls and prints a fingerprint of its results.

#### 7. One wait per critic and actor step in imagination RL

The same benchmark compares `af8775656` with the version that reads the loss, the reported value or entropy and the
finite check of the gradients together, and that reads the logged bootstrap values with the predicted rewards. Values
are medians in ms over eight alternating rounds on an RTX 4080 SUPER (Vulkan, Windows, tensor cores off), while other
programs also used the GPU. The speedup is the median of per-round ratios. F16 and F32 are the precision of the world
model. The actor and critics train in F32 in both, because the benchmark leaves critic AMP (`amp`) off.

| Case (Nano, `64×64`) | F16 before | F16 after | Speedup | Faster rounds | F32 speedup | Faster rounds | Waits | F16 peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 59.83 | 59.19 | 1.010× | 7/8 | 1.022× | 6/8 | 16 → 11 | −4% |
| Default, objects | 64.06 | 63.01 | 1.019× | 7/8 | 1.008× | 5/8 | 16 → 11 | −4% |
| Future-pyramid features | 60.59 | 58.43 | 1.036× | 8/8 | 1.032× | 5/8 | 16 → 11 | −4% |
| SOTA preset | 70.36 | 67.27 | **1.050×** | 8/8 | 1.028× | 7/8 | 24 → 15 | −10% |
| SOTA preset, continuous actions | 72.02 | 67.01 | **1.071×** | 8/8 | 1.074× | 7/8 | 32 → 15 | −6% |

Treat the default cases as unchanged within noise. Returns, losses and trained actors and critics were bit-identical in
every round, and on the CPU. An iteration still runs about 3,800 to 6,000 dispatches, which this change barely reduces.
A download that has already arrived counts as no wait, so the waits can vary by one or two between runs. Joint training
showed no measurable change.

To repeat it, follow the steps of section 6 with `--only "F16 rl" --samples 6`, and also copy `benches/common/mod.rs` to the older
revision. It counts the waits and hashes the trained weights.

### GPU training & validation throughput (`omni_train_speed -- --tensor-cores`, Nano)

| Workload (`folo-omni-n` Joint) | Latency / Step | Throughput | Notes |
|---|---:|---:|---|
| `64×64` `B=8` F32 `bptt=1` | **40.25 ms/step** | **198.8 samples/s** | `skip=0` (+11.7%) |
| `64×64` `B=8` F32 `sota()` / `sota_v2()` | 57.77 / 72.18 ms/step | 138.5 / 110.8 samples/s | `skip=0` |
| `64×64` `B=4` F32 `bptt=2, mem=16, SF=1` | 141.34 ms/step | 56.6 samples/s | `skip=0` |
| `128×128` `B=4` F32 `bptt=1` | 66.87 ms/step | 59.8 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1` | **44.47 ms/step** | **179.9 samples/s** | F16 Tensor Cores + `GradScaler` (+16.9%) |
| `64×64` `B=8` AMP `sota()` / `sota_v2()` | **54.52 / 61.92 ms/step** | **146.7 / 129.2 samples/s** | AMP faster than F32 on both SOTA presets |
| `64×64` `B=8` AMP `bptt=1, SF=1 (k=2)` | **48.34 ms/step** | **165.5 samples/s** | 2-step Self-Forcing (+23.8%) |
| `64×64` `B=4` AMP `bptt=2, mem=16, SF=1` | 99.08 ms/step | 80.7 samples/s | `skip=0` |
| `64×64` `B=8` AMP `bptt=1, perc=0.2` | **47.02 ms/step** | **170.1 samples/s** | frozen EMA self-perceptual (+9.1%) |
| `64×64` `B=4×2` AMP `grad_accum=2` | 97.23 ms/step | 82.3 samples/s | accumulated window |
| `128×128` `B=4` AMP `bptt=1` / `sota_v2()` | **60.63 / 68.76 ms/step** | **66.0 / 58.2 samples/s** | +22.7% on `bptt=1` |
| In-Loop Joint Val (`64×64`, 4 eps, `H=8`, 4-step) AMP | **62.00 ms/val** | — | zero-clone batched PSNR + zero-extra-forward `val_det_loss` / `val_map50` (`epoch=721.5 ms` AMP, `-14.1%`) |

---

### 6-axis head-to-head showdown: `arena` (`64×64`, 200 train eps, 12 epochs `sota_v2` + 200 SOTA RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean single-frame detection

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9875** | **0.9683** | 0.9965 | **0.9901** | **0.9932** | **2.73** |
| `folo2-n` (vision) | 0.9826 | 0.9622 | **0.9970** | 0.9852 | 0.9910 | 2.94 |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal stress & occlusion recovery (Severity 3)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | 0.7041 | **0.9249** | **+0.2209** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.9875 | **0.9893** | **+0.0018** |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.9892** | **0.9893** | **+0.0001** |
| `folo-omni-n` (fusion=OFF) | `occlusion` | 0.7041 | 0.7041 | +0.0000 |
| `folo2-n` (vision) | `occlusion` | 0.5633 | 0.5633 | +0.0000 |
| `folo2-n` (vision) | `noise` | 0.9802 | 0.9802 | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.5048 | 0.5048 | +0.0000 |

#### Axis 3 — Anticipatory future detection (`FuturePyramid`, zero pixel re-encode)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9918** | **0.9851** | **0.9518** | **0.7519** | **0.4713** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World rollout fidelity, entity persistence & counterfactual ACS

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **41.18** | **25.67** | **0.9936** | **0.8965** | **+7.87** | 0.9655 | **0.0213** | 0.0408 | **1.000** | **1.000** | 153.5 |
| `folo-world-n` | 40.04 | 24.64 | 0.9931 | 0.8829 | +6.85 | **0.9659** | 0.0275 | **0.0254** | **1.000** | — (n/a) | 240.6 |

#### Axis 6 — Closed-loop RL & MPC control (`16` episodes × `48` steps, `CEM H=6`, SOTA RL 200 iters in 22.6 s, `critic_loss = 1.6948`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| `Omni Imagination RL Actor` | +0.125 | 48.00 | **3.96** | **252.5** |
| **`Omni Policy-Guided MPC`** (`GeoSpatial + Q + Fast`) | **+3.875** | 48.00 | **154.74** | **6.5** |
| **`Omni Object-Aware MPC`** (`Fast`) | **+3.812** | 48.00 | **136.95** | **7.3** |
| `World Reward-Only MPC` | +0.688 | 48.00 | 117.29 | 8.5 |
| `Random Policy` | +0.500 | 48.00 | 0.00 | — |

---

### 6-axis head-to-head showdown: `breakout` (`64×64`, 200 train eps, 12 epochs `sota_v2` + 200 SOTA RL iters, 24 test eps, `H = 16`)

#### Axis 1 — Clean single-frame detection (`breakout`)

| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | 0.9055 | 0.7055 | 0.9810 | 0.8990 | 0.9372 | **2.81** |
| `folo2-n` (vision) | **0.9337** | **0.8001** | **0.9923** | **0.9362** | **0.9619** | 4.10 |
| `folo-world-n` (world) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axis 2 — Temporal stress (Severity 3, `breakout`)

| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |
|---|---|---:|---:|---:|
| **`folo-omni-n` (fusion=ON)** | `occlusion` | **0.8057** | **0.8204** | **+0.0147** |
| **`folo-omni-n` (fusion=ON)** | `noise` | 0.8985 | 0.8960 | -0.0025 |
| **`folo-omni-n` (fusion=ON)** | `low_light` | **0.8895** | **0.8893** | -0.0001 |
| `folo2-n` (vision) | `occlusion` | 0.5760 | 0.5760 | +0.0000 |
| `folo2-n` (vision) | `noise` | **0.9301** | **0.9301** | +0.0000 |
| `folo2-n` (vision) | `low_light` | 0.4369 | 0.4369 | +0.0000 |

#### Axis 3 — Anticipatory future detection (`FuturePyramid`, zero pixel re-encode, `breakout`)

| Model | `h=1` | `h=2` | `h=4` | `h=8` | `h=16` |
|---|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **0.9377** | **0.9235** | **0.9400** | **0.7157** | **0.7105** |
| `folo2-n` / `folo-world-n` | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |

#### Axes 4 & 5 — World rollout fidelity, entity persistence & counterfactual ACS (`breakout`)

| Model | PSNR@1 | PSNR@1..16 (mean) | SSIM@1 | SSIM@1..16 (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Pix-ACS | Obj-ACS | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`folo-omni-n`** | **52.88** | **38.32** | **0.9992** | **0.9863** | **+18.12** | **0.9989** | **0.0007** | **0.0173** | **1.000** | **1.000** | 147.7 |
| `folo-world-n` | 27.07 | 24.02 | 0.9457 | 0.8725 | +3.82 | 0.9682 | 0.0012 | 0.8887 | **1.000** | — (n/a) | 238.1 |

#### Axis 6 — Closed-loop RL & MPC control (`16` episodes × `48` steps, `BeamSearch H=6, W=5`, `breakout`, SOTA RL 200 iters in 22.3 s, `critic_loss = 1.9436`)

| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |
|---|---:|---:|---:|---:|
| **`Omni Imagination RL Actor`** (`GeoSpatial + Q`) | **+1.000** | 38.69 | **4.30** | **232.3** |
| **`Omni Policy-Guided MPC`** (`GeoSpatial + Q + Fast`) | **+2.312** | 47.12 / 48.00 | **60.42** | **16.6** |
| **`Omni Object-Aware MPC`** (`Fast`) | **+2.875** | **48.00 / 48.00** | **50.11** | **20.0** |
| `World Reward-Only MPC` | +0.688 | 31.88 | 39.50 | 25.3 |
| `Random Policy` | +0.625 | 31.00 | 0.00 | — |

Full hill-climb breakdown (Tensor-Core F16 `256×256` detection at **862.6 FPS** (`2.11×`), `B=16` `FutureReuse` rollouts at
**5,929 br/s** (`2.80×`), F16 `BeamSearch` MPC at **38.9 Hz** Rew / **33.4 Hz** Obj / **26.6 Hz** PolFast, `sota_v2()` +
`adaptive_task_balance` pushing `arena` occlusion recovery to **0.9249 (+0.2209)** and `breakout` PSNR@1 / PSNR@1..16 to
**52.88 / 38.32 dB**, plus `GeoSpatial + SimNorm-8 + 65-bin Q-Critic` RL lifting `arena` Policy-Guided MPC to **+3.875**
at **2.21× lower latency** and doubling `breakout` reflex Actor return to **+1.000** at **232.3 Hz**):
[examples/omni-arena/README.md](https://github.com/himent12/folo-examples/blob/main/omni-arena/README.md).

### Fused WGSL inference kernels (`adagn_act` & `qk_rmsnorm_rope2d`) — Tesla T4 Vulkan paired A/B

Reproducible paired A/B benchmark (alternated rounds on the exact same binary via `set_fused_omni_ops_enabled(false/true)`,
`Nano`, `Euler x2`, `context_len = 3`, `memory_channels = 16`, both single-trajectory and two-lane `OdePairMode::Antithetic`,
plus steady-state `ForwardPlans` replay):

```sh
FOLO_BENCH_FUSED_ONLY=1 cargo bench -p folo-omni --bench twolane_bench
```

Measured on an idle NVIDIA Tesla T4 (`Vulkan`, `shader_f16 = true`):

| Attention | Res | DType | Lane | Base (ms) | Fused (ms) | Speedup | Fused Hz | Dispatches / Replays | Max Diff |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `StdAttn` | `64×64` | F32 | Single / Antithetic | 11.999 / 17.008 | 12.063 / 17.135 | 0.99× / 0.99× | 82.9 / 58.4 | 531→531 / 614→614 | 1.85e-6 / 1.19e-6 |
| `StdAttn` | `64×64` | F16 | Single / Antithetic | 11.468 / 16.252 | 11.555 / 16.318 | 0.99× / 1.00× | 86.5 / 61.3 | 550→550 / 635→635 | 3.42e-3 / 2.20e-3 |
| `StdAttn` | `192×192` | F32 | Single / PlanSgl | 41.107 / 39.106 | **40.996 / 38.919** | **1.00× / 1.00×** | 24.4 / 25.7 | 583→583 / replays=8 | 2.50e-6 |
| `StdAttn` | `192×192` | F32 | Antithetic / PlanAnti | 74.996 / 72.803 | 75.133 / **72.629** | 1.00× / **1.00×** | 13.3 / 13.8 | 972→972 / replays=8 | 1.61e-6 |
| `StdAttn` | `192×192` | F16 | Single / PlanSgl | 37.546 / 35.215 | **37.395 / 35.140** | **1.00× / 1.00×** | 26.7 / 28.5 | 602→602 / replays=8 | 2.93e-3 |
| `StdAttn` | `320×96` | F16 | Single / PlanSgl | 33.333 / 31.381 | **33.324 / 31.338** | **1.00× / 1.00×** | 30.0 / 31.9 | 598→598 / replays=8 | 2.44e-3 |
| `StdAttn` | `320×96` | F16 | Antithetic / PlanAnti | 65.818 / 64.315 | **65.776 / 64.042** | **1.00× / 1.00×** | 15.2 / 15.6 | 676→676 / replays=8 | 1.95e-3 |
| `DiffAttn` | `64×64` | F32 | PlanSgl / PlanAnti | 12.602 / 18.251 | **12.573 / 18.239** | **1.00× / 1.00×** | 79.5 / 54.8 | eager 585→581 / 668→664, replays=8 | eager 1.85e-6 / 1.19e-6 |
| `DiffAttn` | `192×192` | F32 | Single / Antithetic | 46.349 / 84.242 | **46.126 / 84.059** | **1.00× / 1.00×** | 21.7 / 11.9 | 637→633 / 1080→1072 | 2.03e-6 / 1.55e-6 |
| `DiffAttn` | `192×192` | F16 | Single / PlanSgl | 41.988 / 39.872 | **41.711 / 39.430** | **1.01× / 1.01×** | 24.0 / 25.4 | 676→672 / replays=8 | 2.93e-3 |
| `DiffAttn` | `192×192` | F16 | Antithetic / PlanAnti | 83.912 / 81.796 | 83.912 / **81.179** | 1.00× / **1.01×** | 11.9 / 12.3 | 756→752 / replays=8 | 1.95e-3 |
| `DiffAttn` | `320×96` | F32 | PlanSgl / PlanAnti | 39.027 / 71.433 | **38.856 / 70.930** | **1.00× / 1.01×** | 25.7 / 14.1 | eager 633→629 / 1074→1066, replays=8 | eager 2.38e-6 / 1.52e-6 |
| `DiffAttn` | `320×96` | F16 | Antithetic / PlanAnti | 72.211 / 69.964 | **71.663 / 69.491** | **1.01× / 1.01×** | 14.0 / 14.4 | 750→746 / replays=8 | 1.95e-3 |

On native desktop Vulkan GPUs (`max_storage_buffers >= 10` with 32-wide subgroups), `folo-gpu`'s `GroupNorm::forward_film_act`
and `MultiHeadAttention::forward_2d` were already fused; wiring `adagn_act` (`units <= 1024`) eliminates per-layer `stats`
buffer allocations/writes while keeping 2-pass spatial split for large `L0`/`L1` planes, `qk_rmsnorm_rope2d` cuts 4–8
dispatches and `rstd` allocations per `Euler x2` rollout in `DiffAttn` (`-0.27` to `-0.62 ms/frame` at `192×192` and `320×96`),
and both kernels unlock single-dispatch 6/7-buffer WebGPU/browser execution where 8/10-buffer native kernels fall back to
unfused multi-dispatch graphs.

### Long-horizon occlusion memory benchmark (`folo_bench::omni::long_memory`)

To evaluate multi-second object permanence beyond short context windows (`1, 5, 10, and 30 seconds` at 30 FPS: default
horizons `[30, 150, 300, 900]` frames), use `folo_bench::omni::evaluate_long_memory` with `LongMemoryConfig` and either
a direct `LongMemoryEntry` implementation or `OmniEntryLongMemoryAdapter` (which wraps any `OmniEntry` with
`ByteTracker`; note that `ByteTracker::update` emits only active tracks matched on the current frame, so entries that
emit coasted hidden-object tracks should implement `LongMemoryEntry` directly). See
[BENCH.md](BENCH.md#long-horizon-occlusion-memory-benchmark-folo_benchomnilong_memory) for metric definitions,
anti-shortcut guarantees, and held-out seed guidance.

## Real-world readiness & operational limits

The benchmarks above measure controlled 2-D simulators and single-domain video. Deploying `FoloOmniModel` or
`LatentOmniModel` on real cameras, robotics, or open-world video involves eight concrete engineering tradeoffs and
current limits:

### 1. Unseen environments & domain generalization

- **What helps today:** Pure **GroupNorm** across `OmniPerceptionEncoder`, `OmniNeck`, and `OmniDynamicsCore` avoids
  BatchNorm running-stat drift at `B = 1` streaming and under sudden exposure changes. Training can combine
  `with_aux_vision_dataset` (full YOLO geometric/photometric augmentations), `TemporalOcclusionTraining` (occlusion,
  Gaussian noise, blur, and low-light dimming), and multi-domain `.fep` mixes.
- **Current limit:** GroupNorm does **not** grant zero-shot generalization to unseen camera intrinsics, novel scenes,
  new weather/lighting regimes, or unseen object classes. A model trained on one camera mount or synthetic domain will
  lose both detection recall and dynamics accuracy out-of-distribution unless trained with domain randomization,
  multi-domain video, explicit illumination normalization in preprocessing, or domain-specific fine-tuning.

### 2. Long-horizon temporal memory

- **What ships today:** Exact frame-level memory spans the `context_len` ring buffer (e.g. `4` frames ≈ `0.13 s` at
  30 FPS). Longer persistence combines three shipped layers:
  1. **Multi-timescale recurrent memory:** `SpatialMemoryCell` supports Chrono-initialized multi-timescale lanes via
     `memory_horizon_steps` (`4..=10_000`, log-uniform fast/slow forgetting timescales with strict `F32` state carry)
     plus opt-in object-grounded `MemoryWriteGate` (`memory_object_gating = true`).
  2. **Explicit object-slot persistence:** `PersistentObjectSlot` / `TemporalPersistenceConfig` (backed by internal
     `PersistentSlotBank`) maintains per-object appearance and motion state across multi-second occlusions.
  3. **Built-in tracking:** `OmniTracker` (`OmniTrackConfig`) assigns persistent track IDs and is wired directly into
     both `TemporalDetectEngine` and `OmniReflexRunner`.
- **Current limit:** Truncated BPTT (`bptt_steps`) still bounds recurrent gradient history during training, so
  `SpatialMemoryCell` cannot learn arbitrary minute-scale dependencies without long-sequence supervision; slot banks
  have a fixed capacity (`MAX_PERSISTENCE_SLOTS`) and coasted slots rely on motion/IoU continuity without a separate
  cross-camera ReID embedding model, so identity matching across long full-exit/re-entry gaps or camera handoffs still
  benefits from an external ReID store.

### 3. Causal action-free prediction

- **Action-conditioned vs passive forecasting:** `FoloOmniModel` is designed for action-conditioned dynamics, with
  classifier-free guidance dropout (`cfg_drop_prob = 0.10` by default) training an unconditional null-action branch.
  Passing `None` to `TemporalDetectEngine::detect_next(frame, None)` evaluates that null-action branch for passive
  forecasting.
- **Current limit:** Checkpoints trained with `cfg_drop_prob = 0.0` (or heavily dominated by ego-actions) degrade
  sharply when run action-free because unobserved camera or ego-motion acts as unmodeled noise. For passive camera
  feeds (fixed CCTV, dashcam without CAN-bus steering/speed), train with higher `cfg_drop_prob` (or a single-action
  dummy discrete space `num_actions = 1`), and expect unobserved ego-motion to remain a hard ceiling unless odometry,
  IMU, or control signals are supplied as continuous actions.

### 4. Predictive uncertainty & abstention

- **What ships today:**
  - **Bounded convex fusion:** `PredictiveFusionGate` blends `neck + gamma * sigmoid(gate) * (prior - neck)` where
    `gamma` is clamped to `[0.0, 1.0]` after every optimizer step (`train/trainer/step.rs`), keeping fusion strictly
    convex during training and inference.
  - **Uncertainty, calibration & reliability gating (`src/uncertainty/`):** `SurpriseTracker` and
    `FusionReliabilityPolicy` compute per-level surprise (`surprise_l1`, `surprise_rel`) and observation energy ratio
    (separating sensor blackouts from OOD shocks) to softly attenuate or abstain from prior fusion; `OmniCalibration`
    (persisted in `folo.config.calibration`) provides post-hoc temperature scaling, horizon reliability decay, and
    split-conformal thresholds; `dfl_box_uncertainty` exposes 4-side DFL entropy and pixel standard deviations; and
    `sample_next_frame_omni_ensemble` / `OmniEnsembleOutput` measures flow/feature dispersion, reward std, and BALD
    mutual information.
  - **Automatic scene-cut protection:** `StreamCutGuard` (`SceneCutGuardConfig`) is wired into `TemporalDetectEngine`
    and `OmniReflexRunner` to detect hard cuts and flush stale `context` and `memory` transactionally without manual
    `reset()` calls.
  - **Per-class cutoffs:** `NmsConfig::with_per_class_conf` lets operators tune per-class detection cutoffs on held-out
    validation data.
- **Current limit:** `FusionReliabilityPolicy` and `StreamCutGuard` are opt-in (disabled by default for bit-exact
  compatibility), post-hoc `OmniCalibration` parameters must still be fit on representative held-out domain data (and
  can go stale under severe domain shift), and multi-member ensemble variance (`sample_next_frame_omni_ensemble`)
  multiplies dynamics compute by `K`.

### 5. Multiple possible futures

- **What ships today:** `MultiFutureForecaster` (`MultiFutureConfig`, `MultiFutureForecast`) and
  `sample_diverse_futures` (`DiverseFutureConfig`, `DiverseNoiseStrategy`, `cluster_trajectories`,
  `compute_horizon_consensus`) ship first-class batched multi-future forecasting, trajectory clustering, and consensus
  scoring without manual state cloning.
- **Current limit:** By default `TemporalDetectEngine` (`SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true)`)
  and `TemporalOcclusionTraining` still run a single deterministic `t = 0, z0 = 0` Rectified Flow evaluation for
  minimum streaming latency, which can hedge or blur across genuinely multimodal futures (e.g. an approaching vehicle
  that may turn left or right). Drawing sharp, distinct mode samples via `MultiFutureForecaster` or
  `sample_diverse_futures` with multi-step stochastic integration (`2..8` Euler/Midpoint/Heun steps across `B` branches)
  multiplies dynamics cost by `num_steps × B` and trades away single-pass streaming latency.

### 6. Practical video resolution scaling & non-square aspect ratios

- **Native non-square support:** Both `FoloOmniModel` and `LatentOmniModel` support arbitrary rectangular aspect
  ratios (`image_size = [width, height]`, e.g. widescreen 16:9 `512×288`, 5:3 `640×384` / `1280×768`, 4:3 `128×96`, or
  portrait `96×160`; note `folo omni train --size` currently caps at `1024` unless driven through the Rust API or a
  dataset manifest), provided standard operating dimensions `[W / ds, H / ds]` are `>= 32` and divisible by `32`
  (or, with `pixel_perception = true` on `d4`, `W, H >= 32` and divisible by `32`, giving latent `[W / 4, H / 4] >= 8`
  and divisible by `8`) and fit within `max_grid_hw >= if attn_window > 0 { attn_window } else { max(op_W, op_H) / 8 }`.
  Anchor grids, 2-D RoPE frequencies, box decoding, object weight maps, corruption masks, and GPU `ForwardPlans` keys
  all track `[H, W]` independently without squaring or transposing.
- **Pixel-space vs VAE-latent compute & VRAM tradeoffs:** Convolutions scale as `O(H · W)`, while global `H/8 × W/8`
  dynamics bottleneck self-attention scales quadratically in token count as `O((H · W)^2 / 4096)` (opt-in
  `attn_window > 0` restricts 2-D RoPE attention to local windows):
  - **Pixel-space (`FoloOmniModel`):** sharpest fine-detail and tiny-object localization (`strides = [8, 16, 32]`, or
    `[4, 8, 16, 32]` with `p2_head = true`), well-suited up to roughly `128×128`–`256×160` (`256`–`640` bottleneck
    tokens). At `512×288` or `640×384`, full pixel-space dynamics (`2,304`–`3,840` bottleneck tokens) becomes heavy in
    VRAM and latency (whereas `VisionOnly` detection skips dynamics and runs attention only at `P5`, e.g.
    `16×9 = 144` tokens at `512×288`).
  - **Latent-space (`LatentOmniModel` + `WorldVae`):** compresses dynamics by `d4` (`4×`, requiring `image_size`
    divisible by `128`) or `d8` (`8×`, requiring `image_size` divisible by `256`) per axis (e.g. 4:3 `512×384` with
    `d4` → `128×96` latent / `192` bottleneck tokens `16×12`; 5:3 `640×384` with `d4` → `160×96` latent / `240`
    bottleneck tokens `20×12`; 5:3 `1280×768` with `d8` → `160×96` latent / `240` bottleneck tokens). Standard latent
    mode uses detection strides `[8 * ds, 16 * ds, 32 * ds]` (or `[4 * ds, 8 * ds, 16 * ds, 32 * ds]` with
    `p2_head = true`, e.g. stride `16` on `d4`). For high-res small-object detection without pixel-space dynamics cost,
    `d4` latent models support `pixel_perception = true` (`W, H % 32 == 0`), running the perception encoder, neck, and
    detection head directly on full-resolution RGB at native `[8, 16, 32]` strides (or `[4, 8, 16, 32]` with
    `p2_head = true`) while keeping dynamics on `d4` latents; VAE reconstruction still caps predicted-frame crispness on
    fine text or 1–2 px edges.

### 7. Sample efficiency

- **Joint training cost:** Learning both perception and transition dynamics from scratch on real video needs far more
  diverse trajectory footage than training a static 2-D object detector.
- **Practical data-efficiency recipe:**
  1. **Transfer warm-start:** initialize perception or dynamics via `transfer_from_world_or_vision` from a pretrained
     `folo-omni`, `folo-world`, or `folo-vision` checkpoint (pay attention to `TransferReport::low_coverage_warning`
     when transferring BatchNorm `folo-vision` weights into pure-GroupNorm `FoloOmniModel`).
  2. **Unlabeled passive video (`WorldSelfSupervised`):** pretrain or adapt dynamics and V-JEPA `future_feat` on
     abundant unlabeled `.fep` video using detached P3 saliency and `motion_flow_weight`, with zero bounding boxes.
  3. **Co-training & pseudo-labeling:** pair sparse boxed or pseudo-labeled video sequences (labeled offline by a
     larger detector) with `with_aux_vision_dataset` static image batches and `freeze_encoder_epochs` to adapt dynamics
     without eroding detection quality on rare classes.

### 8. Practical value vs standalone detector + tracker

| scenario | recommended stack | why |
|---|---|---|
| Clean, well-lit, high-FPS video with mostly linear motion, high-res (`720p`–`4K`) small objects, or multi-minute cross-camera ReID | **Standalone `folo-vision` (`FoloV2Model`) + classical/ReID tracker (Kalman / SORT / ByteTrack)** | Faster single-frame latency (`1,154` vs `863` FPS F16 at `256×256` for Nano), zero dynamics VRAM/training data overhead, and lightweight linear tracking when learned visual dynamics are unnecessary. |
| Short-horizon severe occlusion, motion blur, transient blackout, or low-light dropout | **`FoloOmniModel` (`TemporalDetectEngine`, `fusion = ON`)** | `PredictiveFusionGate` recovers occluded/degraded detections from scene-consistent learned dynamics (`+0.2209` mAP@0.50 on Severity-3 occlusion in `arena`) rather than blind box-only extrapolation. |
| Nonlinear or interaction-driven dynamics (bounces, collisions, braking/steering) | **`FoloOmniModel` / `LatentOmniModel`** | Learned visual physics models sudden velocity/heading changes that break linear constant-velocity Kalman trackers. |
| Anticipatory `t + 1..H` box forecasting or closed-loop action-conditioned planning / RL | **`FoloOmniModel` (`OmniRolloutEngine`, `OmniPlanner`, `OmniRlTrainer`)** | Decodes future boxes directly from `FuturePyramid` with zero pixel re-encoding and evaluates counterfactual action branches on the shared backbone. |

## Related docs

- [notes/tiny-object-diagnostics.md](notes/tiny-object-diagnostics.md): TeamTrack basketball small-object root-cause diagnostics (`folo omni diagnose`, anchor ceilings, conflict stealing, `tss` imbalance, and pre-NMS scores for issue #1131).
- [METRICS.md](METRICS.md#tiny-object-metrics-and-assignment-diagnostics): tiny-object evaluation (`TinyEvaluator`, NWD-AP, center recall, size buckets) and assignment diagnostics (`AssignDiagAccumulator`).
- [crates/folo-omni/README.md](../crates/folo-omni/README.md): crate module map and test suites.
- [examples/omni-arena/README.md](https://github.com/himent12/folo-examples/blob/main/omni-arena/README.md): full 6-axis showdown flags and hill-climb table.
- [examples/omni-dashcam/README.md](https://github.com/himent12/folo-examples/blob/main/omni-dashcam/README.md): real-world urban dashcam perception, 2.0 s open-loop imagination, blackout recovery, TD(λ) RL+MPC, and live telemetry HUD video showcase.
- [WORLD.md](WORLD.md): standalone Rectified Flow world models (`folo-world`), `WorldVae`, and `WorldValueHead`.
- [VISION.md](VISION.md): standalone object detectors (`folo-vision`) and `HeadOutputV2`.
- [FORMAT.md](FORMAT.md): `.folo` v1 container specification including `folo.task = "omni"`.
- [CLI.md](CLI.md#unified-vision-world-models-folo-omni): `folo omni` subcommand reference.
- [WASM.md](WASM.md#foloomni-unified-vision--world-models): `FoloOmni` in-browser WebGPU & SIMD128 API.
