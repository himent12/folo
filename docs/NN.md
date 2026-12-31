# folo-nn: layers, optimizers, schedules and `.folo` files

`crates/folo-nn` is everything the detector and trainer need below the model definition. It implements the
building blocks and recipe of [MODEL.md](MODEL.md) and the file format of [FORMAT.md](FORMAT.md); those two files
are normative, this one is the map.

## Modules
- **`Module`** (structure) and **`Forward`** (`fn forward(&self, &Tensor) -> Result<Tensor>`) are separate traits,
  because not every module maps one tensor to one tensor (the detector head returns several). `Layer` is any
  `Module + Forward`, the element type of `Sequential`.
- A module reports its own tensors (`visit_tensors`, each a `Parameter` or a `Buffer`) and its direct children
  (`visit_children`) in **canonical order**: construction order, MODEL.md §5. Everything else is provided:
  `named_tensors()`, `named_parameters()`, `named_buffers()`, `parameters()`, `num_parameters()` (parameters only,
  as MODEL.md §4 counts), `for_each_module(f)` (pre-order visitor with dotted paths; downcast through `&dyn Any`
  to act on one layer type), and `train()` / `eval()` / `is_training()`.
- Names are dotted paths built from the child names: `backbone.stem.conv.weight`. A child with an empty name is
  transparent. `ModuleList::with_prefix("block", items)` names its items `block0, block1, …`, and a parent that
  forwards the list's `visit_children` gets MODEL.md's `<p>.block0.*` names without an extra segment.
- For modules whose state lives in child layers, `folo_nn::impl_module_children!` generates the visitor in
  declaration order. For example, `impl_module_children!(Block => input, (opt "output": proj))` visits
  `input` first and includes `proj` under `output` when present. Keep the order and names stable for checkpoints.
- Mode is an atomic flag owned by the modules that need it (`BatchNorm2d`), so `train()` / `eval()` take `&self`
  and propagate with the same visitor as names.
- **Activation checkpointing.** `checkpoint_module(module, inputs, f)` wraps `folo_core::checkpoint`, automatically
  collecting all unique leaf parameters and buffers from `module.named_tensors()` so callers do not need to list them
  manually and in-place buffer mutations before backward are caught by storage-version checks.
- **Devices.** `to_device(&mut self, Device)` moves every parameter and buffer in place (folo-core's
  `Tensor::to_device_`): each tensor keeps its identity (`TensorId`), name, dtype and `requires_grad`, and the mode is
  unchanged, so parameter groups, `GradAccumulator` slots and an EMA's source built earlier stay valid.
  `Optimizer::to_device` moves the optimizer's parameters and state (SGD momentum buffers, AdamW moments),
  `GradAccumulator::to_device` its buffers and `ModelEma::to_device` the averaged model (`ModelEma::new` also moves
  its copy to the source's device). A whole training setup can therefore be built on the CPU and moved, even
  mid-run (tested against an all-CPU run in `tests/gpu/main.rs`).

## Layers
| layer | notes |
|---|---|
| `Conv2d` | groups, stride, padding, dilation, optional bias. Init per MODEL.md §2.9: weight then bias, `U(±1/sqrt(fan_in))` |
| `BatchNorm2d` | `eps = 1e-3`, `momentum = 0.03`. Train: batch mean and biased variance, running update with the unbiased variance under `no_grad`; `N·H·W < 2` is an error. Eval: running statistics. On the CPU, train mode is one fused kernel (`batchnorm/cpu/`: `f64` statistics, activation fused in, hand-written backward, AVX2 + FMA with bit-identical portable loops), recorded as one node that keeps the input but not the output. Channels are its parallel tasks, so both passes over a channel find its planes in cache; images also split when a channel has `32_768` values or more and there are fewer than 8 channels per thread, and below `16_384` values it stays on the calling thread. No result depends on the thread count. On the GPU, train mode is folo-gpu's fused BatchNorm kernels (Welford statistics, the running update inside the kernel, subgroup-reduced finalization, analytic backward) recorded as one `batch_norm2d_act` custom op; `forward_act(x, act)` fuses the following SiLU / ReLU in as well. That node does not keep the output either. Other devices compose tensor ops |
| `ConvBnAct` | MODEL.md's `Conv` (§2.1): bias-free conv, BN, activation. `fuse_()` folds the BN into the conv; `new_fused` builds the fused structure for loading `folo.fused` files. Forward: fused → `Tensor::conv2d_act` (on the GPU one kernel with bias and activation in the epilogue when nothing is recorded); train → conv then `BatchNorm2d::forward_act`; eval on a non-CPU device (or on the CPU under `no_grad`) → the BN folded into the conv weights on the fly (small per-channel ops, still differentiable) then `conv2d_act`; eval on the CPU with recording → conv, BN, activation. `forward_cat(&[..])` is `forward(cat(.., 1))` that reads the parts in place when the conv runs fused (`Tensor::conv2d_act_cat`) |
| `Linear`, `Activation` (Identity, SiLU, ReLU, LeakyReLU, Sigmoid, Tanh, Hardswish, GELU), `MaxPool2d`, `Upsample` (nearest), `PixelShuffle`, `PixelUnshuffle`, `Concat` (several inputs, so not a `Forward`), `Identity`, `Sequential`, `ModuleList` | |
| `GroupNorm`, `LayerNorm`, `RmsNorm` | Normalisation over NCHW channel groups (`GroupNorm`, default `eps = 1e-5`) or the last dimension (`LayerNorm` `1e-5`, `RmsNorm` `1e-6`), with `.eps(f64)` and `.affine(bool)` builders; 1-D `weight` parameters land in `StandardGroups::bn` (no weight decay) |
| `Embedding`, `SinusoidalTimeEmbedding` | Discrete lookup (`[V, D]` initialised `N(0, 0.02²)`, accepts `I64`/`U32` of any rank) and sinusoidal timestep embedding (`[B]` or `[B, 1]` → `[B, dim]`) with a registered `freqs` buffer so GPU forward performs zero host uploads (`ForwardPlans`-compatible) |
| `FiLM`, `AdaLNZero` | Zero-initialised conditioning projections: `FiLM` (`cond_dim → 2·C`) for AdaGN `modulate_4d`/`modulate_3d` (exact identity at init), and DiT-style `AdaLNZero` (`cond_dim → 6·D`) returning `AdaLNZeroMod` with `modulate` and `gate` helpers |
| `RoPE`, `RoPE2d` | 1-D (`[B, H, N, D]`, `offset`) and 2-D spatial (`[B, H, h·w, D]`, independent Y/X halves) rotary embeddings storing `cos`/`sin` tables as registered `Buffer`s for upload-free GPU replay |
| `MultiHeadAttention`, `KvCache` | Fused QKV self-attention (`MultiHeadAttentionConfig`: optional per-head QK-`RmsNorm` on by default, `bias`, `causal`, `out_zero_init`), `forward`, `forward_with` (1-D/2-D RoPE, additive `attn_mask`, incremental `KvCache` with `truncate` for branching rollouts), `forward_2d` (`NCHW → NCHW`), and `forward_2d_windowed` (bottom/right-padded, cyclically shifted `window × window` local 2-D RoPE attention delegating to `forward_2d` when `h, w <= window`), AMP/`F16`-safe |
| `DiffMultiHeadAttention` | Differential multi-head self-attention (`DiffMultiHeadAttentionConfig`): paired `(Q1, K1)` / `(Q2, K2)` subspaces with optional QK-`RmsNorm`, 1-D/2-D RoPE, causal/additive masking, reparameterised `λ = exp(clamp(λ_q1·λ_k1)) − exp(clamp(λ_q2·λ_k2)) + λ_init` (`diff_attn_lambda_init`), `O(N)` strict-`F32` `Tensor::flash_attn` inference fast path when unmasked with `v_head_dim % qk_head_dim == 0` and `qk_head_dim ≤ 1024` (query-tiled under `no_grad` otherwise; exact batched softmax during training), `F32` per-head `RmsNorm` (`subln`) scaled by `(1 − λ_init)`, and `forward_2d` |
| `ManifoldHyperConnect`, `sinkhorn_birkhoff` | `N`-stream manifold-constrained hyper-connections (`ManifoldHyperConnectConfig`: static or input-conditioned `DynamicRouter`) over `[B, N, ...]`, `[B, N, T, D]`, and `[B, N, C, H, W]`: projects `H_res` onto the Birkhoff polytope via differentiable `F32` fused `log_softmax` Sinkhorn–Knopp with exact deficit outer-product completion (`sinkhorn_birkhoff`, exact unit row/column sums, exact mean conservation, `‖H_res‖₂ ≤ 1`, non-increasing L2 energy), convex `softmax` read weights `H_pre`, zero-initialised bounded write weights `H_post`, and step-0 residual identity (`H_res ≈ I_N`, `H_post = 0`) |
| `LoopedStepModulator` | Weight-shared recurrent-depth step conditioning (`step_embed[k] → SiLU → Linear → (gamma_k, beta_k)` zero-initialised): modulates `[B, C, H, W]` (`modulate_4d`) or `[B, T, D]` (`modulate_3d`) as `x * (1 + gamma_k) + beta_k` with exact step-0 identity and upload-free on-device step slicing |
| `GRUCell`, `NormGRUCell` | Standard PyTorch-equation `GRUCell` (`ih`, `hh`) and DreamerV3-style `LayerNorm`-stabilised `NormGRUCell` (`proj`, `norm`, default `update_bias = -1.0`) for RSSM / recurrent world models |

A recorded `Linear` is one node, `linear`, with the kernels of `reshape`, `t`, `matmul`, `add` and `reshape`. It keeps
the input only if the weight needs a gradient and the weight only if the input does, in the dtype they were multiplied
in. It keeps neither the output nor the product before the bias. Under autocast that dtype is F16 if the device's backend
computes in F16 (`computes_f16`; the CPU does not). The F16 copies of the weight and bias are cached on them when they
are leaves or frozen, or under `no_grad`. A weight or bias that another op computed is cast on every call.

The gradient that seeds the backward may be F16 or F32 whatever the output is. The products then run in the wider of
the two dtypes, and each gradient has the dtype of its operand. A tensor that fills more than one operand (a tied
weight, say) sums its gradients in the order input, weight, bias.

Under `no_grad`, native CPU F32 `Linear` layers can reuse packed weights for
[one or two rows of conditioning features](CORE.md#cpu-conditioning-projections).
An in-place update or weight reload invalidates the panels. Gradient recording,
aliased operands and dtype conversion keep their existing paths.

`RunningStats` (`layers/batchnorm/stats.rs`, alongside `mod.rs`, `cpu/`, and `tests.rs` in the split
`layers/batchnorm/` module) implements the non-finite batch guard of MODEL.md §8.3: `RunningStats::capture(model)`
snapshots every floating buffer, while `RunningStats::capture_training(model)` captures only active train-mode
`BatchNorm2d` buffers once per epoch, refreshes them in place via `recapture()` without reallocating snapshot tensors,
checks live finiteness via `all_finite_live()` without re-walking the module tree (or `prepare_live_finite_check()` to
encode the single-device `AbsMax` scalar `LiveFiniteCheck::DeviceScalar` for batched/deferred GPU readbacks), and pairs with
`RunningStats::all_finite_eval(model)` to validate frozen eval-mode BN buffers at epoch entry (`restore()` undoes a
non-finite batch). Buffers on a device are checked with one readback per device via multi-tensor
`Tensor::norm_partials_many(bufs, NormReduce::AbsMax, None)` + `max_all()` (falling back to `Σ 0 · x == 0` when
`norm_partials_many` is unsupported).

`fuse_conv_bn(w, b, γ, β, mean, var, eps)` is the reusable fusion (`k = γ / sqrt(var + eps)`, `W' = W·k`,
`b' = β + (b − mean)·k`), in `F32`.

## Low-rank adapters (`folo_nn::lora`)
An adapted layer computes `W + s · B·A` with a frozen `W` and `s = alpha / rank` (MODEL.md §8.10 has the shapes and
the training rules). `B` starts at zero, so a new adapter changes no output bit.

- **`LoraLinear` and `LoraConv2d`** wrap one layer and compute the low-rank path beside the frozen one. The base
  tensors are buffers, so only the factors are parameters. `merge_weights` adds the product to the weight, and
  `unmerge_weights` brings back the exact bits because the layer keeps a copy. A merged layer lists only plain
  tensors, and its factors follow a move or conversion of the model when it is unmerged. The layer to wrap must be
  `F32`. `LoraConfig::dropout` acts on the input of the low-rank path in training mode.
- **`LoraAdapters`** adapts the `Linear` and `Conv2d` layers of an existing model without changing its types. The model's
  weights hold the merged values all the time. `project_grads` turns the gradient of each into the gradients of its
  factors, and `write_weights` puts the new product into the model after a step. Both ways train alike
  (`tests/lora/adapters.rs`). It has no dropout.
- **`LoraTarget`** selects layers by kind or by path patterns. Grouped convolutions are never adapted.
- **`LoraFile`, `save_lora_adapters` and `load_lora_adapters`** store the factors and the fully trained tensors without
  the base (FORMAT.md, "LoRA adapter files"). Loading compares a fingerprint of the frozen weights and changes nothing
  if anything does not fit.
- `ModelEma::set_fixed` names tensors that an average skips because they do not train.

## Init (`folo_nn::init`)
`kaiming_uniform` / `kaiming_normal` (gain from the leaky-ReLU slope, fan-in or fan-out), `xavier_uniform` /
`xavier_normal`, `orthogonal` (Saxe et al. 2014 / Mezzadri 2007 seeded orthogonal initialisation for rank `>= 2`
tensors via thin Householder QR in `f64`), `uniform`, `normal`, PyTorch fans, and `constant_` / `copy_` for
re-initialising a parameter in place. Every sampler draws row-major from a `folo_core::rng::Rng`, so initialising in
canonical order from one seed is reproducible everywhere. Head priors (MODEL.md §6.5): `BOX_BIAS_PRIOR = 2.0`,
`cls_bias_prior(nc, stride)`.

## Optimizers (`folo_nn::optim`)
- `ParamGroup`: name, `(name, tensor)` list, base LR / momentum (μ or β1) / weight decay / Nesterov / β2 / ε, plus
  the current `lr` and `momentum` the schedule writes.
- `StandardGroups::from_module(model)` splits MODEL.md §8.2's `decay` (weights), `bn` (normalisation γ for
  `BatchNorm2d`, `GroupNorm`, `LayerNorm`, `RmsNorm`, 1-D no-decay scale/gate parameters `gamma_id` and
  `alpha_raw` used by FOLO v2-Iso, the LayerScale vectors `gamma` of ConvNeXt and Rich-STA blocks and `ls1` / `ls2` of
  ViT blocks, `ManifoldHyperConnect` / `DynamicRouter` routing biases and gates, and `DiffMultiHeadAttention`
  `lambda_*` vectors) and `bias` (every `*.bias`) groups;
  `into_groups(lr, momentum, wd)` gives decay to `decay` only.
- `Sgd`: L2 (coupled) decay, `buf = μ·buf + g` (zero-initialised, so the first step is `buf = g`), Nesterov
  `p −= lr·(g + μ·buf)`. `AdamW`: decoupled decay `p *= 1 − lr·wd`, bias-corrected moments with per-parameter step
  counters (so selectively frozen parameters keep exact `t = 1` bias correction on unfreeze; persisted via optional
  `folo.optim.param_steps` only for entries differing from `step`).
  Both skip parameters without a gradient, update CPU tensors with non-FMA AVX2-vectorized fused loops (`optim/simd/`,
  bitwise identical to scalar and also used by Muon updates, gradient accumulation/clipping, and CPU AMP
  unscaling/norm checks; parallel over parameters for large steps), update non-CPU parameters on the GPU with batched
  multi-tensor calls (`Tensor::optimizer_step_many_hetero_` packing heterogeneous LLRD groups — up to 14 `AdamW`
  tensors / 11 with mixed `param_steps`, or 15 `SGD` tensors per dispatch — and `Tensor::optimizer_step_many_` when
  a bucket is uniform, with the per-element op order of the single-parameter kernel `Tensor::optimizer_step_` as
  fallback), and fall back to tensor ops with the same
  arithmetic elsewhere.
- `GradAccumulator` sums gradients over a window of backward passes into private buffers (reused across windows),
  implements `GradSource` for the step, and provides both MODEL.md's global-norm clipping (`clip_grad_norm`) and
  Adaptive Gradient Clipping (`optim/agc.rs`, Brock et al. 2021: `clip_grad_agc_tensor(param, grad, clip_factor, eps)`
  and `GradAccumulator::clip_grad_agc(clip_factor, eps, skip_1d)` returning `AgcStats { clipped_units, total_units, max_ratio }`,
  clipping each output unit's gradient norm against `clip_factor * max(‖W_i‖_F, eps)` with exact `f64` unit norms and
  leaving non-finite units untouched; CPU tensors in parallel for large models). On the GPU a pass
  adds with one multi-tensor `buf = buf + g` call (up to 30 buffers per dispatch via `ema_update_many`), and global-norm clipping stays on the device: the norm (in `f32`) and
  the balanced two-factor clip multipliers `(f1, f2)` (with product `max_norm / (n + 1e-6)`, or `(1, 1)` when unclipped) are device scalars that scale every buffer, so no value is read back
  (`clip_grad_norm` then returns NaN instead of the norm). On the GPU the fused single-pass unscale+norm reduction
  (`Tensor::unscale_norm_clip_prepare_`, up to 30 buffers per dispatch, one power-of-two scaled partial per 256
  elements, then 1–2 reduction dispatches) pairs with early-exit `Tensor::scale_many_` (up to 30 buffers per
  dispatch, skipping gradient memory traffic on unclipped steps), with `Tensor::norm_partials_many` as fallback,
  and `global_grad_norm` uses `Tensor::scaled_norm_many` (falling back to host `f64` when `scale <= f32::MIN_POSITIVE`
  for exact subnormals). On the legacy `norm_partials_many` path the maximum and the scaling equal the tensor
  ops bit for bit, and the sum of squares adds the same f32 terms in another (fixed) order. The fused path unscales in
  place and splits the clip factor differently (`f1` is a power of two, `f2` carries the rest), so it matches the CPU
  reference within a tolerance (relative error `<= 1e-4`), not bit for bit.
- **Cautious update masking (`optim/cautious.rs`, CPU kernels in `optim/simd/cautious.rs`):** opt-in per-group sign-aligned update masking (Liang et al. 2024)
  for `AdamW`, `Sgd`, and `MuSgd`: zeroes coordinates where the proposed update `u` disagrees in sign with the
  reference gradient `g` (`d = g + wd·p` for coupled SGD) and rescales active entries by `n / max(active, 1)` while
  preserving `NaN` propagation (serialized as `"cautious": true` in `folo.optim` groups; omitted when `false`).
- Mixed precision: `GradAccumulator::unscale_clip(inv_scale, max_norm)` unscales the accumulated gradients, clips
  them and returns whether all are finite, with one readback on the GPU: with clipping the fused single-pass
  `unscale_norm_clip_prepare_` unscales in place, produces scaled L2-norm partials, and computes `(finite_scalar, f1, f2)`
  in one read pass over all gradients (falling back to two-pass `norm_partials_many` with folded unscale on backends
  without it), and the finiteness check is the reduced norm itself (non-finite exactly when any unscaled gradient is);
  without clipping, it is `amp::unscale_` (below). For non-blocking GPU readbacks,
  `GradAccumulator::unscale_clip_device_prepare` / `DeviceUnscaleClip::apply` (returning a `DeviceUnscaleClip` with
  `finite_scalar()`) and `GradAccumulator::unscale_prepare_device` (wrapping `amp::unscale_prepare_device_`) split
  the finiteness scalar from the conditional early-exit scaling pass so callers can overlap the host readback wait with
  scaling and schedule preparation.
- Recipe helpers: `accumulate_steps(nbs, batch)`, `effective_weight_decay`, `auto_optimizer` (§8.2 `auto`).
- `Optimizer::contract()` / `apply_contract()` / `state_tensors()` / `load_state()` are the `folo.optim` contract
  and `optim.*` tensors of FORMAT.md. `MuSgd::with_weights(groups, MuSgdWeights { muon, sgd })` sets MuSGD's step
  weights (MODEL.md §8.2; default 0.2 / 1.0), `MuSgd::with_ortho(groups, weights, ortho)` sets its
  orthogonalisation schedule (`MuonOrtho::Polar4` default, `Polar5`, `Polar3Cs9`, or legacy `Ns5`; `orthogonalize_with` /
  `orthogonalize_many_with` expose the schedules directly; on the CPU every matrix runs at its own size, in parallel,
  so its direction depends neither on the other weights nor on the thread count),
  `MuSgd::with_ortho_and_geo(groups, weights, ortho, geo)`
  selects Conv-GeoMuon (`MuonGeoMode::Geo`: true 2-D flattened conv aspect scaling + exact zero-GEMM per-channel Polar
  LMO for depthwise convs; default `Legacy`), and `MuSgd::with_normuon(beta2)` / `with_norm_mode(MuonNormMode)`
  (`optim/normuon.rs`, `MuonNormMode::{None, NorMuon(NorMuonConfig)}`, defaults `beta2 = 0.95`, `eps = 1e-10`) enables
  **NorMuon** neuron-wise second-moment normalisation after orthogonalisation (tracking per-row F32 EMA
  `optim.<param>.normuon_v` of shape `[dims[0]]` and rescaling back to `‖O‖_F`, persisted via `folo.optim.muon_norm`).
  `MuonOrtho::Polar3Cs9` (`POLAR3_CS9_COEFFS: [Cs9StepCoeffs; 3]`,
  `cs9_schedule()`, `is_cs9()`) runs a 3-step Completed-Square Paterson–Stockmeyer degree-9 odd polynomial
  (`S = δ·I + γ·A + A²`, `q₄(A) = ξ·I + η·A + c₄·S²`, `X' = q₄(A)·X`, 6 wide `r × c` GEMMs vs 8 in `Polar4`, total
  degree 729) paired with zero-extra-GEMM step-0 Schatten-8 spectral rescaling
  `α₈ = ‖A₀²‖_F^(1/4) + eps / (‖u‖_F + eps)`. Weights other than the defaults (`musgd`), schedules other than legacy
  `Ns5` (`muon_ortho`: `"polar4"`, `"polar5"`, `"polar3_cs9"`), non-legacy geometric modes (`muon_geo`, plus
  `muon_depthwise` naming the depthwise conv weights when `Geo` is active), and non-`None` `muon_norm` are part of
  its contract; `apply_contract` adopts the file's weights when present (keeping the optimizer's otherwise) and
  restores `muon_ortho` (defaulting absent `muon_ortho` to `Ns5` so pre-Polar checkpoints resume with legacy 5-step
  Newton–Schulz), `muon_geo` (defaulting absent `muon_geo` to `Legacy`), `muon_norm` (defaulting absent `muon_norm` to
  `MuonNormMode::None`), and the depthwise parameter mask from `muon_depthwise`.

## Mixed precision (`folo_nn::amp`)
- `GradScaler`: dynamic loss scaling as `torch.cuda.amp.GradScaler` (docs/MODEL.md §8.8): `scale()` (initially
  `2^16`), `inv_scale()`, `update(found_inf)` (a skip backs off ×0.5 and restarts the count; 2000 finite steps in a
  row grow ×2) returning `ScaleUpdate::{Kept, Grew, BackedOff}`, `skipped_steps()`, `skip_streak()` (skips in a
  row; the trainer fails a run at 50), and the `folo.amp` checkpoint entry (`contract()` / `from_contract()`,
  `to_json()` / `from_json()`, exact round trip). The scale stays within `[MIN_SCALE, MAX_SCALE] = [2^-126, 2^126]`
  (`usable_scale`: it and its inverse are normal f32 values); restored states outside it are refused.
- `amp::unscale_(tensors, inv_scale)`: multiplies private gradient buffers by `1 / S` in place and returns whether all
  are finite. On a device the buffers take one multi-tensor `Tensor::unscale_check_many_` call (16 per dispatch,
  else one `Tensor::unscale_check_` kernel each) that also raises a shared device flag, read back once; elsewhere
  tensor ops.
- The forward side is folo-core's `autocast` ([CORE.md](CORE.md#mixed-precision)); layers need no changes: `Conv2d` and
  `ConvBnAct` call `conv2d_with`, which autocast runs in f16 against the f32 weights, and `BatchNorm2d`'s fused GPU
  path takes f16 activations with its f32 parameters and statistics (its dγ, dβ are f32, dx f16).

## Schedule and EMA
- `LrSchedule::new(kind, epochs, steps_per_epoch, lrf, warmup_epochs, warmup_bias_lr, warmup_momentum)` computes
  `W` with MODEL.md §8.4's formula at a floor of 100 (`warmup_iters`, the floor of runs made before
  `warmup_floor`); `LrSchedule::with_warmup_iters` takes `W` as given, e.g. from `warmup_iters_floor(.., floor)`,
  which the trainer calls with `TrainConfig.warmup_floor` (default 0: no floor). Supported decay shapes (`DecayKind`):
  - `Linear` (default) and `Cosine` (`cos_lr`), decaying across the full run after warmup.
  - `Wsd` (opt-in Warmup–Stable–Decay): holds `lf(t) = 1.0` through the stable plateau and decays over the final
    `decay_fraction` (default `0.2`, in `(0, 1]`) down to `lrf` with `WsdTail::{Linear, Cosine, Sqrt}`.
  - `CosineRestarts` (opt-in SGDR): after warmup, repeats cosine cycles starting at `restart_period` iterations and
    multiplying cycle length by `restart_mult` (`T_mult >= 1`) each restart (defaults: `3` equal cycles, `T_mult = 1`).
  - `Polynomial` (opt-in power-law decay, `with_poly_power(power)`): `lf(t) = lrf + (1 − lrf) · (1 − x)^p` with finite
    `p > 0` (default `1.0`).
  - `OneCycle` (opt-in OneCycleLR, Smith & Topin 2019, `with_one_cycle(pct_start, div_factor)`): cosine rise from
    `lr0 / div_factor` to `lr0` over the first `pct_start` of the run (`default 0.3`, `div_factor = 25.0`), then cosine
    anneal to `lr0 · lrf` (`lrf ∈ [0, 1]`), with inverse cosine momentum cycling between `base_momentum` and
    `warmup_momentum`; requires `warmup_iters == 0`.
  Each optimizer step: `sched.apply(&mut opt)` (LR and momentum of every group at iteration `t`; the `bias` group
  warms up from `warmup_bias_lr`), `opt.step(..)`, `sched.advance()`. `sched.effective_lf(t)` returns the effective
  non-bias LR multiplier including linear warmup (`(t / W) · lf(t)` during warmup, `lf(t)` after), used by PC-PEMA.
  `contract()` / `from_contract()` are `folo.sched` (optional type-specific fields serialize only when set).
- `ModelEma<M>` keeps a second instance of the model (eval mode, no grad, on the source's device), caches its tracked
  parameter and floating-buffer handles to avoid repeated module-tree walks on every step, and updates them with
  either the legacy exponential ramp `d = decay · (1 − exp(−updates / tau))` (`EmaMode::Legacy`, default) or opt-in
  `PC-PEMA` (`EmaMode::Power`, `ModelEma::with_power(module, source, EmaPowerConfig)`). `EmaPowerConfig` holds
  `{ gamma_0, rho, lf_min, t_0 }` (defaults `PEMA_GAMMA_0 = 6.94`, `PEMA_RHO = 0.25`, `PEMA_LF_MIN = 0.01`,
  constructor `EmaPowerConfig::new(t_0)`, `validate()`, and `decay_at(u, lf)` computing
  `exp((γ₀ · clamp(lf, lf_min, 1)^(-ρ) + 1) · ln(1 − 1 / (u + t₀)))`, or `0.0` when `u + t₀ <= 1`); callers drive
  `PC-PEMA` with `ModelEma::update_with_lf(source, lf)` (`decay_at_with_lf(u, lf)`; `update` / `decay_at` use
  `lf = 1.0`, identical in legacy mode). `EmaContract` persists `power: Option<EmaPowerConfig>` (omitted when `None`
  so legacy `folo.ema` stays byte-identical). On the CPU, contiguous `f32` updates run non-FMA AVX2 loops (parallelised
  across tensors above `32_768` total elements — with storage-alias checking — and across `16_384`-element chunks
  inside single tensors above `65_536` elements); on the GPU, all tracked tensors update in one multi-tensor
  `a·p + b·g` call (16 per dispatch). `ModelEma::new` takes MODEL.md §8.5's 0.9999 / 2000;
  `ema_for_run(total_updates, fraction)` is the `(decay, tau)` of a window of `fraction` of a run (a fine-tune's,
  capped at the default window), for `ModelEma::with_params`.
  The object-safe `EmaState` trait is what checkpoints use.

## `.folo` files (`folo_nn::io`)
- `io::safetensors`: the container. `Container::parse` applies FORMAT.md's acceptance rules exactly (header limit,
  leading `{`, trailing spaces only, no duplicate keys, string-only metadata, exact coverage of the data section);
  every safetensors dtype parses, and `decode` refuses those FOLO does not use with a clear error. `write` uses
  the FOLO layout (descending dtype size, then name; header padded so data starts 8-aligned); `write_file` writes
  a fresh, uniquely named temporary file next to the target (`create_temp_beside`, `create_new`, so it never
  truncates an existing file) and renames it. Consecutive device tensors of one dtype are read back together, up to
  8 MiB at a time, while the batch before is written. `write_file` writes host tensors from their own storage. The
  functions that take an `io::Write` copy each tensor first, so that writer may use the tensors. A tensor that is
  converted to another dtype during a save is an error. The trainer in `folo-vision` downloads its GPU checkpoints in
  its own batches before it calls these functions.
- `Metadata` / `ModelConfig` (detection) and `TaskKind` / `CustomMetadata` / `FileMetadata` (task-agnostic): typed
  `folo.*` keys, validated (format major version, `folo.task`, MODEL.md §3 config rules and `num_classes == len(classes)`
  for detection, `family`/`spec` envelope for custom tasks); unknown keys are kept in `extra` and written back.
- `FoloFile` (any task) and `ModelFile` (detection-only wrapper over `FoloFile`): `open` (memory-mapped) / `from_bytes`
  / `import` (plain safetensors plus caller metadata) validate the namespaces: weights files hold only the model
  namespace; checkpoints must have consistent step counters, a complete `ema.` set covering all floating model tensors,
  and every group parameter in the model; `folo.dtype` must match the tensors.
  `ModelFile::from_open_file` uses an existing handle so a catalog read can inspect the same file even when
  another process replaces the path during the read.
- For [packed detector weights](FORMAT.md#packed-detector-weights), the file reader validates each block layout
  on open and expands the requested weights to F16 on demand. The raw container still describes byte vectors.
  [Training initializers](FORMAT.md#training-initializers) also restore zero WS-QARep branches for transfer.
- `ModelFile::load` / `FoloFile::load(model, &LoadOptions)`: source selection (EMA for inference when present, carrying
  any non-floating buffers from the model namespace; model namespace for training), strict (every offending name listed;
  class lists must be identical for detection) or partial (load matching names, shapes and convertible dtypes; skip and
  report the rest; skip the class-output layers `head.cls.*.out.*` whenever detection class lists differ), `F16 → F32`
  conversion (and `F16` files into an `F16` model as they are), fused files for inference only. `LoadReport` lists the
  loaded, skipped (with reasons) and missing names. Loads of 1 MiB or more run in parallel when every tensor
  is on the host and no two share a storage. Otherwise they go one at a time, so the last of several tied tensors in
  model order wins, as on one thread. Consecutive device tensors of one dtype share an upload of up to 8 MiB.
  Optimizer state and EMAs restore the same way.
- Checkpoints: `save_checkpoint` / `save_checkpoint_any` (`checkpoint_contents_any`) write the model, `ema.*` +
  `ema.__updates`, `optim.*` + `optim.__step`, `sched.__step` and the `folo.train/optim/sched/ema/rng/epoch/best`
  contracts. `ModelFile::resume` and `FoloFile::resume` check and restore all of it and return the schedule, RNG
  streams, epoch and early-stopping state. Resuming then stepping is bit-identical to never having stopped (tested)
  when one FOLO version runs both parts. Kernels may round differently in another version, so a resume across versions
  is not bit for bit: MuSGD's CPU directions, for example, moved by `f32` rounding when their zero padding went.
- Export: `ModelFile::export` / `FoloFile::export(path, F32 | F16, fuse)` take the EMA (or model) tensors, optionally
  fuse Conv+BN in `F32` (`fuse_bn_tensors`), cast floats to `F16`/`F32`, and write a `weights` file (`save_weights`,
  `save_weights_any`, `export_module`, `export_module_any`, `export_tensors`, `export_tensors_any`, plus `write_*` and
  `export_to` into any `io::Write`).
- Model soup (`folo_nn::io::soup`): `soup_files(inputs, output, &SoupOptions)`, in-memory `soup_to_bytes(inputs,
  &SoupOptions)`, single-capable `soup_to_bytes_allow_single(inputs, &SoupOptions)` (used by validation-guided Greedy
  Model Soup when a single candidate wins or during per-candidate evaluation), and upfront `validate_soup_inputs(inputs,
  &SoupOptions)` compute a weighted linear average of compatible `.folo` checkpoints or weights files in exact `f64`
  (rejecting LUT-packed, int8-quantized, quantized-dtype, mismatched-config, or non-finite inputs; combining
  non-floating integer buffers via element-wise max) and write a clean `F32` `weights` file atomically (or serialize it
  to bytes for post-processing such as SWA BatchNorm recalibration and greedy selection), returning `SoupSummary`.
  Tensors are averaged in parallel, each in blocks of 1,024 elements, with the bits of one pass on one thread.
  `SoupOptions` controls `use_ema` (default `true`, preferring `ema.*` per input) and `fuse_bn` (default `false`);
  outputs record `folo.soup` provenance and preserve `folo.coco_fit = "true"` on detection files if and only if every
  included input carries it.

## Example
See the crate docs (`cargo doc -p folo-nn --open`): a two-block model with SGD, the schedule, gradient
accumulation, clipping and EMA in a step loop.

## Benchmarks
`cargo bench -p folo-nn --bench nn` reports BatchNorm train forward + backward (fused vs composite), the SGD, AdamW,
MuSGD and EMA steps over a folo-n-sized parameter set, and `.folo` save / load. The GPU
paths are measured on the real detector by `cargo bench -p folo-vision --bench gpu` (docs/BENCHMARKS.md, "FOLO on the
GPU").

`cargo bench -p folo-nn --bench norm_optim` times the CPU normalisation layers and optimizer steps at folo-n's shapes.
It uses only public API, so a change can be compared by building it on both commits, copying the two executables and
alternating them:

```sh
cargo bench -p folo-nn --bench norm_optim --no-run   # on each commit; copy the printed executable to base.exe / new.exe
for i in 1 2 3 4 5; do RAYON_NUM_THREADS=1 ./base.exe; RAYON_NUM_THREADS=1 ./new.exe; done
```

Medians before → after the AVX2 + FMA BatchNorm kernels and the unpadded CPU MuSGD, on an i7-14700KF, pinned to one
P-core (5 rounds) or eight (3 rounds) at High priority while other jobs used roughly half of the machine (so compare
the ratios, not the absolute times):

| case (forward / backward, ms) | 1 thread | 8 threads |
|---|---|---|
| BatchNorm + SiLU `[8, 16, 160, 160]` | 9.04 / 13.90 → 4.64 / 6.64 | 2.04 / 3.13 → 1.01 / 1.99 |
| BatchNorm + SiLU `[8, 64, 80, 80]` | 8.94 / 13.47 → 4.60 / 5.69 | 1.83 / 3.24 → 0.99 / 1.51 |
| BatchNorm + SiLU `[8, 64, 40, 40]` | 2.33 / 2.90 → 1.08 / 1.31 | 0.45 / 0.57 → 0.22 / 0.28 |
| BatchNorm + SiLU `[8, 256, 10, 10]` | 0.61 / 0.83 → 0.38 / 0.47 | 0.15 / 0.19 → 0.11 / 0.13 |
| MuSGD step, 2.2M parameters | 166 → 83 | 49.7 → 17.5 |

Earlier versions of this page gave 10.15 ms for a MuSGD step. That was the `nn` bench (another parameter set, 2.64M, and
every thread, not pinned) without this load, so it does not compare directly with these runs on a busy machine.

`cargo bench -p folo-nn --bench checkpoint_io` times checkpoints of a folo2-l-like size (28.2M parameters with EMA and
AdamW state, 452 MB), also with public API only. Point `FOLO_BENCH_FILE` at a path to share one checkpoint between the
two executables. Before → after parallel host loads, batched device transfers and blockwise soups, on an i7-14700KF
(28 threads) and an RTX 4080 SUPER on Vulkan, in alternating runs (5 measurements each on the CPU, 3 on the GPU) on a
shared machine:

| case | best, ms | median of medians, ms | speed-up in each round |
|---|---|---|---|
| CPU save into a caller's writer, without the disk | 137 → 63 | 147 → 72 | 1.7–2.3× (6 rounds) |
| CPU save into a file, without `fsync` | 282 → 194 | 306 → 216 | 1.4× (4) |
| CPU strict load (113 MB of the file) | 57 → 35 | 72 → 42 | 1.2–2.0× (6) |
| CPU resume | 329 → 168 | 412 → 202 | 1.8–2.5× (10) |
| CPU soup of three checkpoints | 334 → 90 | 373 → 100 | 3.1–4.8× (10) |
| GPU save into a caller's writer, without the disk | 301 → 151 | 328 → 193 | 1.6–2.2× (6) |
| GPU strict load | 134 → 101 | 162 → 117 | 1.3–2.1× (6) |
| GPU resume | 567 → 304 | 625 → 361 | 1.2–2.1× (6) |

Other work on the machine slowed the old binary down in one round. The last column leaves that round out for the CPU
resume and soup, where it gave 6.9× and 18.8×.

On one thread, the CPU save into a caller's writer and the soup keep a gain (about 2.5× and 1.8×), and the CPU load and
resume take as long as before. `save_checkpoint` also waits for the disk (`fsync`), which can take far longer than
everything above, so a durable save gains much less.

The peak memory of a soup fell from 851 to 700 MB. A process that resumes twice on the GPU peaks at about 1,940 MB
(before: 1,900–1,940 MB). With more resumes the peak rises and levels off at about 2,720 MB after ten, where the old
code stayed near 1,900 MB.
