# folo-gpu

FOLO's GPU layer on [wgpu](https://wgpu.rs): Vulkan, DX12 and Metal natively, WebGPU in the browser. It owns the
device (`GpuContext`: adapter, queue, buffer pool, pipeline cache, command batching), the WGSL compute kernels with
their Rust entry points, and `GpuBackend`, which implements folo-core's `Backend` so folo-core tensors (and autograd)
run on the GPU. Its one workspace dependency is folo-core (folo-nn and folo-test-support are dev-dependencies, for
tests). folo-vision, folo-server, folo-cli and folo-wasm depend on it, folo-nn as a dev-dependency for its GPU tests,
and FOLO Desktop (`apps/desktop`) for local inference.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate doc, module map and re-exports. |
| `src/context/` | `GpuContext`: `device.rs` (adapter selection, device creation, OOM error classification), `memory.rs` (allocation, soft high-water VRAM pressure trimming, `trim_pool_to_budget`, `dynamic_shape_pool_budget`, `OutOfMemory` reclaim-and-retry, uploads), `batch.rs` (the open command batch; `kernel` and `dispatch`), `binds.rs` (bind-group cache), `readback.rs` (single, deferred `Readback`, and single-submission batched readbacks), `wait.rs` (`sync`, submission-targeted waits, device loss, OOM/wgpu error draining), `plan/` (`mod.rs` frozen dispatch lists & forward plans, `alias.rs` cross-size static liveness aliasing), `precompile.rs`, `trace.rs`. |
| `src/pool.rs` | The size-class buffer pool (`GpuBuffer`, `PoolStats`, lock-free atomic `VramCounters`, soft-limit cache capping). |
| `src/memory_budget.rs` | Live & peak memory watermarks (`PeakMemory`), `MemoryLimits`, `MemoryUsage`, `MemoryBudget`, `HeadroomEstimate`, and OOM/limit diagnostics. |
| `src/pipeline.rs` | `KernelDef`, `Spec` (specialisation constants), `Params` (the per-dispatch uniform block), the WGSL `PRELUDE`, `render` and pipeline compilation. |
| `src/pipeline_cache.rs` | Compiled pipelines kept on disk between processes. |
| `src/kernel_list.rs` | The kernel lists `GpuContext::precompile` records and compiles on worker threads in the next run. |
| `src/kernels/` | One Rust entry point per kernel, on raw `wgpu::Buffer`s: validation, specialisation, dispatch. `kernels/mod.rs` lists the modules and which front end uses each (including `kernels/flash_attn/` for Tensor-Core `coop_f16` and portable online-softmax FlashAttention forward & backward). |
| `src/shaders/` | The hand-written WGSL files (below). Many kernels have no file: their source is generated in `src/kernels/`. |
| `src/backend/` | `GpuBackend`: `ops.rs` (core `Backend` methods), `conv_fused.rs` (algebraically exact 4-quadrant `conv2d_up2x` fwd+bwd, fused residual `conv2d_add`, and general 1×1/3×3+ `conv2d_act_cat`), `encode.rs` (calls several ops share, plus `matmul_as` / mixed-dtype `F16 x F16 -> F32` GEMM dispatch), `extra.rs` (Philox-4x32-10 PRNG, mixed-dtype `reduce_as`, fused `rope2d`, fused `qkv_qk_norm_rope2d`, fused `flash_attn`, `muon_step_many`, and batched `cast_many_f32_to_f16` helpers), `vision.rs` (`detect_candidates`, `detect_candidates_with_iou`, `detect_candidates_with_stats`, `try_sppf_maxpool3`, `try_project_upcat2x`, fused `peak_suppress` forward & backward, and WebGPU-portable inference helpers `group_norm_film_act` and `qk_rmsnorm_rope2d`), `fdr_mhc.rs` (FOLO v2 `try_channel_scale_f32_gate`, `try_fdr_summary`, and `try_conv1x1_sites_add`), `norm.rs` (fused `LayerNorm`, `RMSNorm`, `GroupNorm`, `GroupNorm+FiLM+Act`, `softmax_backward`, `reduce_var`, zero-copy channel-slice `BatchNorm` and 2×2 `upsample_nearest2d_backward` hooks), `adaln_swiglu.rs` (fused `LayerNorm+AdaLN` and `SwiGLU`/`SwiGLU-split` hooks), `sites.rs` (candidate-first detection hooks plus IoU-fused `detect_decode_sites_with_iou`), `convert.rs`, `storage.rs`, `plan.rs` (`ForwardPlans`, including multi-input `run_many` and per-owner `set_max_plans` / `max_plans`), `mod.rs` (`is_device_lost`, `is_out_of_memory`, deferred downloads). |
| `src/tensor.rs` | `GpuTensor`: a standalone buffer + shape + dtype handle for kernel-level work. |
| `src/detect.rs` | The task-aligned assigner and the detection loss on folo-core GPU tensors. |
| `src/distill.rs` | The fused distillation term (class and DFL KL against a teacher, docs/MODEL.md §8.9) on folo-core GPU tensors. |
| `src/profile.rs` | Per-kernel GPU timings (`FOLO_GPU_PROFILE=1`). |
| `src/dtype.rs`, `src/error.rs` | Buffer element types; `GpuError` (including `DeviceLost`, `OutOfMemory`, and `Limit`). |
| `src/tests/` | The GPU tests (unit tests, compiled with `cargo test`; `kernel_list.rs`, `pool.rs` and `pipeline_cache.rs` also have unit tests of their own): `backend/` (the backend against folo-core's CPU backend, by area) and kernel-level files (`gemm.rs`, `conv.rs`, `coop.rs`, `elementwise.rs`, `f16.rs`, `backend_net.rs`, ...) plus runtime tests (`runtime.rs`, `readback.rs`, `pool.rs`, `binds.rs`, `plan.rs`, `precompile.rs`, `pipeline_cache.rs`). |
| `tests/gpu/` | Unified crate-root integration test binary (`main.rs` shared harness + 16 topic modules): `amp_and_rope2d.rs` (RoPE2d, `qk_norm` TC attention, `reduce_sum_as`, `matmul_scaled_as`, `!shader_f16` fallbacks), `amp_shadow_and_oom.rs` (`cast_many_f32_to_f16`, `prewarm_f16_caches`, `AdamW`/`Sgd`/`MuSgd` auto-refresh, `vram_stats()`, OOM/limit guards, soft VRAM trimming), `conv_up2x.rs`, `conv_add.rs`, `conv_cat_train.rs` (`conv2d_up2x`, `conv2d_add`, `conv2d_act_cat` F32/F16/TC/`!shader_f16`/split-K parity, FD checks, `GradScaler`, `ForwardPlans`, tape VRAM, NaN/zero-dim), `coop_small_n.rs` (small-`N` coop GEMM / conv), `det_box_spec.rs` (`det_box.wgsl` loss specialization & extreme logits), `detect_iou.rs` (fused GPU IoU score fusion in `detect.wgsl`), `flash_attn.rs`, `flash_attn_edges.rs`, `fused_world_ops.rs` (WebGPU-portable single-dispatch `adagn_act` & `qk_rmsnorm_rope2d` F32/F16 parity, `folo_nn::RmsNorm + RoPE2d` match, zero-variance/extreme-scale/NaN edges, single-dispatch tracing, `ForwardPlans`), `inline_dfl_sppf_upcat.rs` (inline DFL moments/entropy `STATS_MASK` in `detect.wgsl` & `sites_decode.wgsl`, fused 3-stage `sppf_maxpool3` across all 3 tiers, batched & v2 `project_upcat2x` + TC routing), `qkv_rope.rs` (fused `qkv_qk_norm_rope2d` & `FlashAttention` F32/F16/TC/non-TC/`!shader_f16` parity, NaN/causal-Inf/zero-dim, FD checks, `GradScaler`, `ForwardPlans`, VRAM), `group_norm_split.rs` (spatial-split GroupNorm + FiLM/GELU/SiLU fwd/bwd, `ForwardPlans`, portable fallback), `peak_suppress.rs` (fused `peak_suppress` fwd+bwd, FD, `GradScaler`, 3-level dispatch collapse, zero-dim `poison_uninit`), `pool_plan_vram.rs` (cross-size `ForwardPlans` aliasing under `poison_uninit`, `BufferPool` 1-bucket-up reuse & VRAM bounds). |
| `benches/` | `common/mod.rs` (shared bench helpers), `gemm.rs`, `conv.rs`, `conv_model.rs`, `pointwise.rs`, `spatial.rs`, `halo.rs`, `project.rs`, `elementwise.rs`, `backend.rs`, `pooling.rs`, `norm_softmax.rs`, `vision.rs`, `readback.rs`, `fused_world_ops.rs`, `flash_attn.rs`. |

Integration tests live under `tests/gpu/` (`main.rs` + topic modules); there is no `build.rs`.

### How shader source is assembled

A kernel is a `KernelDef { name, storage, source }` in a `src/kernels/` module, listed in that module's `DEFS`.
Its `source` is either `Source::Static(include_str!("../shaders/<file>.wgsl"))` or `Source::Generated(fn)`, a Rust
function that returns WGSL for a `Spec`. Generators either concatenate files with shared snippets
(`unary_fn.wgsl`, `bn_common.wgsl`, `bn_welford.wgsl`, `detect_common.wgsl` — shared across `tal_*`, `det_*`, `dfl_stats.wgsl`, `detect.wgsl`, `sites_class.wgsl`, `sites_decode.wgsl`, `sites_decode_iou.wgsl`, and `kd_*.wgsl`, `kd_common.wgsl`, the `E` / `V4` / `OUT` aliases of
`kernels::vec_prelude`) or write the whole source in Rust: the GEMM and implicit-GEMM convs (`kernels/gemm/`,
`kernels/conv/`), tensor cores (`kernels/coop/shader.rs`), `kernels/ew.rs`, `kernels/strided/`,
`kernels/pool_grad/`, Muon and the multi-tensor optimizer kernels. There is no include mechanism inside WGSL.
`pipeline::render` then puts `Spec::header` (`enable f16;` and `enable wgpu_cooperative_matrix;` when asked,
`alias T = f32|f16`, one `const` per specialisation constant) and `PRELUDE` (the uniform block and `pu` / `pi` /
`pf` / `linear_id`) in front. `Spec::header` omits `enable subgroups;` because Naga 30 rejects that directive; native
subgroup built-ins are enabled via `wgpu::Features::SUBGROUP` alone, while `Spec::subgroups(true)` selects the subgroup
WGSL variant and tags the pipeline cache key. When `kernels::use_subgroups(ctx)` is true (native adapters with
`SUBGROUP` and subgroup width `(32, 32)`; always `false` on `wasm32` / browser WebGPU), reductions (`reduce_rows`,
`softmax`), BatchNorm (`bn_stats`, `bn_finalize`, `bn_bwd_reduce`, `bn_bwd_finalize`), depthwise weight gradients
(`conv2d_depthwise_grad`), partial weight-gradient slab reductions (`conv2d_wgrad_reduce`, 8-column small-weight path;
large weights use a zero-barrier flat 1-D `vec4` path), detection loss reductions (`det_bce_fwd`, `det_combine`), and gradient-norm partials
(`norm_partials_many`) dispatch 1-barrier 32-wide subgroup variants (and `topk` selection passes for `d > 512`
dispatch a 2-barrier 32-wide subgroup reduction per pass, skipping the second barrier on the final pass) with a
portable shared-memory tree fallback otherwise, and `unscale_check*` coalesces overflow flags via `subgroupAny` with
no workgroup barrier (direct per-element `atomicOr` otherwise). Every file in `src/shaders/` opens with a
comment saying what it computes, in most files followed by its `Spec` constants and its parameter words; the bindings
come next.

### From an op to its files

There is no strict naming convention, but the chain is regular. A folo-core op reaches `GpuBackend`'s method of the
same name in `src/backend/ops.rs`, which calls an entry point in the `src/kernels/` module for that kind of work
(not one module per op). That entry point dispatches one or more `KernelDef`s; a kernel's `name` is usually the stem
of its shader file where it has one (`softmax` and `softmax.wgsl`, `tal_topk` and `tal_topk.wgsl`), with a few
exceptions: `max_pool2d` (`maxpool.wgsl`), `conv2d_depthwise` (`depthwise.wgsl`), and the `det_kd_*` distillation
kernels (`kd_*.wgsl`). Tests are grouped by area, not by op.

| Op (folo-core) | `GpuBackend` method | Kernel entry point | WGSL | Test against the CPU |
|---|---|---|---|---|
| unary, binary, comparisons, `where` | `unary`, `unary_backward`, `binary`, `where_cond` (through `GpuBackend::ew` in `encode.rs`) | `kernels::ew::elementwise` | generated in `ew.rs` | `src/tests/backend/elementwise.rs` |
| sum / mean / max / min, var, argmax / argmin | `reduce`, `reduce_as` (in `backend/extra.rs`), `reduce_var` | `kernels::reduce::{reduce_split, reduce_split_as, reduce_var, arg_reduce}` (in `reduce/mod.rs`, `reduce/var.rs`, `reduce/arg.rs`: ceiling-division split-K for `Sum`/`Max`/`Min` from `GpuBackend` including mixed-dtype `F16 -> F32` / `F32 -> F16` via `reduce_split_as`, plus `Mean` in `reduce_split` directly; `vec4` loads/stores on rows and columns, 32-wide subgroup reductions on rows; single-pass register-cached & split-K Chan `reduce_var_rows` + `vec4` `reduce_var_cols`; workgroup-parallel `vec4` + subgroup + split-K `arg_reduce_rows` for contiguous rows) | `reduce_rows.wgsl`, `reduce_cols.wgsl`, `arg_reduce.wgsl`, `arg_reduce_rows.wgsl`; generated in `var.rs` | `src/tests/backend/reduce.rs`, `src/tests/reduce.rs`, `tests/gpu/amp_and_rope2d.rs` |
| softmax, log-softmax | `softmax`, `softmax_backward` | `kernels::reduce::softmax_dim` (online row softmax when `inner == 1`, 1 read up to 1,024 elems / 2-pass online above; `softmax_cols` otherwise, register-cached for `D ≤ 32` and 2-pass online above); `kernels::softmax_bwd::softmax_backward_dim` (fused `vec4` register-cached rows with 1-barrier subgroups / portable tree fallback, and `vec4` coalesced columns) | `softmax.wgsl`, `softmax_cols.wgsl`; generated in `softmax_bwd.rs` | `src/tests/backend/reduce.rs`, `src/tests/backend/norm.rs` |
| LayerNorm (+ AdaLN), RMSNorm | `layer_norm`, `layer_norm_backward`, `layer_norm_adaln`, `layer_norm_adaln_backward`, `rms_norm`, `rms_norm_backward` | `kernels::layer_norm::*` (in `layer_norm/{mod,adaln,shader}.rs`: fused `vec4` register-cached rows with 1-barrier 32-wide subgroups / portable tree fallback, native `F32` and `F16` activations with `F32` or `F16` params & zero-copy strided `(offset, row_stride)` per-batch AdaLN modulation, `F32` stats & param grads, extreme-scale `ldexp` normalization guard, and coalesced split-K `(32, 8)` column/sequence parameter gradients) | `layer_norm_fwd.wgsl`, `layer_norm_bwd_dx.wgsl`; generated in `layer_norm/shader.rs` | `src/tests/backend/norm.rs`, `src/tests/backend/adaln_swiglu.rs`, `src/tests/backend/group_norm.rs` |
| SwiGLU, SwiGLU-split | `swiglu`, `swiglu_backward`, `swiglu_split`, `swiglu_split_backward` | `kernels::swiglu::*` (native `F32`/`F16` `vec4` & scalar `silu(gate) * up` with zero-copy row-strided views and packed `[..., 2*H] -> [..., H]` single-dispatch fwd/bwd recomputing `sigmoid(gate)` in registers) | generated in `swiglu.rs` | `src/tests/backend/adaln_swiglu.rs` |
| 2-D spatial RoPE & fused QKV+QK-RMSNorm+RoPE2d | `rope2d`, `qkv_qk_norm_rope2d`, `qkv_qk_norm_rope2d_backward` (in `backend/extra.rs`) | `kernels::rope::{rope2d, qkv_qk_norm_rope2d_fwd, qkv_qk_norm_rope2d_bwd}` (in `rope/{mod,qkv,qkv_shader}.rs`: `F32`/`F16` activations, weights, and trig tables independently; single-dispatch QKV split + `ldexp` scale-safe QK-RMSNorm + 2-D RoPE forward, fused `dQKV` + split-K `(32, 8)` `dW_Q`/`dW_K` backward) | `rope2d.wgsl`; generated in `rope/qkv_shader.rs` | `tests/gpu/amp_and_rope2d.rs`, `tests/gpu/qkv_rope.rs` |
| FlashAttention | `flash_attn`, `flash_attn_backward` (in `backend/extra.rs`) | `kernels::flash_attn::{flash_attn_forward, flash_attn_backward}` (in `flash_attn/{mod,fwd_coop,fwd_scalar,bwd,bwd_coop,bwd_scalar}.rs`: online `F32` softmax saving only `[B, H, N]` `LSE`, `coop_mat16x16<f16> -> f32` Tensor-Core path across all `N` with zero shared-memory transposes, register-resident `A` fragments, swizzled bank-conflict-free `Ss`, non-contracted `no_fma` logit scaling, coalesced `vec4<f16>` I/O, forward adaptive `BR ∈ {16, 32, 64}` / `BC ∈ {32, 64}` (`<= 32 KiB` SMEM) with unrolled scalar `F32` accumulators and `32768.0` `P` prescaling, persistent `coop_mat16x16<f32, C>` backward accumulators with `OUTER ∈ {16, 32, 64}`, `bwd_dq` double-buffered prefetch, `vec4` `bwd_d`, and subgroup-uniform `P^T`/`dS` dynamic scaling, plus portable `vec4` tiled & general streaming `F32`/`F16` paths and `Br = 16` small-`N` occupancy) | generated in `flash_attn/` | `tests/gpu/flash_attn.rs`, `tests/gpu/flash_attn_edges.rs` |
| GroupNorm (+ FiLM + GELU/SiLU) | `group_norm`, `group_norm_backward`, `group_norm_film_act`, `group_norm_film_act_backward` | `kernels::group_norm::*` (in `group_norm/{mod,shader,split,split_shader}.rs`: fused NCHW `[N, C, H, W]` forward & backward with optional per-`(n, c)` FiLM `(1 + scale) * y + shift` supporting zero-copy strided `(offset, row_stride)` slices and optional `GELU`/`SiLU` epilogue, native `F32` and `F16` activations and params, `F32` stats & param/FiLM grads, `HW_VEC4` and cross-channel `VEC4` register-cached rows with 1-barrier 32-wide subgroups / portable tree fallback, spatial-split two-pass forward & backward `dx` when `N * G < 256` and `units > GN_CACHE_MAX`, extreme-scale `ldexp` guard, split-K per-channel `dweight`/`dbias`, and single-read per-`(n, c)` FiLM/param reduction) | `group_norm_fwd.wgsl`, `group_norm_bwd_dx.wgsl`, `group_norm_stats_part.wgsl`, `group_norm_apply_split.wgsl`, `group_norm_bwd_dx_part.wgsl`, `group_norm_bwd_dx_apply.wgsl`; generated in `group_norm/{shader,split_shader}.rs` | `src/tests/backend/group_norm.rs`, `src/tests/backend/group_norm_film_act.rs`, `tests/gpu/group_norm_split.rs` |
| top-k | `topk` | `kernels::reduce::topk` (workgroup-parallel bitonic sort for `d ≤ 512`; `k`-pass selection with 32-wide subgroup reductions and a portable shared-memory tree fallback above) | `topk.wgsl` | `src/tests/backend/reduce.rs`, `src/tests/backend/index.rs` |
| matmul | `matmul`, `matmul_as` (in `backend/encode.rs`) | `kernels::gemm::gemm`, `kernels::coop::encode_gemm` (supports `alpha * (a @ b)` and `F16 x F16 -> F32` output via Tensor Cores or `OUT_F32` GEMM) | generated in `gemm/shader.rs`, `coop/shader.rs` | `src/tests/backend/matmul.rs`, `src/tests/gemm.rs`, `tests/gpu/amp_and_rope2d.rs` |
| conv2d and its gradients | `conv2d`, `conv2d_act`, `conv2d_add`, `conv2d_up2x`, `conv2d_backward_input`, `conv2d_backward_weight(_as)`, `conv2d_up2x_backward_input`, `conv2d_up2x_backward_weight_as` (`conv_fused.rs`) | `kernels::conv::{conv2d, conv2d_input, conv2d_input_add, conv2d_up2x, conv2d_up2x_backward_input, conv2d_up2x_backward_weight_as, conv2d_backward_input, conv2d_backward_weight_as}` (direct 3×3 strips in `conv/halo.rs` and `conv/halo/shader.rs` (dispatch and parity cases in `conv/halo/detector_tests.rs`), 16×16 shared-memory tiled + `vec4` depthwise forward for stride-1 `2..=7` kernels, 16×16 tiled stride-1 / phase-unrolled stride-2 / `VX4` depthwise input-gradient paths, fused F32-register residual epilogue `gemm_res` / `coop_gemm_res` / `conv_split_finish_res`, and algebraically exact 4-quadrant `conv2d_up2x` with 2.25× fewer MACs + exact `4×4 s2 p1` backward) | generated (`gemm/shader.rs`, `conv/`, `coop/shader.rs`); `depthwise.wgsl` | `src/tests/backend/conv.rs`, `src/tests/conv.rs`, `src/tests/coop_conv/`, `tests/gpu/conv_up2x.rs`, `tests/gpu/conv_add.rs` |
| conv over a concatenation (1×1 & general k×k, infer + train) | `conv2d_act_cat` (`conv_fused.rs`) | `kernels::conv::conv2d_cat` (`conv/forward.rs`, using `gemm_cat.rs` for 1×1 and `CONV_MODE=1, CAT` in `gemm`/`coop` with split-K for 3×3+) | generated | `src/tests/backend/conv_cat.rs`, `tests/gpu/conv_cat_train.rs` |
| top-down detector projection | `try_project_upcat2x` (`backend/vision.rs`) | `kernels/vision/project.rs` projects the coarse channels once per cell and continues with the fine-grid channels (`B ∈ 1..=65535`, v1 & v2 neck tuples) | `project_upcat2x.wgsl` and generated FMA loops | `kernels/vision/project.rs`, `tests/gpu/inline_dfl_sppf_upcat.rs` |
| SPPF 3-stage max-pool-and-concat | `try_sppf_maxpool3` (`backend/vision.rs`) | `kernels::pooling::sppf_maxpool3` (`[B, C, H, W] -> [B, 4*C, H, W]` across `PLANE_VEC4`, `PLANE_SCALAR`, and `TILED_16X16`) | generated in `pooling.rs` | `tests/gpu/inline_dfl_sppf_upcat.rs` |
| max / avg / adaptive pooling and gradients | `max_pool2d`, `max_pool2d_values` (inference, skips `i64` indices within `maxpool` limits), `avg_pool2d`, `adaptive_avg_pool2d`, their `_backward` | `kernels::pooling::max_pool2d` (values only; whole-plane `PLANE_VEC4` and 32×16 `TILED_VEC4` separable stride-1 `{3,5,7}` same-pad fast paths, 16×16 scalar tiled stride-1 `2..=7`, and `vec4` 2×2 stride-2), `kernels::pool_grad::*` (whole-plane `PLANE_VEC4` and 32×16 `TILED_VEC4` stride-1 max fwd/bwd in `pool_grad/max_tiled.rs`, 16×16 scalar tiled fallback, `vec4` 2×2 stride-2 avg fwd/bwd, GAP 1×1 via `reduce_split` + `adaptive_gap_bwd`) | `maxpool.wgsl`; generated in `pooling.rs`, `pool_grad/` | `src/tests/backend/pooling.rs` |
| nearest upsampling | `upsample_nearest2d`, `upsample_nearest2d_backward` | `kernels::layout::upsample_nearest2d` (`upsample_2x_vec4` fast path for 2×2 even widths), `kernels::pool_grad::upsample_nearest2d_backward` (`pool_2x2_s2_vec4` fast path for 2×2 even widths with zero-copy `STRIDED` channel-slice support) | `upsample.wgsl`; generated | `src/tests/backend/pooling.rs` |
| space-to-depth 2×2 | `space_to_depth_2x2` | `kernels::layout::space_to_depth_2x2` (single-dispatch zero-atomic NCHW `[B, C, 2·oh, 2·ow] → [B, 4·C, oh, ow]` for `F32` and packed `F16`) | generated in `layout.rs` | `src/tests/layout.rs` |
| index ops | `index_select`, `index_add`, `gather`, `scatter_add`, `index_select_backward`, `gather_backward` | `kernels::strided::*` (`vec4` fast paths for `index_select`, `gather`, `index_add`, and `scatter_add`, plus direct zero-cleared backward) | generated in `strided/` | `src/tests/backend/index.rs` |
| copies, casts, fills | `copy_strided`, `copy_into`, `cast`, `cast_many_f32_to_f16` (in `backend/extra.rs`), `full` | `kernels::strided::*`, `kernels::cast_many::cast_many_f32_to_f16` (chunked up to `min(16, max_storage_buffers / 2)` pairs per dispatch, partitioning 4-aligned `vec4` and unaligned tensors, bit-exact IEEE-754 RNE) | `cast_many.wgsl`; generated in `strided/`, `cast_many.rs` | `src/tests/backend/transfer.rs`, `tests/gpu/amp_shadow_and_oom.rs` |
| train-mode BatchNorm + activation | `batch_norm_act`, `batch_norm_act_backward` | `kernels::norm::{batch_norm_forward_strided, batch_norm_backward_strided}` (in `norm/mod.rs`, `norm/fused.rs`: single-dispatch register-cached `bn_fused_fwd`/`bn_fused_bwd` up to 8,192 elems/ch with `WG=512, REGS=4` for narrower backward, streaming 2-pass `WG=512` single-dispatch up to 25,600 elems/ch at `C >= 32` and 102,400 elems/ch at `C >= 64` with 1-barrier subgroups / portable fallback, 3-pass split-K with NCHW `(C, chunks)` grid and 2-units/thread 3D `bn_apply`/`bn_bwd_dx`, and zero-copy `STRIDED` channel-slice views across all tiers) | `bn_*.wgsl`; generated in `norm/fused.rs` | `src/tests/amp.rs`, `src/tests/backend/batch_norm.rs`; folo-nn `tests/gpu/main.rs` |
| optimizer updates, clipping, loss-scaler unscale | `optimizer_step(_many)`, `norm_partials_many`, `scale_many`, `unscale_check(_many)` | `kernels::optim::*` (`vec4` fast paths on 4-aligned tensors, partitioning mixed-alignment multi-tensor batches so 4-aligned tensors stay vectorized; fused two-pass `optim_cautious_{count,apply}` for cautious coupled/decoupled SGD) | `optim.wgsl`; generated `_many` kernels | `src/tests/reduce.rs`, `src/tests/backend/reduce.rs`; folo-nn `tests/gpu/main.rs` |
| Muon (MuSGD) | `muon_step_many` | `kernels::muon::muon_step_many` (Polar-FOLO + `Polar3-CS9` / `muon_s8`, fused NorMuon row-wise EMA + Frobenius preservation, Cautious sign-agreement masking, per-item LR fusion, and fused depthwise Polar LMO) | generated in `muon/{shader,post}.rs` | `src/tests/muon.rs`; folo-nn `tests/gpu/muon.rs` |
| letterbox, packed `u8` upload/normalize | `letterbox_rgb8` | `kernels::vision::{letterbox_rgb8, u8_to_float_scale, rgb8_hwc_to_chw_norm, upload_u8_scaled, upload_rgb8_hwc_to_chw_norm}` (two-pass packed-`u32` box prefilter for `fx·fy ≥ 4` + coalesced `vec4<T>` letterbox) | `letterbox_prefilter.wgsl`, `letterbox.wgsl`; generated in `vision.rs` | `src/tests/vision.rs`; folo-vision `tests/gpu/main.rs` |
| [Local RGB feedback](../../docs/WORLD.md#local-rgb-feedback) | `folo_gpu::color_feedback` | `kernels::vision::rgb_feedback` | `color_feedback.wgsl` | folo-world `tests/gpu.rs` and `tests/batched_rollout/gpu.rs` |
| [Learned motion feedback](../../docs/notes/motion-feedback.md) | `folo_gpu::motion_feedback` | `kernels::vision::rgb_feedback`, `vision/{readout,weights}.rs` | `motion_feedback.wgsl` | folo-world `tests/gpu.rs` and folo-omni rollout tests |
| [Forecast midpoints](../../docs/GPU.md#forecast-midpoints) | `folo_gpu::try_forecast_midpoint` | `kernels::vision::forecast_midpoint` | generated in `kernels/vision.rs` | folo-world `tests/model_and_sampler/forecast.rs` and `benches/endpoint.rs` |
| [WebGPU-portable fused World/Omni ops](../../docs/GPU.md#webgpu-portable-fused-world-and-omni-kernels) | `folo_gpu::group_norm_film_act`, `folo_gpu::qk_rmsnorm_rope2d` (`backend/vision.rs`, `GpuTensor`) | `kernels::vision::adagn::group_norm_film_act` (`adagn_act`), `kernels::vision::rope_norm::qk_rmsnorm_rope2d` (`qk_rmsnorm_rope2d`) | `adagn_act.wgsl`, `qk_rmsnorm_rope2d.wgsl` | `tests/gpu/fused_world_ops.rs` |
| detection candidates | `detect_candidates`, `detect_candidates_with_iou`, `folo_gpu::detect_candidates_with_stats` (in `backend/vision.rs`) | `kernels::vision::{detect_candidates, detect_candidates_with_iou, detect_candidates_with_iou_stats}` | `detect.wgsl` (after `detect_common.wgsl` and `detect_winner.wgsl`, register-cached DFL for `R <= 32`, optional fused `F32` IoU score fusion with exact first-class tie-breaking and inline `STATS_MASK` DFL moments/entropy) | `src/tests/sites.rs`, `tests/gpu/detect_iou.rs`, `tests/gpu/inline_dfl_sppf_upcat.rs` |
| PeakSuppress (`o2o` spatial competition) | `peak_suppress`, `peak_suppress_backward` (in `backend/vision.rs`) | `kernels::peak_suppress::{peak_suppress_forward, peak_suppress_backward}` (single-dispatch `16×16` tiled forward with independent `F32`/`F16` inputs and atomic-free deterministic backward recomputing `3×3` argmax in shared memory with `F32` `d_alpha` reduction) | generated in `peak_suppress.rs` (after `detect_common.wgsl`) | `tests/gpu/peak_suppress.rs` |
| FOLO v2 FDR & mHC inference fusions | `try_channel_scale_f32_gate`, `try_fdr_summary`, `try_conv1x1_sites_add` (in `backend/fdr_mhc.rs`) | `kernels::vision::fdr_mhc::{channel_scale_f32_gate, fdr_summary, conv1x1_sites_add}` (WebGPU-portable single-dispatch kernels with native `f16` + packed-`u32` fallback) | generated in `kernels/vision/fdr_mhc.rs` | `src/kernels/vision/fdr_mhc.rs`; folo-vision `model/v2/{fdr,mhc,lazy}.rs` |
| candidate-first detection | `conv2d_act_sites`, `detect_class_sites`, `detect_decode_sites`, and `folo_gpu::{detect_decode_sites_with_stats, detect_decode_sites_with_iou, detect_decode_sites_with_iou_stats}` (in `backend/sites.rs`) | `kernels::conv::conv2d_sites`, `kernels::detect_sites::*` | `sites_*.wgsl` (`sites_class` / `sites_decode` / `sites_decode_iou` after `detect_common.wgsl`, with `detect_winner.wgsl` for class selection and inline `STATS_MASK` DFL moments/entropy); generated | `src/tests/sites.rs`, `tests/gpu/detect_iou.rs`, `tests/gpu/inline_dfl_sppf_upcat.rs` |
| assigner, detection loss & DFL stats (not `Backend` methods) | `folo_gpu::detect::{assign, detection_loss, multi_label_candidates, multi_label_candidates_iou, dfl_stats}` (device-cached static anchors, optional per-GT `ImageGt::weights`) | `kernels::detect::*` (`HAS_WEIGHTS`-specialized `tal_targets`, 32-wide subgroup `det_bce_fwd` & `det_combine`, fused VFL/QFL/S-AEIoU/CRPS-DFL, 128-bit `det_candidates` & zero-transpose IoU-screened `det_candidates_iou`, single-pass `det_dfl_stats`) | `tal_*.wgsl`, `det_*.wgsl`, `dfl_stats.wgsl`, `detect_common.wgsl` | `src/tests/reduce.rs`; folo-vision `tests/gpu/` (`loss.rs`, `loss_math.rs`, `lazy_head.rs`) |
| distillation term (not a `Backend` method) | `folo_gpu::distill::{distill_loss, distill_loss_with_context}` | `kernels::distill::*` | `kd_*.wgsl` (after `detect_common.wgsl`) | folo-vision `tests/gpu/distill.rs` |
| deterministic Philox PRNG | `rand_uniform_philox`, `rand_normal_philox` (in `backend/extra.rs`) | `kernels::rng::{rand_uniform_philox, rand_normal_philox}` | `philox_rng.wgsl` | `src/tests/rng.rs` |

`GpuTensor` (`src/tensor.rs`) has one kernel module of its own that the backend does not use: `kernels::elementwise`
(`unary.wgsl`, `binary.wgsl`, `bias_act.wgsl`, tested in `src/tests/elementwise.rs`). It shares `kernels::layout`,
`kernels::pooling` (`maxpool.wgsl`, tested in `src/tests/layout.rs`), `kernels::reduce`, `kernels::gemm` and
`kernels::conv` with the backend.

## Start here

1. `docs/GPU.md`, the first diagram: the three layers and who calls whom.
2. `KernelDef`, `Spec` and `render` in `src/pipeline.rs`: what a kernel is and how its WGSL is built.
3. A small module end to end: `src/kernels/layout.rs` (`upsample_nearest2d`) and `src/shaders/upsample.wgsl`.
4. `GpuContext::kernel` and `GpuContext::dispatch` in `src/context/batch.rs`: compile or fetch, then encode.
5. `impl Backend for GpuBackend` in `src/backend/ops.rs`: how each folo-core op maps onto the kernels.
6. `src/tests/backend/fixtures.rs`, `check`: how an op is compared with the CPU backend, forward and gradients.

## Common changes

| To do this | Touch these files |
|---|---|
| Add a kernel | The WGSL in `src/shaders/<name>.wgsl` (or a generator in Rust); a `KernelDef` and the entry point in `src/kernels/<area>.rs`, added to that module's `DEFS` (a new module also goes into `all_defs` in `src/kernels/mod.rs`); a bound in `src/kernels/bounds.rs` if the generated source grows with a constant; a test in `src/tests/<area>.rs`; the kernel table in `docs/GPU.md`. `docs/GPU.md`, Adding a kernel, has the steps. |
| Run a folo-core op on the GPU | The method in `src/backend/ops.rs` (or `src/backend/sites.rs`), calling a `src/kernels/` entry point; a `check` case in `src/tests/backend/<area>.rs`; the op mapping in `docs/GPU.md`, folo-core backend. |
| Support a new folo-core unary op | `unary_code` and `push_ew_op` in `src/kernels/ew.rs`; the op list in `src/tests/backend/elementwise.rs`. |

A kernel missing from its module's `DEFS` cannot be precompiled from a kernel list. Once such a kernel has run,
`GpuContext::kernels_without_registry` names it, and `src/tests/precompile.rs` and GPU training tests in folo-nn and
folo-vision assert that list is empty.

## Tests and benchmarks

```text
cargo test -p folo-gpu                        # every kernel and the backend against CPU references
cargo bench -p folo-gpu --bench gemm          # also: conv, conv_model, elementwise, backend, pooling, norm_softmax, vision, readback, fused_world_ops, flash_attn
cargo bench -p folo-gpu --bench pointwise     # original vs automatic 1×1 tiles at batch 1
cargo bench -p folo-gpu --bench spatial       # original vs automatic 3×3 tiles at batch 1
cargo bench -p folo-gpu --bench halo          # shared 3×3 input rows for flow models and FOLO-n
cargo bench -p folo-gpu --bench project       # detector neck, including 2× nearest expansion
```

- The GPU tests ask for the shared context (`gpu!()`, or `dev!()` for the backend tests) and return early, printing a
  note, when there is no hardware adapter. CI runners have none, so there they pass without running: run them on a
  machine with a GPU.
- Software adapters (WARP, llvmpipe) are skipped too unless `FOLO_GPU_TEST_SOFTWARE=1`.
- `FOLO_GPU_BACKEND=dx12` (or `vulkan`, `metal`) and `FOLO_GPU_ADAPTER=<index | name>` pick what the tests run on.
- Nothing is `#[ignore]`d. Keep GPU test runs short (`AGENTS.md`): the GPU is often shared.
- Benches: `gemm` (GFLOPS, f32 and f16, transposed, batched), `conv` (conv2d at YOLO-typical shapes), `conv_model`
  (folo-n and folo-s forward convs at batch 16), `pointwise` (FOLO-n 1×1 projection tiles, including concatenated inputs),
  `spatial` (small 3×3 inference tiles at batch 1), `halo` (direct 3×3 strips in FOLO-n, World and Omni),
  [`project`](../../docs/GPU.md#projecting-coarse-detector-features) (batch-one top-down projections),
  `elementwise` (bandwidth of memory-bound kernels), `backend` (a
  YOLOv8n-shaped network on the GPU backend against the CPU backend), `pooling` (max/avg/adaptive pooling and 2×2
  upsample backward), `norm_softmax` (LayerNorm, GroupNorm, RMSNorm, and softmax forward/backward bandwidth), `vision` (`letterbox_rgb8` across 640p–4K resolutions in f32 and f16), `readback` (single-submission batched multi-tensor readbacks vs sequential, and pipelined deferred readbacks vs synchronous), `fused_world_ops` (single-dispatch `adagn_act` and `qk_rmsnorm_rope2d` vs unfused composites across World/Omni Nano and Small shapes in f32 and f16), `flash_attn` (paired A/B forward & backward `F32`, `F16` scalar, and `F16` Tensor-Core FlashAttention across AreaAttention, AIFI, large/small `N`, `hd = 32..128`, and causal shapes).

## Further reading

- [docs/GPU.md](../../docs/GPU.md): the device, buffer pool, batching, pipeline cache, every kernel, GEMM and
  tensor-core design, the folo-core backend.
- [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md): where this crate sits.
- [docs/WASM.md](../../docs/WASM.md): the browser build.
- [crates/folo-core](../folo-core/README.md): the `Backend` trait this crate implements and the CPU reference.
