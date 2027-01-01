# folo-core

The bottom of FOLO's stack: n-d tensors, dtypes, shapes and layouts, define-by-run reverse-mode autograd,
mixed precision, a seeded RNG, the `Backend` trait every device implements with its registry, and the built-in CPU
backend with its kernels. It depends on no other workspace crate. folo-gpu, folo-nn, folo-vision, folo-bench,
folo-server and folo-wasm depend on it (folo-cli as a dev-dependency), and FOLO Desktop (`apps/desktop`) uses it for
local inference. folo-gpu implements its `Backend` and registers itself at run time; folo-core never depends on a GPU
API.

## Where things are

| Path | What it holds |
|---|---|
| `src/lib.rs` | Crate doc with a runnable example, the module map and the re-exports. |
| `src/tensor.rs` | `Tensor`: construction, inspection, data access; `Tensor::track` / `track_saved` (attach a backward node to an op's result) and the public `Tensor::custom_op` / `custom_op_only_saved` / `custom_op_no_saved`. |
| `src/ops/` | Every tensor op, as `Tensor` methods: `elementwise.rs` (including `gelu`), `reduce.rs` (including `reduce_sum_as`), `norm/` (`mod.rs`: `layer_norm`, `rms_norm`, `group_norm`; `adaln.rs`: fused `layer_norm_adaln`; `group_film.rs`: fused `group_norm_act` / `group_norm_film_act`; `tests.rs`), `swiglu.rs` (fused `swiglu` / `swiglu_split`), `rope.rs` (fused `rope2d`, `qkv_qk_norm_rope2d`), `flash_attn.rs` (fused `flash_attn`, `flash_attn_with`, `fused_qkv_flash_attn`), `nn.rs` (matmul / `matmul_as` / `matmul_scaled_as`, conv, pooling, upsampling), `conv_up2x.rs` (algebraically exact 4-quadrant `conv2d_up2x` and fused residual epilogue `conv2d_add`), `view.rs` (including `pixel_shuffle`, `pixel_unshuffle`, `space_to_depth_2x2`), `copy.rs`, `inplace.rs`, `overload.rs` (`+ - * /`), `fused.rs` (including differentiable `conv2d_act_cat`), `muon.rs`, `vision.rs` (`u8_to_float_scale`, `letterbox_rgb8`, `detect_candidates` / `detect_candidates_with_iou`, `detect_class_sites`, `detect_decode_sites`, `peak_suppress`). `ops/mod.rs` lists them. |
| `src/autograd.rs` | Grad mode (`no_grad`, `enable_grad`, `with_no_grad`, `with_grad`, `is_grad_enabled`), BatchNorm update guards, `Grads`, storage-free `GraphEdge`, and both non-destructive `backward` and progressive `backward_consuming` walks. |
| `src/closure.rs` | `BackwardFn`: the backward closure of a node, stored in the node itself unless it is large. |
| `src/shared.rs` | `Shared`: the reference-counted handle behind tensors, storage cells and nodes, which [reuses its allocations](../../docs/CORE.md#autograd). |
| `src/autocast.rs` | Mixed precision for the forward pass (`autocast`, `with_autocast`, like `torch.autocast`). |
| `src/checkpoint.rs` | Activation / gradient checkpointing (`checkpoint`): recomputes forward segments on backward with version, autocast, and unlisted-leaf checks. |
| `src/backend/` | `mod.rs` (the `Backend` trait — memory methods required; compute, fused and detector methods optional — and the registry `register_backend`, `backend`) and `types.rs` (`View` and the op descriptions `UnaryOp`, `BinaryOp`, `ReduceOp`, `Conv2dParams`, `Pool2dParams`, ...). |
| `src/cpu/conv/polyphase/` | `mod.rs`, `kernel.rs`, and `tests.rs`: AVX2/FMA stride-two 3×3 CPU inference (`c, o <= 512`, `w >= 40`) with 16 cached filter planes, 25 transformed channel dot products per 2×2 output tile, 2D `(blocks × oparts)` splitting, `KC`-blocked direct recovery, automatic dispatch in `conv2d_act` / `conv2d_act_cat`, and a bias + SiLU epilogue. |
| `src/cpu/conv/stem_spd.rs` | Fused single-pass CPU FP32 `StemV2` (`space_to_depth_2x2` + `Conv1×1(12 → O)` + bias + SiLU, AVX2+FMA + scalar/Wasm fallback) avoiding intermediate SPD tensor materialization. |
| `src/cpu/conv/project_spd.rs` | [FOLO v2 P2 projection](../../docs/CORE.md#folo-v2-p2-projection) with AVX2 packing directly from NCHW into the 1×1 GEMM. |
| `src/cpu/conv/up2x.rs` | [Native nearest-neighbor decoder](../../docs/CORE.md#nearest-neighbor-decoder-products) with filter reuse and output panels. |
| `src/cpu/snapshot.rs` | Lock-safe inputs for parallel CPU kernels: serial gathers that release their locks first, and `run_reading`, which reads contiguous inputs in place and copies them all together if one is strided or a writer interferes. |
| `src/cpu/norm/conditioned.rs` | [Conditioned normalization](../../docs/CORE.md#conditioned-normalization-on-cpu) for native F32 inference with AdaGN and AdaLN. |
| `src/cpu/linear.rs` | [One- and two-row conditioning projections](../../docs/CORE.md#cpu-conditioning-projections) and the weight panels shared with SwiGLU. |
| `src/cpu/swiglu.rs` | [Native SwiGLU inference](../../docs/CORE.md#token-windows-for-cpu-swiglu) over windows of tokens with cached panels. |
| `src/cpu/swiglu_split.rs` | The gate of a recorded SwiGLU, `silu(gate) * up` over packed rows, and its one-pass gradient. |
| `src/cpu/attention/` | [CPU attention](../../docs/CORE.md#eight-query-self-attention) for inference and training: `mod.rs` (shapes, tasks, lock-safe reads), `tile.rs` (eight-query tiles, portable kernels), `avx2.rs` (AVX2+FMA kernels), `backward.rs` (gradients by blocks through the GEMM micro-kernels), `tests.rs` and `backward_tests.rs` (`f64` references, decode against full causal bits, non-finite values, concurrent writers). |
| `src/cpu/rope/` | `mod.rs`, `backward.rs`, `kernels.rs`, `avx2.rs`, and `tests.rs`: [vectorized 2-D RoPE and packed QKV preparation](../../docs/CORE.md#vectorized-2-d-rope-and-packed-qkv-preparation) — bit-exact AVX2 `rope2d` (hoisted Y-axis tables, row-parallel), zero-copy lock-safe token-tiled AVX2+FMA `qkv_qk_norm_rope2d` forward (register-resident `head_dim ∈ {32, 64}`), and single-pass deterministic fused CPU backward. |
| `src/cpu/pyramid.rs` | Pointwise CPU inference over a doubled coarse map, a fine skip and optional detail features. Reuses coarse products across four sites while preserving the original reduction order, including [Small’s split block](../../docs/CORE.md#reusing-the-small-detectors-coarse-maps-on-cpu) and [wider v1/v2 joins](../../docs/CORE.md#reusing-projections-across-detector-widths). |
| `src/cpu/gemm/pointwise.rs` | [AVX2 and AVX-512 pointwise inference](../../docs/CORE.md#gemm) from cached weights, with full 16-pixel panels, concatenated inputs, bias and optional SiLU. |
| `src/cpu/` | `CpuBackend` and its kernels: `cast/` (`mod.rs`, `tests.rs`: 32-wide direct-pointer F16C & branchless Wasm SIMD128 `f32 <-> f16`, AVX2 & Wasm SIMD128 `u8`/`u32`/`f32` casts, borrowing contiguous inputs), `elementwise/` (`mod.rs` strided dispatch and scalar ops, `avx512_ops.rs` + `avx512_tests.rs` 16-wide pure AVX-512F transcendental activations, unary/binary/comparison ops, and bias+activation epilogues gated by `FOLO_NO_AVX512`, `inplace_simd.rs` AVX-512F / AVX2 & Wasm SIMD128 in-place broadcast/contiguous updates, `where_cond.rs` strided `where_cond` dispatch, `cat.rs` single-pass contiguous multi-piece concatenation, `transpose.rs` + `transpose_wasm.rs` cache-blocked AVX2 & Wasm SIMD128 2D/4D transpose — 8×8, 4×4, C=3 RGB, C=4 RGBA, block-element swaps — and fast `f32` strided copy, `simd.rs` non-FMA AVX2 `exp`/`sigmoid`/`silu` forward/backward and `softplus` backward kernels plus FMA `silu`, `simd_log_tanh.rs` AVX2 `log` (Estrin-tree polynomial) / `tanh` forward/backward and `softplus` forward kernels, `simd_ops.rs` bit-exact AVX2 activations (`relu`/`leaky_relu`/`hardswish`/`clamp`), math/rounding/scalar unary ops (`sqrt`/`rsqrt`/`recip`/`square`/`floor`/`ceil`/`round`/`sign`/etc.) forward/backward, and fused bias+activation epilogues, `simd_binary.rs` AVX2 broadcasting binary ops + comparisons and `where_cond` (`F32`/`U8`), `wasm_simd.rs` WebAssembly SIMD128 4-lane transcendental (including Estrin-tree `ln4`) and binary/comparison kernels, `wasm_ops.rs` WebAssembly SIMD128 unary ops/backwards, bias+activation epilogues, and `where_cond`, `tests.rs` unit tests), `reduce/` (`mod.rs` AVX2 & Wasm SIMD128 16-lane `sum` / column `sum`, `min`/`max`, two-pass `reduce_var`; `arg.rs` AVX2 & Wasm SIMD128 row & column-tiled `arg_max`/`arg_min`; `topk.rs` `k == 1` / bounded-`k` heap / quickselect top-k with 16-wide AVX2 & 8-wide Wasm SIMD128 threshold pre-filters; `wasm_simd.rs`; `tests.rs`), `norm/` (`mod.rs` fused 16-wide AVX-512F forward & AVX2+FMA forward/backward `layer_norm`, `conditioned.rs` fused AVX-512F & AVX2 `AdaGN`/`AdaLN`, `rms.rs` `rms_norm` forward/backward, `wasm_simd.rs` Wasm SIMD128 `layer_norm`/`rms_norm`, `tests.rs`), `softmax/` (`mod.rs` cache-tiled AVX2 & Wasm SIMD128 online softmax / log-softmax with vectorised `ln`/`1/s`, `backward.rs` fused backward, `wasm_simd.rs`, `tests.rs`), `index/` (`mod.rs`, `simd.rs`, `tests.rs`: AVX2 & Wasm SIMD128 index validation, AVX2 gather and vectorized `scatter_add`, deterministic `index_add`), `pool/` (`mod.rs` separable AVX2 & Wasm SIMD128 max pooling, average pooling, and adaptive average pooling, `max_avx2.rs` bit-exact value-only & indexed max-pool primitives, `upsample.rs` 2×2 & general nearest upsampling, `wasm_simd.rs`, `tests.rs`), `pool_alloc/` (`mod.rs` two-level batched-credit TLS + shared buffer cache, `tests.rs`), `gemm/` (`mod.rs`, `blocked.rs`, `kernel.rs`, `pair.rs`, `rows.rs`, `arows.rs`, `tests.rs`), `conv/` (`mod.rs`, `im2col.rs` with AVX2 & Wasm SIMD128 stride-2 copy, `depthwise/` (`mod.rs` dispatch and fallbacks, `taps.rs` AVX2+FMA forward and gradients of any kernel size over one padded copy of the plane, `avx2.rs` row helpers, `wasm.rs` SIMD128 forward plans for stride 1 and horizontal stride 2 and row helpers of the gradients, `tests.rs`), `small_c.rs` (4-channel rotating-slot AVX2+FMA `3×3 s2 p1` stem with TLS scratch), `shifted.rs` with stack/TLS scratch and AVX2 & Wasm SIMD128 even/odd deinterleave, `sites.rs`, `backward_input.rs` (stride-2 gradients as one dense GEMM per stride phase, no col2im), `backward_weight.rs` (shifted rows read in place against L1-packed output gradients, copied for several small maps at once), `kernel_tests.rs`, `gradient_tests.rs`, Winograd F(2×2, 3×3) in `winograd.rs` + `winograd_wasm.rs` and well-conditioned Winograd F(4×4, 3×3) in `winograd4.rs` + `winograd4/transform.rs` + `winograd4/wasm.rs`), `q8/` (`mod.rs` with 2× unrolled AVX2 `quantize`/`dequantize`, `conv.rs`, `rows.rs` cache-line-aligned row-band parallel `image_rows`, `fused.rs` + `fused_epi/` (`mod.rs`, `avx2.rs`) + `fused_pack.rs` fused x86-64 256-bit AVX-VNNI / AVX-512 VNNI VL / AVX2 tile-block drivers with 4× K-unrolled VNNI loops, L1-resident B-panel packed single- and decoupled multi-part `1×1` direct paths, and out-of-line row-wise (`silu_q8_avx2_x3`) / split-pair zero-spill `VECS ∈ {1, 2, 3}` tail-specialized epilogues with direct `f32` plane writes, `fused_3x3/` (`mod.rs`, `kernels.rs`) single-barrier L1-hot multi-row rotating row-strip (`RB ∈ {1..=4}`) and shared-strip small-spatial `3×3` driver with `VECS ∈ {1, 2, 3}` tail-chunk specialization, `vnni512/` (`mod.rs`, `fused.rs`, `pack.rs`, `strip_3x3.rs`) 512-bit ZMM AVX-512 VNNI paired `8 × 48` (24-ZMM) / `4 × 48` / hybrid `4 × 24` microkernels, 64-byte-aligned L1 B-panel packing, bit-exact 16-lane SiLU, and fused tile-block / `3×3` row-strip drivers, `quant.rs` AVX2 & Wasm SIMD128 per-row symmetric s8 `quantize_weights`, `kernel.rs`, `stem/` (`mod.rs`, `tests.rs`) direct `u8` stem (`stem_u8`) and fused `SPD(2×2)` + `1×1` stems (`stem_spd12_u8`, `stem_spd12_f32`, `stem_spd12_f32_tensor`, `pack_f32_to_spd12_c4`), `silu.rs` Horner degree-5 + IEEE-division fast SiLU (`silu_q8`, `silu_q8_avx2_x2`/`x3`/`x4`), `wasm_simd.rs` Wasm SIMD128 `i32x4_dot_i16x8` micro-kernel, fused `NR = 12` pre-split-weight conv driver (`run_conv_wasm`), Horner + IEEE-division `silu_q8_wasm4` + vectorized epilogues, and C4 helpers, `tests.rs`; int8 inference convs on u8 C4 buffers, docs/CORE.md "int8 convs", plus `tests/q8_fast/`), shared test helpers in `test_support.rs`, and unit test modules `sites_tests.rs` and `winograd_tests.rs`. `cpu/mod.rs` lists them. |
| `src/storage.rs` | `Storage`, `CpuStorage`, `DeviceStorage`: the raw element buffers behind tensors. |
| `src/layout.rs` | `Layout` (shape, strides, offset) and the row iterator CPU kernels walk strided data with. |
| `src/shape.rs` | `Shape`, dimension arguments and broadcasting rules. |
| `src/dtype.rs`, `src/device.rs`, `src/error.rs` | `DType` and `Element`, `Device`, `Error` and `Result`. |
| `src/rng/` | `mod.rs` (`Rng`: xoshiro256++ seeded through SplitMix64, with a savable state) and `philox.rs` (deterministic counter-based Philox-4x32-10 PRNG for `Tensor::rand_uniform_on` / `randn_on`, bit-exact with GPU for `[0, 1)` and exact power-of-two uniform spans). |
| `src/testing.rs` | `grad_check` / `grad_check_with`: finite-difference gradient checks. |
| `tests/grad.rs` | A finite-difference gradient check for every differentiable op. |
| `tests/reference.rs` | Forward results against naive reference implementations, at sizes that take the parallel paths. |
| `tests/determinism.rs` | Bitwise identical results from run to run and for every rayon thread count. |
| `tests/autograd.rs` | Autograd semantics (leaves, repeated backward, `no_grad`, version checks) and the backend registry contract. |
| `tests/autograd_memory/` | `main.rs` (storage-free `GraphEdge` retention, dead-capture stripping, bit-exact `backward_consuming` parity, peak live-byte reduction), `small_graphs.rs` (random graphs with fan-out and outside handles, one-node `mean`, graphs that cross threads) and `soundness.rs` (`ModifiedInPlace`, live leaf toggles and dtype/device checks, panic recovery, dead-branch and partial-consumption safety, checkpoint replays that free their activations and keep captured graphs). |
| `tests/custom_op.rs` | `Tensor::custom_op` used the way a downstream crate would. |
| `tests/derived.rs` | `Tensor::derived_f32`: per-key, per-layout cached values invalidated on writes. |
| `tests/avx512_ops.rs` | 16-wide AVX-512F activations, binary ops, and conditioned GroupNorm+FiLM+GELU: odd lengths, extremes, thread determinism, and bit-exact parity against `FOLO_NO_AVX512=1`. |
| `tests/q8_fast/` | CPU int8 kernel tests: fast SiLU, direct `u8` stem, per-channel C4 grids, and decoupled multi-part convs. |
| `tests/in_pool.rs` | `cpu::in_pool`: grad mode and autocast travel with the closure. |
| `benches/` | `common/mod.rs` (shared timing and parity helpers), `common/null_backend.rs` (a device that computes nothing, with allocation and live-byte counters), `autograd_tape.rs` (host cost of recording and walking graphs), `small_ops.rs` (the same for thousands of ops on small tensors, on the null device and the CPU, with a hash of the bits), `attention.rs`, `avx512_ops.rs`, `conditioned.rs`, `up2x.rs`, `p2_projection.rs`, `gemm.rs`, `conv.rs`, `conv_infer.rs`, `q8_infer.rs` (int8 against `f32` per folo-n conv), `conv_wgrad.rs`, `conv_train.rs` (every conv of a folo-n training step, forward and both gradients), `index.rs`, `elementwise.rs`, `pool.rs`, `norm_softmax_q8.rs`, `rope.rs` (plain `harness = false` binaries). |

The split to keep in mind: an op's public surface, argument checks and autograd recording are in `src/ops/`; the
computation is a `Backend` method, declared in `src/backend/mod.rs` and implemented for the CPU in `src/cpu/mod.rs`,
which calls a kernel in `src/cpu/<area>`. An op's gradient is the closure it passes to `Tensor::track` (or
`track_saved`) right after the backend call; the closure is built from ordinary ops, often a `*_backward` backend
method. `src/autograd.rs` only walks the graph.

## Start here

1. The example in `src/lib.rs`: a conv, a loss, `backward()` and an in-place SGD step.
2. `Tensor::unary` in `src/ops/elementwise.rs`: a whole op in a few lines (dtype check, backend call, `track` with
   its backward).
3. `Tensor::track` and `Tensor::custom_op` in `src/tensor.rs`: how a result gets its backward node.
4. `backward` in `src/autograd.rs`: the reverse topological walk that returns `Grads`.
5. The `Backend` trait in `src/backend/mod.rs`: its module doc is the contract every device implements.
6. `impl Backend for CpuBackend` in `src/cpu/mod.rs`, then the kernel file of the op you care about.
7. `grad_check_with` in `src/testing.rs`: how gradients are verified.

## Common changes

| To do this | Touch these files |
|---|---|
| Add a unary op | `src/backend/types.rs` (a `UnaryOp` variant and its `UnaryOp::name`), `src/cpu/elementwise/mod.rs` (`unary` and `unary_backward`), `src/ops/elementwise.rs` (an entry in `unary_fns!`), `tests/grad.rs` (`unary_ops`). For the GPU: `crates/folo-gpu/src/kernels/ew.rs` (`unary_code` and the `un` / `unb` cases) and `crates/folo-gpu/src/tests/backend/elementwise.rs`; without them the GPU backend returns an error for the op, as it does today for `Atan`, `Asin`, `Acos` and `Erf`. |
| Add an op with its own backend method | `src/backend/mod.rs` (the method, with a default that returns `Error::NotSupported`), `src/cpu/mod.rs` and a kernel in `src/cpu/<area>`, the `Tensor` method in `src/ops/<area>.rs` (checks, backend call, `track`), `tests/grad.rs` and `tests/reference.rs`, the GPU side in `crates/folo-gpu/src/backend/ops.rs` (see [its README](../folo-gpu/README.md)), and the method list of the [backend contract](../../docs/CORE.md#backend-integration-contract). |
| Add a fused op behind an optional hook | `src/backend/mod.rs` (the hook, defaulting to `NotSupported`), `src/ops/fused.rs` (the entry point with its composite fallback), optionally `src/cpu/mod.rs`; a test that the fused result matches the composite one (`fused_conv_act_matches_composite` in `tests/reference.rs` is the pattern); the hook list in the [backend contract](../../docs/CORE.md#backend-integration-contract). |
| Change a CPU kernel | `src/cpu/<area>.rs` (or `gemm/`, `conv/`, `elementwise/`, `reduce/`, `norm/`, `softmax/`, `pool/`, `q8/`), fanning out through `cpu::par_chunks` / `cpu::par_for` rather than rayon iterators (they keep the build short: [docs/CORE.md](../../docs/CORE.md#cpu-kernels)); `tests/reference.rs` and, for reductions, scatters, the GEMM or convs, `tests/determinism.rs`; the matching bench in `benches/`, with numbers in the PR. |
| Record a fused kernel from another crate | Nothing here: call `Tensor::custom_op` (`tests/custom_op.rs` shows it) and check it with `testing::grad_check`. |

## Tests and benchmarks

```text
cargo test -p folo-core                       # unit tests in src/, tests/*.rs and the doctests; no GPU needed
cargo bench -p folo-core --bench gemm         # also: attention, autograd_tape, avx512_ops, conditioned, conv, conv_infer, conv_train, conv_wgrad, elementwise, index, norm_softmax_q8, pool, q8_infer, rope, small_ops, up2x
cargo bench -p folo-core --bench conv_infer -- small  # six 3×3 stride-two convolutions at 640 px
cargo bench -p folo-core --bench conv_infer -- pw-n   # 1×1 SiLU layers and output heads, also pw-s and pw-v2
cargo bench -p folo-core --bench autograd_tape -- vit # only the cases whose name contains `vit`
cargo bench -p folo-core --bench small_ops -- cpu/    # small-op graphs on the CPU; `null/` for the host cost alone
```

Nothing in this crate is `#[ignore]`d. The GPU backend is checked against this crate's CPU backend in folo-gpu's own
tests (`crates/folo-gpu/src/tests/backend/`).

## Further reading

- [docs/CORE.md](../../docs/CORE.md): this crate in depth (tensors, kernels, autograd, determinism).
- [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md): how the crates fit together, and where to make a change.
- [docs/GPU.md](../../docs/GPU.md) and [crates/folo-gpu](../folo-gpu/README.md): the GPU backend.
- [docs/NN.md](../../docs/NN.md): folo-nn, the layers and optimizers built on these tensors.
