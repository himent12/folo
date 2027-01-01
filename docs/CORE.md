# folo-core: tensors, CPU kernels and autograd

`crates/folo-core` is the tensor engine every other FOLO crate builds on: n-d tensors over shared storage, the CPU
backend (the reference every other device is tested against), reverse-mode autograd, mixed precision and the seeded
RNG, plus the `Backend` trait a device implements. The GPU side of that trait is [GPU.md](GPU.md), the layers and
optimizers built on the tensors are [NN.md](NN.md), and [ARCHITECTURE.md](ARCHITECTURE.md) shows where the crate sits.
The crate's file map and its common changes are in [crates/folo-core/README.md](../crates/folo-core/README.md).

```text
tensor.rs, layout.rs, shape.rs   the Tensor handle, Layout (shape, strides, offset), shapes and broadcasting
dtype.rs, device.rs, storage.rs  DType, Device, Storage (CpuStorage, or a backend's DeviceStorage)
ops/                             the Tensor ops: view (incl. pixel_shuffle/unshuffle, space_to_depth_2x2), copy, elementwise (incl. gelu),
                                 reduce (incl. reduce_sum_as), norm (layer_norm, rms_norm, group_norm),
                                 swiglu, rope (rope2d, qkv_qk_norm_rope2d), flash_attn (flash_attn, flash_attn_with,
                                 fused_qkv_flash_attn), nn (matmul / matmul_as / matmul_scaled_as, conv, pooling),
                                 conv_up2x, fused, vision (detector hooks), inplace, muon, overload (+ - * /)
backend/                         the Backend trait and the device registry
cpu/                             the CPU backend: gemm/, conv/ (direct, depthwise, Winograd F(2x2)/F(4x4),
                                 polyphase/, stem_spd.rs, project_spd.rs, up2x.rs), norm/ (layer_norm, rms.rs, conditioned.rs),
                                 swiglu.rs, swiglu_split.rs, attention/ (forward and backward), pyramid.rs, snapshot.rs,
                                 elementwise/ (AVX-512F avx512_ops.rs, AVX2 & Wasm SIMD128 wasm_ops.rs / wasm_simd.rs, 8x8 transpose),
                                 softmax/ (cache-tiled online softmax & fused backward), reduce/, cast/ (F16C & Wasm SIMD128),
                                 index/ (AVX2 & Wasm SIMD128), pool/ (pooling, 2x2 upsampling, AVX2 space_to_depth_2x2),
                                 q8/ (int8 convs), pool_alloc/ (two-level TLS + shared buffer cache)
autograd.rs, autocast.rs         the tape (Grads, no_grad, enable_grad) and mixed precision (autocast, with_autocast)
checkpoint.rs                    gradient checkpointing (recompute forward segments on backward)
rng/, testing.rs                 Rng (xoshiro256++) + Philox-4x32-10 PRNG, grad_check
```

## Tensors, layouts and views
- `Tensor` is a cheap-to-clone handle (`Arc` inside) over shared storage plus a `Layout` (shape, strides, offset).
- Views (reshape of compatible layouts, transpose/permute, narrow/slice with step, broadcast/expand,
  squeeze/unsqueeze, flatten) do not copy.
- `Tensor::space_to_depth_2x2` maps NCHW `[B, C, 2·oh, 2·ow] → [B, 4·C, oh, ow]` in ONNX `SpaceToDepth(2)`
  block-major `[4, C]` order (`(0,0)` for all `C`, then `(0,1)`, `(1,0)`, `(1,1)` — distinct from
  `pixel_unshuffle(2)`'s `[C, 2, 2]` order), with exact `depth_to_space` autograd backward. `CpuBackend`
  runs an AVX2 even/odd deinterleave + `(b, c, row_band)` parallel kernel for `F32`, `GpuBackend` runs
  single-dispatch zero-atomic kernels for `F32` and packed `F16`, and other dtypes or backends fall back
  automatically to 4-slice + `Tensor::cat`.
- Ops return `Result`; `+ - * /` (on `Tensor`, `&Tensor`, `f32`) return `Result<Tensor>` too. Errors name the op and
  both shapes.

## Dtypes
- `DType`: `F32` (compute), `F16` (storage / GPU inference), `U8` (images), `U32`/`I64` (indices).
- Arithmetic is `F32`; copies, views, `cat`, `index_select`, `gather` and casts work for every dtype. Comparisons
  return 0/1 masks of their operands' dtype.
- On a backend that computes in f16 (`Backend::computes_f16`: the GPU with `shader-f16`) the forward ops also take
  `F16` operands and return `F16` (half-precision inference); every float operand of an op has one dtype.
- The dtype lives with the storage, like the device, so `Tensor::to_dtype_` / `Module::to_dtype` convert in place.

## Devices and the Backend trait
- `Device`: `Cpu` or `Gpu(ordinal)`. Kernels sit behind the `Backend` trait (the contract is the last section of this
  file); the CPU backend lives in folo-core and is built in: `register_backend` refuses `Device::Cpu`.
- `Tensor::to_device_(device)` moves a storage to another device **in place**: the device lives on the shared storage
  cell, so every clone and view follows and the tensor keeps its id (gradients and optimizer state stay keyed). This
  is how whole models move (`Module::to_device`).
- Tensors also move between devices with `to_device` (autograd flows back across the transfer).

## CPU kernels
Contiguous fast paths run with rayon above ~32K elements; strided inputs are walked row by row after merging
dimensions, or made contiguous once. `cpu::snapshot_f32` copies a CPU F32 view into row-major
storage without scheduling Rayon work under the read lock. The full detector decoder uses it to
transpose each batch of logits from channel-major to anchor-major order with the tiled SIMD kernel.

Kernels fan out through `cpu::par_chunks` / `cpu::par_for`, which take the per-task work as a `&dyn Fn`, rather than
through rayon's iterators with their own closure: rayon's splitting and joining is then compiled once instead of once
per op and kernel (the elementwise maps alone are instantiated for every unary and binary op), which halved this
crate's code to optimise and its release build time, for one indirect call per task of thousands of elements. The
GEMM driver takes its operands as `&dyn Operand` for the same reason. Keep new kernels on these helpers.

### GEMM
- A BLIS-style GEMM (`cpu::gemm`, packed panels, runtime-selected AVX2/FMA micro-kernels with 4× K-unrolling in exact
  sequential K order and specialized `2×16`, `4×16`, and `6×16` register tiles across both packed `kernel.rs` and
  row-pointer `rows.rs`/`arows.rs`, tile- or K-split parallelism) backs `matmul` and conv2d.
- On x86-64 CPUs with AVX-512F (detected at runtime; disable with `FOLO_GEMM_NO_AVX512=1`), `gemm/pair.rs` pairs
  adjacent full `NR = 16` column panels into a `6×32` twin-column micro-kernel (12 ZMM accumulators, 2× K-unrolled
  with an odd-K tail, plus a native 16-wide AVX-512F ZMM register epilogue `store_block_avx512` reusing
  `elementwise::silu16`)
  whenever a tile has `m >= MR`, `n >= 2 * NR`, and `kc >= 32`. Each A broadcast feeds both panels
  simultaneously, halving A broadcasts for full six-row strips across `gemm_blocked` (including `gemm_continue` and
  `gemm_ex_packed_a`), `gemm_rows`, `gemm_packed_a_strided_b_serial` (Winograd, polyphase, `up2x`), and `gemm_arows`
  (SwiGLU FFN and conv weight gradients). Because it preserves the `MR×NR` packing layout, `KC` blocking, sequential K
  FMA order, and `RegEpi` epilogue arithmetic, its non-NaN outputs are bitwise identical to the AVX2 micro-kernel
  (preserving exact NaN classification, infinities, and signed zeros). In `gemm/kernel.rs`, single-row strips (`mr == 1`)
  take a specialized path that avoids padded multi-row tail loops.
- CPUs without AVX2+FMA, 64-bit ARM and WebAssembly run the portable micro-kernels. `gemm::madd` is their one
  multiply-add: rounded once on 64-bit ARM, which always has the instruction, and twice elsewhere, where
  `f32::mul_add` may be a library call. Every portable loop that promises the bits of the GEMM goes through it: the
  direct convs with few input channels, the split-pixel stem, and the scores of attention, which its gradient
  recomputes with the GEMM. A loop that rounds differently from its counterpart breaks that promise without an error.
- Packed B panels use an odd-cache-line panel stride `b_panel_stride(kc) = (kc | 1) * NR` (64-byte aligned and coprime
  to 64 L1D sets, preventing 4 KiB set-aliasing evictions at `KC = 256`), and `pack_rows_into_panels` tiles output
  columns in 8-panel groups so packing stays L1-friendly on both P-cores and E-cores. Each GEMM task normally packs the
  B panels of its own columns into an L2-sized buffer one `KC` block at a time, reading row-contiguous operands row by
  row so the prefetcher can follow (column tiles first, rows only when there are too few columns, about three tasks per
  thread and none under `PAR_FLOPS` = `2²¹` ≈ 2.1 MFLOPs / 1.05M MACs); when `tm >= 3` row tiles share the same B
  column tiles in parallel (and the shared pack is at least 8,192 panel-rows — 512 KiB — and at most 2 MiB),
  `gemm_blocked` packs each `KC` depth block's B panels once in parallel into a pooled buffer before dispatching the
  `tm × tn` micro-kernel tiles in exact `kb` accumulation order. A tile whose rows of A exceed 512 KiB per depth block
  takes about `MC = 48` of them at a time through all of its B panels: a tall product (a ViT's 1,600 tokens) would
  otherwise stream its whole A from L3 or memory once per panel. The blocks change only which rows come first, so no bit
  depends on them. On an i7-14700KF this makes ViT-S's qkv and MLP products at 1,600 tokens 1.11–1.28x as fast on one
  thread. On eight, only outputs of 1,152 columns and more gain (0.96–1.18x, median 1.04x): narrower ones have one B
  panel per tile. `Strided::pack` takes a contiguous copy path when `so == 1`; for transposed operands (`sk == 1`,
  `so != 1`, e.g. `X @ Wᵀ` in `Linear`), it packs through `transpose_f32_2d_serial` (8×8 AVX2 blocks when AVX2 is
  available and both panel dimensions are at least 8, with an L1-blocked scalar fallback).
- For fused inference 1×1 convolutions (`!is_grad_enabled()`, `O/groups >= MR`, `C/groups >= 32`), `conv_forward` caches
  MR-packed `[⌈(O/groups)/MR⌉][C/groups][MR]` weight panels on the weight storage via `View::derived` (invalidated
  automatically on any write lock). On x86-64 with AVX2 + FMA and without the AVX-512 pair kernel, the dense
  `gemm/pointwise.rs` path also caches plain bias-only output projections. It handles bias with optional SiLU,
  at least 32 output channels per group, 32–2047 input channels per group in multiples of four, and at least
  256 pixels per plane in multiples of 16. Each task gathers up to four adjacent panels at a time directly
  from the input planes, including separate parts of a concatenation. A single loop over the cached weight
  strips applies the epilogue after the last separately rounded KC block. The parallel threshold stays the
  same, with up to 12 target tasks per worker at 2¹⁸ FLOPs each to balance small maps across cores.
  Other cached projections use `gemm_ex_packed_a` with the same sequential K FMA order.
  `cargo bench -p folo-core --bench conv_infer -- pw-n` times the ordinary 1×1 + SiLU layers and bias-only
  output heads of folo-n at 640 px, including multi-input projections. Use `pw-s` for folo-s and `pw-v2`
  for folo2-n. These weighted layer totals exclude dedicated pyramid projections and attention.
- Other row-major A operands whose packed form fits one K super-block (16 MiB) are not packed at all: the
  micro-kernels broadcast their rows through row pointers, the same FMAs in the same order (bit for bit the packed
  path), so non-cached convs have no serial packing pass. In `gemm_rows`, full-width tiles
  (`map.ow == map.wp`) and compact 8×8 and 16×16 panels write directly into the destination buffer.
- Register epilogues (`RegEpi`) fuse bias plus identity, SiLU, ReLU, LeakyReLU, or Hardswish directly onto the
  micro-kernel accumulators before storing; other activations run as a pass over each finished row segment in cache.
- A batched `matmul` splits the pool between its matrices. Below `PAR_FLOPS` for the whole batch it stays on the
  calling thread: handing work to the pool costs about 20 µs in a tight loop and 60 to 80 µs between other ops, and
  four 32 × 32 products take 3 (i7-14700KF).

### conv2d forward
- conv2d (any kernel, stride, padding or dilation, not depthwise) never builds an im2col matrix: the input is copied
  once, zero-padded and split into its stride phases (`cpu/conv/shifted.rs`), so every `(channel, ky, kx)` row of B
  is a contiguous run of that copy, normally read through a row-pointer table (a few
  dropped columns per output row; planes are spaced an odd number of cache lines apart so the rows do not alias in
  L1; stride-2 rows are padded once and both column phases dealt out in one pass).
- For ungrouped 3×3 stride-two inference on AVX2 with FMA, the worker can copy 16 columns from
  each shifted row into a contiguous panel, up to 256 rows at a time. It reuses this 16 KiB
  buffer across the output channels of its tile. This trades one gather for repeated reads
  across four stride phases. It needs padding and dilation 1, at least 32 input and 64 output
  channels, 144 or more output sites and a tile covering at least 30 output channels. Shorter
  tiles keep reading through pointers. Both paths zero-pad the final partial panel, use the
  same K blocks and apply the bias and activation once.
- The 64×64 World and Omni Nano U-Nets use direct 3×3 convolutions on their two smallest grids.
  With padding one, a shifted input row spans ten floats at 8×8 and eighteen at 16×16.
  A 16-column GEMM panel can take two spans of eight or one span of sixteen, skipping the
  two extra columns per row. The kernel writes straight to the output plane. It keeps the
  zero halo for the edge taps, the original channel and tap order, and the same 256-term
  partial sums. This runs on AVX2 with FMA under `no_grad` at batch one for square 8×8
  and 16×16 grids, stride and dilation one, padding one, one group, 128–384 input channels
  and 128–192 output channels. Winograd and the AVX-512 pair kernel retain their usual paths.
  Recording is also off during a checkpoint's first forward and during backward. The
  stride-one input gradient can use these panels for its flipped convolution when the
  swapped channel counts qualify. The gradient formula and accumulation order stay the same.
  `cargo bench -p folo-core --bench conv_infer -- flow` compares output bits and alternates
  timings against the original shifted rows. It weights each layer median by its call count
  in one full Nano velocity evaluation. The benchmark skips the comparison when compact
  panels are unavailable. On AVX-512 hosts with AVX2 and FMA, set `FOLO_GEMM_NO_AVX512=1`
  to exercise this path.
- Pointwise convs pack B as a plain copy.
- Depthwise convs have a direct kernel (`cpu/conv/depthwise/`). With AVX2/FMA (`taps.rs`), horizontal stride 1 or 2 and
  finite weights, any kernel size, vertical stride and dilation takes the same path. Each plane is copied once into
  zero-padded rows, in bands of output rows that stay in L1, and split into even and odd columns at horizontal
  stride 2. Every tap then reads a contiguous run at a fixed distance from the first one, so one list of offsets serves
  the whole plane and no border needs code of its own. Eight vectors of columns at a time stay in registers from the
  first tap to the bias and SiLU / ReLU; other activations run after the plane. Horizontal strides past 2, weights that
  are not finite (the padding is multiplied too) and paddings past 16 MiB take row loops.
  The Wasm SIMD128 `f32x4 × 4` plans (`wasm.rs`) take overwriting convs of stride 1 on both axes, or of horizontal
  stride 2 with any vertical stride (from even and odd columns split the same way), with finite weights and padded
  scratch ≤ 16 MiB. They fuse bias, SiLU, and ReLU in registers before storing. The same file has the row updates and
  dot products of the Wasm gradients.
- So do convs with at most 4 input channels (one group, not pointwise, `c·kh·kw <= 256`: the 3-channel stem,
  `cpu/conv/small_c.rs`): each worker reuses a thread-local scratch buffer across row bands, gathering the `c·kh·kw`
  taps into L1 — for `3×3 s2 p1`, three rotating `(even, odd)` AVX2 de-interleaved row slots reuse `ky = 2 -> ky = 0`
  across consecutive rows and a 4-output-channel AVX2+FMA kernel (`small_c_s2k3p1_row4_avx2`) shares each loaded input
  vector across 4 output channels — and computes every output channel's FMAs in the GEMM's order with bias and SiLU
  fused in registers before storing directly to the output, bit for bit the GEMM result, without the per-channel
  phase copy.
- Bias and activation run as an epilogue on each finished output (`Tensor::conv2d_act`, used by fused `ConvBnAct`
  blocks and by eval-mode blocks under `no_grad`): bias plus identity, SiLU, ReLU, LeakyReLU, or Hardswish on the
  micro-kernel's accumulators before they are stored, other activations as a pass over each finished block. SiLU there
  is a bit-exact scalar, 8-lane / paired 16-lane AVX2+FMA (`silu8`, `silu8_x2`), and 16-lane AVX-512F (`silu16`)
  `x · sigmoid(x)` (sign-bit `neg_abs`, Cody-Waite reduction, Horner degree-5 minimax `exp(r)`, sign-bit numerator
  selection, and exact IEEE-754 hardware division overlapped with Horner FMAs) with error below
  `cpu::SILU_MAX_REL_ERR` (5e-7 relative, plus `2 · (|x| + 1) · f32::from_bits(1)` subnormal slack in the underflow
  tail, tested). An even offset of 190 in the rounding constant
  `1.5·2^23 + 190` preserves ties to even and puts the exponent of `2^(n + 63)` directly in the low
  bits. The final multiplication by `2^-63` handles subnormal results without a second variable exponent.
- Fused CPU F32 `StemV2` (`cpu::try_stem_spd12_silu`, `cpu/conv/stem_spd.rs`): reads `[B, 3, 2·oh, 2·ow]` directly
  in L1-resident `512`-column strips (deinterleaved into block-major `[4, 3]` order) into a 4-output-channel × 16-pixel
  AVX2+FMA `Conv1×1(12 → O) + bias + SiLU` kernel (with a portable scalar/Wasm fallback), avoiding the intermediate
  12-channel `space_to_depth_2x2` tensor while keeping storage read guards strictly inside non-blocking leaf worker
  bands with write-generation checks.
- A batch of several images splits the pool between them: only as many images run at once (`lanes`) as their
  shifted-rows copies or unfolded gradients fit in 16 MiB, each lane taking its images one after another, and each
  image's GEMMs get `threads / lanes` threads (work stealing spreads the tiles).

### FOLO v2 P2 projection

At 640×640, Small folds a `[1, 64, 160, 160]` P2 feature map into `[1, 256, 80, 80]`
before its 1×1 neck projection. On x86-64 with AVX2 and FMA, `cpu::try_project_spd2x_silu`
packs those values directly into GEMM panels and saves a 6.25 MiB temporary per image.
Each panel keeps all channels of the top-left phase first, then top-right, bottom-left and
bottom-right. The ordinary GEMM rounds each 256-channel block separately and applies the
bias and SiLU after the last block. The packer takes a nonblocking read guard only while
gathering a panel. A competing write invalidates the result and selects the original expression.

The detector uses this path for fused, no-gradient Small evaluation with contiguous CPU F32
inputs, an even P2 height, a P2 width divisible by 16 and at least 256 output sites in full
16-site panels. Other configurations keep `space_to_depth_2x2` followed by the projection.

Run `RAYON_NUM_THREADS=4 cargo bench -p folo-core --bench p2_projection` to compare the two
expressions on seeded inputs. It checks every output bit, alternates call order, discards five
warm-up pairs and reports medians over 51 pairs (override with `FOLO_BENCH_ROUNDS`).
The benchmark also exercises other widths directly in the kernel.

### Reusing stride-two input panels

`cargo bench -p folo-core --bench conv_infer -- small` runs the six ungrouped
3×3 stride-two convolutions in Small after the RGB stem. For a 640-pixel
input, their channel pairs are 32→64, 64→128, 128→256, 256→384, 128→128
and 256→256. The first four halve the spatial dimensions on the way down.
The last two are the neck's bottom-up joins.

In a paired Colab test on one 2.20 GHz Xeon core with two hardware threads,
the sum of those six layer medians fell from 126.64 to 94.04 ms with two
workers and from 138.91 to 106.60 ms with one. At 512 pixels the sums with
two workers were 79.11 and 60.52 ms. One of those six layers ran slower.
Each layer used fresh seeded F32 data per round, one untimed call with a
fingerprint and three timed calls. We alternated which process ran first,
discarded the first round and pooled the next eight.

| Predictor, two workers | Row pointers, ms | Panels, ms | Faster groups out of 48 |
|---|---:|---:|---:|
| Small, 640 square | 410.64 | 366.81 | 40 |
| Small, 512 square | 252.36 | 221.18 | 44 |
| Small, 512 rectangular | 194.01 | 175.91 | 45 |
| Small, 480 rectangular | 189.76 | 169.87 | 46 |
| Nano, 640 square | 141.66 | 137.79 | 40 |
| Nano, 640 rectangular | 107.94 | 104.61 | 35 |

We timed each [published detector](BENCHMARKS.md#current-detector-downloads)
from decoded RGB to host boxes at batch one, F32, confidence 0.25, IoU 0.78,
SEBF, DFL-Rank, RGB edge refinement and a 300-box limit. Each process warmed
up for 12 calls. The two processes took turns going first in groups of four
images, cycling through the same 64 COCO photographs three times. Times are
medians of all 192 calls. Wins compare group medians. All 288 pairs of group
fingerprints agreed on the class, score and coordinates of every returned box.

The timing builds used the `fast` Cargo profile with the same edge sampler.
The source trees were `6b4f03ef5424` and `7e91806e8e16`. The final gather
uses array chunks in place of exact-length slice chunks after a lint fix.
These timings describe the measured CPU and builds. Thread count, cache
size and the number of output channels sharing the gather can all affect
the result.

### Winograd F(2x2, 3x3)
- The fused entry points (`conv2d_act`, `conv2d_act_cat`: nothing is recorded) run dense 3x3 stride-1 convs with at
  least 16 input and 8 output channels through Winograd F(4x4, 3x3) (below) or Winograd F(2x2, 3x3)
  (`cpu/conv/winograd.rs`, for remaining shapes with `C + O <= 4096` and either `⌈OH/2⌉ · ⌈OW/2⌉ >= 256` or
  `C · O >= 4096`, such as 20x20 feature maps): 16 multiplies per 2x2 output tile and channel pair instead of 36.
- The weights are transformed once per weight tensor (in `f64`, rounded once to `f32`) and kept with its storage until
  the storage is next written (`View::derived`: every write lock clears it; a view whose `storage` field was pointed
  elsewhere neither uses nor fills it). `Tensor::derived_f32` offers the same store outside the backend (folo-vision's
  int8 plan keeps its packed convs there): unlike a check of the storage version, which a write bumps before it waits
  for the lock, a value made under the read lock never outlives the data it was made from.
- Input (`Bᵀ d B`) and output (`Aᵀ M A`) transforms have explicit 8-tile AVX2/FMA (`cpu/conv/winograd.rs`) and 4-tile
  Wasm SIMD128 (`cpu/conv/winograd_wasm.rs`) paths with register-fused bias + SiLU/ReLU epilogue, bit-exact with the
  scalar transforms.
- Tiles are cut into L2-sized blocks (transforming inputs, running 16 small GEMMs through the row-pointer micro-kernel,
  and transforming outputs while in L2). On multi-thread pools, `winograd_drive` switches to a two-pass split (`C` then
  `O`, distributing `⌈O / MR⌉` output strips evenly across workers and keeping per-task `M` in L1/L2 scratch) whenever
  `2 * blocks <= threads` or `blocks < 2 * threads && C · O >= 8192`; when `blocks * ⌈O / MR⌉ < threads` with
  `C · O >= 8192` (e.g., coarse P5 maps on high-thread-count hybrid CPUs), it also parallelizes across the `XI`
  independent GEMM planes before parallel output transforms, preserving bitwise determinism across thread counts.
- Where the AVX-512 kernel can run (at least 32 input and 6 output channels, more than 16 tiles), blocks are 32 tiles
  wide, because it takes two 16-wide panels at once, and the last block multiplies only as many panels as it has tiles
  for. A block keeps its L2-sized width if 32 would give the busiest thread more columns, if the fewer blocks would turn
  the single pass into the two passes above, or if its planes would take more than 2 MiB (from 456 channels in and out
  together in F(4x4)). On AVX2, maps with up to 128 channels in and out together mostly use blocks of 16.
  With more than 8 threads, AVX-512 keeps the L2-sized width, because the other widths are timed only up to there.
  `cpu/conv/winograd_blocks.rs` decides, and no width changes a bit of the result.
- A worker's own scratch for the transformed planes starts on a cache line (`with_aligned_scratch`), here, in F(4x4)
  and in the stride-2 polyphase kernel, as do the Winograd input planes that workers share. Windows aligns a small
  `Vec` to only 16 bytes, so AVX2 loads could straddle two lines.
- In the stride-2 kernel, and on CPUs with the AVX-512 kernel in all three, transformed planes lie an odd number of
  cache lines apart (`odd_lines`). A transform touches the same place of all 16, 25 or 36 planes in turn. Without the
  extra line these places are often a multiple of 4 KiB apart, and so compete for the 8 or 12 ways of one L1 set.
- Not bit for bit the direct conv: an F(2x2) output is within `(C + 8) · 2^-23 · 9 · Σ_c D_c · G_c` of the exact sum
  (`D_c`, `G_c`: the sums of |inputs| over its tile's 4x4 input patch and of |weights| over its 3x3 kernel in channel
  c; derived in the module doc and tested); COCO val AP of folo-n-coco changed by less than 1e-6.
- The same bits for any thread count or batch. The autograd conv (`conv2d_with`) keeps the direct conv.

### Winograd F(4x4, 3x3)
- On larger dense 3x3 stride-1 inference convs (`C >= 16`, `O >= 8`, `C + O <= 2048`, and either `OH, OW >= 24` with at
  least 56 4x4 tiles and `C · O >= 2048` or at least 200 4x4 tiles, or exact 4-divisible maps with `OH, OW >= 20` and
  `C · O >= 8192`, covering `20×20` P5 feature maps with zero border waste), `cpu/conv/winograd4.rs` runs Winograd
  F(4x4, 3x3) before F(2x2): 36 multiplies per 4x4 output tile and channel pair instead of 144 (4.0x FLOP reduction vs
  direct, 1.78x vs F(2x2)).
- Uses well-conditioned interpolation points `(0, ±1/2, ±1, ∞)` rather than `(0, ±1, ±2, ∞)` so every multiplier in
  the factored `Bᵀ` and `Aᵀ` butterflies is an exact power of two (`±1, ±1/2, ±1/4, ±1/8`; unfactored `Bᵀ` has
  `-5/4` entries), with explicit 8-tile AVX2/FMA + 4-tile SSE/FMA (`winograd4/transform.rs`) and 4-tile Wasm SIMD128
  (`winograd4/wasm.rs`) transforms bit-exact with their scalar paths, register-fused bias + SiLU/ReLU direct stores,
  and the same two-pass L1/L2 split and `View::derived` weight cache as F(2x2).
- Error is bounded by `(C + 16) · 2^-23 · 140 · Σ_c D_c · G_c` (`D_c` over the 6x6 patch; tested including 512-channel
  all-ones), and results are bitwise deterministic across thread counts and batches.

### Convs at some output sites
- `Tensor::conv2d_act_at` (`Backend::conv2d_act_at`) is the inference conv needed only at some output sites
  (flat `n · OH·OW + oy · OW + ox`, a `U32` vector): the result has the full output shape, every site depends strictly
  on its kernel's own receptive field in the input (never F(4x4)), and every other element is unspecified.
- `Tensor::conv2d_act_at_tiles` (`Backend::conv2d_act_at_tiles`) is the opt-in tile-patched variant for callers (such
  as candidate-first prediction) that populate each requested 4x4 tile's full 6x6 input patch and want bit-for-bit
  parity with dense `conv2d_act` including Winograd F(4x4, 3x3).
- On the CPU a Winograd conv runs the block code over the list of 2x2 or 4x4 tiles that hold a site
  (`winograd_forward_at` for `conv2d_act_at`; `winograd4_forward_at` also permitted for `conv2d_act_at_tiles`: a
  tile's arithmetic and its GEMM sums do not depend on which tiles share its block) and a pointwise conv (one group,
  fewer than 2048 input channels) runs the dense GEMM over the sites' columns gathered into planes of their own
  (`cpu/conv/sites.rs`); any other conv runs densely, as does a backend without the kernel.
- Patch isolation: in `conv2d_act_at` (Winograd F(2x2, 3x3), pointwise, or direct) each site depends strictly on its
  own 3x3 (or 1x1) receptive field — garbage, `1e20`, or `NaN` anywhere else never affects the site. In
  `conv2d_act_at_tiles` with Winograd F(4x4, 3x3), the transform combines inputs across the 4x4 tile's 6x6 input patch
  (`4·ty − pad_h .. 4·ty − pad_h + 6` by `4·tx − pad_w .. 4·tx − pad_w + 6`), so inputs must be valid across every
  requested tile's 6x6 patch (candidate-first prediction populates that patch in `conv0` whenever `conv1` may take
  F(4x4)). For image-contiguous inputs, the sparse kernels never read outside those tiles/columns (tested with NaN);
  non-contiguous views are materialized before dispatch, though elements outside those patches still cannot affect the
  requested sites.
- On the GPU, `Tensor::conv2d_act_sites` takes per image a fixed-capacity list of output pixels (a count, then the
  pixels): folo-gpu's implicit GEMM with `SITES` (`kernels/conv/sites.rs`; regular and tensor-core generators) maps
  column `j` to the image's `j`-th listed pixel, runs the dense conv's tile config and split-K chunks (planned for the
  full output, so each value is the dense one bit for bit) and retires workgroups past the image's count; the result
  is compact `[N, O, cap]` or scattered back into a full map. `detect_class_sites` and `detect_decode_sites`
  (`kernels/detect_sites.rs`) are the head's class pass into such lists and the decode of the boxes computed there.

### Stride-two inference on FOLO-n

`cpu::try_downsample_silu` specializes a single 3×3 convolution with stride
two, zero padding of one, bias and SiLU. Consider a row of five padded
samples and three kernel taps. Compute five terms

```text
V = [d0 − d2, d1, d2, d3, d4 − d2]
U = [g0, g1, g0 + g2, g1, g2]
P = U ⊙ V
y0 = P0 + P1 + P2
y1 = P2 + P3 + P4
```

Expanding cancels the repeated center terms. The first result is
`d0 g0 + d1 g1 + d2 g2` and the second is `d2 g0 + d3 g1 + d4 g2`.
Applying the same identity along both axes gives a 2×2 output tile.
Since the final transform is linear, each transformed plane can sum
over input channels before reconstruction. Apply the bias and SiLU once,
after reconstruction.

For context, [DWM](https://arxiv.org/abs/2002.00552) shows how strided
convolutions can be decomposed. FOLO uses a three-tap specialization with
integer coefficients, a shared set of 16 filter planes and an ordinary
GEMM for each of the 25 transformed input planes. The tile identity can
be checked on the 25 input basis vectors times the nine kernel basis
vectors. Because both sides are bilinear, matching those 225 cases in
exact arithmetic establishes the identity for arbitrary real tiles.
This says nothing about bitwise equality after floating-point reduction.

**Why 25 is enough and necessary for one tile.** Fix one input and one
output channel, a full interior 5×5 patch and an arbitrary 3×3 filter.
Allow linear transforms before and after multiplying one input form by
one filter form. For a fixed patch the output is a 4×9 matrix acting on
the filter. Its entry at output `(i,j)` and tap `(r,s)` is the input
sample at `(2i+r,2j+s)`. Each of the 25 samples appears, and different
samples occupy disjoint sets of entries. Varying the patch therefore
spans a 25-dimensional space of matrices.

Each scalar product in such a bilinear algorithm contributes just one
fixed matrix (an output vector times a filter form), scaled by a linear
form of the patch. Fewer than 25 products cannot span that space. The
construction above attains the bound. The argument excludes reuse across
adjacent tiles and joint algorithms across channels. It makes no claim
about elapsed time, additions or memory traffic.

The native x86-64 kernel in `cpu/conv/polyphase/mod.rs` requires AVX2 and FMA and
supports up to 512 input and output channels (`c, o <= 512`) and widths
`w >= 40` divisible by four, with automatic dispatch inside CPU inference
`conv2d_act` (and `cpu::try_downsample_silu`). On wide maps with enough tiles
for single-pass saturation, each worker owns a block of 2×2 output tiles with
private input and L2-bounded product scratch. With multiple AVX2 workers and
up to 192 input and output channels combined, the single-pass driver targets
256 KiB for the 25 input and product planes together per worker. Smaller
blocks let workers share an L2 cache and distribute the work more evenly.
On AVX-512 the driver keeps its 1 MiB budget so GEMMs can pair adjacent panels.
On narrower or heavier channel grids (`80×80`, `40×40`), a two-pass driver transforms inputs across
`(blocks × cparts)`, screens `in_range` early before GEMM, and distributes the
25 GEMMs + output transforms across 2D `(blocks × oparts)` with per-block
`NR`-aligned tail widths (`btb`). Suspect tiles detected by the prefix screen
recover via `KC`-blocked ordinary tap order (`Direct::tile`), capped at one
tile in 64 across the grid. The planes are separated by an extra cache line to
avoid mapping all 25 streams to the same cache sets. Weights are transformed in
F64, rounded once to F32 and cached on the original weight storage with a
layout key. In-place weight updates invalidate the cache. Nonfinite transformed
weights or nonfinite reconstructed preactivations cause the caller to rerun the
ordinary convolution.

A finite result can still be unreliable. For example, in F32 a
unit signal next to `2^26` can disappear in the input difference, even
if the large neighbor has zero weight in the requested output. At filter
packing time cache `A[o,c] = max_k |U[o,c,k]|`, with `k` ranging over
the transform planes. Workers reduce
`B[c] = max_{k,t} |V[c,k,t]|` over all tiles `t` during the input
transform. A common maximum across the grid makes the decision
independent of worker partitioning.
For each output channel the absolute sum of products in any one of
these channel dots is bounded by

```text
sum_c |U[o,c,k] V[c,k,t]| ≤ sum_c A[o,c] B[c] = S[o]
```

The kernel returns to ordinary convolution if any output channel has
`2^(-24) S[o] > 0.00003`. This compares one F32 roundoff unit at that
scale with the absolute part of the benchmark tolerance. It accounts
for many smaller terms accumulating across channels. The check screens
out dangerous scales. It cannot certify a worst-case error for every
operation in two different F32 reduction orders. The transformed filter
cache has 16 packed weight planes plus one plane of bounds.

The global test can miss a second effect. If channels make similar
contributions to a transformed dot of magnitude `M`, the accumulated prefix
magnitudes can be much larger than `M`. A linear ramp through `C`
channels has absolute prefix sum `(C+1) M / 2`. For each 2×2 output
tile and output channel the kernel inspects all 25 transformed products.
When any of them gives
`2^(-24) (C+1) M / 2 > 0.00003`, it recomputes the four results in
`KC`-blocked ordinary tap order, including the usual FMA, bias and SiLU.
An interior repair uses one SIMD lane per output pixel. Two overlapping loads
cover each five-sample input row. Shuffles select the four inputs for each
tap, keeping the same FMA order in all four lanes. The scalar loop handles
the padded edges and any channel split by a `KC` boundary.
This recovery is capped at one tile in 64 across the grid. More hits send
the whole convolution back to the regular kernel. The prefix model is a screen
for coherent accumulation. Neither screen guarantees an error bound
for every possible F32 input. Both decisions are independent of the
worker partition.

Run `cargo bench -p folo-core --bench conv_infer -- repair` to exercise
sparse recovery at Nano's 16→32 downsampling layer. The seeded case places
a large center product in one of every ten tiles of a single output channel.

For background on how summation order affects transformed convolutions,
see [Barabasz et al.](https://arxiv.org/abs/1803.10986). The separation
between local error sources and accumulated error is also useful in
[Carson et al.](https://arxiv.org/abs/2610.35420). The thresholds and
fallback behavior here are specific to this kernel.

CPU inference `conv2d_act` and `conv2d_act_cat` (plus `cpu::try_downsample_silu`) automatically select
this path when gradient recording is off, spatial dimensions are divisible by
four with `w >= 40`, channels satisfy `c, o <= 512`, and the shape clears the
measured speed gate (covering FOLO-n and FOLO-s v1/v2 `down2..5` and
`neck.down3/4` on square and rectangular inputs). Smaller grids stay on the
existing path because setting up the transforms and dispatching the tile blocks
can cost more than the work they save. Training, INT8, GPU, and WebAssembly
retain their existing implementations.

**Measurements.** On an i7-14700KF (Windows, release, F32), `cargo bench
-p folo-vision --bench pyramid` alternates the old and new paths within
the same process. Each number below is the median of 101 observations
per path following nine warm-ups. Both paths include bias and SiLU.

| Stage at 640×640 | Input | 8 workers, µs before → after | 1 worker | 8 workers | 28 workers |
|---|---|---:|---:|---:|---:|
| Down 2 | 16×320×320 | 454.5 → 413.5 | 0.92× | 1.10× | 1.27× |
| Down 3 | 64×160×160 | 855.2 → 530.9 | 1.26× | 1.61× | 1.23× |
| Down 4 | 128×80×80 | 665.7 → 530.6 | 1.21× | 1.25× | 1.21× |

The largest absolute errors on the eight eligible seeded grids and
on trained activations were 2.03×10⁻⁶ and 6.11×10⁻⁵ respectively.
The comparison checks `|new − direct| < 3e-5 + 1e-5 |direct|` at
each value. With `FOLO_BENCH_WEIGHTS`, `FOLO_BENCH_IMAGES` and
`FOLO_BENCH_IMAGES_N=16`, the same benchmark checks the original
convolution on real inputs to each downsampling stage. All three
stages took the new path for all 16 square images and the first two
did so at 640×384. The third rectangular grid is below the size gate.
The trained logit check separately compares tracing with ordinary
execution, both of which use the new downsampling. It checks the
feature-pyramid optimization for bitwise agreement.

For whole-predictor timing, `cargo bench -p folo-vision --bench cpu_e2e`
used FOLO-n COCO v6, 16 predecoded validation images, eight workers and
129 timed predictions per row per process. The reference is the immediate
parent `47da69321`. Set `FOLO_BENCH_WEIGHTS` and `FOLO_BENCH_IMAGES` as
above, `FOLO_BENCH_IMAGES_N=16`, `FOLO_BENCH_ITERS=129`,
`FOLO_BENCH_UNTRAINED=0`, `FOLO_BENCH_BATCH=0` and `RAYON_NUM_THREADS=8`.
Run the two binaries in ABBA order twice and take the median of each
binary's four medians. The pinned measurements use one logical
processor on each of eight performance cores, mask `0x5555` here.
Other hardware and thread scheduling can change the outcome.

| Trained predictor | Pinned ms before → after | Speedup | OS placement ms before → after | Speedup |
|---|---:|---:|---:|---:|
| 640×640 | 11.885 → 11.185 | 1.063× | 12.710 → 11.770 | 1.080× |
| 1280×720 letterboxed to 640×384 | 8.240 → 8.225 | 1.002× | 8.965 → 8.470 | 1.058× |
| Same rectangle, buffer cache cleared | 8.250 → 8.535 | 0.967× | 8.935 → 8.635 | 1.035× |

The smallest stage was slower with a single worker. We kept the same
algorithm across worker counts to keep the output reproducible. In a
second end-to-end run (one ABBA sequence, 65 predictions per process),
the full 640×640 prediction with one worker pinned to the first core
went from 47.745 to 45.460 ms. With 28 workers and OS placement it
went from 13.065 to 12.665 ms. The corresponding warm rectangles
took 28.700 → 27.905 and 10.805 → 10.780 ms. The pinned eight-worker
rectangle with the buffer cache cleared was a regression, and the
pinned warm rectangle was nearly flat.

On all 5,000 COCO val2017 images at batch one, `val --device cpu
--batch 1 --imgsz 640 --coco` produced the following AP on a 0–100
scale. DFL-Rank used `--score dfl-rank --fusion sebf --iou 0.78
--max-det 1000`. For the last two rows add `--paired-imgsz 960`
or `--paired-imgsz 1280`.

| Score | Reference AP | New AP |
|---|---:|---:|
| Default | 38.262935 | 38.262934 |
| DFL-Rank | 39.382819 | 39.382836 |
| DFL-Rank with 960 px mirror | 42.693556 | 42.693447 |
| DFL-Rank with 1280 px mirror | 43.293128 | 43.293703 |

The differences are below 0.001 AP.
Rounding can change individual decisions. Across all 80 classes and
four settings, the largest absolute class AP change was +0.0433 for
elephant at 640 + 1280. The largest loss was 0.0117 for sandwich at
640 + 960. In table order, the changes in detection counts entering
COCO evaluation were 0, −3, −2 and +8.

For a separate latency test, pass the first 256 lexicographically
sorted validation JPEGs to `predict --device cpu --imgsz 640 --json` in
one invocation. Run ABBA with eight workers, drop the first eight images
of each invocation and take the median of the 496 reported `total_ms`
values per build, including preprocessing and decoding. The paired row
adds `--paired-imgsz 960` to Rank.

| CLI mode | Pinned cores, ms before → after | OS placement, ms before → after |
|---|---:|---:|
| Default | 10.15 → 9.77 | 14.94 → 12.07 |
| DFL-Rank | 10.37 → 10.00 | 19.67 → 15.28 |
| Paired | 35.73 → 39.47 | 48.76 → 49.66 |

For each mode, the two builds returned the same number of detections and
class sequence on every image in this timing sample. Maximum absolute
differences were below 0.0013 pixels in box coordinates and 0.000016 in
score. Different inputs can cross a selection threshold.

The longer CLI runs varied appreciably even on the same binary. For a
second comparison, split those 256 JPEGs into eight disjoint blocks of 32.
Warm each process with the preceding eight images, wrapping at the start.
Use ABBA in blocks 1, 4, 6 and 7, BAAB in the rest and rotate the three
modes. Within each block and build take a median over 64 timings. Below,
the times are medians of those eight medians. Speedups are the median of
the eight within-block ratios, with the number of faster blocks in
parentheses. They need not equal the ratio of the displayed times.

| CLI mode | Pinned ms before → after | Speedup (wins) | OS placement ms before → after | Speedup (wins) |
|---|---:|---:|---:|---:|
| Default | 11.97 → 11.59 | 1.031× (7/8) | 15.17 → 14.92 | 1.022× (7/8) |
| DFL-Rank | 11.79 → 11.89 | 1.003× (4/8) | 15.43 → 14.65 | 1.042× (7/8) |
| Paired | 41.98 → 39.81 | 1.040× (7/8) | 46.56 → 43.93 | 1.067× (8/8) |

Default prediction improved in seven of eight blocks for both placements.
Pinned DFL-Rank was effectively tied. The paired result reversed between
the two protocols. Pinned paired speedups ranged from 0.794× to 1.123×
in the short blocks, so the gain is sensitive to scheduling and workload.

### Concatenated inputs and fused convs
- `Tensor::conv2d_act_cat` runs a conv (+ optional bias and activation) over the channel concatenation of several
  inputs, reading each part (or a channel slice of a tensor) in place so `cat` + conv never writes the concatenation.
  During training on non-CPU backends, ungrouped `conv2d_act_cat` also stays fused and records per-branch `dx_i` / `dw`
  backward without materialising the concatenated input (CPU training keeps the composite direct-conv fallback for
  bit-exact grad parity against non-Winograd direct conv).
- `cpu::try_project_upcat2x` runs a batch-one F32 inference projection over two channel groups. It first
  multiplies the coarse group by its part of the 1×1 weights. Each resulting partial sum initializes four
  fine positions. At the normal GEMM K block boundary the second dot product is added after accumulation.
  For a split inside one K block, the partial sum initializes the accumulator **before** the first multiply-add
  on the fine group. This preserves the rounding order of the concatenated dot product. The second operation
  applies bias and activation once. The helper declines unsupported shapes and all gradient-enabled calls.
  Splitting a parallel GEMM adds a synchronization point. The CPU keeps the original operation when
  the three saved copies of the coarse projection would save less than 2²¹ floating-point operations
  per worker. On an i7-14700KF, both 640×384 projections benefited with eight workers and slowed
  down with 28. The 640×640 projections benefited at both worker counts.
- `Tensor::conv2d_up2x` (`ops/conv_up2x.rs`) computes `Conv3x3(Upsample2x(x), w, bias)` (`stride=1, pad=1, dilation=1,
  groups=1`) via its algebraically exact 4-quadrant `2×2` identity over coarse `x` (2.25× fewer MACs, saving coarse `x`
  on the autograd tape instead of the 4× upsampled tensor, with exact `Backend::conv2d_up2x(_backward_input|_backward_weight_as)` hooks and a composite fallback on backends without them).
- `Tensor::conv2d_add` (`ops/conv_up2x.rs`) fuses `conv2d(x, w, bias) + res` through `Backend::conv2d_add` (adding the
  residual in F32 registers before the output store) and passes `grad` straight through to `res` in backward while
  reusing standard conv backward for `x`, `w`, and `bias`.

### conv2d gradients
- **Input gradient** (`cpu/conv/backward_input.rs`). Pointwise convs multiply by `Wᵀ` directly (`Wᵀ · gy`). At stride 1
  with `p <= d (k - 1)` on both axes, the forward kernel runs on the output gradient with the flipped,
  channel-swapped kernel; depthwise convs with one output per input take the same route to their forward kernel.
- **Stride 2** needs no col2im either. Input pixels whose row and column have the same residues modulo the stride see
  the same kernel taps, so `gx` splits into up to four phases that are each a dense GEMM over rows of the zero-padded
  output gradient, read in place. The phases run in bands of rows that stay in L2 and are interleaved into `gx` right
  away. Strides mixing 1 and 2, and stride 1 with more padding than the kernel covers, take this path too. Larger
  strides and weights that are not finite (padding would turn an infinity into NaN) use an unfolded gradient and
  `col2im`.
- **Weight gradient** (`cpu/conv/backward_weight.rs`). `dWᵀ = X_unfolded · gyᵀ` for every stride and for pointwise
  convs of any width. A is the input's shifted rows, read in place through six row pointers (`gemm_arows`). B is the
  output gradient: each task packs one panel of one `KC` block (16 KiB, two panels for the AVX-512 kernel), multiplies
  every row of A by it while it is in L1, and moves on, so no packed copy of the gradient is ever written to memory.
  K is cut into parts by shape alone and the partial sums are added in order. Rows and columns of C are cut to fit the
  threads, which cannot change a bit. A batch prepares its shifted rows in waves of `lanes` images (above).
- **Small maps.** Rows read in place are contiguous within one image only, so a depth block ends with its image. At up
  to 36 output pixels per image, each task copies its rows of A for as many whole images as fit in `KC` steps instead.
- **Infinities and NaNs.** Rows read in place multiply padding by the gradient and dropped columns by zero, which makes
  NaN of an infinity. Such a sum is never finite, so a weight gradient that is not finite, from an input or a gradient
  that is not, is computed again tap by tap. The check reads only the weight gradient when all is well. Paddings and
  dilations that would make a padded plane several times larger than the input and output together (`scratch_limit`)
  take the same path, or `col2im` for the input gradient.
- **Depthwise** (`cpu/conv/depthwise/taps.rs`, AVX2+FMA). The weight gradient reads the forward's padded copy and sums up
  to 12 taps at once in registers, one pass over the band per group of taps (one for 3×3, three for 5×5, five for 7×7).
  It folds the running sums every 256 steps, within long rows too, which keeps large planes as precise as sums by row.
  The input gradient pads the output gradient instead and splits `gx` into the stride's phases, as above; each phase is
  a sum over taps like the forward, for strides up to 4 and any number of outputs per input. Three kinds of input
  gradient scatter `gy` over `gx` row by row instead: channels whose weights are not finite, planes whose result is not
  (finite products may overflow on the way in one order and not in the other), and kernels so much larger than the
  output that most taps would read padding. A weight gradient that is not finite is computed again from the taps inside
  the input only. So the padding never turns an infinity into NaN. Other strides and CPUs use non-FMA AVX2 row updates
  (`mul_add_row_avx2`, `mul_add_stride2_avx2`) and 8-lane dot products (`dot_avx2`, `dot_stride2_avx2`), or their Wasm
  SIMD128 counterparts in `wasm.rs`. The portable loops do the same. `dot_row` adds up long rows in pieces, so that
  no running sum takes more than 256 products here either.

`cargo bench -p folo-core --bench conv_train` times all 87 convs of one folo-n training step (320 px, batch 8), C2PSA's
seven included, weighted by their call counts. The ratios below compare them with the col2im, pack-everything and
row-at-a-time kernels these replaced, on an i7-1360P (AVX2, no AVX-512). The bench itself times one build: for the
ratios, a throwaway program linked both versions of the crate and alternated them call by call on the bench's shapes,
and each ratio is the median over adjacent pairs of calls. Ranges cover two runs.

| Convs | 1 thread | 12 threads |
|---|---|---|
| 3×3 stride 2, input gradient | 1.10–1.11x | 1.05–1.14x |
| 3×3 stride 2, weight gradient | 1.42–1.46x | 1.35–1.36x |
| 3×3 stride 1, weight gradient (same bits) | 1.09–1.18x | 1.09–1.11x |
| 1×1, weight gradient | 1.30–1.35x | 1.50–1.51x |
| depthwise 3×3, input gradient | 2.61–2.65x | 2.39–2.46x |
| depthwise 3×3, weight gradient | 2.80x | 2.18–2.21x |
| all convs of the step, forward included | 1.12x | 1.14–1.15x |

The same program on 14 dense shapes of 1 to 36 output pixels at batch 8 to 1024 gives weight gradients 1.21–3.00x as
fast on 1 thread and 1.19–3.61x on 8. An infinity or a NaN in a dense conv's input or gradient makes its weight
gradient 4 to 11 times slower.

The depthwise kernels of `taps.rs` were compared with the ones they replaced in the same way on an i7-14700KF (AVX2, no
AVX-512), pinned to one P-core and to eight. Other programs were running. Each cell weights its shapes' median paired
ratios by their time, and ranges cover two runs. The forward keeps every bit on these shapes. It differs by rounding
where the horizontal stride is 1 and the vertical one is not: the old row loop rounded each product before adding it,
and the kernel fuses the two. The gradients add the same products in another order.

| Depthwise convs | 1 thread | 8 threads |
|---|---|---|
| folo-n's 3×3 at 640 px, fused inference | 1.30–1.32x | 1.28–1.34x |
| folo-n's 3×3 at 320 px, batch 8: forward | 1.07–1.08x | 1.14–1.17x |
| input gradient | 1.10–1.15x | 1.17–1.19x |
| weight gradient | 1.14–1.17x | 1.24–1.25x |
| 5×5, 7×7, 3×3 stride 2 and dilation 2, batch 8: forward | 1.61–1.66x | 1.56–1.60x |
| input gradient | 1.74–1.77x | 1.60–1.72x |
| weight gradient | 3.80–3.87x | 3.09–3.28x |

Depthwise convs are about 3% of folo-n's conv time in inference and 2% in training, so the detector as a whole hardly
changes. `cargo bench -p folo-core --bench conv -- dw` times one build on such shapes.

### Reusing the Small detector's coarse maps on CPU

The two top-down joins in [Small](MODEL.md) have three reduction blocks each.
In fused native F32 inference at batch one, `cpu::try_project_upcat2x_silu`
uses a 1×1 projection on the original coarse grid. A coarse site contributes to
four fine sites. Computing that part on the smaller grid saves
275,251,200 multiply-adds across both joins at 640×640.

- At P4, the input has 384 coarse channels followed by 256 fine channels.
  Project the first 256 coarse channels and keep that result separate.
  Project the next 128 on the coarse grid, repeat the partial sums at
  double resolution, then continue those dot products with the first
  128 fine channels. Add the first block's result only now. The last
  128 fine channels form a third block.
- At P3, each of the three inputs occupies its own block. Project the 256
  coarse channels, expand their result, then accumulate 256 fine channels
  and the 64-channel detail input in that order.

These boundaries keep the same F32 rounding as the concatenated projection.
The last block applies the bias and SiLU once. The CPU takes one read
guard per distinct storage to copy the weights, bias and any strided maps
and record a write generation for each contiguous map. It releases those
guards before scheduling parallel work. Workers pack contiguous maps
directly from the original tensor under short read guards. A busy storage
or a changed generation discards the projection and lets the caller run
the usual convolution. The 2×2 coarse-to-fine upsample-add
(`upsample_add2x`) runs in parallel with an AVX2 row-duplication kernel
(`add_dup_row2_avx2`) that preserves exact bit-for-bit output across thread
counts. The wider projections require
a 256-channel reduction block, 64 to 6,400 coarse sites, full-width fine
tiles and enough work saved per worker. Other shapes keep the existing path.

Run `RAYON_NUM_THREADS=2 cargo bench -p folo-vision --bench pyramid` to
compare the projections. The benchmark checks output bits on seeded tensors
before timing. It alternates which implementation runs first and discards
nine warm-up pairs. These are medians of 101 calls per implementation
in milliseconds on a Google Colab Intel Xeon at 2.20 GHz with two logical
CPUs sharing one physical core.

| Coarse grid | Join | Original, 1 worker | Reuse, 1 | Original, 2 workers | Reuse, 2 |
|---|---|---:|---:|---:|---:|
| 20×20 | P4 | 12.14 | 9.24 | 18.10 | 12.67 |
| 40×40 | P3 | 35.16 | 30.86 | 20.83 | 18.58 |
| 12×20 | P4 | 7.02 | 5.15 | 5.78 | 4.20 |
| 24×40 | P3 | 13.98 | 12.48 | 12.51 | 11.03 |
| 14×14 | P4 | 5.41 | 4.07 | 4.84 | 3.61 |
| 28×28 | P3 | 11.35 | 10.81 | 18.02 | 15.03 |

We also timed the complete CPU predictor on that machine. We used the
[public Small weights](https://github.com/himent12/folo/releases/tag/models),
F32, one image per call, square letterboxing and DFL-Rank. A call starts with
decoded RGB data and ends with output boxes. The two processes took turns
on the same 64 COCO val2017 paths sampled as in the
[Colab comparison](notes/colab-detection.md#what-a-prediction-costs).
Each row reports the median of the round medians in milliseconds and the
number of rounds in which reuse was faster. Every paired prediction
fingerprint matched. A change in the join time can be difficult to
distinguish from scheduling noise in the full predictor.

| Workers | Calls per round | Side | Original | Reuse | Faster rounds |
|---:|---:|---:|---:|---:|---:|
| 2 | 40 | 448 | 214.65 | 215.04 | 4/8 |
| 2 | 40 | 512 | 250.04 | 258.42 | 5/8 |
| 2 | 40 | 640 | 415.20 | 410.13 | 7/8 |
| 2 | 4 | 448 | 213.30 | 208.53 | 58/64 |
| 2 | 4 | 512 | 249.86 | 245.26 | 51/64 |
| 2 | 4 | 640 | 413.91 | 410.69 | 39/64 |
| 1 | 4 | 448 | 239.95 | 238.48 | 43/64 |
| 1 | 4 | 512 | 283.50 | 278.02 | 49/64 |
| 1 | 4 | 640 | 458.95 | 453.15 | 42/64 |

The long rounds followed 20 warm-up calls per process, the short ones 16.
These measurements predate the rebase and the change to acquire all
input guards together. The timed build copied each input under a separate
read guard. The source trees were
`2b0604fa216956816fe17eb22e4624bc12928ee6` and
`123bd4729384aa3778d542e8fdad3f2ff6c39b41`. The later GPU autocast
guard, ONNX export changes and reporting edits are outside the measured
CPU prediction path.

### Reusing projections across detector widths

The same CPU kernel can reuse the coarse grid across more than one complete
256-channel block. For example, the v1 Small P4 join at 640×640 reads 512
coarse channels and 256 fine channels. It computes both coarse blocks at
20×20, adds them in order, then expands the result to 40×40. P3 reuses
one complete block. Together the two joins save 314,572,800 multiply-adds
per image when both projections qualify.

If a block straddles the join, the fine grid continues the unfinished dot
product before adding any earlier blocks. This works even when there are
no earlier blocks. A separate detail input must start on a block boundary.
Shapes that could split the reduction across workers keep the ordinary
convolution. Native CPU inference can use this path with fused F32 weights
and SiLU for one or two images. A two-image batch shares one weight snapshot,
splits the workers between the images and expands both prefixes together.
When a full-width output has fewer coarse sites than output channels, the
ordinary projection avoids the extra snapshot. For one image on more than
four workers, splitting a dot product across grids in a wide projection
requires at least one complete coarse block. Both short and wide projections
release their input guards before scheduling parallel work.

Set `FOLO_BENCH_WIDE=1` for additional v1 and v2 shapes in the
`pyramid` benchmark. Add `FOLO_BENCH_BATCH=2` to measure two images. Each case checks the output bits against explicit
resize and projection before reporting paired timings.

### Nearest-neighbor decoder products

The decoder takes a coarse feature map, repeats each site twice in both axes and then
applies a padded 3×3 cross-correlation. Channels mix linearly until the bias and
normalization. Two neighboring coarse sites therefore share part of the same dot product.

Let `a,b` be adjacent sites in one channel and `L,M,R` the three kernel taps.
Insert zeros first. Repetition then amounts to convolving that sparse signal with
`[1,1]`. Before this last two-tap sum, a single pair contributes five coordinates.

```text
desired       aR     aM     aL + bR        bM     bL
products      aR     aM     (a-b)(L-R)     bM     bL
```

Add the first and last products to the middle one. Across pair boundaries, add the
rightmost contribution of the preceding pair to the current leftmost contribution.
The outside neighbor is zero at the image edge. Consecutive sums now give the four
fine outputs. All operations after the products are linear, so each product may sum
over input channels before reconstruction.

The same identity on both axes gives **25 channel dot products per 2×2 coarse tile**
and 16 fine outputs. The tile uses only nine distinct input transforms and 16
distinct filter transforms. A one-site expansion needs 36 dot products for the
same four sites, and a plain fine-grid convolution needs 144. These counts exclude
packing, additions, bias and memory traffic.

For one isolated pair with all boundary contributions retained, the five coordinates
have disjoint monomials and are linearly independent. Multiplication by the nonzero
polynomial `1 + t` is injective. The two-axis tensor product therefore has output
span of dimension 25. A bilinear algorithm that forms products of linear combinations
and then linearly combines the products needs at least 25 of them for that full tile.
This bound allows no sharing with neighboring tiles. It gives no lower bound on
wall time and does not imply global optimality for a whole image.

[Lavin and Gray](https://arxiv.org/abs/1509.09308) describe the spatial-transform,
channel-reduction and inverse-transform order for small convolutions. The five
coordinates here follow from the zero insertion and repetition in this decoder.
The [stride-two encoder](#stride-two-inference-on-folo-n) uses a different identity.

The evaluator uses native F32 only under `no_grad`. It checks the CPU device, filter and
bias shapes, the input channel count and the coarse spatial extent. At 2,048 input
channels or more it returns to the ordinary operator before packing weights or copying
inputs. This excludes split-K GEMMs whose extra partial products could exceed a
sample's share of the transform budget. Grids below 64 coarse sites,
batches larger than one with over 64 MiB of nine-plane projections, oversized operands
and unsupported types return to the existing operator. An eligible small or odd grid uses the
[nine-tap projection](OMNI.md#coarse-projections-for-2-decoder-stages) after the filter is
reordered once. The paired route keeps the transformed activations,
products and strip boundary buffers within a combined 64 MiB. The input copy and final
output have separate 64 MiB limits. Cached filters, per-channel bounds and worker scratch
are additional. Storage writes invalidate the cached filter transform.

For batches, each image gets an equal share of the 64 MiB transform budget.
Independent samples can run concurrently within that cap. If the paired contraction
cannot fit one aligned group of tile rows per sample, the batch runs one image at
a time with the full budget. A failed scale check returns the whole batch to the
original operator.

The paired contraction uses 64 to 256 input and output channels, both spatial dimensions
even and at least 64 tiles. The tile count must be a multiple of 16. It processes strips
of complete tile rows, targeting at most 512 tiles on one worker and 1,024 on several.
A single aligned strip can exceed that target. Only two partial rows cross a strip
boundary. For each horizontal product column, the last tile row leaves behind `m4` for the next row and `m3 + m4` for
the pending output. The next strip adds its first `m0` to the pending sum. Here `m0` through
`m4` are the five vertical products in the table above. This preserves addition order and
avoids repeating a dot product or allocating 25 planes across a whole wide image.

Each transformed channel dot receives two scale checks. For output channel `o`,
let `p[c]` be the product of the largest absolute transformed filter coefficient at
`(o,c)` and the largest absolute transformed input at channel `c`. The nine-projection
path uses the untransformed taps and inputs. Count the nonzero `p[c]` as `n`. A
zero product cannot introduce rounding into a finite partial sum. With F32 unit
roundoff `u = 2^-24` and `γ = n u / (1 − n u)`, require

```text
γ max_c p[c]  ≤ 3e-5
γ sum_c p[c]  ≤ 1/512
```

The first test screens the propagation of one dominant contribution through
the entire reduction. For instance, a dot starting at 400 can lose 255 terms of
size `2^-17` before the decoder cancels the 400. An estimate for one rounding
operation accepts it. The first test above rejects it. The second test also limits
the combined rounding allowance when many channels contribute at similar scales.
These are conservative scale checks on the channel reduction. They do not bound
the final error after input and filter transforms, reconstruction, or later layers.
Non-finite transforms, failed checks and non-finite outputs return to ordinary convolution.
The unmodified graph remains the reference for training, mixed precision and GPU.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench up2x` in release mode and
repeat with one worker. The benchmark compares `conv2d_up2x` with the selected route
on seeded F32 inputs at batch one. After one comparison for warm-up and parity, each
process alternates order for 11 timed pairs. The table uses the median of three
process medians on the i7-14700KF. Times are microseconds per call. The last column
counts channel dot products per four coarse sites.

| In → out | Coarse grid | Direct, 8 | Shared, 8 | Speedup | Direct, 1 | Shared, 1 | Speedup | Products |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 192 → 128 | 8×8 | 197.0 | 116.9 | 1.69× | 846.1 | 303.4 | 2.79× | 36 |
| 128 → 96 | 16×16 | 276.4 | 143.4 | 1.93× | 1547.7 | 458.5 | 3.38× | 25 |
| 96 → 64 | 32×32 | 559.8 | 253.5 | 2.21× | 3130.3 | 1002.5 | 3.12× | 25 |
| 192 → 128 | 12×40 | 879.4 | 377.3 | 2.33× | 5630.8 | 1749.5 | 3.22× | 36 |
| 128 → 96 | 24×80 | 2030.5 | 663.1 | 3.06× | 11385.4 | 3248.9 | 3.50× | 25 |
| 96 → 64 | 48×160 | 3777.7 | 1470.9 | 2.57× | 23911.6 | 7367.0 | 3.25× | 25 |
| 256 → 128 | 12×20 | 623.8 | 277.5 | 2.25× | 3829.6 | 1153.0 | 3.32× | 36 |
| 192 → 128 | 24×80 | 3957.1 | 1117.8 | 3.54× | 22511.3 | 5628.0 | 4.00× | 25 |
| 128 → 96 | 48×160 | 7387.0 | 2595.1 | 2.85× | 48128.5 | 13118.8 | 3.67× | 25 |
| 96 → 64 | 96×320 | 14855.2 | 5468.1 | 2.72× | 97948.9 | 31335.2 | 3.13× | 25 |
| 192 → 128 | 18×32 | 1007.8 | 349.3 | 2.89× | 6835.7 | 2128.4 | 3.21× | 25 |
| 128 → 96 | 36×64 | 1895.4 | 699.4 | 2.71× | 13447.5 | 4036.3 | 3.33× | 25 |
| 96 → 64 | 72×128 | 4143.1 | 1725.0 | 2.40× | 29007.0 | 9323.9 | 3.11× | 25 |
| 128 → 64 | 40×80 | 2039.9 | 685.0 | 2.98× | 13145.9 | 3752.2 | 3.50× | 25 |
| 64 → 32 | 80×160 | 2260.1 | 1200.2 | 1.88× | 15657.6 | 6085.2 | 2.57× | 36 |

Across these synthetic checks the peak absolute difference was 4.11e-6. The benchmark
fails at 3e-5. This tolerance applies to these inputs.

The previous Omni decoder already used nine projections. An earlier ablation used
the single-roundoff screen, before the channel-count checks above. It kept the same
packing and cache in both builds while replacing `Grid::pairs()` with `false`.
Over the 11 shapes eligible for pairing, the paired route won all 11 comparisons
on one worker and eight on eight workers. The largest parallel loss was 122.8 µs
against 117.2 µs at 128 → 96 and 16×16. The 96 → 64 projection at 96×320 took
6.13 ms against 7.46 ms on eight workers and 30.95 against 37.98 ms on one.
Holding the entire product grid in memory was slower in development, which
motivated the strip layout.

See [World](WORLD.md#cpu-decoder-projections) and [Omni](OMNI.md#shared-decoder-projections)
for timings and numerical drift on trained models.

### Pooling and upsampling
- **Max pooling** (`cpu/pool/mod.rs`) is separable (row pass, then column pass; same first-maximum argmax as a direct
  scan). When nothing is recorded (`no_grad`, or an input that does not require grad) it makes no index tensor
  (`Backend::max_pool2d_values`, on the CPU a select over `-inf`-padded rows, the same bits; a window far wider than
  the plane takes the clipped indexed scan instead). A row that is not a whole number of vectors ends with one that
  overlaps the last, not with a scalar tail, whose unpredictable branches made SPPF's 5×5 pools on 20-pixel rows up to
  twice as slow.
- **Average pooling** (`cpu/pool/mod.rs`) uses separable AVX2 row/column accumulation for contiguous `NCHW` planes.
- **Nearest upsampling** (`cpu/pool/upsample.rs`) includes specialized AVX2 `2×2` forward and backward fast paths
  (forward writes both output rows per input row in one pass via `unpacklo/hi` + `permute2f128`, 8 → 16 floats per
  step).

### Elementwise, normalisation, softmax, reductions, transpose and casts
- **AVX-512F, AVX2 & Wasm SIMD128 elementwise (`cpu/elementwise/{avx512_ops.rs, simd.rs, simd_log_tanh.rs, inplace_simd.rs, wasm_simd.rs, wasm_ops.rs}`):**
  16-wide pure-`avx512f` kernels (runtime-dispatched when `avx512f` is detected and `FOLO_NO_AVX512` is unset) cover
  forward standalone `Exp`, `Sigmoid`, `Silu`, `Gelu` (tanh approximation with `|x| >= 10` saturation guard), `Log`,
  `Tanh`, `Softplus`, arithmetic/math unary ops, transcendental backward kernels (except `log_bwd`, which runs exact
  IEEE-754 `g / x`), binary arithmetic/min/max/comparisons (except `Pow` and `Atan2`), and in-place ops. `where_cond`,
  arithmetic/math `unary_backward`, and non-AVX-512F CPUs dispatch to 8-lane non-FMA division-free AVX2 kernels on
  `x86_64` or 4-lane non-FMA Wasm SIMD128 kernels (`wasm_simd.rs`, `wasm_ops.rs`) on `wasm32 +simd128`, paired with
  bit-exact scalar twins for all non-NaN inputs (and preserving NaN payloads on single-operand ops). `ln_scalar` / AVX2 `ln8`
  (`simd_log_tanh.rs`) and Wasm SIMD128 `ln4` (`wasm_simd.rs`) evaluate the degree-10 `ln(1 + f)` polynomial
  (`LN_C2..LN_C10`) with a depth-reduced Estrin tree (`f4 = f2 * f2`, parallel degree-1 pairs `q0..q3`, then `r0`, `t3`,
  `r1`) instead of a serial Horner chain, reducing multiply-add dependency depth while preserving exact
  scalar/AVX2/AVX-512F/Wasm-SIMD128 bit parity. Omitting FMA guarantees identical bits across contiguous/strided paths,
  slice boundaries, thread counts, and `avx2`-only callers such as `folo-nn`'s `BatchNorm2d`. The fused conv/GEMM
  epilogue (`silu8` / `silu_bias_inplace`) keeps its FMA formulation. `Gelu` evaluates `x / 2 · (1 + tanh u)` as
  `x · sigmoid(2u)`: the same function, but the negative tail does not cancel, and its gradient takes one exponential.
- **LayerNorm & RMSNorm (`cpu/norm/{mod.rs, rms.rs, wasm_simd.rs, conditioned.rs}`):** fused forward and backward CPU
  kernels with fixed `REDUCE_BLOCK` pairwise tree reductions for thread-count-invariant bits. `layer_norm` dispatches
  16-wide AVX-512F row stats and apply loops (respecting `FOLO_NO_AVX512`, with an 8-lane masked step matching AVX2 on
  8..15 tails bit-for-bit), falling back to AVX2+FMA, 4-lane Wasm SIMD128 (`norm/wasm_simd.rs`), or scalar; `rms_norm`
  (`cpu/norm/rms.rs`) shares the same forward/backward apply loops with an `f64` cold-path guard against overflow or
  underflow near `eps == 0`.
- **Unit-stride fast paths & 8×8 AVX2 transpose (`cpu/elementwise/mod.rs`, `transpose.rs`, `transpose_wasm.rs`):**
  `strided_update` and `where3` take unit-stride fast paths when operands are contiguous along the inner axis, and 2-D
  `f32` transposes run through a cache-blocked (`32×32` L1 tile) 8×8 AVX2 kernel (`transpose_f32_2d`, with Wasm SIMD128
  transposes in `transpose_wasm.rs`).
- **Cache-tiled online softmax and fused backward (`cpu/softmax/`):** contiguous last-dim (`inner == 1`) rows up to
  `4096` floats (`ROW_TILE`) stay in L1 (`log_softmax` accumulates `sum(fast_exp(v − m))` in registers; `softmax`
  fuses `exp` + sum), using 8-wide AVX2 `fast_exp8` (or 4-lane Wasm SIMD128 `softmax/wasm_simd.rs`) and the 16-lane sum
  order of `sum_slice`; longer rows run an online `(m, s)` pass over `2048`-float L1 tiles (`ONLINE_TILE`) to avoid an
  extra DRAM pass. Non-last-dim (`inner > 1`) softmax tiles columns in stack-allocated `256`-float strips (`COL_TILE`,
  zero heap allocations). `Backend::softmax_backward` (`cpu/softmax/backward.rs`) is a fused single-allocation kernel
  eliminating 3 intermediate tensors and 2 full-tensor memory passes compared to the composite autograd path.
- **AVX2 & Wasm SIMD128 reductions, pooling, casts & indexing (`cpu/{reduce/, pool/, cast/, index/}`):** `Sum`, `Max`,
  `Min`, `reduce_var`, and `ArgMax`/`ArgMin` reductions run 8-wide AVX2 or 4-lane Wasm SIMD128 (`reduce/wasm_simd.rs`)
  preserving exact scalar NaN and signed-zero semantics; `topk` uses a zero-allocation linear scan for `k == 1`, a
  bounded `k`-element binary heap when `1 < k <= 1024` and `4·k < d`, and `select_nth_unstable_by` otherwise. Pooling
  and `2×2` nearest upsampling provide Wasm SIMD128 primitives (`pool/wasm_simd.rs`). CPU `cast` (`cpu/cast/`) borrows
  contiguous inputs without copying, parallelises above `PAR_MIN`, uses 32-wide hardware `F16C` (`VCVTPS2PH` /
  `VCVTPH2PS`, round-to-nearest-even) on `x86_64` with `avx + f16c`, and uses branchless Wasm SIMD128 conversions for
  `f32 ↔ f16` / `u8` / `u32`. Index ops (`cpu/index/simd.rs`) use AVX2 and Wasm SIMD128 helpers for index validation,
  `index_select`, `gather`, and `scatter_add`.

### BatchNorm statistics
folo-nn's train-mode BatchNorm on the CPU (`crates/folo-nn/src/layers/batchnorm/`, [NN.md](NN.md)) is built on
these kernels:
- It takes its statistics in `f64`, in one read of each plane: the 8-lane sum that fixes the mean's bits, and `Σx²`
  (each square is exact in `f64`), so `m2 = Σx² − (Σx)²/n`. That difference is used only where its rounding error is
  below 2⁻³⁰ of it (`|mean| / σ` under about 25 for large planes, 180 for small ones), and for all-zero planes, where
  it is exactly 0. Every other plane, other constant and non-finite ones included, takes a second read of squared
  deviations from the mean of each 256-value block. Blocks and planes merge with Chan's formula (no cancellation).
- It applies SiLU / ReLU in its own passes (forward and backward), bit for bit BatchNorm then `Tensor::silu` / `relu`
  (`cpu::silu` / `cpu::silu_backward` are the shared formulas).
- Its per-plane loops (`batchnorm/cpu/`) are written with AVX2 + FMA intrinsics where the CPU has both, and as
  portable loops elsewhere, bit for bit the same. A closure passed to a `#[target_feature]` function is not reliably
  inlined into it and then runs as SSE2 or scalar code, so the vector loops are such functions themselves.

### int8 convs
`cpu::q8` holds the kernels of int8 inference (docs/MODEL.md §9.6 has the arithmetic; folo-vision's
`model::quant` drives them). They work on raw buffers, not `Tensor`s:
- **Layout.** Activations are u8 codes in C4 words, `[N][C/4][H][W]` `u32` (byte `t` of a word is channel
  `4g + t`), each with an affine grid (`Grid { scale, zero }`). A channel slice on a multiple of 4 is a view (an
  offset), so split and concatenation copy nothing. Buffers come from the buffer cache (`q8::alloc`, `q8::recycle`)
  with 64 words of slack after the data.
- **Conv.** `q8::conv` takes the input parts of a concatenation (each with its zero point, which must be the one
  the weights were packed with), an optional residual and a `QConv` (s8 weights packed `[O/4][C/4·k·k][4]`, four
  to a word, the zero-point corrections, per-channel scales and biases; `C·k·k` at most `MAX_REDUCTION` = 2¹⁵ so
  the i32 sums cannot overflow, stride at most `MAX_STRIDE` = 64, padding at most `MAX_PAD` = 4096:
  `QConv::supports` names these limits, `q8::out_size` says whether a kernel fits an input, and `q8::conv_size`
  also whether the input, padded copy and output each fit one allocation (`isize::MAX` bytes), on 32-bit
  targets too) and writes u8 C4 codes or `f32` NCHW. A micro-kernel computes 4 output channels × 24 (or 8 × 48 /
  4 × 48 on 512-bit AVX-512 VNNI, 4 × 12 on Wasm SIMD128) output pixels in i32: 512-bit AVX-512 VNNI (`vnni512/`,
  `_mm512_dpbusd_epi32` pairing two adjacent C4 groups into `8 × 48` with 24 ZMM accumulators — 28 ZMMs live,
  halving B loads — plus `4 × 48` odd-group and hybrid 1×ZMM + 1×YMM `4 × 24` fallbacks, 64-byte-aligned L1
  B-panel packing for single- and decoupled multi-part `1×1` convs, and shared/multi-row `3×3` strips when
  `avx512f + avx512bw + avx512vl + avx512vnni` are detected at run time, gated off by `FOLO_Q8_NO_AVX512`),
  256-bit AVX-VNNI `vpdpbusd` (u8 × s8, 4 products per lane, no saturation) when the CPU has `avxvnni` (and AVX2,
  FMA), 256-bit AVX-512 VNNI VL (`avx512vnni` + `avx512vl`), exact AVX2 `vpmaddwd`, Wasm SIMD128 (pre-split `i16`
  weights and a fused `NR = 12` register-resident driver skipping `image_rows` on `1×1`), else portable scalar
  code with the same sums. For a full 4 × 24 AVX-VNNI step, `fused_epi/` uses all 16 YMM registers.
  Three hold the input pixels, twelve hold the sums, and one broadcasts each of the four packed weights in turn.
  The inline assembly requests VEX encoding so it works on AVX-VNNI CPUs without AVX-512.
  The AVX2 path broadcasts each packed weight once and uses arithmetic shifts to sign-extend the even and odd
  bytes into separate pairs of 16-bit weights for `vpmaddwd`.
  On x86-64 with AVX2 + FMA, `fused.rs` + `fused_epi/` (`mod.rs`, `avx2.rs`) + `fused_pack.rs` (256-bit) and `vnni512/` (512-bit) execute each task's
  L1-blocked `(c_tile, g, chunk)` tile loop and zero-spill epilogue inside a single `#[target_feature]` function
  (zero per-tile `vzeroupper`, zero indirect calls, 4× K-unrolled branch-free VNNI loops, direct strided and L1-resident
  B-panel packed single- and decoupled multi-part `1×1` K-loops that skip `image_rows` completely, hoisted flat-plane `wq == ow` loops with `VECS ∈ {1, 2, 3}`
  or `ZVECS ∈ {1, 2, 3}` tail specialization and direct stores on exact 8/16/32-pixel tails, and contiguous slice
  copies for non-contiguous cross-row chunks). Single-part `3×3, pad = 1` convs at stride 2 (except huge-weight / small-input shapes better served by channel-first splitting) and stride 1 run through `fused_3x3/` (dispatching 512-bit ZMM rows to `vnni512/strip_3x3.rs`) via a small-spatial (`oh <= 24`) shared-strip path or a single rayon pass over L1-resident rotating row strips (`RB ∈ {1..=4}` within a `48 KiB` L1D budget, horizontally chunked by `col_step <= 96` for `ow > 128` to keep `RB ∈ {2..=4}` L1-hot on wide `down2`/`stage2` layers, reusing per-thread TLS scratch, avoiding global padded buffers and a second barrier), passing `i32` accumulators directly in YMM registers to the epilogue when `!SILU && !HAS_RES` and staging cleanly through aligned tile scratch into out-of-line (`#[inline(never)]`) row-wise (`silu_q8_avx2_x3`) or split-pair (`silu_q8_avx2_x2`) SiLU epilogues so LLVM never spills K-loop accumulators across the transcendental step (the 512-bit ZMM strip stages accumulators in `AlignedTile512`), with compile-time `VECS ∈ {1, 2, 3}` (8/16/24-pixel) or `ZVECS ∈ {1, 2, 3}` (16/32/48-pixel) tail-chunk K-loops and direct stores on exact 8/16/32-pixel tails (matching YOLO/FOLO widths `40, 80, 160, 320` without wasting full-tile work on row tails). Remaining non-pointwise convs read a padded, phase-split copy of each image's rows (`rows.rs`: `image_rows`, padding
  with the zero point, parallelised across channel groups and row bands for few-group high-resolution layers, and rounding each channel group's phase block up to a 64-byte / 16-`u32` multiple to reduce
  cache-line false sharing across parallel `fill` workers) so each output pixel's taps are contiguous columns. The epilogue (`(acc − corr) · scale + bias` as one
  FMA, SiLU, the residual as one FMA, requantise) is the same `f32` operations in the scalar, AVX2, and 512-bit AVX-512 code, so
  results are bit-identical across kernels and thread counts; the AVX2 form runs on any CPU with AVX2 and FMA
  (`FOLO_Q8_SCALAR=1` turns off all vector paths, `FOLO_Q8_NO_VNNI=1` drops to AVX2, and `FOLO_Q8_NO_AVX512=1` drops
  from 512-bit ZMM to 256-bit YMM). Its SiLU (`q8::silu_q8`) is bit-exact within each arithmetic model (scalar,
  AVX2, and AVX-512 under native FMA; scalar and Wasm SIMD128 under non-FMA mul+add), computing `x / (1 + e^{−x})`
  with base-2 range reduction (clamping `x >= −85.0` so `−x·log₂(e) < 124` without an extra upper clamp,
  `1.5·2^23 + 127` magic rounding, single-shift `2^n`), a
  degree-5 Horner minimax `2^f` polynomial (`fmadd(p, 2^n, 1.0)`) evaluated across 2- or 3-vector batches (`silu_q8_avx2_x2`, `silu_q8_avx2_x3`, `silu_q8_avx512_x2`), and exact IEEE-754 hardware division `x / d` (`< 2.5e-7` hybrid
  error on native FMA and `< 3e-7` on Wasm non-FMA over `[-86, 86]`); the specialised epilogue writes contiguous 24- or 48-pixel tiles directly to the C4 output
  (for both 1×1 and within-row `k×k` chunks), packing four channels' codes with pre-packed 128-bit zero-point broadcasts (`z01`/`z23`), saturating `packs` / `packus`, and
  one in-lane byte shuffle. Work is split into (image, pixel block, channel block) tasks: capped at `3 · threads`, none
  under `2¹⁸` multiply-adds (keeping an `8×` serial floor at `threads >= 16` vs `2×` below so tiny layers do not pay wide-pool wakeup latency, while `plan_3x3_strip` scales channel splitting up to `threads / total_rbs` clamped to `4..=16` so small-height layers saturate 28+ threads without redundant `fill_row` passes on taller layers), with a heuristic that rounds multi-task pixel blocks to even chunk counts (192-byte / 3-cache-line multiples on contiguous planes) to reduce output-plane false sharing. An image whose
  input fits in 384 KiB (a core's L2) is split by channel blocks first, so tasks write whole output planes; pixel
  blocks of a few 24-column chunks would share cache lines with their neighbours on every plane. Bigger inputs
  are split by pixel blocks first, so each task reads its own part once. `q8::stem_u8` runs 3-channel `u8` `[R, G, B, 0]`
  stems directly in L1-resident rotating row strips with AVX2 even/odd de-interleaving and a fused per-row x86-64 tile pass (with `VECS ∈ {1, 2, 3}` / `ZVECS ∈ {1, 2, 3}` tail specialization); `q8::stem_spd12_u8`, `q8::stem_spd12_f32`, and `q8::stem_spd12_f32_tensor` (leaf-band `try_read` + `write_generation` with `snapshots_f32` fallback so no storage read guard spans a Rayon fork) fuse `SPD(2×2)` packing (from `[R, G, B, 0]` `u8` words or planar NCHW `f32` RGB) and the 12-channel `1×1` stem conv row-by-row inside a 4 KiB L1 strip (eliminating the 1.2 MB intermediate `spd_buf` round-trip), and `q8::pack_f32_to_spd12_c4` vectorises planar `f32` RGB to SPD12 C4 packing with AVX2.
- **Others.** 2× unrolled AVX2-vectorised `quantize` / `dequantize` (16 pixels / full 64-byte cache line per iteration, 4 channels per C4 word) between `f32` NCHW and C4
  codes, separable AVX2 max pooling on codes (`max` of bytes; exact since the grid is monotonic, reusing a thread-local
  scratch buffer for small serial planes below `MIN_POOLED`, a single pooled `ScratchWords` for larger serial planes,
  and per-worker pooled `ScratchWords` via `for_each_init` on the parallel path), and AVX2 nearest 2× upsampling, all
  with serial fast paths below `PAR_MIN`.

Tests (`cpu/q8/tests.rs` and `tests/q8_fast/`) check convs against an i64 reference at 1, 3 and 8 threads, with the real task size and
with one-MAC tasks (every split): 3×3 stride 1 and 2, 1×1, several input parts on different grids, residuals, `f32`
outputs, two images, and offset views with a longer image stride. They also check the task plan's bounds, the
refusals (zero points, long reductions, wrapping views, kernels larger than the input), `supports`, `out_size` and
`conv_size`,
VNNI against the scalar kernel, the SiLU against SiLU in `f64` and its scalar form against its AVX2 form bit for
bit, the epilogue's exact ties (to even, on both paths), `quantize_weights`' known answers (ties away from zero,
±127 at the row maximum), quantise round trips and the pools. `cargo bench -p folo-core --bench
q8_infer` times folo-n convolution shapes in int8 against the fused `f32` `conv2d_act`. Append
`-- folo2-s-3x3` to time the 3×3 backbone and neck convolutions of Small v2 Plus at 640 × 640.
The counts include all eligible layers before calibration selects which ones to keep in `f32`.

### The buffer cache
`f32` buffers from 16 KiB (`MIN_POOLED = 4096` floats) are recycled through a two-level cache (`cpu/pool_alloc/`;
`cpu::set_buffer_cache_limit`, default 1 GiB, 64 MiB in the browser module; `cpu::fit_buffer_cache` sets a quarter of a
memory limit, from 64 MiB to 1 GiB, as `folo` and the C library do [in a container](DOCKER.md#memory-limits);
`cpu::take_buffer` / `cpu::recycle_buffer` lend and return buffers for custom ops) so training and inference
loops do not pay page faults every step: a cache-line-isolated per-thread TLS magazine (guarded by an uncontended
per-thread mutex so `clear_buffer_cache` and limit changes can drain live slots immediately; at most 8 buffers, each
≤ 4 MiB, ≤ 16 MiB per thread) sits in front of the shared size-keyed pool. Each thread reserves byte-budget credit
in 1 MiB batches from the global credit counters so hot TLS `take` / `recycle` hits execute with zero global atomic
RMWs while still bounding both levels strictly within `set_buffer_cache_limit`, tracking exact `buffer_cache_bytes`
via thread-private `live_bytes`, reclaiming idle credit under pressure, and releasing all buffers and credit cleanly
on thread exit or epoch invalidation. The shared pool keeps no more free buffers of a length than were once asked for
and missing. So weights and pictures whose memory did not come from the cache don't pile up in it when they are dropped.
Buffers that never come back (moved out as a `Vec`, or lost with a thread that ended) stay counted, so for their length
the pool can still keep as many from elsewhere. Their count ends after 1,024 limits of traffic without a use of that
length, or when the limit falls below it. A buffer that comes back later is missing once more. When the shared pool is
full, lengths unused for two limits of traffic, and for twice the longest they ever went unused before coming back, are
evicted for the ones now asked for, so a later workload (another model, another input shape) gets cached too while one
that cycles through more than the cache holds keeps a cache-sized part.

### The dedicated pool
`cpu::in_pool` runs a forward or prediction in a dedicated Rayon pool so its kernels can reuse the same workers.
The closure inherits the caller's grad mode, autocast state and BatchNorm update policy. A worker can pause a
recomputation under `folo_nn::no_bn_stats_update()` to run another training job. That job still updates its own
running statistics, and the worker restores the paused job's guards on return or panic. The v1 and v2 detection
heads also capture these modes before splitting box and class work across workers and feature levels.

### Conditioned normalization on CPU

Native F32 inference partitions the activation buffer into complete groups or token rows.
A worker copies its tile into the output, releases the read lock, computes the usual LayerNorm
statistics, then overwrites its own rows. This keeps the large activation copy parallel and avoids
separate broadcast tensors and saved statistics. A strided activation uses a serial gather. The
small parameters are copied together before dispatch.

An identity marker in the derived cache of the storage spans the parameter copy and every tile read.
Writes invalidate the marker under the exclusive lock. This also covers aliased coefficients and
a writer that already advanced the public tensor version before waiting for a lock. A contended
read, eviction or invalidation discards the partial output and selects the ordinary path. No tile
read lock spans work submitted to Rayon.

For standardized data `z`, the operations
before GELU are `((z * gamma + beta) * (1 + scale)) + shift`. The first normalization in an AdaGN
block omits the two modulation terms. Keeping the affine and sample-specific steps in that order
preserves the intermediate rounding. Non-affine AdaLN uses `z * (1 + scale) + shift` per feature.
On `x86_64`, the update pass runs non-FMA 16-wide AVX-512F (`plane`/`d >= 16`, respecting
`FOLO_NO_AVX512`) or 8-wide AVX2 (`plane`/`d >= 8`, tiling AdaGN+GELU in 256-float L1-resident
chunks over `elementwise::gelu8` to avoid YMM spills, and 4×8-unrolled AdaLN), staying bitwise
identical to the scalar and composite paths. The reduction keeps the F64 retry for extreme
magnitudes.

The [conditioned kernels](../crates/folo-core/src/cpu/norm/conditioned.rs) apply under `no_grad`
from 4,096 elements for AdaLN and affine GroupNorm with GELU. Large single-group inputs and
single-token AdaLN inputs retain the composite path, as do partial pairs of modulation inputs.

The full-resolution Omni Nano stem uses **GroupNorm with SiLU** three times. Its CPU fast path
requires contiguous F32 input `[1, 32, H, W]`, eight groups, both contiguous affine parameters
and no FiLM. It runs on x86-64 with AVX2, without active AVX-512F, on 4–32 Rayon workers.
Each channel has 4,096–65,536 elements in complete blocks of 16. The kernel evaluates
`((x - mean) * inv_std) * gamma + beta` and uses the same SiLU as the unary tensor operation.
The convolution epilogue uses a different approximation. Groups of at least 32,768 elements
can share the update across workers after the reduction. Each worker writes only within one
channel at a time.

The GPU, WebAssembly, reduced-precision and gradient-recording paths retain their existing kernels.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench conditioned` for a seeded comparison
against the individual tensor operations, and repeat with one worker. Median microseconds per call
on the i7-14700KF performance cores, 17 alternating pairs of 32 calls per shape.

| Operation and shape | One worker, explicit | Combined | Speedup | Eight workers, explicit | Combined | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| AdaGN 1×64×64×64 + GELU | 570.59 | 440.52 | 1.30× | 159.79 | 138.44 | 1.15× |
| AdaGN 4×128×32×32 + GELU | 1155.16 | 892.36 | 1.29× | 264.97 | 182.20 | 1.45× |
| AdaGN 1×64×96×320 + GELU | 5138.74 | 3424.69 | 1.50× | 1122.69 | 697.52 | 1.61× |
| AdaGN 1×256×8×8 + GELU | 32.90 | 27.08 | 1.21× | 34.27 | 27.74 | 1.24× |
| AdaLN 1×256×256 | 41.82 | 26.55 | 1.58× | 17.11 | 8.54 | 2.00× |
| AdaLN 4×256×256 | 142.88 | 96.00 | 1.49× | 40.29 | 19.28 | 2.09× |
| AdaLN 1×1024×384 | 194.89 | 142.87 | 1.36× | 50.43 | 24.68 | 2.04× |

The benchmark checks every result bit against the composite operation before timing. All seven
shapes matched on both worker counts. The convolutional rows use eight groups. The transformer
rows use strided views of the conditioning matrix.

### CPU conditioning projections

Each of Nano DiT's six blocks projects a conditioning vector from 256 to 1,536 features.
Together the six matrices contain 9 MiB of F32 weights. A four-step Euler forecast
without guidance uses the same matrices four times, with a different input at each step.

For one or two rows, `cpu::try_linear_rows` can reuse the same 16-column weight panels
as [SwiGLU](#token-windows-for-cpu-swiglu). It handles the 128 → 256, 256 → 256,
256 → 512 and 256 → 1,536 projections on native CPU F32 under `no_grad`.
The first call records the layout and runs ordinary GEMM. The next call packs the
contiguous weight once, unless SwiGLU already packed it. Subsequent calls read
those panels directly with the ordinary GEMM row kernel. Bias is added separately.

Each eligible weight view retains at most 1.5 MiB of panels. The default Nano
conditioning layers together can retain 11 MiB. The storage cache keeps at most
two derived entries per storage and clears them on any write, including updates
through other views. A single use between writes never allocates the panels.

### Token windows for CPU SwiGLU

This section is about inference. A recorded graph calls `Tensor::swiglu_split` between two linear layers. On CPU its
kernels ([`swiglu_split.rs`](../crates/folo-core/src/cpu/swiglu_split.rs)) work row by row with the bits of the
separate `SiLU` and `mul`, forward and backward. With AVX2 the backward pass goes over a row once and shares one
exponential between the value and the slope of the gate. The portable version calls the elementwise kernels for the
slope and then the value.

The DiT feed-forward layer applies two linear maps, with a gate between them.
The gate acts independently on each token. A group of tokens therefore needs
no intermediate results from the rest of the sequence. Write `X` for a
window of `T` rows, `D` for the model width and `H` for the hidden width.

```text
[G, U] = X W_gate_upᵀ           [T, 2H]
S      = SiLU(G) ⊙ U             [T, H]
Y      = S W_downᵀ               [T, D]
```

The native F32 path keeps the tokens in rows. Pack each weight matrix
into panels of 16 output channels on first use. The worker reads the
input snapshot, computes the gate and up projections and replaces the
gate values with their gated product. The second projection writes
directly into this worker's rows of the snapshot. Weight mutations
invalidate the packed panels. Each of the three reads releases its storage
lock before the next one starts, so a writer can update both matrices in
either order. No lock spans the parallel work. As with separate layers,
a caller replacing a whole model must coordinate those updates with inference
if the two projections need to come from the same model revision.

Each worker needs `2TH` temporary floats beyond the output snapshot.
The only intermediate activations are this window's gate and up rows.
The two caches use about `3DH` floats plus panel padding per layer.
Packing costs time on first use. The arithmetic count is unchanged.

Take the token count divided by the number of Rayon workers and round up
to a whole micro-panel of six tokens. Cap this window at 36 tokens. At
`H = 680` the largest window holds 48,960 floats (191.25 KiB). With a batch
of four 256-token sequences, eight workers together need at most 1.50 MiB
of live temporary rows. The first ordinary linear layer alone produces
5.31 MiB of activations for this batch. These sizes exclude the input,
output, retained weights, and unused capacity in the allocator.

[Tile-Level Activation Overlap](https://arxiv.org/abs/2607.02521)
studies where to compute the gate inside GPU matrix products. Here the
CPU worker feeds two existing matrix kernels in sequence. The gate uses
the ordinary elementwise SiLU approximation, since using the convolution
epilogue's exponential changed the low bits in the output.

The supported graph has no biases and does not record gradients. Both contiguous
weights and the possibly strided input must be native CPU F32. The flattened
token count must be a multiple of 16 and at least 64, and the input must fit in
64 MiB. The model width is 128 through 512 and the hidden width is a multiple of
eight from 128 through 1,536. Both reductions use the same ascending 256-wide
K blocks as ordinary GEMM. Other configurations retain the original operations.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-world --bench swiglu`,
then repeat with one worker. Each shape compares the two ordinary
linear layers and split SiLU gate with `SwiGluFfn::forward`, using
the same F32 weights and activations. The harness checks every output
bit before timing. The first call includes weight packing. Warm timings
use 11 alternating pairs, each with a warm-up for both paths. Values
are medians of three process medians on an i7-14700KF pinned to the
performance cores. Times in milliseconds.

| Batch × tokens × D × H | 1 ordinary | 1 window | 8 ordinary | 8 window | 8 ratio | 8 first call |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 64 × 128 × 344 | 0.1381 | 0.1389 | 0.0690 | 0.0356 | 1.94× | 0.2151 |
| 1 × 64 × 256 × 680 | 0.5581 | 0.4552 | 0.1363 | 0.1143 | 1.19× | 0.5195 |
| 1 × 256 × 256 × 680 | 1.9576 | 1.7911 | 0.3647 | 0.3140 | 1.16× | 0.8268 |
| 1 × 256 × 256 × 1024 | 3.0601 | 2.7976 | 0.5462 | 0.4728 | 1.16× | 1.3255 |
| 4 × 256 × 256 × 680 | 8.9421 | 7.6955 | 1.2492 | 1.1161 | 1.12× | 1.8380 |
| 1 × 256 × 384 × 1024 | 4.8378 | 4.1453 | 0.7339 | 0.6836 | 1.07× | 1.4576 |
| 1 × 256 × 512 × 1368 | 9.2152 | 8.1058 | 1.2679 | 1.2253 | 1.03× | 3.0277 |

All seven shapes were faster with eight workers in all three launches.
With one worker the 64-token, 128-channel case was essentially flat.
The first call is slower than the warm ordinary graph for these shapes.
These measurements are for the layer alone. See [CPU feed-forward
windows](WORLD.md#cpu-feed-forward-windows) for trained rollouts.

### Eight-query self-attention

`Tensor::flash_attn`, `flash_attn_with` and `fused_qkv_flash_attn` run on
[one set of CPU kernels](../crates/folo-core/src/cpu/attention/mod.rs), whether or not a graph is
recorded: any `(N_q, N_kv, D)`, causal masks with `past_len`, and head-major or token-major outputs.

**Forward (`tile.rs`, `avx2.rs`).** Up to eight queries of a head form a tile, one per SIMD lane, and
the tile is transposed to `D × 8`. Blocks of keys (twelve at a time on AVX2) then add one outer product
per feature to their scores. Each lane subtracts its largest score, applies an `exp` that is within
1 ulp of the true value for `x <= 0`, and sums. The weighted values are added into strips of output
features held in registers, over key tiles that stay in L1. A full AVX2 tile does this for six rows and
then for two, so that a broadcast weight serves two or four vectors of a value. The last `D % 16`
features take all eight rows at once. A lone query (KV-cache decode, or the last of `N_q % 8 == 1`)
transposes keys instead of queries. Training also keeps each query's log sum of exponentials.

**Backward (`backward.rs`).** With `p = exp(scale · q·k − lse)` and `m = o·g`, the gradient needs
`ds = scale · p · (g·v − m)`, then `dQ = ds K`, `dK = dsᵀ Q` and `dV = pᵀ G`. For a block of 64
queries (32 under a causal mask) and 96 keys these are five small matrix products, which run on the
[GEMM](#gemm) micro-kernels from packed panels. Queries of one head share `dK` and `dV`. A head of
many queries is therefore cut into at most eight parts with private sums, added in order afterwards.
The number of parts depends only on the shape, and the private sums hold at most 64 MiB.

The exponent `scale · q·k − lse` and the factor `g·v − m` are differences of sums over the features,
which can be large and still cancel. The backward pass adds `q·k` in the feature order of the forward
pass, also across the 256-wide depth blocks of the GEMM, and `o·g` in the order of `g·v`. A key that
takes all the weight, such as the only visible one, therefore gets exactly `p = 1` and `ds = 0`.

What holds for the results:

- The bits depend on neither the thread count, the platform's `exp`, nor whether a graph is recorded.
- A query's output does not depend on the others in its tile, so a KV-cache decode step equals the
  same row of the full causal pass. Only the bits of a NaN, which Rust does not specify, can differ.
- Anything computed for a key behind a causal mask is discarded before it reaches a sum. A NaN or
  infinity in the future cannot leak.
- The AVX2+FMA and the portable kernels (other CPUs and WebAssembly) round differently. They agree
  within a tolerance, checked against an `f64` reference, and not bit for bit.
- Without features (`D = 0`) every visible key scores zero, so a saved log sum is the log of their number.
- Shapes whose offsets or scratch would overflow `usize` return an error.

If all inputs are contiguous they are read in place. Every task takes its own short, non-blocking read
lock and checks the storage's write generation. If any input is strided, or a writer interferes, all
of them are copied together under one deduplicated guard and the tasks run on the copies. Either way
every task sees the inputs as they were at one moment, and no lock is held while Rayon can steal
work. `run_reading` in [`snapshot.rs`](../crates/folo-core/src/cpu/snapshot.rs) does this for
attention and for the SwiGLU gate of a recorded graph.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench attention` and repeat with `1` to compare
against plain scalar loops. The table compares whole calls with the version before these kernels
(an i7-14700KF shared with other builds, both versions linked into one program and alternated call
by call, medians in milliseconds). It recorded graphs with serial scalar loops, and used AVX2
without FMA for inference.

| B × heads × N_q × N_kv × D | Inference, 1 thread | Inference, 8 threads | Training, 1 thread | Training, 8 threads |
|---|---:|---:|---:|---:|
| ViT-S at 224 px: 1 × 6 × 257 × 257 × 64 | 1.97 → 1.14 (1.7×) | 0.56 → 0.27 (2.1×) | 34.2 → 4.43 (7.7×) | 35.3 → 0.98 (35.9×) |
| ViT-S at 640 px: 1 × 6 × 1604 × 1604 × 64 | 78.4 → 41.5 (1.9×) | 14.6 → 8.92 (1.6×) | 1221 → 140 (8.7×) | 1263 → 25.7 (49.1×) |
| ViT windows: 16 × 6 × 100 × 100 × 64 | 6.15 → 3.20 (1.9×) | 1.59 → 0.57 (2.8×) | 82.6 → 10.9 (7.6×) | 84.1 → 2.18 (38.7×) |
| DiT: 4 × 4 × 256 × 256 × 64 | 6.46 → 3.74 (1.7×) | 1.39 → 0.63 (2.2×) | 88.5 → 12.0 (7.4×) | 88.8 → 2.22 (40.1×) |
| Narrow heads: 1 × 16 × 256 × 256 × 12 | 3.83 → 0.86 (4.5×) | 0.78 → 0.22 (3.5×) | 25.0 → 3.56 (7.0×) | 27.4 → 0.95 (28.8×) |
| Causal: 1 × 8 × 512 × 512 × 64 | 6.49 → 3.33 (1.9×) | 1.42 → 0.72 (2.0×) | 92.3 → 13.9 (6.6×) | 92.1 → 2.93 (31.5×) |
| Decode: 1 × 8 × 1 × 1024 × 64 | 0.14 → 0.13 (1.1×) | 0.12 → 0.04 (2.9×) | 3.28 → 1.33 (2.5×) | 3.26 → 0.45 (7.3×) |

Training is forward plus backward. On one thread the 1,024-key decode step is limited by reading 4 MiB
of keys and values, so faster kernels gain little there.

### Vectorized 2-D RoPE and packed QKV preparation

CPU `Tensor::rope2d` and `Tensor::qkv_qk_norm_rope2d` (forward and backward) live in
[`crates/folo-core/src/cpu/rope/`](../crates/folo-core/src/cpu/rope/mod.rs):

- **`rope2d` (forward & inverse):** Non-FMA AVX2 rotation (`a * c - b * s`, `a * s + b * c`, with
  IEEE sign-bit negation for inverse) preserves 0-ULP bitwise parity with the scalar formula across
  finite values, signed zeros, and infinities (and propagates NaNs consistently). Common widths
  (`head_dim ∈ {32, 48, 64}`) hoist each row's Y-axis `cos_h` / `sin_h` vectors into registers
  across all `gw` columns, and parallel execution splits across `(B · H · gh)` spatial rows above
  `131,072` elements (scaling even when `B = H = 1`).
- **`qkv_qk_norm_rope2d` forward:** Traverses packed `[B, N, 3·D]` input in token tiles
  `(b, n0..n1)` (with 8-head write-stream blocking when `H > 8`) so each token's `3·D` slice is read
  once and RoPE rows stay L1-resident across each head block instead of streaming `qkv` `H` times.
  Per-head RMSNorm, optional weight scaling, and 2-D RoPE fuse into a single write
  (`head_dim ∈ {32, 64}` run register-resident single-load / single-store AVX2+FMA with the exact
  `f64`-rescaled cold path on overflow/underflow/non-finite inputs). Works identically for both
  inference and `save_rstd` training passes (bitwise identical between `no_grad` and grad-enabled
  runs).
- **`qkv_qk_norm_rope2d` backward:** Replaces the ~25-op composite CPU fallback with a single-pass
  fused AVX2+FMA kernel computing `dqkv`, `dw_q`, and `dw_k`. Weight gradients accumulate into a
  fixed `(B, N, H, head_dim)`-only block partition reduced by pairwise binary tree so outputs are
  bitwise reproducible across every Rayon thread count.
- **Zero-copy lock safety:** All logical dimension products and byte sizes are checked against
  `usize` overflow and `isize::MAX` before dispatch. Multi-storage read sets are acquired
  deadlock-free via non-blocking `try_with_views_dyn` (releasing partial guards and yielding on
  write contention so concurrent multi-tensor writers such as `scale_many_` cannot AB-BA deadlock).
  Serial runs pre-allocate any strided or `F16` gather scratch before locking, borrow contiguous
  `F32` views (or gather/convert strided and `F16` views serially) under one deduplicated read guard
  without entering Rayon. Parallel runs pack all small weight and RoPE tables into one flat buffer
  (stack-backed up to 8 KiB) and validate large contiguous `F32` inputs together under one
  deduplicated guard, release all guards before Rayon, and read large contiguous tensors per task
  via non-blocking `try_with_views_dyn` verified by `Tensor::storage_write_generation()`; if a
  concurrent writer intervenes, every operand (including all tables) is re-snapshotted together
  under one deduplicated guard and executed serially.

Run `RAYON_NUM_THREADS=8 cargo bench -p folo-core --bench rope` (and with `1`) for paired
alternating A/B numbers against the scalar and composite baselines.

## Determinism
CPU results are bitwise identical from run to run and for every rayon thread count:
- full and long-row reductions use fixed blocks (8192 elements) combined by a fixed-order pairwise tree;
- reductions over inner dims give each output element to one task;
- the GEMM's K split depends only on the shape, and so do the private sums of attention gradients;
- accumulating scatters (`index_add`, `scatter_add` and the `index_select` / `gather` / `topk` gradients) partition
  work by destination and add sources in index order.

`crates/folo-core/tests/determinism.rs` checks this across pool sizes.

Release and debug builds are not checked against each other for training. Rust never contracts or reorders float
operations at any optimisation level, and one short CPU run (`folo train`, folo-n, 2 epochs at 128 px, seed 3, on
Windows) wrote the same losses, validation metrics and weights with both builds (timestamps and timings, such as
images per second, ETA and epoch time, aside). What can still make a build differ is a libm call (`exp`, `ln`, `tanh`,
`sin`, ...): where inlining lets the compiler see its argument, it may fold the call into the correctly rounded value,
elsewhere the platform's libm computes it, and the two can differ in the last bit (the synthetic generator drew its
squares this way until its sine and cosine stopped coming from libm). The platform's libm also differs between
operating systems, so two systems need not agree. The synthetic datasets ([DATA.md](DATA.md#synthetic-shapes)) and
benchmark variants ([BENCH.md](BENCH.md)) take no approximation from libm and are the same everywhere.

## Autograd
- Define-by-run, reverse mode. An op whose input requires grad records a node (`SmallVec` of storage-free `GraphEdge`s,
  plus a `BackwardState` holding saved `(Shared<StorageCell>, version)` cells and a backward closure built from ordinary
  tensor ops) on the result. Non-leaf edges retain only `Shared<Node>`, and leaf edges hold a `WeakShared<TensorInner>` plus
  forward-time `initial_req` so graph topology never pins input `StorageCell`s; live leaf edges still observe
  `set_requires_grad(false)` (suppressing gradient delivery) and in-place `to_dtype_()` / `to_device_()` (failing
  with `Error::Autograd` on gradient mismatch), while enabling `set_requires_grad(true)` after forward never
  retroactively differentiates already-recorded ops.
- **Dead-capture stripping and saved-only version checks:** ops save and version-check only the storages their backward
  closure actually reads (zero saved cells for storage-free ops such as `add`, `sub`, `cat`, `pad`, views, reductions,
  pooling, upsampling, and `to_dtype` / `to_device`; only the needed sibling for asymmetric ops such as `mul`, `div`,
  `matmul`, `conv2d`, and `where_cond`; output storage only for `softmax` / `log_softmax`). `Error::ModifiedInPlace` is
  checked against those saved storages rather than every forward input, so mutating an input storage that a backward
  closure does not read is allowed while mutating any saved activation, mask, index, or output fails cleanly.
- `loss.backward()` / `loss.backward_with(grad)` numbers the nodes and leaves it reaches (`topo_order`), accumulates
  gradients in a flat `Vec<Option<Tensor>>` on the reverse walk, and returns `Grads` (keyed by tensor id, leaves
  only); graphs are retained, so backward can run twice. The numbering borrows the graph, and it needs a hash map
  only for inputs that more than one handle leads to: a reference count of one means no second edge can. The visiting
  order fixes the order in which the gradients of a shared input are summed, so changing it changes bits.
- `Tensor::backward_consuming()` and `Tensor::backward_with_consuming(grad)` take `self` by value and release each
  visited node's saved storages (before invoking its backward closure), backward closure, and intermediate gradients
  progressively along the reverse walk. Each visited node can be consumed at most once: running backward again on a
  clone or another root sharing an already-consumed node returns `Error::Autograd`. A node that nothing else holds is
  freed as soon as it has run, and its state is taken without a lock.
- Graph teardown is iterative (`Shared::into_inner` in `Node::drop`, so deep graphs do not overflow the stack even under
  concurrent drops). `Tensor::storage_ref_count()` reports the live `Shared<StorageCell>` handle count (tensors, views,
  and saved autograd nodes sharing that storage).
- **Reused handles.** A step of an RL or DiT model makes thousands of tensors, storage cells and nodes. They are held by
  `Shared` (`src/shared.rs`), an `Arc` whose emptied allocation goes on a free list of the thread that dropped the last
  handle, where the next value of that type finds it. An allocation that a weak handle can still reach is never reused.
  A list grows to the number of values that were alive at once and stops at 4,096, about 3 MB per thread for the three
  types. Backward closures of up to 128 bytes live in their node (`src/closure.rs`) and need no allocation either.
- A backward closure keeps an input it reads with `Tensor::captured()`, which shares the handle of another op's result
  and detaches a leaf. Everything else a closure keeps (its own output, a cast copy) must be `detach()`ed, or it holds
  its graph from inside.
- `mean` records one node, not a sum, a scale and two casts. Its value and gradient run the same kernels in the same
  order as before, so the bits are those of the composite.
- A thread-local `no_grad()` guard disables recording (`enable_grad()` / `with_grad()` temporarily re-enable it).
- `folo_core::checkpoint(inputs, params, f)` trades compute for memory by running `f` under `no_grad` during the
  forward pass and recomputing it under `with_grad` + saved `with_autocast` on backward, verifying leaf params,
  output shape/dtype/device, storage versions for all declared inputs/params (including frozen tensors that may
  be mutated before backward), and rejecting any unlisted `requires_grad` leaf captured by `f` (nested checkpoints
  supported; `f` must be deterministic across forward and backward recomputation). A recomputed segment is walked
  once, so its activations are freed as the walk passes them, also under `backward()`. Nodes that `f` captured from
  outside the segment are kept. The outer walk does not know that the segment needs them, though: if it is a
  `backward_consuming()` and passes them before it replays the segment, the replay fails with "already consumed".
  Pass such a tensor in `inputs` instead.
- Fan-in gradients are summed in place when the running sum is a fresh tensor nothing else holds.
- `testing::grad_check` compares autograd against central finite differences (f64 loss accumulation); every
  differentiable op has a check in `crates/folo-core/tests/grad.rs`.

`cargo bench -p folo-core --bench autograd_tape` measures what recording and walking a graph costs the host. It runs
on a backend that allocates real shapes and computes nothing, so its times, allocation counts and peak device bytes
belong to the tape and not to the kernels. `--bench small_ops` does the same for graphs of small tensors (an RL
actor and critic loss, DiT blocks over 16 tokens, chains of views, many small loss terms), then runs them on the CPU
and prints a hash of the loss and gradient bits, to compare two builds.

## In-place updates
In-place updates for optimizers (`sub_assign`, `add_scaled_assign`, `copy_from`, `fill_assign`, `update_f32`, ...)
refuse to touch a tensor that requires grad unless `no_grad` is active, and bump the storage version: backward
through a graph that saved the old values fails with `Error::ModifiedInPlace` instead of using stale data.

`Tensor::try_copy_from_float_bytes` accepts native-endian bytes for a nonempty contiguous CPU view.
It copies matching F16 or F32 values bit for bit and widens aligned F16 input to F32 with the CPU cast kernel.
It returns `Ok(false)` without writing when the layout, device, byte count, alignment or dtype pair requires
the caller's fallback.

`Tensor::storage_write_generation()` advances under the exclusive lock, including for unversioned writes.
CPU readers can compare the generation before and after a set of read-locked tasks to detect writes between
them. The autograd version can advance while a writer is still waiting for the lock.

`Tensor::add_into_unique(self, rhs)` computes `self + rhs`. Non-NaN results match `Tensor::add` bit for bit, including
signed zeros and infinities, also when model call sites reorder `residual + conv_out` into
`conv_out.add_into_unique(&residual)`. NaN payloads are unspecified. It reuses `self`'s buffer in place via the serial
SIMD CPU kernel (`cpu::elementwise::inplace_simd`: AVX-512F / AVX2 / Wasm SIMD128 / scalar, holding no storage locks
across Rayon joins and acquiring `self`'s write lock to clear caches before reading `rhs`) whenever `no_grad` is active,
neither operand requires gradients, both are non-aliasing contiguous CPU `F32` tensors of identical shape (non-zero
`rhs` storage offsets are supported), `self` has `offset() == 0`, tight backing storage (`storage.len() == numel()`),
and exclusive ownership of its handle and storage cell (bumping the storage version and write generation and
invalidating derived and `F16` caches), and either `numel() <= 131_072` or `rayon::current_num_threads() <= 1` (so
larger L3/DRAM feature maps on multi-threaded pools retain parallel `Tensor::add` bandwidth); all other cases (training,
GPU, `F16`, shared/aliased, strided, non-zero `self` offset, oversized/prefix-narrowed `self` storage, large
multi-threaded tensors, or broadcast tensors) fall back directly to `Tensor::add` without mutating `self`.

## Custom and fused ops
- `Tensor::custom_op(name, inputs, output, backward)` lets downstream crates record fused kernels (Conv+BN+SiLU,
  BatchNorm, DFL / CIoU losses) with a hand-written backward; inputs and output are version-checked like built-in ops
  and a wrong gradient count or shape is an error at `backward()`. `Tensor::custom_op_only_saved(name, inputs, saved,
  output, backward)` uses storage-free `GraphEdge`s to pin and version-check only the explicitly passed `saved` tensors
  (leaving `inputs` and `output` unpinned on the tape, e.g. saving only compact index tensors for sparse GPU gathers),
  while `Tensor::custom_op_no_saved` is the zero-saved-storage counterpart for strictly linear / stateless ops whose
  backward depends only on the upstream gradient (pinning zero `StorageCell`s on the autograd tape). Prefer these two:
  `custom_op` keeps `output` alive until the backward has run, even if the closure never reads it.
- Fused ops with composite fallbacks (`ops/fused.rs`, `ops/conv_up2x.rs`, `ops/rope.rs`, `ops/flash_attn.rs`):
  `Tensor::conv2d_act` (conv + bias + activation), `Tensor::conv2d_act_cat` (the same over a channel concatenation,
  without writing it — inference and differentiable GPU training), `Tensor::conv2d_up2x` (algebraically exact
  4-quadrant `Upsample2x + Conv3x3`), `Tensor::conv2d_add` (conv + bias + fused residual add),
  `Tensor::batch_norm_act_train` / `batch_norm_act_train_backward` (train-mode BatchNorm + activation, running update
  in place), `Tensor::qkv_qk_norm_rope2d` (fused QKV split + optional QK-RMSNorm + optional 2-D spatial RoPE),
  `Tensor::flash_attn` / `Tensor::flash_attn_with` (online-softmax FlashAttention saving only `[B, H, N]` `LSE`),
  `Tensor::fused_qkv_flash_attn` (combining both into two GPU dispatches), and `Tensor::optimizer_step_` (in-place
  SGD / AdamW / EMA update) call optional `Backend` hooks. folo-gpu implements them; `CpuBackend` implements
  `conv2d_act`, `conv2d_act_at`, `conv2d_act_at_tiles`, `conv2d_act_cat`, `reduce_var`, `softmax_backward`,
  `layer_norm` / `layer_norm_backward`, `rms_norm` / `rms_norm_backward`, `space_to_depth_2x2`, and Philox PRNG
  (`rand_uniform_philox` / `rand_normal_philox`), while other hooks fall back to reference / composite implementations.

## Detector pre- and post-processing hooks
`ops/vision.rs` holds six hooks (four returning `Ok(None)` without a kernel so callers keep their host code,
`Tensor::u8_to_float_scale` falling back to `to_dtype(F32) * scale -> to_dtype(out_dtype)`, and
`Tensor::peak_suppress` with a built-in exact CPU reference + autograd and composite fallback); folo-gpu implements
all six:
- `Tensor::u8_to_float_scale`: contiguous `u8` tensor → scaled `f32` or `f16` tensor in a single pass.
- `Tensor::letterbox_rgb8`: raw `u8` images → letterboxed `f32` NCHW input, sampled with folo-data's exact resize
  taps.
- `Tensor::detect_candidates` / `Tensor::detect_candidates_with_iou`: head → per-anchor best class above `conf` with
  its decoded box, as a compact list, optionally fusing `iou_raw [B, 1, A]` with `iou_alpha ∈ [0, 1]` in `F32` with
  exact first-class tie-breaking.
- `Tensor::detect_class_sites` and `Tensor::detect_decode_sites`: the class pass of one head level into a list of
  candidate sites, and the decode of the boxes computed at those sites (candidate-first prediction, above).
- `Tensor::peak_suppress`: fused content-adaptive `3×3` peak-preserving lateral suppression
  `cls - softplus(alpha_raw) * sigmoid(gate_logit) * (max_pool2d(cls, 3, 1, 1) - cls)` over `[B, C, H, W]` with
  independent `F32`/`F16` inputs, `F32` internal math and parameter reductions, and exact `max_pool2d(3, 1, 1)`
  first-maximum tie-breaking in backward.

## Mixed precision
`folo_core::autocast` works like `torch.autocast`:
- While an `autocast()` guard is alive on the thread, `conv2d_with` and `matmul` of tensors on a backend that computes
  in f16 run in f16 (`F32` operands cast via recorded casts or cached parameter `F16` shadows via `Tensor::to_f16_cached`;
  a conv uses f16 copies of its weight and bias but is recorded against the f32 ones, and its backward writes the weight
  gradient straight to f32 with `Backend::conv2d_backward_weight_as` and bias gradient via `Tensor::reduce_sum_as` /
  `Backend::reduce_as`, while `matmul` backward writes `F32` parameter gradients via `Tensor::matmul_as` /
  `Backend::matmul_as`), and softmax runs in f32. `Tensor::matmul_scaled_as` also exposes `alpha * (a @ b)` storing
  `F16 x F16 -> F32` directly (used by QK-RMSNorm attention scores).
- Everything downstream runs in the dtype it receives; the fused train-mode BatchNorm takes f16 data with f32
  parameters and statistics.
- `Tensor::unscale_check_` (a `Backend::unscale_check` hook) is the loss scaler's fused unscale and overflow flag.

## RNG
Seeded RNG (`folo_core::rng::Rng`, xoshiro256++) for reproducible init, augmentation and tests. `Rng::ALGO`
(`"xoshiro256pp"`), `state()` and `from_state()` save and resume the exact stream (the `folo.rng` checkpoint entry).
For device-side deterministic sampling, `folo_core::rng::philox` implements pure-`u32` counter-based Philox-4x32-10
behind `Tensor::rand_uniform_on` / `Tensor::randn_on` and the optional `Backend::rand_uniform_philox` /
`Backend::rand_normal_philox` methods (bit-exact across CPU thread counts, and bit-exact CPU/GPU for `[0, 1)`
and exact power-of-two uniform spans; within `max(|lo|, |hi|, hi - lo) * f32::EPSILON` for arbitrary `[lo, hi)`
due to GPU FMA contraction).

## Backend integration contract
This is the contract for folo-gpu and any other device.
- **Registration.** Implement `folo_core::backend::Backend` and call `register_backend(Device::Gpu(i),
  Arc::new(backend))` at startup (for example from `folo_gpu::init()`). `backend(device)` looks it up; tensors on an
  unregistered device fail with `Error::BackendNotRegistered`.
- **Storage.** Device memory is `Storage::Device(DeviceStorage)`: folo-core stores the device, dtype and element count
  and an opaque `Box<dyn Any + Send + Sync>` buffer that only the backend downcasts. Build results with
  `DeviceStorage::new` and wrap foreign buffers into tensors with `Tensor::from_storage`.
- **Views.** Every method receives `View`s (storage + `Layout`). Layouts may be strided or broadcast (stride 0);
  outputs are fresh contiguous storages on the same device. folo-core validates shapes, dtypes and devices before
  calling; binary and `where_cond` operands arrive already broadcast to the output shape, and `matmul` operands have
  identical, already broadcast batch dims.
- **Required methods:** `name`, `full`, `upload`, `download` (to host, logical order), `copy_strided`, `copy_into`
  (strided write used by `cat`, `pad`, view gradients and `copy_from`), `cast`. Optional `alloc_uninit` (default
  `full(..., 0.0)`) allocates an uninitialised buffer for callers such as `cat` that overwrite every element, and
  `cast_many_f32_to_f16` batches `F32 → F16` casts (defaulting to per-view `cast`).
- **Compute methods** (unary + `unary_backward`, binary, `where_cond`, `reduce`, `reduce_var`, `softmax` +
  `softmax_backward`, `layer_norm` / `rms_norm` / `group_norm` with their backwards, `matmul`, conv2d forward /
  backward-input / backward-weight, pooling (`max_pool2d`, `max_pool2d_values`, `avg_pool2d`, `adaptive_avg_pool2d`) and
  upsampling with their backwards, `space_to_depth_2x2`, `index_select`/`index_add`/`gather`/`scatter_add`, `topk`)
  default to `Error::NotSupported { op, backend }` (except `max_pool2d_values`, which defaults to `max_pool2d`), so a
  backend can grow op by op. Gradients are composed from the same methods, so an op is trainable on a device once its
  forward and `*_backward` methods exist.
- **Gradient fast paths** with composing defaults: `index_select_backward` and `gather_backward` (default `full`
  zeros then `index_add` / `scatter_add`), plus mixed-dtype `reduce_as` (`Tensor::reduce_sum_as`; `ArgMax`/`ArgMin`
  require `I64` output), `matmul_as` (`Tensor::matmul_as` / `Tensor::matmul_scaled_as`, defaulting to widening
  `F16 -> F32` or casting the result), and `conv2d_backward_weight_as`.
- `max_pool2d_backward` also receives the pooling window (`Pool2dParams`), so a backend can compute the gradient as a
  gather (each input element visits only the windows that cover it) instead of a scatter with float atomics; the CPU
  backend ignores it.
- **Fused hooks** (`conv2d_act`, `conv2d_act_cat`, `conv2d_add`, `conv2d_up2x`, `conv2d_up2x_backward_input`,
  `conv2d_up2x_backward_weight_as`, `batch_norm_act`, `batch_norm_act_backward`, `group_norm_film_act` + backward,
  `layer_norm_adaln` + backward, `swiglu` + backward, `swiglu_split` + backward, `rope2d`, `qkv_qk_norm_rope2d`,
  `qkv_qk_norm_rope2d_backward`, `flash_attn`, `flash_attn_backward`, `optimizer_step`, `u8_to_float_scale`,
  `letterbox_rgb8`, `detect_candidates` / `detect_candidates_with_iou`, `peak_suppress`, `peak_suppress_backward`)
  default to `NotSupported`; folo-core's fused entry points then
  compose ordinary ops (or report "not available" so folo-nn uses its own path). `Tensor::rope2d` (`Backend::rope2d`)
  applies 2-D spatial rotary embeddings over `[B, H, h * w, 4 * q]` with independent `F32`/`F16` trig tables (`F32`
  trig arithmetic, `-sin` inverse in backward); `Tensor::qkv_qk_norm_rope2d` (`Backend::qkv_qk_norm_rope2d`) fuses QKV
  split, per-head QK-RMSNorm, and 2-D RoPE into one pass; and `Tensor::flash_attn` / `flash_attn_with` /
  `fused_qkv_flash_attn` (`Backend::flash_attn` / `flash_attn_backward`) run online-softmax FlashAttention without
  materialising `[B, H, N_q, N_kv]`. `batch_norm_act` and `optimizer_step` write
  into `&mut Storage` arguments (running statistics, parameters, optimizer state) that folo-core has write-locked,
  checked to be contiguous and distinct. The trait has further optional hooks with the same `NotSupported` default
  (`conv2d_act_at`, `conv2d_act_sites`, the multi-tensor `optimizer_step_many` /
  `optimizer_step_many_hetero` / `unscale_check_many` / `unscale_norm_clip_prepare` / `scaled_norm_many` /
  `norm_partials_many` / `scale_many` / `muon_step_many` updates and reductions, `unscale_check`,
  `detect_class_sites`, `detect_decode_sites`, `rand_uniform_philox`, `rand_normal_philox`), plus composing defaults
  such as `conv2d_act_at_tiles` (delegates to `conv2d_act_at`); each one's doc comment in
  `backend/mod.rs` names the `Tensor` method that reaches it.
- **Synchronisation.** `synchronize` (default no-op) waits for queued device work and reports asynchronous errors;
  `folo_core::backend::synchronize(device)` calls it. Backends may queue work lazily: only `download` (`to_vec`,
  `to_device(Cpu)`, `item`) and `synchronize` have to wait.
- **Testing.** The CPU backend is the reference: each GPU kernel should be tested against it within a stated
  tolerance.
