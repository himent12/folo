# 16-wide AVX-512F Activations, Binary Ops, and Conditioned GroupNorm-FiLM-GELU

Runtime-dispatched 16-wide (`__m512`) pure AVX-512F CPU SIMD kernels for `folo-core`'s non-GEMM inference
hot paths:

- **Elementwise transcendentals and activations** (`crates/folo-core/src/cpu/elementwise/avx512_ops.rs`,
  wired into `simd.rs`, `simd_log_tanh.rs`, `mod.rs`, and `inplace_simd.rs`):
  - 2×16-unrolled (32 floats/iter) + 16-wide + stack-padded tail kernels for `exp`, `sigmoid`, `silu`
    (non-FMA `silu_op16` and FMA epilogue `silu16`), `gelu`, `tanh`, `ln`, `softplus`, their backward
    derivatives, and fused `bias_act_inplace` epilogues.
  - 16-wide unary ops (`relu`, `leaky_relu`, `hardswish`, `clamp`, `sqrt`, `rsqrt`, `recip`, `square`,
    `neg`, `abs`, scalar ops, `floor`, `ceil`, `round`, `sign`), 12 binary/comparison ops (`add`, `sub`,
    `mul`, `div`, `maximum`, `minimum`, `eq`, `ne`, `gt`, `ge`, `lt`, `le`), and in-place binary updates
    (`add`, `sub`, `mul`, `div`, `add_scaled`).
- **Conditioned normalization and LayerNorm** (`crates/folo-core/src/cpu/norm/conditioned.rs` and
  `crates/folo-core/src/cpu/norm/mod.rs`):
  - Two-pass 16-lane AVX-512F `mean` and FMA `var` statistics (`_mm512_add_ps`, `_mm512_fmadd_ps`) using
    fixed `REDUCE_BLOCK` (8192) chunks and pairwise `tree_combine`, keeping the exact 16-accumulator lane
    order and `f64` overflow/underflow fallback of `ln_row_stats`.
  - Single-pass fused 2×16-unrolled AVX-512F `AdaGN + FiLM + GELU` per-plane kernel
    (`((x - mean) * inv) * gain + bias`, optional `* (1 + scale) + shift`, then `gelu16`), eliminating the
    second memory pass over the activation buffer.
  - 2×16-unrolled AVX-512F `AdaLN` modulation and `norm_apply_avx512_k` forward LayerNorm/RMSNorm kernels
    (including a pure AVX-512F `K8 = 0x00FF` masked 8-lane FMA tail for `8..15` remainders so affine
    `LayerNorm` stays bitwise identical to 8-wide AVX2+FMA).
  - Short slices (`len < 16`), short non-contiguous inner runs (`< 16`), and small spatial planes
    (`plane < 16` in `group_gelu`) fall through to the AVX2/two-pass path to avoid 512-bit stack-padding
    overhead on tiny inputs.

## ISA Requirements and Runtime Dispatch

- Guarded with `#[cfg(target_arch = "x86_64")]` so `aarch64` and `wasm32` build without changes
  (`cargo check --target wasm32-unknown-unknown -p folo-core` verified).
- Uses **pure `avx512f` intrinsics only** (bitwise sign/abs/neg via 32-bit integer `_mm512_*_epi32` ops and
  `__mmask16` mask registers, with zero `avx512dq`/`avx512bw`/`avx512vl` dependency). Disassembly audit of
  the compiled `folo-core` binaries confirms `0` `vandps`/`vandnps`/`vorps`/`vxorps` ZMM instructions and
  Intel SDE `-skx -mix` confirms `0` `AVX512DQ_512` / `AVX512BW_512` instructions executed.
- Dispatched at runtime via a cached check:
  `std::is_x86_feature_detected!("avx512f") && std::env::var_os("FOLO_NO_AVX512").is_none()`.
- Set `FOLO_NO_AVX512=1` to force the AVX2/scalar fallback for A/B benchmarking and parity verification.

## Numerical Parity and Determinism

Every AVX-512F kernel executes the exact same IEEE-754 polynomial and lane-reduction order as its AVX2 and
scalar twins:

- Bitwise identical (`0` ULP max error, NaN classification preserved) between AVX-512F and
  `FOLO_NO_AVX512=1` across odd lengths (`0, 1, 7, 15, 16, 17, 31, 33, 1024, 65537`), extreme values
  (`-100, -20, -1, ±0, 1, 20, 100, ±Inf, NaN`, subnormals), and rayon thread counts (`1, 2, 4`).
- Verified natively on Colab (`cargo test -p folo-core`: 131 unit tests, all integration suites, 4 doctests)
  and under **Intel SDE 10.17.0 (`-skx`, Skylake-X AVX-512F)**:
  - All 13 `cpu::elementwise::` unit tests passed bit-for-bit (`avx512_transcendental_primitives_match_scalar_bit_for_bit`, `avx512_unary_and_binary_odd_lengths_and_extremes`, `inplace_simd`, `tests`).
  - All 6 `cpu::norm::` unit tests passed bit-for-bit (`conditioned::tests::*`, `norm::tests::*`).
  - `tests/avx512_ops.rs::avx512_matches_no_avx512_env_override` produced identical 128-bit IEEE-754 word
    digests over all `1,238,681` fixture outputs (`59b38a7de57dd1bc:36523d9c368574bc`) between live AVX-512F
    execution and `FOLO_NO_AVX512=1` (including affine `LayerNorm` on `d = 24, 31, 127` and extreme `f32::MAX`
    FMA edge cases, `RMSNorm`, non-contiguous short-row views, `4,096`-element small-plane `group_norm_film_act`,
    comparisons, and transcendental backward gradients).

## Verification & Colab Xeon Measurements

### 1. Intel SDE `-skx -mix` Dynamic Instruction-Mix A/B (Earlier 894,016-Output Fixture Run)

Measured on the initial PR revision (`94673cc06`) with `RAYON_NUM_THREADS=1` on the 894,016-output
`build_fixture()` workload (`exp`, `sigmoid`, `silu`, `gelu`, `tanh`, `relu`, `add`, `sub`, `mul`, `div`,
`maximum`, `minimum`, `group_norm_film_act(..., Gelu)`, `layer_norm_adaln`):

| Dynamic Counter | AVX-512F ON | `FOLO_NO_AVX512=1` | Change |
|---|---:|---:|---:|
| `*isa-set-AVX512F_512` (512-bit ZMM) | 1,791,533 | 0 | active on AVX-512F |
| `*isa-set-AVX512F_KOPW` (mask ops) | 182 | 0 | active on AVX-512F |
| `*isa-set-AVX512DQ_512` / `AVX512BW_512` | 0 / 0 | 0 / 0 | zero 512-bit DQ/BW counters observed |
| `*isa-set-AVX2` + `*isa-set-AVX` (256-bit) | 1,955,776 | 6,399,176 | 3.27× fewer 256-bit ops |
| Total SIMD ops (`AVX512F_512 + AVX2 + AVX`) | 3,747,309 | 6,399,176 | 1.71× fewer vector ops |
| `*total` dynamic instructions (incl. RNG/harness) | 38,603,687 | 43,154,971 | 1.12× fewer total ops |

### 2. Colab Xeon Host Baseline (`folo-build-2316` & `folo-onnx-2316`)

Both live Colab CPU sessions (`folo-onnx-2316` and `folo-build-2316`) currently run on 2-vCPU Intel Xeon @
2.20 GHz (Broadwell, AVX2+FMA, `hw_avx512f=false`), so both sessions exercise the AVX2 fallback path.
The table below records fallback baseline latencies on this branch (not a paired comparison against
`origin/main`). To run a live wall-clock AVX-512F A/B on an AVX-512F Xeon or Zen 4/5 host:

```bash
cargo bench -p folo-core --bench avx512_ops
FOLO_NO_AVX512=1 cargo bench -p folo-core --bench avx512_ops
```

Baseline median latency on `folo-build-2316` (2-vCPU Xeon 2.20 GHz, `RAYON_NUM_THREADS=2`, AVX2 fallback,
5 alternated paired trials):

| Benchmark | Elements | Median Latency (`us`) |
|---|---:|---:|
| `silu_16k` / `silu_262k` | 16,384 / 262,144 | 51.22 / 869.64 |
| `gelu_16k` / `gelu_262k` | 16,384 / 262,144 | 100.73 / 1855.70 |
| `sigmoid_16k` / `sigmoid_262k` | 16,384 / 262,144 | 51.27 / 1015.65 |
| `exp_16k` / `exp_262k` | 16,384 / 262,144 | 31.07 / 554.57 |
| `add_16k` / `add_262k` | 16,384 / 262,144 | 5.24 / 145.02 |
| `mul_16k` / `mul_262k` | 16,384 / 262,144 | 5.21 / 141.62 |
| `adagn_gelu_1x64x64x64` | 262,144 | 2298.20 |
| `adagn_gelu_4x128x32x32` | 524,288 | 5516.14 |
| `adagn_gelu_1x64x96x320` | 1,966,080 | 19274.16 |
| `adagn_gelu_1x256x8x8` | 16,384 | 125.97 |
| `adaln_1x256x256` | 65,536 | 133.19 |
| `adaln_1x1024x384` | 393,216 | 650.69 |
