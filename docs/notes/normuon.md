# NorMuon & Cautious MuSGD

Design and verification note for PR `nn/normuon-cautious-musgd` in `crates/folo-nn/src/optim/`.

## Overview

Two 100% opt-in extensions to `MuSgd`:

1. **NorMuon (`MuonNormMode::NorMuon(NorMuonConfig)`)** — Neuron-wise Adaptive Second-Moment Orthogonalized Momentum (Li et al. 2025, arXiv:2510.05491).
2. **Cautious MuSGD (`ParamGroup::cautious(true)`)** — Hamiltonian-descent sign-agreement update masking (Liang et al. 2024, arXiv:2411.16085) applied to both the orthogonalised Muon update and the coupled/decoupled SGD branch of `MuSgd`.

When disabled (the default `MuonNormMode::None` and `cautious: false`), `MuSgd` executes the exact legacy CPU/GPU fused paths and emits byte-identical `OptimContract` JSON and `state_tensors()`.

## Algorithm

### NorMuon

After Polar / Newton–Schulz orthogonalisation produces `O` (reshaped as a 2-D matrix `[m, n]` with output-neuron dimension `m = dims[0]` and `n = numel / m`), NorMuon maintains a compact per-row second-moment vector `v` of length `m` (zero-initialised, `F32`, defaults `beta2 = 0.95`, `eps = 1e-10`):

```text
row_mean_sq[i] = (1 / n) * sum_j O[i, j]^2
v[i]           = beta2 * v[i] + (1 - beta2) * row_mean_sq[i]
O_hat[i, j]    = O[i, j] / sqrt(v[i] + eps)
O_out          = O_hat * (||O||_F / (||O_hat||_F + eps))
```

- **Frobenius-norm-preserving rescaling** keeps the overall update norm matched to Muon's spectral trust region while equalising under-utilised vs dominant output neurons/channels.
- Because any uniform scale factor on `v` cancels under Frobenius rescaling (when `v >> eps`), zero initialisation works immediately from step 1 with no per-parameter step counter.
- **CPU fast path:** in-place zero-allocation `normuon_apply_slice` using AVX2 `sum_sq_f32_slice`.
- **GPU path:** pure on-device tensor ops (`square`, `sum`, `OptimStep::Axpby`, `sqrt`, `div`, `mul`) with zero host synchronisation.

### Cautious MuSGD

When `ParamGroup::cautious` is enabled on a group:

- **Muon branch:** computes the sign-agreement mask `m_k = 1` iff `(O_k > 0 && g_k > 0) || (O_k < 0 && g_k < 0)` (no product underflow on subnormal/tiny gradients, preserving `0.0 * NaN = NaN` propagation), rescales active coordinates by `d / max(active, 1)`, and updates `p += (O * m) * ((d / max(active, 1)) * (-lr_muon))`. This guarantees `<g, Δp_muon> <= 0` (Lyapunov descent) even when momentum opposes the instantaneous gradient.
- **SGD branch:** delegates to `Sgd`'s existing cautious coupled/decoupled update kernels on CPU and GPU.

## Persistence & Backward Compatibility

- `OptimContract` gains an optional `muon_norm: Option<MuonNormMode>` (`skip_serializing_if = "Option::is_none"`).
- `MuSgd::state_tensors()` emits `{param}.normuon_v` (`[dims[0]]`, `F32`) **only** when NorMuon is enabled; `MuSgd::load_state()` restores it bit-identically (and validates shapes/presence when `step > 0`).
- `GroupContract::cautious` is now accepted and round-tripped for `OptimKind::MuSgd`.
- `FoloFile::resume` in `crates/folo-nn/src/io/checkpoint.rs` allowlists `optim.<param>.normuon_v` strictly for eligible Muon parameters when `folo.optim.muon_norm` enables NorMuon, rejecting stray `normuon_v` tensors when disabled or on ineligible parameters.

## Verification & Colab Benchmark

Verified on Google Colab (`folo-onnx-2316` CPU + `folo-transfer-2316` T4):

- `bash tools/file-size.sh` — all source files strictly under 1000 lines
- `cargo fmt --all -- --check` — clean
- `cargo clippy -p folo-nn --all-targets -- -D warnings` — 0 warnings
- `cargo check --target wasm32-unknown-unknown -p folo-nn` — clean
- `cargo test -p folo-nn` — all 109 tests passed (46 lib unit, 11 `folo_io`, 9 `gpu`, 8 `modules`, 20 `optim`, 5 `world_layers`, 10 doc-tests)

### 80-Step Convergence A/B Benchmark (`normuon_cautious_convergence_ab_benchmark`)

2-layer SiLU MLP (`16 -> 48 -> 16`, batch 32) with anisotropic input features and 16x target scale spread across output neurons (`MuSgdWeights { muon: 0.5, sgd: 0.5 }`, `NorMuon` `beta2 = 0.95`, `eps = 1e-10`).

**With cosine LR decay (`lr0 = 0.06` for MuSGD variants, `0.03` for AdamW; `--release` optimizer step latency on Colab Xeon CPU):**

| Optimizer | Step 1 | Step 20 | Step 40 | Step 60 | Step 80 (Final) | `w2` Row Update CV | Mean `opt.step` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AdamW` | 48.933376 | 6.175477 | 1.130821 | 0.410784 | 0.293662 | 0.2074 | 7.5 us |
| `MuSgd` | 48.933376 | 2.897276 | 0.269493 | 0.047014 | 0.019728 | 0.0726 | 240.1 us |
| `NorMuon` | 48.933376 | 2.940127 | 0.273761 | 0.048653 | 0.021490 | **0.0723** | 271.1 us |
| **`Cautious NorMuon`** | **48.933376** | **1.210583** | **0.067926** | **0.007989** | **0.002178** | 0.1023 | 318.8 us |

- **`Cautious NorMuon`** reaches **9.1x lower final loss** than standard `MuSgd` (`0.002178` vs `0.019728`) and **134.8x lower** than `AdamW` (`0.293662`), at `+32.8%` optimizer step overhead (`+78.7 us`, vs `+12.9%` / `+31.0 us` for `NorMuon` alone; negligible relative to forward+backward compute in real models).
- At constant LR (`lr = 0.06`, no decay), **`NorMuon`** improves final loss by **27.7%** over standard `MuSgd` (`0.028180` vs `0.038971`) while reducing output-neuron update coefficient of variation (`w2_row_update_CV`) by **17.4%** (`0.1525` vs `0.1846`, vs `0.2343` for `AdamW`).
