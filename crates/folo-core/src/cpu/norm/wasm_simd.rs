//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) `layer_norm` and `rms_norm` forward and backward kernels,
//! bitwise identical to their scalar twins in `norm/mod.rs` on all non-NaN inputs.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use super::define_norm_simd;
use crate::cpu::simd_wasm;

define_norm_simd!(
    simd_wasm, 4, 4, [],
    apply: norm_apply_wasm_k, sums: norm_bwd_sums_wasm_k, write: norm_bwd_write_wasm_k
);
