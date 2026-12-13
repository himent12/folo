//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) reductions and `ArgMax`/`ArgMin` kernels, bitwise identical
//! to their scalar twins in `reduce/mod.rs` and `reduce/arg.rs` on all non-NaN inputs.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use super::arg::define_arg_simd;
use super::define_reduce_simd;
use crate::cpu::simd_wasm;

define_reduce_simd!(
    simd_wasm, lanes: 4, k16: 4, [], [],
    sum_blk: sum_slice_wasm, sum_sq: sum_sq_wasm, col_sum: col_sum_wasm,
    col_sq: col_sq_diff_wasm, minmax: minmax_slice_wasm, col_mm: col_minmax_wasm
);

define_arg_simd!(simd_wasm, lanes: 4, k16: 4, [], row: arg_row_wasm, col: arg_col_tile_wasm);
