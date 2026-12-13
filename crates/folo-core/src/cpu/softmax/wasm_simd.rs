//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) `softmax` / `log_softmax` forward and backward kernels.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use super::{define_softmax_simd, tile_loop};
use crate::cpu::simd_wasm;

define_softmax_simd!(
    simd_wasm, lanes: 4, step2: 8, k16: 4, [],
    exp_fn: fast_exp4, row_max: row_max_and_nan_wasm, exp_sum: exp_shifted_sum_wasm,
    row_pass: apply_row_pass_wasm, col_tile: softmax_col_tile_wasm,
    red_blk: reduce_block_wasm, bwd_row: softmax_bwd_row_apply_wasm, bwd_col: softmax_bwd_col_tile_wasm
);
