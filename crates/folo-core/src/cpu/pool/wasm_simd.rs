//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) pooling and 2x2 nearest-upsampling primitives, bitwise
//! identical to their scalar and AVX2 counterparts.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::max_avx2::define_pool_simd;

macro_rules! pool_wasm_v {
    (deint_even $a:expr, $b:expr) => (u32x4_shuffle::<0, 2, 4, 6>($a, $b));
    (deint_odd $a:expr, $b:expr) => (u32x4_shuffle::<1, 3, 5, 7>($a, $b));
    (deint_even_i $a:expr, $b:expr) => (u32x4_shuffle::<0, 2, 4, 6>($a, $b));
    (deint_odd_i $a:expr, $b:expr) => (u32x4_shuffle::<1, 3, 5, 7>($a, $b));
    (fix_order_f $v:expr) => ($v);
    (fix_order_i $v:expr) => ($v);
    (pair_sum $p:expr) => {{
        let (a, b) = (v128_load($p as *const v128), v128_load(($p).add(4) as *const v128));
        f32x4_add(u32x4_shuffle::<0, 2, 4, 6>(a, b), u32x4_shuffle::<1, 3, 5, 7>(a, b))
    }};
    (max_step $b:expr, $a:expr) => {{
        let (b, a) = ($b, $a);
        v128_bitselect(a, b, v128_and(v128_not(f32x4_le(a, b)), f32x4_eq(b, b)))
    }};
    (beats_idx $b:expr, $bi:expr, $a:expr, $ai:expr, $neg1:expr, $zero:expr) => {{
        let (b, bi, a, ai) = ($b, $bi, $a, $ai);
        let take_a = v128_and(i32x4_gt(ai, $neg1), v128_or(i32x4_gt($zero, bi), v128_and(v128_not(f32x4_le(a, b)), f32x4_eq(b, b))));
        (v128_bitselect(a, b, take_a), v128_bitselect(ai, bi, take_a))
    }};
    (add_base $mi:expr, $vbase:expr, $neg1:expr) => {{
        let mi = $mi;
        v128_bitselect(i32x4_add(mi, $vbase), $neg1, i32x4_gt(mi, $neg1))
    }};
    (st_i64_clamped $p:expr, $mi:expr, $zero:expr) => (crate::cpu::simd_wasm!(st_i64 $p, i32x4_max($mi, $zero)));
    (dup_pair $v:expr) => ((u32x4_shuffle::<0, 0, 1, 1>($v, $v), u32x4_shuffle::<2, 2, 3, 3>($v, $v)));
    ($($t:tt)*) => (crate::cpu::simd_wasm!($($t)*));
}

define_pool_simd!(
    pool_wasm_v, lanes: 4, lanes2: 8, [],
    row_ew: row_ew_wasm, sum_pairs: sum_pairs_wasm, max_pairs: max_pairs_wasm,
    max_strided: max_strided_wasm, max_strided_idx: max_strided_idx_wasm,
    max_pairs_idx: max_pairs_idx_wasm, dup_row2: dup_row2_wasm, up2_bwd: upsample2x2_bwd_row_wasm
);
