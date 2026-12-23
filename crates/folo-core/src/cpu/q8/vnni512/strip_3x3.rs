//! 512-bit AVX-512 VNNI rotating and shared row-strip `3×3` (`stride ∈ {1, 2}`, `pad = 1`) kernel and row
//! driver (`8 × 48` 24-ZMM paired output groups + `4 × 48` odd-group fallback, `rows_len ∈ 1..=4`, and
//! horizontal `col_step` chunking).

use std::arch::x86_64::*;

use super::super::fused_3x3::{BatchRowArgs, walk_3x3_taps};
use super::super::fused_epi::{
    AlignedTile, GroupEpi, Scratch256, apply_epi_256_raw, dispatch_epi8, store_tile_4x3,
};
use super::super::kernel::{MR, NR};
use super::{
    AlignedTile512, NR512, Scratch512, emit_contig_512, emit_contig_512_pair, load_and_dp_8x3_512,
    load_and_dp_512, sweep_zmm_cols,
};

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_512<const IS_S2: bool, const ZVECS: usize>(
    groups: usize,
    a: *const i32,
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    acc: &mut AlignedTile512,
) {
    let z = _mm512_setzero_si512();
    let mut c = [[z; 3]; 4];
    macro_rules! tap {
        ($bp:expr, $wp:expr) => {
            load_and_dp_512!(_mm512_loadu_si512, ZVECS, z, $bp, $wp, c)
        };
    }
    // SAFETY: caller guarantees `groups * 9 * MR` weights and `col + ZVECS * 16` readable words per tap.
    unsafe {
        walk_3x3_taps!(IS_S2, groups, a, slots, group_stride, ev_w, col, tap);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc.0.as_mut_ptr(), c);
    }
}

/// `8 × 48` (24 ZMM accumulators) `3×3` K-loop over two adjacent output groups `(a0, a1)`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_8x3_512<const IS_S2: bool, const ZVECS: usize>(
    groups: usize,
    (a0, a1): (*const i32, *const i32),
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    (acc0, acc1): (&mut AlignedTile512, &mut AlignedTile512),
) {
    let z = _mm512_setzero_si512();
    let (mut c0, mut c1) = ([[z; 3]; 4], [[z; 3]; 4]);
    let a1_delta = (a1 as usize).wrapping_sub(a0 as usize) / std::mem::size_of::<i32>();
    macro_rules! tap2 {
        ($bp:expr, $wp0:expr) => {{
            let wp0 = $wp0;
            load_and_dp_8x3_512!(_mm512_loadu_si512, ZVECS, z, $bp, wp0, wp0.add(a1_delta), c0, c1);
        }};
    }
    // SAFETY: caller guarantees `groups * 9 * MR` weights in both `a0` and `a1` (`a1 = a0 + ks * MR` inside one
    // contiguous allocation) and `col + ZVECS * 16` readable words per tap.
    unsafe {
        walk_3x3_taps!(IS_S2, groups, a0, slots, group_stride, ev_w, col, tap2);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc0.0.as_mut_ptr(), c0);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc1.0.as_mut_ptr(), c1);
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_8<const IS_S2: bool>(
    groups: usize,
    a: *const i32,
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    acc: &mut AlignedTile,
) {
    let mut c = [_mm256_setzero_si256(); 4];
    macro_rules! tap8 {
        ($bp:expr, $wp:expr) => {{
            let b0 = _mm256_loadu_si256(($bp) as *const __m256i);
            let wp = $wp;
            for r in 0..4 {
                c[r] = _mm256_dpbusd_epi32(c[r], b0, _mm256_set1_epi32(*wp.add(r)));
            }
        }};
    }
    // SAFETY: caller guarantees `groups * 9 * MR` weights and `col + 8` readable words per tap.
    unsafe {
        walk_3x3_taps!(IS_S2, groups, a, slots, group_stride, ev_w, col, tap8);
        for (r, v) in c.into_iter().enumerate() {
            _mm256_store_si256(acc.0[r].as_mut_ptr() as *mut __m256i, v);
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_8x1_256<const IS_S2: bool>(
    groups: usize,
    (a0, a1): (*const i32, *const i32),
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    (acc0, acc1): (&mut AlignedTile, &mut AlignedTile),
) {
    let (mut c0, mut c1) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
    let a1_delta = (a1 as usize).wrapping_sub(a0 as usize) / std::mem::size_of::<i32>();
    macro_rules! tap8x2 {
        ($bp:expr, $wp0:expr) => {{
            let b0 = _mm256_loadu_si256(($bp) as *const __m256i);
            let wp0 = $wp0;
            let wp1 = wp0.add(a1_delta);
            for r in 0..4 {
                c0[r] = _mm256_dpbusd_epi32(c0[r], b0, _mm256_set1_epi32(*wp0.add(r)));
            }
            for r in 0..4 {
                c1[r] = _mm256_dpbusd_epi32(c1[r], b0, _mm256_set1_epi32(*wp1.add(r)));
            }
        }};
    }
    // SAFETY: caller guarantees `groups * 9 * MR` weights in both `a0` and `a1` (`a1 = a0 + ks * MR`) and `col + 8` words per tap.
    unsafe {
        walk_3x3_taps!(IS_S2, groups, a0, slots, group_stride, ev_w, col, tap8x2);
        for r in 0..4 {
            _mm256_store_si256(acc0.0[r].as_mut_ptr() as *mut __m256i, c0[r]);
            _mm256_store_si256(acc1.0[r].as_mut_ptr() as *mut __m256i, c1[r]);
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn compute_3x3_row<const IS_S2: bool, const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
    r: &BatchRowArgs<'_>,
) {
    let p = r.p;
    let (stride, ks) = (if IS_S2 { 2usize } else { 1usize }, p.groups * 9);
    let (mut sc512, mut sc24, mut acc24_1) =
        (Scratch512::new(), Scratch256::new(), AlignedTile([[0; NR]; MR]));
    let (bptr, col_step) = (r.buf.as_ptr(), r.col_step);
    // SAFETY: caller validated all buffer bounds, `rows_len <= 4`, `col_step` being a positive multiple of
    // `NR512 = 48` (hence `col0 % 16 == 0`), and disjoint `(img, oy_start..oy_start + rows_len, ob_start..ob_end)`
    // ownership; `ow8 = ow.next_multiple_of(8)` guarantees `col + 16 <= ow8` for `rem >= 9` and `col + 8 <= ow8`
    // for `rem <= 8` whenever `col % 16 == 0`.
    unsafe {
        let mut col0 = 0usize;
        while col0 < p.ow {
            let col1 = (col0 + col_step).min(p.ow);
            let mut g = r.ob_start;
            while g + 2 <= r.ob_end {
                let (a0, a1) = (p.a.as_ptr().add(g * ks * MR), p.a.as_ptr().add((g + 1) * ks * MR));
                let (ge0, ge1) = (
                    GroupEpi::for_3x3::<HAS_RES, OUT_U8>(p, r.img, g),
                    GroupEpi::for_3x3::<HAS_RES, OUT_U8>(p, r.img, g + 1),
                );
                for r_idx in 0..r.rows_len {
                    let row_off = (r.oy_start + r_idx) * p.ow;
                    let s0 = r_idx * stride;
                    let slots = [
                        bptr.add(r.ord[s0] * r.slot_words),
                        bptr.add(r.ord[s0 + 1] * r.slot_words),
                        bptr.add(r.ord[s0 + 2] * r.slot_words),
                    ];
                    macro_rules! tile_z2 {
                        ($col:expr, $zv:literal, $len:expr) => {{
                            k_loop_3x3_8x3_512::<IS_S2, $zv>(
                                p.groups,
                                (a0, a1),
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                (&mut sc512.acc0, &mut sc512.acc1),
                            );
                            emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, $zv, false>(
                                (&ge0, &ge1),
                                (std::ptr::null(), std::ptr::null()),
                                &mut sc512,
                                row_off + $col,
                                $len,
                            );
                        }};
                    }
                    macro_rules! tile_8_2 {
                        ($col:expr, $len:expr) => {{
                            k_loop_3x3_8x1_256::<IS_S2>(
                                p.groups,
                                (a0, a1),
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                (&mut sc24.acc, &mut acc24_1),
                            );
                            ge0.emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(
                                std::ptr::null(),
                                &mut sc24,
                                row_off + $col,
                                $len,
                            );
                            let acc1_ptr = acc24_1.0.as_ptr() as *const i32;
                            ge1.emit_contig_w::<HAS_RES, OUT_U8, NR>(
                                (&mut sc24.qw, &mut sc24.fv),
                                row_off + $col,
                                $len,
                                8,
                                |rp, q_dst, f_dst, f_stride| {
                                    apply_epi_256_raw::<SILU, HAS_RES, OUT_U8, 1, false, true>(
                                        acc1_ptr,
                                        std::ptr::null(),
                                        &ge1,
                                        (rp, q_dst, f_dst, f_stride),
                                    );
                                },
                            );
                        }};
                    }
                    sweep_zmm_cols!(col0, col1, tile_z2, tile_8_2);
                }
                g += 2;
            }
            if g < r.ob_end {
                let a_panel = p.a.as_ptr().add(g * ks * MR);
                let ge = GroupEpi::for_3x3::<HAS_RES, OUT_U8>(p, r.img, g);
                for r_idx in 0..r.rows_len {
                    let row_off = (r.oy_start + r_idx) * p.ow;
                    let s0 = r_idx * stride;
                    let slots = [
                        bptr.add(r.ord[s0] * r.slot_words),
                        bptr.add(r.ord[s0 + 1] * r.slot_words),
                        bptr.add(r.ord[s0 + 2] * r.slot_words),
                    ];
                    macro_rules! tile_z {
                        ($col:expr, $zv:literal, $len:expr) => {{
                            k_loop_3x3_512::<IS_S2, $zv>(
                                p.groups,
                                a_panel,
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                &mut sc512.acc0,
                            );
                            emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, false>(
                                &ge,
                                std::ptr::null(),
                                &mut sc512,
                                row_off + $col,
                                $len,
                            );
                        }};
                    }
                    macro_rules! tile_8 {
                        ($col:expr, $len:expr) => {{
                            k_loop_3x3_8::<IS_S2>(
                                p.groups,
                                a_panel,
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                &mut sc24.acc,
                            );
                            ge.emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(
                                std::ptr::null(),
                                &mut sc24,
                                row_off + $col,
                                $len,
                            );
                        }};
                    }
                    sweep_zmm_cols!(col0, col1, tile_z, tile_8);
                }
            }
            col0 = col1;
        }
    }
}

/// Execute `rows_len` (`1..=4`) `3×3` rotating/shared row-strip output rows on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; row ownership and extents are valid.
pub(in super::super) unsafe fn run_3x3_row<const IS_S2: bool>(r: &BatchRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe {
        dispatch_epi8!(r.p.silu, r.p.res_view.is_some(), r.p.is_u8 => compute_3x3_row; pre = [IS_S2]; (r))
    };
}
