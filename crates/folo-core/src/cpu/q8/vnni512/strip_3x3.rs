//! 512-bit AVX-512 VNNI rotating and shared row-strip `3×3` (`stride ∈ {1, 2}`, `pad = 1`) kernel and row
//! driver (`8 × 48` 24-ZMM paired output groups + `4 × 48` odd-group fallback, `rows_len ∈ 1..=4`, and
//! horizontal `col_step` chunking).

use std::arch::x86_64::*;

use super::super::fused_3x3::{BatchRowArgs, walk_3x3_taps};
use super::super::fused_epi::{AlignedTile, GroupEpi, Scratch256, dispatch_epi8};
use super::super::kernel::{MR, NR};
use super::{
    AlignedTile512, Scratch512, a_ptrs_n, emit_contig_8_n, emit_contig_512_n, for_og_groups, load_and_dp_8_n,
    load_and_dp_512_n, run_k_8, run_k_512, sweep_zmm_cols,
};

#[inline(always)]
fn a1_delta<const GROUPS: usize>(a: [*const i32; GROUPS]) -> usize {
    if GROUPS == 2 { (a[1] as usize).wrapping_sub(a[0] as usize) / std::mem::size_of::<i32>() } else { 0 }
}

/// `3×3` K-loop over `GROUPS` (`1` = `4 × 48` or `2` = `8 × 48`) adjacent output groups.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_512<const IS_S2: bool, const ZVECS: usize, const GROUPS: usize>(
    groups: usize,
    a: [*const i32; GROUPS],
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    acc: &mut [AlignedTile512; 2],
) {
    let delta = a1_delta(a);
    // SAFETY: caller guarantees `groups * 9 * MR` weights per group (`a[1] = a[0] + ks * MR` when `GROUPS == 2`)
    // and `col + ZVECS * 16` readable words per tap.
    unsafe {
        run_k_512!(ZVECS, GROUPS, acc, |z, c| {
            macro_rules! tap {
                ($bp:expr, $wp0:expr) => {{
                    let wp0 = $wp0;
                    let wps: [*const i32; GROUPS] =
                        std::array::from_fn(|gi| if gi == 0 { wp0 } else { wp0.add(delta) });
                    load_and_dp_512_n!(_mm512_loadu_si512, ZVECS, GROUPS, z, $bp, wps, c);
                }};
            }
            walk_3x3_taps!(IS_S2, groups, a[0], slots, group_stride, ev_w, col, tap);
        });
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn k_loop_3x3_8<const IS_S2: bool, const GROUPS: usize>(
    groups: usize,
    a: [*const i32; GROUPS],
    slots: [*const u32; 3],
    group_stride: usize,
    ev_w: usize,
    col: usize,
    (acc0, acc1): (&mut AlignedTile, &mut AlignedTile),
) {
    let delta = a1_delta(a);
    // SAFETY: caller guarantees `groups * 9 * MR` weights per group and `col + 8` readable words per tap.
    unsafe {
        run_k_8!(GROUPS, acc0, acc1, |c| {
            macro_rules! tap8 {
                ($bp:expr, $wp0:expr) => {{
                    let wp0 = $wp0;
                    let wps: [*const i32; GROUPS] =
                        std::array::from_fn(|gi| if gi == 0 { wp0 } else { wp0.add(delta) });
                    load_and_dp_8_n!(_mm256_loadu_si256, GROUPS, $bp, wps, c);
                }};
            }
            walk_3x3_taps!(IS_S2, groups, a[0], slots, group_stride, ev_w, col, tap8);
        });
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
            for_og_groups!(r.ob_start, r.ob_end, |g, G| {
                let (a, ge) = (
                    a_ptrs_n!(p.a, g, ks, G),
                    std::array::from_fn(|gi| GroupEpi::for_3x3::<HAS_RES, OUT_U8>(p, r.img, g + gi)),
                );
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
                            k_loop_3x3_512::<IS_S2, $zv, G>(
                                p.groups,
                                a,
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                &mut sc512.acc,
                            );
                            emit_contig_512_n::<SILU, HAS_RES, OUT_U8, $zv, false, G>(
                                &ge,
                                [std::ptr::null(); G],
                                &mut sc512,
                                row_off + $col,
                                $len,
                            );
                        }};
                    }
                    macro_rules! tile_8 {
                        ($col:expr, $len:expr) => {{
                            k_loop_3x3_8::<IS_S2, G>(
                                p.groups,
                                a,
                                slots,
                                r.group_stride,
                                r.ev_w,
                                $col,
                                (&mut sc24.acc, &mut acc24_1),
                            );
                            emit_contig_8_n::<SILU, HAS_RES, OUT_U8, G>(
                                &ge,
                                &mut sc24,
                                &acc24_1,
                                row_off + $col,
                                $len,
                            );
                        }};
                    }
                    sweep_zmm_cols!(col0, col1, tile_z, tile_8);
                }
            });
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
