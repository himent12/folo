//! 512-bit AVX-512 VNNI rotating row-strip `3×3` (`stride ∈ {1, 2}`, `pad = 1`) kernel and row driver.

use std::arch::x86_64::*;

use super::super::fused_3x3::BatchRowArgs;
use super::super::fused_epi::{AlignedTile, GroupEpi, Scratch256, dispatch_epi8, store_tile_4x3};
use super::super::kernel::MR;
use super::{AlignedTile512, NR512, Scratch512, emit_contig_512, load_and_dp_512, sweep_zmm_cols};

macro_rules! walk_3x3_taps {
    ($is_s2:expr, $groups:expr, $a:expr, $slots:expr, $gstride:expr, $ev_w:expr, $col:expr, $on_tap:ident) => {{
        let (mut p0, mut p1, mut p2) = ($slots[0].add($col), $slots[1].add($col), $slots[2].add($col));
        let mut ap = $a;
        for _ in 0..$groups {
            for base in [p0, p1, p2] {
                let taps = if $is_s2 {
                    let od = base.add($ev_w);
                    [od, base, od.add(1)]
                } else {
                    [base, base.add(1), base.add(2)]
                };
                for (k, tp) in taps.into_iter().enumerate() {
                    $on_tap!(tp, ap.add(k * MR));
                }
                ap = ap.wrapping_add(3 * MR);
            }
            p0 = p0.wrapping_add($gstride);
            p1 = p1.wrapping_add($gstride);
            p2 = p2.wrapping_add($gstride);
        }
    }};
}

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
            load_and_dp_512!(ZVECS, z, $bp, $wp, c)
        };
    }
    // SAFETY: caller guarantees `groups * 9 * MR` weights and `col + ZVECS * 16` readable words per tap.
    unsafe {
        walk_3x3_taps!(IS_S2, groups, a, slots, group_stride, ev_w, col, tap);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc.0.as_mut_ptr(), c);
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
unsafe fn compute_3x3_row<const IS_S2: bool, const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
    r: &BatchRowArgs<'_>,
) {
    let p = r.p;
    let ks = p.groups * 9;
    let (mut sc512, mut sc24) = (Scratch512::new(), Scratch256::new());
    let (bptr, row_off) = (r.buf.as_ptr(), r.oy_start * p.ow);
    // SAFETY: caller validated all buffer bounds and disjoint `(img, oy_start, ob_start..ob_end)` ownership;
    // `ow8 = ow.next_multiple_of(8)` guarantees `col + 16 <= ow8` for `rem >= 9` and `col + 8 <= ow8` for `rem <= 8`
    // whenever `col` is a multiple of 16.
    unsafe {
        let slots = [
            bptr.add(r.ord[0] * r.slot_words),
            bptr.add(r.ord[1] * r.slot_words),
            bptr.add(r.ord[2] * r.slot_words),
        ];
        for g in r.ob_start..r.ob_end {
            let a_panel = p.a.as_ptr().add(g * ks * MR);
            let ge = GroupEpi::for_3x3::<HAS_RES, OUT_U8>(p, r.img, g);
            macro_rules! tile_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    k_loop_3x3_512::<IS_S2, $zv>(
                        p.groups,
                        a_panel,
                        slots,
                        r.group_stride,
                        r.ev_w,
                        $col,
                        &mut sc512.acc,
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
            sweep_zmm_cols!(0, p.ow, tile_z, tile_8);
        }
    }
}

/// Execute one `3×3` rotating row-strip output row on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; row ownership and extents are valid.
pub(in super::super) unsafe fn run_3x3_row<const IS_S2: bool>(r: &BatchRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe {
        dispatch_epi8!(r.p.silu, r.p.res_view.is_some(), r.p.is_u8 => compute_3x3_row; pre = [IS_S2]; (r))
    };
}
