//! 256-bit x86-64 microkernels (AVX-VNNI, AVX-512 VNNI VL, AVX2) for the fused 3×3 row-strip driver.

use std::arch::x86_64::*;

use super::super::fused_epi::{
    AlignedTile, GroupEpi, Scratch256, dispatch_epi8, dispatch_vecs, load_and_dp_256, store_tile_4x3,
};
use super::super::kernel::{MR, NR};
use super::BatchRowArgs;

macro_rules! define_3x3_strip_isa {
    (mod $mod_name:ident, feature = $feat:literal, dp_mode = $dp_mode:ident) => {
        pub(super) mod $mod_name {
            use super::*;

            #[target_feature(enable = $feat)]
            #[inline]
            #[allow(clippy::too_many_arguments)]
            unsafe fn k_loop_3x3<const IS_S2: bool, const VECS: usize>(
                groups: usize,
                a: *const i32,
                slots: [*const u32; 3],
                group_stride: usize,
                ev_w: usize,
                col: usize,
                acc: &mut AlignedTile,
            ) {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                // SAFETY: caller guarantees `groups * 9 * MR` weights and valid tap extents per slot.
                unsafe {
                    let (mut p0, mut p1, mut p2) = (slots[0].add(col), slots[1].add(col), slots[2].add(col));
                    let mut ap = a;
                    macro_rules! tap {
                        ($bp:expr, $aoff:expr) => {
                            load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, $bp, ap.add(($aoff) * MR), c);
                        };
                    }
                    macro_rules! row {
                        ($base:expr, $aoff:expr) => {
                            if IS_S2 {
                                let od = ($base).add(ev_w);
                                tap!(od, $aoff);
                                tap!($base, $aoff + 1);
                                tap!(od.add(1), $aoff + 2);
                            } else {
                                tap!($base, $aoff);
                                tap!(($base).add(1), $aoff + 1);
                                tap!(($base).add(2), $aoff + 2);
                            }
                        };
                    }
                    for _ in 0..groups {
                        row!(p0, 0);
                        row!(p1, 3);
                        row!(p2, 6);
                        ap = ap.wrapping_add(9 * MR);
                        p0 = p0.wrapping_add(group_stride);
                        p1 = p1.wrapping_add(group_stride);
                        p2 = p2.wrapping_add(group_stride);
                    }
                    store_tile_4x3!(_mm256_store_si256, __m256i, VECS, acc.0.as_mut_ptr(), c);
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn compute_rows<const IS_S2: bool, const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
                r: &BatchRowArgs<'_>,
            ) {
                let p = r.p;
                let stride = if IS_S2 { 2usize } else { 1usize };
                let (full_chunks, tail) = (p.ow / NR, p.ow % NR);
                let ks = p.groups * 9;
                let mut sc = Scratch256::new();
                let bptr = r.buf.as_ptr();
                // SAFETY: caller validated all buffer bounds, `rows_len <= 4`, slot indices, and disjoint
                // `(img, oy_start..oy_start + rows_len, ob_start..ob_end)` ownership.
                unsafe {
                    for g in r.ob_start..r.ob_end {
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
                            for chunk in 0..full_chunks {
                                let col = chunk * NR;
                                k_loop_3x3::<IS_S2, 3>(p.groups, a_panel, slots, r.group_stride, r.ev_w, col, &mut sc.acc);
                                ge.emit_contig::<SILU, HAS_RES, OUT_U8, 3, false>(std::ptr::null(), &mut sc, row_off + col, NR);
                            }
                            if tail > 0 {
                                let col = full_chunks * NR;
                                macro_rules! run_tail {
                                    ($v:literal) => {{
                                        k_loop_3x3::<IS_S2, $v>(p.groups, a_panel, slots, r.group_stride, r.ev_w, col, &mut sc.acc);
                                        ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, false>(std::ptr::null(), &mut sc, row_off + col, tail);
                                    }};
                                }
                                dispatch_vecs!(tail, run_tail);
                            }
                        }
                    }
                }
            }

            pub(in super::super) unsafe fn run_rows<const IS_S2: bool>(r: &BatchRowArgs<'_>) {
                // SAFETY: ISA checked by caller.
                unsafe { dispatch_epi8!(r.p.silu, r.p.res_view.is_some(), r.p.is_u8 => compute_rows; pre = [IS_S2]; (r)) };
            }
        }
    };
}

define_3x3_strip_isa!(mod vnni_3x3, feature = "avx2,fma,avxvnni", dp_mode = avxvnni);
define_3x3_strip_isa!(mod avx512vnni_3x3, feature = "avx2,fma,avx512vnni,avx512vl", dp_mode = avx512vnni);
define_3x3_strip_isa!(mod avx2_3x3, feature = "avx2,fma", dp_mode = avx2);
