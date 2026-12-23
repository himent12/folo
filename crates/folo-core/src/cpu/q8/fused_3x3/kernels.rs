//! 256-bit x86-64 microkernels (AVX-VNNI, AVX-512 VNNI VL, AVX2) for the fused 3×3 row-strip driver.

use std::arch::x86_64::*;

use super::super::fused_epi::{GroupEpi, Scratch256, dispatch_epi8, dispatch_vecs, load_and_dp_256};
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
            ) -> [[__m256i; 3]; 4] {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                // SAFETY: caller guarantees `groups * 9 * MR` weights and valid tap extents per slot.
                unsafe {
                    macro_rules! tap {
                        ($bp:expr, $wp:expr) => {
                            load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, $bp, $wp, c);
                        };
                    }
                    super::super::walk_3x3_taps!(IS_S2, groups, a, slots, group_stride, ev_w, col, tap);
                }
                c
            }

            #[target_feature(enable = $feat)]
            unsafe fn compute_rows<const IS_S2: bool, const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
                r: &BatchRowArgs<'_>,
            ) {
                let p = r.p;
                let stride = if IS_S2 { 2usize } else { 1usize };
                let ks = p.groups * 9;
                let mut sc = Scratch256::new();
                let bptr = r.buf.as_ptr();
                let col_step = r.col_step;
                // SAFETY: caller validated all buffer bounds, `rows_len <= 4`, slot indices, `col_step`
                // being a positive multiple of `NR`, and disjoint `(img, oy_start..oy_start + rows_len,
                // ob_start..ob_end)` ownership.
                unsafe {
                    let mut col0 = 0usize;
                    while col0 < p.ow {
                        let col1 = (col0 + col_step).min(p.ow);
                        let chunk_start = col0 / NR;
                        let chunk_end = col1 / NR;
                        let tail = col1 - chunk_end * NR;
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
                                for chunk in chunk_start..chunk_end {
                                    let col = chunk * NR;
                                    let c = k_loop_3x3::<IS_S2, 3>(
                                        p.groups, a_panel, slots, r.group_stride, r.ev_w, col,
                                    );
                                    ge.emit_contig_regs::<SILU, HAS_RES, OUT_U8, 3>(
                                        c, &mut sc, row_off + col, NR,
                                    );
                                }
                                if tail > 0 {
                                    let col = chunk_end * NR;
                                    macro_rules! run_tail {
                                        ($v:literal) => {{
                                            let c = k_loop_3x3::<IS_S2, $v>(
                                                p.groups, a_panel, slots, r.group_stride, r.ev_w, col,
                                            );
                                            ge.emit_contig_regs::<SILU, HAS_RES, OUT_U8, $v>(
                                                c, &mut sc, row_off + col, tail,
                                            );
                                        }};
                                    }
                                    dispatch_vecs!(tail, run_tail);
                                }
                            }
                        }
                        col0 = col1;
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
