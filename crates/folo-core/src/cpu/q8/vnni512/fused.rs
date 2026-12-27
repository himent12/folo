//! 512-bit AVX-512 VNNI fused tile-block drivers (`8 × 48` 24-ZMM paired groups + `4 × 48` odd-group fallback)
//! for single-part convs, decoupled multi-part convs, and direct `u8` stem rows (delegating eligible `1×1`
//! pointwise tasks to L1-resident B-panel packing in `super::pack`).

use std::arch::x86_64::*;

use super::super::fused_epi::{
    AlignedTile, AlignedTileF32, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask, StemRowArgs,
    accum_part_f32_256, dispatch_epi4, dispatch_epi8,
};
use super::super::kernel::{MR, NR};
use super::pack::{
    run_packed_1x1_512_spec, run_packed_1x1_multi_512_spec, should_pack_1x1_512, should_pack_1x1_multi_512,
};
use super::{
    AlignedTileF32_512, NR512, Scratch512, a_ptrs_n, accum_part_f32_512, emit_contig_8_n, emit_contig_512_n,
    for_og_groups, k_loop_1x1_parts_512, k_loop_bmode_8, k_loop_bmode_512, k_loop_rows_512,
    kernel_avx512vnni_zmm, sweep_zmm_cols,
};

/// Shared flat + padded-`Rows` tile sweep for single-part and multi-part 512-bit AVX-512 VNNI drivers.
macro_rules! sweep_fused_512 {
    (
        $tc:expr, $ks_total:expr,
        |$g:ident, $gr:ident, $c0:ident, $c1:ident| flat => $flat:block,
        |$g2:ident, $gr2:ident| setup => { $($setup:stmt;)* },
        |$col:ident, $oy0:ident, $ox0:ident| pair48 => $pair48:block,
        |$cols:ident| single24 => $single24:block
    ) => {{
        if $tc.wq == $tc.ow {
            let (col_start, col_end) = ($tc.cb_start * NR, ($tc.cb_end * NR).min($tc.r_n));
            let col_tile = ((24 * 1024 / ($ks_total.max(1) * NR512 * 4)).clamp(1, 8)) * NR512;
            let mut $c0 = col_start;
            while $c0 < col_end {
                let $c1 = ($c0 + col_tile).min(col_end);
                for_og_groups!($tc.ob_start, $tc.ob_end, |$g, $gr| $flat);
                $c0 = $c1;
            }
            return;
        }
        let cb_tile = (24 * 1024 / ($ks_total.max(1) * NR * 4)).clamp(1, 16);
        let mut c0 = $tc.cb_start;
        while c0 < $tc.cb_end {
            let c1 = (c0 + cb_tile).min($tc.cb_end);
            for_og_groups!($tc.ob_start, $tc.ob_end, |$g2, $gr2| {
                $($setup)*
                let mut chunk = c0;
                while chunk < c1 {
                    let $col = chunk * NR;
                    let ($oy0, $ox0) = ($col / $tc.wq, $col % $tc.wq);
                    if chunk + 1 < c1 && $col + NR512 <= $tc.r_n && $oy0 < $tc.oh && $ox0 + NR512 <= $tc.ow {
                        $pair48
                        chunk += 2;
                        continue;
                    }
                    let $cols = NR.min($tc.r_n - $col);
                    $single24
                    chunk += 1;
                }
            });
            c0 = c1;
        }
    }};
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn run_single_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(t: &SinglePartTask<'_>) {
    if should_pack_1x1_512(t) {
        // SAFETY: ISA and buffer bounds forwarded from caller; `should_pack_1x1_512(t)` holds.
        return unsafe { run_packed_1x1_512_spec::<SILU, HAS_RES, OUT_U8>(t) };
    }
    let (tc, ks) = (&t.c, t.ks);
    let (mut sc512, mut sc24, mut acc24_1) =
        (Scratch512::new(), Scratch256::new(), AlignedTile([[0; NR]; MR]));
    // SAFETY: caller validated all slice extents and disjoint task ownership.
    unsafe {
        sweep_fused_512!(
            tc, ks,
            |g, G, c0, c1| flat => {
                let a: [*const i32; G] = std::array::from_fn(|gi| t.a.as_ptr().add((g + gi) * ks * MR));
                let ge: [GroupEpi; G] =
                    std::array::from_fn(|gi| GroupEpi::single::<HAS_RES, OUT_U8>(t, g + gi));
                macro_rules! on_z {
                    ($col:expr, $zv:literal, $len:expr) => {{
                        k_loop_bmode_512::<$zv, G>(t.b_mode, ks, a, tc.rows.as_ptr(), $col, &mut sc512.acc);
                        emit_contig_512_n::<SILU, HAS_RES, OUT_U8, $zv, false, G>(
                            &ge, [std::ptr::null(); G], &mut sc512, $col, $len,
                        );
                    }};
                }
                macro_rules! on_8 {
                    ($col:expr, $len:expr) => {{
                        k_loop_bmode_8::<G>(
                            t.b_mode, ks, a, tc.rows.as_ptr(), $col, (&mut sc24.acc, &mut acc24_1),
                        );
                        emit_contig_8_n::<SILU, HAS_RES, OUT_U8, G>(&ge, &mut sc24, &acc24_1, $col, $len);
                    }};
                }
                sweep_zmm_cols!(c0, c1, on_z, on_8);
            },
            |g, G| setup => {
                let a: [*const i32; G] = std::array::from_fn(|gi| t.a.as_ptr().add((g + gi) * ks * MR));
                let ge: [GroupEpi; G] =
                    std::array::from_fn(|gi| GroupEpi::single::<HAS_RES, OUT_U8>(t, g + gi));
            },
            |col, oy0, ox0| pair48 => {
                k_loop_rows_512::<3, G>(ks, a, tc.rows.as_ptr(), col, &mut sc512.acc);
                emit_contig_512_n::<SILU, HAS_RES, OUT_U8, 3, false, G>(
                    &ge, [std::ptr::null(); G], &mut sc512, oy0 * tc.ow + ox0, NR512,
                );
            },
            |cols| single24 => {
                for gi in 0..G {
                    kernel_avx512vnni_zmm(ks, a[gi], tc.rows.as_ptr(), col, &mut sc24.acc.0);
                    ge[gi].emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                        std::ptr::null(), &mut sc24, cols, (oy0, ox0), (tc.oh, tc.ow, tc.wq),
                    );
                }
            }
        );
    }
}

/// Execute one single-part fused task on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; task bounds and pointers are valid and disjoint.
pub(in super::super) unsafe fn run_single_part(t: &SinglePartTask<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_epi8!(t.c.silu, !t.c.res_img_ptr.is_null(), t.c.is_u8 => run_single_spec; (t)) };
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn run_multi_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(t: &MultiPartTask<'_>) {
    if should_pack_1x1_multi_512(t) {
        // SAFETY: ISA and buffer bounds forwarded from caller; `should_pack_1x1_multi_512(t)` holds.
        return unsafe { run_packed_1x1_multi_512_spec::<SILU, HAS_RES, OUT_U8>(t) };
    }
    let tc = &t.c;
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    let (mut sc512, mut sc24) = (Scratch512::new(), Scratch256::new());
    let (mut tiles, mut tile24) = (
        [AlignedTileF32_512([[0.0; NR512]; MR]), AlignedTileF32_512([[0.0; NR512]; MR])],
        AlignedTileF32([[0.0; NR]; MR]),
    );
    // SAFETY: caller validated all slice extents and disjoint task ownership.
    unsafe {
        macro_rules! run_multi_z {
            ($groups:ident, $ge:expr, $g:expr, $col:expr, $off:expr, $zv:literal, $len:expr) => {{
                if t.parts.is_empty() {
                    let zf = _mm512_setzero_ps();
                    for gi in 0..$groups {
                        for r in 0..MR {
                            for k in 0..$zv {
                                _mm512_store_ps(tiles[gi].0[r].as_mut_ptr().add(16 * k), zf);
                            }
                        }
                    }
                }
                for (pi, part) in t.parts.iter().enumerate() {
                    let a: [*const i32; $groups] =
                        std::array::from_fn(|gi| part.a.as_ptr().add(($g + gi) * part.ks * MR));
                    if t.pointwise_hw > 0 {
                        k_loop_1x1_parts_512::<$zv, $groups>(
                            &[(part.b_base, part.ks)],
                            t.pointwise_hw,
                            a,
                            $col,
                            &mut sc512.acc,
                        );
                    } else {
                        k_loop_rows_512::<$zv, $groups>(
                            part.ks,
                            a,
                            tc.rows.as_ptr().add(part.row_offset),
                            $col,
                            &mut sc512.acc,
                        );
                    }
                    for gi in 0..$groups {
                        accum_part_f32_512::<$zv>(&sc512.acc[gi], part, $g + gi, pi, &mut tiles[gi]);
                    }
                }
                let tptrs: [*const f32; $groups] =
                    std::array::from_fn(|gi| tiles[gi].0.as_ptr() as *const f32);
                emit_contig_512_n::<SILU, HAS_RES, OUT_U8, $zv, true, $groups>(
                    &$ge, tptrs, &mut sc512, $off, $len,
                );
            }};
        }
        sweep_fused_512!(
            tc, total_ks,
            |g, G, c0, c1| flat => {
                let ge: [GroupEpi; G] =
                    std::array::from_fn(|gi| GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + gi));
                macro_rules! multi_z { ($col:expr, $zv:literal, $len:expr) => { run_multi_z!(G, ge, g, $col, $col, $zv, $len) }; }
                macro_rules! multi_tail { ($col:expr, $len:expr) => { run_multi_z!(G, ge, g, $col, $col, 1, $len) }; }
                sweep_zmm_cols!(c0, c1, multi_z, multi_tail);
            },
            |g, G| setup => {
                let ge: [GroupEpi; G] =
                    std::array::from_fn(|gi| GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + gi));
            },
            |col, oy0, ox0| pair48 => {
                run_multi_z!(G, ge, g, col, oy0 * tc.ow + ox0, 3, NR512);
            },
            |cols| single24 => {
                for (gi, g_epi) in ge.iter().enumerate() {
                    if t.parts.is_empty() {
                        tile24.0 = [[0.0; NR]; MR];
                    }
                    for (pi, part) in t.parts.iter().enumerate() {
                        kernel_avx512vnni_zmm(
                            part.ks,
                            part.a.as_ptr().add((g + gi) * part.ks * MR),
                            tc.rows.as_ptr().add(part.row_offset),
                            col,
                            &mut sc24.acc.0,
                        );
                        accum_part_f32_256::<3>(&sc24.acc, part, g + gi, pi, &mut tile24);
                    }
                    g_epi.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, true>(
                        tile24.0.as_ptr() as *const f32,
                        &mut sc24,
                        cols,
                        (oy0, ox0),
                        (tc.oh, tc.ow, tc.wq),
                    );
                }
            }
        );
    }
}

/// Execute one decoupled multi-part fused task on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; task bounds and pointers are valid and disjoint.
pub(in super::super) unsafe fn run_multi_part(t: &MultiPartTask<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_epi8!(t.c.silu, !t.c.res_img_ptr.is_null(), t.c.is_u8 => run_multi_spec; (t)) };
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn stem_row_spec<const SILU: bool, const OUT_U8: bool>(s: &StemRowArgs<'_>) {
    let ks = s.row_ptrs.len();
    let (mut sc512, mut sc24, mut acc24_1) =
        (Scratch512::new(), Scratch256::new(), AlignedTile([[0; NR]; MR]));
    // SAFETY: caller validated all buffer bounds and disjoint row ownership; `strip_w = ow.next_multiple_of(24)`
    // guarantees `col + 16 <= strip_w` for `rem >= 9` and `col + 8 <= strip_w` for `rem <= 8` when `col % 16 == 0`.
    unsafe {
        for_og_groups!(0usize, s.og, |g, G| {
            let (a, ge) =
                (a_ptrs_n!(s.a, g, ks, G), std::array::from_fn(|gi| GroupEpi::stem::<OUT_U8>(s, g + gi)));
            macro_rules! stem_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    k_loop_rows_512::<$zv, G>(ks, a, s.row_ptrs.as_ptr(), $col, &mut sc512.acc);
                    emit_contig_512_n::<SILU, false, OUT_U8, $zv, false, G>(
                        &ge,
                        [std::ptr::null(); G],
                        &mut sc512,
                        $col,
                        $len,
                    );
                }};
            }
            macro_rules! stem_8 {
                ($col:expr, $len:expr) => {{
                    k_loop_bmode_8::<G>(
                        BMode::Rows,
                        ks,
                        a,
                        s.row_ptrs.as_ptr(),
                        $col,
                        (&mut sc24.acc, &mut acc24_1),
                    );
                    emit_contig_8_n::<SILU, false, OUT_U8, G>(&ge, &mut sc24, &acc24_1, $col, $len);
                }};
            }
            sweep_zmm_cols!(0, s.ow, stem_z, stem_8);
        });
    }
}

/// Execute one direct `u8` stem output row (`3×3 s2` RGB0 or `SPD12 + 1×1`) on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; buffer bounds and row ownership are valid.
pub(in super::super) unsafe fn run_stem_row(s: &StemRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_epi4!(s.silu, s.is_u8 => stem_row_spec; (s)) };
}
