//! 512-bit AVX-512 VNNI fused tile-block drivers (`8 × 48` 24-ZMM paired groups + `4 × 48` odd-group fallback)
//! for single-part convs, decoupled multi-part convs, and direct `u8` stem rows (delegating eligible `1×1`
//! pointwise tasks to L1-resident B-panel packing in `super::pack`).

use std::arch::x86_64::*;

use super::super::fused_epi::{
    AlignedTile, AlignedTileF32, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask, StemRowArgs,
    accum_part_f32_256, dispatch_epi4, dispatch_epi8, store_tile_4x3,
};
use super::super::kernel::{MR, NR};
use super::pack::{
    run_packed_1x1_512_spec, run_packed_1x1_multi_512_spec, should_pack_1x1_512, should_pack_1x1_multi_512,
};
use super::{
    AlignedTile512, AlignedTileF32_512, NR512, Scratch512, accum_part_f32_512, emit_contig_512,
    emit_contig_512_pair, emit_pair_8, k_loop_1x1_parts_8x3_512, k_loop_1x1_parts_512, k_loop_bmode_8,
    k_loop_bmode_8x1_256, k_loop_bmode_8x3_512, k_loop_bmode_512, k_loop_rows_8x3_512, k_loop_rows_512,
    kernel_avx512vnni_zmm, load_and_dp_8x3_512, load_and_dp_512, sweep_zmm_cols,
};

/// Shared flat + padded-`Rows` tile sweep for single-part and multi-part 512-bit AVX-512 VNNI drivers.
macro_rules! sweep_fused_512 {
    (
        $tc:expr, $ks_total:expr,
        |$g:ident, $c0:ident, $c1:ident| flat_pair => $flat_pair:block,
        |$go:ident, $c0o:ident, $c1o:ident| flat_one => $flat_one:block,
        |$gp:ident| setup_pair => { $($setup_pair:stmt;)* },
        |$colp:ident, $oy0p:ident, $ox0p:ident| pair48_2g => $pair48_2g:block,
        |$colsp:ident| single24_2g => $single24_2g:block,
        |$g2:ident| setup => { $($setup:stmt;)* },
        |$col:ident, $oy0:ident, $ox0:ident| pair48 => $pair48:block,
        |$cols:ident| single24 => $single24:block
    ) => {{
        if $tc.wq == $tc.ow {
            let (col_start, col_end) = ($tc.cb_start * NR, ($tc.cb_end * NR).min($tc.r_n));
            let col_tile = ((24 * 1024 / ($ks_total.max(1) * NR512 * 4)).clamp(1, 8)) * NR512;
            let mut $c0 = col_start;
            while $c0 < col_end {
                let $c1 = ($c0 + col_tile).min(col_end);
                let mut $g = $tc.ob_start;
                while $g + 2 <= $tc.ob_end {
                    $flat_pair
                    $g += 2;
                }
                if $g < $tc.ob_end {
                    let ($go, $c0o, $c1o) = ($g, $c0, $c1);
                    $flat_one
                }
                $c0 = $c1;
            }
            return;
        }
        let cb_tile = (24 * 1024 / ($ks_total.max(1) * NR * 4)).clamp(1, 16);
        let mut c0 = $tc.cb_start;
        while c0 < $tc.cb_end {
            let c1 = (c0 + cb_tile).min($tc.cb_end);
            let mut $gp = $tc.ob_start;
            while $gp + 2 <= $tc.ob_end {
                $($setup_pair)*
                let mut chunk = c0;
                while chunk < c1 {
                    let $colp = chunk * NR;
                    let ($oy0p, $ox0p) = ($colp / $tc.wq, $colp % $tc.wq);
                    if chunk + 1 < c1 && $colp + NR512 <= $tc.r_n && $oy0p < $tc.oh && $ox0p + NR512 <= $tc.ow {
                        $pair48_2g
                        chunk += 2;
                        continue;
                    }
                    let $colsp = NR.min($tc.r_n - $colp);
                    $single24_2g
                    chunk += 1;
                }
                $gp += 2;
            }
            if $gp < $tc.ob_end {
                let $g2 = $gp;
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
            }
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
            |g, c0, c1| flat_pair => {
                let (a0, a1) = (t.a.as_ptr().add(g * ks * MR), t.a.as_ptr().add((g + 1) * ks * MR));
                let (ge0, ge1) = (
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g),
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g + 1),
                );
                macro_rules! on_z2 {
                    ($col:expr, $zv:literal, $len:expr) => {{
                        k_loop_bmode_8x3_512::<$zv>(
                            t.b_mode, ks, (a0, a1), tc.rows.as_ptr(), $col, (&mut sc512.acc0, &mut sc512.acc1),
                        );
                        emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, $zv, false>(
                            (&ge0, &ge1), (std::ptr::null(), std::ptr::null()), &mut sc512, $col, $len,
                        );
                    }};
                }
                macro_rules! on_8_2 {
                    ($col:expr, $len:expr) => {{
                        k_loop_bmode_8x1_256(
                            t.b_mode, ks, (a0, a1), tc.rows.as_ptr(), $col, (&mut sc24.acc, &mut acc24_1),
                        );
                        emit_pair_8::<SILU, HAS_RES, OUT_U8>((&ge0, &ge1), &mut sc24, &acc24_1, $col, $len);
                    }};
                }
                sweep_zmm_cols!(c0, c1, on_z2, on_8_2);
            },
            |g, c0, c1| flat_one => {
                let (a_panel, ge) = (t.a.as_ptr().add(g * ks * MR), GroupEpi::single::<HAS_RES, OUT_U8>(t, g));
                macro_rules! on_z {
                    ($col:expr, $zv:literal, $len:expr) => {{
                        k_loop_bmode_512::<$zv>(t.b_mode, ks, a_panel, tc.rows.as_ptr(), $col, &mut sc512.acc0);
                        emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, false>(&ge, std::ptr::null(), &mut sc512, $col, $len);
                    }};
                }
                macro_rules! on_8 {
                    ($col:expr, $len:expr) => {{
                        k_loop_bmode_8(t.b_mode, ks, a_panel, tc.rows.as_ptr(), $col, &mut sc24.acc);
                        ge.emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(std::ptr::null(), &mut sc24, $col, $len);
                    }};
                }
                sweep_zmm_cols!(c0, c1, on_z, on_8);
            },
            |g| setup_pair => {
                let (a0, a1) = (t.a.as_ptr().add(g * ks * MR), t.a.as_ptr().add((g + 1) * ks * MR));
                let (ge0, ge1) = (
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g),
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g + 1),
                );
            },
            |col, oy0, ox0| pair48_2g => {
                k_loop_rows_8x3_512::<3>(ks, (a0, a1), tc.rows.as_ptr(), col, (&mut sc512.acc0, &mut sc512.acc1));
                emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, 3, false>(
                    (&ge0, &ge1), (std::ptr::null(), std::ptr::null()), &mut sc512, oy0 * tc.ow + ox0, NR512,
                );
            },
            |cols| single24_2g => {
                kernel_avx512vnni_zmm(ks, a0, tc.rows.as_ptr(), col, &mut sc24.acc.0);
                ge0.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                    std::ptr::null(), &mut sc24, cols, (oy0, ox0), (tc.oh, tc.ow, tc.wq),
                );
                kernel_avx512vnni_zmm(ks, a1, tc.rows.as_ptr(), col, &mut sc24.acc.0);
                ge1.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                    std::ptr::null(), &mut sc24, cols, (oy0, ox0), (tc.oh, tc.ow, tc.wq),
                );
            },
            |g| setup => {
                let a_panel = t.a.as_ptr().add(g * ks * MR);
                let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
            },
            |col, oy0, ox0| pair48 => {
                k_loop_rows_512::<3>(ks, a_panel, tc.rows.as_ptr(), col, &mut sc512.acc0);
                emit_contig_512::<SILU, HAS_RES, OUT_U8, 3, false>(&ge, std::ptr::null(), &mut sc512, oy0 * tc.ow + ox0, NR512);
            },
            |cols| single24 => {
                kernel_avx512vnni_zmm(ks, a_panel, tc.rows.as_ptr(), col, &mut sc24.acc.0);
                ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                    std::ptr::null(), &mut sc24, cols, (oy0, ox0), (tc.oh, tc.ow, tc.wq),
                );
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
    let (mut tile0, mut tile1, mut tile24) = (
        AlignedTileF32_512([[0.0; NR512]; MR]),
        AlignedTileF32_512([[0.0; NR512]; MR]),
        AlignedTileF32([[0.0; NR]; MR]),
    );
    // SAFETY: caller validated all slice extents and disjoint task ownership.
    unsafe {
        macro_rules! run_multi_z_pair {
            ($ge0:expr, $ge1:expr, $g:expr, $col:expr, $off:expr, $zv:literal, $len:expr) => {{
                if t.parts.is_empty() {
                    let zf = _mm512_setzero_ps();
                    for r in 0..MR {
                        for k in 0..$zv {
                            _mm512_store_ps(tile0.0[r].as_mut_ptr().add(16 * k), zf);
                            _mm512_store_ps(tile1.0[r].as_mut_ptr().add(16 * k), zf);
                        }
                    }
                }
                for (pi, part) in t.parts.iter().enumerate() {
                    let a0 = part.a.as_ptr().add($g * part.ks * MR);
                    let a1 = part.a.as_ptr().add(($g + 1) * part.ks * MR);
                    if t.pointwise_hw > 0 {
                        k_loop_1x1_parts_8x3_512::<$zv>(
                            &[(part.b_base, part.ks)],
                            t.pointwise_hw,
                            (a0, a1),
                            $col,
                            (&mut sc512.acc0, &mut sc512.acc1),
                        );
                    } else {
                        k_loop_rows_8x3_512::<$zv>(
                            part.ks,
                            (a0, a1),
                            tc.rows.as_ptr().add(part.row_offset),
                            $col,
                            (&mut sc512.acc0, &mut sc512.acc1),
                        );
                    }
                    accum_part_f32_512::<$zv>(&sc512.acc0, part, $g, pi, &mut tile0);
                    accum_part_f32_512::<$zv>(&sc512.acc1, part, $g + 1, pi, &mut tile1);
                }
                emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, $zv, true>(
                    (&$ge0, &$ge1),
                    (tile0.0.as_ptr() as *const f32, tile1.0.as_ptr() as *const f32),
                    &mut sc512,
                    $off,
                    $len,
                );
            }};
        }
        macro_rules! run_multi_z {
            ($ge:expr, $g:expr, $col:expr, $off:expr, $zv:literal, $len:expr) => {{
                if t.parts.is_empty() {
                    let zf = _mm512_setzero_ps();
                    for r in 0..MR {
                        for k in 0..$zv {
                            _mm512_store_ps(tile0.0[r].as_mut_ptr().add(16 * k), zf);
                        }
                    }
                }
                for (pi, part) in t.parts.iter().enumerate() {
                    let a_p = part.a.as_ptr().add($g * part.ks * MR);
                    if t.pointwise_hw > 0 {
                        k_loop_1x1_parts_512::<$zv>(
                            &[(part.b_base, part.ks)],
                            t.pointwise_hw,
                            a_p,
                            $col,
                            &mut sc512.acc0,
                        );
                    } else {
                        k_loop_rows_512::<$zv>(
                            part.ks,
                            a_p,
                            tc.rows.as_ptr().add(part.row_offset),
                            $col,
                            &mut sc512.acc0,
                        );
                    }
                    accum_part_f32_512::<$zv>(&sc512.acc0, part, $g, pi, &mut tile0);
                }
                emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, true>(
                    &$ge,
                    tile0.0.as_ptr() as *const f32,
                    &mut sc512,
                    $off,
                    $len,
                );
            }};
        }
        macro_rules! run_multi_single24 {
            ($ge:expr, $g:expr, $col:expr, $cols:expr, $oy0:expr, $ox0:expr) => {{
                if t.parts.is_empty() {
                    tile24.0 = [[0.0; NR]; MR];
                }
                for (pi, part) in t.parts.iter().enumerate() {
                    kernel_avx512vnni_zmm(
                        part.ks,
                        part.a.as_ptr().add($g * part.ks * MR),
                        tc.rows.as_ptr().add(part.row_offset),
                        $col,
                        &mut sc24.acc.0,
                    );
                    accum_part_f32_256::<3>(&sc24.acc, part, $g, pi, &mut tile24);
                }
                $ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, true>(
                    tile24.0.as_ptr() as *const f32,
                    &mut sc24,
                    $cols,
                    ($oy0, $ox0),
                    (tc.oh, tc.ow, tc.wq),
                );
            }};
        }
        sweep_fused_512!(
            tc, total_ks,
            |g, c0, c1| flat_pair => {
                let (ge0, ge1) = (
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g),
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + 1),
                );
                macro_rules! multi_z2 { ($col:expr, $zv:literal, $len:expr) => { run_multi_z_pair!(ge0, ge1, g, $col, $col, $zv, $len) }; }
                macro_rules! multi_t2 { ($col:expr, $len:expr) => { run_multi_z_pair!(ge0, ge1, g, $col, $col, 1, $len) }; }
                sweep_zmm_cols!(c0, c1, multi_z2, multi_t2);
            },
            |g, c0, c1| flat_one => {
                let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                macro_rules! multi_z { ($col:expr, $zv:literal, $len:expr) => { run_multi_z!(ge, g, $col, $col, $zv, $len) }; }
                macro_rules! multi_tail { ($col:expr, $len:expr) => { run_multi_z!(ge, g, $col, $col, 1, $len) }; }
                sweep_zmm_cols!(c0, c1, multi_z, multi_tail);
            },
            |g| setup_pair => {
                let (ge0, ge1) = (
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g),
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + 1),
                );
            },
            |col, oy0, ox0| pair48_2g => {
                run_multi_z_pair!(ge0, ge1, g, col, oy0 * tc.ow + ox0, 3, NR512);
            },
            |cols| single24_2g => {
                run_multi_single24!(ge0, g, col, cols, oy0, ox0);
                run_multi_single24!(ge1, g + 1, col, cols, oy0, ox0);
            },
            |g| setup => {
                let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
            },
            |col, oy0, ox0| pair48 => {
                run_multi_z!(ge, g, col, oy0 * tc.ow + ox0, 3, NR512);
            },
            |cols| single24 => {
                run_multi_single24!(ge, g, col, cols, oy0, ox0);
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
#[inline]
unsafe fn k_loop_stem_512<const ZVECS: usize>(
    a: *const i32,
    row_ptrs: &[*const u32],
    col: usize,
    acc: &mut AlignedTile512,
) {
    let z = _mm512_setzero_si512();
    let mut c = [[z; 3]; 4];
    // SAFETY: caller guarantees `row_ptrs.len() * MR` weights and `col + ZVECS * 16 <= strip_w` per tap strip.
    unsafe {
        for (idx, &rp) in row_ptrs.iter().enumerate() {
            load_and_dp_512!(_mm512_loadu_si512, ZVECS, z, rp.add(col), a.add(idx * MR), c);
        }
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc.0.as_mut_ptr(), c);
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_stem_8x3_512<const ZVECS: usize>(
    (a0, a1): (*const i32, *const i32),
    row_ptrs: &[*const u32],
    col: usize,
    (acc0, acc1): (&mut AlignedTile512, &mut AlignedTile512),
) {
    let z = _mm512_setzero_si512();
    let (mut c0, mut c1) = ([[z; 3]; 4], [[z; 3]; 4]);
    // SAFETY: caller guarantees `row_ptrs.len() * MR` weights in both `a0` and `a1`, and `col + ZVECS * 16 <= strip_w`.
    unsafe {
        for (idx, &rp) in row_ptrs.iter().enumerate() {
            load_and_dp_8x3_512!(
                _mm512_loadu_si512,
                ZVECS,
                z,
                rp.add(col),
                a0.add(idx * MR),
                a1.add(idx * MR),
                c0,
                c1
            );
        }
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc0.0.as_mut_ptr(), c0);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc1.0.as_mut_ptr(), c1);
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn stem_row_spec<const SILU: bool, const OUT_U8: bool>(s: &StemRowArgs<'_>) {
    let ks = s.row_ptrs.len();
    let (mut sc512, mut sc24, mut acc24_1) =
        (Scratch512::new(), Scratch256::new(), AlignedTile([[0; NR]; MR]));
    // SAFETY: caller validated all buffer bounds and disjoint row ownership; `strip_w = ow.next_multiple_of(24)`
    // guarantees `col + 16 <= strip_w` for `rem >= 9` and `col + 8 <= strip_w` for `rem <= 8` when `col % 16 == 0`.
    unsafe {
        let mut g = 0usize;
        while g + 2 <= s.og {
            let (p0, p1) = (s.a.as_ptr().add(g * ks * MR), s.a.as_ptr().add((g + 1) * ks * MR));
            let (ge0, ge1) = (GroupEpi::stem::<OUT_U8>(s, g), GroupEpi::stem::<OUT_U8>(s, g + 1));
            macro_rules! stem_z2 {
                ($col:expr, $zv:literal, $len:expr) => {{
                    k_loop_stem_8x3_512::<$zv>(
                        (p0, p1),
                        s.row_ptrs,
                        $col,
                        (&mut sc512.acc0, &mut sc512.acc1),
                    );
                    emit_contig_512_pair::<SILU, false, OUT_U8, $zv, false>(
                        (&ge0, &ge1),
                        (std::ptr::null(), std::ptr::null()),
                        &mut sc512,
                        $col,
                        $len,
                    );
                }};
            }
            macro_rules! stem_8_2 {
                ($col:expr, $len:expr) => {{
                    k_loop_bmode_8x1_256(
                        BMode::Rows,
                        ks,
                        (p0, p1),
                        s.row_ptrs.as_ptr(),
                        $col,
                        (&mut sc24.acc, &mut acc24_1),
                    );
                    emit_pair_8::<SILU, false, OUT_U8>((&ge0, &ge1), &mut sc24, &acc24_1, $col, $len);
                }};
            }
            sweep_zmm_cols!(0, s.ow, stem_z2, stem_8_2);
            g += 2;
        }
        if g < s.og {
            let (panel, ge) = (s.a.as_ptr().add(g * ks * MR), GroupEpi::stem::<OUT_U8>(s, g));
            macro_rules! stem_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    k_loop_stem_512::<$zv>(panel, s.row_ptrs, $col, &mut sc512.acc0);
                    emit_contig_512::<SILU, false, OUT_U8, $zv, false>(
                        &ge,
                        std::ptr::null(),
                        &mut sc512,
                        $col,
                        $len,
                    );
                }};
            }
            macro_rules! stem_8 {
                ($col:expr, $len:expr) => {{
                    k_loop_bmode_8(BMode::Rows, ks, panel, s.row_ptrs.as_ptr(), $col, &mut sc24.acc);
                    ge.emit_contig::<SILU, false, OUT_U8, 1, false>(std::ptr::null(), &mut sc24, $col, $len);
                }};
            }
            sweep_zmm_cols!(0, s.ow, stem_z, stem_8);
        }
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
