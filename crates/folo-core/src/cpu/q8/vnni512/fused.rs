//! 512-bit AVX-512 VNNI fused tile-block drivers for single-part convs, decoupled multi-part convs, and the
//! direct `u8` RGB0 stem.

use std::arch::x86_64::*;

use super::super::fused_epi::{
    AlignedTileF32, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask, StemRowArgs,
    accum_part_f32_256, dispatch_epi4, dispatch_epi8, store_tile_4x3,
};
use super::super::kernel::{MR, NR};
use super::{
    AlignedTile512, AlignedTileF32_512, NR512, Scratch512, accum_part_f32_512, emit_contig_512,
    k_loop_1x1_parts_512, k_loop_bmode_8, k_loop_bmode_512, k_loop_rows_512, kernel_avx512vnni_zmm,
    load_and_dp_512, sweep_zmm_cols,
};

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn run_single_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(t: &SinglePartTask<'_>) {
    let (tc, ks) = (&t.c, t.ks);
    let (mut sc512, mut sc24) = (Scratch512::new(), Scratch256::new());
    // SAFETY: caller validated all slice extents and disjoint task ownership.
    unsafe {
        if tc.wq == tc.ow {
            let (col_start, col_end) = (tc.cb_start * NR, (tc.cb_end * NR).min(tc.r_n));
            let col_tile = ((24 * 1024 / (ks.max(1) * NR512 * 4)).clamp(1, 8)) * NR512;
            let mut c0 = col_start;
            while c0 < col_end {
                let c1 = (c0 + col_tile).min(col_end);
                for g in tc.ob_start..tc.ob_end {
                    let a_panel = t.a.as_ptr().add(g * ks * MR);
                    let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
                    macro_rules! on_z {
                        ($col:expr, $zv:literal, $len:expr) => {{
                            k_loop_bmode_512::<$zv>(
                                t.b_mode,
                                ks,
                                a_panel,
                                tc.rows.as_ptr(),
                                $col,
                                &mut sc512.acc,
                            );
                            emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, false>(
                                &ge,
                                std::ptr::null(),
                                &mut sc512,
                                $col,
                                $len,
                            );
                        }};
                    }
                    macro_rules! on_8 {
                        ($col:expr, $len:expr) => {{
                            k_loop_bmode_8(t.b_mode, ks, a_panel, tc.rows.as_ptr(), $col, &mut sc24.acc);
                            ge.emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(
                                std::ptr::null(),
                                &mut sc24,
                                $col,
                                $len,
                            );
                        }};
                    }
                    sweep_zmm_cols!(c0, c1, on_z, on_8);
                }
                c0 = c1;
            }
            return;
        }
        // General padded-width `Rows` mode (`tc.wq != tc.ow`): pair contiguous 48-col tiles into ZMMs and use
        // the hybrid 1×ZMM + 1×YMM 24-col kernel on cross-row/tail chunks.
        let cb_tile = (24 * 1024 / (ks.max(1) * NR * 4)).clamp(1, 16);
        let mut c0 = tc.cb_start;
        while c0 < tc.cb_end {
            let c1 = (c0 + cb_tile).min(tc.cb_end);
            for g in tc.ob_start..tc.ob_end {
                let a_panel = t.a.as_ptr().add(g * ks * MR);
                let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
                let mut chunk = c0;
                while chunk < c1 {
                    let col = chunk * NR;
                    let (oy0, ox0) = (col / tc.wq, col % tc.wq);
                    if chunk + 1 < c1 && col + NR512 <= tc.r_n && oy0 < tc.oh && ox0 + NR512 <= tc.ow {
                        k_loop_rows_512::<3>(ks, a_panel, tc.rows.as_ptr(), col, &mut sc512.acc);
                        emit_contig_512::<SILU, HAS_RES, OUT_U8, 3, false>(
                            &ge,
                            std::ptr::null(),
                            &mut sc512,
                            oy0 * tc.ow + ox0,
                            NR512,
                        );
                        chunk += 2;
                        continue;
                    }
                    let cols = NR.min(tc.r_n - col);
                    kernel_avx512vnni_zmm(ks, a_panel, tc.rows.as_ptr(), col, &mut sc24.acc.0);
                    ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                        std::ptr::null(),
                        &mut sc24,
                        cols,
                        (oy0, ox0),
                        (tc.oh, tc.ow, tc.wq),
                    );
                    chunk += 1;
                }
            }
            c0 = c1;
        }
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
    let tc = &t.c;
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    let (mut sc512, mut sc24) = (Scratch512::new(), Scratch256::new());
    let mut tile512 = AlignedTileF32_512([[0.0; NR512]; MR]);
    let mut tile24 = AlignedTileF32([[0.0; NR]; MR]);
    // SAFETY: caller validated all slice extents and disjoint task ownership.
    unsafe {
        macro_rules! run_multi_z {
            ($ge:expr, $g:expr, $col:expr, $off:expr, $zv:literal, $len:expr) => {{
                if t.parts.is_empty() {
                    let zf = _mm512_setzero_ps();
                    for r in 0..MR {
                        for k in 0..$zv {
                            _mm512_store_ps(tile512.0[r].as_mut_ptr().add(16 * k), zf);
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
                            &mut sc512.acc,
                        );
                    } else {
                        k_loop_rows_512::<$zv>(
                            part.ks,
                            a_p,
                            tc.rows.as_ptr().add(part.row_offset),
                            $col,
                            &mut sc512.acc,
                        );
                    }
                    accum_part_f32_512::<$zv>(&sc512.acc, part, $g, pi, &mut tile512);
                }
                emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, true>(
                    &$ge,
                    tile512.0.as_ptr() as *const f32,
                    &mut sc512,
                    $off,
                    $len,
                );
            }};
        }
        if tc.wq == tc.ow {
            let (col_start, col_end) = (tc.cb_start * NR, (tc.cb_end * NR).min(tc.r_n));
            let col_tile = ((24 * 1024 / (total_ks.max(1) * NR512 * 4)).clamp(1, 8)) * NR512;
            let mut c0 = col_start;
            while c0 < col_end {
                let c1 = (c0 + col_tile).min(col_end);
                for g in tc.ob_start..tc.ob_end {
                    let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                    macro_rules! multi_z {
                        ($col:expr, $zv:literal, $len:expr) => {
                            run_multi_z!(ge, g, $col, $col, $zv, $len)
                        };
                    }
                    macro_rules! multi_tail {
                        ($col:expr, $len:expr) => {
                            run_multi_z!(ge, g, $col, $col, 1, $len)
                        };
                    }
                    sweep_zmm_cols!(c0, c1, multi_z, multi_tail);
                }
                c0 = c1;
            }
            return;
        }
        // General padded-width `Rows` mode (`tc.wq != tc.ow`).
        let cb_tile = (24 * 1024 / (total_ks.max(1) * NR * 4)).clamp(1, 16);
        let mut c0 = tc.cb_start;
        while c0 < tc.cb_end {
            let c1 = (c0 + cb_tile).min(tc.cb_end);
            for g in tc.ob_start..tc.ob_end {
                let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                let mut chunk = c0;
                while chunk < c1 {
                    let col = chunk * NR;
                    let (oy0, ox0) = (col / tc.wq, col % tc.wq);
                    if chunk + 1 < c1 && col + NR512 <= tc.r_n && oy0 < tc.oh && ox0 + NR512 <= tc.ow {
                        run_multi_z!(ge, g, col, oy0 * tc.ow + ox0, 3, NR512);
                        chunk += 2;
                        continue;
                    }
                    let cols = NR.min(tc.r_n - col);
                    if t.parts.is_empty() {
                        tile24.0 = [[0.0; NR]; MR];
                    }
                    for (pi, part) in t.parts.iter().enumerate() {
                        kernel_avx512vnni_zmm(
                            part.ks,
                            part.a.as_ptr().add(g * part.ks * MR),
                            tc.rows.as_ptr().add(part.row_offset),
                            col,
                            &mut sc24.acc.0,
                        );
                        accum_part_f32_256::<3>(&sc24.acc, part, g, pi, &mut tile24);
                    }
                    ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, true>(
                        tile24.0.as_ptr() as *const f32,
                        &mut sc24,
                        cols,
                        (oy0, ox0),
                        (tc.oh, tc.ow, tc.wq),
                    );
                    chunk += 1;
                }
            }
            c0 = c1;
        }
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
unsafe fn k_loop_stem9_512<const ZVECS: usize>(
    a: *const i32,
    row_ptrs: &[*const u32; 9],
    col: usize,
    acc: &mut AlignedTile512,
) {
    let z = _mm512_setzero_si512();
    let mut c = [[z; 3]; 4];
    // SAFETY: caller guarantees `9 * MR` weights and `col + ZVECS * 16 <= strip_w` per tap strip.
    unsafe {
        for (idx, &rp) in row_ptrs.iter().enumerate() {
            load_and_dp_512!(ZVECS, z, rp.add(col), a.add(idx * MR), c);
        }
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc.0.as_mut_ptr(), c);
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn stem_row_spec<const SILU: bool, const OUT_U8: bool>(s: &StemRowArgs<'_>) {
    let (mut sc512, mut sc24) = (Scratch512::new(), Scratch256::new());
    // SAFETY: caller validated all buffer bounds and disjoint row ownership; `strip_w = ow.next_multiple_of(24)`
    // guarantees `col + 16 <= strip_w` for `rem >= 9` and `col + 8 <= strip_w` for `rem <= 8` when `col % 16 == 0`.
    unsafe {
        for g in 0..s.og {
            let panel = s.a.as_ptr().add(g * 9 * MR);
            let ge = GroupEpi::stem::<OUT_U8>(s, g);
            macro_rules! stem_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    k_loop_stem9_512::<$zv>(panel, s.row_ptrs, $col, &mut sc512.acc);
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
                    k_loop_bmode_8(BMode::Rows, 9, panel, s.row_ptrs.as_ptr(), $col, &mut sc24.acc);
                    ge.emit_contig::<SILU, false, OUT_U8, 1, false>(std::ptr::null(), &mut sc24, $col, $len);
                }};
            }
            sweep_zmm_cols!(0, s.ow, stem_z, stem_8);
        }
    }
}

/// Execute one `k=3, s=2, p=1` direct `u8` stem output row on 512-bit AVX-512 VNNI.
///
/// # Safety
/// CPU supports `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`; buffer bounds and row ownership are valid.
pub(in super::super) unsafe fn run_stem_row(s: &StemRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_epi4!(s.silu, s.is_u8 => stem_row_spec; (s)) };
}
