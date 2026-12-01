//! Fused x86-64 tile-block drivers for int8 convolutions (`q8::conv` / `q8::conv_per_channel`) and the direct
//! `u8` RGB0 stem (`q8::stem_u8`).
//!
//! Running the entire `(c_tile, g, chunk)` task loop inside a single `#[target_feature]` function eliminates
//! per-tile `vzeroupper` transitions, Windows x64 ABI `xmm6..xmm15` save/restore overhead, indirect calls,
//! per-tile 8-way epilogue dispatch, `r.rows` pointer-table loads on single-part 1×1 convs,
//! and 24-iteration `pix` scatter loops on non-contiguous `3×3` chunks.
//!
//! Each K-loop stores its finished `i32` accumulators into a 32-byte aligned L1 buffer ([`AlignedTile`])
//! with zero YMM live-ins across the K-loop, preventing LLVM from spilling `vpdpbusd` accumulators on long-K
//! `3×3` convs. Arithmetic order is bit-for-bit identical to [`super::kernel::kernel_scalar`] +
//! [`super::kernel::Epi::apply`].

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

pub(super) use super::fused_epi::{
    AlignedTile, AlignedTileF32, BMode, FusedIsa, GroupEpi, MAX_INLINE_1X1_PARTS, MultiPartTask, PartSlice,
    Scratch256, SinglePartTask, StemRowArgs, TaskCommon, accum_part_f32_256, active_isa, dispatch_epi4,
    dispatch_epi8, dispatch_vecs, load_and_dp_256, store_tile_4x3,
};
use super::fused_pack::{avx2_pack, avx512vnni_pack, should_pack_1x1, should_pack_1x1_multi, vnni_pack};
use super::kernel::{MR, NR};

/// Generates one ISA-specific 256-bit fused suite (K-loop helpers + single-part + multi-part + stem row).
macro_rules! define_fused_isa {
    (
        mod $mod_name:ident,
        pack_mod = $pack_mod:ident,
        feature = $feat:literal,
        dp_mode = $dp_mode:ident,
        unroll4 = $unroll4:literal
    ) => {
        mod $mod_name {
            use super::*;
            const UNROLL4: bool = $unroll4;

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_rows<const VECS: usize>(
                ks: usize,
                a: *const i32,
                rows: *const *const u32,
                col: usize,
                acc: &mut AlignedTile,
            ) {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                macro_rules! step_row {
                    ($p:expr) => {
                        load_and_dp_256!(
                            $dp_mode, _mm256_loadu_si256, VECS, z, (*rows.add($p)).add(col), a.add(($p) * MR), c
                        );
                    };
                }
                // SAFETY: caller guarantees `ks * MR` weights and `col + VECS * 8` words per row.
                unsafe {
                    let mut p = 0;
                    if UNROLL4 {
                        while p + 4 <= ks {
                            step_row!(p);
                            step_row!(p + 1);
                            step_row!(p + 2);
                            step_row!(p + 3);
                            p += 4;
                        }
                    }
                    while p < ks {
                        step_row!(p);
                        p += 1;
                    }
                    store_tile_4x3!(_mm256_store_si256, __m256i, VECS, acc.0.as_mut_ptr(), c);
                }
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_1x1_parts<const VECS: usize>(
                parts: &[(*const u32, usize)],
                hw: usize,
                a: *const i32,
                col: usize,
                acc: &mut AlignedTile,
            ) {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                // SAFETY: caller guarantees each part `(base, g_cnt)` has `g_cnt` planes of stride `hw` with
                // `col + VECS * 8` readable words, and `a` holds `sum(g_cnt) * MR` words. Guarding with
                // `g_cnt == 0` avoids forming an out-of-bounds pointer on a 0-channel view backed only by `SLACK`.
                unsafe {
                    let (hw2, hw3, hw4) = (hw.wrapping_mul(2), hw.wrapping_mul(3), hw.wrapping_mul(4));
                    let mut ap = a;
                    for &(base, g_cnt) in parts {
                        if g_cnt == 0 {
                            continue;
                        }
                        let (mut bp, mut p) = (base.add(col), 0);
                        if UNROLL4 {
                            while p + 4 <= g_cnt {
                                load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, bp, ap, c);
                                load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, bp.add(hw), ap.add(MR), c);
                                load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, bp.add(hw2), ap.add(2 * MR), c);
                                load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, bp.add(hw3), ap.add(3 * MR), c);
                                bp = bp.wrapping_add(hw4);
                                ap = ap.wrapping_add(4 * MR);
                                p += 4;
                            }
                        }
                        while p < g_cnt {
                            load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, bp, ap, c);
                            bp = bp.wrapping_add(hw);
                            ap = ap.wrapping_add(MR);
                            p += 1;
                        }
                    }
                    store_tile_4x3!(_mm256_store_si256, __m256i, VECS, acc.0.as_mut_ptr(), c);
                }
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_bmode<const VECS: usize>(
                b_mode: BMode<'_>,
                ks: usize,
                a: *const i32,
                rows: *const *const u32,
                col: usize,
                acc: &mut AlignedTile,
            ) {
                // SAFETY: forwarded from caller.
                unsafe {
                    match b_mode {
                        BMode::Pointwise1x1 { base, hw } => {
                            k_loop_1x1_parts::<VECS>(&[(base, ks)], hw, a, col, acc)
                        }
                        BMode::Pointwise1x1Parts { parts, hw } => {
                            k_loop_1x1_parts::<VECS>(parts, hw, a, col, acc)
                        }
                        BMode::Rows => k_loop_rows::<VECS>(ks, a, rows, col, acc),
                    }
                }
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_stem9<const VECS: usize>(
                a: *const i32,
                row_ptrs: &[*const u32; 9],
                col: usize,
                acc: &mut AlignedTile,
            ) {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                // SAFETY: caller guarantees `9 * MR` weights and `col + VECS * 8` readable words per tap strip.
                unsafe {
                    for (idx, &rp) in row_ptrs.iter().enumerate() {
                        load_and_dp_256!($dp_mode, _mm256_loadu_si256, VECS, z, rp.add(col), a.add(idx * MR), c);
                    }
                    store_tile_4x3!(_mm256_store_si256, __m256i, VECS, acc.0.as_mut_ptr(), c);
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn run_single_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
                t: &SinglePartTask<'_>,
            ) {
                if should_pack_1x1(t) {
                    // SAFETY: ISA and buffer bounds forwarded from caller; `should_pack_1x1(t)` holds.
                    return unsafe { $pack_mod::run_packed_1x1_spec::<SILU, HAS_RES, OUT_U8>(t) };
                }
                let (tc, ks) = (&t.c, t.ks);
                // L1-resident chunk tile: keeps `cb_tile * ks * NR * 4 <= 24 KiB` so B stays hot in L1 across `g`.
                let cb_tile = (24 * 1024 / (ks.max(1) * NR * 4)).clamp(1, 16);
                let mut sc = Scratch256::new();
                let full_end = (tc.r_n / NR).min(tc.cb_end);
                let flat = tc.wq == tc.ow;
                let mut c0 = tc.cb_start;
                // SAFETY: caller validated all slice extents and disjoint task ownership.
                unsafe {
                    while c0 < tc.cb_end {
                        let c1 = (c0 + cb_tile).min(tc.cb_end);
                        let c1_full = c1.min(full_end);
                        for g in tc.ob_start..tc.ob_end {
                            let a_panel = t.a.as_ptr().add(g * ks * MR);
                            let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
                            if flat {
                                macro_rules! run_full {
                                    ($k_call:expr) => {
                                        for chunk in c0..c1_full {
                                            let col = chunk * NR;
                                            $k_call(col, &mut sc.acc);
                                            ge.emit_contig::<SILU, HAS_RES, OUT_U8, 3, false>(std::ptr::null(), &mut sc, col, NR);
                                        }
                                    };
                                }
                                match t.b_mode {
                                    BMode::Pointwise1x1 { base, hw } => {
                                        run_full!(|col, acc| k_loop_1x1_parts::<3>(&[(base, ks)], hw, a_panel, col, acc));
                                    }
                                    BMode::Pointwise1x1Parts { parts, hw } => {
                                        run_full!(|col, acc| k_loop_1x1_parts::<3>(parts, hw, a_panel, col, acc));
                                    }
                                    BMode::Rows => {
                                        run_full!(|col, acc| k_loop_rows::<3>(ks, a_panel, tc.rows.as_ptr(), col, acc));
                                    }
                                }
                                for chunk in c1_full..c1 {
                                    let col = chunk * NR;
                                    let cols = NR.min(tc.r_n - col);
                                    macro_rules! tail {
                                        ($v:literal) => {{
                                            k_loop_bmode::<$v>(t.b_mode, ks, a_panel, tc.rows.as_ptr(), col, &mut sc.acc);
                                            ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, false>(std::ptr::null(), &mut sc, col, cols);
                                        }};
                                    }
                                    dispatch_vecs!(cols, tail);
                                }
                            } else {
                                for chunk in c0..c1 {
                                    let col = chunk * NR;
                                    let cols = NR.min(tc.r_n - col);
                                    k_loop_bmode::<3>(t.b_mode, ks, a_panel, tc.rows.as_ptr(), col, &mut sc.acc);
                                    ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, 3, false>(
                                        std::ptr::null(), &mut sc, cols, (col / tc.wq, col % tc.wq), (tc.oh, tc.ow, tc.wq),
                                    );
                                }
                            }
                        }
                        c0 = c1;
                    }
                }
            }

            pub(super) unsafe fn run_single(t: &SinglePartTask<'_>) {
                // SAFETY: ISA checked by caller.
                unsafe { dispatch_epi8!(t.c.silu, !t.c.res_img_ptr.is_null(), t.c.is_u8 => run_single_spec; (t)) };
            }

            #[target_feature(enable = $feat)]
            unsafe fn run_multi_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
                t: &MultiPartTask<'_>,
            ) {
                if should_pack_1x1_multi(t) {
                    // SAFETY: ISA and buffer bounds forwarded from caller; `should_pack_1x1_multi(t)` holds.
                    return unsafe { $pack_mod::run_packed_1x1_multi_spec::<SILU, HAS_RES, OUT_U8>(t) };
                }
                let tc = &t.c;
                let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
                let cb_tile = (24 * 1024 / (total_ks.max(1) * NR * 4)).clamp(1, 16);
                let mut sc = Scratch256::new();
                let mut tile_f32 = AlignedTileF32([[0.0; NR]; MR]);
                let flat = tc.wq == tc.ow;
                let mut c0 = tc.cb_start;
                // SAFETY: caller validated all slice extents and disjoint task ownership.
                unsafe {
                    while c0 < tc.cb_end {
                        let c1 = (c0 + cb_tile).min(tc.cb_end);
                        for g in tc.ob_start..tc.ob_end {
                            let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                            for chunk in c0..c1 {
                                let col = chunk * NR;
                                let cols = NR.min(tc.r_n - col);
                                macro_rules! multi_vecs {
                                    ($v:literal) => {{
                                        if t.parts.is_empty() {
                                            let zf = _mm256_setzero_ps();
                                            for r in 0..MR {
                                                for k in 0..$v {
                                                    _mm256_store_ps(tile_f32.0[r].as_mut_ptr().add(8 * k), zf);
                                                }
                                            }
                                        }
                                        for (pi, part) in t.parts.iter().enumerate() {
                                            let a_p = part.a.as_ptr().add(g * part.ks * MR);
                                            if t.pointwise_hw > 0 {
                                                k_loop_1x1_parts::<$v>(&[(part.b_base, part.ks)], t.pointwise_hw, a_p, col, &mut sc.acc);
                                            } else {
                                                k_loop_rows::<$v>(part.ks, a_p, tc.rows.as_ptr().add(part.row_offset), col, &mut sc.acc);
                                            }
                                            accum_part_f32_256::<$v>(&sc.acc, part, g, pi, &mut tile_f32);
                                        }
                                        let tp = tile_f32.0.as_ptr() as *const f32;
                                        if flat {
                                            ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, true>(tp, &mut sc, col, cols);
                                        } else {
                                            ge.emit_noncontig::<SILU, HAS_RES, OUT_U8, $v, true>(
                                                tp, &mut sc, cols, (col / tc.wq, col % tc.wq), (tc.oh, tc.ow, tc.wq),
                                            );
                                        }
                                    }};
                                }
                                dispatch_vecs!(cols, multi_vecs);
                            }
                        }
                        c0 = c1;
                    }
                }
            }

            pub(super) unsafe fn run_multi(t: &MultiPartTask<'_>) {
                // SAFETY: ISA checked by caller.
                unsafe { dispatch_epi8!(t.c.silu, !t.c.res_img_ptr.is_null(), t.c.is_u8 => run_multi_spec; (t)) };
            }

            #[target_feature(enable = $feat)]
            unsafe fn stem_row_spec<const SILU: bool, const OUT_U8: bool>(s: &StemRowArgs<'_>) {
                let (full_chunks, tail) = (s.ow / NR, s.ow % NR);
                let mut sc = Scratch256::new();
                // SAFETY: caller validated all buffer bounds and disjoint row ownership.
                unsafe {
                    for g in 0..s.og {
                        let panel = s.a.as_ptr().add(g * 9 * MR);
                        let ge = GroupEpi::stem::<OUT_U8>(s, g);
                        for chunk in 0..full_chunks {
                            let col = chunk * NR;
                            k_loop_stem9::<3>(panel, s.row_ptrs, col, &mut sc.acc);
                            ge.emit_contig::<SILU, false, OUT_U8, 3, false>(std::ptr::null(), &mut sc, col, NR);
                        }
                        if tail > 0 {
                            let col = full_chunks * NR;
                            macro_rules! stem_tail {
                                ($v:literal) => {{
                                    k_loop_stem9::<$v>(panel, s.row_ptrs, col, &mut sc.acc);
                                    ge.emit_contig::<SILU, false, OUT_U8, $v, false>(std::ptr::null(), &mut sc, col, tail);
                                }};
                            }
                            dispatch_vecs!(tail, stem_tail);
                        }
                    }
                }
            }

            pub(super) unsafe fn run_stem_row(s: &StemRowArgs<'_>) {
                // SAFETY: ISA checked by caller.
                unsafe { dispatch_epi4!(s.silu, s.is_u8 => stem_row_spec; (s)) };
            }
        }
    };
}

define_fused_isa!(mod vnni_impl, pack_mod = vnni_pack, feature = "avx2,fma,avxvnni", dp_mode = avxvnni, unroll4 = true);
define_fused_isa!(mod avx512vnni_impl, pack_mod = avx512vnni_pack, feature = "avx2,fma,avx512vnni,avx512vl", dp_mode = avx512vnni, unroll4 = true);
define_fused_isa!(mod avx2_impl, pack_mod = avx2_pack, feature = "avx2,fma", dp_mode = avx2, unroll4 = false);

macro_rules! dispatch_fused_isa {
    ($isa:expr, $zmm_fn:ident, $yml_fn:ident, $arg:expr) => {
        match $isa {
            FusedIsa::Avx512Vnni512 => super::vnni512::$zmm_fn($arg),
            FusedIsa::AvxVnni => vnni_impl::$yml_fn($arg),
            FusedIsa::Avx512Vnni => avx512vnni_impl::$yml_fn($arg),
            FusedIsa::Avx2 => avx2_impl::$yml_fn($arg),
        }
    };
}

/// Execute one single-part fused task on the active x86-64 ISA.
///
/// # Safety
/// `isa` must match [`active_isa()`]; all buffer pointers and task bounds in `t` must be valid and disjoint.
pub(super) unsafe fn run_single_part(isa: FusedIsa, t: &SinglePartTask<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_fused_isa!(isa, run_single_part, run_single, t) }
}

/// Execute one decoupled multi-part fused task on the active x86-64 ISA.
///
/// # Safety
/// `isa` must match [`active_isa()`]; all buffer pointers and task bounds in `t` must be valid and disjoint.
pub(super) unsafe fn run_multi_part(isa: FusedIsa, t: &MultiPartTask<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_fused_isa!(isa, run_multi_part, run_multi, t) }
}

/// Execute one `k=3, s=2, p=1` direct `u8` stem output row across all output channel groups and column chunks.
///
/// # Safety
/// `isa` must match [`active_isa()`]; all buffer pointers and row bounds in `s` must be valid and disjoint.
pub(super) unsafe fn run_stem_row(isa: FusedIsa, s: &StemRowArgs<'_>) {
    // SAFETY: forwarded from caller.
    unsafe { dispatch_fused_isa!(isa, run_stem_row, run_stem_row, s) }
}
