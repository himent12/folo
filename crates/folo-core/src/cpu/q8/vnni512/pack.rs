//! L1-resident 64-byte-aligned B-panel packing and 4× K-unrolled `8 × 48` (24-ZMM) / `4 × 48` (12-ZMM)
//! packed `1×1` pointwise drivers for 512-bit AVX-512 VNNI (single-part and decoupled multi-part).

use std::arch::x86_64::*;

use super::super::fused_epi::{
    AlignedTile, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask, store_tile_4x3,
};
use super::super::fused_pack::bmode_parts;
use super::super::kernel::{MR, NR};
use super::{
    AlignedTile512, AlignedTileF32_512, NR512, Scratch512, accum_part_f32_512, emit_contig_512,
    emit_contig_512_pair, emit_pair_8, load_and_dp_8x3_512, load_and_dp_512, sweep_zmm_cols,
};

/// Stack-allocated packed B buffer capacity in `u32` words (`24 KiB`, exact multiple of `NR512 = 48`).
const PACK_WORDS_512: usize = 6144;
/// Maximum `ks` (`c_in / 4`) eligible for stack 512-bit B-panel packing (`128` groups = `512` channels).
const PACK_MAX_KS_512: usize = PACK_WORDS_512 / NR512;
const PACK_MIN_OG_512: usize = 4;

/// 64-byte aligned L1-resident stack buffer for packed `[chunk][ks][NR512]` `u32` C4 words.
#[repr(align(64))]
struct PackedB512(std::mem::MaybeUninit<[u32; PACK_WORDS_512]>);

impl PackedB512 {
    #[inline(always)]
    fn uninit() -> Self {
        Self(std::mem::MaybeUninit::uninit())
    }
    #[inline(always)]
    fn as_ptr(&self) -> *const u32 {
        self.0.as_ptr() as *const u32
    }
    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut u32 {
        self.0.as_mut_ptr() as *mut u32
    }
}

#[inline]
fn pack_eligible_512(wq: usize, ow: usize, ob_len: usize, total_ks: usize, hw: usize) -> bool {
    wq == ow
        && ob_len >= PACK_MIN_OG_512
        && (8..=PACK_MAX_KS_512).contains(&total_ks)
        && (hw >= 1024 || total_ks >= 48)
}

#[inline]
pub(super) fn should_pack_1x1_512(t: &SinglePartTask<'_>) -> bool {
    let hw = match t.b_mode {
        BMode::Pointwise1x1 { hw, .. } | BMode::Pointwise1x1Parts { hw, .. } => hw,
        BMode::Rows => return false,
    };
    pack_eligible_512(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), t.ks, hw)
}

#[inline]
pub(super) fn should_pack_1x1_multi_512(t: &MultiPartTask<'_>) -> bool {
    if t.pointwise_hw == 0 || t.parts.is_empty() {
        return false;
    }
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    pack_eligible_512(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), total_ks, t.pointwise_hw)
}

/// Pack `count` full `NR512`-word (`48`-col) chunks across `parts` into 64-byte-aligned `[chunk][ks][NR512]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_chunks_48(
    parts: impl Iterator<Item = (*const u32, usize)>,
    total_ks: usize,
    hw: usize,
    col0: usize,
    count: usize,
    dst: *mut u32,
) {
    let (stride, mut pg) = (total_ks * NR512, 0usize);
    // SAFETY: caller guarantees `col0 + count * NR512 <= hw` per non-empty part, `dst` is 64-byte aligned with
    // at least `count * total_ks * NR512` words, and `NR512 * 4 = 192 = 3 * 64` preserves 64-byte alignment.
    unsafe {
        for (base, g_cnt) in parts {
            if g_cnt == 0 {
                continue;
            }
            let mut src_p = base.add(col0);
            for _ in 0..g_cnt {
                let (mut sp, mut dp) = (src_p, dst.add(pg * NR512));
                for _ in 0..count {
                    let (v0, v1, v2) = (
                        _mm512_loadu_si512(sp as *const __m512i),
                        _mm512_loadu_si512(sp.add(16) as *const __m512i),
                        _mm512_loadu_si512(sp.add(32) as *const __m512i),
                    );
                    _mm512_store_si512(dp as *mut __m512i, v0);
                    _mm512_store_si512(dp.add(16) as *mut __m512i, v1);
                    _mm512_store_si512(dp.add(32) as *mut __m512i, v2);
                    sp = sp.wrapping_add(NR512);
                    dp = dp.wrapping_add(stride);
                }
                src_p = src_p.wrapping_add(hw);
                pg += 1;
            }
        }
    }
}

/// Pack one tail chunk (`ZVECS * 16` readable words at `col`) across `parts` into 64-byte-aligned `[ks][NR512]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_tail_512<const ZVECS: usize>(
    parts: impl Iterator<Item = (*const u32, usize)>,
    hw: usize,
    col: usize,
    mut dp: *mut u32,
) {
    // SAFETY: caller guarantees `col + ZVECS * 16` readable words (within `hw + SLACK`) per non-empty part and
    // 64-byte alignment of `dp` (`NR512 * 4 = 192` is a multiple of 64).
    unsafe {
        for (base, g_cnt) in parts {
            if g_cnt == 0 {
                continue;
            }
            let mut sp = base.add(col);
            for _ in 0..g_cnt {
                for v in 0..ZVECS {
                    _mm512_store_si512(
                        dp.add(16 * v) as *mut __m512i,
                        _mm512_loadu_si512(sp.add(16 * v) as *const __m512i),
                    );
                }
                sp = sp.wrapping_add(hw);
                dp = dp.wrapping_add(NR512);
            }
        }
    }
}

/// Pack one narrow (`1..=8`) tail chunk across `parts` into 32-byte-aligned `[ks][8]`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_tail_8(
    parts: impl Iterator<Item = (*const u32, usize)>,
    hw: usize,
    col: usize,
    mut dp: *mut u32,
) {
    // SAFETY: caller guarantees `col + 8` readable words (within `hw + SLACK`) per non-empty part and 32-byte alignment.
    unsafe {
        for (base, g_cnt) in parts {
            if g_cnt == 0 {
                continue;
            }
            let mut sp = base.add(col);
            for _ in 0..g_cnt {
                _mm256_store_si256(dp as *mut __m256i, _mm256_loadu_si256(sp as *const __m256i));
                sp = sp.wrapping_add(hw);
                dp = dp.wrapping_add(8);
            }
        }
    }
}

/// 4× K-unrolled 64-byte-aligned packed `4 × 48` (12 ZMM) microkernel.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_4x3_512<const ZVECS: usize>(
    ks: usize,
    a: *const i32,
    b_panel: *const u32,
    acc: &mut AlignedTile512,
) {
    let z = _mm512_setzero_si512();
    let mut c = [[z; 3]; 4];
    // SAFETY: `b_panel` is 64-byte aligned with `ks * NR512` words; `a` holds `ks * MR` words.
    unsafe {
        let (mut bp, mut ap, mut p) = (b_panel, a, 0usize);
        while p + 4 <= ks {
            load_and_dp_512!(_mm512_load_si512, ZVECS, z, bp, ap, c);
            load_and_dp_512!(_mm512_load_si512, ZVECS, z, bp.add(NR512), ap.add(MR), c);
            load_and_dp_512!(_mm512_load_si512, ZVECS, z, bp.add(2 * NR512), ap.add(2 * MR), c);
            load_and_dp_512!(_mm512_load_si512, ZVECS, z, bp.add(3 * NR512), ap.add(3 * MR), c);
            bp = bp.wrapping_add(4 * NR512);
            ap = ap.wrapping_add(4 * MR);
            p += 4;
        }
        while p < ks {
            load_and_dp_512!(_mm512_load_si512, ZVECS, z, bp, ap, c);
            bp = bp.wrapping_add(NR512);
            ap = ap.wrapping_add(MR);
            p += 1;
        }
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc.0.as_mut_ptr(), c);
    }
}

/// 4× K-unrolled 64-byte-aligned packed `8 × 48` (24 ZMM) microkernel over two adjacent output groups.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_8x3_512<const ZVECS: usize>(
    ks: usize,
    (a0, a1): (*const i32, *const i32),
    b_panel: *const u32,
    (acc0, acc1): (&mut AlignedTile512, &mut AlignedTile512),
) {
    let z = _mm512_setzero_si512();
    let (mut c0, mut c1) = ([[z; 3]; 4], [[z; 3]; 4]);
    // SAFETY: `b_panel` is 64-byte aligned with `ks * NR512` words; `a0` and `a1` each hold `ks * MR` words.
    unsafe {
        let (mut bp, mut a0p, mut a1p, mut p) = (b_panel, a0, a1, 0usize);
        while p + 4 <= ks {
            load_and_dp_8x3_512!(_mm512_load_si512, ZVECS, z, bp, a0p, a1p, c0, c1);
            load_and_dp_8x3_512!(
                _mm512_load_si512,
                ZVECS,
                z,
                bp.add(NR512),
                a0p.add(MR),
                a1p.add(MR),
                c0,
                c1
            );
            load_and_dp_8x3_512!(
                _mm512_load_si512,
                ZVECS,
                z,
                bp.add(2 * NR512),
                a0p.add(2 * MR),
                a1p.add(2 * MR),
                c0,
                c1
            );
            load_and_dp_8x3_512!(
                _mm512_load_si512,
                ZVECS,
                z,
                bp.add(3 * NR512),
                a0p.add(3 * MR),
                a1p.add(3 * MR),
                c0,
                c1
            );
            bp = bp.wrapping_add(4 * NR512);
            a0p = a0p.wrapping_add(4 * MR);
            a1p = a1p.wrapping_add(4 * MR);
            p += 4;
        }
        while p < ks {
            load_and_dp_8x3_512!(_mm512_load_si512, ZVECS, z, bp, a0p, a1p, c0, c1);
            bp = bp.wrapping_add(NR512);
            a0p = a0p.wrapping_add(MR);
            a1p = a1p.wrapping_add(MR);
            p += 1;
        }
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc0.0.as_mut_ptr(), c0);
        store_tile_4x3!(_mm512_store_si512, __m512i, ZVECS, acc1.0.as_mut_ptr(), c1);
    }
}

/// 32-byte-aligned packed `4 × 8` EVEX `vpdpbusd` K-loop for `1..=8` tails.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_4x1_256(ks: usize, a: *const i32, b_panel: *const u32, acc: &mut AlignedTile) {
    let mut c = [_mm256_setzero_si256(); 4];
    // SAFETY: `b_panel` is 32-byte aligned with `ks * 8` words; `a` holds `ks * MR` words.
    unsafe {
        let (mut bp, mut ap) = (b_panel, a);
        for _ in 0..ks {
            let b0 = _mm256_load_si256(bp as *const __m256i);
            for (r, cr) in c.iter_mut().enumerate() {
                *cr = _mm256_dpbusd_epi32(*cr, b0, _mm256_set1_epi32(*ap.add(r)));
            }
            bp = bp.wrapping_add(8);
            ap = ap.wrapping_add(MR);
        }
        for (r, v) in c.into_iter().enumerate() {
            _mm256_store_si256(acc.0[r].as_mut_ptr() as *mut __m256i, v);
        }
    }
}

/// 32-byte-aligned packed `8 × 8` EVEX `vpdpbusd` K-loop for `1..=8` tails.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_8x1_256(
    ks: usize,
    (a0, a1): (*const i32, *const i32),
    b_panel: *const u32,
    (acc0, acc1): (&mut AlignedTile, &mut AlignedTile),
) {
    let (mut c0, mut c1) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
    // SAFETY: `b_panel` is 32-byte aligned with `ks * 8` words; `a0` and `a1` each hold `ks * MR` words.
    unsafe {
        let (mut bp, mut a0p, mut a1p) = (b_panel, a0, a1);
        for _ in 0..ks {
            let b0 = _mm256_load_si256(bp as *const __m256i);
            for (r, cr) in c0.iter_mut().enumerate() {
                *cr = _mm256_dpbusd_epi32(*cr, b0, _mm256_set1_epi32(*a0p.add(r)));
            }
            for (r, cr) in c1.iter_mut().enumerate() {
                *cr = _mm256_dpbusd_epi32(*cr, b0, _mm256_set1_epi32(*a1p.add(r)));
            }
            bp = bp.wrapping_add(8);
            a0p = a0p.wrapping_add(MR);
            a1p = a1p.wrapping_add(MR);
        }
        for r in 0..4 {
            _mm256_store_si256(acc0.0[r].as_mut_ptr() as *mut __m256i, c0[r]);
            _mm256_store_si256(acc1.0[r].as_mut_ptr() as *mut __m256i, c1[r]);
        }
    }
}

/// Packed L1-resident single-part `1×1` driver on 512-bit AVX-512 VNNI (`8 × 48` paired + `4 × 48` tail).
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn run_packed_1x1_512_spec<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool>(
    t: &SinglePartTask<'_>,
) {
    let (tc, ks) = (&t.c, t.ks);
    let mut slot = [(std::ptr::null(), 0); 1];
    let (parts, hw) = bmode_parts(t.b_mode, ks, &mut slot);
    let cb_pack = (PACK_WORDS_512 / (ks * NR512)).clamp(1, 8);
    let mut packed = PackedB512::uninit();
    let (mut sc512, mut sc24, mut acc24_1) =
        (Scratch512::new(), Scratch256::new(), AlignedTile([[0; NR]; MR]));
    let (col_start, col_end) = (tc.cb_start * NR, (tc.cb_end * NR).min(tc.r_n));
    let full_n = (col_end - col_start) / NR512;
    let mut b0 = 0usize;
    // SAFETY: caller validated all slice extents, disjoint task ranges, and `should_pack_1x1_512(t)`.
    unsafe {
        while b0 < full_n {
            let count = (full_n - b0).min(cb_pack);
            let base_col = col_start + b0 * NR512;
            pack_chunks_48(parts.iter().copied(), ks, hw, base_col, count, packed.as_mut_ptr());
            let mut g = tc.ob_start;
            while g + 2 <= tc.ob_end {
                let (a0, a1) = (t.a.as_ptr().add(g * ks * MR), t.a.as_ptr().add((g + 1) * ks * MR));
                let (ge0, ge1) = (
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g),
                    GroupEpi::single::<HAS_RES, OUT_U8>(t, g + 1),
                );
                for i in 0..count {
                    k_loop_packed_8x3_512::<3>(
                        ks,
                        (a0, a1),
                        packed.as_ptr().add(i * ks * NR512),
                        (&mut sc512.acc0, &mut sc512.acc1),
                    );
                    emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, 3, false>(
                        (&ge0, &ge1),
                        (std::ptr::null(), std::ptr::null()),
                        &mut sc512,
                        base_col + i * NR512,
                        NR512,
                    );
                }
                g += 2;
            }
            if g < tc.ob_end {
                let (a0, ge0) = (t.a.as_ptr().add(g * ks * MR), GroupEpi::single::<HAS_RES, OUT_U8>(t, g));
                for i in 0..count {
                    k_loop_packed_4x3_512::<3>(ks, a0, packed.as_ptr().add(i * ks * NR512), &mut sc512.acc0);
                    emit_contig_512::<SILU, HAS_RES, OUT_U8, 3, false>(
                        &ge0,
                        std::ptr::null(),
                        &mut sc512,
                        base_col + i * NR512,
                        NR512,
                    );
                }
            }
            b0 += count;
        }
        let rem_col = col_start + full_n * NR512;
        if rem_col < col_end {
            macro_rules! tail_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    pack_tail_512::<$zv>(parts.iter().copied(), hw, $col, packed.as_mut_ptr());
                    let mut g = tc.ob_start;
                    while g + 2 <= tc.ob_end {
                        let (a0, a1) = (t.a.as_ptr().add(g * ks * MR), t.a.as_ptr().add((g + 1) * ks * MR));
                        let (ge0, ge1) = (
                            GroupEpi::single::<HAS_RES, OUT_U8>(t, g),
                            GroupEpi::single::<HAS_RES, OUT_U8>(t, g + 1),
                        );
                        k_loop_packed_8x3_512::<$zv>(
                            ks,
                            (a0, a1),
                            packed.as_ptr(),
                            (&mut sc512.acc0, &mut sc512.acc1),
                        );
                        emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, $zv, false>(
                            (&ge0, &ge1),
                            (std::ptr::null(), std::ptr::null()),
                            &mut sc512,
                            $col,
                            $len,
                        );
                        g += 2;
                    }
                    if g < tc.ob_end {
                        let (a0, ge0) =
                            (t.a.as_ptr().add(g * ks * MR), GroupEpi::single::<HAS_RES, OUT_U8>(t, g));
                        k_loop_packed_4x3_512::<$zv>(ks, a0, packed.as_ptr(), &mut sc512.acc0);
                        emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, false>(
                            &ge0,
                            std::ptr::null(),
                            &mut sc512,
                            $col,
                            $len,
                        );
                    }
                }};
            }
            macro_rules! tail_8 {
                ($col:expr, $len:expr) => {{
                    pack_tail_8(parts.iter().copied(), hw, $col, packed.as_mut_ptr());
                    let mut g = tc.ob_start;
                    while g + 2 <= tc.ob_end {
                        let (a0, a1) = (t.a.as_ptr().add(g * ks * MR), t.a.as_ptr().add((g + 1) * ks * MR));
                        let (ge0, ge1) = (
                            GroupEpi::single::<HAS_RES, OUT_U8>(t, g),
                            GroupEpi::single::<HAS_RES, OUT_U8>(t, g + 1),
                        );
                        k_loop_packed_8x1_256(ks, (a0, a1), packed.as_ptr(), (&mut sc24.acc, &mut acc24_1));
                        emit_pair_8::<SILU, HAS_RES, OUT_U8>((&ge0, &ge1), &mut sc24, &acc24_1, $col, $len);
                        g += 2;
                    }
                    if g < tc.ob_end {
                        let (a0, ge0) =
                            (t.a.as_ptr().add(g * ks * MR), GroupEpi::single::<HAS_RES, OUT_U8>(t, g));
                        k_loop_packed_4x1_256(ks, a0, packed.as_ptr(), &mut sc24.acc);
                        ge0.emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(
                            std::ptr::null(),
                            &mut sc24,
                            $col,
                            $len,
                        );
                    }
                }};
            }
            sweep_zmm_cols!(rem_col, col_end, tail_z, tail_8);
        }
    }
}

/// Packed L1-resident decoupled multi-part `1×1` driver on 512-bit AVX-512 VNNI (`8 × 48` + `4 × 48`).
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn run_packed_1x1_multi_512_spec<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
>(
    t: &MultiPartTask<'_>,
) {
    let tc = &t.c;
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    let cb_pack = (PACK_WORDS_512 / (total_ks * NR512)).clamp(1, 8);
    let mut packed = PackedB512::uninit();
    let mut sc512 = Scratch512::new();
    let (mut tile0, mut tile1) =
        (AlignedTileF32_512([[0.0; NR512]; MR]), AlignedTileF32_512([[0.0; NR512]; MR]));
    let (col_start, col_end) = (tc.cb_start * NR, (tc.cb_end * NR).min(tc.r_n));
    let full_n = (col_end - col_start) / NR512;
    let mut b0 = 0usize;
    // SAFETY: caller validated all slice extents, disjoint task ranges, and `should_pack_1x1_multi_512(t)`.
    unsafe {
        macro_rules! run_packed_parts_g2 {
            ($zv:literal, $g:expr, $ge0:expr, $ge1:expr, $b_base:expr, $col:expr, $len:expr) => {{
                let mut p_off = 0usize;
                for (pi, part) in t.parts.iter().enumerate() {
                    k_loop_packed_8x3_512::<$zv>(
                        part.ks,
                        (
                            part.a.as_ptr().add($g * part.ks * MR),
                            part.a.as_ptr().add(($g + 1) * part.ks * MR),
                        ),
                        ($b_base).add(p_off * NR512),
                        (&mut sc512.acc0, &mut sc512.acc1),
                    );
                    p_off += part.ks;
                    accum_part_f32_512::<$zv>(&sc512.acc0, part, $g, pi, &mut tile0);
                    accum_part_f32_512::<$zv>(&sc512.acc1, part, $g + 1, pi, &mut tile1);
                }
                emit_contig_512_pair::<SILU, HAS_RES, OUT_U8, $zv, true>(
                    (&$ge0, &$ge1),
                    (tile0.0.as_ptr() as *const f32, tile1.0.as_ptr() as *const f32),
                    &mut sc512,
                    $col,
                    $len,
                );
            }};
        }
        macro_rules! run_packed_parts_g1 {
            ($zv:literal, $g:expr, $ge0:expr, $b_base:expr, $col:expr, $len:expr) => {{
                let mut p_off = 0usize;
                for (pi, part) in t.parts.iter().enumerate() {
                    k_loop_packed_4x3_512::<$zv>(
                        part.ks,
                        part.a.as_ptr().add($g * part.ks * MR),
                        ($b_base).add(p_off * NR512),
                        &mut sc512.acc0,
                    );
                    p_off += part.ks;
                    accum_part_f32_512::<$zv>(&sc512.acc0, part, $g, pi, &mut tile0);
                }
                emit_contig_512::<SILU, HAS_RES, OUT_U8, $zv, true>(
                    &$ge0,
                    tile0.0.as_ptr() as *const f32,
                    &mut sc512,
                    $col,
                    $len,
                );
            }};
        }
        while b0 < full_n {
            let count = (full_n - b0).min(cb_pack);
            let base_col = col_start + b0 * NR512;
            pack_chunks_48(
                t.parts.iter().map(|p| (p.b_base, p.ks)),
                total_ks,
                t.pointwise_hw,
                base_col,
                count,
                packed.as_mut_ptr(),
            );
            let mut g = tc.ob_start;
            while g + 2 <= tc.ob_end {
                let (ge0, ge1) = (
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g),
                    GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + 1),
                );
                for i in 0..count {
                    run_packed_parts_g2!(
                        3,
                        g,
                        ge0,
                        ge1,
                        packed.as_ptr().add(i * total_ks * NR512),
                        base_col + i * NR512,
                        NR512
                    );
                }
                g += 2;
            }
            if g < tc.ob_end {
                let ge0 = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                for i in 0..count {
                    run_packed_parts_g1!(
                        3,
                        g,
                        ge0,
                        packed.as_ptr().add(i * total_ks * NR512),
                        base_col + i * NR512,
                        NR512
                    );
                }
            }
            b0 += count;
        }
        let rem_col = col_start + full_n * NR512;
        if rem_col < col_end {
            macro_rules! multi_tail_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    pack_tail_512::<$zv>(
                        t.parts.iter().map(|p| (p.b_base, p.ks)),
                        t.pointwise_hw,
                        $col,
                        packed.as_mut_ptr(),
                    );
                    let mut g = tc.ob_start;
                    while g + 2 <= tc.ob_end {
                        let (ge0, ge1) = (
                            GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g),
                            GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + 1),
                        );
                        run_packed_parts_g2!($zv, g, ge0, ge1, packed.as_ptr(), $col, $len);
                        g += 2;
                    }
                    if g < tc.ob_end {
                        let ge0 = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                        run_packed_parts_g1!($zv, g, ge0, packed.as_ptr(), $col, $len);
                    }
                }};
            }
            macro_rules! multi_tail_8 {
                ($col:expr, $len:expr) => {{
                    multi_tail_z!($col, 1, $len);
                }};
            }
            sweep_zmm_cols!(rem_col, col_end, multi_tail_z, multi_tail_8);
        }
    }
}
