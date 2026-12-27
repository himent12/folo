//! L1-resident 64-byte-aligned B-panel packing and 4× K-unrolled `8 × 48` (24-ZMM) / `4 × 48` (12-ZMM)
//! packed `1×1` pointwise drivers for 512-bit AVX-512 VNNI (single-part and decoupled multi-part).

use std::arch::x86_64::*;

use super::super::fused_epi::{AlignedTile, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask};
use super::super::fused_pack::bmode_parts;
use super::super::kernel::{MR, NR};
use super::{
    AlignedTile512, AlignedTileF32_512, NR512, Scratch512, a_ptrs_n, accum_part_f32_512, emit_contig_8_n,
    emit_contig_512_n, for_og_groups, load_and_dp_8_n, load_and_dp_512_n, run_k_8, run_k_512, sweep_zmm_cols,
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

/// 4× K-unrolled 64-byte-aligned packed microkernel over `GROUPS` (`1` = `4 × 48` or `2` = `8 × 48`) groups.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_512<const ZVECS: usize, const GROUPS: usize>(
    ks: usize,
    mut ap: [*const i32; GROUPS],
    b_panel: *const u32,
    acc: &mut [AlignedTile512; 2],
) {
    // SAFETY: `b_panel` is 64-byte aligned with `ks * NR512` words; each `ap[gi]` holds `ks * MR` words.
    unsafe {
        run_k_512!(ZVECS, GROUPS, acc, |z, c| {
            let (mut bp, mut p) = (b_panel, 0usize);
            while p + 4 <= ks {
                for s in 0..4 {
                    load_and_dp_512_n!(
                        _mm512_load_si512,
                        ZVECS,
                        GROUPS,
                        z,
                        bp.add(s * NR512),
                        ap.map(|a| a.add(s * MR)),
                        c
                    );
                }
                bp = bp.wrapping_add(4 * NR512);
                ap = ap.map(|a| a.wrapping_add(4 * MR));
                p += 4;
            }
            while p < ks {
                load_and_dp_512_n!(_mm512_load_si512, ZVECS, GROUPS, z, bp, ap, c);
                bp = bp.wrapping_add(NR512);
                ap = ap.map(|a| a.wrapping_add(MR));
                p += 1;
            }
        });
    }
}

/// 32-byte-aligned packed EVEX `vpdpbusd` K-loop over `GROUPS` (`1` = `4 × 8` or `2` = `8 × 8`) for `1..=8` tails.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_packed_256<const GROUPS: usize>(
    ks: usize,
    mut ap: [*const i32; GROUPS],
    b_panel: *const u32,
    (acc0, acc1): (&mut AlignedTile, &mut AlignedTile),
) {
    // SAFETY: `b_panel` is 32-byte aligned with `ks * 8` words; each `ap[gi]` holds `ks * MR` words.
    unsafe {
        run_k_8!(GROUPS, acc0, acc1, |c| {
            let mut bp = b_panel;
            for _ in 0..ks {
                load_and_dp_8_n!(_mm256_load_si256, GROUPS, bp, ap, c);
                bp = bp.wrapping_add(8);
                ap = ap.map(|a| a.wrapping_add(MR));
            }
        });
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
            for_og_groups!(tc.ob_start, tc.ob_end, |g, G| {
                let (a, ge) = (
                    a_ptrs_n!(t.a, g, ks, G),
                    std::array::from_fn(|gi| GroupEpi::single::<HAS_RES, OUT_U8>(t, g + gi)),
                );
                for i in 0..count {
                    k_loop_packed_512::<3, G>(ks, a, packed.as_ptr().add(i * ks * NR512), &mut sc512.acc);
                    emit_contig_512_n::<SILU, HAS_RES, OUT_U8, 3, false, G>(
                        &ge,
                        [std::ptr::null(); G],
                        &mut sc512,
                        base_col + i * NR512,
                        NR512,
                    );
                }
            });
            b0 += count;
        }
        let rem_col = col_start + full_n * NR512;
        if rem_col < col_end {
            macro_rules! tail_z {
                ($col:expr, $zv:literal, $len:expr) => {{
                    pack_tail_512::<$zv>(parts.iter().copied(), hw, $col, packed.as_mut_ptr());
                    for_og_groups!(tc.ob_start, tc.ob_end, |g, G| {
                        let (a, ge) = (
                            a_ptrs_n!(t.a, g, ks, G),
                            std::array::from_fn(|gi| GroupEpi::single::<HAS_RES, OUT_U8>(t, g + gi)),
                        );
                        k_loop_packed_512::<$zv, G>(ks, a, packed.as_ptr(), &mut sc512.acc);
                        emit_contig_512_n::<SILU, HAS_RES, OUT_U8, $zv, false, G>(
                            &ge,
                            [std::ptr::null(); G],
                            &mut sc512,
                            $col,
                            $len,
                        );
                    });
                }};
            }
            macro_rules! tail_8 {
                ($col:expr, $len:expr) => {{
                    pack_tail_8(parts.iter().copied(), hw, $col, packed.as_mut_ptr());
                    for_og_groups!(tc.ob_start, tc.ob_end, |g, G| {
                        let (a, ge) = (
                            a_ptrs_n!(t.a, g, ks, G),
                            std::array::from_fn(|gi| GroupEpi::single::<HAS_RES, OUT_U8>(t, g + gi)),
                        );
                        k_loop_packed_256::<G>(ks, a, packed.as_ptr(), (&mut sc24.acc, &mut acc24_1));
                        emit_contig_8_n::<SILU, HAS_RES, OUT_U8, G>(&ge, &mut sc24, &acc24_1, $col, $len);
                    });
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
    let mut tiles = [AlignedTileF32_512([[0.0; NR512]; MR]), AlignedTileF32_512([[0.0; NR512]; MR])];
    let (col_start, col_end) = (tc.cb_start * NR, (tc.cb_end * NR).min(tc.r_n));
    let full_n = (col_end - col_start) / NR512;
    let mut b0 = 0usize;
    // SAFETY: caller validated all slice extents, disjoint task ranges, and `should_pack_1x1_multi_512(t)`.
    unsafe {
        macro_rules! run_packed_parts {
            ($zv:literal, $groups:ident, $g:expr, $ge:expr, $b_base:expr, $col:expr, $len:expr) => {{
                let mut p_off = 0usize;
                for (pi, part) in t.parts.iter().enumerate() {
                    let a: [*const i32; $groups] =
                        std::array::from_fn(|gi| part.a.as_ptr().add(($g + gi) * part.ks * MR));
                    k_loop_packed_512::<$zv, $groups>(
                        part.ks,
                        a,
                        ($b_base).add(p_off * NR512),
                        &mut sc512.acc,
                    );
                    p_off += part.ks;
                    for gi in 0..$groups {
                        accum_part_f32_512::<$zv>(&sc512.acc[gi], part, $g + gi, pi, &mut tiles[gi]);
                    }
                }
                let tptrs: [*const f32; $groups] =
                    std::array::from_fn(|gi| tiles[gi].0.as_ptr() as *const f32);
                emit_contig_512_n::<SILU, HAS_RES, OUT_U8, $zv, true, $groups>(
                    &$ge, tptrs, &mut sc512, $col, $len,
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
            for_og_groups!(tc.ob_start, tc.ob_end, |g, G| {
                let ge: [GroupEpi; G] =
                    std::array::from_fn(|gi| GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + gi));
                for i in 0..count {
                    run_packed_parts!(
                        3,
                        G,
                        g,
                        ge,
                        packed.as_ptr().add(i * total_ks * NR512),
                        base_col + i * NR512,
                        NR512
                    );
                }
            });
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
                    for_og_groups!(tc.ob_start, tc.ob_end, |g, G| {
                        let ge: [GroupEpi; G] =
                            std::array::from_fn(|gi| GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g + gi));
                        run_packed_parts!($zv, G, g, ge, packed.as_ptr(), $col, $len);
                    });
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
