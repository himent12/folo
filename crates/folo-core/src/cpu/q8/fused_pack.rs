//! L1-resident contiguous B-panel packing and 4× K-unrolled aligned 256-bit microkernels for fused x86-64
//! `1×1` pointwise int8 convolutions (`AVX-VNNI`, `AVX-512 VNNI VL`, and `AVX2`).
//!
//! Planar C4 feature maps at power-of-two / 4 KiB-aligned spatial sizes suffer L1D set-associativity conflicts
//! and dTLB thrashing when `k_loop_1x1` strides `bp += hw` across every output channel group `g`. Packing up
//! to `24 KiB` of contiguous 32-byte-aligned `[chunk][ks][NR]` panels on the stack once per chunk block
//! eliminates 4K aliasing, reduces TLB pressure to 1–6 pages, enables 32-byte aligned `_mm256_load_si256`,
//! and 4× K-unrolls `vpdpbusd` while staying bit-for-bit identical to [`super::kernel::kernel_scalar`].

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::fused_epi::{
    AlignedTile, AlignedTileF32, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask,
    accum_part_f32_256, dispatch_vecs, load_and_dp_256, store_tile_4x3,
};
use super::kernel::{MR, NR};

/// Stack-allocated packed B buffer capacity in `u32` words (`24 KiB`, exact multiple of `NR = 24`).
pub(super) const PACK_WORDS: usize = 6144;
/// Maximum `ks` (`c_in / 4`) eligible for stack B-panel packing (`256` groups = `1024` channels).
pub(super) const PACK_MAX_KS: usize = PACK_WORDS / NR;
/// Minimum output channel groups (`og = c_out / 4`) in a task to amortize B-panel packing.
pub(super) const PACK_MIN_OG: usize = 4;

/// 32-byte aligned L1-resident stack buffer for packed `[chunk][ks][NR]` `u32` C4 words.
/// Stored as `MaybeUninit` so each task avoids a 24 KiB stack `memset` prologue on every call.
#[repr(align(32))]
struct PackedB(std::mem::MaybeUninit<[u32; PACK_WORDS]>);

impl PackedB {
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
fn pack_eligible(wq: usize, ow: usize, ob_len: usize, total_ks: usize, hw: usize) -> bool {
    wq == ow
        && ob_len >= PACK_MIN_OG
        && (8..=PACK_MAX_KS).contains(&total_ks)
        && (hw >= 1024 || total_ks >= 48)
}

/// Returns true when `t` benefits from L1-resident B-panel packing on 256-bit x86-64 ISAs.
#[inline]
pub(super) fn should_pack_1x1(t: &SinglePartTask<'_>) -> bool {
    let hw = match t.b_mode {
        BMode::Pointwise1x1 { hw, .. } | BMode::Pointwise1x1Parts { hw, .. } => hw,
        BMode::Rows => return false,
    };
    pack_eligible(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), t.ks, hw)
}

/// Returns true when a decoupled multi-part `1×1` conv benefits from packing all parts' B panels once per
/// chunk block into L1D (`PackedB`).
#[inline]
pub(super) fn should_pack_1x1_multi(t: &MultiPartTask<'_>) -> bool {
    if t.pointwise_hw == 0 || t.parts.is_empty() {
        return false;
    }
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    pack_eligible(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), total_ks, t.pointwise_hw)
}

/// Pack `g_cnt` planes of stride `hw` at `col0` across `count` full `NR`-word chunks into `dst` (stride `stride`).
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_planes_24(
    base: *const u32,
    g_cnt: usize,
    hw: usize,
    stride: usize,
    col0: usize,
    count: usize,
    dst: *mut u32,
    p_global: &mut usize,
) {
    if g_cnt == 0 {
        return;
    }
    // SAFETY: pointer bounds and 32-byte alignment of `dst` guaranteed by caller.
    unsafe {
        let mut src_p = base.add(col0);
        for _ in 0..g_cnt {
            let (mut sp, mut dp) = (src_p, dst.add(*p_global * NR));
            for _ in 0..count {
                let (v0, v1, v2) = (
                    _mm256_loadu_si256(sp as *const __m256i),
                    _mm256_loadu_si256(sp.add(8) as *const __m256i),
                    _mm256_loadu_si256(sp.add(16) as *const __m256i),
                );
                _mm256_store_si256(dp as *mut __m256i, v0);
                _mm256_store_si256(dp.add(8) as *mut __m256i, v1);
                _mm256_store_si256(dp.add(16) as *mut __m256i, v2);
                sp = sp.add(NR);
                dp = dp.wrapping_add(stride);
            }
            src_p = src_p.wrapping_add(hw);
            *p_global += 1;
        }
    }
}

/// Pack one tail chunk (`VECS * 8` readable words at `col`) from `g_cnt` planes of stride `hw` into `dp`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_planes_tail<const VECS: usize>(
    base: *const u32,
    g_cnt: usize,
    hw: usize,
    col: usize,
    dp: &mut *mut u32,
) {
    if g_cnt == 0 {
        return;
    }
    // SAFETY: pointer bounds and 32-byte alignment of `*dp` guaranteed by caller.
    unsafe {
        let mut sp = base.add(col);
        for _ in 0..g_cnt {
            for v in 0..VECS {
                _mm256_store_si256(
                    (*dp).add(8 * v) as *mut __m256i,
                    _mm256_loadu_si256(sp.add(8 * v) as *const __m256i),
                );
            }
            sp = sp.wrapping_add(hw);
            *dp = (*dp).wrapping_add(NR);
        }
    }
}

#[inline(always)]
fn bmode_parts<'a>(
    b_mode: BMode<'a>,
    ks: usize,
    single_slot: &'a mut [(*const u32, usize); 1],
) -> (&'a [(*const u32, usize)], usize) {
    match b_mode {
        BMode::Pointwise1x1 { base, hw } => {
            single_slot[0] = (base, ks);
            (&single_slot[..], hw)
        }
        BMode::Pointwise1x1Parts { parts, hw } => (parts, hw),
        BMode::Rows => unreachable!("packed 1x1 only called on pointwise BMode"),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_chunks_24(
    parts: impl Iterator<Item = (*const u32, usize)>,
    total_ks: usize,
    hw: usize,
    col0: usize,
    count: usize,
    dst: *mut u32,
) {
    let mut pg = 0;
    // SAFETY: pointer bounds and alignment guaranteed by caller.
    unsafe {
        for (base, g_cnt) in parts {
            pack_planes_24(base, g_cnt, hw, total_ks * NR, col0, count, dst, &mut pg);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_tail_vecs<const VECS: usize>(
    parts: impl Iterator<Item = (*const u32, usize)>,
    hw: usize,
    col: usize,
    mut dp: *mut u32,
) {
    // SAFETY: pointer bounds and alignment guaranteed by caller.
    unsafe {
        for (base, g_cnt) in parts {
            pack_planes_tail::<VECS>(base, g_cnt, hw, col, &mut dp);
        }
    }
}

macro_rules! define_packed_1x1_isa {
    (mod $mod_name:ident, feature = $feat:literal, dp_mode = $dp_mode:ident, unroll4 = $unroll4:literal) => {
        pub(super) mod $mod_name {
            use super::*;
            const UNROLL4: bool = $unroll4;

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_packed<const VECS: usize>(
                ks: usize,
                a: *const i32,
                b_panel: *const u32,
                acc: &mut AlignedTile,
            ) {
                let z = _mm256_setzero_si256();
                let mut c = [[z; 3]; 4];
                macro_rules! step {
                    ($bp:expr, $ap:expr) => {
                        load_and_dp_256!($dp_mode, _mm256_load_si256, VECS, z, $bp, $ap, c)
                    };
                }
                // SAFETY: caller guarantees `b_panel` is 32-byte aligned with `ks * NR` words and `a` holds
                // `ks * MR` weights. Trailing `wrapping_add` pointers are never dereferenced.
                unsafe {
                    let (mut bp, mut ap, mut p) = (b_panel, a, 0usize);
                    if UNROLL4 {
                        while p + 4 <= ks {
                            step!(bp, ap);
                            step!(bp.add(NR), ap.add(MR));
                            step!(bp.add(2 * NR), ap.add(2 * MR));
                            step!(bp.add(3 * NR), ap.add(3 * MR));
                            bp = bp.wrapping_add(4 * NR);
                            ap = ap.wrapping_add(4 * MR);
                            p += 4;
                        }
                    }
                    while p < ks {
                        step!(bp, ap);
                        bp = bp.wrapping_add(NR);
                        ap = ap.wrapping_add(MR);
                        p += 1;
                    }
                    store_tile_4x3!(_mm256_store_si256, __m256i, VECS, acc.0.as_mut_ptr(), c);
                }
            }

            #[target_feature(enable = $feat)]
            pub(in super::super) unsafe fn run_packed_1x1_spec<
                const SILU: bool,
                const HAS_RES: bool,
                const OUT_U8: bool,
            >(
                t: &SinglePartTask<'_>,
            ) {
                let (tc, ks) = (&t.c, t.ks);
                let mut slot = [(std::ptr::null(), 0); 1];
                let (parts, hw) = bmode_parts(t.b_mode, ks, &mut slot);
                let cb_pack = (PACK_WORDS / (ks * NR)).clamp(1, 16);
                let mut packed = PackedB::uninit();
                let mut sc = Scratch256::new();
                let full_end = (tc.r_n / NR).min(tc.cb_end);
                let mut c0 = tc.cb_start;
                // SAFETY: caller validated all buffer bounds, disjoint task ranges, and `should_pack_1x1(t)`.
                unsafe {
                    while c0 < full_end {
                        let c1 = (c0 + cb_pack).min(full_end);
                        let count = c1 - c0;
                        pack_chunks_24(parts.iter().copied(), ks, hw, c0 * NR, count, packed.as_mut_ptr());
                        for g in tc.ob_start..tc.ob_end {
                            let a_panel = t.a.as_ptr().add(g * ks * MR);
                            let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
                            for i in 0..count {
                                k_loop_packed::<3>(
                                    ks,
                                    a_panel,
                                    packed.as_ptr().add(i * ks * NR),
                                    &mut sc.acc,
                                );
                                ge.emit_contig::<SILU, HAS_RES, OUT_U8, 3, false>(
                                    std::ptr::null(),
                                    &mut sc,
                                    (c0 + i) * NR,
                                    NR,
                                );
                            }
                        }
                        c0 = c1;
                    }
                    for chunk in full_end.max(tc.cb_start)..tc.cb_end {
                        let col = chunk * NR;
                        let cols = NR.min(tc.r_n - col);
                        macro_rules! tail {
                            ($v:literal) => {{
                                pack_tail_vecs::<$v>(parts.iter().copied(), hw, col, packed.as_mut_ptr());
                                for g in tc.ob_start..tc.ob_end {
                                    let ge = GroupEpi::single::<HAS_RES, OUT_U8>(t, g);
                                    k_loop_packed::<$v>(
                                        ks,
                                        t.a.as_ptr().add(g * ks * MR),
                                        packed.as_ptr(),
                                        &mut sc.acc,
                                    );
                                    ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, false>(
                                        std::ptr::null(),
                                        &mut sc,
                                        col,
                                        cols,
                                    );
                                }
                            }};
                        }
                        dispatch_vecs!(cols, tail);
                    }
                }
            }

            #[target_feature(enable = $feat)]
            pub(in super::super) unsafe fn run_packed_1x1_multi_spec<
                const SILU: bool,
                const HAS_RES: bool,
                const OUT_U8: bool,
            >(
                t: &MultiPartTask<'_>,
            ) {
                let tc = &t.c;
                let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
                let cb_pack = (PACK_WORDS / (total_ks * NR)).clamp(1, 16);
                let mut packed = PackedB::uninit();
                let mut sc = Scratch256::new();
                let mut tile_f32 = AlignedTileF32([[0.0; NR]; MR]);
                let full_end = (tc.r_n / NR).min(tc.cb_end);
                let mut c0 = tc.cb_start;
                // SAFETY: caller validated all buffer bounds, disjoint task ranges, and `should_pack_1x1_multi(t)`.
                unsafe {
                    while c0 < full_end {
                        let c1 = (c0 + cb_pack).min(full_end);
                        let count = c1 - c0;
                        pack_chunks_24(
                            t.parts.iter().map(|p| (p.b_base, p.ks)),
                            total_ks,
                            t.pointwise_hw,
                            c0 * NR,
                            count,
                            packed.as_mut_ptr(),
                        );
                        for g in tc.ob_start..tc.ob_end {
                            let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                            for i in 0..count {
                                let (chunk_b, mut p_off) = (packed.as_ptr().add(i * total_ks * NR), 0usize);
                                for (pi, part) in t.parts.iter().enumerate() {
                                    k_loop_packed::<3>(
                                        part.ks,
                                        part.a.as_ptr().add(g * part.ks * MR),
                                        chunk_b.add(p_off * NR),
                                        &mut sc.acc,
                                    );
                                    p_off += part.ks;
                                    accum_part_f32_256::<3>(&sc.acc, part, g, pi, &mut tile_f32);
                                }
                                ge.emit_contig::<SILU, HAS_RES, OUT_U8, 3, true>(
                                    tile_f32.0.as_ptr() as *const f32,
                                    &mut sc,
                                    (c0 + i) * NR,
                                    NR,
                                );
                            }
                        }
                        c0 = c1;
                    }
                    for chunk in full_end.max(tc.cb_start)..tc.cb_end {
                        let col = chunk * NR;
                        let cols = NR.min(tc.r_n - col);
                        macro_rules! multi_tail {
                            ($v:literal) => {{
                                pack_tail_vecs::<$v>(
                                    t.parts.iter().map(|p| (p.b_base, p.ks)),
                                    t.pointwise_hw,
                                    col,
                                    packed.as_mut_ptr(),
                                );
                                for g in tc.ob_start..tc.ob_end {
                                    let ge = GroupEpi::multi::<HAS_RES, OUT_U8>(tc, g);
                                    let mut p_off = 0usize;
                                    for (pi, part) in t.parts.iter().enumerate() {
                                        k_loop_packed::<$v>(
                                            part.ks,
                                            part.a.as_ptr().add(g * part.ks * MR),
                                            packed.as_ptr().add(p_off * NR),
                                            &mut sc.acc,
                                        );
                                        p_off += part.ks;
                                        accum_part_f32_256::<$v>(&sc.acc, part, g, pi, &mut tile_f32);
                                    }
                                    ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, true>(
                                        tile_f32.0.as_ptr() as *const f32,
                                        &mut sc,
                                        col,
                                        cols,
                                    );
                                }
                            }};
                        }
                        dispatch_vecs!(cols, multi_tail);
                    }
                }
            }
        }
    };
}

define_packed_1x1_isa!(mod vnni_pack, feature = "avx2,fma,avxvnni", dp_mode = avxvnni, unroll4 = true);
define_packed_1x1_isa!(mod avx512vnni_pack, feature = "avx2,fma,avx512vnni,avx512vl", dp_mode = avx512vnni, unroll4 = true);
define_packed_1x1_isa!(mod avx2_pack, feature = "avx2,fma", dp_mode = avx2, unroll4 = false);
