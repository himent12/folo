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
    AlignedTileF32, BMode, GroupEpi, MultiPartTask, Scratch256, SinglePartTask, accum_part_f32_256,
    dispatch_vecs, load_and_dp_256, store_tile_4x3,
};
use super::kernel::{MR, NR};

/// Stack-allocated packed B buffer capacity in `u32` words (`24 KiB`, exact multiple of `NR = 24`).
pub(super) const PACK_WORDS: usize = 6144;
/// Maximum `ks` (`c_in / 4`) eligible for stack B-panel packing (`256` groups = `1024` channels).
pub(super) const PACK_MAX_KS: usize = PACK_WORDS / NR;
/// Minimum output channel groups (`og = c_out / 4`) in a task to amortize B-panel packing.
pub(super) const PACK_MIN_OG: usize = 4;

/// 64-byte aligned L1-resident stack buffer for packed `[chunk][ks][NR]` `u32` C4 words
/// (satisfies both 32-byte AVX2 and 64-byte AVX-512 alignment).
/// Stored as `MaybeUninit` so each task avoids a 24 KiB stack `memset` prologue on every call.
#[repr(align(64))]
pub(super) struct PackedB(std::mem::MaybeUninit<[u32; PACK_WORDS]>);

impl PackedB {
    #[inline(always)]
    pub(super) fn uninit() -> Self {
        Self(std::mem::MaybeUninit::uninit())
    }
    #[inline(always)]
    pub(super) fn as_ptr(&self) -> *const u32 {
        self.0.as_ptr() as *const u32
    }
    #[inline(always)]
    pub(super) fn as_mut_ptr(&mut self) -> *mut u32 {
        self.0.as_mut_ptr() as *mut u32
    }
}

#[inline]
fn pack_eligible(wq: usize, ow: usize, ob_len: usize, total_ks: usize, hw: usize, max_ks: usize) -> bool {
    wq == ow && ob_len >= PACK_MIN_OG && (8..=max_ks).contains(&total_ks) && (hw >= 1024 || total_ks >= 48)
}

#[inline]
pub(super) fn should_pack_1x1_with(t: &SinglePartTask<'_>, max_ks: usize) -> bool {
    let hw = match t.b_mode {
        BMode::Pointwise1x1 { hw, .. } | BMode::Pointwise1x1Parts { hw, .. } => hw,
        BMode::Rows => return false,
    };
    pack_eligible(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), t.ks, hw, max_ks)
}

#[inline]
pub(super) fn should_pack_1x1_multi_with(t: &MultiPartTask<'_>, max_ks: usize) -> bool {
    if t.pointwise_hw == 0 || t.parts.is_empty() {
        return false;
    }
    let total_ks: usize = t.parts.iter().map(|p| p.ks).sum();
    pack_eligible(t.c.wq, t.c.ow, t.c.ob_end.saturating_sub(t.c.ob_start), total_ks, t.pointwise_hw, max_ks)
}

/// Returns true when `t` benefits from L1-resident B-panel packing on 256-bit x86-64 ISAs.
#[inline]
pub(super) fn should_pack_1x1(t: &SinglePartTask<'_>) -> bool {
    should_pack_1x1_with(t, PACK_MAX_KS)
}

/// Returns true when a decoupled multi-part `1×1` conv benefits from packing all parts' B panels once per
/// chunk block into L1D (`PackedB`).
#[inline]
pub(super) fn should_pack_1x1_multi(t: &MultiPartTask<'_>) -> bool {
    should_pack_1x1_multi_with(t, PACK_MAX_KS)
}

#[inline(always)]
pub(super) fn bmode_parts<'a>(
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

/// Shared `pack_chunks` and `pack_tail` generators for 256-bit (`NR = 24`) and 512-bit (`NR512 = 48`) panels.
macro_rules! define_pack_panel_fns {
    ($chunks_fn:ident, $tail_fn:ident, $feat:literal, $nr:expr, $lanes:literal, $vty:ty, $ld:ident, $st:ident) => {
        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn $chunks_fn(
            parts: impl Iterator<Item = (*const u32, usize)>,
            total_ks: usize,
            hw: usize,
            col0: usize,
            count: usize,
            dst: *mut u32,
        ) {
            let (stride, mut pg) = (total_ks * $nr, 0usize);
            // SAFETY: pointer bounds and vector alignment of `dst` guaranteed by caller.
            unsafe {
                for (base, g_cnt) in parts {
                    if g_cnt == 0 {
                        continue;
                    }
                    let mut src_p = base.add(col0);
                    for _ in 0..g_cnt {
                        let (mut sp, mut dp) = (src_p, dst.add(pg * $nr));
                        for _ in 0..count {
                            for v in 0..3 {
                                $st(dp.add($lanes * v) as *mut $vty, $ld(sp.add($lanes * v) as *const $vty));
                            }
                            (sp, dp) = (sp.wrapping_add($nr), dp.wrapping_add(stride));
                        }
                        (src_p, pg) = (src_p.wrapping_add(hw), pg + 1);
                    }
                }
            }
        }

        #[target_feature(enable = $feat)]
        #[inline]
        pub(super) unsafe fn $tail_fn<const VECS: usize>(
            parts: impl Iterator<Item = (*const u32, usize)>,
            hw: usize,
            col: usize,
            mut dp: *mut u32,
            dst_stride: usize,
        ) {
            // SAFETY: pointer bounds and vector alignment of `dp` guaranteed by caller.
            unsafe {
                for (base, g_cnt) in parts {
                    if g_cnt == 0 {
                        continue;
                    }
                    let mut sp = base.add(col);
                    for _ in 0..g_cnt {
                        for v in 0..VECS {
                            $st(dp.add($lanes * v) as *mut $vty, $ld(sp.add($lanes * v) as *const $vty));
                        }
                        (sp, dp) = (sp.wrapping_add(hw), dp.wrapping_add(dst_stride));
                    }
                }
            }
        }
    };
}
pub(super) use define_pack_panel_fns;

define_pack_panel_fns!(
    pack_chunks_24,
    pack_tail_vecs,
    "avx2",
    NR,
    8,
    __m256i,
    _mm256_loadu_si256,
    _mm256_store_si256
);

macro_rules! define_packed_1x1_isa {
    (mod $mod_name:ident, feature = $feat:literal, dp_mode = $dp_mode:ident, unroll4 = $unroll4:literal) => {
        pub(super) mod $mod_name {
            use super::*;
            const UNROLL4: bool = $unroll4;

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn k_loop_packed_regs<const VECS: usize>(
                ks: usize,
                a: *const i32,
                b_panel: *const u32,
            ) -> [[__m256i; 3]; 4] {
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
                }
                c
            }

            macro_rules! drive_packed {
                ($tc:expr, $total_ks:expr, $hw:expr, $parts_iter:expr, $prep_g:ident, $run_tile:ident) => {{
                    let cb_pack = (PACK_WORDS / ($total_ks * NR)).clamp(1, 16);
                    let mut packed = PackedB::uninit();
                    let full_end = ($tc.r_n / NR).min($tc.cb_end);
                    let mut c0 = $tc.cb_start;
                    while c0 < full_end {
                        let c1 = (c0 + cb_pack).min(full_end);
                        let count = c1 - c0;
                        pack_chunks_24($parts_iter, $total_ks, $hw, c0 * NR, count, packed.as_mut_ptr());
                        for g in $tc.ob_start..$tc.ob_end {
                            let grp = $prep_g!(g);
                            for i in 0..count {
                                $run_tile!(
                                    3,
                                    g,
                                    &grp,
                                    packed.as_ptr().add(i * $total_ks * NR),
                                    (c0 + i) * NR,
                                    NR
                                );
                            }
                        }
                        c0 = c1;
                    }
                    for chunk in full_end.max($tc.cb_start)..$tc.cb_end {
                        let col = chunk * NR;
                        let cols = NR.min($tc.r_n - col);
                        macro_rules! tail {
                            ($v:literal) => {{
                                pack_tail_vecs::<$v>($parts_iter, $hw, col, packed.as_mut_ptr(), NR);
                                for g in $tc.ob_start..$tc.ob_end {
                                    let grp = $prep_g!(g);
                                    $run_tile!($v, g, &grp, packed.as_ptr(), col, cols);
                                }
                            }};
                        }
                        dispatch_vecs!(cols, tail);
                    }
                }};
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
                let mut sc = Scratch256::new();
                macro_rules! prep_single {
                    ($g:expr) => {
                        (GroupEpi::single::<HAS_RES, OUT_U8>(t, $g), t.a.as_ptr().add($g * ks * MR))
                    };
                }
                macro_rules! run_single_tile {
                    ($v:literal, $_g:expr, $grp:expr, $bptr:expr, $col:expr, $cols:expr) => {{
                        let (ge, a_panel) = $grp;
                        let c = k_loop_packed_regs::<$v>(ks, *a_panel, $bptr);
                        ge.emit_contig_regs::<SILU, HAS_RES, OUT_U8, $v>(c, &mut sc, $col, $cols);
                    }};
                }
                // SAFETY: caller validated all buffer bounds, disjoint task ranges, and `should_pack_1x1(t)`.
                unsafe { drive_packed!(tc, ks, hw, parts.iter().copied(), prep_single, run_single_tile) };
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
                let (mut sc, mut tile_f32) = (Scratch256::new(), AlignedTileF32([[0.0; NR]; MR]));
                macro_rules! prep_multi {
                    ($g:expr) => {
                        GroupEpi::multi::<HAS_RES, OUT_U8>(tc, $g)
                    };
                }
                macro_rules! run_multi_tile {
                    ($v:literal, $g:expr, $ge:expr, $bptr:expr, $col:expr, $cols:expr) => {{
                        let (bptr, mut p_off) = ($bptr, 0usize);
                        for (pi, part) in t.parts.iter().enumerate() {
                            let c = k_loop_packed_regs::<$v>(
                                part.ks,
                                part.a.as_ptr().add($g * part.ks * MR),
                                bptr.add(p_off * NR),
                            );
                            store_tile_4x3!(_mm256_store_si256, __m256i, $v, sc.acc.0.as_mut_ptr(), c);
                            p_off += part.ks;
                            accum_part_f32_256::<$v>(&sc.acc, part, $g, pi, &mut tile_f32);
                        }
                        $ge.emit_contig::<SILU, HAS_RES, OUT_U8, $v, true>(
                            tile_f32.0.as_ptr() as *const f32,
                            &mut sc,
                            $col,
                            $cols,
                        );
                    }};
                }
                // SAFETY: caller validated all buffer bounds, disjoint task ranges, and `should_pack_1x1_multi(t)`.
                unsafe {
                    drive_packed!(
                        tc,
                        total_ks,
                        t.pointwise_hw,
                        t.parts.iter().map(|p| (p.b_base, p.ks)),
                        prep_multi,
                        run_multi_tile
                    )
                };
            }
        }
    };
}

define_packed_1x1_isa!(mod vnni_pack, feature = "avx2,fma,avxvnni", dp_mode = avxvnni, unroll4 = true);
define_packed_1x1_isa!(mod avx512vnni_pack, feature = "avx2,fma,avx512vnni,avx512vl", dp_mode = avx512vnni, unroll4 = true);
define_packed_1x1_isa!(mod avx2_pack, feature = "avx2,fma", dp_mode = avx2, unroll4 = false);
