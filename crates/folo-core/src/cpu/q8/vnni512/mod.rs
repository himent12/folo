//! 512-bit AVX-512 VNNI (`avx512f + avx512bw + avx512vl + avx512vnni`) int8 microkernels, bit-exact 16-lane
//! SiLU and epilogues, and fused `8 × 48` (24 ZMM accumulators) / `4 × 48` (`NR512 = 48`) tile-block,
//! L1-resident B-panel packed `1×1`, and rotating/shared `3×3` row-strip drivers.
//!
//! Pairing two adjacent C4 output channel groups (`g, g + 1`) into an `8 × 48` tile uses 24 ZMM accumulators +
//! 3 B-load ZMMs + 1 weight broadcast ZMM = 28 of the 32 AVX-512 ZMM registers (zero register spills), halving
//! B memory bandwidth vs `4 × 48` while staying bit-for-bit identical to [`super::kernel::kernel_scalar`] +
//! [`super::kernel::Epi::apply`].

#![cfg(target_arch = "x86_64")]

mod fused;
mod pack;
mod strip_3x3;

use std::arch::x86_64::*;

pub(super) use fused::{run_multi_part, run_single_part, run_stem_row};
pub(super) use strip_3x3::run_3x3_row;

use super::fused_epi::{AlignedTile, BMode, GroupEpi, PartSlice};
use super::kernel::{MR, NR, Tile};

/// Columns (output pixels) per 512-bit ZMM tile: three 16-lane ZMM registers (`2 * NR`).
pub(super) const NR512: usize = 48;

/// 64-byte aligned local `4 × 48` `i32` accumulator tile (768 bytes) for clean L1 store-forwarding.
#[repr(align(64))]
struct AlignedTile512([[i32; NR512]; MR]);

/// 64-byte aligned local `4 × 48` `f32` multi-part accumulator tile (768 bytes).
#[repr(align(64))]
struct AlignedTileF32_512([[f32; NR512]; MR]);

/// Reusable per-task stack buffers for 512-bit `4 × 48` and `8 × 48` tile drivers.
struct Scratch512 {
    acc: [AlignedTile512; 2],
    qw: [u32; NR512],
    fv: [[f32; NR512]; MR],
}

impl Scratch512 {
    #[inline(always)]
    fn new() -> Self {
        Self {
            acc: [AlignedTile512([[0; NR512]; MR]), AlignedTile512([[0; NR512]; MR])],
            qw: [0; NR512],
            fv: [[0.0; NR512]; MR],
        }
    }
}

/// Load `ZVECS` 512-bit vectors from `$bp` with `$load` ONCE and accumulate into `$groups` (`1` or `2`)
/// adjacent output channel groups (`4 × 48` = 12 ZMMs or `8 × 48` = 24 ZMMs, zero register spills).
macro_rules! load_and_dp_512_n {
    ($load:ident, $zvecs:expr, $groups:expr, $z:ident, $bp:expr, $ap:expr, $c:ident) => {{
        let bp = ($bp) as *const __m512i;
        let b0 = $load(bp);
        let b1 = if $zvecs >= 2 { $load(bp.add(1)) } else { $z };
        let b2 = if $zvecs >= 3 { $load(bp.add(2)) } else { $z };
        let ap_arr = $ap;
        for gi in 0..$groups {
            let mut cg = $c[gi];
            $crate::cpu::q8::fused_epi::dp_4x3!(avx512zmm, $zvecs, b0, b1, b2, ap_arr[gi], cg);
            $c[gi] = cg;
        }
    }};
}
use load_and_dp_512_n;

/// Wrap a 512-bit K-loop body with accumulator zero-init and 64-byte aligned tile stores.
macro_rules! run_k_512 {
    ($zvecs:expr, $groups:expr, $acc:expr, |$z:ident, $c:ident| $body:block) => {{
        let $z = _mm512_setzero_si512();
        let mut $c = [[[$z; 3]; 4]; $groups];
        $body
        for gi in 0..$groups {
            let cg = $c[gi];
            $crate::cpu::q8::fused_epi::store_tile_4x3!(
                _mm512_store_si512,
                __m512i,
                $zvecs,
                $acc[gi].0.as_mut_ptr(),
                cg
            );
        }
    }};
}
use run_k_512;

/// 8-column (1 YMM) EVEX `vpdpbusd` K-loop wrapper + per-step multiply-add for `GROUPS` (`1` or `2`) groups.
macro_rules! run_k_8 {
    ($groups:expr, $acc0:expr, $acc1:expr, |$c:ident| $body:block) => {{
        let mut $c = [[_mm256_setzero_si256(); 4]; $groups];
        $body
        for r in 0..4 {
            _mm256_store_si256($acc0.0[r].as_mut_ptr() as *mut __m256i, $c[0][r]);
            if $groups == 2 {
                _mm256_store_si256($acc1.0[r].as_mut_ptr() as *mut __m256i, $c[1][r]);
            }
        }
    }};
}
use run_k_8;

macro_rules! load_and_dp_8_n {
    ($load:ident, $groups:expr, $bp:expr, $ap:expr, $c:ident) => {{
        let b0 = $load(($bp) as *const __m256i);
        let ap_arr = $ap;
        for gi in 0..$groups {
            for r in 0..4 {
                $c[gi][r] = _mm256_dpbusd_epi32($c[gi][r], b0, _mm256_set1_epi32(*ap_arr[gi].add(r)));
            }
        }
    }};
}
use load_and_dp_8_n;

macro_rules! a_ptrs_n {
    ($a:expr, $g:expr, $ks:expr, $groups:ident) => {
        std::array::from_fn::<*const i32, $groups, _>(|gi| ($a).as_ptr().add(($g + gi) * $ks * MR))
    };
}
use a_ptrs_n;

/// Iterate output-group range `$start..$end` in `const $groups: usize = 2` pairs followed by a `1`-group tail.
macro_rules! for_og_groups {
    ($start:expr, $end:expr, |$g:ident, $groups:ident| $body:block) => {{
        let mut $g = $start;
        while $g + 2 <= $end {
            const $groups: usize = 2;
            $body
            $g += 2;
        }
        if $g < $end {
            const $groups: usize = 1;
            $body
        }
    }};
}
use for_og_groups;

/// Sweep a contiguous column span `c0..c1` using 48-, 32-, 16-column ZMM steps, then either `<= 8` (YMM) or
/// `9..=15` (1×ZMM) tail steps.
macro_rules! sweep_zmm_cols {
    ($c0:expr, $c1:expr, $on_z:ident, $on_8:ident) => {{
        let mut col = $c0;
        while col + $crate::cpu::q8::vnni512::NR512 <= $c1 {
            $on_z!(col, 3, $crate::cpu::q8::vnni512::NR512);
            col += $crate::cpu::q8::vnni512::NR512;
        }
        let mut rem = $c1 - col;
        if rem >= 32 {
            $on_z!(col, 2, 32);
            col += 32;
            rem -= 32;
        } else if rem >= 16 {
            $on_z!(col, 1, 16);
            col += 16;
            rem -= 16;
        }
        if rem > 0 {
            if rem <= 8 {
                $on_8!(col, rem);
            } else {
                $on_z!(col, 1, rem);
            }
        }
    }};
}
use sweep_zmm_cols;

/// Standalone `4 × 24` AVX-512 VNNI kernel using hybrid 1×ZMM (cols `0..16`) + 1×YMM (cols `16..24`) with
/// 2× K-unrolling (8 `vpdpbusd` and 2 B loads per K-step instead of 12 and 3).
///
/// # Safety
/// `a` points to `ks * MR` words; each `rows[p]` (`p < ks`) to at least `col + NR` words; the CPU supports
/// `avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn kernel_avx512vnni_zmm(
    ks: usize,
    a: *const i32,
    rows: *const *const u32,
    col: usize,
    acc: &mut Tile,
) {
    let (mut cz, mut cy) = ([_mm512_setzero_si512(); 4], [_mm256_setzero_si256(); 4]);
    macro_rules! step24 {
        ($p:expr) => {{
            let bp = (*rows.add($p)).add(col);
            let b0 = _mm512_loadu_si512(bp as *const __m512i);
            let b1 = _mm256_loadu_si256(bp.add(16) as *const __m256i);
            let ap = a.add(($p) * MR);
            for r in 0..4 {
                let w = _mm512_set1_epi32(*ap.add(r));
                cz[r] = _mm512_dpbusd_epi32(cz[r], b0, w);
                cy[r] = _mm256_dpbusd_epi32(cy[r], b1, _mm512_castsi512_si256(w));
            }
        }};
    }
    // SAFETY: caller guarantees `ks * MR` weights at `a` and `col + NR` readable words per row.
    unsafe {
        let mut p = 0;
        while p + 2 <= ks {
            step24!(p);
            step24!(p + 1);
            p += 2;
        }
        if p < ks {
            step24!(p);
        }
        for r in 0..4 {
            let dst = acc[r].as_mut_ptr();
            _mm512_storeu_si512(dst as *mut __m512i, cz[r]);
            _mm256_storeu_si256(dst.add(16) as *mut __m256i, cy[r]);
        }
    }
}

/// [`super::silu::silu_q8`] on 2 independent 16-lane ZMM vectors (32 floats), bit-identical to scalar.
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) fn silu_q8_avx512_x2(x: [__m512; 2]) -> [__m512; 2] {
    super::silu::impl_silu_x2!(
        x,
        set1_ps = _mm512_set1_ps,
        set1_epi32 = _mm512_set1_epi32,
        max_ps = _mm512_max_ps,
        mul_ps = _mm512_mul_ps,
        add_ps = _mm512_add_ps,
        sub_ps = _mm512_sub_ps,
        fmadd_ps = _mm512_fmadd_ps,
        fnmadd_ps = _mm512_fnmadd_ps,
        castps_si = _mm512_castps_si512,
        castsi_ps = _mm512_castsi512_ps,
        slli_epi32 = _mm512_slli_epi32,
        sub_epi32 = _mm512_sub_epi32
    )
}

/// Apply the 512-bit epilogue across `ZVECS` 16-pixel chunks (`16`, `32`, or `48` columns) from either `acc`
/// (`FROM_F32 = false`) or `tile` (`FROM_F32 = true`), writing `f32` outputs directly with row stride `f_stride`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_epi_512_raw<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const ZVECS: usize,
    const FROM_F32: bool,
>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    res_ptr: *const u32,
    q_dst: *mut u32,
    f_dst: *mut f32,
    f_stride: usize,
) {
    // SAFETY: `acc_ptr`/`tile_ptr` are 64-byte aligned `[MR][NR512]`; `ZVECS <= 3`; output/res pointers validated.
    unsafe {
        let load_row = |r: usize, off: usize| {
            if FROM_F32 {
                _mm512_add_ps(_mm512_load_ps(tile_ptr.add(r * NR512 + off)), _mm512_set1_ps(ge.bias[r]))
            } else {
                let av = _mm512_load_si512(acc_ptr.add(r * NR512 + off) as *const __m512i);
                _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(av, _mm512_set1_epi32(ge.corr[r]))),
                    _mm512_set1_ps(ge.scale[r]),
                    _mm512_set1_ps(ge.bias[r]),
                )
            }
        };
        let transpose =
            _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        let [z0, z1, z2, z3] = ge.zero.map(|z| z as i16);
        let z01 = _mm512_broadcast_i32x4(_mm_setr_epi16(z0, z0, z0, z0, z1, z1, z1, z1));
        let z23 = _mm512_broadcast_i32x4(_mm_setr_epi16(z2, z2, z2, z2, z3, z3, z3, z3));
        let (lo, hi, mask_ff) = (_mm512_set1_ps(-512.0), _mm512_set1_ps(512.0), _mm512_set1_epi32(0xFF));
        for k in 0..ZVECS {
            let off = 16 * k;
            let mut y = [load_row(0, off), load_row(1, off), load_row(2, off), load_row(3, off)];
            if SILU {
                [y[0], y[1]] = silu_q8_avx512_x2([y[0], y[1]]);
                [y[2], y[3]] = silu_q8_avx512_x2([y[2], y[3]]);
            }
            if HAS_RES {
                let w = _mm512_loadu_si512(res_ptr.add(off) as *const __m512i);
                let b = [
                    _mm512_and_si512(w, mask_ff),
                    _mm512_and_si512(_mm512_srli_epi32::<8>(w), mask_ff),
                    _mm512_and_si512(_mm512_srli_epi32::<16>(w), mask_ff),
                    _mm512_srli_epi32::<24>(w),
                ];
                for r in 0..4 {
                    y[r] = _mm512_fmadd_ps(
                        _mm512_set1_ps(ge.rs[r]),
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(b[r], _mm512_set1_epi32(ge.rz[r]))),
                        y[r],
                    );
                }
            }
            if OUT_U8 {
                let q = |r: usize| {
                    _mm512_cvtps_epi32(_mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(y[r], _mm512_set1_ps(ge.inv[r])), lo),
                        hi,
                    ))
                };
                let p01 = _mm512_adds_epi16(_mm512_packs_epi32(q(0), q(1)), z01);
                let p23 = _mm512_adds_epi16(_mm512_packs_epi32(q(2), q(3)), z23);
                _mm512_storeu_si512(
                    q_dst.add(off) as *mut __m512i,
                    _mm512_shuffle_epi8(_mm512_packus_epi16(p01, p23), transpose),
                );
            } else {
                for (r, &yr) in y.iter().enumerate() {
                    _mm512_storeu_ps(f_dst.add(r * f_stride + off), yr);
                }
            }
        }
    }
}

/// Emit a contiguous `len`-column (`1 <= len <= ZVECS * 16`) 512-bit tile from `acc_ptr`/`tile_ptr` into
/// `ge`'s planes, writing directly when `len == ZVECS * 16` and via `(qw, fv)` otherwise.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn emit_contig_512_raw<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const ZVECS: usize,
    const FROM_F32: bool,
>(
    ge: &GroupEpi,
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    (qw, fv): (&mut [u32; NR512], &mut [[f32; NR512]; MR]),
    off: usize,
    len: usize,
) {
    // SAFETY: caller guarantees `off + len` is within `ge`'s planes and `acc_ptr`/`tile_ptr` is 64-byte aligned.
    unsafe {
        ge.emit_contig_w::<HAS_RES, OUT_U8, NR512>(
            (qw, fv),
            off,
            len,
            ZVECS * 16,
            |rp, q_dst, f_dst, f_stride| {
                apply_epi_512_raw::<SILU, HAS_RES, OUT_U8, ZVECS, FROM_F32>(
                    acc_ptr, tile_ptr, ge, rp, q_dst, f_dst, f_stride,
                );
            },
        );
    }
}

/// Emit `GROUPS` (`1` or `2`) contiguous `len`-column (`1 <= len <= ZVECS * 16`) 512-bit tiles from
/// `sc.acc[0..GROUPS]` / `tiles[0..GROUPS]` into output planes.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn emit_contig_512_n<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const ZVECS: usize,
    const FROM_F32: bool,
    const GROUPS: usize,
>(
    ges: &[GroupEpi; GROUPS],
    tiles: [*const f32; GROUPS],
    sc: &mut Scratch512,
    off: usize,
    len: usize,
) {
    let acc_ptrs = [sc.acc[0].0.as_ptr() as *const i32, sc.acc[1].0.as_ptr() as *const i32];
    // SAFETY: forwarded from caller; `GROUPS <= 2`.
    unsafe {
        for gi in 0..GROUPS {
            emit_contig_512_raw::<SILU, HAS_RES, OUT_U8, ZVECS, FROM_F32>(
                &ges[gi],
                acc_ptrs[gi],
                tiles[gi],
                (&mut sc.qw, &mut sc.fv),
                off,
                len,
            );
        }
    }
}

/// Emit `GROUPS` (`1` or `2`) adjacent output groups from `sc24.acc` (and `acc1` when `GROUPS == 2`) for a
/// narrow `1..=8` column tail.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn emit_contig_8_n<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool, const GROUPS: usize>(
    ges: &[GroupEpi; GROUPS],
    sc24: &mut super::fused_epi::Scratch256,
    acc1: &AlignedTile,
    off: usize,
    len: usize,
) {
    // SAFETY: caller guarantees `off + len` is inside `ges` planes and `len <= 8`.
    unsafe {
        ges[0].emit_contig::<SILU, HAS_RES, OUT_U8, 1, false>(std::ptr::null(), sc24, off, len);
        if GROUPS == 2 {
            let acc1_ptr = acc1.0.as_ptr() as *const i32;
            ges[1].emit_contig_w::<HAS_RES, OUT_U8, NR>(
                (&mut sc24.qw, &mut sc24.fv),
                off,
                len,
                8,
                |rp, q_dst, f_dst, f_stride| {
                    super::fused_epi::apply_epi_256_raw::<SILU, HAS_RES, OUT_U8, 1, false, true>(
                        acc1_ptr,
                        std::ptr::null(),
                        &ges[1],
                        (rp, q_dst, f_dst, f_stride),
                    );
                },
            );
        }
    }
}

/// Fold one part's finished 64-byte-aligned 512-bit `i32` tile into `tile512` (`pi == 0` overwrites).
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn accum_part_f32_512<const ZVECS: usize>(
    acc512: &AlignedTile512,
    part: &PartSlice<'_>,
    g: usize,
    pi: usize,
    tile512: &mut AlignedTileF32_512,
) {
    let zf = _mm512_setzero_ps();
    // SAFETY: `acc512.0` and `tile512.0` are 64-byte aligned `[MR][NR512]`; `ZVECS <= 3`.
    unsafe {
        for r in 0..MR {
            let (vc, vs) = (_mm512_set1_epi32(part.corr[4 * g + r]), _mm512_set1_ps(part.scale[4 * g + r]));
            for k in 0..ZVECS {
                let off = 16 * k;
                let av = _mm512_load_si512(acc512.0[r].as_ptr().add(off) as *const __m512i);
                let cur = if pi == 0 { zf } else { _mm512_load_ps(tile512.0[r].as_ptr().add(off)) };
                _mm512_store_ps(
                    tile512.0[r].as_mut_ptr().add(off),
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(av, vc)), vs, cur),
                );
            }
        }
    }
}

/// Direct `1×1` K-loop over `GROUPS` (`1` = `4 × 48` or `2` = `8 × 48`) adjacent output groups.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_1x1_parts_512<const ZVECS: usize, const GROUPS: usize>(
    parts: &[(*const u32, usize)],
    hw: usize,
    mut ap: [*const i32; GROUPS],
    col: usize,
    acc: &mut [AlignedTile512; 2],
) {
    // SAFETY: caller guarantees each part `(base, g_cnt)` has `g_cnt` planes of stride `hw` with
    // `col + ZVECS * 16` readable words, and each `ap[gi]` holds `sum(g_cnt) * MR` words.
    unsafe {
        run_k_512!(ZVECS, GROUPS, acc, |z, c| {
            let hw2 = hw.wrapping_mul(2);
            for &(base, g_cnt) in parts {
                if g_cnt == 0 {
                    continue;
                }
                let (mut bp, mut p) = (base.add(col), 0);
                while p + 2 <= g_cnt {
                    load_and_dp_512_n!(_mm512_loadu_si512, ZVECS, GROUPS, z, bp, ap, c);
                    load_and_dp_512_n!(
                        _mm512_loadu_si512,
                        ZVECS,
                        GROUPS,
                        z,
                        bp.add(hw),
                        ap.map(|a| a.add(MR)),
                        c
                    );
                    bp = bp.wrapping_add(hw2);
                    ap = ap.map(|a| a.wrapping_add(2 * MR));
                    p += 2;
                }
                if p < g_cnt {
                    load_and_dp_512_n!(_mm512_loadu_si512, ZVECS, GROUPS, z, bp, ap, c);
                    ap = ap.map(|a| a.wrapping_add(MR));
                }
            }
        });
    }
}

/// Row-pointer K-loop over `GROUPS` (`1` = `4 × 48` or `2` = `8 × 48`) adjacent output groups.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_rows_512<const ZVECS: usize, const GROUPS: usize>(
    ks: usize,
    a: [*const i32; GROUPS],
    rows: *const *const u32,
    col: usize,
    acc: &mut [AlignedTile512; 2],
) {
    // SAFETY: caller guarantees `ks * MR` weights per group and `col + ZVECS * 16` readable words per row.
    unsafe {
        run_k_512!(ZVECS, GROUPS, acc, |z, c| {
            macro_rules! step {
                ($p:expr) => {
                    load_and_dp_512_n!(
                        _mm512_loadu_si512,
                        ZVECS,
                        GROUPS,
                        z,
                        (*rows.add($p)).add(col),
                        a.map(|ap| ap.add(($p) * MR)),
                        c
                    )
                };
            }
            let mut p = 0;
            while p + 2 <= ks {
                step!(p);
                step!(p + 1);
                p += 2;
            }
            if p < ks {
                step!(p);
            }
        });
    }
}

/// 8-column (1 YMM) EVEX `vpdpbusd` K-loop over `GROUPS` (`1` or `2`) groups for narrow `1..=8` tails.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_bmode_8<const GROUPS: usize>(
    b_mode: BMode<'_>,
    ks: usize,
    a: [*const i32; GROUPS],
    rows: *const *const u32,
    col: usize,
    (acc0, acc1): (&mut AlignedTile, &mut AlignedTile),
) {
    // SAFETY: caller guarantees `col + 8` readable words in B and `ks * MR` weights per group.
    unsafe {
        run_k_8!(GROUPS, acc0, acc1, |c| {
            if matches!(b_mode, BMode::Rows) {
                for p in 0..ks {
                    load_and_dp_8_n!(
                        _mm256_loadu_si256,
                        GROUPS,
                        (*rows.add(p)).add(col),
                        a.map(|ap| ap.add(p * MR)),
                        c
                    );
                }
            } else {
                let mut slot = [(std::ptr::null(), 0); 1];
                let (parts, hw) = super::fused_pack::bmode_parts(b_mode, ks, &mut slot);
                let mut ap = a;
                for &(base, g_cnt) in parts {
                    if g_cnt > 0 {
                        let mut bp = base.add(col);
                        for _ in 0..g_cnt {
                            load_and_dp_8_n!(_mm256_loadu_si256, GROUPS, bp, ap, c);
                            bp = bp.wrapping_add(hw);
                            ap = ap.map(|p| p.wrapping_add(MR));
                        }
                    }
                }
            }
        });
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn k_loop_bmode_512<const ZVECS: usize, const GROUPS: usize>(
    b_mode: BMode<'_>,
    ks: usize,
    a: [*const i32; GROUPS],
    rows: *const *const u32,
    col: usize,
    acc: &mut [AlignedTile512; 2],
) {
    // SAFETY: forwarded from caller.
    unsafe {
        match b_mode {
            BMode::Pointwise1x1 { base, hw } => {
                k_loop_1x1_parts_512::<ZVECS, GROUPS>(&[(base, ks)], hw, a, col, acc)
            }
            BMode::Pointwise1x1Parts { parts, hw } => {
                k_loop_1x1_parts_512::<ZVECS, GROUPS>(parts, hw, a, col, acc)
            }
            BMode::Rows => k_loop_rows_512::<ZVECS, GROUPS>(ks, a, rows, col, acc),
        }
    }
}
