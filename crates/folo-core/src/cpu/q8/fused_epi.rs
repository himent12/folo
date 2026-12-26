//! Shared types, x86-64 dot-product / dispatch macros, and zero-spill AVX2+FMA epilogue helpers for the fused
//! x86-64 `q8` tile drivers (`super::fused`, `super::fused_pack`, `super::fused_3x3`, `super::vnni512`, and
//! `super::kernel`).

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use super::conv::GroupGrid;
use super::fused_3x3::Conv3x3Params;
use super::kernel::{
    Epi, MR, NR, Out, Tile, TileF32, uses_avx_vnni, uses_avx2, uses_avx512_vnni, uses_avx512_vnni_zmm,
};
use super::silu::silu_q8_avx2_x2;

/// Maximum number of concatenated input parts handled by [`BMode::Pointwise1x1Parts`] with zero heap
/// allocations and zero pointer-table loads.
pub(super) const MAX_INLINE_1X1_PARTS: usize = 8;

/// Fast-path B addressing mode for a single-part conv K-loop.
#[derive(Clone, Copy)]
pub(super) enum BMode<'a> {
    Rows,
    Pointwise1x1 { base: *const u32, hw: usize },
    Pointwise1x1Parts { parts: &'a [(*const u32, usize)], hw: usize },
}

/// Active fused x86-64 ISA tier (requires AVX2 + FMA for the fused epilogue).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FusedIsa {
    Avx512Vnni512,
    AvxVnni,
    Avx512Vnni,
    Avx2,
}

/// Returns the active fused x86-64 ISA if AVX2 + FMA are enabled (`FOLO_Q8_SCALAR` not set).
#[inline]
pub(super) fn active_isa() -> Option<FusedIsa> {
    if !uses_avx2() {
        return None;
    }
    Some(if uses_avx512_vnni_zmm() {
        FusedIsa::Avx512Vnni512
    } else if uses_avx_vnni() {
        FusedIsa::AvxVnni
    } else if uses_avx512_vnni() {
        FusedIsa::Avx512Vnni
    } else {
        FusedIsa::Avx2
    })
}

/// Fields shared by [`SinglePartTask`] and [`MultiPartTask`].
pub(super) struct TaskCommon<'a> {
    pub bias: &'a [f32],
    pub rows: &'a [*const u32],
    pub r_n: usize,
    pub wq: usize,
    pub oh: usize,
    pub ow: usize,
    pub silu: bool,
    pub is_u8: bool,
    pub group_out: &'a [GroupGrid],
    pub group_res: &'a [GroupGrid],
    pub res_img_ptr: *const u32,
    pub q_img_ptr: *mut u32,
    pub f_img_ptr: *mut f32,
    pub cb_start: usize,
    pub cb_end: usize,
    pub ob_start: usize,
    pub ob_end: usize,
}

/// Read-only parameters for one single-part fused task.
pub(super) struct SinglePartTask<'a> {
    pub c: TaskCommon<'a>,
    pub ks: usize,
    pub a: &'a [i32],
    pub corr: &'a [i32],
    pub scale: &'a [f32],
    pub b_mode: BMode<'a>,
}

/// Read-only parameters for one part inside a decoupled multi-part fused task.
pub(super) struct PartSlice<'a> {
    pub ks: usize,
    pub row_offset: usize,
    pub a: &'a [i32],
    pub corr: &'a [i32],
    pub scale: &'a [f32],
    pub b_base: *const u32,
}

/// Read-only parameters for one decoupled multi-part fused task.
pub(super) struct MultiPartTask<'a> {
    pub c: TaskCommon<'a>,
    pub parts: &'a [PartSlice<'a>],
    pub pointwise_hw: usize,
}

/// Read-only parameters for one direct `u8` stem output row (`ks = 9` for `3×3 s2` RGB0 or `ks = 3` for `SPD12 + 1×1`).
pub(super) struct StemRowArgs<'a> {
    pub a: &'a [i32],
    pub corr: Option<&'a [i32]>,
    pub scale: &'a [f32],
    pub bias: &'a [f32],
    pub og: usize,
    pub ow: usize,
    pub ohw: usize,
    pub img: usize,
    pub oy: usize,
    pub silu: bool,
    pub is_u8: bool,
    pub row_ptrs: &'a [*const u32],
    pub group_out: &'a [GroupGrid],
    pub qptr: *mut u32,
    pub fptr: *mut f32,
}

#[repr(align(32))]
pub(super) struct AlignedTile(pub Tile);

#[repr(align(32))]
pub(super) struct AlignedTileF32(pub TileF32);

/// Reusable per-task stack buffers for 256-bit tile drivers.
pub(super) struct Scratch256 {
    pub acc: AlignedTile,
    pub qw: [u32; NR],
    pub fv: [[f32; NR]; MR],
}

impl Scratch256 {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self { acc: AlignedTile([[0; NR]; MR]), qw: [0; NR], fv: [[0.0; NR]; MR] }
    }
}

/// Monomorphize an 8-way `(SILU, HAS_RES, OUT_U8)` dispatch onto a const-generic function.
macro_rules! dispatch_epi8 {
    ($silu:expr, $has_res:expr, $is_u8:expr => $func:ident $(; pre = [$($pre:tt),+])? ; ($($arg:expr),* $(,)?)) => {
        match ($silu, $has_res, $is_u8) {
            (true, false, true) => $func::<$($($pre,)+)? true, false, true>($($arg),*),
            (false, false, true) => $func::<$($($pre,)+)? false, false, true>($($arg),*),
            (true, true, true) => $func::<$($($pre,)+)? true, true, true>($($arg),*),
            (false, true, true) => $func::<$($($pre,)+)? false, true, true>($($arg),*),
            (true, false, false) => $func::<$($($pre,)+)? true, false, false>($($arg),*),
            (false, false, false) => $func::<$($($pre,)+)? false, false, false>($($arg),*),
            (true, true, false) => $func::<$($($pre,)+)? true, true, false>($($arg),*),
            (false, true, false) => $func::<$($($pre,)+)? false, true, false>($($arg),*),
        }
    };
}
pub(super) use dispatch_epi8;

/// Monomorphize a 4-way `(SILU, OUT_U8)` dispatch onto a const-generic function.
macro_rules! dispatch_epi4 {
    ($silu:expr, $is_u8:expr => $func:ident ; ($($arg:expr),* $(,)?)) => {
        match ($silu, $is_u8) {
            (true, true) => $func::<true, true>($($arg),*),
            (false, true) => $func::<false, true>($($arg),*),
            (true, false) => $func::<true, false>($($arg),*),
            (false, false) => $func::<false, false>($($arg),*),
        }
    };
}
pub(super) use dispatch_epi4;

/// Dispatch `cols` (`1..=24`) to a `VECS ∈ {1, 2, 3}` macro arm.
macro_rules! dispatch_vecs {
    ($cols:expr, $m:ident) => {
        if $cols <= 8 {
            $m!(1);
        } else if $cols <= 16 {
            $m!(2);
        } else {
            $m!(3);
        }
    };
}
pub(super) use dispatch_vecs;

/// 4-row × `1..=3`-vector int8 dot-product step across AVX-VNNI, AVX-512 VNNI (256-bit VL & 512-bit ZMM),
/// and exact AVX2 (`vpmaddwd`), accumulating into `c: [[vec; 3]; 4]`.
macro_rules! dp_4x3 {
    (avxvnni, $vecs:expr, $b0:ident, $b1:ident, $b2:ident, $ap:expr, $c:ident) => {{
        if $vecs == 3 {
            // A full tile uses every YMM register. LLVM interleaves loads from the
            // next tap with this one's broadcasts, spilling inputs in the hot loop.
            // Reuse one register for all four weights. Force VEX encoding because
            // AVX-VNNI does not imply AVX-512 VNNI.
            // SAFETY: the caller checked AVX-VNNI and guarantees four readable
            // i32s at `$ap`. Only the declared registers and these weights are used.
            std::arch::asm!(
                "vpbroadcastd {w}, dword ptr [{a}]",
                "{{vex}} vpdpbusd {c00}, {b0}, {w}",
                "{{vex}} vpdpbusd {c01}, {b1}, {w}",
                "{{vex}} vpdpbusd {c02}, {b2}, {w}",
                "vpbroadcastd {w}, dword ptr [{a} + 4]",
                "{{vex}} vpdpbusd {c10}, {b0}, {w}",
                "{{vex}} vpdpbusd {c11}, {b1}, {w}",
                "{{vex}} vpdpbusd {c12}, {b2}, {w}",
                "vpbroadcastd {w}, dword ptr [{a} + 8]",
                "{{vex}} vpdpbusd {c20}, {b0}, {w}",
                "{{vex}} vpdpbusd {c21}, {b1}, {w}",
                "{{vex}} vpdpbusd {c22}, {b2}, {w}",
                "vpbroadcastd {w}, dword ptr [{a} + 12]",
                "{{vex}} vpdpbusd {c30}, {b0}, {w}",
                "{{vex}} vpdpbusd {c31}, {b1}, {w}",
                "{{vex}} vpdpbusd {c32}, {b2}, {w}",
                a = in(reg) $ap,
                b0 = in(ymm_reg) $b0, b1 = in(ymm_reg) $b1, b2 = in(ymm_reg) $b2,
                w = out(ymm_reg) _,
                c00 = inout(ymm_reg) $c[0][0],
                c01 = inout(ymm_reg) $c[0][1],
                c02 = inout(ymm_reg) $c[0][2],
                c10 = inout(ymm_reg) $c[1][0],
                c11 = inout(ymm_reg) $c[1][1],
                c12 = inout(ymm_reg) $c[1][2],
                c20 = inout(ymm_reg) $c[2][0],
                c21 = inout(ymm_reg) $c[2][1],
                c22 = inout(ymm_reg) $c[2][2],
                c30 = inout(ymm_reg) $c[3][0],
                c31 = inout(ymm_reg) $c[3][1],
                c32 = inout(ymm_reg) $c[3][2],
                options(pure, readonly, nostack, preserves_flags),
            );
        } else {
            $crate::cpu::q8::fused_epi::dp_4x3!(
                @vnni _mm256_set1_epi32, _mm256_dpbusd_avx_epi32, $vecs, $b0, $b1, $b2, $ap, $c
            );
        }
    }};
    (avx512vnni, $($rest:tt)*) => {
        $crate::cpu::q8::fused_epi::dp_4x3!(@vnni _mm256_set1_epi32, _mm256_dpbusd_epi32, $($rest)*);
    };
    (avx512zmm, $($rest:tt)*) => {
        $crate::cpu::q8::fused_epi::dp_4x3!(@vnni _mm512_set1_epi32, _mm512_dpbusd_epi32, $($rest)*);
    };
    (@vnni $set1:ident, $dp:ident, $vecs:expr, $b0:ident, $b1:ident, $b2:ident, $ap:expr, $c:ident) => {{
        let ap_ptr = $ap;
        macro_rules! __dp_row {
            ($r:literal) => {
                let w = $set1(*ap_ptr.add($r));
                $c[$r][0] = $dp($c[$r][0], $b0, w);
                if $vecs >= 2 { $c[$r][1] = $dp($c[$r][1], $b1, w); }
                if $vecs >= 3 { $c[$r][2] = $dp($c[$r][2], $b2, w); }
            };
        }
        __dp_row!(0);
        __dp_row!(1);
        __dp_row!(2);
        __dp_row!(3);
    }};
    (avx2, $vecs:expr, $b0:ident, $b1:ident, $b2:ident, $ap:expr, $c:ident) => {{
        let (ap_ptr, m_ff) = ($ap, _mm256_set1_epi16(0x00FF));
        // Broadcast first. Each i16 now holds two signed weight bytes.
        // Shift the even byte into the sign position before extending it.
        let w = [0, 1, 2, 3].map(|r| {
            let pair = _mm256_set1_epi32(*ap_ptr.add(r));
            (_mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(pair)), _mm256_srai_epi16::<8>(pair))
        });
        macro_rules! __col_step {
            ($b:expr, $j:literal) => {
                let (b_ev, b_od) = (_mm256_and_si256($b, m_ff), _mm256_srli_epi16::<8>($b));
                macro_rules! __row {
                    ($r:literal) => {
                        $c[$r][$j] = _mm256_add_epi32($c[$r][$j], _mm256_madd_epi16(b_ev, w[$r].0));
                        $c[$r][$j] = _mm256_add_epi32($c[$r][$j], _mm256_madd_epi16(b_od, w[$r].1));
                    };
                }
                __row!(0);
                __row!(1);
                __row!(2);
                __row!(3);
            };
        }
        __col_step!($b0, 0);
        if $vecs >= 2 { __col_step!($b1, 1); }
        if $vecs >= 3 { __col_step!($b2, 2); }
    }};
}
pub(super) use dp_4x3;

/// Load `1..=3` 256-bit vectors from `$bp` with `$load` and accumulate into `c: [[__m256i; 3]; 4]`.
macro_rules! load_and_dp_256 {
    ($dp_mode:ident, $load:ident, $vecs:expr, $z:ident, $bp:expr, $ap:expr, $c:ident) => {{
        let bp = ($bp) as *const __m256i;
        let b0 = $load(bp);
        let b1 = if $vecs >= 2 { $load(bp.add(1)) } else { $z };
        let b2 = if $vecs >= 3 { $load(bp.add(2)) } else { $z };
        $crate::cpu::q8::fused_epi::dp_4x3!($dp_mode, $vecs, b0, b1, b2, $ap, $c);
    }};
}
pub(super) use load_and_dp_256;

/// Store a 4-row × `1..=3`-vector accumulator tile `c: [[vec; 3]; 4]` into `dst` (stride 3 vectors per row).
macro_rules! store_tile_4x3 {
    ($store:ident, $ty:ty, $vecs:expr, $dst:expr, $c:ident) => {{
        let out = ($dst) as *mut $ty;
        macro_rules! __st_row {
            ($r:literal) => {
                $store(out.add($r * 3), $c[$r][0]);
                if $vecs >= 2 {
                    $store(out.add($r * 3 + 1), $c[$r][1]);
                }
                if $vecs >= 3 {
                    $store(out.add($r * 3 + 2), $c[$r][2]);
                }
            };
        }
        __st_row!(0);
        __st_row!(1);
        __st_row!(2);
        __st_row!(3);
    }};
}
pub(super) use store_tile_4x3;

#[inline(always)]
fn walk_noncontiguous(
    cols: usize,
    (mut oy, mut ox): (usize, usize),
    (oh, ow, wq): (usize, usize, usize),
    mut visit: impl FnMut(usize, usize, usize),
) {
    let mut j = 0;
    while j < cols && oy < oh {
        if ox < ow {
            let take = (ow - ox).min(cols - j);
            visit(j, oy * ow + ox, take);
            (j, ox) = (j + take, ox + take);
        }
        let pad_rem = wq - ox;
        if pad_rem >= cols - j {
            break;
        }
        (j, oy, ox) = (j + pad_rem, oy + 1, 0);
    }
}

/// Per-output-group epilogue metadata and output/residual plane pointers, hoisted outside column loops.
#[derive(Clone, Copy)]
pub(super) struct GroupEpi {
    pub corr: [i32; MR],
    pub scale: [f32; MR],
    pub bias: [f32; MR],
    pub inv: [f32; MR],
    pub zero: [i32; MR],
    pub rs: [f32; MR],
    pub rz: [i32; MR],
    pub res_plane: *const u32,
    pub q_plane: *mut u32,
    pub f_base: *mut f32,
    pub ohw: usize,
}

impl GroupEpi {
    #[inline(always)]
    unsafe fn build<const HAS_RES: bool, const OUT_U8: bool>(
        g: usize,
        (corr, scale, bias): ([i32; MR], [f32; MR], &[f32]),
        (group_out, group_res): (&[GroupGrid], &[GroupGrid]),
        (res_img_ptr, q_img_ptr, f_img_ptr): (*const u32, *mut u32, *mut f32),
        (plane_stride, ohw): (usize, usize),
    ) -> Self {
        let (inv, zero) = if OUT_U8 { group_out[g] } else { ([0.0; MR], [0; MR]) };
        let (rs, rz) = if HAS_RES { group_res[g] } else { ([0.0; MR], [0; MR]) };
        // SAFETY: pointer offsets validated by caller when the corresponding const flag is true.
        unsafe {
            Self {
                corr,
                scale,
                bias: bias[4 * g..4 * g + 4].try_into().unwrap(),
                inv,
                zero,
                rs,
                rz,
                ohw,
                res_plane: if HAS_RES { res_img_ptr.add(g * plane_stride) } else { std::ptr::null() },
                q_plane: if OUT_U8 { q_img_ptr.add(g * plane_stride) } else { std::ptr::null_mut() },
                f_base: if !OUT_U8 { f_img_ptr.add(4 * g * plane_stride) } else { std::ptr::null_mut() },
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn single<const HAS_RES: bool, const OUT_U8: bool>(
        t: &SinglePartTask<'_>,
        g: usize,
    ) -> Self {
        let (c, ohw) = (&t.c, t.c.oh * t.c.ow);
        let (corr, scale) =
            (t.corr[4 * g..4 * g + 4].try_into().unwrap(), t.scale[4 * g..4 * g + 4].try_into().unwrap());
        // SAFETY: forwarded from caller.
        unsafe {
            Self::build::<HAS_RES, OUT_U8>(
                g,
                (corr, scale, c.bias),
                (c.group_out, c.group_res),
                (c.res_img_ptr, c.q_img_ptr, c.f_img_ptr),
                (ohw, ohw),
            )
        }
    }

    #[inline(always)]
    pub(super) unsafe fn multi<const HAS_RES: bool, const OUT_U8: bool>(
        c: &TaskCommon<'_>,
        g: usize,
    ) -> Self {
        let ohw = c.oh * c.ow;
        // SAFETY: forwarded from caller.
        unsafe {
            Self::build::<HAS_RES, OUT_U8>(
                g,
                ([0; MR], [0.0; MR], c.bias),
                (c.group_out, c.group_res),
                (c.res_img_ptr, c.q_img_ptr, c.f_img_ptr),
                (ohw, ohw),
            )
        }
    }

    #[inline(always)]
    pub(super) unsafe fn for_3x3<const HAS_RES: bool, const OUT_U8: bool>(
        p: &Conv3x3Params<'_>,
        img: usize,
        g: usize,
    ) -> Self {
        let ohw = p.oh * p.ow;
        let ptrs = (
            p.res_view
                .as_ref()
                .map_or(std::ptr::null(), |rv| rv.data[rv.offset + img * rv.img_stride..].as_ptr()),
            if OUT_U8 { p.qptr.at(img * p.og * ohw) } else { std::ptr::null_mut() },
            if !OUT_U8 { p.fptr.at(img * p.og * 4 * ohw) } else { std::ptr::null_mut() },
        );
        let (corr, scale) =
            (p.corr[4 * g..4 * g + 4].try_into().unwrap(), p.scale[4 * g..4 * g + 4].try_into().unwrap());
        // SAFETY: forwarded from caller.
        unsafe {
            Self::build::<HAS_RES, OUT_U8>(
                g,
                (corr, scale, p.bias),
                (p.group_out, p.group_res),
                ptrs,
                (ohw, ohw),
            )
        }
    }

    #[inline(always)]
    pub(super) unsafe fn stem<const OUT_U8: bool>(s: &StemRowArgs<'_>, g: usize) -> Self {
        // SAFETY: pointer offsets validated by caller.
        unsafe {
            let q = if OUT_U8 {
                s.qptr.add((s.img * s.og + g) * s.ohw + s.oy * s.ow)
            } else {
                std::ptr::null_mut()
            };
            let f = if !OUT_U8 {
                s.fptr.add((s.img * s.og * 4 + 4 * g) * s.ohw + s.oy * s.ow)
            } else {
                std::ptr::null_mut()
            };
            let corr = s.corr.map_or([0; MR], |c| c[4 * g..4 * g + 4].try_into().unwrap());
            let scale = s.scale[4 * g..4 * g + 4].try_into().unwrap();
            Self::build::<false, OUT_U8>(
                g,
                (corr, scale, s.bias),
                (s.group_out, &[]),
                (std::ptr::null(), q, f),
                (0, s.ohw),
            )
        }
    }

    #[inline(always)]
    pub(super) fn from_epi<const HAS_RES: bool, const OUT_U8: bool>(epi: &Epi<'_>) -> Self {
        let (inv, zero) = match epi.out {
            Out::U8 { inv, zero } if OUT_U8 => (*inv, *zero),
            _ => ([0.0; MR], [0; MR]),
        };
        let (rs, rz) = match epi.res {
            Some((rs, rz)) if HAS_RES => (*rs, *rz),
            _ => ([0.0; MR], [0; MR]),
        };
        Self {
            corr: *epi.corr,
            scale: *epi.scale,
            bias: *epi.bias,
            inv,
            zero,
            rs,
            rz,
            res_plane: std::ptr::null(),
            q_plane: std::ptr::null_mut(),
            f_base: std::ptr::null_mut(),
            ohw: NR,
        }
    }

    #[inline(always)]
    pub(super) unsafe fn emit_body_w<const HAS_RES: bool, const OUT_U8: bool, const W: usize>(
        &self,
        (direct, direct_off): (bool, usize),
        (qw, fv): (&mut [u32; W], &mut [[f32; W]; MR]),
        apply: impl FnOnce(*const u32, *mut u32, *mut f32, usize),
        load_res: impl FnOnce(&mut [u32; W]),
        store_u8: impl FnOnce(&[u32; W]),
        store_f32: impl FnOnce(&[[f32; W]; MR]),
    ) {
        let mut resw: [u32; W];
        // SAFETY: pointer bounds validated by caller.
        unsafe {
            let res_ptr = if HAS_RES {
                if direct {
                    self.res_plane.add(direct_off)
                } else {
                    resw = [0; W];
                    load_res(&mut resw);
                    resw.as_ptr()
                }
            } else {
                std::ptr::null()
            };
            let q_dst = if OUT_U8 {
                if direct { self.q_plane.add(direct_off) } else { qw.as_mut_ptr() }
            } else {
                std::ptr::null_mut()
            };
            let (f_dst, f_stride) = if !OUT_U8 {
                if direct {
                    (self.f_base.add(direct_off), self.ohw)
                } else {
                    (fv.as_mut_ptr() as *mut f32, W)
                }
            } else {
                (std::ptr::null_mut(), 0)
            };
            apply(res_ptr, q_dst, f_dst, f_stride);
            if !direct {
                if OUT_U8 {
                    store_u8(qw)
                } else {
                    store_f32(fv)
                };
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn emit_contig_w<const HAS_RES: bool, const OUT_U8: bool, const W: usize>(
        &self,
        (qw, fv): (&mut [u32; W], &mut [[f32; W]; MR]),
        off: usize,
        cols: usize,
        full_cols: usize,
        apply: impl FnOnce(*const u32, *mut u32, *mut f32, usize),
    ) {
        // SAFETY: caller guarantees `off + cols` is inside planes.
        unsafe {
            self.emit_body_w::<HAS_RES, OUT_U8, W>(
                (cols == full_cols, off),
                (qw, fv),
                apply,
                |resw| std::ptr::copy_nonoverlapping(self.res_plane.add(off), resw.as_mut_ptr(), cols),
                |q| std::ptr::copy_nonoverlapping(q.as_ptr(), self.q_plane.add(off), cols),
                |f| {
                    for (rr, row) in f.iter().enumerate() {
                        std::ptr::copy_nonoverlapping(
                            row.as_ptr(),
                            self.f_base.add(rr * self.ohw + off),
                            cols,
                        );
                    }
                },
            );
        }
    }

    /// Emit a contiguous `cols`-column tile (`1 <= cols <= VECS * 8`) directly from register-resident
    /// `i32` accumulators `c` into output planes, skipping the `AlignedTile` stack store/reload round-trip.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn emit_contig_regs<
        const SILU: bool,
        const HAS_RES: bool,
        const OUT_U8: bool,
        const VECS: usize,
    >(
        &self,
        c: [[__m256i; 3]; 4],
        sc: &mut Scratch256,
        off: usize,
        cols: usize,
    ) {
        // SAFETY: caller guarantees `off + cols` is inside planes and `VECS <= 3`.
        unsafe {
            self.emit_contig_w::<HAS_RES, OUT_U8, NR>(
                (&mut sc.qw, &mut sc.fv),
                off,
                cols,
                VECS * 8,
                |rp, q_dst, f_dst, f_stride| {
                    apply_epi_256_regs::<SILU, HAS_RES, OUT_U8, VECS>(c, self, (rp, q_dst, f_dst, f_stride));
                },
            );
        }
    }

    /// Emit a contiguous `cols`-column tile (`1 <= cols <= VECS * 8`) into output planes (direct when `cols == VECS * 8`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn emit_contig<
        const SILU: bool,
        const HAS_RES: bool,
        const OUT_U8: bool,
        const VECS: usize,
        const FROM_F32: bool,
    >(
        &self,
        tile_ptr: *const f32,
        sc: &mut Scratch256,
        off: usize,
        cols: usize,
    ) {
        let acc_ptr = sc.acc.0.as_ptr() as *const i32;
        // SAFETY: caller guarantees `off + cols` is inside planes.
        unsafe {
            self.emit_contig_w::<HAS_RES, OUT_U8, NR>(
                (&mut sc.qw, &mut sc.fv),
                off,
                cols,
                VECS * 8,
                |rp, q_dst, f_dst, f_stride| {
                    apply_epi_256_raw::<SILU, HAS_RES, OUT_U8, VECS, FROM_F32, true>(
                        acc_ptr,
                        tile_ptr,
                        self,
                        (rp, q_dst, f_dst, f_stride),
                    );
                },
            );
        }
    }

    /// Emit a padded-width (`wq != ow`) tile into output planes.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) unsafe fn emit_noncontig<
        const SILU: bool,
        const HAS_RES: bool,
        const OUT_U8: bool,
        const VECS: usize,
        const FROM_F32: bool,
    >(
        &self,
        tile_ptr: *const f32,
        sc: &mut Scratch256,
        cols: usize,
        (oy0, ox0): (usize, usize),
        (oh, ow, wq): (usize, usize, usize),
    ) {
        let direct = cols == VECS * 8 && oy0 < oh && ox0 + cols <= ow;
        let acc_ptr = sc.acc.0.as_ptr() as *const i32;
        // SAFETY: caller validated all tile bounds and disjoint ownership.
        unsafe {
            self.emit_body_w::<HAS_RES, OUT_U8, NR>(
                (direct, oy0 * ow + ox0),
                (&mut sc.qw, &mut sc.fv),
                |rp, q_dst, f_dst, f_stride| {
                    apply_epi_256_raw::<SILU, HAS_RES, OUT_U8, VECS, FROM_F32, true>(
                        acc_ptr,
                        tile_ptr,
                        self,
                        (rp, q_dst, f_dst, f_stride),
                    );
                },
                |resw| {
                    walk_noncontiguous(cols, (oy0, ox0), (oh, ow, wq), |j, px, take| {
                        std::ptr::copy_nonoverlapping(self.res_plane.add(px), resw.as_mut_ptr().add(j), take);
                    })
                },
                |q| {
                    walk_noncontiguous(cols, (oy0, ox0), (oh, ow, wq), |j, px, take| {
                        std::ptr::copy_nonoverlapping(q.as_ptr().add(j), self.q_plane.add(px), take);
                    })
                },
                |f| {
                    for (rr, row) in f.iter().enumerate() {
                        let dst_plane = self.f_base.add(rr * self.ohw);
                        walk_noncontiguous(cols, (oy0, ox0), (oh, ow, wq), |j, px, take| {
                            std::ptr::copy_nonoverlapping(row.as_ptr().add(j), dst_plane.add(px), take);
                        });
                    }
                },
            );
        }
    }
}

/// Split-pair 8-lane epilogue step for channel pair `(0, 1)` (`HI = false`) or `(2, 3)` (`HI = true`), keeping
/// peak live YMMs <= 13 across `silu_q8_avx2_x2`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn finish_pair_256<const SILU: bool, const HAS_RES: bool, const OUT_U8: bool, const HI: bool>(
    mut y: [__m256; 2],
    ge: &GroupEpi,
    (res_ptr, q_dst, f_dst, f_stride): (*const u32, *mut u32, *mut f32, usize),
    p01_prev: __m256i,
) -> __m256i {
    let (r0, r1) = if HI { (2, 3) } else { (0, 1) };
    if SILU {
        y = silu_q8_avx2_x2(y);
    }
    // SAFETY: caller guarantees `res_ptr`/`q_dst`/`f_dst` valid for 8 lanes when enabled.
    unsafe {
        if HAS_RES {
            let (mask_ff, w) = (_mm256_set1_epi32(0xFF), _mm256_loadu_si256(res_ptr as *const __m256i));
            let b = if HI {
                [_mm256_and_si256(_mm256_srli_epi32::<16>(w), mask_ff), _mm256_srli_epi32::<24>(w)]
            } else {
                [_mm256_and_si256(w, mask_ff), _mm256_and_si256(_mm256_srli_epi32::<8>(w), mask_ff)]
            };
            for (i, r) in [r0, r1].into_iter().enumerate() {
                y[i] = _mm256_fmadd_ps(
                    _mm256_set1_ps(ge.rs[r]),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(b[i], _mm256_set1_epi32(ge.rz[r]))),
                    y[i],
                );
            }
        }
        if OUT_U8 {
            let (lo, hi) = (_mm256_set1_ps(-512.0), _mm256_set1_ps(512.0));
            let q = |v: __m256, r: usize| {
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(v, _mm256_set1_ps(ge.inv[r])), lo),
                    hi,
                ))
            };
            let (z0, z1) = (ge.zero[r0] as i16, ge.zero[r1] as i16);
            let z = _mm256_setr_epi16(z0, z0, z0, z0, z1, z1, z1, z1, z0, z0, z0, z0, z1, z1, z1, z1);
            let p = _mm256_adds_epi16(_mm256_packs_epi32(q(y[0], r0), q(y[1], r1)), z);
            if HI {
                let transpose = _mm256_setr_epi8(
                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
                    14, 3, 7, 11, 15,
                );
                _mm256_storeu_si256(
                    q_dst as *mut __m256i,
                    _mm256_shuffle_epi8(_mm256_packus_epi16(p01_prev, p), transpose),
                );
            }
            p
        } else {
            _mm256_storeu_ps(f_dst.add(r0 * f_stride), y[0]);
            _mm256_storeu_ps(f_dst.add(r1 * f_stride), y[1]);
            _mm256_setzero_si256()
        }
    }
}

/// Apply the split-pair AVX2+FMA epilogue directly from register-resident `i32` accumulators
/// `c: [[__m256i; 3]; 4]`, eliminating the `AlignedTile` stack store/reload round-trip.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn apply_epi_256_regs<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
>(
    c: [[__m256i; 3]; 4],
    ge: &GroupEpi,
    (res_ptr, q_dst, f_dst, f_stride): (*const u32, *mut u32, *mut f32, usize),
) {
    // SAFETY: caller guarantees `VECS <= 3` and valid output/residual pointers for `VECS * 8` lanes.
    unsafe {
        let dequant = |v: __m256i, r: usize| {
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(ge.corr[r]))),
                _mm256_set1_ps(ge.scale[r]),
                _mm256_set1_ps(ge.bias[r]),
            )
        };
        let z0 = _mm256_setzero_si256();
        for k in 0..VECS {
            let off = 8 * k;
            let dst = (
                if HAS_RES { res_ptr.add(off) } else { std::ptr::null() },
                if OUT_U8 { q_dst.add(off) } else { std::ptr::null_mut() },
                if !OUT_U8 { f_dst.add(off) } else { std::ptr::null_mut() },
                f_stride,
            );
            let p01 = finish_pair_256::<SILU, HAS_RES, OUT_U8, false>(
                [dequant(c[0][k], 0), dequant(c[1][k], 1)],
                ge,
                dst,
                z0,
            );
            finish_pair_256::<SILU, HAS_RES, OUT_U8, true>(
                [dequant(c[2][k], 2), dequant(c[3][k], 3)],
                ge,
                dst,
                p01,
            );
        }
    }
}

/// Apply the split-pair zero-spill AVX2+FMA epilogue over `VECS` 8-pixel chunks from either an `i32` tile
/// (`FROM_F32 = false`) or a pre-accumulated `f32` tile (`FROM_F32 = true`), aligned or unaligned.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn apply_epi_256_raw<
    const SILU: bool,
    const HAS_RES: bool,
    const OUT_U8: bool,
    const VECS: usize,
    const FROM_F32: bool,
    const ALIGNED: bool,
>(
    acc_ptr: *const i32,
    tile_ptr: *const f32,
    ge: &GroupEpi,
    (res_ptr, q_dst, f_dst, f_stride): (*const u32, *mut u32, *mut f32, usize),
) {
    // SAFETY: caller guarantees `acc_ptr`/`tile_ptr` valid for `MR * NR` elements and `VECS <= 3`.
    unsafe {
        let load_row = |r: usize, off: usize| {
            if FROM_F32 {
                let p = tile_ptr.add(r * NR + off);
                let v = if ALIGNED { _mm256_load_ps(p) } else { _mm256_loadu_ps(p) };
                _mm256_add_ps(v, _mm256_set1_ps(ge.bias[r]))
            } else {
                let p = acc_ptr.add(r * NR + off) as *const __m256i;
                let v = if ALIGNED { _mm256_load_si256(p) } else { _mm256_loadu_si256(p) };
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(ge.corr[r]))),
                    _mm256_set1_ps(ge.scale[r]),
                    _mm256_set1_ps(ge.bias[r]),
                )
            }
        };
        let z0 = _mm256_setzero_si256();
        for k in 0..VECS {
            let off = 8 * k;
            let dst = (
                if HAS_RES { res_ptr.add(off) } else { std::ptr::null() },
                if OUT_U8 { q_dst.add(off) } else { std::ptr::null_mut() },
                if !OUT_U8 { f_dst.add(off) } else { std::ptr::null_mut() },
                f_stride,
            );
            let p01 = finish_pair_256::<SILU, HAS_RES, OUT_U8, false>(
                [load_row(0, off), load_row(1, off)],
                ge,
                dst,
                z0,
            );
            finish_pair_256::<SILU, HAS_RES, OUT_U8, true>(
                [load_row(2, off), load_row(3, off)],
                ge,
                dst,
                p01,
            );
        }
    }
}

/// Fold one part's finished 32-byte-aligned `i32` tile into `tile_f32` (`pi == 0` overwrites; `pi > 0` FMAs).
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn accum_part_f32_256<const VECS: usize>(
    acc: &AlignedTile,
    part: &PartSlice<'_>,
    g: usize,
    pi: usize,
    tile_f32: &mut AlignedTileF32,
) {
    let zf = _mm256_setzero_ps();
    // SAFETY: `acc.0` and `tile_f32.0` are 32-byte aligned `[MR][NR]` arrays; `VECS <= 3`.
    unsafe {
        for r in 0..MR {
            let (vc, vs) = (_mm256_set1_epi32(part.corr[4 * g + r]), _mm256_set1_ps(part.scale[4 * g + r]));
            for k in 0..VECS {
                let off = 8 * k;
                let a_v = _mm256_load_si256(acc.0[r].as_ptr().add(off) as *const __m256i);
                let cur = if pi == 0 { zf } else { _mm256_load_ps(tile_f32.0[r].as_ptr().add(off)) };
                _mm256_store_ps(
                    tile_f32.0[r].as_mut_ptr().add(off),
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_v, vc)), vs, cur),
                );
            }
        }
    }
}
