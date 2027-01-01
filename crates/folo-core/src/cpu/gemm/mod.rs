//! Single-precision GEMM: packed, cache-blocked, register-tiled and rayon-parallel.
//!
//! The structure follows BLIS: operands are packed into micro-panels (`MR` rows of A, `NR` columns of B, `KC`
//! deep), and a register-tiled micro-kernel computes an `MR x NR` block of C from one A and one B micro-panel.
//! On x86-64 the micro-kernels use AVX2+FMA and, for eligible pairs of column panels, AVX-512F. The runtime
//! checks both the ISA and the matrix dimensions before dispatching them.
//!
//! Files: `mod.rs` holds [`Operand`], [`gemm`] / [`sgemm`] and panel packing; `blocked.rs` the blocked driver;
//! `kernel.rs` the micro-kernels; `rows.rs` and `arows.rs` the variants reading B or A in place through row
//! pointers; `pair.rs` the AVX-512F twin-column micro-kernel; `pointwise.rs` dense AVX2 inference
//! from cached pointwise weights; `tests.rs` the unit tests.

mod arows;
mod blocked;
mod kernel;
#[cfg(target_arch = "x86_64")]
mod pair;
#[cfg(target_arch = "x86_64")]
pub(crate) mod pointwise;
mod rows;
#[cfg(test)]
mod tests;

use crate::backend::UnaryOp;

pub(crate) use arows::{Sum, gemm_arows, gemm_arows_as};
pub(crate) use blocked::{gemm_continue, gemm_ex, gemm_ex_packed_a, with_aligned_scratch, with_scratch};
#[cfg(target_arch = "x86_64")]
pub(crate) use kernel::apply_bias_act_avx2;
pub(crate) use kernel::gemm_packed_a_strided_b_serial;
pub use kernel::{uses_avx2, uses_simd128};
pub(crate) use rows::{ColumnMap, RowPtrs, gemm_rows};

/// `a * b + c` in the portable kernels. 64-bit ARM always has a fused multiply-add, so it rounds once there. Other
/// machines round the product first: without the instruction `f32::mul_add` is a library call. Kernels that promise
/// each other's bits all go through this.
#[inline(always)]
pub(crate) fn madd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { c + a * b }
}

/// True if the AVX-512F twin-column micro-kernel is available and enabled.
pub fn uses_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        pair::available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether an `m x n` GEMM of depth `k` takes two adjacent `NR`-wide column panels at once (the AVX-512F kernel).
pub(crate) fn pairs_panels(m: usize, n: usize, k: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        pair::enabled(m, n, k.min(KC))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (m, n, k);
        false
    }
}

/// Rows of a micro-tile.
pub const MR: usize = 6;
/// Columns of a micro-tile.
pub const NR: usize = 16;
/// Depth of a packed K block (an `NR x KC` B micro-panel is 16 KiB and stays in L1).
pub(crate) const KC: usize = 256;
/// Long reductions from this depth on may allocate split-K product buffers.
pub(crate) const MIN_SPLIT_K: usize = 8 * KC;
/// Packed-buffer budget per K super-block, in floats (16 MiB).
pub(crate) const PACK_BUDGET: usize = 1 << 22;
/// Below this many flops, run on the calling thread.
pub(crate) const PAR_FLOPS: usize = 1 << 21;

/// Stride in floats between adjacent `NR x kc` packed B micro-panels: always an odd multiple of `NR` (16 floats
/// = 64-byte cache line) so panels stay 64-byte aligned while avoiding 4 KiB / L1D set-conflict aliasing on both
/// 32 KiB 8-way E-cores and 48 KiB 12-way P-cores.
#[inline]
pub(crate) fn b_panel_stride(kc: usize) -> usize {
    if kc == 0 { 0 } else { (kc | 1) * NR }
}

/// Pack an `m x k` row-major matrix (row stride `k`) into `[m.div_ceil(MR)][k][MR]` micro-panels in `dst`.
pub(crate) fn pack_a_panels_into(data: &[f32], offset: usize, m: usize, k: usize, dst: &mut [f32]) {
    let pm = m.div_ceil(MR);
    debug_assert!(dst.len() >= pm * k * MR);
    let a = Strided::lhs(data, offset, k, 1);
    for p in 0..pm {
        let i = p * MR;
        a.pack(i, MR.min(m - i), 0, k, MR, &mut dst[p * k * MR..(p + 1) * k * MR]);
    }
}

/// Pack an `m x k` row-major matrix (row stride `k`) into a new `[m.div_ceil(MR)][k][MR]` buffer.
#[cfg(test)]
pub(crate) fn pack_a_panels(data: &[f32], offset: usize, m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m.div_ceil(MR) * k * MR];
    pack_a_panels_into(data, offset, m, k, &mut out);
    out
}

/// Scheduling cost only. A valid output and both inputs can fit in memory
/// even when their operation count exceeds usize, especially on wasm32.
#[inline]
pub(super) fn gemm_flops(m: usize, n: usize, k: usize) -> usize {
    2usize.saturating_mul(m).saturating_mul(n).saturating_mul(k)
}

/// One GEMM operand seen as an `outer x K` matrix: for A, `outer` is the row index `i` (`A[i, kk]`); for B,
/// `outer` is the column index `j` (`B[kk, j]`).
pub trait Operand: Sync {
    /// Write a micro-panel: `dst[kk * width + ii] = self(o0 + ii, k0 + kk)` for `ii < w`, `kk < kc`, and zeros
    /// for `w <= ii < width`. `dst.len() >= kc * width`.
    fn pack(&self, o0: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]);

    /// Write the `w.div_ceil(NR)` B micro-panels of outer indices `o0..o0 + w`, panel `q` at
    /// `dst[q * NR * kc..]`, as [`Operand::pack`] with `width = NR` would one panel at a time.
    fn pack_panels(&self, o0: usize, w: usize, k0: usize, kc: usize, dst: &mut [f32]) {
        self.pack_panels_strided(o0, w, k0, kc, NR * kc, dst);
    }

    /// Write the `w.div_ceil(NR)` B micro-panels of outer indices `o0..o0 + w`, panel `q` at
    /// `dst[q * pstride..q * pstride + NR * kc]` (`pstride >= NR * kc`), as [`Operand::pack`] with `width = NR`
    /// would one panel at a time.
    fn pack_panels_strided(
        &self,
        o0: usize,
        w: usize,
        k0: usize,
        kc: usize,
        pstride: usize,
        dst: &mut [f32],
    ) {
        debug_assert!(pstride >= NR * kc);
        for q in 0..w.div_ceil(NR) {
            let j = q * NR;
            self.pack(o0 + j, NR.min(w - j), k0, kc, NR, &mut dst[q * pstride..q * pstride + NR * kc]);
        }
    }

    /// For an A operand whose K run of each row is contiguous: `Some((data, offset, so))`, where element
    /// `(o, kk)` is `data[offset + o * so + kk]`.
    fn rows_in_place(&self) -> Option<(&[f32], usize, usize)> {
        None
    }
}

/// A's rows read in place (see [`Operand::rows_in_place`]): element `(o, kk)` is `data[offset + o * so + kk]`.
#[derive(Clone, Copy)]
pub(super) struct ARows<'a> {
    data: &'a [f32],
    offset: usize,
    so: usize,
}

impl<'a> ARows<'a> {
    /// `a`'s rows in place, if it has them and its packed form would fit one K super-block ([`PACK_BUDGET`]),
    /// checked to hold `m x k` elements.
    pub(super) fn of<T: Operand + ?Sized>(a: &'a T, m: usize, k: usize) -> Option<Self> {
        let (data, offset, so) = a.rows_in_place()?;
        if (m.div_ceil(MR) * MR).checked_mul(k).is_none_or(|v| v > PACK_BUDGET) {
            return None;
        }
        let end = m.saturating_sub(1).checked_mul(so).and_then(|v| v.checked_add(offset)?.checked_add(k));
        assert!(m == 0 || k == 0 || end.is_some_and(|e| e <= data.len()), "gemm: A buffer too small");
        Some(ARows { data, offset, so })
    }

    /// Pointers to K element `k0` of the `mr` rows from `i` (`mr <= MR`); rows past `mr` repeat row `i`.
    #[inline]
    pub(super) fn panel(&self, i: usize, mr: usize, k0: usize) -> [*const f32; MR] {
        let base = self.data.as_ptr();
        // SAFETY: `of` checked that every row `< m` holds `k` floats from `offset + row * so`.
        std::array::from_fn(|r| unsafe {
            base.add(self.offset + (i + if r < mr { r } else { 0 }) * self.so + k0)
        })
    }
}

/// [`Operand::pack_panels_strided`] for an operand whose K row `kk` is the contiguous slice `row(kk)` of its
/// `w` outer elements: panels are packed in groups of 8 (staying within 8-way E-core and 12-way P-core L1D
/// associativity) with `pstride` floats between panels.
#[inline]
pub(crate) fn pack_rows_into_panels<'r>(
    w: usize,
    kc: usize,
    pstride: usize,
    dst: &mut [f32],
    row: impl Fn(usize) -> &'r [f32],
) {
    const PANEL_GROUP: usize = 8;
    let panels = w.div_ceil(NR);
    if panels == 0 || kc == 0 {
        return;
    }
    debug_assert!(pstride >= NR * kc);
    let dst = &mut dst[..panels * pstride];
    let full = w / NR;
    let mut q0 = 0;
    while q0 < panels {
        let q1 = (q0 + PANEL_GROUP).min(panels);
        let full_end = q1.min(full);
        let has_tail = full_end < q1;
        let tail = w - full * NR;
        for kk in 0..kc {
            let src = &row(kk)[..w];
            for q in q0..full_end {
                dst[q * pstride + kk * NR..][..NR].copy_from_slice(&src[q * NR..q * NR + NR]);
            }
            if has_tail {
                let d = &mut dst[full * pstride + kk * NR..][..NR];
                d[..tail].copy_from_slice(&src[full * NR..]);
                d[tail..].fill(0.0);
            }
        }
        q0 = q1;
    }
}

/// A strided matrix operand: element `(o, kk)` is `data[offset + o * so + kk * sk]`.
#[derive(Clone, Copy, Debug)]
pub struct Strided<'a> {
    /// The buffer.
    pub data: &'a [f32],
    /// Element `(0, 0)`.
    pub offset: usize,
    /// Stride along the outer index.
    pub so: usize,
    /// Stride along K.
    pub sk: usize,
}

impl<'a> Strided<'a> {
    /// The A operand of `C = A B` for a matrix with row stride `rs` and column stride `cs`.
    pub fn lhs(data: &'a [f32], offset: usize, rs: usize, cs: usize) -> Self {
        Strided { data, offset, so: rs, sk: cs }
    }

    /// The B operand of `C = A B` for a matrix with row stride `rs` and column stride `cs`.
    pub fn rhs(data: &'a [f32], offset: usize, rs: usize, cs: usize) -> Self {
        Strided { data, offset, so: cs, sk: rs }
    }
}

impl Operand for Strided<'_> {
    #[inline]
    fn pack(&self, o0: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]) {
        let dst = &mut dst[..kc * width];
        if w < width {
            dst.fill(0.0);
        }
        if w == 0 || kc == 0 {
            return;
        }
        let base = self.offset + o0 * self.so + k0 * self.sk;
        if self.so == 1 {
            for kk in 0..kc {
                let s = base + kk * self.sk;
                dst[kk * width..kk * width + w].copy_from_slice(&self.data[s..s + w]);
            }
        } else if self.sk == 1 {
            super::elementwise::transpose_f32_2d_serial(&self.data[base..], self.so, dst, width, w, kc);
        } else {
            for kk in 0..kc {
                for ii in 0..w {
                    dst[kk * width + ii] = self.data[base + ii * self.so + kk * self.sk];
                }
            }
        }
    }

    fn pack_panels_strided(
        &self,
        o0: usize,
        w: usize,
        k0: usize,
        kc: usize,
        pstride: usize,
        dst: &mut [f32],
    ) {
        debug_assert!(pstride >= NR * kc);
        if self.so != 1 {
            for q in 0..w.div_ceil(NR) {
                let j = q * NR;
                self.pack(o0 + j, NR.min(w - j), k0, kc, NR, &mut dst[q * pstride..q * pstride + NR * kc]);
            }
            return;
        }
        let base = self.offset + o0 + k0 * self.sk;
        pack_rows_into_panels(w, kc, pstride, dst, |kk| {
            &self.data[base + kk * self.sk..base + kk * self.sk + w]
        });
    }

    fn rows_in_place(&self) -> Option<(&[f32], usize, usize)> {
        (self.sk == 1).then_some((self.data, self.offset, self.so))
    }
}

/// What a micro-kernel applies to a finished block before storing it (see [`BiasAct`]): row `i` gets
/// `+ bias[i]`, then `act` (guaranteed to satisfy [`BiasAct::in_kernel`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct RegEpi {
    pub(super) bias: [f32; MR],
    pub(super) act: Option<UnaryOp>,
}

impl RegEpi {
    /// Row `i` of a finished block, on the scalar path: [`super::elementwise::bias_act_inplace`]'s arithmetic.
    #[inline]
    fn apply_row(&self, i: usize, v: &mut [f32]) {
        match self.act {
            None => v.iter_mut().for_each(|x| *x += self.bias[i]),
            Some(UnaryOp::Silu) => super::elementwise::silu_bias_inplace(v, self.bias[i]),
            other => super::elementwise::bias_act_inplace(other, self.bias[i], v),
        }
    }
}

/// `C = A * B` (or `C += A * B` if `accumulate`) where `A` is `m x k`, `B` is `k x n` and `C` is row-major
/// with row stride `ldc`. Without `accumulate`, the previous contents of C are never read.
///
/// # Panics
/// If `c` is too short for an `m x n` block with row stride `ldc`.
#[allow(clippy::too_many_arguments)]
pub fn gemm<A: Operand, B: Operand>(
    m: usize,
    n: usize,
    k: usize,
    a: &A,
    b: &B,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    parallel: bool,
) {
    let threads = if parallel { rayon::current_num_threads() } else { 1 };
    gemm_ex(m, n, k, a, b, c, ldc, accumulate, threads, None);
}

/// Bias and activation applied to every finished element of C, once, after its last K block: row `i` becomes
/// `act(C[i, j] + bias[i])`, matching [`super::elementwise::bias_act_inplace`] bit for bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BiasAct<'a> {
    /// One value per row of C.
    pub bias: Option<&'a [f32]>,
    pub act: Option<UnaryOp>,
}

impl BiasAct<'_> {
    /// Apply to `v`, a run of row `i`.
    pub(crate) fn apply(&self, i: usize, v: &mut [f32]) {
        super::elementwise::bias_act_inplace(self.act, self.bias.map_or(0.0, |b| b[i]), v);
    }

    /// The same epilogue for the rows from `i0` on (row `i0` becomes row 0).
    pub(crate) fn rows_from(self, i0: usize) -> Self {
        BiasAct { bias: self.bias.map(|b| &b[i0..]), act: self.act }
    }

    /// True if the micro-kernels apply it (else it is a pass over the finished rows).
    pub(crate) fn in_kernel(&self) -> bool {
        matches!(
            self.act,
            None | Some(UnaryOp::Silu | UnaryOp::Relu | UnaryOp::LeakyRelu(_) | UnaryOp::Hardswish)
        )
    }

    /// The micro-kernel form for the `mr` rows from `i` (only if [`BiasAct::in_kernel`]).
    fn kernel_rows(&self, i: usize, mr: usize) -> RegEpi {
        debug_assert!(self.in_kernel());
        let mut bias = [0f32; MR];
        if let Some(b) = self.bias {
            bias[..mr].copy_from_slice(&b[i..i + mr]);
        }
        if self.act.is_none() {
            // `bias_act_inplace` skips a zero bias when there is no activation; `x + -0.0` preserves `-0.0`.
            bias.iter_mut().filter(|v| **v == 0.0).for_each(|v| *v = -0.0);
        }
        RegEpi { bias, act: self.act }
    }
}

/// `C = A * B` (overwriting `C`) for strided matrices: `A` is `m x k` with strides `(rsa, csa)`, `B` is `k x n`
/// with strides `(rsb, csb)`, `C` is row-major `m x n` with row stride `ldc`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    rsa: usize,
    csa: usize,
    b: &[f32],
    rsb: usize,
    csb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    gemm(m, n, k, &Strided::lhs(a, 0, rsa, csa), &Strided::rhs(b, 0, rsb, csb), c, ldc, false, true);
}
