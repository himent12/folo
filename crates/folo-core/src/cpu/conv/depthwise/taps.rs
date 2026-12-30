//! AVX2+FMA depthwise kernels for any kernel size and dilation. A plane is copied once into zero-padded rows, split
//! into even and odd columns at horizontal stride 2. Every tap of the kernel then reads a contiguous run, and each
//! output row's runs are a fixed distance from the previous row's. So one list of offsets serves the whole plane, and
//! the inner loops keep all their sums in registers.
//!
//! [`Bands`] is that copy for the forward ([`Bands::forward`]) and the weight gradient ([`Bands::weight_grad`]).
//! [`InputGrad`] does the same with the output gradient for the input gradient.

use std::arch::x86_64::*;

use smallvec::SmallVec;

use super::DW_SIMD_MAX_PAD;
use crate::backend::UnaryOp;
use crate::cpu::conv::ConvGeom;
use crate::cpu::conv::backward_input::{Phase, axis_phases, interleave};
use crate::cpu::conv::shifted::deinterleave_f32_even_odd;
use crate::cpu::elementwise::silu8_x2;
use crate::cpu::gemm::{BiasAct, apply_bias_act_avx2};

const LANES: usize = 8;

/// Padded floats a band of output rows is cut to (32 KiB: it stays in L1).
const BAND_FLOATS: usize = 1 << 13;

/// The zero-padded copy of an input plane, one band of output rows at a time.
pub(super) struct Bands {
    /// Floats per padded row. At horizontal stride 2 its first half holds the even columns, the second the odd ones.
    row: usize,
    /// Where each `(ky, kx)` tap of the band's first output pixel is.
    taps: SmallVec<[usize; 9]>,
    /// Rows from the first to the last tap of one output pixel.
    height: usize,
    /// Output rows per band.
    rows: usize,
    /// Floats between the taps of consecutive output rows, 0 if a band has only one.
    step: usize,
    /// Floats of a band.
    pub(super) len: usize,
}

impl Bands {
    /// `None` for horizontal strides past 2, and for paddings or dilations whose band would pass [`DW_SIMD_MAX_PAD`].
    pub(super) fn new(g: &ConvGeom) -> Option<Self> {
        let ([sh, sw], pw, [dh, dw]) = (g.p.stride, g.p.padding[1], g.p.dilation);
        if !(sw == 1 || sw == 2) || g.oh == 0 || g.ow == 0 || g.kh == 0 || g.kw == 0 {
            return None;
        }
        let height = dh.checked_mul(g.kh - 1)?.checked_add(1)?;
        let width = dw.checked_mul(g.kw - 1)?;
        // Whole vectors of output columns from the last tap on, and the input with its left padding.
        let needed = (width / sw).checked_add(g.ow.checked_next_multiple_of(LANES)?)?;
        let row = needed.max(pw.checked_add(g.w)?.div_ceil(sw)).checked_mul(sw)?;
        let fit = (BAND_FLOATS / row).saturating_sub(height - 1) / sh;
        let rows = fit.max(height.div_ceil(sh)).clamp(1, g.oh);
        let len = (rows - 1).checked_mul(sh)?.checked_add(height)?.checked_mul(row)?;
        if len > DW_SIMD_MAX_PAD {
            return None;
        }
        // The stride of a single row can be anything up to `usize::MAX`.
        let step = if rows > 1 { sh.checked_mul(row)? } else { 0 };
        let column = |kx: usize| (kx * dw) % sw * (row / sw) + kx * dw / sw;
        let taps: SmallVec<[usize; 9]> =
            (0..g.kh).flat_map(|ky| (0..g.kw).map(move |kx| ky * dh * row + column(kx))).collect();
        // The kernels read this far without checking again.
        let last = taps.iter().max()? + (rows - 1) * step;
        assert!(last + g.ow.next_multiple_of(LANES) <= len, "depthwise: a tap reads past its band");
        Some(Bands { row, taps, height, rows, step, len })
    }

    /// Copy the input rows that output rows `first..first + rows` read into `pad`, which holds zeros or an earlier band.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn fill(&self, xp: &[f32], g: &ConvGeom, first: usize, rows: usize, pad: &mut [f32]) {
        let ([sh, sw], [ph, pw], w) = (g.p.stride, g.p.padding, g.w);
        let used = ((rows - 1) * sh + self.height) * self.row;
        for (r, dst) in pad[..used].chunks_exact_mut(self.row).enumerate() {
            let Some(iy) = (first * sh + r).checked_sub(ph).filter(|&iy| iy < g.h) else {
                // With a single band the same rows are outside every plane, and still zero.
                if self.rows < g.oh {
                    dst.fill(0.0);
                }
                continue;
            };
            let src = &xp[iy * w..(iy + 1) * w];
            if sw == 1 {
                copy(src, &mut dst[pw..pw + w]);
                continue;
            }
            // Column `x` of the input is padded column `pw + x`: an odd padding swaps the halves.
            let (even, odd) = dst.split_at_mut(self.row / 2);
            let (a, b) = if pw % 2 == 0 {
                (&mut even[pw / 2..], &mut odd[pw / 2..])
            } else {
                (&mut odd[pw / 2..], &mut even[pw / 2 + 1..])
            };
            let pairs = w / 2;
            deinterleave_f32_even_odd(src, &mut a[..pairs], &mut b[..pairs]);
            if w % 2 == 1 {
                a[pairs] = src[w - 1];
            }
        }
    }

    /// One output plane, `op (+)= conv(xp, wk)`, then `epi`. `pad` holds [`Bands::len`] floats, zero before the first
    /// plane. The weights must be finite: the padding is multiplied too.
    ///
    /// # Safety
    /// The CPU supports AVX2 and FMA, and `g` is the geometry [`Bands::new`] was given: its check of the taps covers no
    /// other.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn forward(
        &self,
        xp: &[f32],
        wk: &[f32],
        op: &mut [f32],
        g: &ConvGeom,
        add: bool,
        epi: Option<BiasAct<'_>>,
        pad: &mut [f32],
    ) {
        assert!(pad.len() >= self.len, "depthwise: short scratch");
        let fused = epi.filter(|e| matches!(e.act, None | Some(UnaryOp::Silu | UnaryOp::Relu)));
        let in_register = fused.map(|e| {
            let bias = e.bias.map_or(0.0, |b| b[0]);
            // Without an activation a zero bias is not added: `x + -0.0` is `x`.
            (e.act, if e.act.is_none() && bias == 0.0 { -0.0 } else { bias })
        });
        for (band, out) in op.chunks_mut(self.rows * g.ow).enumerate() {
            self.fill(xp, g, band * self.rows, out.len() / g.ow, pad);
            for (r, out) in out.chunks_exact_mut(g.ow).enumerate() {
                let from = &pad[r * self.step..];
                // SAFETY: AVX2+FMA enabled. `new` checked that the band has whole vectors of columns from every tap.
                unsafe { sum_taps(from, &self.taps, wk, out, add, in_register) };
            }
        }
        if let (None, Some(e)) = (fused, epi) {
            e.apply(0, op);
        }
    }

    /// The weight gradient `gk` (overwritten) of one output channel, from each image's input and output gradient plane:
    /// `Σ gp[oy, ox] · xp[iy, ix]` of every tap, with zeros outside the input. Those zeros make NaN of an infinite
    /// gradient, so the caller checks for that. `pad` is as for [`Bands::forward`].
    ///
    /// # Safety
    /// The CPU supports AVX2 and FMA, and `g` is the geometry [`Bands::new`] was given: its check of the taps covers no
    /// other.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn weight_grad<'a>(
        &self,
        images: impl Iterator<Item = (&'a [f32], &'a [f32])>,
        gk: &mut [f32],
        g: &ConvGeom,
        pad: &mut [f32],
    ) {
        assert!(pad.len() >= self.len, "depthwise: short scratch");
        // As many taps at once as leave registers for the gradient, in groups of nearly the same size.
        const AT_ONCE: usize = 12;
        let group = self.taps.len().div_ceil(self.taps.len().div_ceil(AT_ONCE));
        // Eight lanes per tap: of one image, and of all of them.
        let zeros: SmallVec<[__m256; 9]> = SmallVec::from_elem(_mm256_setzero_ps(), self.taps.len());
        let mut total = zeros.clone();
        for (xp, gp) in images {
            let mut sums = zeros.clone();
            for (band, gp) in gp.chunks(self.rows * g.ow).enumerate() {
                self.fill(xp, g, band * self.rows, gp.len() / g.ow, pad);
                for (taps, sums) in self.taps.chunks(group).zip(sums.chunks_mut(group)) {
                    macro_rules! dispatch {
                        ($($n:literal)+) => {
                            match taps.len() {
                                // SAFETY: AVX2+FMA enabled. `new` checked that the band has whole vectors from every tap.
                                $($n => unsafe { dot_taps::<$n>(gp, g.ow, pad, self.step, taps, sums) },)+
                                _ => unreachable!("at most AT_ONCE taps"),
                            }
                        };
                    }
                    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12);
                }
            }
            total.iter_mut().zip(sums).for_each(|(t, s)| *t = _mm256_add_ps(*t, s));
        }
        for (v, sum) in gk.iter_mut().zip(total) {
            let mut lanes = [0f32; LANES];
            // SAFETY: `lanes` holds one vector.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
            *v = lanes.iter().sum();
        }
    }
}

/// `dst = src`, without a call for the short rows of small maps.
#[target_feature(enable = "avx2")]
#[inline]
fn copy(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    assert_eq!(n, dst.len());
    if n < LANES {
        dst.iter_mut().zip(src).for_each(|(d, &s)| *d = s);
        return;
    }
    let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
    // SAFETY: every step starts at most `LANES` before the end of both slices.
    unsafe {
        for i in (0..n - LANES).step_by(LANES) {
            _mm256_storeu_ps(d.add(i), _mm256_loadu_ps(s.add(i)));
        }
        _mm256_storeu_ps(d.add(n - LANES), _mm256_loadu_ps(s.add(n - LANES)));
    }
}

/// `sums[v] += Σ_t w[t] · from[taps[t] + v]` for `N` vectors of columns, tap by tap.
///
/// # Safety
/// The CPU supports AVX2 and FMA, and `from + tap` is readable for `N` vectors for every tap.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn tap_block<const N: usize>(
    from: *const f32,
    taps: &[usize],
    w: &[f32],
    mut sums: [__m256; N],
) -> [__m256; N] {
    for (&tap, w) in taps.iter().zip(w) {
        let w = _mm256_broadcast_ss(w);
        for (v, sum) in sums.iter_mut().enumerate() {
            // SAFETY: the caller's.
            *sum = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(from.add(tap + v * LANES)) }, *sum);
        }
    }
    sums
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn finish<const N: usize>(mut v: [__m256; N], epi: Option<(Option<UnaryOp>, f32)>) -> [__m256; N] {
    let Some((act, bias)) = epi else { return v };
    let bias = _mm256_set1_ps(bias);
    if act == Some(UnaryOp::Silu) {
        let (pairs, last) = v.as_chunks_mut::<2>();
        for p in pairs {
            *p = silu8_x2(p.map(|x| _mm256_add_ps(x, bias)));
        }
        last.iter_mut().for_each(|x| *x = apply_bias_act_avx2(*x, act, bias));
    } else {
        v.iter_mut().for_each(|x| *x = apply_bias_act_avx2(*x, act, bias));
    }
    v
}

/// One output row: `out[x] = Σ_t w[t] · from[taps[t] + x]`, added to `out` if `add`, then `epi`'s bias and activation.
/// Every column starts from zero (or `out`) and adds its taps in order.
///
/// # Safety
/// The CPU supports AVX2 and FMA, and every tap has `out.len()` rounded up to whole vectors readable in `from`. Without
/// taps `from` may be anything: it is not touched.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sum_taps(
    from: &[f32],
    taps: &[usize],
    w: &[f32],
    out: &mut [f32],
    add: bool,
    epi: Option<(Option<UnaryOp>, f32)>,
) {
    let n = out.len();
    debug_assert!(taps.len() == w.len() && taps.iter().all(|t| t + n.next_multiple_of(LANES) <= from.len()));
    if taps.is_empty() {
        // `from` need not reach column `x`, so not even a pointer to it may be formed.
        for out in out.chunks_mut(LANES) {
            let mut lanes = [0f32; LANES];
            if add {
                lanes[..out.len()].copy_from_slice(out);
            }
            // SAFETY: `lanes` holds one vector.
            unsafe {
                let [v] = finish([_mm256_loadu_ps(lanes.as_ptr())], epi);
                _mm256_storeu_ps(lanes.as_mut_ptr(), v);
            }
            out.copy_from_slice(&lanes[..out.len()]);
        }
        return;
    }
    let (from, dst) = (from.as_ptr(), out.as_mut_ptr());
    let mut x = 0;
    macro_rules! step {
        ($vecs:literal) => {{
            let mut sums = [_mm256_setzero_ps(); $vecs];
            // SAFETY: `x + $vecs * LANES <= n`, and the taps are the caller's.
            unsafe {
                if add {
                    sums.iter_mut()
                        .enumerate()
                        .for_each(|(v, s)| *s = _mm256_loadu_ps(dst.add(x + v * LANES)));
                }
                let sums = finish(tap_block::<$vecs>(from.add(x), taps, w, sums), epi);
                sums.iter().enumerate().for_each(|(v, &s)| _mm256_storeu_ps(dst.add(x + v * LANES), s));
            }
            x += $vecs * LANES;
        }};
    }
    while x + 8 * LANES <= n {
        step!(8);
    }
    if x + 4 * LANES <= n {
        step!(4);
    }
    if x + 2 * LANES <= n {
        step!(2);
    }
    if x + LANES <= n {
        step!(1);
    }
    if x == n {
        return;
    }
    if n >= LANES && !add {
        // The last whole vector of columns: some of them again, with the same result.
        x = n - LANES;
        step!(1);
        debug_assert_eq!(x, n);
        return;
    }
    let (tail, mut last) = (&mut out[x..], [0f32; LANES]);
    if add {
        last[..tail.len()].copy_from_slice(tail);
    }
    // SAFETY: `last` holds one vector, and the caller's taps cover the row rounded up to whole vectors.
    unsafe {
        let sums = [_mm256_loadu_ps(last.as_ptr())];
        let [v] = finish(tap_block::<1>(from.add(x), taps, w, sums), epi);
        _mm256_storeu_ps(last.as_mut_ptr(), v);
    }
    tail.copy_from_slice(&last[..tail.len()]);
}

/// Steps [`dot_taps`] adds to one lane before it folds them into `sums`. One running sum over a large plane loses the
/// low bits of every later term: 5e-4 of a constant 640×640 plane.
const FOLD_STEPS: usize = 256;

/// `sums[t] += Σ gp[r, x] · from[taps[t] + r * step + x]` over the rows of `gp`, `ow` columns each.
///
/// # Safety
/// The CPU supports AVX2 and FMA, `N` is the length of `taps`, and every row of every tap has `ow` floats rounded up
/// to whole vectors readable in `from`.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_taps<const N: usize>(
    gp: &[f32],
    ow: usize,
    from: &[f32],
    step: usize,
    taps: &[usize],
    sums: &mut [__m256],
) {
    let taps: &[usize; N] = taps.try_into().expect("N taps");
    let sums: &mut [__m256; N] = sums.try_into().expect("N sums");
    let mut acc = [_mm256_setzero_ps(); N];
    debug_assert!(taps.iter().all(|t| {
        t + (gp.len() / ow).saturating_sub(1) * step + ow.next_multiple_of(LANES) <= from.len()
    }));
    let (vectors, whole, mut steps) = (ow.div_ceil(LANES), ow / LANES * LANES, 0);
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((ow - whole) as i32), lanes);
    macro_rules! fold {
        () => {
            for (sum, acc) in sums.iter_mut().zip(&mut acc) {
                *sum = _mm256_add_ps(*sum, *acc);
                *acc = _mm256_setzero_ps();
            }
        };
    }
    for (r, gp) in gp.chunks_exact(ow).enumerate() {
        if steps + vectors > FOLD_STEPS {
            fold!();
            steps = 0;
        }
        steps += vectors;
        // SAFETY: `x + LANES <= ow` for whole vectors, the masked load reads columns below `ow` only, and the caller
        // guarantees the taps.
        unsafe {
            let rows: [*const f32; N] = std::array::from_fn(|t| from.as_ptr().add(taps[t] + r * step));
            let mut x = 0;
            loop {
                let end = whole.min(x + FOLD_STEPS * LANES);
                while x < end {
                    let gv = _mm256_loadu_ps(gp.as_ptr().add(x));
                    for (acc, row) in acc.iter_mut().zip(&rows) {
                        *acc = _mm256_fmadd_ps(gv, _mm256_loadu_ps(row.add(x)), *acc);
                    }
                    x += LANES;
                }
                if x == whole {
                    break;
                }
                // A row longer than that is folded on the way too.
                fold!();
            }
            if whole < ow {
                let gv = _mm256_maskload_ps(gp.as_ptr().add(whole), mask);
                for (acc, row) in acc.iter_mut().zip(&rows) {
                    *acc = _mm256_fmadd_ps(gv, _mm256_loadu_ps(row.add(whole)), *acc);
                }
            }
        }
    }
    sums.iter_mut().zip(acc).for_each(|(sum, acc)| *sum = _mm256_add_ps(*sum, acc));
}

/// The input gradient as sums over rows of the zero-padded output gradient. Inputs whose row and column have the same
/// residues modulo the stride see the same taps, so each such phase is a dense sum of its own.
pub(super) struct InputGrad {
    ys: SmallVec<[Phase; 2]>,
    xs: SmallVec<[Phase; 2]>,
    /// Zero rows above and zero columns to the left of the gradient.
    top: usize,
    left: usize,
    /// Floats per padded row and per padded plane.
    row: usize,
    plane: usize,
    /// Floats of the padded planes of one input channel, then a row of each horizontal phase.
    pub(super) len: usize,
}

/// Most times the vector operations of the row loops that [`InputGrad`] may take instead. Each of its own is several
/// times as fast, and shapes whose output is not much smaller than the kernel need about as many.
const MAX_WORK_RATIO: usize = 8;

impl InputGrad {
    /// `None` without outputs or taps, for strides past 4, for paddings and dilations whose copy would pass
    /// [`DW_SIMD_MAX_PAD`], and for kernels so much larger than the output that most products would be with padding.
    pub(super) fn new(g: &ConvGeom) -> Option<Self> {
        if [g.c, g.o, g.oh, g.ow, g.kh, g.kw, g.h, g.w].contains(&0) {
            return None;
        }
        // A few phases, each with taps: with more of them the rows get too short to be worth it.
        if g.p.stride.into_iter().any(|s| s > 4) {
            return None;
        }
        let ((ys, [top, bottom]), (xs, [left, right])) = (axis_phases(g, 0)?, axis_phases(g, 1)?);
        // Every input sums all taps of its phase, while the row loops visit those of each output only.
        let work = |phases: &[Phase], lanes: usize| {
            phases
                .iter()
                .fold(0usize, |sum, p| sum.saturating_add(p.taps.len().saturating_mul(p.len.div_ceil(lanes))))
        };
        let row_loops = [g.kh, g.kw, g.ow.div_ceil(LANES)].into_iter().fold(g.oh, usize::saturating_mul);
        if work(&ys, 1).saturating_mul(work(&xs, LANES)) > row_loops.saturating_mul(MAX_WORK_RATIO) {
            return None;
        }
        let row = left.checked_add(g.ow)?.checked_add(right)?.checked_add(LANES)?;
        let plane = top.checked_add(g.oh)?.checked_add(bottom)?.checked_mul(row)?;
        let len = plane.checked_mul(g.o / g.c)?.checked_add(xs.len().checked_mul(xs[0].len + LANES)?)?;
        (len <= DW_SIMD_MAX_PAD).then_some(InputGrad { ys, xs, top, left, row, plane, len })
    }

    /// The gradient `gx` (`[H, W]`, overwritten) of one input channel from those of its outputs `gy` (`[M, OH, OW]`)
    /// and their weights `wt` (`[M, KH, KW]`), which must be finite. `pad` holds [`InputGrad::len`] floats, zero before
    /// the first plane.
    ///
    /// Returns false if a value of `gx` is not finite. The row loops add the products in another order, in which finite
    /// ones may not overflow on the way, so the caller has them decide.
    ///
    /// # Safety
    /// The CPU supports AVX2 and FMA.
    #[must_use]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn plane(
        &self,
        gy: &[f32],
        wt: &[f32],
        gx: &mut [f32],
        g: &ConvGeom,
        pad: &mut [f32],
    ) -> bool {
        assert!(pad.len() >= self.len, "depthwise: short scratch");
        let (ohw, khw, outputs) = (g.ohw(), g.kh * g.kw, g.o / g.c);
        let (pad, tmp) = pad.split_at_mut(self.plane * outputs);
        for (gy, pad) in gy.chunks_exact(ohw).zip(pad.chunks_exact_mut(self.plane)) {
            for (src, dst) in gy.chunks_exact(g.ow).zip(pad[self.top * self.row..].chunks_exact_mut(self.row))
            {
                copy(src, &mut dst[self.left..self.left + g.ow]);
            }
        }
        let mut taps: SmallVec<[usize; 16]> = SmallVec::new();
        let mut weights: SmallVec<[f32; 16]> = SmallVec::new();
        let stride = tmp.len() / self.xs.len();
        for y in &self.ys {
            // The taps of every horizontal phase, one after the other: each has as many per output as in `ends`.
            taps.clear();
            weights.clear();
            let mut ends: SmallVec<[usize; 4]> = SmallVec::new();
            for x in &self.xs {
                for m in 0..outputs {
                    for &(ky, sy) in &y.taps {
                        let at = m * self.plane + self.top.wrapping_add_signed(sy) * self.row;
                        for &(kx, sx) in &x.taps {
                            taps.push(at + self.left.wrapping_add_signed(sx));
                            weights.push(wt[m * khw + ky * g.kw + kx]);
                        }
                    }
                }
                ends.push(taps.len());
            }
            let columns = self.xs.iter().map(|x| x.len).max().unwrap_or(0).next_multiple_of(LANES);
            if let Some(last) = taps.iter().max() {
                let last = last + y.len.saturating_sub(1) * self.row;
                assert!(last + columns <= pad.len(), "depthwise: a tap reads past the padded gradient");
            }
            for r in 0..y.len {
                // Rows of a phase without taps may lie past the padded gradient. Nothing is read for them.
                let from = pad.get(r * self.row..).unwrap_or_default();
                let dst = &mut gx[(g.p.stride[0] * r + y.at) * g.w..][..g.w];
                let mut start = 0;
                for ((x, &end), tmp) in self.xs.iter().zip(&ends).zip(tmp.chunks_exact_mut(stride)) {
                    let out = if self.xs.len() == 1 { &mut dst[..] } else { &mut tmp[..x.len] };
                    if start == end {
                        out.fill(0.0);
                        continue;
                    }
                    // SAFETY: AVX2+FMA enabled. There are taps, so the check above ran: from every one of them, row `r`
                    // has whole vectors of `x.len` columns inside `pad`.
                    unsafe { sum_taps(from, &taps[start..end], &weights[start..end], out, false, None) };
                    start = end;
                }
                match self.xs.len() {
                    1 => {}
                    2 => {
                        let (even, odd) = tmp.split_at(stride);
                        interleave(&even[..self.xs[0].len], &odd[..self.xs[1].len], dst);
                    }
                    _ => {
                        for (x, tmp) in self.xs.iter().zip(tmp.chunks_exact(stride)) {
                            dst[x.at..]
                                .iter_mut()
                                .step_by(g.p.stride[1])
                                .zip(&tmp[..x.len])
                                .for_each(|(d, &v)| *d = v);
                        }
                    }
                }
            }
        }
        all_finite(gx)
    }
}

/// True if no value is infinite or NaN. Reads them all, eight at a time, since that is the usual answer.
#[target_feature(enable = "avx2")]
#[inline]
fn all_finite(v: &[f32]) -> bool {
    // Without the sign, exactly those have all exponent bits set.
    v.iter().fold(0, |max, v| max.max(v.to_bits() << 1)) < f32::INFINITY.to_bits() << 1
}
