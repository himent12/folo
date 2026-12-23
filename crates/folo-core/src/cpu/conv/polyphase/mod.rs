//! Two stride-two outputs from five input samples and three filter taps.
//!
//! For a padded row d and kernel g define
//! `V = [d0-d2, d1, d2, d3, d4-d2]`, `U = [g0, g1, g0+g2, g1, g2]`.
//! The first three and last three products of U and V give the two outputs,
//! sharing the center product. Apply this identity independently down and
//! across. Each 2x2 tile then uses 25 channel dot products instead of 36.
//! Only four filter entries per axis are distinct, so cache just 16 planes.

use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use super::winograd::{TileBlock, Tiles, try_transform_weights_g};
use super::{ConvGeom, ConvInput};
use crate::cpu::elementwise::SendPtr;
use crate::cpu::gemm::{KC, MR, NR, gemm_packed_a_strided_b_serial, with_scratch};
use crate::cpu::{alloc_uninit, derived_key, f32s, has_avx2_fma, par_for, recycle, run_par, snapshot_into};
use crate::ops::with_views_of;
use crate::{CpuStorage, DType, Result, Storage, Tensor};

const STAGES: usize = 25;
const MAX_TILES: usize = 128;
const MAX_CH: usize = 512;
const M_SCRATCH_TARGET: usize = 1 << 17;
const VALL_BUDGET_FLOATS: usize = 1 << 23;
const _: () =
    assert!(NR.is_multiple_of(8) && MAX_TILES.is_multiple_of(NR) && super::winograd::SEG.is_multiple_of(8));

pub(crate) const DERIVED_TAG: &str = "stride 2, 3x3, 16 filter planes";

/// Cached 16-plane polyphase filter transform plus per-`(o, c)` maximum magnitudes for cancellation screening.
pub(crate) struct PolyphaseFilter {
    packed: Vec<f32>,
    max_abs: Vec<f32>,
}

impl PolyphaseFilter {
    pub(crate) fn new(w: &[f32], o: usize, c: usize) -> Option<Self> {
        let packed = try_transform_weights_g::<4, 16>(w, o, c, true, |[a, b, d]| [a, b, a + d, d])?;
        let stride = o.div_ceil(MR) * MR * c;
        let mut max_abs = vec![0f32; stride];
        for plane in packed.chunks_exact(stride) {
            for (m, v) in max_abs.iter_mut().zip(plane) {
                *m = m.max(v.abs());
            }
        }
        Some(Self { packed, max_abs })
    }

    // For every plane and tile, sum_c |U_oc * V_c| <=
    // sum_c max_plane |U_oc| * max_plane,tile |V_c|. Reject the grid if
    // even one roundoff unit at this scale can exceed the absolute term
    // of the parity tolerance. This is a cancellation screen, not a
    // worst-case bound on all the additions of the two convolutions.
    fn in_range(&self, peaks: &[f32]) -> bool {
        const UNIT: f64 = f32::EPSILON as f64 * 0.5;
        self.max_abs.chunks_exact(MR * peaks.len()).all(|panel| {
            let mut mass = [0f64; MR];
            for (row, &x) in panel.as_chunks::<MR>().0.iter().zip(peaks) {
                for i in 0..MR {
                    mass[i] += f64::from(row[i]) * f64::from(x);
                }
            }
            mass.into_iter().all(|m| m * UNIT <= 3e-5)
        })
    }
}

/// Transform and pack `3×3` weights `[O, C, 3, 3]` into 16 polyphase filter planes (`None` if nonfinite).
pub(crate) fn try_transform_polyphase(w: &[f32], o: usize, c: usize) -> Option<PolyphaseFilter> {
    PolyphaseFilter::new(w, o, c)
}

/// Whether `g` is eligible for CPU AVX2+FMA polyphase stride-two `3×3` pad-1 SiLU inference.
pub(crate) fn uses_polyphase(g: &ConvGeom) -> bool {
    has_avx2_fma()
        && !crate::is_grad_enabled()
        && g.p.stride == [2, 2]
        && g.p.padding == [1, 1]
        && g.p.dilation == [1, 1]
        && g.p.groups == 1
        && g.kh == 3
        && g.kw == 3
        && (1..=MAX_CH).contains(&g.c)
        && (1..=MAX_CH).contains(&g.o)
        && g.h >= 4
        && g.w >= 40
        && g.h.is_multiple_of(4)
        && g.w.is_multiple_of(4)
        && g.h.checked_mul(g.w).is_some_and(|hw| {
            hw.checked_mul(g.c.max(g.o)).is_some_and(|v| v <= isize::MAX as usize / size_of::<f32>())
                && worth_transforming(g.c, g.o, hw, g.w)
        })
}

/// Run polyphase stride-two `3×3` pad-1 SiLU forward for `g` into `out` (`[N, O, H/2, W/2]`).
/// Returns `false` if any image trips the overflow/cancellation guard (caller must run direct conv).
pub(crate) fn polyphase_forward(
    x: ConvInput<'_>,
    weights: &[f32],
    filter: &PolyphaseFilter,
    bias: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
) -> bool {
    let grid = Grid { c: g.c, o: g.o, h: g.h, w: g.w };
    let (hw, ohw) = (g.h * g.w, g.ohw());
    for (img, out_img) in out.chunks_exact_mut(g.o * ohw).enumerate() {
        let planes = x.planes(img, hw);
        if !grid.compute(PlanesSrc::Slices(&planes), WeightsSrc::Slice(weights), filter, bias, out_img) {
            return false;
        }
    }
    true
}

/// Zero-copy or pre-materialized input planes for `Grid::compute`.
///
/// The `Locked` variant holds NO `RwLockReadGuard` across Rayon fork/join points: each non-nested
/// leaf task acquires a short-lived `cell().read()`, verifies the storage version, runs pure SIMD
/// compute with zero Rayon calls, and drops the guard before returning.
#[derive(Clone, Copy)]
enum PlanesSrc<'a> {
    Slices(&'a [&'a [f32]]),
    Locked { x: &'a Tensor, start: usize, end: usize, ver: u64 },
}

#[derive(Clone, Copy)]
enum WeightsSrc<'a> {
    Slice(&'a [f32]),
    Locked { w: &'a Tensor, start: usize, end: usize, ver: u64 },
}

impl PlanesSrc<'_> {
    #[inline]
    fn with_planes<R>(&self, c: usize, hw: usize, f: impl FnOnce(&[&[f32]]) -> R) -> Option<R> {
        match *self {
            Self::Slices(p) => Some(f(p)),
            Self::Locked { x, start, end, ver } => {
                let guard = x.cell().read();
                if x.cell().version() != ver {
                    return None;
                }
                let Storage::Cpu(CpuStorage::F32(data)) = &*guard else { return None };
                let slice = &data[start..end];
                let mut planes: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                for (dst, ch) in planes[..c].iter_mut().zip(slice.chunks_exact(hw)) {
                    *dst = ch;
                }
                Some(f(&planes[..c]))
            }
        }
    }
}

/// Try a 3×3 stride-two SiLU convolution with one pixel of zero padding,
/// unit dilation and one group. For batch-one CPU F32 inference only.
/// Returns `None` for unsupported or small shapes, excessive transformed
/// product scales, or a nonfinite filter transform or reconstructed value.
/// Callers must then run the ordinary convolution. The different summation
/// order can cause small numerical differences.
pub fn try_downsample_silu(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    let ts = [x, weight, bias];
    if !has_avx2_fma()
        || crate::is_grad_enabled()
        || ts.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    let ([1, c, h, w], [o, cin, 3, 3]) = (x.dims(), weight.dims()) else { return Ok(None) };
    let (c, h, w, o) = (*c, *h, *w, *o);
    let Some(hw) = h.checked_mul(w) else { return Ok(None) };
    if *cin != c
        || bias.dims() != [o]
        || !(1..=MAX_CH).contains(&c)
        || !(1..=MAX_CH).contains(&o)
        || h < 4
        || w < 40
        || !h.is_multiple_of(4)
        || !w.is_multiple_of(4)
        || hw.checked_mul(c.max(o)).is_none_or(|v| v > isize::MAX as usize / size_of::<f32>())
        || !worth_transforming(c, o, hw, w)
    {
        return Ok(None);
    }
    // Allocate output and small bias buffer before taking any storage read guard (even poisoned pool
    // fills can enter Rayon). Contiguous `x`/`weight` run zero-copy via per-leaf guards; non-contiguous
    // views fall back to lock-free snapshots.
    let mut b_buf = alloc_uninit(o);
    let mut out = alloc_uninit(o * (hw / 4));
    let (filter, x_range, w_range, x_ver, w_ver) = with_views_of(ts, |[input, wt, b]| -> Result<_> {
        const OP: &str = "downsample_silu";
        let x_range = input.layout.contiguous_range();
        let w_range = wt.layout.contiguous_range();
        let wt_data = f32s(&wt, OP)?;
        let filter = wt.derived(derived_key(DERIVED_TAG, wt.layout), || match w_range.clone() {
            Some(r) => PolyphaseFilter::new(&wt_data[r], o, c),
            None => {
                let mut tmp = vec![0f32; wt.layout.numel()];
                snapshot_into(wt_data, wt.layout, &mut tmp);
                PolyphaseFilter::new(&tmp, o, c)
            }
        });
        if filter.is_some() {
            snapshot_into(f32s(&b, OP)?, b.layout, &mut b_buf);
        }
        Ok((filter, x_range, w_range, x.cell().version(), weight.cell().version()))
    })?;
    let Some(u) = filter.as_ref() else {
        recycle(b_buf);
        recycle(out);
        return Ok(None);
    };
    let grid = Grid { c, o, h, w };
    let ok = if let (Some(xr), Some(wr)) = (x_range, w_range) {
        grid.compute(
            PlanesSrc::Locked { x, start: xr.start, end: xr.end, ver: x_ver },
            WeightsSrc::Locked { w: weight, start: wr.start, end: wr.end, ver: w_ver },
            u,
            &b_buf,
            &mut out,
        )
    } else {
        let mut a_buf = alloc_uninit(x.numel());
        let mut f_buf = alloc_uninit(weight.numel());
        with_views_of([x, weight], |[input, wt]| -> Result<()> {
            const OP: &str = "downsample_silu";
            snapshot_into(f32s(&input, OP)?, input.layout, &mut a_buf);
            snapshot_into(f32s(&wt, OP)?, wt.layout, &mut f_buf);
            Ok(())
        })?;
        let planes: Vec<&[f32]> = a_buf.chunks_exact(hw).collect();
        let ok = grid.compute(PlanesSrc::Slices(&planes), WeightsSrc::Slice(&f_buf), u, &b_buf, &mut out);
        recycle(a_buf);
        recycle(f_buf);
        ok
    };
    recycle(b_buf);
    if !ok {
        recycle(out);
        return Ok(None);
    }
    Tensor::from_vec(out, [1, o, h / 2, w / 2]).map(Some)
}

struct Grid {
    c: usize,
    o: usize,
    h: usize,
    w: usize,
}

// When a shared product grows across many aligned channels, even
// moderate individual terms can round in the same direction. Recompute
// the affected 2x2 outputs in ordinary tap order using KC-blocked FMA
// summation matching `gemm_rows`. Cap the work per grid.
// The total number of suspect tiles, not which worker saw them, decides
// whether to use the ordinary convolution for the whole grid.
struct Direct<'a> {
    grid: &'a Grid,
    planes: PlanesSrc<'a>,
    weights: WeightsSrc<'a>,
    count: AtomicUsize,
    limit: usize,
}

impl Direct<'_> {
    #[cold]
    fn tile(&self, o: usize, t: usize, bias: f32) -> Option<[f32; 4]> {
        let (c, hw) = (self.grid.c, self.grid.h * self.grid.w);
        match (self.planes, self.weights) {
            (PlanesSrc::Slices(p), WeightsSrc::Slice(w)) => {
                // SAFETY: `Direct::tile` is only called from AVX2+FMA `Grid::output`.
                Some(unsafe { self.tile_slices(p, w, o, t, bias) })
            }
            (
                PlanesSrc::Locked { x, start: xs, end: xe, ver: xv },
                WeightsSrc::Locked { w, start: ws, end: we, ver: wv },
            ) => {
                let compute = |xd: &[f32], wd: &[f32]| -> [f32; 4] {
                    let mut planes: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                    for (dst, ch) in planes[..c].iter_mut().zip(xd[xs..xe].chunks_exact(hw)) {
                        *dst = ch;
                    }
                    // SAFETY: `Direct::tile` is only called from AVX2+FMA `Grid::output`.
                    unsafe { self.tile_slices(&planes[..c], &wd[ws..we], o, t, bias) }
                };
                if std::ptr::eq(x.cell(), w.cell()) {
                    let g = x.cell().read();
                    if x.cell().version() != xv || w.cell().version() != wv {
                        return None;
                    }
                    let Storage::Cpu(CpuStorage::F32(d)) = &*g else { return None };
                    return Some(compute(d, d));
                }
                // Acquire distinct cells in strict pointer-address order to avoid any lock-order cycle.
                let x_first = (x.cell() as *const _ as usize) < (w.cell() as *const _ as usize);
                let (gx, gw) = if x_first {
                    let gx = x.cell().read();
                    let gw = w.cell().read();
                    (gx, gw)
                } else {
                    let gw = w.cell().read();
                    let gx = x.cell().read();
                    (gx, gw)
                };
                if x.cell().version() != xv || w.cell().version() != wv {
                    return None;
                }
                let (Storage::Cpu(CpuStorage::F32(xd)), Storage::Cpu(CpuStorage::F32(wd))) = (&*gx, &*gw)
                else {
                    return None;
                };
                Some(compute(xd, wd))
            }
            _ => unreachable!("planes and weights sources are always paired"),
        }
    }

    #[cold]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile_slices(
        &self,
        planes: &[&[f32]],
        weights: &[f32],
        o: usize,
        t: usize,
        bias: f32,
    ) -> [f32; 4] {
        let Grid { c, h, w, .. } = *self.grid;
        let (y, x) = (t / (w / 4) * 4, t % (w / 4) * 4);
        let k_total = c * 9;
        let weights = &weights[o * k_total..(o + 1) * k_total];
        let mut z = [0.0f32; 4];
        let mut kb = 0;
        while kb < k_total {
            let ke = (kb + KC).min(k_total);
            let mut part = [0.0f32; 4];
            for (off, &g) in weights[kb..ke].iter().enumerate() {
                let i = kb + off;
                let (row, col) = (y + i % 9 / 3, x + i % 3);
                let plane = planes[i / 9];
                for (j, sum) in part.iter_mut().enumerate() {
                    let (r, k) = (row + j / 2 * 2, col + j % 2 * 2);
                    if r != 0 && r <= h && k != 0 && k <= w {
                        *sum = g.mul_add(plane[(r - 1) * w + k - 1], *sum);
                    }
                }
            }
            if kb == 0 {
                z = part;
            } else {
                for j in 0..4 {
                    z[j] += part[j];
                }
            }
            kb = ke;
        }
        let v = _mm256_setr_ps(z[0], z[1], z[2], z[3], 0., 0., 0., 0.);
        let s = crate::cpu::elementwise::silu8(_mm256_add_ps(v, _mm256_set1_ps(bias)));
        // SAFETY: z has exactly four f32 elements.
        unsafe { _mm_storeu_ps(z.as_mut_ptr(), _mm256_castps256_ps128(s)) };
        z
    }
}

impl Grid {
    #[inline]
    fn run_gemms(
        &self,
        filter: &PolyphaseFilter,
        v: &[f32],
        o_range: Range<usize>,
        tb: usize,
        m: &mut [f32],
    ) {
        let (o0, o1) = (o_range.start, o_range.end);
        let (c, mo, pm) = (self.c, o1 - o0, self.o.div_ceil(MR));
        debug_assert!(o0.is_multiple_of(MR));
        let (p0, p1) = (o0 / MR, o1.div_ceil(MR));
        let us = pm * MR * c;
        let vs = plane_stride(c, tb);
        let ms = plane_stride(mo, tb);
        for xi in 0..STAGES {
            // g1 occurs twice on each axis. Do not duplicate the
            // corresponding filter panels or merge the distinct inputs.
            const MAP: [usize; 5] = [0, 1, 2, 1, 3];
            let ui = 4 * MAP[xi / 5] + MAP[xi % 5];
            let a = &filter.packed[ui * us + p0 * MR * c..ui * us + p1 * MR * c];
            let b = &v[xi * vs..xi * vs + c * tb];
            let dst = &mut m[xi * ms..xi * ms + mo * tb];
            gemm_packed_a_strided_b_serial(mo, tb, c, a, b, tb, dst, tb);
        }
    }

    fn compute(
        &self,
        planes: PlanesSrc<'_>,
        weights: WeightsSrc<'_>,
        filter: &PolyphaseFilter,
        bias: &[f32],
        out: &mut [f32],
    ) -> bool {
        let Self { c, o, h, w } = *self;
        assert!(has_avx2_fma() && h > 0 && w > 0 && h.is_multiple_of(4) && w.is_multiple_of(4));
        assert!((1..=MAX_CH).contains(&c) && (1..=MAX_CH).contains(&o));
        if let PlanesSrc::Slices(p) = planes {
            assert_eq!(p.len(), c);
            assert!(p.iter().all(|s| s.len() == h * w));
        }
        assert_eq!((h / 2).checked_mul(w / 2).and_then(|n| n.checked_mul(o)), Some(out.len()));
        assert_eq!(bias.len(), o);
        let threads = rayon::current_num_threads().max(1);
        let tiles = h * w / 16;
        let pm = o.div_ceil(MR);
        let us = pm * MR * c;
        assert_eq!(filter.max_abs.len(), us);

        // Limit scalar recomputation to one in 64 output tiles (~1.56%) so real-image highlights
        // repair cleanly in-place without triggering expensive full-layer fallbacks.
        let direct = Direct {
            grid: self,
            planes,
            weights,
            count: AtomicUsize::new(0),
            limit: (o * tiles / 64).max(1),
        };
        let output = SendPtr(out.as_mut_ptr());
        let output = &output;
        let failed = AtomicBool::new(false);
        // Use a single scale per channel across the entire grid so the
        // choice of convolution is independent of worker and tile counts.
        let peaks = [const { AtomicU32::new(0) }; MAX_CH];

        let sp_cache = ((1 << 18) / (STAGES * (c + o).min(256))).max(NR) / NR * NR;
        let sp_spread = tiles.div_ceil(threads * 2).next_multiple_of(NR);
        let tb_single = sp_cache.min(sp_spread).clamp(NR, MAX_TILES);
        let blocks_single = tiles.div_ceil(tb_single);

        let min_tb2 = if tiles >= 2 * NR { 2 * NR } else { NR };
        let cache_v = ((1 << 18) / (STAGES * c)).max(min_tb2) / min_tb2 * min_tb2;
        let tb2 = cache_v.min(tiles.next_multiple_of(min_tb2)).clamp(min_tb2, MAX_TILES);
        let blocks2 = tiles.div_ceil(tb2);
        let vs2 = plane_stride(c, tb2);
        let vlen2 = STAGES * vs2;

        let use_two_pass = threads > 1
            && pm >= 2
            && (blocks_single < threads
                || (c.saturating_mul(o) >= 32_768
                    && blocks_single < 2 * threads
                    && !blocks_single.is_multiple_of(threads)))
            && c.saturating_mul(o) >= 8192
            && blocks2.checked_mul(vlen2).is_some_and(|v| v <= VALL_BUDGET_FLOATS);

        if use_two_pass {
            // Pass 1: transform input tiles across `(blocks × cparts)` into shared `vall`.
            let cparts = (2 * threads).div_ceil(blocks2).min(c.div_ceil(8)).max(1);
            let (base_c, rem_c) = (c / cparts, c % cparts);
            let mut vall = alloc_uninit(blocks2 * vlen2);
            let vptr = SendPtr(vall.as_mut_ptr());
            let vptr = &vptr;
            par_for(blocks2 * cparts, &|q| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let (b, part) = (q / cparts, q % cparts);
                let ci0 = part * base_c + part.min(rem_c);
                let ci1 = ci0 + base_c + usize::from(part < rem_c);
                let t0 = b * tb2;
                let t1 = (t0 + tb2).min(tiles);
                let btb = (t1 - t0).next_multiple_of(NR);
                let blk = TileBlock { ts: Tiles::All(tiles), t0, t1, tb: btb };
                let ok = planes.with_planes(c, h * w, |ps| {
                    // SAFETY: `(b, part)` owns rows `ci0..ci1` of every plane inside block `b`'s `vlen2` slice.
                    unsafe { self.input(ps, ci0..ci1, blk, vptr.0.add(b * vlen2), &peaks) };
                });
                if ok.is_none() {
                    failed.store(true, Ordering::Relaxed);
                }
            });

            if failed.load(Ordering::Relaxed) {
                recycle(vall);
                return false;
            }
            // Reject excessive transformed scales before spending Pass 2 on 25 GEMMs + output.
            let mut peak_vals = [0f32; MAX_CH];
            for (dst, src) in peak_vals[..c].iter_mut().zip(&peaks[..c]) {
                *dst = f32::from_bits(src.load(Ordering::Relaxed));
            }
            if !filter.in_range(&peak_vals[..c]) {
                recycle(vall);
                return false;
            }

            // Pass 2: run 25 GEMMs + output transform across 2D `(blocks × oparts)` with L2-hot per-task `m`.
            let target_tasks =
                if c.saturating_mul(o) >= 16_384 { threads * 2 } else { threads + threads / 2 };
            let min_oparts_l2 = (STAGES * o * tb2).div_ceil(M_SCRATCH_TARGET).max(1);
            let oparts = target_tasks.div_ceil(blocks2).max(min_oparts_l2).min(pm).max(1);
            let (base_s, rem_s) = (pm / oparts, pm % oparts);
            let vall_ref = &vall;
            par_for(blocks2 * oparts, &|q| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let (b, part) = (q / oparts, q % oparts);
                let s0 = part * base_s + part.min(rem_s);
                let s1 = s0 + base_s + usize::from(part < rem_s);
                let (o0, o1) = (s0 * MR, (s1 * MR).min(o));
                let mo = o1 - o0;
                let t0 = b * tb2;
                let t1 = (t0 + tb2).min(tiles);
                let btb = (t1 - t0).next_multiple_of(NR);
                let blk = TileBlock { ts: Tiles::All(tiles), t0, t1, tb: btb };
                let bvs = plane_stride(c, btb);
                let v = &vall_ref[b * vlen2..b * vlen2 + STAGES * bvs];
                let ms = plane_stride(mo, btb);
                with_scratch(STAGES * ms, |m| {
                    self.run_gemms(filter, v, o0..o1, btb, m);
                    // SAFETY: only this task writes tiles `t0..t1` of output channels `o0..o1`.
                    let finite = unsafe { self.output(m, &bias[o0..o1], o0, blk, output.0, &direct) };
                    if !finite {
                        failed.store(true, Ordering::Relaxed);
                    }
                });
            });
            recycle(vall);
            return !failed.load(Ordering::Relaxed);
        }

        // Single-pass: each block owns private `v` and loops over L2-sized `o` parts (`1` when `m` fits).
        let tb = if threads == 1 && c + o > 192 { tb2 } else { tb_single };
        let blocks = tiles.div_ceil(tb);
        let vs = plane_stride(c, tb);
        let oparts = if c + o > 192 { (STAGES * o * tb).div_ceil(M_SCRATCH_TARGET).clamp(1, pm) } else { 1 };
        let (base_s, rem_s) = (pm / oparts, pm % oparts);
        let max_mo = ((base_s + usize::from(rem_s > 0)) * MR).min(o);
        let max_ms = plane_stride(max_mo, tb);
        run_par(blocks, threads > 1, |block| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            let t0 = block * tb;
            let t1 = (t0 + tb).min(tiles);
            let btb = (t1 - t0).next_multiple_of(NR);
            let blk = TileBlock { ts: Tiles::All(tiles), t0, t1, tb: btb };
            let bvs = plane_stride(c, btb);
            with_scratch(STAGES * (vs + max_ms), |buf| {
                let (v, m_all) = buf.split_at_mut(STAGES * bvs);
                let ok = planes.with_planes(c, h * w, |ps| {
                    // SAFETY: the entire padded block is private to this task.
                    unsafe { self.input(ps, 0..c, blk, v.as_mut_ptr(), &peaks) };
                });
                if ok.is_none() {
                    failed.store(true, Ordering::Relaxed);
                    return;
                }
                for part in 0..oparts {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let s0 = part * base_s + part.min(rem_s);
                    let s1 = s0 + base_s + usize::from(part < rem_s);
                    let (o0, o1) = (s0 * MR, (s1 * MR).min(o));
                    let mo = o1 - o0;
                    let ms = plane_stride(mo, btb);
                    let m = &mut m_all[..STAGES * ms];
                    self.run_gemms(filter, v, o0..o1, btb, m);
                    // SAFETY: only this task writes tiles `t0..t1` of channels `o0..o1`.
                    let finite = unsafe { self.output(m, &bias[o0..o1], o0, blk, output.0, &direct) };
                    if !finite {
                        failed.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        });

        let mut peak_vals = [0f32; MAX_CH];
        for (dst, src) in peak_vals[..c].iter_mut().zip(&peaks[..c]) {
            *dst = f32::from_bits(src.load(Ordering::Relaxed));
        }
        !failed.load(Ordering::Relaxed) && filter.in_range(&peak_vals[..c])
    }

    // SAFETY: AVX2/FMA available, `planes` holds `self.c` contiguous `H×W` slices, and `v` holds all
    // STAGES planes of this padded block with disjoint ownership of rows `c_range` inside each plane.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn input(
        &self,
        planes: &[&[f32]],
        c_range: Range<usize>,
        blk: TileBlock<'_>,
        v: *mut f32,
        peaks: &[AtomicU32; MAX_CH],
    ) {
        let (tb, w, tw) = (blk.tb, self.w, self.w / 4);
        let stride = plane_stride(self.c, tb);
        let zero = _mm256_setzero_ps();
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        // Shuffles gather tiles [0,2,4,6,1,3,5,7]. On full eight-tile
        // runs leave this order in GEMM and deinterleave the two outputs
        // once. Rows with a tail need contiguous lanes for masked stores.
        let grouped = tw.is_multiple_of(8);
        let lanes = |v| if grouped { v } else { _mm256_permutevar8x32_ps(v, order) };
        let prev = if grouped {
            _mm256_setr_epi32(0, 4, 5, 6, 0, 1, 2, 3)
        } else {
            _mm256_setr_epi32(0, 0, 4, 1, 5, 2, 6, 3)
        };
        for c in c_range {
            let x = planes[c];
            let mut peak = zero;
            for (ty, tx, n, pos) in blk.segments(tw) {
                for k in (0..n).step_by(8) {
                    let len = (n - k).min(8);
                    debug_assert!(len == 8 || !grouped);
                    let col = (tx + k) * 4;
                    let mut rows = [[zero; 5]; 5];
                    for (j, row) in rows.iter_mut().enumerate() {
                        let y = ty * 4 + j;
                        if y == 0 {
                            continue;
                        }
                        let start = (y - 1) * w + col;
                        let mut tail = [0.; 32];
                        let src = if len == 8 {
                            &x[start..start + 32]
                        } else {
                            tail[..len * 4].copy_from_slice(&x[start..start + len * 4]);
                            &tail
                        };
                        // SAFETY: the input run or zero-extended tail contains 32 floats.
                        let [a, b, c_v, d] =
                            std::array::from_fn(|i| unsafe { _mm256_loadu_ps(src.as_ptr().add(8 * i)) });
                        // Gather four phases. The last phase of the previous
                        // tile supplies the fifth input, or zero in column 0.
                        let ab0 = _mm256_shuffle_ps::<0x44>(a, b);
                        let ab1 = _mm256_shuffle_ps::<0xee>(a, b);
                        let cd0 = _mm256_shuffle_ps::<0x44>(c_v, d);
                        let cd1 = _mm256_shuffle_ps::<0xee>(c_v, d);
                        let d1 = lanes(_mm256_shuffle_ps::<0x88>(ab0, cd0));
                        let d2 = lanes(_mm256_shuffle_ps::<0xdd>(ab0, cd0));
                        let d3 = lanes(_mm256_shuffle_ps::<0x88>(ab1, cd1));
                        let right = _mm256_shuffle_ps::<0xdd>(ab1, cd1);
                        let d4 = lanes(right);
                        let left = if col == 0 { 0. } else { x[start - 1] };
                        let d0 =
                            _mm256_blend_ps::<1>(_mm256_permutevar8x32_ps(right, prev), _mm256_set1_ps(left));
                        *row = [_mm256_sub_ps(d0, d2), d1, d2, d3, _mm256_sub_ps(d4, d2)];
                    }
                    let mask = _mm256_cmpgt_epi32(
                        _mm256_set1_epi32(len as i32),
                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    );
                    for i in 0..5 {
                        let mid = rows[2][i];
                        let col_v = [
                            _mm256_sub_ps(rows[0][i], mid),
                            rows[1][i],
                            mid,
                            rows[3][i],
                            _mm256_sub_ps(rows[4][i], mid),
                        ];
                        for (j, val) in col_v.into_iter().enumerate() {
                            let mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0), val);
                            // An inactive lane can still contain a left halo.
                            let mag =
                                if len == 8 { mag } else { _mm256_and_ps(mag, _mm256_castsi256_ps(mask)) };
                            peak = _mm256_max_ps(peak, mag);
                            let offset = (j * 5 + i) * stride + c * tb + pos + k;
                            // SAFETY: each V row owns tb floats, pos+k+len <= blk.n() <= tb.
                            // Only the active prefix of a short segment is written.
                            unsafe {
                                let ptr = v.add(offset);
                                if len == 8 {
                                    _mm256_storeu_ps(ptr, val)
                                } else {
                                    _mm256_maskstore_ps(ptr, mask, val)
                                }
                            }
                        }
                    }
                }
            }
            let mut lane_peaks = [0f32; 8];
            // SAFETY: lane_peaks has exactly eight elements.
            unsafe { _mm256_storeu_ps(lane_peaks.as_mut_ptr(), peak) };
            // Nonnegative float bits order like unsigned integers. Workers
            // join before the peaks are consumed. Only write on a new high.
            let bits = lane_peaks.into_iter().fold(0., f32::max).to_bits();
            if bits > peaks[c].load(Ordering::Relaxed) {
                peaks[c].fetch_max(bits, Ordering::Relaxed);
            }
            if blk.n() < tb {
                let tail_n = tb - blk.n();
                for j in 0..STAGES {
                    let base = j * stride + c * tb + blk.n();
                    // SAFETY: `c` is owned exclusively by this task and `base + tail_n <= STAGES * stride`.
                    unsafe { std::slice::from_raw_parts_mut(v.add(base), tail_n).fill(0.) };
                }
            }
        }
    }

    // SAFETY: AVX2/FMA available, `m` contains all STAGES planes of this padded block for output channels
    // `o0..o0 + bias.len()`. Only this worker writes its 2×2 tiles of those channels in `out`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn output(
        &self,
        m: &[f32],
        bias: &[f32],
        o0: usize,
        blk: TileBlock<'_>,
        out: *mut f32,
        direct: &Direct<'_>,
    ) -> bool {
        let (tb, tw, ow, oh) = (blk.tb, self.w / 4, self.w / 2, self.h / 2);
        let mo = bias.len();
        let stride = plane_stride(mo, tb);
        let mut nonfinite = _mm256_setzero_si256();
        let exponent = _mm256_set1_epi32(0x7f800000);
        // For an aligned channel dot of magnitude M the linear prefix
        // estimate for accumulated roundoff is u M (C+1)/2.
        let cutoff = _mm256_set1_ps(3e-5 * 4. / (f32::EPSILON * (self.c + 1) as f32));
        let mut buf = [0f32; 4 * MAX_TILES];
        for (lo, &b) in bias.iter().enumerate() {
            let oc = o0 + lo;
            let bv = _mm256_set1_ps(b);
            for k in (0..tb).step_by(8) {
                let load = |r: usize, c: usize| {
                    let off = (r * 5 + c) * stride + lo * tb + k;
                    // SAFETY: the last eight-lane load ends at tb, a multiple of NR.
                    unsafe { _mm256_loadu_ps(m.as_ptr().add(off)) }
                };
                // Only the middle row or column of products is shared.
                let mut peak = _mm256_setzero_ps();
                for i in 0..5 {
                    let magnitude = |x| _mm256_andnot_ps(_mm256_set1_ps(-0.), x);
                    peak = _mm256_max_ps(peak, magnitude(load(i, 2)));
                    if i != 2 {
                        peak = _mm256_max_ps(peak, magnitude(load(2, i)));
                    }
                }
                let pairs: [[__m256; 2]; 5] = std::array::from_fn(|i| {
                    let mid = load(i, 2);
                    [
                        _mm256_add_ps(mid, _mm256_add_ps(load(i, 0), load(i, 1))),
                        _mm256_add_ps(mid, _mm256_add_ps(load(i, 3), load(i, 4))),
                    ]
                });
                for j in 0..2 {
                    let mut finish = |col: usize| {
                        let sides = _mm256_add_ps(pairs[j * 3][col], pairs[j * 3 + 1][col]);
                        let z = _mm256_add_ps(_mm256_add_ps(pairs[2][col], sides), bv);
                        // Test before SiLU. A finite input difference or partial
                        // product can overflow even with finite cached filters.
                        let bits = _mm256_and_si256(_mm256_castps_si256(z), exponent);
                        nonfinite = _mm256_or_si256(nonfinite, _mm256_cmpeq_epi32(bits, exponent));
                        crate::cpu::elementwise::silu8(z)
                    };
                    let (a, b_v) = (finish(0), finish(1));
                    let (lo_v, hi_v) = (_mm256_unpacklo_ps(a, b_v), _mm256_unpackhi_ps(a, b_v));
                    let (first, second) = if tw.is_multiple_of(8) {
                        // Swap the middle two output pairs in each register.
                        let swap = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(v)));
                        (swap(lo_v), swap(hi_v))
                    } else {
                        (
                            _mm256_permute2f128_ps::<0x20>(lo_v, hi_v),
                            _mm256_permute2f128_ps::<0x31>(lo_v, hi_v),
                        )
                    };
                    // SAFETY: row j holds 2*tb floats. k+8 <= tb <= MAX_TILES.
                    unsafe {
                        let dst = buf.as_mut_ptr().add(j * 2 * tb + 2 * k);
                        _mm256_storeu_ps(dst, first);
                        _mm256_storeu_ps(dst.add(8), second);
                    }
                }
                let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(peak, cutoff)) as u32;
                if mask != 0 {
                    let hits = mask.count_ones() as usize;
                    if direct.count.fetch_add(hits, Ordering::Relaxed) + hits > direct.limit {
                        return false;
                    }
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let pos = k + if tw.is_multiple_of(8) { lane % 4 * 2 + lane / 4 } else { lane };
                        if pos < blk.n() {
                            let Some(z) = direct.tile(oc, blk.t0 + pos, b) else {
                                return false;
                            };
                            buf[2 * pos..2 * pos + 2].copy_from_slice(&z[..2]);
                            buf[2 * (tb + pos)..2 * (tb + pos) + 2].copy_from_slice(&z[2..]);
                        }
                    }
                }
            }
            for (ty, tx, n, pos) in blk.segments(tw) {
                // SAFETY: pos+n <= tb, 2*ty+1 < oh and 2*(tx+n) <= ow.
                // Each segment corresponds to a distinct span of both rows.
                unsafe {
                    let dst = out.add((oc * oh + 2 * ty) * ow + 2 * tx);
                    dst.copy_from_nonoverlapping(buf.as_ptr().add(pos * 2), n * 2);
                    dst.add(ow).copy_from_nonoverlapping(buf.as_ptr().add((pos + tb) * 2), n * 2);
                }
            }
        }
        _mm256_movemask_epi8(nonfinite) == 0
    }
}

// Offset adjacent transform planes by one cache line, avoiding the
// power-of-two strides that otherwise map 25 streams to the same sets.
fn plane_stride(channels: usize, tb: usize) -> usize {
    channels * tb + 16
}

// Setup and work distribution dominate on small maps. Gate strictly on shapes
// verified faster than shifted-rows GEMM across 1/8/28 threads.
fn worth_transforming(c: usize, o: usize, hw: usize, w: usize) -> bool {
    if w >= 64 {
        (c >= 16 && o >= 32 && hw >= 48 * 1024)
            || (c >= 32 && o >= 64 && hw >= 12 * 1024)
            || (c >= 64 && o >= 64 && hw >= 3_840)
    } else {
        // 40 <= w < 64: ungrouped tile permutes + small tile counts only pay off on wide channels.
        c >= 128 && o >= 128 && hw >= 960 && c.saturating_mul(o).saturating_mul(hw) >= 24_000_000
    }
}

#[cfg(test)]
mod tests;
