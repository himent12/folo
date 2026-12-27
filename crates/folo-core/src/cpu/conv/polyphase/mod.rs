//! Two stride-two outputs from five input samples and three filter taps.
//!
//! For a padded row d and kernel g define
//! `V = [d0-d2, d1, d2, d3, d4-d2]`, `U = [g0, g1, g0+g2, g1, g2]`.
//! The first three and last three products of U and V give the two outputs,
//! sharing the center product. Apply this identity independently down and
//! across. Each 2x2 tile then uses 25 channel dot products instead of 36.
//! Only four filter entries per axis are distinct, so cache just 16 planes.

mod kernel;

use std::sync::RwLockReadGuard;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use smallvec::SmallVec;

use super::winograd::{TileBlock, Tiles, try_transform_weights_g};
use crate::backend::Conv2dParams;
use crate::cpu::elementwise::SendPtr;
use crate::cpu::gemm::{MR, NR, with_scratch};
use crate::cpu::{alloc_uninit, derived_key, f32s, has_avx2_fma, par_for, recycle, run_par, snapshot_into};
use crate::ops::with_views_dyn;
use crate::storage::StorageCell;
use crate::{CpuStorage, DType, Layout, Result, Storage, Tensor};
use kernel::Direct;

pub(super) const STAGES: usize = 25;
pub(super) const MAX_TILES: usize = 128;
pub(super) const MAX_CH: usize = 512;
const M_SCRATCH_TARGET: usize = 1 << 17;
const VALL_BUDGET_FLOATS: usize = 1 << 23;
const _: () =
    assert!(NR.is_multiple_of(8) && MAX_TILES.is_multiple_of(NR) && super::winograd::SEG.is_multiple_of(8));

const DERIVED_TAG: &str = "stride 2, 3x3, 16 filter planes";

/// Cached 16-plane polyphase filter transform plus per-`(o, c)` maximum magnitudes for cancellation screening.
pub(super) struct PolyphaseFilter {
    pub(super) packed: Vec<f32>,
    max_abs: Vec<f32>,
}

impl PolyphaseFilter {
    fn new(w: &[f32], o: usize, c: usize) -> Option<Self> {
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

/// Contiguous per-image channel slice metadata for one input tensor.
#[derive(Clone, Copy)]
pub(super) struct LockedPart<'a> {
    pub(super) x: &'a Tensor,
    pub(super) offset: usize,
    pub(super) img_stride: usize,
    pub(super) c: usize,
    pub(super) gen_id: u64,
}

/// Zero-copy or pre-materialized input planes for `Grid::compute`.
///
/// The `Locked` variant holds NO `RwLockReadGuard` across Rayon fork/join points: each non-nested
/// leaf task acquires non-blocking `try_read()` guards in strict pointer-address order, validates the
/// write-invalidated generation marker (covering both `write()` and `write_unversioned()`), runs pure
/// SIMD compute with zero Rayon calls, and drops the guards before returning.
#[derive(Clone, Copy)]
pub(super) enum PlanesSrc<'a> {
    Slices(&'a [&'a [f32]]),
    Locked { parts: &'a [LockedPart<'a>], img: usize },
}

#[derive(Clone, Copy)]
pub(super) enum WeightsSrc<'a> {
    Slice(&'a [f32]),
    Locked { w: &'a Tensor, start: usize, end: usize, gen_id: u64 },
}

/// Acquire non-blocking deduplicated `try_read()` guards in strict cell-address order and validate every
/// storage's write-invalidated generation marker before passing their `f32` slices to `f`.
#[inline]
pub(super) fn with_locked_cells<R>(
    cells: &[(&StorageCell, u64)],
    f: impl FnOnce(&[&[f32]]) -> Option<R>,
) -> Option<R> {
    let mut unique: SmallVec<[(&StorageCell, u64); 9]> = SmallVec::new();
    for &(cell, gen_id) in cells {
        if let Some(&(_, prev)) = unique.iter().find(|&&(u, _)| std::ptr::eq(u, cell)) {
            if prev != gen_id {
                return None;
            }
        } else {
            unique.push((cell, gen_id));
        }
    }
    unique.sort_unstable_by_key(|&(cell, _)| cell as *const StorageCell as usize);
    let mut guards: SmallVec<[RwLockReadGuard<'_, Storage>; 9]> = SmallVec::with_capacity(unique.len());
    for &(cell, gen_id) in &unique {
        let g = cell.try_read()?;
        if cell.write_generation() != gen_id {
            return None;
        }
        guards.push(g);
    }
    let mut unique_slices: SmallVec<[&[f32]; 9]> = SmallVec::with_capacity(guards.len());
    for g in &guards {
        let Storage::Cpu(CpuStorage::F32(v)) = &**g else { return None };
        unique_slices.push(v.as_slice());
    }
    let mut mapped: SmallVec<[&[f32]; 9]> = SmallVec::with_capacity(cells.len());
    for &(cell, _) in cells {
        let idx = unique.iter().position(|&(u, _)| std::ptr::eq(u, cell))?;
        mapped.push(unique_slices[idx]);
    }
    f(&mapped)
}

impl PlanesSrc<'_> {
    #[inline]
    fn with_planes<R>(&self, c: usize, hw: usize, f: impl FnOnce(&[&[f32]]) -> R) -> Option<R> {
        match *self {
            Self::Slices(p) => Some(f(p)),
            Self::Locked { parts, img } if parts.len() == 1 => {
                let p = parts[0];
                let guard = p.x.cell().try_read()?;
                if p.x.cell().write_generation() != p.gen_id {
                    return None;
                }
                let Storage::Cpu(CpuStorage::F32(data)) = &*guard else { return None };
                let start = p.offset.checked_add(img.checked_mul(p.img_stride)?)?;
                let end = start.checked_add(p.c.checked_mul(hw)?)?;
                let slice = data.get(start..end)?;
                let mut planes: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                for (dst, ch) in planes[..c].iter_mut().zip(slice.chunks_exact(hw)) {
                    *dst = ch;
                }
                Some(f(&planes[..c]))
            }
            Self::Locked { parts, img } => {
                let mut cells: SmallVec<[(&StorageCell, u64); 8]> = SmallVec::with_capacity(parts.len());
                for p in parts {
                    cells.push((p.x.cell(), p.gen_id));
                }
                with_locked_cells(&cells, |slices| {
                    let mut planes: [&[f32]; MAX_CH] = [&[]; MAX_CH];
                    let mut ci = 0;
                    for (p, &data) in parts.iter().zip(slices) {
                        let start = p.offset.checked_add(img.checked_mul(p.img_stride)?)?;
                        let end = start.checked_add(p.c.checked_mul(hw)?)?;
                        let slice = data.get(start..end)?;
                        for ch in slice.chunks_exact(hw) {
                            planes[ci] = ch;
                            ci += 1;
                        }
                    }
                    debug_assert_eq!(ci, c);
                    Some(f(&planes[..c]))
                })
            }
        }
    }
}

fn img_part_layout(t: &Tensor, hw: usize) -> Option<(usize, usize, usize)> {
    let l = t.layout();
    let s = l.strides();
    let [n, c, h, w] = *t.dims() else { return None };
    let ok = (w <= 1 || s[3] == 1) && (h <= 1 || s[2] == w) && (c <= 1 || s[1] == hw);
    (ok && n > 0 && c > 0 && hw > 0).then(|| (l.offset(), if n <= 1 { c * hw } else { s[0] }, c))
}

/// Copy one strided `[N, C_i, H, W]` input into channel-concatenated `[N, C_total, H, W]` output serially.
fn gather_part_into(src: &[f32], l: &Layout, c_off: usize, c_total: usize, hw: usize, out: &mut [f32]) {
    let [n, ci, h, w] = *l.dims() else { unreachable!("checked 4-D") };
    if ci == c_total && c_off == 0 {
        snapshot_into(src, l, out);
        return;
    }
    let s = l.strides();
    let plan = crate::layout::RowPlan::new(&[ci, h, w], [&s[1..]], [0]);
    for img in 0..n {
        let base_in = l.offset() + img * s[0];
        let base_out = (img * c_total + c_off) * hw;
        plan.for_rows(0..plan.rows, |row_i, [off]| {
            let dst = &mut out[base_out + row_i * plan.len..base_out + (row_i + 1) * plan.len];
            let src_off = base_in + off;
            if plan.inner[0] == 1 {
                dst.copy_from_slice(&src[src_off..src_off + plan.len]);
            } else {
                for (j, v) in dst.iter_mut().enumerate() {
                    *v = src[src_off + j * plan.inner[0]];
                }
            }
        });
    }
}

/// Lock-free automatic CPU inference polyphase dispatch for `conv2d_act` and `conv2d_act_cat`
/// (stride-two `3×3`, padding `1`, dilation `1`, groups `1`, SiLU + bias). Releases all storage read
/// guards before entering Rayon so no guard is ever held across parallel work.
pub(crate) fn try_conv2d_act_cat_polyphase(
    xs: &[&Tensor],
    weight: &Tensor,
    bias: &Tensor,
    p: &Conv2dParams,
) -> Result<Option<Tensor>> {
    if !has_avx2_fma()
        || crate::is_grad_enabled()
        || xs.is_empty()
        || p.stride != [2, 2]
        || p.padding != [1, 1]
        || p.dilation != [1, 1]
        || p.groups != 1
        || !weight.device().is_cpu()
        || weight.dtype() != DType::F32
        || !bias.device().is_cpu()
        || bias.dtype() != DType::F32
    {
        return Ok(None);
    }
    let [o, cin, 3, 3] = *weight.dims() else { return Ok(None) };
    let [n, _, h, w] = *xs[0].dims() else { return Ok(None) };
    if n == 0 || bias.dims() != [o] {
        return Ok(None);
    }
    let mut c = 0usize;
    for &x in xs {
        if !x.device().is_cpu() || x.dtype() != DType::F32 {
            return Ok(None);
        }
        let [nx, cx, hx, wx] = *x.dims() else { return Ok(None) };
        if (nx, hx, wx) != (n, h, w) || cx == 0 {
            return Ok(None);
        }
        let Some(next) = c.checked_add(cx) else { return Ok(None) };
        c = next;
    }
    if cin != c || !(1..=MAX_CH).contains(&c) || !(1..=MAX_CH).contains(&o) {
        return Ok(None);
    }
    let Some(hw) = h.checked_mul(w) else { return Ok(None) };
    if h < 4
        || w < 40
        || !h.is_multiple_of(4)
        || !w.is_multiple_of(4)
        || hw.checked_mul(c.max(o)).is_none_or(|v| v > isize::MAX as usize / size_of::<f32>())
        || !worth_transforming(c, o, hw, w)
    {
        return Ok(None);
    }
    let Some(out_elems) = n.checked_mul(o).and_then(|v| v.checked_mul(hw / 4)) else {
        return Ok(None);
    };
    let Some(in_elems) = n.checked_mul(c).and_then(|v| v.checked_mul(hw)) else {
        return Ok(None);
    };

    // Decide zero-copy vs single-lock snapshot BEFORE taking any lock so every scratch/output buffer is
    // allocated outside storage read guards (`snapshot.rs:29-32`).
    let w_range = weight.layout().contiguous_range();
    let mut part_layouts: SmallVec<[(usize, usize, usize); 8]> = SmallVec::with_capacity(xs.len());
    if xs.len() <= 8 && w_range.is_some() {
        for &x in xs {
            if let Some(pl) = img_part_layout(x, hw) {
                part_layouts.push(pl);
            } else {
                break;
            }
        }
    }
    let zero_copy = w_range.is_some() && part_layouts.len() == xs.len();

    let mut out = alloc_uninit(out_elems);
    let mut b_buf = alloc_uninit(o);
    let mut a_buf = (!zero_copy).then(|| alloc_uninit(in_elems));
    let mut f_buf = (!zero_copy).then(|| alloc_uninit(weight.numel()));

    let mut ts: SmallVec<[&Tensor; 10]> = SmallVec::with_capacity(xs.len() + 2);
    ts.extend_from_slice(xs);
    ts.push(weight);
    ts.push(bias);
    let k = xs.len();

    let snap_res = with_views_dyn(&ts, |vs| -> Result<_> {
        const OP: &str = "downsample_silu";
        let (xvs, wv, bv) = (&vs[..k], vs[k], vs[k + 1]);
        let wt_data = f32s(&wv, OP)?;
        let b_data = f32s(&bv, OP)?;
        if zero_copy {
            let wr = w_range.as_ref().unwrap();
            let Some(wt_slice) = wt_data.get(wr.clone()) else {
                return Ok((None, SmallVec::new(), 0u64));
            };
            for (xv, &(off, img_stride, cx)) in xvs.iter().zip(&part_layouts) {
                let xd = f32s(xv, OP)?;
                let last_start = (n - 1).checked_mul(img_stride).and_then(|s| off.checked_add(s));
                let last_end = last_start.and_then(|s| s.checked_add(cx * hw));
                if last_end.is_none_or(|e| e > xd.len()) {
                    return Ok((None, SmallVec::new(), 0u64));
                }
            }
            let filter =
                wv.derived(derived_key(DERIVED_TAG, wv.layout), || PolyphaseFilter::new(wt_slice, o, c));
            if filter.is_none() {
                return Ok((None, SmallVec::new(), 0u64));
            }
            snapshot_into(b_data, bv.layout, &mut b_buf);
            let mut x_gens: SmallVec<[u64; 8]> = SmallVec::with_capacity(k);
            for &x in xs {
                x_gens.push(x.cell().write_generation());
            }
            let w_gen = weight.cell().write_generation();
            Ok((Some(filter), x_gens, w_gen))
        } else {
            let f_dst = f_buf.as_mut().unwrap();
            let a_dst = a_buf.as_mut().unwrap();
            snapshot_into(wt_data, wv.layout, f_dst);
            let filter =
                wv.derived(derived_key(DERIVED_TAG, wv.layout), || PolyphaseFilter::new(f_dst, o, c));
            if filter.is_none() {
                return Ok((None, SmallVec::new(), 0u64));
            }
            let mut c_off = 0usize;
            for xv in xvs {
                let xd = f32s(xv, OP)?;
                gather_part_into(xd, xv.layout, c_off, c, hw, a_dst);
                c_off += xv.shape().dims()[1];
            }
            snapshot_into(b_data, bv.layout, &mut b_buf);
            Ok((Some(filter), SmallVec::new(), 0u64))
        }
    });

    let cleanup = |a: Option<Vec<f32>>, f: Option<Vec<f32>>, b: Vec<f32>| {
        if let Some(v) = a {
            recycle(v);
        }
        if let Some(v) = f {
            recycle(v);
        }
        recycle(b);
    };

    let (filter_opt, x_gens, w_gen) = match snap_res {
        Ok(v) => v,
        Err(err) => {
            cleanup(a_buf, f_buf, b_buf);
            recycle(out);
            return Err(err);
        }
    };
    let Some(u) = filter_opt.as_ref().and_then(|arc| (**arc).as_ref()) else {
        cleanup(a_buf, f_buf, b_buf);
        recycle(out);
        return Ok(None);
    };

    let grid = Grid { c, o, h, w };
    let ohw = hw / 4;
    let mut ok = true;
    if zero_copy {
        let wr = w_range.unwrap();
        let mut locked: SmallVec<[LockedPart<'_>; 8]> = SmallVec::with_capacity(k);
        for ((&x, &(offset, img_stride, cx)), &gen_id) in xs.iter().zip(&part_layouts).zip(&x_gens) {
            locked.push(LockedPart { x, offset, img_stride, c: cx, gen_id });
        }
        let w_src = WeightsSrc::Locked { w: weight, start: wr.start, end: wr.end, gen_id: w_gen };
        for (img, out_img) in out.chunks_exact_mut(o * ohw).enumerate() {
            if !grid.compute(PlanesSrc::Locked { parts: &locked, img }, w_src, u, &b_buf, out_img) {
                ok = false;
                break;
            }
        }
        if ok
            && (weight.cell().write_generation() != w_gen
                || locked.iter().any(|p| p.x.cell().write_generation() != p.gen_id))
        {
            ok = false;
        }
    } else {
        let a_slice = a_buf.as_deref().unwrap();
        let f_slice = f_buf.as_deref().unwrap();
        for (img, out_img) in out.chunks_exact_mut(o * ohw).enumerate() {
            let img_slice = &a_slice[img * c * hw..(img + 1) * c * hw];
            let mut planes: [&[f32]; MAX_CH] = [&[]; MAX_CH];
            for (dst, ch) in planes[..c].iter_mut().zip(img_slice.chunks_exact(hw)) {
                *dst = ch;
            }
            if !grid.compute(PlanesSrc::Slices(&planes[..c]), WeightsSrc::Slice(f_slice), u, &b_buf, out_img)
            {
                ok = false;
                break;
            }
        }
    }

    cleanup(a_buf, f_buf, b_buf);
    if !ok {
        recycle(out);
        return Ok(None);
    }
    Tensor::from_vec(out, [n, o, h / 2, w / 2]).map(Some)
}

/// Try a 3×3 stride-two SiLU convolution with one pixel of zero padding,
/// unit dilation and one group. For batch-one CPU F32 inference only.
/// Returns `None` for unsupported or small shapes, excessive transformed
/// product scales, or a nonfinite filter transform or reconstructed value.
/// Callers must then run the ordinary convolution. The different summation
/// order can cause small numerical differences.
pub fn try_downsample_silu(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    if !matches!(x.dims(), [1, _, _, _]) {
        return Ok(None);
    }
    let p = Conv2dParams { stride: [2, 2], padding: [1, 1], dilation: [1, 1], groups: 1 };
    try_conv2d_act_cat_polyphase(&[x], weight, bias, &p)
}

pub(super) struct Grid {
    pub(super) c: usize,
    pub(super) o: usize,
    pub(super) h: usize,
    pub(super) w: usize,
}

impl Grid {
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

        // With all output channels in one task, target 256 KiB of V + M per
        // worker so concurrent blocks can share L2. One worker benefits from
        // wider GEMMs. Keep the wider budget on AVX-512 too, so blocks can
        // still pair adjacent NR panels. Larger grids split M below.
        let split_output = c + o > 192;
        let block_budget =
            if threads > 1 && !split_output && !crate::cpu::gemm::uses_avx512() { 1 << 16 } else { 1 << 18 };
        let sp_cache = (block_budget / (STAGES * (c + o).min(256))).max(NR) / NR * NR;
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
        let tb = if threads == 1 && split_output { tb2 } else { tb_single };
        let blocks = tiles.div_ceil(tb);
        let vs = plane_stride(c, tb);
        let oparts = if split_output { (STAGES * o * tb).div_ceil(M_SCRATCH_TARGET).clamp(1, pm) } else { 1 };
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
}

// Offset adjacent transform planes by one cache line, avoiding the
// power-of-two strides that otherwise map 25 streams to the same sets.
pub(super) fn plane_stride(channels: usize, tb: usize) -> usize {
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
