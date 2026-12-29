//! Lock-safe, zero-copy CPU drivers for [`Tensor::rope2d`] and [`Tensor::qkv_qk_norm_rope2d`] (forward &
//! backward).
//!
//! All logical dimensions and byte sizes are checked against `usize` overflow and `isize::MAX` before any
//! allocation or raw-pointer indexing.
//!
//! Serial paths allocate any strided/`F16` gather scratch before locking, then borrow contiguous `F32` views
//! (or gather/convert strided and `F16` views serially) under one deduplicated set of storage read guards
//! with zero Rayon calls and zero scratch/output allocations while locked. Parallel paths pack all small weight/RoPE
//! tables into one flat buffer (stack-backed up to 8 KiB) and validate large contiguous `F32` inputs under
//! one deduplicated read lock, release all guards before entering Rayon, and read large contiguous tensors
//! per task via non-blocking `try_with_views_dyn` guarded by [`Tensor::storage_write_generation`]. If any
//! concurrent writer intervenes, every operand — including all tables — is re-snapshotted together under one
//! deduplicated lock and executed serially, so tasks can neither deadlock nor observe a torn or aliased mix.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod backward;
mod kernels;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

pub(crate) use backward::qkv_qk_norm_rope2d_bwd_cpu;

use crate::backend::View;
use crate::cpu::elementwise::SendPtr;
use crate::cpu::{PooledSlice, alloc_uninit, f32s, run_par, snapshot_into};
use crate::ops::try_with_views_dyn;
use crate::{CpuStorage, DType, Error, Result, Shape, Storage, Tensor};

use kernels::{QkvFwdOut, QkvKernelCfg, RopeTables, qkv_fwd_tile, rope2d_rows};

/// Minimum output elements per Q/K/V plane to dispatch `qkv_qk_norm_rope2d` in parallel.
const QKV_PAR_MIN: usize = 24_576;

/// Minimum output elements to dispatch `rope2d` in parallel across `(b * heads * gh)` rows.
const ROPE_PAR_MIN: usize = 131_072;

/// Stack buffer capacity (floats) for packing tiny RoPE / RMSNorm tables without heap allocation (8 KiB).
const TABLE_STACK_CAP: usize = 2048;

/// Configuration passed from `ops::rope` into the CPU `qkv_qk_norm_rope2d` forward/backward drivers.
#[derive(Clone, Copy)]
pub(crate) struct QkvCpuParams<'a> {
    pub b: usize,
    pub n: usize,
    pub h: usize,
    pub hd: usize,
    pub qk_norm: bool,
    pub w_q: Option<&'a Tensor>,
    pub w_k: Option<&'a Tensor>,
    pub eps_q: f32,
    pub eps_k: f32,
    pub rope2d: Option<(&'a Tensor, &'a Tensor, &'a Tensor, &'a Tensor, usize, usize)>,
}

/// Checked product of `dims`, verifying that all non-zero dimension products fit in `usize` and
/// `elems * size_of::<f32>() <= isize::MAX` so neither empty-tensor `Shape::numel()` nor raw pointer
/// offsets / `from_raw_parts_mut` slices can overflow or wrap.
pub(super) fn checked_f32_len(dims: &[usize], op: &'static str, shape: &Shape) -> Result<usize> {
    let mut nz_prod = 1usize;
    let mut has_zero = false;
    for &d in dims {
        if d == 0 {
            has_zero = true;
        } else {
            nz_prod = nz_prod
                .checked_mul(d)
                .ok_or_else(|| Error::invalid_shape(op, shape, "element count overflows usize"))?;
        }
    }
    let elems = if has_zero { 0 } else { nz_prod };
    let bytes = elems
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| Error::invalid_shape(op, shape, "buffer size exceeds isize::MAX bytes"))?;
    let _ = bytes;
    Ok(elems)
}

/// Deadlock-free multi-storage read acquisition: acquires every distinct storage cell via non-blocking
/// `try_with_views_dyn`, dropping any partial read guards and yielding on contention so concurrent
/// multi-tensor writers (e.g., `Tensor::scale_many_(&[&w_k, &w_q], ...)`) can never AB-BA deadlock.
pub(super) fn with_views_deadlock_free<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    let mut f = Some(f);
    loop {
        if let Some(res) = try_with_views_dyn(ts, |vs| (f.take().unwrap())(vs)) {
            return res;
        }
        std::thread::yield_now();
    }
}

#[inline]
pub(super) fn cast_dt(t: Tensor, dt: DType) -> Result<Tensor> {
    if t.dtype() == dt { Ok(t) } else { crate::with_no_grad(|| t.to_dtype(dt)) }
}

/// Serial, lock-safe gather of an `F32` or `F16` CPU view into a pre-allocated `f32` buffer.
/// Never allocates and never enters Rayon.
pub(super) fn gather_float_into(v: &View<'_>, out: &mut [f32], op: &'static str) -> Result<()> {
    match v.storage.as_cpu(op)? {
        CpuStorage::F32(src) => {
            if !v.layout.fits(src.len()) {
                return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
            }
            snapshot_into(src, v.layout, out);
            Ok(())
        }
        CpuStorage::F16(src) => {
            if !v.layout.fits(src.len()) {
                return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
            }
            assert_eq!(out.len(), checked_f32_len(v.layout.dims(), op, v.shape())?);
            if out.is_empty() {
                return Ok(());
            }
            if let Some(r) = v.layout.contiguous_range() {
                for (dst, &val) in out.iter_mut().zip(&src[r]) {
                    *dst = val.to_f32();
                }
                return Ok(());
            }
            let plan =
                crate::layout::RowPlan::new(v.layout.dims(), [v.layout.strides()], [v.layout.offset()]);
            plan.for_rows(0..plan.rows, |i, [offset]| {
                let row = &mut out[i * plan.len..(i + 1) * plan.len];
                if plan.inner[0] == 1 {
                    for (dst, &val) in row.iter_mut().zip(&src[offset..offset + plan.len]) {
                        *dst = val.to_f32();
                    }
                } else {
                    for (j, dst) in row.iter_mut().enumerate() {
                        *dst = src[offset + j * plan.inner[0]].to_f32();
                    }
                }
            });
            Ok(())
        }
        other => Err(Error::DTypeMismatch { op, expected: DType::F32, got: other.dtype() }),
    }
}

/// Flat contiguous storage for small parameter tables: stack-backed when `<= TABLE_STACK_CAP`, else pooled.
#[allow(clippy::large_enum_variant)]
pub(super) enum FlatBuf {
    Stack([f32; TABLE_STACK_CAP], usize),
    Heap(PooledSlice<'static>),
}

impl FlatBuf {
    pub(super) fn alloc(len: usize) -> Self {
        if len <= TABLE_STACK_CAP {
            Self::Stack([0.0; TABLE_STACK_CAP], len)
        } else {
            Self::Heap(PooledSlice::Owned(alloc_uninit(len)))
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Stack(a, n) => &a[..*n],
            Self::Heap(s) => s,
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            Self::Stack(a, n) => &mut a[..*n],
            Self::Heap(PooledSlice::Owned(v)) => v.as_mut_slice(),
            Self::Heap(PooledSlice::Borrowed(_)) => unreachable!(),
        }
    }
}

/// Pre-allocated scratch for a single tensor in a serial read-locked block (only allocated if strided or F16).
pub(super) struct SerialPrep {
    range: Option<Range<usize>>,
    scratch: Option<PooledSlice<'static>>,
}

impl SerialPrep {
    /// Must be called BEFORE acquiring any storage read lock (`alloc_uninit` under `poison_uninit` may use Rayon).
    pub(super) fn new(t: &Tensor, len: usize) -> Self {
        let range = (t.dtype() == DType::F32).then(|| t.layout().contiguous_range()).flatten();
        let scratch = range.is_none().then(|| PooledSlice::Owned(alloc_uninit(len)));
        Self { range, scratch }
    }

    /// Borrow a contiguous `F32` view directly, or gather/convert strided or `F16` views serially into scratch.
    pub(super) fn as_slice<'a>(&'a mut self, v: &View<'a>, op: &'static str) -> Result<&'a [f32]> {
        if let Some(ref r) = self.range {
            let data = f32s(v, op)?;
            return data
                .get(r.clone())
                .ok_or_else(|| Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
        }
        let Some(PooledSlice::Owned(buf)) = self.scratch.as_mut() else { unreachable!() };
        gather_float_into(v, buf, op)?;
        Ok(buf.as_slice())
    }
}

/// Packed flat-buffer descriptor for optional 2-D RoPE `(cos_h, sin_h, cos_w, sin_w)` table views.
struct RopeLayout {
    idxs: [usize; 4],
    ranges: [Range<usize>; 4],
    gh: usize,
    gw: usize,
}

/// Descriptor of optional `(w_q, w_k, cos_h, sin_h, cos_w, sin_w)` table tensor slots and byte ranges.
struct TableLayout {
    wq: Option<(usize, Range<usize>)>,
    wk: Option<(usize, Range<usize>)>,
    rope: Option<RopeLayout>,
    total_len: usize,
}

impl TableLayout {
    /// Append every present table tensor to `ts` and compute its checked flat offset range in `FlatBuf`.
    fn append<'a, const N: usize>(
        p: &QkvCpuParams<'a>,
        ts: &mut SmallVec<[&'a Tensor; N]>,
        op: &'static str,
    ) -> Result<Self> {
        let mut cursor = 0usize;
        let mut push = |t: &'a Tensor, len: usize| -> Result<(usize, Range<usize>)> {
            let idx = ts.len();
            ts.push(t);
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| Error::invalid_shape(op, t.shape(), "table buffer length overflow"))?;
            let r = cursor..end;
            cursor = end;
            Ok((idx, r))
        };
        let wq = p.w_q.map(|t| push(t, p.hd)).transpose()?;
        let wk = p.w_k.map(|t| push(t, p.hd)).transpose()?;
        let rope = p
            .rope2d
            .map(|(ch, sh, cw, sw, gh, gw)| {
                let q = p.hd / 4;
                let hq = checked_f32_len(&[gh, q], op, ch.shape())?;
                let wq_len = checked_f32_len(&[gw, q], op, cw.shape())?;
                let (i0, r0) = push(ch, hq)?;
                let (i1, r1) = push(sh, hq)?;
                let (i2, r2) = push(cw, wq_len)?;
                let (i3, r3) = push(sw, wq_len)?;
                Ok::<_, Error>(RopeLayout { idxs: [i0, i1, i2, i3], ranges: [r0, r1, r2, r3], gh, gw })
            })
            .transpose()?;
        let _ = checked_f32_len(&[cursor], op, &Shape::new(&[cursor]))?;
        Ok(Self { wq, wk, rope, total_len: cursor })
    }

    /// Gather all present table views serially into `dst` under an already-held deduplicated read lock.
    fn gather_from_views(&self, vs: &[View<'_>], dst: &mut [f32], op: &'static str) -> Result<()> {
        if let Some((idx, ref r)) = self.wq {
            gather_float_into(&vs[idx], &mut dst[r.clone()], op)?;
        }
        if let Some((idx, ref r)) = self.wk {
            gather_float_into(&vs[idx], &mut dst[r.clone()], op)?;
        }
        if let Some(ref rl) = self.rope {
            for k in 0..4 {
                gather_float_into(&vs[rl.idxs[k]], &mut dst[rl.ranges[k].clone()], op)?;
            }
        }
        Ok(())
    }

    fn as_cfg<'a>(&self, p: &QkvCpuParams<'_>, buf: &'a [f32]) -> QkvKernelCfg<'a> {
        QkvKernelCfg {
            qk_norm: p.qk_norm,
            wq: self.wq.as_ref().map(|(_, r)| &buf[r.clone()]),
            wk: self.wk.as_ref().map(|(_, r)| &buf[r.clone()]),
            eps_q: p.eps_q,
            eps_k: p.eps_k,
            rope: self.rope.as_ref().map(|rl| RopeTables {
                ch: &buf[rl.ranges[0].clone()],
                sh: &buf[rl.ranges[1].clone()],
                cw: &buf[rl.ranges[2].clone()],
                sw: &buf[rl.ranges[3].clone()],
                gh: rl.gh,
                gw: rl.gw,
                q: p.hd / 4,
            }),
        }
    }
}

/// Pre-allocated scratch and optional contiguous `F32` range for one [`ParInput`].
type ParPrealloc = (Option<Range<usize>>, Option<PooledSlice<'static>>);

/// Either a borrowed contiguous `F32` tensor verified per-task via write generation, or a private `f32` copy.
enum ParInput<'a> {
    Locked(&'a Tensor, Range<usize>, u64),
    Owned(PooledSlice<'static>),
}

impl<'a> ParInput<'a> {
    /// Pre-allocate scratch (outside locks) for a tensor that cannot be borrowed directly as contiguous `F32`.
    fn prealloc(t: &'a Tensor, len: usize) -> ParPrealloc {
        let range = (t.dtype() == DType::F32).then(|| t.layout().contiguous_range()).flatten();
        let scratch = range.is_none().then(|| PooledSlice::Owned(alloc_uninit(len)));
        (range, scratch)
    }

    /// Finalize under a held deduplicated read guard: validate contiguous `F32` bounds + record write
    /// generation, or gather/convert strided or `F16` views serially into pre-allocated scratch.
    pub(super) fn finalize_under_lock(
        t: &'a Tensor,
        v: &View<'_>,
        range: Option<Range<usize>>,
        mut scratch: Option<PooledSlice<'static>>,
        op: &'static str,
    ) -> Result<Self> {
        if let Some(r) = range {
            let data = f32s(v, op)?;
            if data.get(r.clone()).is_none() {
                return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
            }
            return Ok(Self::Locked(t, r, t.storage_write_generation()));
        }
        let Some(PooledSlice::Owned(ref mut out)) = scratch else { unreachable!() };
        gather_float_into(v, out, op)?;
        Ok(Self::Owned(scratch.unwrap()))
    }

    pub(super) fn check_gen(&self) -> bool {
        match self {
            Self::Locked(t, _, wgen) => t.storage_write_generation() == *wgen,
            Self::Owned(_) => true,
        }
    }
}

// ---------- 1. Standalone 2-D RoPE (CPU F32 & F16) ----------

/// Vectorized, lock-safe CPU implementation of [`Tensor::rope2d`] (forward and inverse).
///
/// Natively gathers both `F32` and `F16` operands serially without entering Rayon (public `Tensor::rope2d`
/// accepts `F16` RoPE tables alongside `F32` CPU activations).
pub(crate) fn rope2d_cpu(
    x: &Tensor,
    cos_h: &Tensor,
    sin_h: &Tensor,
    cos_w: &Tensor,
    sin_w: &Tensor,
    inverse: bool,
) -> Result<Tensor> {
    const OP: &str = "rope2d";
    let ((b, heads, n, d), (gh, q), (gw, _)) = (x.dims4()?, cos_h.dims2()?, cos_w.dims2()?);
    let total = checked_f32_len(&[b, heads, n, d], OP, x.shape())?;
    let dt = x.dtype();
    if total == 0 {
        return Tensor::zeros_with(x.shape(), dt, x.device());
    }
    let total_rows = checked_f32_len(&[b, heads, gh], OP, x.shape())?;
    let row_len = checked_f32_len(&[gw, d], OP, x.shape())?;
    let hq = checked_f32_len(&[gh, q], OP, cos_h.shape())?;
    let wq = checked_f32_len(&[gw, q], OP, cos_w.shape())?;
    let tab_total = hq
        .checked_add(wq)
        .and_then(|s| s.checked_mul(2))
        .ok_or_else(|| Error::invalid_shape(OP, cos_h.shape(), "RoPE table length overflow"))?;
    let _ = checked_f32_len(&[tab_total], OP, cos_h.shape())?;

    let parallel = cfg!(not(target_arch = "wasm32"))
        && total >= ROPE_PAR_MIN
        && total_rows > 1
        && rayon::current_num_threads() > 1;

    // Allocate output before acquiring any storage read guard (`poison_uninit` may use Rayon).
    let mut dst = alloc_uninit(total);

    if !parallel {
        let mut preps = [
            SerialPrep::new(x, total),
            SerialPrep::new(cos_h, hq),
            SerialPrep::new(sin_h, hq),
            SerialPrep::new(cos_w, wq),
            SerialPrep::new(sin_w, wq),
        ];
        with_views_deadlock_free(&[x, cos_h, sin_h, cos_w, sin_w], |vs| -> Result<()> {
            let [p0, p1, p2, p3, p4] = &mut preps;
            let xs = p0.as_slice(&vs[0], OP)?;
            let ch = p1.as_slice(&vs[1], OP)?;
            let sh = p2.as_slice(&vs[2], OP)?;
            let cw = p3.as_slice(&vs[3], OP)?;
            let sw = p4.as_slice(&vs[4], OP)?;
            let tabs = RopeTables { ch, sh, cw, sw, gh, gw, q };
            rope2d_rows(xs, &mut dst, &tabs, 0, total_rows, d, inverse);
            Ok(())
        })?;
        return cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(dst)), x.shape().clone())?, dt);
    }

    // Pack all 4 tables AND validate/prepare `x` under ONE deduplicated deadlock-free read guard.
    let mut tab_buf = FlatBuf::alloc(tab_total);
    let (x_range, x_scratch) = ParInput::prealloc(x, total);
    let x_in = with_views_deadlock_free(&[x, cos_h, sin_h, cos_w, sin_w], |vs| -> Result<ParInput<'_>> {
        let td = tab_buf.as_mut_slice();
        gather_float_into(&vs[1], &mut td[0..hq], OP)?;
        gather_float_into(&vs[2], &mut td[hq..2 * hq], OP)?;
        gather_float_into(&vs[3], &mut td[2 * hq..2 * hq + wq], OP)?;
        gather_float_into(&vs[4], &mut td[2 * hq + wq..tab_total], OP)?;
        ParInput::finalize_under_lock(x, &vs[0], x_range, x_scratch, OP)
    })?;

    // Target ~2 tasks per Rayon worker (with >= 16K floats per task) so hybrid P/E cores load-balance
    // cleanly without excessive per-task `RwLock` contention on `x`.
    let target_tasks = (rayon::current_num_threads().max(1) * 2).min(total_rows);
    let min_rows = (16_384 / row_len.max(1)).max(1);
    let rows_per_task = total_rows.div_ceil(target_tasks).max(min_rows).min(total_rows);
    let n_tasks = total_rows.div_ceil(rows_per_task);
    let dst_ptr = SendPtr(dst.as_mut_ptr());
    let ok = AtomicBool::new(true);
    {
        let ts = tab_buf.as_slice();
        let tabs = RopeTables {
            ch: &ts[0..hq],
            sh: &ts[hq..2 * hq],
            cw: &ts[2 * hq..2 * hq + wq],
            sw: &ts[2 * hq + wq..tab_total],
            gh,
            gw,
            q,
        };
        run_par(n_tasks, true, |ti| {
            if !ok.load(Ordering::Relaxed) {
                return;
            }
            let r0 = ti * rows_per_task;
            let r1 = (r0 + rows_per_task).min(total_rows);
            let elem0 = r0 * row_len;
            let elem_len = (r1 - r0) * row_len;
            // SAFETY: tasks own disjoint row ranges `r0..r1` within `0..total_rows` and `total` fits `isize::MAX`.
            let out_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr.ptr().add(elem0), elem_len) };
            match &x_in {
                ParInput::Owned(xs) => {
                    rope2d_rows(&xs[elem0..elem0 + elem_len], out_slice, &tabs, r0, r1 - r0, d, inverse);
                }
                ParInput::Locked(xt, range, wgen) => {
                    let done = try_with_views_dyn(&[*xt], |vs| {
                        if xt.storage_write_generation() != *wgen {
                            return false;
                        }
                        let Ok(data) = f32s(&vs[0], OP) else { return false };
                        let Some(xs_all) = data.get(range.clone()) else { return false };
                        rope2d_rows(
                            &xs_all[elem0..elem0 + elem_len],
                            out_slice,
                            &tabs,
                            r0,
                            r1 - r0,
                            d,
                            inverse,
                        );
                        true
                    })
                    .unwrap_or(false);
                    if !done {
                        ok.store(false, Ordering::Relaxed);
                    }
                }
            }
        });
    }

    if !(ok.load(Ordering::Acquire) && x_in.check_gen()) {
        // Concurrent writer intervened: re-snapshot `x` AND all 4 tables together under ONE lock so
        // aliased table/input storage can never produce a torn mix.
        let mut x_retry = PooledSlice::Owned(alloc_uninit(total));
        with_views_deadlock_free(&[x, cos_h, sin_h, cos_w, sin_w], |vs| -> Result<()> {
            let PooledSlice::Owned(ref mut xbuf) = x_retry else { unreachable!() };
            gather_float_into(&vs[0], xbuf, OP)?;
            let td = tab_buf.as_mut_slice();
            gather_float_into(&vs[1], &mut td[0..hq], OP)?;
            gather_float_into(&vs[2], &mut td[hq..2 * hq], OP)?;
            gather_float_into(&vs[3], &mut td[2 * hq..2 * hq + wq], OP)?;
            gather_float_into(&vs[4], &mut td[2 * hq + wq..tab_total], OP)?;
            Ok(())
        })?;
        let ts = tab_buf.as_slice();
        let tabs = RopeTables {
            ch: &ts[0..hq],
            sh: &ts[hq..2 * hq],
            cw: &ts[2 * hq..2 * hq + wq],
            sw: &ts[2 * hq + wq..tab_total],
            gh,
            gw,
            q,
        };
        rope2d_rows(&x_retry, &mut dst, &tabs, 0, total_rows, d, inverse);
    }

    cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(dst)), x.shape().clone())?, dt)
}

// ---------- 2. Fused QKV + QK-RMSNorm + 2-D RoPE Forward (CPU F32 & F16) ----------

/// Vectorized, token-tiled, lock-safe CPU implementation of [`Tensor::qkv_qk_norm_rope2d`] (`F32` and `F16`).
pub(crate) fn qkv_qk_norm_rope2d_cpu(
    qkv: &Tensor,
    p: &QkvCpuParams<'_>,
    save_rstd: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d";
    let (b, n, h, hd) = (p.b, p.n, p.h, p.hd);
    let dt = qkv.dtype();
    let d = checked_f32_len(&[h, hd], OP, qkv.shape())?;
    let three_d = checked_f32_len(&[3, d], OP, qkv.shape())?;
    let qkv_elems = checked_f32_len(&[b, n, three_d], OP, qkv.shape())?;
    let m = checked_f32_len(&[b, h, n], OP, qkv.shape())?;
    let total = checked_f32_len(&[b, h, n, hd], OP, qkv.shape())?;
    let save = p.qk_norm && save_rstd;
    let rstd_elems = if save { checked_f32_len(&[2, m], OP, qkv.shape())? } else { 0 };
    if total == 0 {
        let out_shape = Shape::new(&[b, h, n, hd]);
        let z = || Tensor::zeros_with(out_shape.clone(), dt, qkv.device());
        let r = save.then(|| Tensor::zeros_with([2, b, h, n], DType::F32, qkv.device())).transpose()?;
        return Ok((z()?, z()?, z()?, r));
    }

    let mut ts: SmallVec<[&Tensor; 7]> = smallvec::smallvec![qkv];
    let tlayout = TableLayout::append(p, &mut ts, OP)?;

    // Allocate all output buffers before acquiring any storage read guard.
    let mut qo = alloc_uninit(total);
    let mut ko = alloc_uninit(total);
    let mut vo = alloc_uninit(total);
    let mut rstd = if save { alloc_uninit(rstd_elems) } else { Vec::new() };
    let out = QkvFwdOut {
        qo: SendPtr(qo.as_mut_ptr()),
        ko: SendPtr(ko.as_mut_ptr()),
        vo: SendPtr(vo.as_mut_ptr()),
        rstd_q: save.then_some(SendPtr(rstd.as_mut_ptr())),
        // SAFETY: `rstd.len() == 2 * m` fits `isize::MAX` when `save` is true.
        rstd_k: save.then(|| SendPtr(unsafe { rstd.as_mut_ptr().add(m) })),
    };

    let parallel = cfg!(not(target_arch = "wasm32"))
        && total >= QKV_PAR_MIN
        && b * n > 1
        && rayon::current_num_threads() > 1;

    if !parallel {
        let mut lens: SmallVec<[usize; 7]> = smallvec::smallvec![qkv_elems];
        if tlayout.wq.is_some() {
            lens.push(hd);
        }
        if tlayout.wk.is_some() {
            lens.push(hd);
        }
        if let Some(ref rl) = tlayout.rope {
            for r in &rl.ranges {
                lens.push(r.len());
            }
        }
        let mut preps: SmallVec<[SerialPrep; 7]> =
            ts.iter().zip(lens).map(|(t, len)| SerialPrep::new(t, len)).collect();
        with_views_deadlock_free(&ts, |vs| -> Result<()> {
            let mut slices: SmallVec<[&[f32]; 7]> = SmallVec::with_capacity(vs.len());
            for (prep, v) in preps.iter_mut().zip(vs) {
                slices.push(prep.as_slice(v, OP)?);
            }
            let cfg = QkvKernelCfg {
                qk_norm: p.qk_norm,
                wq: tlayout.wq.as_ref().map(|(i, _)| slices[*i]),
                wk: tlayout.wk.as_ref().map(|(i, _)| slices[*i]),
                eps_q: p.eps_q,
                eps_k: p.eps_k,
                rope: tlayout.rope.as_ref().map(|rl| RopeTables {
                    ch: slices[rl.idxs[0]],
                    sh: slices[rl.idxs[1]],
                    cw: slices[rl.idxs[2]],
                    sw: slices[rl.idxs[3]],
                    gh: rl.gh,
                    gw: rl.gw,
                    q: hd / 4,
                }),
            };
            for bi in 0..b {
                // SAFETY: serial loop over disjoint batch indices `bi`; all dimensions checked above.
                unsafe { qkv_fwd_tile(slices[0], out, &cfg, bi, 0, n, n, h, hd) };
            }
            Ok(())
        })?;
    } else {
        let mut tab_buf = FlatBuf::alloc(tlayout.total_len);
        let (qkv_range, qkv_scratch) = ParInput::prealloc(qkv, qkv_elems);
        let qkv_in = with_views_deadlock_free(&ts, |vs| -> Result<ParInput<'_>> {
            tlayout.gather_from_views(vs, tab_buf.as_mut_slice(), OP)?;
            ParInput::finalize_under_lock(qkv, &vs[0], qkv_range, qkv_scratch, OP)
        })?;

        // Uniform per-token work: target ~1-2 tasks per worker (aligned to 16 tokens to avoid rstd false
        // sharing) to minimize per-task `RwLock` contention on `qkv`.
        let target_tasks = (rayon::current_num_threads() * 2).max(1);
        let raw_nt = (b * n).div_ceil(target_tasks);
        let nt = if n >= 32 { raw_nt.div_ceil(16) * 16 } else { raw_nt }.clamp(1, n);
        let tiles_per_b = n.div_ceil(nt);
        let n_tasks = b * tiles_per_b;
        let ok = AtomicBool::new(true);

        {
            let cfg = tlayout.as_cfg(p, tab_buf.as_slice());
            run_par(n_tasks, true, |ti| {
                if !ok.load(Ordering::Relaxed) {
                    return;
                }
                let bi = ti / tiles_per_b;
                let n0 = (ti % tiles_per_b) * nt;
                let n1 = (n0 + nt).min(n);
                match &qkv_in {
                    ParInput::Owned(xs) => {
                        // SAFETY: tasks own disjoint `(bi, n0..n1)` ranges; all dimensions checked above.
                        unsafe { qkv_fwd_tile(xs, out, &cfg, bi, n0, n1, n, h, hd) };
                    }
                    ParInput::Locked(qt, range, wgen) => {
                        let done = try_with_views_dyn(&[*qt], |vs| {
                            if qt.storage_write_generation() != *wgen {
                                return false;
                            }
                            let Ok(data) = f32s(&vs[0], OP) else { return false };
                            let Some(xs) = data.get(range.clone()) else { return false };
                            // SAFETY: tasks own disjoint `(bi, n0..n1)` ranges while `qt` is read-locked.
                            unsafe { qkv_fwd_tile(xs, out, &cfg, bi, n0, n1, n, h, hd) };
                            true
                        })
                        .unwrap_or(false);
                        if !done {
                            ok.store(false, Ordering::Relaxed);
                        }
                    }
                }
            });
        }

        if !(ok.load(Ordering::Acquire) && qkv_in.check_gen()) {
            // Concurrent writer intervened: re-snapshot `qkv` AND all tables together under ONE lock so
            // aliased table/input storage can never produce a torn mix.
            let mut qkv_retry = PooledSlice::Owned(alloc_uninit(qkv_elems));
            with_views_deadlock_free(&ts, |vs| -> Result<()> {
                let PooledSlice::Owned(ref mut qbuf) = qkv_retry else { unreachable!() };
                gather_float_into(&vs[0], qbuf, OP)?;
                tlayout.gather_from_views(vs, tab_buf.as_mut_slice(), OP)?;
                Ok(())
            })?;
            let cfg = tlayout.as_cfg(p, tab_buf.as_slice());
            for bi in 0..b {
                // SAFETY: serial retry overwrites every element of `qo`, `ko`, `vo`, and optional `rstd`.
                unsafe { qkv_fwd_tile(&qkv_retry, out, &cfg, bi, 0, n, n, h, hd) };
            }
        }
    }

    let sh = Shape::new(&[b, h, n, hd]);
    Ok((
        cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(qo)), sh.clone())?, dt)?,
        cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(ko)), sh.clone())?, dt)?,
        cast_dt(Tensor::from_storage(Storage::Cpu(CpuStorage::F32(vo)), sh)?, dt)?,
        save.then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(rstd)), Shape::new(&[2, b, h, n])))
            .transpose()?,
    ))
}
