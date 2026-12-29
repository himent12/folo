//! Lock-safe, zero-copy CPU drivers for [`Tensor::rope2d`] and [`Tensor::qkv_qk_norm_rope2d`] (forward &
//! backward).
//!
//! Serial paths allocate any non-contiguous gather scratch before locking, then borrow contiguous views
//! directly under a single deduplicated set of storage read guards with zero Rayon calls while locked.
//! Parallel paths copy only the small per-head weight/RoPE tables into one flat buffer (stack-backed up to
//! 8 KiB) under one deduplicated read lock while validating large contiguous inputs, release all guards
//! before entering Rayon, and read large contiguous tensors per task via non-blocking `try_with_views_dyn`
//! guarded by [`Tensor::storage_write_generation`]. If any concurrent writer intervenes, the call retries
//! cleanly on a private snapshot so tasks can neither deadlock nor observe a torn view.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod backward;
mod kernels;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use crate::backend::View;
use crate::cpu::elementwise::SendPtr;
use crate::cpu::{CHUNK, PooledSlice, alloc_uninit, f32s, run_par, snapshot_into, snapshots_f32};
use crate::ops::{try_with_views_dyn, with_views_dyn, with_views_of};
use crate::{CpuStorage, DType, Error, Result, Shape, Storage, Tensor};

pub(crate) use backward::qkv_qk_norm_rope2d_bwd_cpu;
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

#[inline]
pub(super) fn cast_dt(t: Tensor, dt: DType) -> Result<Tensor> {
    if t.dtype() == dt { Ok(t) } else { t.to_dtype(dt) }
}

/// Borrow an already-`F32` tensor without allocating a detached `Arc`, or cast non-`F32` floats to `F32`.
pub(super) enum MaybeF32<'a> {
    Borrowed(&'a Tensor),
    Owned(Tensor),
}

impl<'a> MaybeF32<'a> {
    #[inline]
    fn from_tensor(t: &'a Tensor) -> Result<Self> {
        if t.dtype() == DType::F32 {
            Ok(Self::Borrowed(t))
        } else {
            Ok(Self::Owned(crate::with_no_grad(|| t.detach().to_dtype(DType::F32))?))
        }
    }

    #[inline]
    fn as_tensor(&self) -> &Tensor {
        match self {
            Self::Borrowed(t) => t,
            Self::Owned(t) => t,
        }
    }
}

/// Flat contiguous storage for small parameter tables: stack-backed when `<= TABLE_STACK_CAP`, else pooled.
#[allow(clippy::large_enum_variant)]
enum FlatBuf {
    Stack([f32; TABLE_STACK_CAP], usize),
    Heap(PooledSlice<'static>),
}

impl FlatBuf {
    fn alloc(len: usize) -> Self {
        if len <= TABLE_STACK_CAP {
            Self::Stack([0.0; TABLE_STACK_CAP], len)
        } else {
            Self::Heap(PooledSlice::Owned(alloc_uninit(len)))
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Stack(a, n) => &a[..*n],
            Self::Heap(s) => s,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            Self::Stack(a, n) => &mut a[..*n],
            Self::Heap(PooledSlice::Owned(v)) => v.as_mut_slice(),
            Self::Heap(PooledSlice::Borrowed(_)) => unreachable!(),
        }
    }
}

/// Pre-allocated scratch for a single tensor in a serial read-locked block (only allocated if strided).
pub(super) struct SerialPrep {
    range: Option<Range<usize>>,
    scratch: Option<PooledSlice<'static>>,
}

impl SerialPrep {
    /// Must be called BEFORE acquiring any storage read lock (`alloc_uninit` under `poison_uninit` may use Rayon).
    fn new(t: &Tensor) -> Self {
        let range = t.layout().contiguous_range();
        let scratch = range.is_none().then(|| PooledSlice::Owned(alloc_uninit(t.numel())));
        Self { range, scratch }
    }

    /// Borrow a contiguous view directly or gather serially into pre-allocated scratch under a held read guard.
    fn as_slice<'a>(&'a mut self, v: &View<'a>, op: &'static str) -> Result<&'a [f32]> {
        let data = f32s(v, op)?;
        if let Some(ref r) = self.range {
            return data
                .get(r.clone())
                .ok_or_else(|| Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
        }
        let Some(PooledSlice::Owned(buf)) = self.scratch.as_mut() else { unreachable!() };
        snapshot_into(data, v.layout, buf);
        Ok(buf.as_slice())
    }
}

/// Packed flat copy of optional `(w_q, w_k, cos_h, sin_h, cos_w, sin_w)` parameter tables.
pub(super) struct PackedTables {
    buf: FlatBuf,
    wq: Option<Range<usize>>,
    wk: Option<Range<usize>>,
    rope: Option<([Range<usize>; 4], usize, usize)>,
}

impl PackedTables {
    /// Gather all present parameter tables (and optionally validate/capture one extra large tensor `primary`
    /// into a `ParInput`) under ONE deduplicated read lock with zero heap allocs for typical table sizes.
    fn gather_with_primary<'a>(
        p: &QkvCpuParams<'a>,
        primary: Option<&'a Tensor>,
        op: &'static str,
    ) -> Result<(Self, Option<ParInput<'a>>)> {
        let wq_f = p.w_q.map(MaybeF32::from_tensor).transpose()?;
        let wk_f = p.w_k.map(MaybeF32::from_tensor).transpose()?;
        let rt_f = p
            .rope2d
            .map(|(ch, sh, cw, sw, gh, gw)| {
                Ok::<_, Error>((
                    MaybeF32::from_tensor(ch)?,
                    MaybeF32::from_tensor(sh)?,
                    MaybeF32::from_tensor(cw)?,
                    MaybeF32::from_tensor(sw)?,
                    gh,
                    gw,
                ))
            })
            .transpose()?;

        let mut ts: SmallVec<[&Tensor; 7]> = SmallVec::new();
        let mut cursor = 0usize;
        let mut push_tab = |t: &Tensor| -> Range<usize> {
            let len = t.numel();
            let r = cursor..cursor + len;
            cursor += len;
            r
        };

        let wq_r = wq_f.as_ref().map(|m| {
            ts.push(m.as_tensor());
            push_tab(m.as_tensor())
        });
        let wk_r = wk_f.as_ref().map(|m| {
            ts.push(m.as_tensor());
            push_tab(m.as_tensor())
        });
        let rope_r = rt_f.as_ref().map(|(ch, sh, cw, sw, gh, gw)| {
            let rs = [
                {
                    ts.push(ch.as_tensor());
                    push_tab(ch.as_tensor())
                },
                {
                    ts.push(sh.as_tensor());
                    push_tab(sh.as_tensor())
                },
                {
                    ts.push(cw.as_tensor());
                    push_tab(cw.as_tensor())
                },
                {
                    ts.push(sw.as_tensor());
                    push_tab(sw.as_tensor())
                },
            ];
            (rs, *gh, *gw)
        });
        let n_tabs = ts.len();

        let p_range = primary.and_then(|t| t.layout().contiguous_range());
        let mut p_scratch =
            primary.filter(|_| p_range.is_none()).map(|t| PooledSlice::Owned(alloc_uninit(t.numel())));
        if let Some(pt) = primary {
            ts.push(pt);
        }

        let mut buf = FlatBuf::alloc(cursor);
        let mut p_wgen = 0u64;
        if !ts.is_empty() {
            with_views_dyn(&ts, |vs| -> Result<()> {
                let dst = buf.as_mut_slice();
                let mut off = 0usize;
                for v in &vs[..n_tabs] {
                    let len = v.layout.numel();
                    snapshot_into(f32s(v, op)?, v.layout, &mut dst[off..off + len]);
                    off += len;
                }
                if let Some(pt) = primary {
                    let pv = &vs[n_tabs];
                    let data = f32s(pv, op)?;
                    if let Some(ref r) = p_range {
                        if data.get(r.clone()).is_none() {
                            return Err(Error::invalid_shape(
                                op,
                                pv.shape(),
                                "layout reaches outside its storage",
                            ));
                        }
                        p_wgen = pt.storage_write_generation();
                    } else if let Some(PooledSlice::Owned(ref mut out)) = p_scratch {
                        snapshot_into(data, pv.layout, out);
                    }
                }
                Ok(())
            })?;
        }

        let p_in = primary.map(|pt| match p_range {
            Some(r) => ParInput::Locked(pt, r, p_wgen),
            None => ParInput::Owned(p_scratch.unwrap()),
        });
        Ok((Self { buf, wq: wq_r, wk: wk_r, rope: rope_r }, p_in))
    }

    fn as_cfg(&self, p: &QkvCpuParams<'_>) -> QkvKernelCfg<'_> {
        let s = self.buf.as_slice();
        QkvKernelCfg {
            qk_norm: p.qk_norm,
            wq: self.wq.as_ref().map(|r| &s[r.clone()]),
            wk: self.wk.as_ref().map(|r| &s[r.clone()]),
            eps_q: p.eps_q,
            eps_k: p.eps_k,
            rope: self.rope.as_ref().map(|(rs, gh, gw)| RopeTables {
                ch: &s[rs[0].clone()],
                sh: &s[rs[1].clone()],
                cw: &s[rs[2].clone()],
                sw: &s[rs[3].clone()],
                gh: *gh,
                gw: *gw,
                q: p.hd / 4,
            }),
        }
    }
}

/// Either a borrowed contiguous tensor verified per-task via write generation, or a private contiguous copy.
pub(super) enum ParInput<'a> {
    Locked(&'a Tensor, Range<usize>, u64),
    Owned(PooledSlice<'static>),
}

impl<'a> ParInput<'a> {
    fn prepare(t: &'a Tensor, op: &'static str) -> Result<Self> {
        if let Some(range) = t.layout().contiguous_range() {
            let wgen = with_views_of([t], |[v]| -> Result<u64> {
                let data = f32s(&v, op)?;
                if data.get(range.clone()).is_none() {
                    return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
                }
                Ok(t.storage_write_generation())
            })?;
            return Ok(Self::Locked(t, range, wgen));
        }
        let [snap] = snapshots_f32([t], op)?;
        Ok(Self::Owned(snap))
    }

    fn check_gen(&self) -> bool {
        match self {
            Self::Locked(t, _, wgen) => t.storage_write_generation() == *wgen,
            Self::Owned(_) => true,
        }
    }
}

// ---------- 1. Standalone 2-D RoPE (CPU F32) ----------

/// Vectorized, lock-safe CPU `F32` implementation of [`Tensor::rope2d`] (forward and inverse).
pub(crate) fn rope2d_f32(
    x: &Tensor,
    cos_h: &Tensor,
    sin_h: &Tensor,
    cos_w: &Tensor,
    sin_w: &Tensor,
    inverse: bool,
) -> Result<Tensor> {
    const OP: &str = "rope2d";
    let ((b, heads, _n, d), (gh, q), (gw, _), total) =
        (x.dims4()?, cos_h.dims2()?, cos_w.dims2()?, x.numel());
    if total == 0 {
        return Tensor::zeros_with(x.shape(), DType::F32, x.device());
    }
    let ch_f = MaybeF32::from_tensor(cos_h)?;
    let sh_f = MaybeF32::from_tensor(sin_h)?;
    let cw_f = MaybeF32::from_tensor(cos_w)?;
    let sw_f = MaybeF32::from_tensor(sin_w)?;
    let (ch_t, sh_t, cw_t, sw_t) = (ch_f.as_tensor(), sh_f.as_tensor(), cw_f.as_tensor(), sw_f.as_tensor());
    let total_rows = b * heads * gh;
    let row_len = gw * d;
    let parallel = cfg!(not(target_arch = "wasm32"))
        && total >= ROPE_PAR_MIN
        && total_rows > 1
        && rayon::current_num_threads() > 1;

    // Allocate output before acquiring any storage read guard (poison_uninit may use Rayon).
    let mut dst = alloc_uninit(total);

    if !parallel {
        let mut preps = [
            SerialPrep::new(x),
            SerialPrep::new(ch_t),
            SerialPrep::new(sh_t),
            SerialPrep::new(cw_t),
            SerialPrep::new(sw_t),
        ];
        with_views_of([x, ch_t, sh_t, cw_t, sw_t], |vs| -> Result<()> {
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
        return Tensor::from_storage(Storage::Cpu(CpuStorage::F32(dst)), x.shape().clone());
    }

    // Pack the 4 tiny tables into one stack/pooled buffer AND capture `x`'s write generation under one lock.
    let (hq, wq) = (gh * q, gw * q);
    let mut tab_buf = FlatBuf::alloc(2 * (hq + wq));
    let x_range = x.layout().contiguous_range();
    let mut x_scratch = x_range.is_none().then(|| PooledSlice::Owned(alloc_uninit(total)));
    let mut x_wgen = 0u64;
    with_views_of([x, ch_t, sh_t, cw_t, sw_t], |vs| -> Result<()> {
        let td = tab_buf.as_mut_slice();
        snapshot_into(f32s(&vs[1], OP)?, vs[1].layout, &mut td[0..hq]);
        snapshot_into(f32s(&vs[2], OP)?, vs[2].layout, &mut td[hq..2 * hq]);
        snapshot_into(f32s(&vs[3], OP)?, vs[3].layout, &mut td[2 * hq..2 * hq + wq]);
        snapshot_into(f32s(&vs[4], OP)?, vs[4].layout, &mut td[2 * hq + wq..2 * (hq + wq)]);
        let xdata = f32s(&vs[0], OP)?;
        if let Some(ref r) = x_range {
            if xdata.get(r.clone()).is_none() {
                return Err(Error::invalid_shape(OP, vs[0].shape(), "layout reaches outside its storage"));
            }
            x_wgen = x.storage_write_generation();
        } else if let Some(PooledSlice::Owned(ref mut out)) = x_scratch {
            snapshot_into(xdata, vs[0].layout, out);
        }
        Ok(())
    })?;
    let x_in = match x_range {
        Some(r) => ParInput::Locked(x, r, x_wgen),
        None => ParInput::Owned(x_scratch.unwrap()),
    };
    let ts = tab_buf.as_slice();
    let tabs = RopeTables {
        ch: &ts[0..hq],
        sh: &ts[hq..2 * hq],
        cw: &ts[2 * hq..2 * hq + wq],
        sw: &ts[2 * hq + wq..2 * (hq + wq)],
        gh,
        gw,
        q,
    };

    let rows_per_task = (CHUNK / row_len.max(1)).clamp(1, total_rows);
    let n_tasks = total_rows.div_ceil(rows_per_task);
    let dst_ptr = SendPtr(dst.as_mut_ptr());
    let ok = AtomicBool::new(true);

    run_par(n_tasks, true, |ti| {
        if !ok.load(Ordering::Relaxed) {
            return;
        }
        let r0 = ti * rows_per_task;
        let r1 = (r0 + rows_per_task).min(total_rows);
        let elem0 = r0 * row_len;
        let elem_len = (r1 - r0) * row_len;
        // SAFETY: tasks own disjoint row ranges `r0..r1` within `0..total_rows`.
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
                    rope2d_rows(&xs_all[elem0..elem0 + elem_len], out_slice, &tabs, r0, r1 - r0, d, inverse);
                    true
                })
                .unwrap_or(false);
                if !done {
                    ok.store(false, Ordering::Relaxed);
                }
            }
        }
    });

    if !(ok.load(Ordering::Acquire) && x_in.check_gen()) {
        // Concurrent writer intervened: cleanly compute serially on a private snapshot.
        let [xs] = snapshots_f32([x], OP)?;
        rope2d_rows(&xs, &mut dst, &tabs, 0, total_rows, d, inverse);
    }

    Tensor::from_storage(Storage::Cpu(CpuStorage::F32(dst)), x.shape().clone())
}

// ---------- 2. Fused QKV + QK-RMSNorm + 2-D RoPE Forward (CPU F32) ----------

/// Vectorized, token-tiled, lock-safe CPU `F32` implementation of [`Tensor::qkv_qk_norm_rope2d`].
pub(crate) fn qkv_qk_norm_rope2d_f32(
    qkv: &Tensor,
    p: &QkvCpuParams<'_>,
    save_rstd: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d";
    let (b, n, h, hd) = (p.b, p.n, p.h, p.hd);
    let m = b * h * n;
    let total = m * hd;
    let save = p.qk_norm && save_rstd;

    // Allocate all output buffers before acquiring any storage read guard.
    let mut qo = alloc_uninit(total);
    let mut ko = alloc_uninit(total);
    let mut vo = alloc_uninit(total);
    let mut rstd = if save { alloc_uninit(2 * m) } else { Vec::new() };
    let out = QkvFwdOut {
        qo: SendPtr(qo.as_mut_ptr()),
        ko: SendPtr(ko.as_mut_ptr()),
        vo: SendPtr(vo.as_mut_ptr()),
        rstd_q: save.then_some(SendPtr(rstd.as_mut_ptr())),
        // SAFETY: `rstd.len() == 2 * m` when `save` is true.
        rstd_k: save.then(|| SendPtr(unsafe { rstd.as_mut_ptr().add(m) })),
    };

    let parallel = cfg!(not(target_arch = "wasm32"))
        && total >= QKV_PAR_MIN
        && b * n > 1
        && rayon::current_num_threads() > 1;

    if !parallel {
        let wq_f = p.w_q.map(MaybeF32::from_tensor).transpose()?;
        let wk_f = p.w_k.map(MaybeF32::from_tensor).transpose()?;
        let rt_f = p
            .rope2d
            .map(|(ch, sh, cw, sw, gh, gw)| {
                Ok::<_, Error>((
                    MaybeF32::from_tensor(ch)?,
                    MaybeF32::from_tensor(sh)?,
                    MaybeF32::from_tensor(cw)?,
                    MaybeF32::from_tensor(sw)?,
                    gh,
                    gw,
                ))
            })
            .transpose()?;

        let mut ts: SmallVec<[&Tensor; 7]> = smallvec::smallvec![qkv];
        let wqi = wq_f.as_ref().map(|m| {
            let i = ts.len();
            ts.push(m.as_tensor());
            i
        });
        let wki = wk_f.as_ref().map(|m| {
            let i = ts.len();
            ts.push(m.as_tensor());
            i
        });
        let ri = rt_f.as_ref().map(|(ch, sh, cw, sw, gh, gw)| {
            let base = ts.len();
            ts.extend([ch.as_tensor(), sh.as_tensor(), cw.as_tensor(), sw.as_tensor()]);
            (base, *gh, *gw)
        });
        let mut preps: SmallVec<[SerialPrep; 7]> = ts.iter().map(|t| SerialPrep::new(t)).collect();
        with_views_dyn(&ts, |vs| -> Result<()> {
            let mut slices: SmallVec<[&[f32]; 7]> = SmallVec::with_capacity(vs.len());
            for (prep, v) in preps.iter_mut().zip(vs) {
                slices.push(prep.as_slice(v, OP)?);
            }
            let cfg = QkvKernelCfg {
                qk_norm: p.qk_norm,
                wq: wqi.map(|i| slices[i]),
                wk: wki.map(|i| slices[i]),
                eps_q: p.eps_q,
                eps_k: p.eps_k,
                rope: ri.map(|(i, gh, gw)| RopeTables {
                    ch: slices[i],
                    sh: slices[i + 1],
                    cw: slices[i + 2],
                    sw: slices[i + 3],
                    gh,
                    gw,
                    q: hd / 4,
                }),
            };
            for bi in 0..b {
                // SAFETY: serial loop over disjoint batch indices `bi`.
                unsafe { qkv_fwd_tile(slices[0], out, &cfg, bi, 0, n, n, h, hd) };
            }
            Ok(())
        })?;
    } else {
        let (packed, qkv_opt) = PackedTables::gather_with_primary(p, Some(qkv), OP)?;
        let cfg = packed.as_cfg(p);
        let qkv_in = qkv_opt.unwrap();

        let target_tasks = (rayon::current_num_threads() * 4).max(1);
        let raw_nt = (b * n).div_ceil(target_tasks);
        let nt = if n >= 32 { raw_nt.div_ceil(16) * 16 } else { raw_nt }.clamp(1, n);
        let tiles_per_b = n.div_ceil(nt);
        let n_tasks = b * tiles_per_b;
        let ok = AtomicBool::new(true);

        run_par(n_tasks, true, |ti| {
            if !ok.load(Ordering::Relaxed) {
                return;
            }
            let bi = ti / tiles_per_b;
            let n0 = (ti % tiles_per_b) * nt;
            let n1 = (n0 + nt).min(n);
            match &qkv_in {
                ParInput::Owned(xs) => {
                    // SAFETY: tasks own disjoint `(bi, n0..n1)` ranges.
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

        if !(ok.load(Ordering::Acquire) && qkv_in.check_gen()) {
            let [xs] = snapshots_f32([qkv], OP)?;
            for bi in 0..b {
                // SAFETY: serial retry overwrites every element of `qo`, `ko`, `vo`, and optional `rstd`.
                unsafe { qkv_fwd_tile(&xs, out, &cfg, bi, 0, n, n, h, hd) };
            }
        }
    }

    let sh = Shape::new(&[b, h, n, hd]);
    Ok((
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(qo)), sh.clone())?,
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(ko)), sh.clone())?,
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(vo)), sh)?,
        save.then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(rstd)), Shape::new(&[2, b, h, n])))
            .transpose()?,
    ))
}
