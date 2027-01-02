//! Tensor ops: argument validation, backend dispatch, and autograd recording.

mod conv_up2x;
mod copy;
mod elementwise;
mod flash_attn;
mod fused;
mod inplace;
pub(crate) mod muon;
mod nn;
mod norm;
mod overload;
mod reduce;
mod rope;
#[cfg(test)]
pub(crate) use rope::qkv_bwd_composite_for_test;
mod swiglu;
mod view;
mod vision;

use std::collections::{HashMap, HashSet};
use std::sync::RwLockReadGuard;

use smallvec::SmallVec;

pub use fused::BatchNormTrain;

use crate::autograd::is_grad_enabled;
use crate::backend::View;
use crate::shared::Shared;
use crate::storage::StorageCell;
use crate::{DType, Device, Error, Layout, Result, Shape, Storage, Tensor};

/// Build the gradient list returned by backward closures.
macro_rules! grads {
    ($($g:expr),* $(,)?) => { smallvec::smallvec![$($g),*] };
}
pub(crate) use grads;

fn dedup_cells<'a>(ts: &[&'a Tensor]) -> (SmallVec<[&'a Shared<StorageCell>; 4]>, SmallVec<[usize; 8]>) {
    let (mut cells, mut idx): (SmallVec<[&Shared<StorageCell>; 4]>, SmallVec<[usize; 8]>) =
        (SmallVec::new(), SmallVec::with_capacity(ts.len()));
    for t in ts {
        idx.push(match cells.iter().position(|c| Shared::ptr_eq(c, t.cell())) {
            Some(j) => j,
            None => {
                cells.push(t.cell());
                cells.len() - 1
            }
        });
    }
    (cells, idx)
}

fn build_views<'a>(
    ts: &[&'a Tensor],
    idx: &[usize],
    guards: &'a [RwLockReadGuard<'a, Storage>],
    cells: &[&'a Shared<StorageCell>],
) -> SmallVec<[View<'a>; 8]> {
    ts.iter().zip(idx).map(|(t, &i)| View::of_cell(&guards[i], t.layout(), cells[i].derived())).collect()
}

/// Run `f` with read views of `ts` through `layouts`, sharing one lock per distinct storage cell.
pub(crate) fn with_views<R, const N: usize>(
    ts: [&Tensor; N],
    layouts: [&Layout; N],
    f: impl FnOnce([View<'_>; N]) -> R,
) -> R {
    if let ([t], [l]) = (ts.as_slice(), layouts.as_slice()) {
        let g = t.cell().read();
        return f(std::array::from_fn(|_| View::of_cell(&g, l, t.cell().derived())));
    }
    if N == 2
        && let [t0, t1] = ts.as_slice()
        && let [l0, l1] = layouts.as_slice()
    {
        let (c0, c1) = (t0.cell(), t1.cell());
        if Shared::ptr_eq(c0, c1) {
            let g0 = c0.read();
            return f(std::array::from_fn(|i| {
                View::of_cell(&g0, if i == 0 { l0 } else { l1 }, c0.derived())
            }));
        }
        let (g0, g1) = (c0.read(), c1.read());
        return f(std::array::from_fn(|i| {
            if i == 0 { View::of_cell(&g0, l0, c0.derived()) } else { View::of_cell(&g1, l1, c1.derived()) }
        }));
    }
    let (cells, idx) = dedup_cells(&ts);
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    f(std::array::from_fn(|i| View::of_cell(&guards[idx[i]], layouts[i], cells[idx[i]].derived())))
}

/// [`with_views`] using each tensor's own layout.
#[inline]
pub(crate) fn with_views_of<R, const N: usize>(ts: [&Tensor; N], f: impl FnOnce([View<'_>; N]) -> R) -> R {
    with_views(ts, ts.map(Tensor::layout), f)
}

/// [`with_views`] for a runtime number of tensors, each with its own layout.
pub(crate) fn with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    let (cells, idx) = dedup_cells(ts);
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    f(&build_views(ts, &idx, &guards, &cells))
}

/// Non-blocking [`with_views_dyn`]: returns `None` immediately if any input storage is write-locked.
pub(crate) fn try_with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> Option<R> {
    let (cells, idx) = dedup_cells(ts);
    let mut guards: SmallVec<[_; 4]> = SmallVec::with_capacity(cells.len());
    for c in &cells {
        guards.push(c.try_read()?);
    }
    Some(f(&build_views(ts, &idx, &guards, &cells)))
}

/// Deduplicate read locks across many tensors (for multi-tensor fused ops with large input lists).
pub(crate) fn dedup_read_guards<'a>(
    ts: impl IntoIterator<Item = &'a Tensor>,
) -> (Vec<RwLockReadGuard<'a, Storage>>, Vec<usize>) {
    let (mut slot, mut guards, mut ids) = (HashMap::new(), Vec::new(), Vec::new());
    for t in ts {
        ids.push(*slot.entry(Shared::as_ptr(t.cell())).or_insert_with(|| {
            guards.push(t.cell().read());
            guards.len() - 1
        }));
    }
    (guards, ids)
}

#[inline]
pub(crate) fn unsupported(e: &Error) -> bool {
    matches!(e, Error::NotSupported { .. })
}

#[inline]
pub(crate) fn opt_unsupported<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if unsupported(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Maps `NotSupported` (and, for already-validated `F16` calls, `UnsupportedDType`/`DTypeMismatch`) to `Ok(None)`.
#[inline]
pub(super) fn opt_unsupported_f16<T>(has_f16: bool, r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::NotSupported { .. }) => Ok(None),
        Err(Error::UnsupportedDType { .. } | Error::DTypeMismatch { .. }) if has_f16 => Ok(None),
        Err(e) => Err(e),
    }
}

#[inline]
pub(super) fn cast_dtype(t: Tensor, dt: DType) -> Result<Tensor> {
    if t.dtype() == dt { Ok(t) } else { t.to_dtype(dt) }
}

#[inline]
pub(super) fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
    cast_dtype(t.detach(), DType::F32)
}

#[inline]
pub(super) fn push_opt<'a, const N: usize>(
    ts: &mut SmallVec<[&'a Tensor; N]>,
    t: Option<&'a Tensor>,
) -> Option<usize> {
    t.map(|x| {
        ts.push(x);
        ts.len() - 1
    })
}

/// Check `param` matches `x`'s device and float dtype (allowing `F32` params on `F16` `x`).
#[inline]
pub(super) fn check_f16_or_same(x: &Tensor, param: &Tensor, op: &'static str) -> Result<()> {
    x.check_same_device(param, op)?;
    if !(x.dtype() == DType::F16 && param.dtype() == DType::F32) {
        param.check_float_like(x, op)?;
    }
    Ok(())
}

/// Validate backward upstream gradient `g` against `x`; returns `true` if `x` is `F16` and `g` is `F32`.
#[inline]
pub(super) fn check_bwd_grad_f16(x: &Tensor, g: &Tensor, op: &'static str) -> Result<bool> {
    x.check_same_device(g, op)?;
    let f32_on_f16 = x.dtype() == DType::F16 && g.dtype() == DType::F32;
    if !f32_on_f16 {
        g.check_float_like(x, op)?;
    }
    Ok(f32_on_f16)
}

/// Compute optional bias gradient over `[0, 2, 3]` for NCHW conv backwards (empty-safe and autocast-aware).
pub(super) fn conv_bias_grad(
    g: &Tensor,
    out_ch: usize,
    b_req: bool,
    bd: DType,
    autocast: bool,
) -> Result<Option<Tensor>> {
    b_req
        .then(|| {
            if g.numel() == 0 {
                Tensor::zeros_with([out_ch], bd, g.device())
            } else if autocast {
                g.reduce_sum_as([0, 2, 3], false, bd)
            } else {
                g.sum([0, 2, 3], false)
            }
        })
        .transpose()
}

pub(super) fn conv2d_bwd_input(
    g: &Tensor,
    w: &Tensor,
    x_shape: &Shape,
    p: &crate::backend::Conv2dParams,
) -> Result<Tensor> {
    if x_shape.numel() == 0 || g.numel() == 0 {
        return Tensor::zeros_with(x_shape, g.dtype(), g.device());
    }
    let be = g.backend()?;
    let s = with_views_of([g, w], |[gv, wv]| be.conv2d_backward_input(gv, wv, x_shape, p))?;
    Tensor::wrap(s, x_shape.clone(), "conv2d_backward_input")
}

pub(super) fn conv2d_bwd_weight(
    x: &Tensor,
    g: &Tensor,
    w_shape: &Shape,
    p: &crate::backend::Conv2dParams,
    w_dtype: DType,
    autocast: bool,
) -> Result<Tensor> {
    if w_shape.numel() == 0 || x.numel() == 0 || g.numel() == 0 {
        return Tensor::zeros_with(w_shape, w_dtype, g.device());
    }
    let be = g.backend()?;
    let s = with_views_of([x, g], |[xv, gv]| {
        if autocast || w_dtype != x.dtype() {
            be.conv2d_backward_weight_as(xv, gv, w_shape, p, w_dtype)
        } else {
            be.conv2d_backward_weight(xv, gv, w_shape, p)
        }
    })?;
    Tensor::wrap(s, w_shape.clone(), "conv2d_backward_weight")
}

pub(super) fn cast_conv_wb_f16(weight: &Tensor, bias: Option<&Tensor>) -> Result<(Tensor, Option<Tensor>)> {
    crate::with_no_grad(|| Ok((weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?)))
}

pub(super) type SavedCells = SmallVec<[(Shared<StorageCell>, u64); 2]>;

/// Save `x` (when `w_req`) and `w16`/`weight` (when `x_req`) for conv2d-family backward closures.
pub(super) fn save_conv_inputs(
    x: &Tensor,
    w16: Option<Tensor>,
    weight: &Tensor,
    x_req: bool,
    w_req: bool,
    save_weight_on_autocast: bool,
) -> (SavedCells, Option<Tensor>, Option<Tensor>) {
    let autocast = w16.is_some();
    let mut saved = SmallVec::new();
    let xs = w_req.then(|| {
        let d = x.detach();
        push_unique_cell(&mut saved, &d);
        d
    });
    let w_in = x_req.then(|| {
        let d = w16.unwrap_or_else(|| weight.detach());
        push_unique_cell(&mut saved, &d);
        if autocast && save_weight_on_autocast {
            push_unique_cell(&mut saved, weight);
        }
        d
    });
    (saved, xs, w_in)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_conv2d(
    op: &'static str,
    out: Tensor,
    x: &Tensor,
    w16: Option<Tensor>,
    weight: &Tensor,
    res: Option<&Tensor>,
    bias: Option<&Tensor>,
    save_weight_on_autocast: bool,
    bwd_in: impl Fn(&Tensor, &Tensor, &Shape) -> Result<Tensor> + Send + Sync + 'static,
    bwd_w: impl Fn(&Tensor, &Tensor, &Shape, DType, bool) -> Result<Tensor> + Send + Sync + 'static,
) -> Tensor {
    let mut inputs: SmallVec<[&Tensor; 4]> = smallvec::smallvec![x, weight];
    inputs.extend(res);
    inputs.extend(bias);
    if !Tensor::needs_track(&inputs) {
        return out;
    }
    let (res_req, autocast) = (res.map(Tensor::requires_grad), w16.is_some());
    let (saved, xs, w_in) =
        save_conv_inputs(x, w16, weight, x.requires_grad(), weight.requires_grad(), save_weight_on_autocast);
    let (x_shape, w_shape, w_dtype) = (x.shape().clone(), weight.shape().clone(), weight.dtype());
    let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
    out.track_only_saved(op, &inputs, saved, move |g| {
        let g = &g.contiguous()?;
        let gx = w_in.as_ref().map(|w| bwd_in(g, w, &x_shape)).transpose()?;
        let gw = xs.as_ref().map(|x| bwd_w(x, g, &w_shape, w_dtype, autocast)).transpose()?;
        let mut gs = grads![gx, gw];
        if let Some(rr) = res_req {
            gs.push(rr.then(|| g.clone()));
        }
        if let Some((b_req, bd)) = bias_info {
            gs.push(conv_bias_grad(g, w_shape.dims()[0], b_req, bd, autocast)?);
        }
        Ok(gs)
    })
}

pub(crate) fn check_shape_eq(op: &'static str, lhs: &Shape, rhs: &Shape) -> Result<()> {
    if lhs != rhs { Err(Error::ShapeMismatch { op, lhs: lhs.clone(), rhs: rhs.clone() }) } else { Ok(()) }
}

pub(crate) fn check_inplace_grad<'a>(
    op: &'static str,
    ts: impl IntoIterator<Item = &'a Tensor>,
) -> Result<()> {
    if is_grad_enabled() && ts.into_iter().any(Tensor::requires_grad) {
        return Err(Error::Autograd(format!(
            "{op}: in-place update of a tensor that requires grad; run it under no_grad()"
        )));
    }
    Ok(())
}

/// Append `t`'s `(cell, version)` snapshot to `saved` if its storage cell is not already present.
pub(super) fn push_unique_cell(saved: &mut SmallVec<[(Shared<StorageCell>, u64); 2]>, t: &Tensor) {
    if !saved.iter().any(|(c, _)| Shared::ptr_eq(c, t.cell())) {
        saved.push(t.saved_cell());
    }
}

/// Returns `true` iff all `targets` have distinct storage cells and none of `reads` aliases any target.
pub(super) fn unique_targets_disjoint_reads<'a>(
    target_cap: usize,
    targets: impl IntoIterator<Item = &'a Tensor>,
    reads: impl IntoIterator<Item = &'a Tensor>,
) -> bool {
    let mut seen = HashSet::with_capacity(target_cap);
    targets.into_iter().all(|t| seen.insert(Shared::as_ptr(t.cell())))
        && !reads.into_iter().any(|r| seen.contains(&Shared::as_ptr(r.cell())))
}

pub(crate) fn all_unique_cells<'a>(ts: impl IntoIterator<Item = &'a Tensor>) -> bool {
    let (mut buf, mut len, mut set) = ([std::ptr::null::<StorageCell>(); 8], 0, None);
    for t in ts {
        let p = Shared::as_ptr(t.cell());
        if let Some(s) = set.as_mut() {
            if !HashSet::insert(s, p) {
                return false;
            }
        } else if buf[..len].contains(&p) {
            return false;
        } else if len < buf.len() {
            buf[len] = p;
            len += 1;
        } else {
            let mut s: HashSet<*const StorageCell> = buf.into_iter().collect();
            if !s.insert(p) {
                return false;
            }
            set = Some(s);
        }
    }
    true
}

/// Lock `targets` unversioned, run `f`, mark all targets modified unless `NotSupported`, and return `Option<T>`.
pub(crate) fn with_write_unversioned_opt<T>(
    targets: &[&Tensor],
    f: impl FnOnce(&mut [&mut Storage]) -> Result<T>,
) -> Result<Option<T>> {
    let mut guards: SmallVec<[_; 4]> = targets.iter().map(|t| t.cell().write_unversioned()).collect();
    let r = {
        let mut muts: SmallVec<[&mut Storage; 4]> = guards.iter_mut().map(|g| &mut **g).collect();
        f(&mut muts)
    };
    if !matches!(&r, Err(e) if unsupported(e)) {
        for t in targets {
            t.cell().mark_modified();
        }
    }
    drop(guards);
    opt_unsupported(r)
}

/// Lock `targets` unversioned, run `f`, mark all targets modified unless `NotSupported`, and return `bool`.
pub(crate) fn with_write_unversioned(
    targets: &[&Tensor],
    f: impl FnOnce(&mut [&mut Storage]) -> Result<()>,
) -> Result<bool> {
    with_write_unversioned_opt(targets, f).map(|o| o.is_some())
}

macro_rules! check_fns {
    ($($(#[$m:meta])* pub(crate) fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $($(#[$m])* pub(crate) fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Tensor {
    check_fns! {
        pub(crate) fn check_same_device(&self, other: &Tensor, op: &'static str) -> Result<()> { if self.device() != other.device() { Err(Error::DeviceMismatch { op, lhs: self.device(), rhs: other.device() }) } else { Ok(()) } }
        pub(crate) fn check_same_device_all(&self, others: &[&Tensor], op: &'static str) -> Result<()> { for &o in others { self.check_same_device(o, op)?; } Ok(()) }
        pub(crate) fn check_dtype(&self, expected: DType, op: &'static str) -> Result<()> { if self.dtype() != expected { Err(Error::DTypeMismatch { op, expected, got: self.dtype() }) } else { Ok(()) } }
        pub(crate) fn check_f32(&self, op: &'static str) -> Result<()> { self.check_dtype(DType::F32, op) }
        #[inline] pub(crate) fn check_float(&self, op: &'static str) -> Result<()> { match self.dtype() { DType::F32 => Ok(()), DType::F16 if crate::backend::computes_f16(self.device()) => Ok(()), got => Err(Error::DTypeMismatch { op, expected: DType::F32, got }) } }
        pub(crate) fn check_float_like(&self, first: &Tensor, op: &'static str) -> Result<()> { self.check_dtype(first.dtype(), op) }
        pub(crate) fn check_index_dtype(&self, op: &'static str) -> Result<()> { match self.dtype() { DType::I64 | DType::U32 => Ok(()), got => Err(Error::DTypeMismatch { op, expected: DType::I64, got }) } }
        pub(crate) fn check_nchw(&self, op: &'static str) -> Result<(usize, usize, usize, usize)> { self.dims4().map_err(|_| Error::invalid_shape(op, self.shape(), "input must be NCHW")) }
        #[inline] pub(crate) fn is_dense_f32(&self, dev: Device) -> bool { self.dtype() == DType::F32 && self.device() == dev && self.layout().contiguous_range() == Some(0..self.numel()) }
        pub(crate) fn wrap(storage: Storage, shape: Shape, op: &'static str) -> Result<Tensor> { if storage.len() != shape.numel() { Err(Error::Backend { backend: "?", msg: format!("{op}: backend returned {} elements for shape {shape}", storage.len()) }) } else { Ok(Tensor::make(storage, shape)) } }
    }
}

#[cfg(test)]
pub(crate) mod test_mock {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::backend::{
        Backend, BinaryOp, Conv2dParams, NormAct, ReduceOp, UnaryOp, View, register_backend,
    };
    use crate::cpu::CpuBackend;
    use crate::storage::{CpuStorage, DeviceStorage};
    use crate::{DType, Device, Error, Layout, Result, Shape, Storage, Tensor};

    /// Shared test backend claiming `computes_f16() == true` over `CpuBackend`:
    /// emulates F16 on elementwise/reduce/conv ops, rejects F16 on fused norm/swiglu hooks
    /// (exercising F32 fallback paths), and counts `F32 -> F16` casts.
    pub(crate) struct MockF16Backend {
        dev: Device,
        casts_to_f16: Arc<AtomicUsize>,
    }

    impl MockF16Backend {
        pub(crate) fn register(dev: Device) -> Result<Arc<AtomicUsize>> {
            let casts = Arc::new(AtomicUsize::new(0));
            let _ = register_backend(dev, Arc::new(Self { dev, casts_to_f16: casts.clone() }));
            Ok(casts)
        }
        fn unwrap(&self, s: &Storage) -> Storage {
            match s {
                Storage::Device(d) => Storage::Cpu(d.downcast_ref::<CpuStorage>().unwrap().clone()),
                Storage::Cpu(c) => Storage::Cpu(c.clone()),
            }
        }
        fn wrap(&self, s: Storage) -> Storage {
            let Storage::Cpu(c) = s else { unreachable!() };
            Storage::Device(DeviceStorage::new(self.dev, c.dtype(), c.len(), c))
        }
        fn run(
            &self,
            out_dt: DType,
            views: &[View<'_>],
            f: impl FnOnce(&[View<'_>]) -> Result<Storage>,
        ) -> Result<Storage> {
            let mut ss = Vec::with_capacity(views.len());
            let mut ls = Vec::with_capacity(views.len());
            for v in views {
                let s = self.unwrap(v.storage);
                if s.dtype() == DType::F16 {
                    ss.push(CpuBackend.cast(View::new(&s, v.layout), DType::F32)?);
                    ls.push(Layout::contiguous(v.shape().clone()));
                } else {
                    ls.push(v.layout.clone());
                    ss.push(s);
                }
            }
            let cvs: Vec<View<'_>> = ss.iter().zip(&ls).map(|(s, l)| View::new(s, l)).collect();
            let res = f(&cvs)?;
            if res.dtype() == out_dt {
                Ok(self.wrap(res))
            } else {
                let l = Layout::contiguous(Shape::new(&[res.len()]));
                Ok(self.wrap(CpuBackend.cast(View::new(&res, &l), out_dt)?))
            }
        }
        fn reject_f16<T>(&self, v: View<'_>, op: &'static str) -> Result<T> {
            if v.storage.dtype() != DType::F32 {
                Err(Error::UnsupportedDType { op, dtype: v.storage.dtype() })
            } else {
                Err(Error::NotSupported { op, backend: self.name() })
            }
        }
    }

    macro_rules! mock_methods {
        ($(fn $m:ident(&$self:ident $(, $a:ident : $t:ty)*) -> $r:ty { $($body:tt)* })*) => {
            $(fn $m(&$self $(, $a: $t)*) -> $r { $($body)* })*
        };
    }

    impl Backend for MockF16Backend {
        mock_methods! {
            fn name(&self) -> &'static str { "mock-f16" }
            fn computes_f16(&self) -> bool { true }
            fn full(&self, _d: Device, dt: DType, len: usize, v: f64) -> Result<Storage> { Ok(self.wrap(CpuBackend.full(Device::Cpu, dt, len, v)?)) }
            fn alloc_uninit(&self, _d: Device, dt: DType, len: usize) -> Result<Storage> { Ok(self.wrap(CpuBackend.alloc_uninit(Device::Cpu, dt, len)?)) }
            fn upload(&self, _d: Device, data: &CpuStorage) -> Result<Storage> { Ok(self.wrap(Storage::Cpu(data.clone()))) }
            fn download(&self, src: View<'_>) -> Result<CpuStorage> { let s = self.unwrap(src.storage); CpuBackend.download(View::new(&s, src.layout)) }
            fn copy_strided(&self, src: View<'_>) -> Result<Storage> { let s = self.unwrap(src.storage); Ok(self.wrap(CpuBackend.copy_strided(View::new(&s, src.layout))?)) }
            fn copy_into(&self, dst: &mut Storage, dl: &Layout, src: View<'_>) -> Result<()> {
                let (mut d, s) = (self.unwrap(dst), self.unwrap(src.storage));
                CpuBackend.copy_into(&mut d, dl, View::new(&s, src.layout))?;
                *dst = self.wrap(d);
                Ok(())
            }
            fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
                if src.storage.dtype() == DType::F32 && dtype == DType::F16 { self.casts_to_f16.fetch_add(1, Ordering::Relaxed); }
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.cast(View::new(&s, src.layout), dtype)?))
            }
            fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |v| CpuBackend.unary(op, v[0])) }
            fn unary_backward(&self, op: UnaryOp, x: View<'_>, g: View<'_>) -> Result<Storage> { self.run(g.storage.dtype(), &[x, g], |v| CpuBackend.unary_backward(op, v[0], v[1])) }
            fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> { self.run(a.storage.dtype(), &[a, b], |v| CpuBackend.binary(op, v[0], v[1])) }
            fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |v| CpuBackend.reduce(op, v[0], dim)) }
            fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> {
                let mut vs = vec![x, w];
                if let Some(b) = bias { vs.push(b); }
                self.run(x.storage.dtype(), &vs, |v| CpuBackend.conv2d(v[0], v[1], (v.len() == 3).then(|| v[2]), p))
            }
            fn conv2d_backward_input(&self, g: View<'_>, w: View<'_>, s: &Shape, p: &Conv2dParams) -> Result<Storage> { self.run(g.storage.dtype(), &[g, w], |v| CpuBackend.conv2d_backward_input(v[0], v[1], s, p)) }
            fn conv2d_backward_weight(&self, x: View<'_>, g: View<'_>, s: &Shape, p: &Conv2dParams) -> Result<Storage> { self.run(x.storage.dtype(), &[x, g], |v| CpuBackend.conv2d_backward_weight(v[0], v[1], s, p)) }
            fn layer_norm(&self, x: View<'_>, w: Option<View<'_>>, b: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage, Storage)> {
                if x.storage.dtype() != DType::F32 { return Err(Error::UnsupportedDType { op: "layer_norm", dtype: x.storage.dtype() }); }
                let (xs, ws, bs) = (self.unwrap(x.storage), w.map(|v| (self.unwrap(v.storage), v.layout)), b.map(|v| (self.unwrap(v.storage), v.layout)));
                let (y, m, r) = CpuBackend.layer_norm(View::new(&xs, x.layout), ws.as_ref().map(|(s, l)| View::new(s, l)), bs.as_ref().map(|(s, l)| View::new(s, l)), eps)?;
                Ok((self.wrap(y), self.wrap(m), self.wrap(r)))
            }
            fn layer_norm_backward(&self, x: View<'_>, g: View<'_>, w: Option<View<'_>>, m: View<'_>, r: View<'_>, nw: bool, nb: bool) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
                if x.storage.dtype() != DType::F32 { return Err(Error::UnsupportedDType { op: "layer_norm_backward", dtype: x.storage.dtype() }); }
                let (xs, gs, ms, rs, ws) = (self.unwrap(x.storage), self.unwrap(g.storage), self.unwrap(m.storage), self.unwrap(r.storage), w.map(|v| (self.unwrap(v.storage), v.layout)));
                let (dx, dw, db) = CpuBackend.layer_norm_backward(View::new(&xs, x.layout), View::new(&gs, g.layout), ws.as_ref().map(|(s, l)| View::new(s, l)), View::new(&ms, m.layout), View::new(&rs, r.layout), nw, nb)?;
                Ok((self.wrap(dx), dw.map(|s| self.wrap(s)), db.map(|s| self.wrap(s))))
            }
            fn rms_norm(&self, x: View<'_>, w: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
                if x.storage.dtype() != DType::F32 { return Err(Error::DTypeMismatch { op: "rms_norm", expected: DType::F32, got: x.storage.dtype() }); }
                let (xs, ws) = (self.unwrap(x.storage), w.map(|v| (self.unwrap(v.storage), v.layout)));
                let (y, r) = CpuBackend.rms_norm(View::new(&xs, x.layout), ws.as_ref().map(|(s, l)| View::new(s, l)), eps)?;
                Ok((self.wrap(y), self.wrap(r)))
            }
            fn rms_norm_backward(&self, x: View<'_>, g: View<'_>, w: Option<View<'_>>, r: View<'_>, nw: bool) -> Result<(Storage, Option<Storage>)> {
                if x.storage.dtype() != DType::F32 { return Err(Error::DTypeMismatch { op: "rms_norm_backward", expected: DType::F32, got: x.storage.dtype() }); }
                let (xs, gs, rs, ws) = (self.unwrap(x.storage), self.unwrap(g.storage), self.unwrap(r.storage), w.map(|v| (self.unwrap(v.storage), v.layout)));
                let (dx, dw) = CpuBackend.rms_norm_backward(View::new(&xs, x.layout), View::new(&gs, g.layout), ws.as_ref().map(|(s, l)| View::new(s, l)), View::new(&rs, r.layout), nw)?;
                Ok((self.wrap(dx), dw.map(|s| self.wrap(s))))
            }
            fn group_norm(&self, x: View<'_>, _g: usize, _w: Option<View<'_>>, _b: Option<View<'_>>, _e: f32) -> Result<(Storage, Storage)> { self.reject_f16(x, "group_norm") }
            fn group_norm_film_act(&self, x: View<'_>, _g: usize, _w: Option<View<'_>>, _b: Option<View<'_>>, _s: Option<View<'_>>, _sh: Option<View<'_>>, _e: f32, _a: NormAct) -> Result<(Storage, Storage)> { self.reject_f16(x, "group_norm_film_act") }
            fn layer_norm_adaln(&self, x: View<'_>, _w: Option<View<'_>>, _b: Option<View<'_>>, _s: Option<View<'_>>, _sh: Option<View<'_>>, _e: f32) -> Result<(Storage, Storage)> { self.reject_f16(x, "layer_norm_adaln") }
            fn swiglu(&self, g: View<'_>, _u: View<'_>) -> Result<Storage> { self.reject_f16(g, "swiglu") }
            fn swiglu_split(&self, x: View<'_>) -> Result<Storage> { self.reject_f16(x, "swiglu_split") }
        }
    }

    /// Independent autograd leaf sharing the fixture's storage.
    pub(crate) fn leaf(t: &Tensor) -> Tensor {
        t.detach().requires_grad_()
    }

    /// Check the F16 forward result against the CPU reference before seeding backward.
    pub(crate) fn f16_backward(
        dev: Device,
        y: &Tensor,
        reference: &Tensor,
        grad: &Tensor,
        tol: f32,
        tag: &str,
    ) -> Result<crate::Grads> {
        assert_eq!(y.dtype(), DType::F16, "{tag}");
        assert_close(y, reference, tol, tag);
        y.backward_with(&grad.to_device(dev)?.to_dtype(DType::F16)?)
    }

    pub(crate) fn assert_close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
        let g = got.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let w = want.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(g.len(), w.len(), "{label}: len mismatch");
        for (i, (&a, &e)) in g.iter().zip(&w).enumerate() {
            assert!((a - e).abs() <= tol, "{label}[{i}]: {a} vs {e}");
        }
    }
}
