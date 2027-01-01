//! The [`Tensor`] handle: construction, inspection and data access.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use smallvec::SmallVec;

use crate::autograd::{self, Grads, GraphEdge, InputGrads, Node};
use crate::backend::{self, Backend, View};
use crate::closure::BackwardFn;
use crate::rng::Rng;
use crate::shared::{Shared, recycle};
use crate::storage::StorageCell;
use crate::{CpuStorage, DType, Device, Element, Error, Layout, Result, Shape, Storage};

/// A unique, never-reused tensor identity (used to key gradients).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorId(u64);

impl TensorId {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        TensorId(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

fn push_saved_unique(dst: &mut SmallVec<[(Shared<StorageCell>, u64); 2]>, item: (Shared<StorageCell>, u64)) {
    if !dst.iter().any(|(c, _)| Shared::ptr_eq(c, &item.0)) {
        dst.push(item);
    }
}

pub(crate) struct TensorInner {
    id: TensorId,
    storage: Shared<StorageCell>,
    layout: Layout,
    requires_grad: AtomicBool,
    node: Option<Shared<Node>>,
}

recycle!(TensorInner, weak);

impl TensorInner {
    #[inline]
    pub(crate) fn requires_grad_live(&self) -> bool {
        self.node.is_some() || self.requires_grad.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    #[inline]
    pub(crate) fn device(&self) -> Device {
        self.storage.device()
    }
}

/// The backend of a tensor's device. The CPU one is a constant, so ops on small CPU tensors need not count references
/// to it on a cache line that all threads share.
pub(crate) enum BackendRef {
    Cpu,
    Device(Arc<dyn Backend>),
}

impl BackendRef {
    #[inline]
    fn of(device: Device) -> Result<Self> {
        if device.is_cpu() { Ok(Self::Cpu) } else { backend::backend(device).map(Self::Device) }
    }
}

impl std::ops::Deref for BackendRef {
    type Target = dyn Backend;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Cpu => &crate::cpu::CpuBackend,
            Self::Device(b) => &**b,
        }
    }
}

/// An n-dimensional array with autograd (cheap `Arc` handle; ops return `Result`).
#[derive(Clone)]
pub struct Tensor(pub(crate) Shared<TensorInner>);

macro_rules! tensor_fns {
    ($($($doc:literal)? $vis:vis fn $name:ident $(<$($g:ident : $b:path),*>)? ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $($(#[doc = $doc])? $vis fn $name $(<$($g : $b),*>)? ($($args)*) $(-> $ret)? { $($body)* })*
    };
}

macro_rules! inline_getters {
    ($($($doc:literal)? $vis:vis fn $name:ident(&$self:ident) -> $ret:ty { $body:expr })*) => {
        $($(#[doc = $doc])? #[inline] $vis fn $name(&$self) -> $ret { $body })*
    };
}

macro_rules! dims_n {
    ($($doc:literal $fn:ident -> ($($ty:ty),*) : [$($p:ident),*] rank $r:literal;)*) => {
        $(#[doc = $doc] pub fn $fn(&self) -> Result<($($ty),*)> {
            match self.dims() {
                &[$($p),*] => Ok(($($p),*)),
                _ => Err(Error::invalid_shape(stringify!($fn), self.shape(), concat!("expected rank ", $r))),
            }
        })*
    };
}

macro_rules! track_wrappers {
    ($($(#[$m:meta])* $name:ident ($($extra:ident : $ety:ty),*) -> ($ii:expr, $sv:expr, $is:expr, $mk:ty, |$mb:ident, $o:pat_param| $call:expr);)*) => {
        $($(#[$m])* #[inline] pub(crate) fn $name<F>(self, op: &'static str, inputs: &[&Tensor], $($extra: $ety,)* $mb: $mk) -> Tensor where F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static { self.track_mode(op, inputs, $ii, $sv, $is, |$o| $call) })*
    };
}

impl Tensor {
    pub(crate) fn from_cell(storage: Shared<StorageCell>, layout: Layout) -> Tensor {
        Tensor(Shared::new(TensorInner {
            id: TensorId::next(),
            storage,
            layout,
            requires_grad: AtomicBool::new(false),
            node: None,
        }))
    }

    /// Wrap a storage as a contiguous tensor of `shape` (`storage.len() == shape.numel()`).
    pub fn from_storage(storage: Storage, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        if storage.len() != shape.numel() {
            return Err(Error::invalid_shape(
                "from_storage",
                &shape,
                format!("storage holds {} elements", storage.len()),
            ));
        }
        Ok(Self::make(storage, shape))
    }

    pub(crate) fn make(storage: Storage, shape: Shape) -> Tensor {
        debug_assert_eq!(storage.len(), shape.numel());
        Self::from_cell(Shared::new(StorageCell::new(storage)), Layout::contiguous(shape))
    }

    tensor_fns! {
        pub(crate) fn with_layout(&self, layout: Layout) -> Tensor { Self::from_cell(self.0.storage.clone(), layout) }
        "A tensor from host data." pub fn from_vec<T: Element>(data: Vec<T>, shape: impl Into<Shape>) -> Result<Tensor> { Self::from_storage(Storage::Cpu(T::into_storage(data)), shape) }
        "A tensor from a host slice (copied)." pub fn from_slice<T: Element>(data: &[T], shape: impl Into<Shape>) -> Result<Tensor> { Self::from_vec(data.to_vec(), shape) }
        "A tensor from raw native-endian bytes." pub fn from_bytes(bytes: &[u8], dtype: DType, shape: impl Into<Shape>) -> Result<Tensor> { Self::from_storage(Storage::Cpu(CpuStorage::from_bytes(bytes, dtype)?), shape) }
        "A rank-0 `F32` tensor." pub fn scalar(v: f32) -> Tensor { Self::make(Storage::Cpu(CpuStorage::F32(vec![v])), Shape::scalar()) }
        "`F32` zeros on the CPU." pub fn zeros(shape: impl Into<Shape>) -> Tensor { Self::full(shape, 0.0) }
        "`F32` ones on the CPU." pub fn ones(shape: impl Into<Shape>) -> Tensor { Self::full(shape, 1.0) }
        "`F32` tensor filled with `value` on the CPU." pub fn full(shape: impl Into<Shape>, value: f32) -> Tensor { let s = shape.into(); Self::make(Storage::Cpu(CpuStorage::F32(crate::cpu::alloc_filled(s.numel(), value))), s) }
        "A tensor of `dtype` on `device` filled with `value`." pub fn full_with(shape: impl Into<Shape>, value: f64, dtype: DType, device: Device) -> Result<Tensor> { let s = shape.into(); Ok(Self::make(backend::backend(device)?.full(device, dtype, s.numel(), value)?, s)) }
        "Zeros of `dtype` on `device`." pub fn zeros_with(shape: impl Into<Shape>, dtype: DType, device: Device) -> Result<Tensor> { Self::full_with(shape, 0.0, dtype, device) }
        "Zeros with this tensor's shape, dtype and device." pub fn zeros_like(&self) -> Result<Tensor> { self.full_like(0.0) }
        "Ones with this tensor's shape, dtype and device." pub fn ones_like(&self) -> Result<Tensor> { self.full_like(1.0) }
        "`value` everywhere, with this tensor's shape, dtype and device." pub fn full_like(&self, value: f64) -> Result<Tensor> { Self::full_with(self.shape(), value, self.dtype(), self.device()) }
        "Size of dimension `d` (negative counts from the end)." pub fn dim(&self, d: impl crate::Dim) -> Result<usize> { self.shape().dim(d) }
        "True if `self` and `other` share a storage buffer." pub fn same_storage(&self, other: &Tensor) -> bool { Shared::ptr_eq(&self.0.storage, &other.0.storage) }
        "Opaque storage identity (the address of the inner storage cell; no lock acquired). Only valid for comparing concurrently live tensors; a dropped storage's address may be reused by a later allocation." pub fn storage_ptr_id(&self) -> usize { Shared::as_ptr(&self.0.storage) as usize }
        "Mark this leaf as requiring grad and return it." pub fn requires_grad_(self) -> Tensor { self.set_requires_grad(true); self }
        "New tensor sharing the data, cut from the graph." pub fn detach(&self) -> Tensor { self.with_layout(self.0.layout.clone()) }
        "Reverse-mode gradients seeded with `grad` (same shape as `self`)." pub fn backward_with(&self, grad: &Tensor) -> Result<Grads> { autograd::backward(self, grad.detach()) }
        pub(crate) fn backend(&self) -> Result<BackendRef> { BackendRef::of(self.device()) }
        "Elements in row-major order as host data (downloads from device if needed)." pub fn to_cpu_storage(&self) -> Result<CpuStorage> { let b = self.backend()?; self.with_view(|v| b.download(v)) }
    }

    pub(crate) fn uninit_with(shape: impl Into<Shape>, dtype: DType, device: Device) -> Result<Tensor> {
        let shape = shape.into();
        let s = if device.is_cpu() && dtype == DType::F32 {
            Storage::Cpu(CpuStorage::F32(crate::cpu::alloc_uninit(shape.numel())))
        } else {
            backend::backend(device)?.alloc_uninit(device, dtype, shape.numel())?
        };
        Ok(Self::make(s, shape))
    }

    /// `start, start + step, ..` up to (excluding) `end`, as `F32`.
    pub fn arange(start: f32, end: f32, step: f32) -> Result<Tensor> {
        if step == 0.0 || !step.is_finite() || !start.is_finite() || !end.is_finite() {
            return Err(Error::invalid_arg("arange", format!("bad range {start}..{end} step {step}")));
        }
        let n = ((end - start) / step).ceil().max(0.0) as usize;
        Self::from_vec((0..n).map(|i| start + i as f32 * step).collect(), [n])
    }

    /// `start..end` as `I64` (for index tensors).
    pub fn arange_i64(start: i64, end: i64) -> Tensor {
        let v: Vec<i64> = (start..end.max(start)).collect();
        let n = v.len();
        Self::make(Storage::Cpu(CpuStorage::I64(v)), Shape::new(&[n]))
    }

    /// `n` evenly spaced values from `start` to `end` inclusive, as `F32`.
    pub fn linspace(start: f32, end: f32, n: usize) -> Tensor {
        let v = match n {
            0 => vec![],
            1 => vec![start],
            _ => {
                let step = (end as f64 - start as f64) / (n - 1) as f64;
                (0..n)
                    .map(|i| if i == n - 1 { end } else { (start as f64 + i as f64 * step) as f32 })
                    .collect()
            }
        };
        Self::make(Storage::Cpu(CpuStorage::F32(v)), Shape::new(&[n]))
    }

    /// The `n x n` identity matrix, `F32`.
    pub fn eye(n: usize) -> Tensor {
        let mut v = vec![0f32; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        Self::make(Storage::Cpu(CpuStorage::F32(v)), Shape::new(&[n, n]))
    }

    /// Uniform samples in `[lo, hi)`, `F32` on the CPU.
    pub fn rand_uniform(shape: impl Into<Shape>, lo: f32, hi: f32, rng: &mut Rng) -> Tensor {
        Self::filled_by(shape.into(), |v| v.iter_mut().for_each(|x| *x = rng.uniform(lo, hi)))
    }

    /// Normal samples `(mean, std)`, `F32` on the CPU.
    pub fn randn(shape: impl Into<Shape>, mean: f32, std: f32, rng: &mut Rng) -> Tensor {
        Self::filled_by(shape.into(), |v| rng.fill_normal(v, mean, std))
    }

    /// An `F32` tensor on the CPU in a buffer from the CPU buffer cache. `fill` must write every element.
    fn filled_by(shape: Shape, fill: impl FnOnce(&mut [f32])) -> Tensor {
        let mut v = crate::cpu::alloc_uninit(shape.numel());
        fill(&mut v);
        Self::make(Storage::Cpu(CpuStorage::F32(v)), shape)
    }

    fn philox_on(
        op: &'static str,
        shape: Shape,
        device: Device,
        rng: &mut Rng,
        gpu: impl FnOnce(&dyn Backend, usize, u64, u64) -> Result<Storage>,
        cpu: impl FnOnce(usize, u64, u64) -> Result<Storage>,
    ) -> Result<Tensor> {
        let b = backend::backend(device)?;
        let (key, offset) = (rng.next_u64(), rng.next_u64());
        let s = match gpu(&*b, shape.numel(), key, offset) {
            Ok(s) => s,
            Err(Error::NotSupported { .. }) => {
                b.upload(device, cpu(shape.numel(), key, offset)?.as_cpu(op)?)?
            }
            Err(e) => return Err(e),
        };
        Ok(Self::make(s, shape))
    }

    /// Deterministic Philox-4x32-10 uniform samples in `[lo, hi)` of `dtype` (`F32` or `F16`) on `device`.
    pub fn rand_uniform_on(
        shape: impl Into<Shape>,
        lo: f32,
        hi: f32,
        dtype: DType,
        device: Device,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        let op = "rand_uniform_on";
        if !dtype.is_float() {
            return Err(Error::UnsupportedDType { op, dtype });
        }
        crate::rng::philox::uniform_clamp_bounds(dtype, lo, hi)?;
        Self::philox_on(
            op,
            shape.into(),
            device,
            rng,
            |b, n, k, o| b.rand_uniform_philox(device, dtype, n, lo, hi, k, o),
            |n, k, o| crate::rng::philox::cpu_rand_uniform(dtype, n, lo, hi, k, o),
        )
    }

    /// Deterministic Philox-4x32-10 normal samples `(mean, std)` of `dtype` (`F32` or `F16`) on `device`.
    pub fn randn_on(
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
        dtype: DType,
        device: Device,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        let op = "randn_on";
        if !dtype.is_float() {
            return Err(Error::UnsupportedDType { op, dtype });
        }
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(Error::invalid_arg(op, format!("bad normal params mean={mean}, std={std}")));
        }
        Self::philox_on(
            op,
            shape.into(),
            device,
            rng,
            |b, n, k, o| b.rand_normal_philox(device, dtype, n, mean, std, k, o),
            |n, k, o| crate::rng::philox::cpu_rand_normal(dtype, n, mean, std, k, o),
        )
    }

    inline_getters! {
        "Identity used by [`Grads`]." pub fn id(&self) -> TensorId { self.0.id }
        "Logical shape." pub fn shape(&self) -> &Shape { self.0.layout.shape() }
        "Logical dimensions." pub fn dims(&self) -> &[usize] { self.0.layout.dims() }
        "Number of dimensions." pub fn rank(&self) -> usize { self.0.layout.rank() }
        "Number of elements." pub fn numel(&self) -> usize { self.0.layout.numel() }
        "Element type." pub fn dtype(&self) -> DType { self.0.storage.dtype() }
        "Device." pub fn device(&self) -> Device { self.0.storage.device() }
        "Strided layout over the storage." pub fn layout(&self) -> &Layout { &self.0.layout }
        "True if elements are row-major without gaps." pub fn is_contiguous(&self) -> bool { self.0.layout.is_contiguous() }
        "True if gradients flow to or through this tensor." pub fn requires_grad(&self) -> bool { self.0.node.is_some() || self.0.requires_grad.load(Ordering::Relaxed) }
        "True if this tensor was not produced by a recorded op." pub fn is_leaf(&self) -> bool { self.0.node.is_none() }
        "Name of the op that produced this tensor, if recorded." pub fn grad_fn_name(&self) -> Option<&'static str> { self.0.node.as_ref().map(|n| n.op) }
        "Storage mutation version, bumped by in-place writes and conversions." pub fn storage_version(&self) -> u64 { self.0.storage.version() }
        "Number of live handles (tensors, views, and saved autograd nodes) sharing this storage." pub fn storage_ref_count(&self) -> usize { Shared::strong_count(&self.0.storage) }
        pub(crate) fn node(&self) -> Option<&Node> { self.0.node.as_deref() }
        pub(crate) fn node_arc(&self) -> Option<Shared<Node>> { self.0.node.clone() }
        pub(crate) fn cell(&self) -> &Shared<StorageCell> { &self.0.storage }
        pub(crate) fn is_exclusive(&self) -> bool { Shared::strong_count(&self.0) == 1 && Shared::strong_count(&self.0.storage) == 1 }
        pub(crate) fn saved_cell(&self) -> (Shared<StorageCell>, u64) { (self.0.storage.clone(), self.storage_version()) }
    }

    #[inline]
    pub(crate) fn is_uniquely_owned(&mut self) -> bool {
        Shared::get_mut(&mut self.0).is_some_and(|inner| Shared::get_mut(&mut inner.storage).is_some())
    }

    dims_n! {
        "Two dims of a rank-2 tensor." dims2 -> (usize, usize) : [a, b] rank "2";
        "Three dims of a rank-3 tensor." dims3 -> (usize, usize, usize) : [a, b, c] rank "3";
        "Four dims of a rank-4 tensor." dims4 -> (usize, usize, usize, usize) : [a, b, c, d] rank "4";
    }

    /// Set whether this leaf requires grad.
    ///
    /// Affects subsequent recorded ops. Enabling `requires_grad` after a forward pass does not
    /// retroactively differentiate ops already recorded while it was `false`, whereas disabling it
    /// still suppresses gradient delivery for live leaves.
    pub fn set_requires_grad(&self, on: bool) {
        self.0.requires_grad.store(on, Ordering::Relaxed)
    }

    fn scalar_seed(&self, op: &str, with_op: &str) -> Result<Tensor> {
        if self.numel() != 1 {
            return Err(Error::Autograd(format!(
                "{op}() needs a single-element tensor, got shape {}; use {with_op}(grad)",
                self.shape()
            )));
        }
        self.ones_like()
    }

    /// Reverse-mode gradients of this single-element tensor w.r.t. every contributing grad leaf.
    pub fn backward(&self) -> Result<Grads> {
        autograd::backward(self, self.scalar_seed("backward", "backward_with")?)
    }

    /// Like [`Tensor::backward`], consuming the autograd graph progressively to free saved
    /// activations and intermediate gradients as reverse traversal walks backward.
    ///
    /// Each reachable graph node can be consumed at most once; running backward again on a clone
    /// or another root sharing already-consumed nodes returns [`Error::Autograd`].
    pub fn backward_consuming(self) -> Result<Grads> {
        let seed = self.scalar_seed("backward_consuming", "backward_with_consuming")?;
        autograd::backward_consuming(self, seed)
    }

    /// Like [`Tensor::backward_with`], consuming the autograd graph progressively to free saved
    /// activations and intermediate gradients as reverse traversal walks backward.
    ///
    /// Each reachable graph node can be consumed at most once; running backward again on a clone
    /// or another root sharing already-consumed nodes returns [`Error::Autograd`].
    pub fn backward_with_consuming(self, grad: &Tensor) -> Result<Grads> {
        autograd::backward_consuming(self, grad.detach())
    }

    #[inline]
    pub(crate) fn needs_track(inputs: &[&Tensor]) -> bool {
        autograd::is_grad_enabled() && inputs.iter().any(|t| t.requires_grad())
    }

    #[inline]
    fn track_mode<F>(
        self,
        op: &'static str,
        inputs: &[&Tensor],
        include_inputs: bool,
        saved: &[&Tensor],
        include_self: bool,
        make_bw: impl FnOnce(Option<Tensor>) -> F,
    ) -> Tensor
    where
        F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static,
    {
        if !Self::needs_track(inputs) {
            return self;
        }
        let mut cells: SmallVec<[(Shared<StorageCell>, u64); 2]> = SmallVec::with_capacity(
            (if include_inputs { inputs.len() } else { 0 }) + saved.len() + usize::from(include_self),
        );
        if include_inputs {
            for &t in inputs {
                push_saved_unique(&mut cells, t.saved_cell());
            }
        }
        for &t in saved {
            push_saved_unique(&mut cells, t.saved_cell());
        }
        let out_copy = include_self.then(|| {
            let c = self.detach();
            push_saved_unique(&mut cells, c.saved_cell());
            c
        });
        self.record(op, inputs, cells, BackwardFn::new(make_bw(out_copy)))
    }

    /// This op input as its backward closure keeps it: a tensor to read under `no_grad`.
    ///
    /// Shares the handle of a result instead of making a detached one. The node it came from is held by the op's
    /// [`GraphEdge`] anyway. A leaf is always detached: it may start to require grad later, and the edges of other ops
    /// must be able to tell when the caller has dropped it. Only for inputs: any other tensor would hold its graph from
    /// inside the closure.
    #[inline]
    pub(crate) fn captured(&self) -> Tensor {
        if self.is_leaf() { self.detach() } else { self.clone() }
    }

    /// `self` cut from the graph, reusing the handle when nothing else holds it.
    fn into_detached(mut self) -> Tensor {
        let plain =
            Shared::get_mut(&mut self.0).is_some_and(|t| t.node.is_none() && !*t.requires_grad.get_mut());
        if plain { self } else { self.detach() }
    }

    /// Record a downstream op on `output`, version-checking `saved` and, if `with_output`, `output` itself.
    fn record_custom<F>(
        name: &'static str,
        inputs: &[&Tensor],
        saved: &[&Tensor],
        with_output: bool,
        output: Tensor,
        backward: F,
    ) -> Tensor
    where
        F: Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        let output = output.into_detached();
        if !Self::needs_track(inputs) {
            return output;
        }
        let mut cells = SmallVec::with_capacity(saved.len() + usize::from(with_output));
        for t in saved.iter().copied().chain(with_output.then_some(&output)) {
            push_saved_unique(&mut cells, t.saved_cell());
        }
        let backward = move |g: &Tensor| Ok(SmallVec::from_vec(backward(g)?));
        output.record(name, inputs, cells, BackwardFn::new(backward))
    }

    track_wrappers! {
        maybe_track() -> (true, &[], false, impl FnOnce() -> F, |mb, _| mb());
        /// Track an op whose backward closure reads no tensor storages (zero saved storage refs).
        maybe_track_none() -> (false, &[], false, impl FnOnce() -> F, |mb, _| mb());
        /// Track an op recording version checks ONLY for `saved` (not automatically for `inputs`).
        maybe_track_only_saved(saved: &[&Tensor]) -> (false, saved, false, impl FnOnce() -> F, |mb, _| mb());
        /// Like [`maybe_track`], also recording `self`'s own storage version and passing `self.detach()` to `make_bw`.
        maybe_track_out() -> (true, &[], true, impl FnOnce(Tensor) -> F, |mb, o| mb(o.unwrap()));
        /// Track an op whose backward reads ONLY `self`'s output storage (not `inputs`), passing `self.detach()` to `make_bw`.
        maybe_track_only_out() -> (false, &[], true, impl FnOnce(Tensor) -> F, |mb, o| mb(o.unwrap()));
    }

    /// Record a custom differentiable op built outside folo-core.
    ///
    /// ```
    /// use folo_core::{no_grad, Result, Tensor};
    /// fn fused_mul(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    ///     let out = { let _g = no_grad(); x.mul(y)? };
    ///     let (xs, ys) = (x.detach(), y.detach());
    ///     Tensor::custom_op("fused_mul", &[x, y], out, move |g| Ok(vec![Some(g.mul(&ys)?), Some(g.mul(&xs)?)]))
    /// }
    /// let x = Tensor::from_slice(&[2.0f32], [1])?.requires_grad_();
    /// let y = Tensor::from_slice(&[3.0f32], [1])?;
    /// assert_eq!(fused_mul(&x, &y)?.sum_all()?.backward()?.get(&x).unwrap().to_vec::<f32>()?, vec![3.0]);
    /// # Ok::<(), folo_core::Error>(())
    /// ```
    pub fn custom_op<F>(name: &'static str, inputs: &[&Tensor], output: Tensor, backward: F) -> Result<Tensor>
    where
        F: Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        Ok(Self::record_custom(name, inputs, inputs, true, output, backward))
    }

    /// Like [`Tensor::custom_op`], for ops whose backward closure reads no saved input or output
    /// storages (for example, strictly linear ops whose backward depends only on the upstream
    /// gradient), pinning zero [`StorageCell`]s on the autograd tape.
    ///
    /// ```
    /// use folo_core::{no_grad, Result, Tensor};
    /// fn fused_add(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    ///     let out = { let _g = no_grad(); x.add(y)? };
    ///     Tensor::custom_op_no_saved("fused_add", &[x, y], out, |g| Ok(vec![Some(g.clone()), Some(g.clone())]))
    /// }
    /// let x = Tensor::from_slice(&[2.0f32], [1])?.requires_grad_();
    /// let y = Tensor::from_slice(&[3.0f32], [1])?.requires_grad_();
    /// let gs = fused_add(&x, &y)?.sum_all()?.backward()?;
    /// assert_eq!(gs.get(&x).unwrap().to_vec::<f32>()?, vec![1.0]);
    /// assert_eq!(gs.get(&y).unwrap().to_vec::<f32>()?, vec![1.0]);
    /// # Ok::<(), folo_core::Error>(())
    /// ```
    pub fn custom_op_no_saved<F>(
        name: &'static str,
        inputs: &[&Tensor],
        output: Tensor,
        backward: F,
    ) -> Result<Tensor>
    where
        F: Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        Ok(Self::record_custom(name, inputs, &[], false, output, backward))
    }

    /// Like [`Tensor::custom_op`], for ops whose backward closure reads ONLY the explicitly listed
    /// `saved` tensors (neither `inputs` nor `output` is automatically pinned or version-checked).
    ///
    /// Use this when an op's backward needs only auxiliary detached metadata (such as compact index
    /// buffers) without pinning large activation inputs or outputs on the autograd tape.
    ///
    /// ```
    /// use folo_core::{no_grad, Result, Tensor};
    /// fn mask_scale(x: &Tensor, mask: &Tensor) -> Result<Tensor> {
    ///     let out = { let _g = no_grad(); x.mul(mask)? };
    ///     let m = mask.detach();
    ///     Tensor::custom_op_only_saved("mask_scale", &[x], &[mask], out, move |g| {
    ///         Ok(vec![Some(g.mul(&m)?)])
    ///     })
    /// }
    /// let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    /// let m = Tensor::from_slice(&[0.5f32, 4.0], [2])?;
    /// assert_eq!(
    ///     mask_scale(&x, &m)?.sum_all()?.backward()?.get(&x).unwrap().to_vec::<f32>()?,
    ///     vec![0.5, 4.0]
    /// );
    /// # Ok::<(), folo_core::Error>(())
    /// ```
    pub fn custom_op_only_saved<F>(
        name: &'static str,
        inputs: &[&Tensor],
        saved: &[&Tensor],
        output: Tensor,
        backward: F,
    ) -> Result<Tensor>
    where
        F: Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        Ok(Self::record_custom(name, inputs, saved, false, output, backward))
    }

    /// Attach a backward node that version-checks all `inputs` plus any additional `saved` cells.
    pub(crate) fn track_saved_cells<F>(
        self,
        op: &'static str,
        inputs: &[&Tensor],
        saved: SmallVec<[(Shared<StorageCell>, u64); 1]>,
        backward: F,
    ) -> Tensor
    where
        F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static,
    {
        if !Self::needs_track(inputs) {
            return self;
        }
        let mut all_saved: SmallVec<[(Shared<StorageCell>, u64); 2]> =
            SmallVec::with_capacity(inputs.len() + saved.len());
        for &t in inputs {
            push_saved_unique(&mut all_saved, t.saved_cell());
        }
        for s in saved {
            push_saved_unique(&mut all_saved, s);
        }
        self.record(op, inputs, all_saved, BackwardFn::new(backward))
    }

    /// Attach a backward node using storage-free [`GraphEdge`]s and version-checking ONLY `saved`.
    pub(crate) fn track_only_saved<F>(
        self,
        op: &'static str,
        inputs: &[&Tensor],
        saved: SmallVec<[(Shared<StorageCell>, u64); 2]>,
        backward: F,
    ) -> Tensor
    where
        F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static,
    {
        if !Self::needs_track(inputs) {
            return self;
        }
        self.record(op, inputs, saved, BackwardFn::new(backward))
    }

    /// Attach the node of an op the caller found to need one ([`Tensor::needs_track`]).
    fn record(
        mut self,
        op: &'static str,
        inputs: &[&Tensor],
        saved: SmallVec<[(Shared<StorageCell>, u64); 2]>,
        backward: BackwardFn,
    ) -> Tensor {
        let edges = inputs.iter().map(|&t| GraphEdge::from_tensor(t)).collect();
        let node = Shared::new(Node::new(op, edges, saved, backward));
        if let Some(inner) = Shared::get_mut(&mut self.0)
            && inner.node.is_none()
            && !*inner.requires_grad.get_mut()
        {
            inner.node = Some(node);
            return self;
        }
        let inner = &self.0;
        Tensor(Shared::new(TensorInner {
            id: TensorId::next(),
            storage: inner.storage.clone(),
            layout: inner.layout.clone(),
            requires_grad: AtomicBool::new(false),
            node: Some(node),
        }))
    }

    /// Whether this tensor's storage currently holds a cached `F16` shadow populated by [`Tensor::to_f16_cached`]
    /// or [`Tensor::prewarm_f16_caches`].
    #[inline]
    pub fn has_f16_cache(&self) -> bool {
        self.0.storage.has_f16_cache()
    }

    /// Batch-populates the cached `F16` shadows of eligible full-storage contiguous `F32` tensors on
    /// `F16`-capable device backends via [`backend::Backend::cast_many_f32_to_f16`].
    ///
    /// Deduplicates shared storages, skips CPU tensors, non-`F32` tensors, sub-views, empty tensors,
    /// backends where [`backend::computes_f16`] is false, and storages that already hold a valid shadow
    /// for their current version. Returns the number of shadows freshly populated.
    pub fn prewarm_f16_caches(tensors: &[&Tensor]) -> Result<usize> {
        if tensors.is_empty() {
            return Ok(0);
        }
        let mut seen: std::collections::HashMap<*const StorageCell, (usize, usize)> =
            std::collections::HashMap::new();
        let mut by_device: Vec<(Device, Vec<&Tensor>)> = Vec::new();
        for &t in tensors {
            let dev = t.device();
            if dev.is_cpu()
                || t.dtype() != DType::F32
                || !backend::computes_f16(dev)
                || t.numel() == 0
                || !t.is_contiguous()
                || t.layout().offset() != 0
            {
                continue;
            }
            let ptr = Shared::as_ptr(&t.0.storage);
            if let Some(&(dev_idx, group_idx)) = seen.get(&ptr) {
                if t.numel() > by_device[dev_idx].1[group_idx].numel() {
                    by_device[dev_idx].1[group_idx] = t;
                }
                continue;
            }
            let (dev_idx, group_idx) = if let Some(di) = by_device.iter().position(|(d, _)| *d == dev) {
                let gi = by_device[di].1.len();
                by_device[di].1.push(t);
                (di, gi)
            } else {
                let di = by_device.len();
                by_device.push((dev, vec![t]));
                (di, 0)
            };
            seen.insert(ptr, (dev_idx, group_idx));
        }
        let mut populated = 0usize;
        for (dev, group) in by_device {
            // Acquire read locks in canonical storage-pointer order so concurrent callers never deadlock,
            // while keeping `group` order for stable multi-tensor batching and bind-group reuse.
            let mut lock_order: Vec<usize> = (0..group.len()).collect();
            lock_order.sort_unstable_by_key(|&i| Shared::as_ptr(&group[i].0.storage) as usize);
            let mut guards: Vec<Option<std::sync::RwLockReadGuard<'_, Storage>>> =
                (0..group.len()).map(|_| None).collect();
            for i in lock_order {
                guards[i] = Some(group[i].0.storage.read());
            }
            let mut eligible: Vec<(usize, u64, Layout)> = Vec::new();
            for (i, &t) in group.iter().enumerate() {
                let g = guards[i].as_ref().expect("locked above");
                if g.dtype() == DType::F32
                    && g.device() == dev
                    && g.len() == t.numel()
                    && t.0.layout.fits(g.len())
                    && !t.0.storage.has_valid_f16(g)
                {
                    eligible.push((i, t.0.storage.version(), Layout::contiguous(Shape::new(&[g.len()]))));
                }
            }
            if eligible.is_empty() {
                continue;
            }
            let views: Vec<View<'_>> = eligible
                .iter()
                .map(|(i, _, layout)| View::new(guards[*i].as_ref().expect("locked above"), layout))
                .collect();
            let f16s = backend::backend(dev)?.cast_many_f32_to_f16(&views)?;
            if f16s.len() != eligible.len() {
                return Err(Error::Backend {
                    backend: "?",
                    msg: format!(
                        "cast_many_f32_to_f16: backend returned {} storages for {} inputs",
                        f16s.len(),
                        eligible.len()
                    ),
                });
            }
            for ((i, ver, _), f16_storage) in eligible.into_iter().zip(f16s) {
                let g = guards[i].as_ref().expect("locked above");
                if group[i].0.storage.install_f16(g, ver, f16_storage) {
                    populated += 1;
                }
            }
        }
        Ok(populated)
    }

    /// Detached `F16` view of `self`, caching the converted shadow buffer on any full-storage `F32` view
    /// (including transposed views such as `w.t()`) until the next in-place write.
    pub fn to_f16_cached(&self) -> Result<Tensor> {
        if self.dtype() == DType::F16 {
            return Ok(self.detach());
        }
        if self.dtype() == DType::F32 {
            let guard = self.0.storage.read();
            if guard.dtype() == DType::F32 && guard.len() == self.numel() && self.0.layout.fits(guard.len()) {
                let f16_cell = self.0.storage.get_or_make_f16(&guard, || {
                    let b = backend::backend(guard.device())?;
                    b.cast(View::new(&guard, &Layout::contiguous(Shape::new(&[guard.len()]))), DType::F16)
                })?;
                return Ok(Self::from_cell(f16_cell, self.0.layout.clone()));
            }
        }
        crate::with_no_grad(|| self.to_dtype(DType::F16))
    }

    /// Compare this generation across read-locked views to detect intervening writes.
    /// Every writer advances it under the exclusive lock, including unversioned writes.
    /// [`Self::storage_version`] can advance while a writer is still waiting.
    #[inline]
    pub fn storage_write_generation(&self) -> u64 {
        self.0.storage.write_generation()
    }

    /// Run `f` with a backend [`View`] of this tensor (read-locked for the duration).
    pub fn with_view<R>(&self, f: impl FnOnce(View<'_>) -> R) -> R {
        let s = self.0.storage.read();
        f(View::of_cell(&s, &self.0.layout, self.0.storage.derived()))
    }

    /// Run `f` with backend [`View`]s of `ts`, holding one deduplicated read lock per distinct storage cell
    /// across the entire call (so views sharing a cell never self-deadlock and no borrowed storage can be
    /// mutated or replaced before `f` finishes).
    pub fn with_views<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
        crate::ops::with_views_dyn(ts, f)
    }

    /// Non-blocking deduplicated read [`View`]s across `ts`: acquires one `try_read` guard per distinct
    /// storage cell and invokes `f`, returning `None` immediately if any input storage is write-locked.
    pub fn try_with_views<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> Option<R> {
        crate::ops::try_with_views_dyn(ts, f)
    }

    /// Value derived from this CPU `F32` tensor's row-major elements, cached with its storage until next write.
    pub fn derived_f32<T: std::any::Any + Send + Sync>(
        &self,
        key: u64,
        make: impl FnOnce(&[f32]) -> T,
    ) -> Result<Arc<T>> {
        use std::hash::{Hash, Hasher};
        self.with_view(|v| {
            let data = crate::cpu::contiguous_f32(&v, "derived_f32")?;
            let mut h = std::hash::DefaultHasher::new();
            ("Tensor::derived_f32", key, v.layout.offset(), v.layout.shape().dims(), v.layout.strides())
                .hash(&mut h);
            Ok(v.derived(h.finish(), || make(&data)))
        })
    }

    /// Elements in row-major order (`T` must match `self.dtype()`).
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        if self.dtype() != T::DTYPE {
            return Err(Error::DTypeMismatch { op: "to_vec", expected: T::DTYPE, got: self.dtype() });
        }
        if self.device().is_cpu() {
            let s = self.0.storage.read();
            return Ok(crate::cpu::elementwise::copy_strided(
                T::slice(s.as_cpu("to_vec")?).expect("dtype"),
                &self.0.layout,
            ));
        }
        Ok(T::from_storage(self.to_cpu_storage()?).expect("dtype"))
    }

    /// Rows of a rank-2 tensor.
    pub fn to_vec2<T: Element>(&self) -> Result<Vec<Vec<T>>> {
        let (r, c) = self.dims2()?;
        let v = self.to_vec::<T>()?;
        Ok(if c == 0 { vec![vec![]; r] } else { v.chunks(c).map(<[T]>::to_vec).collect() })
    }

    /// Single element of a one-element tensor.
    pub fn item<T: Element>(&self) -> Result<T> {
        if self.numel() != 1 {
            return Err(Error::invalid_shape("item", self.shape(), "expected exactly one element"));
        }
        Ok(self.to_vec::<T>()?[0])
    }

    /// Run `f` on elements as one contiguous `&[f32]` (CPU, `F32`), borrowing when contiguous.
    pub fn with_f32_slice<R>(&self, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        let s = self.0.storage.read();
        let data = s.as_cpu("with_f32_slice")?.as_f32("with_f32_slice")?;
        match self.0.layout.contiguous_range() {
            Some(r) => Ok(f(&data[r])),
            None => Ok(f(&crate::cpu::elementwise::copy_strided(data, &self.0.layout))),
        }
    }

    /// Consume `self` and return its backing `Vec<f32>` with zero copies when `self` has unique,
    /// tight, contiguous CPU `F32` ownership outside autograd; otherwise return `Err(self)` untouched.
    ///
    /// Succeeds only when autograd recording is disabled (`!is_grad_enabled()`), `!self.requires_grad()`,
    /// `self` is a CPU `F32` tensor at offset `0` with a contiguous layout, both the tensor handle
    /// (`TensorInner`) and its backing storage cell have no other strong or weak references
    /// (`Arc::get_mut`), and the backing `Vec<f32>` length equals `self.numel()` (rejecting
    /// prefix-narrowed views without mutating storage version or caches). When returning `Ok(vec)`,
    /// the tensor wrapper and any attached derived/F16 caches are dropped immediately with no storage
    /// locks held. Wrap `vec` back into a tensor with zero copies via [`Tensor::from_vec`].
    pub fn try_into_unique_cpu_f32(mut self) -> std::result::Result<Vec<f32>, Self> {
        if crate::is_grad_enabled()
            || !self.device().is_cpu()
            || self.dtype() != DType::F32
            || self.layout().offset() != 0
            || !self.layout().is_contiguous()
        {
            return Err(self);
        }
        let expected_len = self.numel();
        let Some(inner) = Shared::get_mut(&mut self.0) else {
            return Err(self);
        };
        if inner.node.is_some() || *inner.requires_grad.get_mut() {
            return Err(self);
        }
        let Some(cell) = Shared::get_mut(&mut inner.storage) else {
            return Err(self);
        };
        let Some(vec) = cell.try_take_cpu_f32(expected_len) else {
            return Err(self);
        };
        drop(self);
        Ok(vec)
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor{} {} {}", self.shape(), self.dtype(), self.device())?;
        if self.requires_grad() {
            write!(f, " requires_grad")?;
        }
        if self.device().is_cpu()
            && self.dtype() == DType::F32
            && let Ok(v) = self.to_vec::<f32>()
        {
            let n = v.len().min(8);
            write!(f, " {:?}{}", &v[..n], if v.len() > n { " .." } else { "" })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_generation_and_f16_cache_lifecycle() -> Result<()> {
        let t = Tensor::zeros([2]);
        let (view, gen0) = (t.narrow(0, 1, 1)?, t.storage_write_generation());
        drop(view.cell().write_unversioned());
        assert_eq!(t.storage_version(), 0);
        assert_ne!(t.storage_write_generation(), gen0);

        let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2])?;
        let (h1, h2, ht) = (w.to_f16_cached()?, w.to_f16_cached()?, w.t()?.to_f16_cached()?);
        assert!(
            h1.dtype() == DType::F16 && h1.same_storage(&h2) && ht.same_storage(&h1) && !h1.requires_grad()
        );
        assert_eq!(ht.to_dtype(DType::F32)?.to_vec::<f32>()?, [1., 3., 2., 4.]);
        assert_eq!(w.narrow(0, 1, 1)?.to_f16_cached()?.to_dtype(DType::F32)?.to_vec::<f32>()?, [3., 4.]);
        let ep = backend::storage_write_epoch();
        crate::with_no_grad(|| w.fill_assign(5.5))?;
        let h3 = w.to_f16_cached()?;
        assert!(
            backend::storage_write_epoch() > ep
                && !h3.same_storage(&h1)
                && h3.to_f16_cached()?.same_storage(&h3)
        );
        assert_eq!(h3.to_dtype(DType::F32)?.to_vec::<f32>()?, [5.5; 4]);

        let dev = Device::Gpu(49);
        crate::ops::test_mock::MockF16Backend::register(dev)?;
        let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let full = Tensor::from_vec(data.clone(), [4, 4])?.to_device(dev)?;
        let (sub_s, sub_m) = (full.narrow(0, 0, 1)?, full.narrow(0, 0, 2)?);
        assert_eq!(Tensor::prewarm_f16_caches(&[&sub_s, &sub_m])?, 0);
        assert!(!full.has_f16_cache());
        assert_eq!(Tensor::prewarm_f16_caches(&[&sub_s, &sub_m, &full])?, 1);
        assert!(full.has_f16_cache() && full.to_f16_cached()?.to_dtype(DType::F32)?.to_vec::<f32>()? == data);
        crate::with_no_grad(|| full.fill_assign(2.0))?;
        assert!(!full.has_f16_cache() && Tensor::prewarm_f16_caches(&[&full, &sub_m])? == 1);
        assert_eq!(full.to_f16_cached()?.to_dtype(DType::F32)?.to_vec::<f32>()?, vec![2.0; 16]);
        Ok(())
    }

    #[test]
    fn try_into_unique_cpu_f32_enforces_exclusive_tight_ownership() -> Result<()> {
        let src = vec![1.0f32, 2.0, 3.0, 4.0];
        let src_ptr = src.as_ptr() as usize;
        let t = Tensor::from_vec(src, [2, 2])?.try_into_unique_cpu_f32().expect_err("grad enabled");
        let _ng = crate::no_grad();
        let owned = t.try_into_unique_cpu_f32().expect("unique under no_grad");
        assert_eq!((owned.as_ptr() as usize, &owned), (src_ptr, &vec![1.0, 2.0, 3.0, 4.0]));

        let base = Tensor::from_vec(owned, [2, 2])?;
        assert!(base.clone().try_into_unique_cpu_f32().is_err());
        assert!(base.detach().try_into_unique_cpu_f32().is_err());

        let (w, leaf) =
            (Tensor::ones([4]).requires_grad_(), Tensor::from_slice(&[10.0f32, 20., 30., 40.], [4])?);
        let recorded = crate::with_grad(|| w.add(&leaf))?;
        assert!(!leaf.requires_grad() && leaf.is_exclusive());
        let leaf = leaf.try_into_unique_cpu_f32().expect_err("Weak<TensorInner> autograd ref");
        drop(recorded);
        assert_eq!(leaf.try_into_unique_cpu_f32().expect("unique after drop"), vec![10., 20., 30., 40.]);

        let full = Tensor::from_vec(vec![1.0f32, 2., 3., 4.], [4])?;
        let _f16 = full.to_f16_cached()?;
        let prefix = full.narrow(0, 0, 2)?;
        drop(full);
        let cached = prefix.derived_f32(42, |s| s.to_vec())?;
        let (v0, g0) = (prefix.storage_version(), prefix.storage_write_generation());
        let prefix = prefix.try_into_unique_cpu_f32().expect_err("oversized backing storage");
        assert_eq!(
            (prefix.storage_version(), prefix.storage_write_generation(), prefix.has_f16_cache()),
            (v0, g0, true)
        );
        assert!(Arc::ptr_eq(&prefix.derived_f32(42, |_| panic!("cache cleared"))?, &cached));
        drop(cached);

        for bad in [
            Tensor::from_vec(vec![1.0f32, 2., 3., 4.], [4])?.narrow(0, 2, 2)?,
            Tensor::zeros([2, 3]).t()?,
            Tensor::zeros_with([4], DType::F16, Device::Cpu)?,
            Tensor::zeros([4]).requires_grad_(),
        ] {
            assert!(bad.try_into_unique_cpu_f32().is_err());
        }
        Ok(())
    }
}
