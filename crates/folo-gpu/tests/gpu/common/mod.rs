//! Shared harness, device management, parity assertions, tracing, and replay helpers for `tests/gpu/`.

mod fixtures;
pub(crate) use fixtures::*;

use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use folo_core::Storage;
pub(crate) use folo_core::rng::Rng;
pub(crate) use folo_core::{
    DType, Device, Error as CoreError, Grads, Shape, Tensor, no_grad, with_autocast, with_no_grad,
};
use folo_gpu::kernels::coop;
use folo_gpu::{
    ForwardPlans, GpuBuffer, GpuContext, GpuOptions, TracedOp, poison_uninit, set_storage_preflight_cap,
    set_storage_slots_cap,
};
use folo_nn::Module;
use half::f16;

/// Shared read lock for ordinary tests; `poison_uninit(true)` acquires a write lock via `PoisonGuard`.
///
/// Lock order: `TEST_LOCK` (read or write) first, then the device mutex of [`shared_gpu_locked`] or
/// [`private_coop_ctx`]. The reverse order deadlocks against every test that follows this one.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());
static SHARED_GPU_LOCK: Mutex<()> = Mutex::new(());

/// Acquire a shared read guard on [`TEST_LOCK`] (poison-tolerant).
pub(crate) fn read_lock() -> RwLockReadGuard<'static, ()> {
    TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

/// Panics when no thread holds `TEST_LOCK`, so a device helper called before it fails instead of hanging.
/// Another test's guard can hide the mistake in a parallel run; running the test alone always shows it.
#[track_caller]
fn assert_test_lock_held() {
    assert!(
        matches!(TEST_LOCK.try_write(), Err(TryLockError::WouldBlock)),
        "take TEST_LOCK (or a PoisonGuard) before using a GPU context"
    );
}

pub(crate) struct PoisonGuard(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
impl PoisonGuard {
    pub(crate) fn enable() -> Self {
        let w = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        poison_uninit(true);
        Self(w)
    }
}
impl Drop for PoisonGuard {
    fn drop(&mut self) {
        poison_uninit(false);
    }
}

pub(crate) struct SlotsCapGuard(Option<u32>);
impl SlotsCapGuard {
    pub(crate) fn set(cap: Option<u32>) -> Self {
        Self(set_storage_slots_cap(cap))
    }
}
impl Drop for SlotsCapGuard {
    fn drop(&mut self) {
        set_storage_slots_cap(self.0);
    }
}

pub(crate) struct PreflightCapGuard(Option<u64>);
impl PreflightCapGuard {
    pub(crate) fn set(cap: u64) -> Self {
        Self(set_storage_preflight_cap(Some(cap)))
    }
}
impl Drop for PreflightCapGuard {
    fn drop(&mut self) {
        set_storage_preflight_cap(self.0);
    }
}

/// Returns `false` and logs a skip note for software adapters unless `FOLO_GPU_TEST_SOFTWARE` is set.
pub(crate) fn is_usable_adapter(ctx: &GpuContext) -> bool {
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return false;
    }
    true
}

/// The shared context and its mutex. The caller must already hold `TEST_LOCK`.
#[track_caller]
pub(crate) fn shared_gpu_locked() -> Option<(MutexGuard<'static, ()>, GpuContext, Device)> {
    assert_test_lock_held();
    let ctx = GpuContext::shared().map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}")).ok()?;
    let dev = is_usable_adapter(&ctx).then(|| folo_gpu::init().ok())??;
    Some((SHARED_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner()), ctx, dev))
}

static PRIVATE_SLOTS: Mutex<Vec<bool>> = Mutex::new(Vec::new());
struct PrivateSlot(usize);
impl PrivateSlot {
    fn acquire() -> Self {
        let mut slots = PRIVATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = slots.iter().position(|&used| !used) {
            slots[i] = true;
            Self(i)
        } else {
            slots.push(true);
            Self(slots.len() - 1)
        }
    }
    fn device(&self) -> Device {
        Device::Gpu(10 + self.0)
    }
}
impl Drop for PrivateSlot {
    fn drop(&mut self) {
        PRIVATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner())[self.0] = false;
    }
}

/// Guard owning a private GPU context and its slot ordinal.
/// Keep this guard bound (even as `_ctx`) until the last use of the device and its tensors.
pub(crate) struct PrivateContext {
    ctx: GpuContext,
    _slot: PrivateSlot,
}
impl Deref for PrivateContext {
    type Target = GpuContext;
    fn deref(&self) -> &GpuContext {
        &self.ctx
    }
}

/// A context of its own, registered for this test. The caller must already hold `TEST_LOCK`, because caps that other
/// tests set under its write lock, such as `set_storage_slots_cap`, apply to every context of the process.
#[track_caller]
pub(crate) fn private_dev_opts(opts: GpuOptions) -> Option<(Device, PrivateContext)> {
    assert_test_lock_held();
    let ctx = GpuContext::with_options(&opts)
        .map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}"))
        .ok()?;
    if !is_usable_adapter(&ctx) {
        return None;
    }
    let slot = PrivateSlot::acquire();
    let dev = slot.device();
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, PrivateContext { ctx, _slot: slot }))
}
#[track_caller]
pub(crate) fn private_dev() -> Option<(Device, PrivateContext)> {
    private_dev_opts(GpuOptions::from_env())
}
#[track_caller]
pub(crate) fn private_dev_with_buffers(min: u32) -> Option<(Device, PrivateContext)> {
    private_dev().filter(|(_, ctx)| ctx.caps().max_storage_buffers >= min)
}
#[track_caller]
pub(crate) fn private_no_f16_dev() -> Option<(Device, PrivateContext)> {
    private_dev_opts(GpuOptions { enable_f16: false, tensor_cores: Some(false), ..GpuOptions::from_env() })
}

#[test]
fn private_slots_and_context_cache_reuse() {
    let _exclusive = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
    // 1. Slot reuse only after release (including panic unwind).
    let first = PrivateSlot::acquire();
    let second = std::thread::spawn(PrivateSlot::acquire).join().unwrap();
    let dev = first.device();
    assert_ne!(dev, second.device());
    assert!(
        std::panic::catch_unwind(move || {
            let _held = first;
            std::panic::resume_unwind(Box::new(()));
        })
        .is_err()
    );
    let rep = PrivateSlot::acquire();
    assert_eq!(rep.device(), dev);
    let other = second.device();
    drop(second);
    assert_eq!(PrivateSlot::acquire().device(), other);
    drop(rep);

    // 2. Stale context cache releases replaced queue before thread exit (no strong refs kept alive).
    {
        let Some((dev, ctx)) = private_dev() else { return };
        let marker = ctx.cached_static_value(0, &[], 1, || Ok::<_, ()>(())).unwrap();
        let old = std::sync::Arc::downgrade(&marker);
        drop(marker);
        std::thread::spawn(move || {
            assert!(folo_gpu::context_for(Device::Gpu(usize::MAX)).is_none());
            assert!(folo_gpu::context_for(dev).unwrap().same_device(&ctx));
            ctx.sync().unwrap();
            drop(ctx);
            let (next, _fresh) = private_dev().unwrap();
            assert_eq!(next, dev);
            assert!(old.upgrade().is_none());
        })
        .join()
        .unwrap();
    }

    // 3. Reused ordinal refreshes both the registered backend and GPU context.
    {
        let Some((dev, ctx)) = private_dev() else { return };
        let old_backend = folo_core::backend::backend(dev).unwrap();
        let old_ctx = folo_gpu::context_for(dev).unwrap();
        assert!(old_ctx.same_device(&ctx));
        drop(ctx);
        let (next, fresh) = private_no_f16_dev().expect("second private device on a usable adapter");
        assert_eq!(next, dev);
        assert!(!old_ctx.same_device(&fresh));
        assert!(folo_gpu::context_for(dev).unwrap().same_device(&fresh));
        assert!(!std::sync::Arc::ptr_eq(&old_backend, &folo_core::backend::backend(dev).unwrap()));
        assert!(!folo_core::backend::computes_f16(dev));
    }
}

pub(crate) fn float_dtypes(has_f16: bool) -> &'static [DType] {
    if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

/// Return all `(F32/F16, F32/F16)` dtype pairs when `f16` is enabled, else `[(F32, F32)]`.
pub(crate) fn dt_pairs(f16: bool) -> &'static [(DType, DType)] {
    if f16 {
        &[
            (DType::F32, DType::F32),
            (DType::F16, DType::F32),
            (DType::F32, DType::F16),
            (DType::F16, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32)]
    }
}

/// Upload a slice of POD values to a GPU buffer (allocates 4 bytes when empty).
pub(crate) fn up_pod<T: bytemuck::Pod>(ctx: &GpuContext, v: &[T]) -> GpuBuffer {
    if v.is_empty() { ctx.alloc(4).unwrap() } else { ctx.upload(bytemuck::cast_slice(v)).unwrap() }
}

/// Read `n` POD elements back from a raw GPU buffer.
pub(crate) fn rd_pod<T: bytemuck::Pod>(ctx: &GpuContext, b: &wgpu::Buffer, n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    bytemuck::cast_slice(&ctx.read(b, 0, (n * std::mem::size_of::<T>()) as u64).unwrap()).to_vec()
}

pub(crate) type GpuMode<'a> = (&'static str, Device, &'a GpuContext, bool);

pub(crate) struct TcDevs {
    pub dev_tc: Device,
    pub ctx_tc: PrivateContext,
    pub dev_notc: Device,
    pub ctx_notc: PrivateContext,
}

impl TcDevs {
    pub(crate) fn new() -> Option<Self> {
        let (dev_tc, ctx_tc) =
            private_dev_opts(GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() })?;
        let (dev_notc, ctx_notc) = private_dev()?;
        ctx_notc.set_tensor_cores(false);
        if coop::adapter_unavailable_reason(ctx_tc.adapter()).is_none() && ctx_tc.caps().shader_f16 {
            assert!(ctx_tc.tensor_cores(), "tensor cores disabled: {}", ctx_tc.tensor_cores_status());
        }
        Some(Self { dev_tc, ctx_tc, dev_notc, ctx_notc })
    }
    pub(crate) fn has_f16(&self) -> bool {
        self.ctx_tc.caps().shader_f16
    }
    pub(crate) fn has_tc(&self) -> bool {
        self.ctx_tc.tensor_cores()
    }
    pub(crate) fn conv_modes(&self) -> Vec<(DType, Vec<GpuMode<'_>>)> {
        let mut modes = vec![(DType::F32, vec![("F32", self.dev_tc, &*self.ctx_tc, false)])];
        if self.has_f16() {
            let mut m = vec![("F16 non-TC", self.dev_notc, &*self.ctx_notc, false)];
            if self.has_tc() {
                m.push(("F16 TC", self.dev_tc, &self.ctx_tc, true));
            }
            modes.push((DType::F16, m));
        }
        modes
    }
    pub(crate) fn parity_targets(
        &self,
        f32_tol: f32,
        f16_tol: f32,
    ) -> Vec<(&'static str, Device, DType, bool, f32)> {
        let mut t = vec![("F32", self.dev_tc, DType::F32, false, f32_tol)];
        if self.has_f16() {
            t.push(("F16 non-TC", self.dev_notc, DType::F16, false, f16_tol));
        }
        if self.has_tc() {
            t.push(("F16 TC", self.dev_tc, DType::F16, true, f16_tol));
        }
        t
    }
    /// Build the `(label, dev, ctx, dtype, is_tc)` sweep across F32, F16 non-TC, optional F16 TC, and optional `!f16`.
    pub(crate) fn all_runs<'a>(
        &'a self,
        nof16: Option<(Device, &'a GpuContext)>,
        allow_tc: bool,
    ) -> Vec<(&'static str, Device, &'a GpuContext, DType, bool)> {
        let mut runs = vec![("F32", self.dev_tc, &*self.ctx_tc, DType::F32, false)];
        if self.has_f16() {
            runs.push(("F16 non-TC", self.dev_notc, &*self.ctx_notc, DType::F16, false));
        }
        if self.has_tc() && allow_tc {
            runs.push(("F16 TC", self.dev_tc, &*self.ctx_tc, DType::F16, true));
        }
        if let Some((dev, ctx)) = nof16 {
            runs.extend([
                ("!f16 F32", dev, ctx, DType::F32, false),
                ("!f16 F16", dev, ctx, DType::F16, false),
            ]);
        }
        runs
    }
    #[track_caller]
    pub(crate) fn assert_all_registered(&self, ctx_nof16: &GpuContext) {
        for (tag, ctx) in [("TC", &*self.ctx_tc), ("non-TC", &*self.ctx_notc), ("!f16", ctx_nof16)] {
            assert_registered(ctx, tag);
        }
    }
}

/// The private tensor-core context and its mutex. The caller must already hold `TEST_LOCK`.
#[track_caller]
pub(crate) fn private_coop_ctx() -> Option<(GpuContext, MutexGuard<'static, ()>)> {
    assert_test_lock_held();
    static CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let ctx = CTX
        .get_or_init(|| {
            let base = GpuContext::shared()
                .map_err(|e| eprintln!("skipping tensor-core conv test (no adapter): {e}"))
                .ok()?;
            if !is_usable_adapter(&base) || !GpuOptions::from_env().enable_f16 {
                return None;
            }
            if let Some(reason) = coop::adapter_unavailable_reason(base.adapter()) {
                eprintln!("skipping tensor-core conv test ({reason})");
                return None;
            }
            let opts = GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() };
            let ctx = GpuContext::with_options(&opts).expect("private coop context on qualifying adapter");
            assert!(ctx.caps().coop_f16 && ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
            Some(ctx)
        })
        .clone()?;
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(ctx.set_tensor_cores(true), "{}", ctx.tensor_cores_status());
    Some((ctx, guard))
}

pub(crate) fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}
pub(crate) fn randn_s(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    randn(shape, seed).mul_scalar(scale).unwrap()
}
/// Draw a uniform random CPU tensor in `[lo, hi)` using `rng`.
pub(crate) fn rand_u(shape: impl Into<Shape>, lo: f32, hi: f32, rng: &mut Rng) -> Tensor {
    Tensor::rand_uniform(shape, lo, hi, rng)
}
pub(crate) fn zeros_on(shape: impl Into<Shape>, dt: DType, dev: Device) -> Tensor {
    Tensor::zeros_with(shape, dt, dev).unwrap()
}
pub(crate) fn full_on(shape: impl Into<Shape>, val: f32, dt: DType, dev: Device) -> Tensor {
    Tensor::full_with(shape, val as f64, dt, dev).unwrap()
}
/// Create a 0-D scalar tensor of value `val` and dtype `dt` on `dev`.
pub(crate) fn scalar_on(val: f32, dev: Device, dt: DType) -> Tensor {
    to_dev(&Tensor::scalar(val), dev, dt)
}
pub(crate) fn to_dev(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let g = t.to_device(dev).unwrap();
    if g.dtype() == dt { g } else { g.to_dtype(dt).unwrap() }
}
pub(crate) fn gpu_vec(v: Vec<f32>, shape: impl Into<Shape>, dev: Device, dt: DType) -> Tensor {
    to_dev(&Tensor::from_vec(v, shape).unwrap(), dev, dt)
}
/// Detach `t` and mark it as an autograd leaf on its current device.
pub(crate) fn cpu_leaf(t: &Tensor) -> Tensor {
    t.detach().requires_grad_()
}
pub(crate) fn leaf(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    to_dev(t, dev, dt).detach().requires_grad_()
}
pub(crate) fn maybe_leaf(t: &Tensor, dev: Device, dt: DType, req: bool) -> Tensor {
    if req { leaf(t, dev, dt) } else { to_dev(t, dev, dt).detach() }
}
pub(crate) fn maybe_leaf_cpu(t: &Tensor, req: bool) -> Tensor {
    if req { t.detach().requires_grad_() } else { t.detach() }
}
pub(crate) fn leaf_vec(v: Vec<f32>, shape: impl Into<Shape>, dev: Device, dt: DType) -> Tensor {
    gpu_vec(v, shape, dev, dt).requires_grad_()
}
pub(crate) fn leaf_opt(t: Option<&Tensor>, dev: Device, dt: DType) -> Option<Tensor> {
    t.map(|x| leaf(x, dev, dt))
}
pub(crate) fn dev_randn(s: impl Into<Shape>, std: f32, dev: Device, dt: DType, rng: &mut Rng) -> Tensor {
    to_dev(&Tensor::randn(s, 0.0, std, rng), dev, dt)
}
pub(crate) fn dev_unif(
    s: impl Into<Shape>,
    lo: f32,
    hi: f32,
    dev: Device,
    dt: DType,
    rng: &mut Rng,
) -> Tensor {
    to_dev(&Tensor::rand_uniform(s, lo, hi, rng), dev, dt)
}
/// Upload `t` as a non-contiguous transposed F32 view on `dev` with the same logical shape as `t`.
pub(crate) fn nc_view_t(t: &Tensor, d0: usize, d1: usize, dev: Device) -> Tensor {
    to_dev(&t.transpose(d0, d1).unwrap().contiguous().unwrap(), dev, DType::F32).transpose(d0, d1).unwrap()
}
/// Upload `t` as a leaf transposed storage on `dev` and return `(backing_leaf, non_contiguous_view)`.
pub(crate) fn nc_leaf_t(t: &Tensor, d0: usize, d1: usize, dev: Device) -> (Tensor, Tensor) {
    let src = leaf(&t.transpose(d0, d1).unwrap().contiguous().unwrap(), dev, DType::F32);
    let view = src.transpose(d0, d1).unwrap();
    (src, view)
}
/// Prepend `pad` zero slices along `dim` on `dev` and return `(backing_leaf, offset_narrow_view)`.
pub(crate) fn nc_pad_leaf(t: &Tensor, dim: usize, pad: usize, dev: Device) -> (Tensor, Tensor) {
    let mut z_sh = t.dims().to_vec();
    z_sh[dim] = pad;
    let src = leaf(&Tensor::cat(&[&Tensor::zeros(z_sh), t], dim).unwrap(), dev, DType::F32);
    let view = src.narrow(dim, pad, t.dims()[dim]).unwrap();
    (src, view)
}
pub(crate) fn to_f32_t(t: &Tensor) -> Tensor {
    if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() }
}
pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    to_f32_t(t).to_vec::<f32>().unwrap()
}
pub(crate) fn f32_bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}
pub(crate) fn f16_bits(t: &Tensor) -> Vec<u16> {
    t.to_vec::<f16>().unwrap().into_iter().map(f16::to_bits).collect()
}
pub(crate) fn quant_f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}
pub(crate) fn rounded(t: &Tensor, dt: DType) -> Tensor {
    if dt == DType::F16 { quant_f16(&t.detach()) } else { t.detach() }
}
pub(crate) fn rounded_leaf(t: &Tensor, dt: DType) -> Tensor {
    rounded(t, dt).requires_grad_()
}
pub(crate) fn from_storage_t(s: Storage, dims: &[usize]) -> Tensor {
    Tensor::from_storage(s, Shape::new(dims)).unwrap()
}

pub(crate) fn copy_module_tensors(dst: &dyn Module, src: &dyn Module) {
    with_no_grad(|| {
        dst.named_tensors()
            .iter()
            .zip(src.named_tensors())
            .for_each(|(d, s)| d.tensor.copy_from(&s.tensor).unwrap())
    });
}

#[track_caller]
pub(crate) fn assert_slice_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut worst: Option<(usize, f32, f32, f64)> = None;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}[{i}]: got {a}, want {b}");
        let diff = (a as f64 - b as f64).abs();
        let lim = atol as f64 + rtol as f64 * (b as f64).abs();
        if (diff > lim || diff.is_nan()) && worst.is_none_or(|w| diff > w.3) {
            worst = Some((i, a, b, diff));
        }
    }
    if let Some((i, a, b, diff)) = worst {
        panic!("{label}[{i}]: got {a}, want {b}, diff {diff} (atol={atol}, rtol={rtol})");
    }
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    assert_slice_close(&f32s(got), &f32s(want), atol, rtol, label);
}

#[track_caller]
pub(crate) fn close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    assert_close(got, want, tol, tol, label);
}

#[track_caller]
pub(crate) fn assert_close_scaled(got: &Tensor, want: &Tensor, rel_max: f32, rtol: f32, label: &str) {
    let scale = f32s(want).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
    assert_close(got, want, rel_max * scale, rtol, label);
}

#[track_caller]
pub(crate) fn check_grad(got: &Grads, want: &Grads, x: &Tensor, r: &Tensor, atol: f32, rtol: f32, lbl: &str) {
    let g = got.get(x).unwrap_or_else(|| panic!("{lbl}: missing grad"));
    let w = want.get(r).unwrap_or_else(|| panic!("{lbl}: missing ref grad"));
    assert_close(g, w, atol, rtol, lbl);
}

#[track_caller]
pub(crate) fn check_grads(got: &Grads, want: &Grads, pairs: &[(&Tensor, &Tensor)], tol: f32, lbl: &str) {
    for (i, &(g, r)) in pairs.iter().enumerate() {
        check_grad(got, want, g, r, tol, tol, &format!("{lbl}[{i}]"));
    }
}

#[track_caller]
pub(crate) fn check_named_grads(
    got: &Grads,
    want: &Grads,
    pairs: &[(&str, &Tensor, &Tensor)],
    atol: f32,
    rtol: f32,
    prefix: &str,
) {
    for &(name, g, r) in pairs {
        check_grad(got, want, g, r, atol, rtol, &format!("{prefix} {name}"));
    }
}

#[track_caller]
pub(crate) fn assert_deterministic<T: PartialEq + std::fmt::Debug>(
    runs: usize,
    label: &str,
    mut f: impl FnMut() -> T,
) {
    let first = f();
    for rep in 1..runs {
        assert_eq!(f(), first, "{label} rep {rep}");
    }
}

#[track_caller]
pub(crate) fn check_unscaled_grads(
    got: &Grads,
    want: &Grads,
    loss_scale: f32,
    pairs: &[(&str, &Tensor, &Tensor)],
    tol: f32,
    prefix: &str,
) {
    let inv = 1.0 / loss_scale;
    for &(name, g, r) in pairs {
        let u = got.get(g).unwrap().to_dtype(DType::F32).unwrap().mul_scalar(inv).unwrap();
        close(&u, want.get(r).unwrap(), tol, &format!("{prefix} {name}"));
    }
}

#[track_caller]
pub(crate) fn assert_all_zero(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|&v| v == 0.0), "{label}: expected all zeros");
}
#[track_caller]
pub(crate) fn assert_all_finite(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|v| v.is_finite()), "{label}: expected all finite");
}

#[track_caller]
pub(crate) fn assert_nan_pattern_matches(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else if a != b {
            let diff = (a as f64 - b as f64).abs();
            let lim = atol as f64 + rtol as f64 * (b as f64).abs();
            assert!(
                a.is_finite() && b.is_finite() && diff <= lim,
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }
}

#[track_caller]
pub(crate) fn check_nan_grads(got: &Grads, want: &Grads, pairs: &[(&Tensor, &Tensor)], tol: f32, lbl: &str) {
    for (i, &(g, r)) in pairs.iter().enumerate() {
        assert_nan_pattern_matches(
            got.get(g).unwrap(),
            want.get(r).unwrap(),
            tol,
            tol,
            &format!("{lbl}[{i}]"),
        );
    }
}

pub(crate) fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<TracedOp>) {
    struct Guard<'a>(&'a GpuContext, bool);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if self.1 {
                let _ = self.0.trace_end();
            }
        }
    }
    ctx.trace_begin();
    let mut g = Guard(ctx, true);
    let r = f();
    g.1 = false;
    (r, ctx.trace_end())
}

pub(crate) fn op_names(ops: &[TracedOp]) -> Vec<&'static str> {
    ops.iter().map(|o| o.name).collect()
}
pub(crate) fn trace_groups<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<(&'static str, [u32; 3])>) {
    let (r, ops) = trace_ops(ctx, f);
    (r, ops.into_iter().map(|o| (o.name, o.groups)).collect())
}

#[track_caller]
pub(crate) fn assert_ops<R>(ctx: &GpuContext, want: &[&str], label: &str, f: impl FnOnce() -> R) -> R {
    let (r, ops) = trace_ops(ctx, f);
    assert_eq!(op_names(&ops), want, "{label}: unexpected dispatches");
    r
}

#[track_caller]
pub(crate) fn assert_bwd_coop_ops(ops: &[TracedOp], tag: &str) {
    assert!(
        ops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
            && ops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
        "{tag}: expected bwd_coop dispatches"
    );
}

#[track_caller]
pub(crate) fn assert_modified_in_place(saved: &Tensor, loss: &Tensor) {
    with_no_grad(|| saved.copy_from(&saved.add_scalar(1.0).unwrap()).unwrap());
    assert!(matches!(loss.backward(), Err(CoreError::ModifiedInPlace { .. })));
}

pub(crate) fn measure_vram_delta<T>(ctx: &GpuContext, f: impl FnOnce() -> T) -> u64 {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let keep = f();
    ctx.sync().unwrap();
    let delta = ctx.vram_stats().live_bytes.saturating_sub(base);
    drop(keep);
    ctx.sync().unwrap();
    delta
}

#[track_caller]
pub(crate) fn assert_vram_less<A, B>(
    ctx: &GpuContext,
    factor: u64,
    label: &str,
    fused: impl FnOnce() -> A,
    unfused: impl FnOnce() -> B,
) {
    let (unf, fus) = (measure_vram_delta(ctx, unfused), measure_vram_delta(ctx, fused));
    assert!(fus * factor < unf, "{label}: fused={fus}B vs unfused={unf}B (factor={factor})");
}

#[track_caller]
pub(crate) fn assert_registered(ctx: &GpuContext, tag: &str) {
    let u = ctx.kernels_without_registry();
    assert!(u.is_empty(), "{tag}: unregistered kernels: {u:?}");
}

#[track_caller]
pub(crate) fn assert_plan_replays(
    key: u64,
    ext: &[Tensor],
    mut make_in: impl FnMut() -> Tensor,
    run_op: impl Fn(&Tensor) -> Result<Tensor, CoreError>,
    label: &str,
) {
    let plans = ForwardPlans::new();
    let visit = |f: &mut dyn FnMut(&Tensor)| ext.iter().for_each(f);
    with_no_grad(|| {
        for step in 0..4 {
            let x = make_in();
            let direct = run_op(&x).unwrap();
            let planned = plans.run(&[key], &x, &visit, |i| Ok::<_, CoreError>(vec![run_op(i)?])).unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "{label} step {step}");
        }
    });
    assert!(plans.replays() >= 2 && plans.refusal().is_none(), "{label}: {:?}", plans.refusal());
}

#[track_caller]
pub(crate) fn check_replay_eq<T: PartialEq + std::fmt::Debug>(
    ctx: &GpuContext,
    dispatches: u64,
    want: &T,
    unpack: impl Fn(&[Tensor]) -> T,
    run: impl Fn(&ForwardPlans) -> Result<Vec<Tensor>, CoreError>,
) {
    let plans = ForwardPlans::with_enabled(true);
    let exec = || with_no_grad(|| run(&plans).unwrap());
    let (_warm, rec) = (exec(), exec());
    assert!(plans.refusal().is_none(), "plan refusal: {:?}", plans.refusal());
    assert_eq!(&unpack(&rec), want, "capture mismatch");
    ctx.sync().unwrap();
    let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
    let rep = exec();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, dispatches));
    assert_eq!(&unpack(&rep), want, "replay mismatch");
}

#[track_caller]
pub(crate) fn check_replay(
    ctx: &GpuContext,
    dispatches: u64,
    eager: &[&Tensor],
    run: impl Fn(&ForwardPlans) -> Result<Vec<Tensor>, CoreError>,
) {
    let want: Vec<Vec<u32>> = eager.iter().map(|t| f32_bits(t)).collect();
    check_replay_eq(ctx, dispatches, &want, |ts| ts.iter().map(f32_bits).collect(), run);
}

#[track_caller]
pub(crate) fn gpu_finite_diff_sampled(
    inputs: &[Tensor],
    eval_weighted: impl Fn(&[Tensor]) -> Tensor,
    max_samples: Option<usize>,
    tol: f32,
    label: &str,
) {
    let leaves: Vec<_> = inputs.iter().map(cpu_leaf).collect();
    let grads = eval_weighted(&leaves).sum_all().unwrap().backward().unwrap();
    let (eps, dev, mut pick) = (1e-3f32, inputs[0].device(), Rng::seed(9099));
    for (idx, leaf) in leaves.iter().enumerate() {
        let (ana, base, shape) = (f32s(grads.get(leaf).unwrap()), f32s(&leaf.detach()), leaf.dims().to_vec());
        let n = base.len();
        for k in 0..max_samples.map_or(n, |m| n.min(m)) {
            let j = if max_samples.is_some_and(|m| n > m) { (pick.next_u64() as usize) % n } else { k };
            let h = if max_samples.is_some() { eps * base[j].abs().max(1.0) } else { eps };
            let eval_at = |val: f32| -> f64 {
                let mut buf = base.clone();
                buf[j] = val;
                let mut args: Vec<_> = inputs.iter().map(Tensor::detach).collect();
                args[idx] = gpu_vec(buf, shape.as_slice(), dev, DType::F32);
                with_no_grad(|| f32s(&eval_weighted(&args)).iter().map(|&v| v as f64).sum())
            };
            let (vp, vm) = (base[j] + h, base[j] - h);
            let num = (eval_at(vp) - eval_at(vm)) / (f64::from(vp) - f64::from(vm));
            let lim = if max_samples.is_some() { tol as f64 * (1.0 + num.abs()) } else { tol as f64 };
            assert!(
                ana[j].is_finite() && num.is_finite() && (ana[j] as f64 - num).abs() <= lim,
                "{label} in{idx}[{j}]: {} vs {num}",
                ana[j]
            );
        }
    }
}

#[track_caller]
pub(crate) fn gpu_finite_diff_check(
    inputs: &[Tensor],
    eval_weighted: impl Fn(&[Tensor]) -> Tensor,
    tol: f32,
    label: &str,
) {
    gpu_finite_diff_sampled(inputs, eval_weighted, None, tol, label);
}
