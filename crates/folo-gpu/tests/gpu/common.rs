//! Shared harness, device management, parity assertions, tracing, and replay helpers for `tests/gpu/`.

use std::cmp::Ordering;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockWriteGuard, TryLockError};

use folo_core::Storage;
use folo_core::backend::{Backend, Conv2dParams, FlashAttnParams};
use folo_core::rng::Rng;
use folo_core::{
    ClassSites, DType, Device, Error as CoreError, Grads, Shape, Tensor, with_autocast, with_no_grad,
};
use folo_gpu::kernels::coop;
use folo_gpu::{ForwardPlans, GpuContext, GpuOptions, TracedOp, poison_uninit};
use folo_nn::Module;
use half::f16;

/// Shared read lock for ordinary tests; `poison_uninit(true)` acquires a write lock via `PoisonGuard`.
///
/// Lock order: `TEST_LOCK` (read or write) first, then the device mutex of [`shared_gpu_locked`] or
/// [`private_coop_ctx`]. The reverse order deadlocks against every test that follows this one.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());
static SHARED_GPU_LOCK: Mutex<()> = Mutex::new(());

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

// Both registries retain the last context at each ordinal. Reuse slots, never contexts, so
// registry size follows peak concurrent demand even for nested TC / non-TC / no-F16 fixtures.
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
fn private_slots_reuse_only_released_ordinals() {
    // Keep other tests from taking the just-released slot between assertions.
    let _exclusive = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let first = PrivateSlot::acquire();
    let second = std::thread::spawn(PrivateSlot::acquire).join().unwrap();
    let dev = first.device();
    assert_ne!(dev, second.device());
    let unwound = std::panic::catch_unwind(move || {
        let _held = first;
        std::panic::resume_unwind(Box::new(()));
    });
    assert!(unwound.is_err());
    let replacement = PrivateSlot::acquire();
    assert_eq!(replacement.device(), dev);
    let other = second.device();
    drop(second);
    assert_eq!(PrivateSlot::acquire().device(), other);
}

#[test]
fn stale_context_cache_releases_replaced_queue_before_thread_exit() {
    // Exclude concurrent ForwardPlans cleanup, which temporarily clones all registered contexts.
    let _exclusive = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    let marker = ctx.cached_static_value(0, &[], 1, || Ok::<_, ()>(())).unwrap();
    let old = std::sync::Arc::downgrade(&marker);
    drop(marker);
    std::thread::spawn(move || {
        // Even a miss used to pin every queue. Initialize the cache before wgpu's
        // debug lock tracker, which would then be destroyed first on thread exit.
        assert!(folo_gpu::context_for(Device::Gpu(usize::MAX)).is_none());
        assert!(folo_gpu::context_for(dev).unwrap().same_device(&ctx));
        ctx.sync().unwrap();
        drop(ctx);
        let (next, _fresh) = private_dev().unwrap();
        assert_eq!(next, dev);
        // Do not refresh the stale snapshot before the thread exits.
        assert!(old.upgrade().is_none());
    })
    .join()
    .unwrap();
}

#[test]
fn reused_ordinal_refreshes_backend_and_context() {
    let _exclusive = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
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

pub(crate) fn float_dtypes(has_f16: bool) -> &'static [DType] {
    if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] }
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
            if !is_usable_adapter(&base) {
                return None;
            }
            if !GpuOptions::from_env().enable_f16 {
                eprintln!("skipping tensor-core conv test (FOLO_GPU_NO_F16 set)");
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

pub(crate) struct ConvInput {
    pub raw: Tensor,
    pub slice: Option<(usize, usize)>,
}
impl ConvInput {
    pub(crate) fn dense(raw: Tensor) -> Self {
        Self { raw, slice: None }
    }
    pub(crate) fn channels(raw: Tensor, strided: bool, offset: usize, count: usize) -> Self {
        Self { raw, slice: strided.then_some((offset, count)) }
    }
    pub(crate) fn view(&self, t: &Tensor) -> Tensor {
        self.slice.map_or_else(|| t.clone(), |(off, cnt)| t.narrow(1, off, cnt).unwrap())
    }
}

pub(crate) struct ConvFixture {
    pub inputs: Vec<ConvInput>,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub upstream: Tensor,
}
pub(crate) struct ConvPass {
    pub xs: Vec<Tensor>,
    pub w: Tensor,
    pub b: Option<Tensor>,
    pub go: Tensor,
}
impl ConvPass {
    pub(crate) fn refs(&self) -> Vec<&Tensor> {
        self.xs.iter().collect()
    }
}
impl ConvFixture {
    pub(crate) fn reference(&self, dt: DType) -> ConvPass {
        ConvPass {
            xs: self.inputs.iter().map(|x| rounded_leaf(&x.view(&x.raw), dt)).collect(),
            w: rounded_leaf(&self.weight, dt),
            b: self.bias.as_ref().map(|b| rounded_leaf(b, dt)),
            go: rounded(&self.upstream, dt),
        }
    }
    pub(crate) fn upload(&self, dev: Device, dt: DType, fallback: bool) -> ConvPass {
        let up = |x: &ConvInput| {
            if fallback {
                leaf(&x.view(&x.raw), dev, dt)
            } else if x.slice.is_some() {
                x.view(&to_dev(&x.raw, dev, dt)).requires_grad_()
            } else {
                leaf(&x.raw, dev, dt)
            }
        };
        ConvPass {
            xs: self.inputs.iter().map(up).collect(),
            w: leaf(&self.weight, dev, dt),
            b: leaf_opt(self.bias.as_ref(), dev, dt),
            go: to_dev(&self.upstream, dev, dt),
        }
    }
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_conv_nof16(
    case: &ConvFixture,
    dev_nof16: Device,
    yr: &Tensor,
    gr: &Grads,
    r: &ConvPass,
    fused: impl Fn(&ConvPass) -> Tensor,
    check_extra: impl Fn(&ConvPass, &Grads),
    tag: &str,
) {
    let v = case.upload(dev_nof16, DType::F32, true);
    let y = with_autocast(true, || fused(&v));
    assert_eq!(y.dtype(), DType::F32);
    let gg = y.backward_with(&v.go).unwrap();
    close(&y, yr, 5e-4, &format!("{tag} fwd"));
    check_grad(&gg, gr, &v.xs[0], &r.xs[0], 1e-3, 1e-3, &format!("{tag} dx"));
    check_extra(&v, &gg);
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_conv_amp_scaler(
    tc: &TcDevs,
    xs_c: &[Tensor],
    w_c: &Tensor,
    b_c: &Tensor,
    go_c: &Tensor,
    ref_fn: impl Fn(&[&Tensor], &Tensor, &Tensor) -> Tensor,
    gpu_fn: impl Fn(&[&Tensor], &Tensor, &Tensor) -> Tensor,
    tag: &str,
) {
    let xrs: Vec<_> = xs_c.iter().map(|t| rounded_leaf(t, DType::F16)).collect();
    let xrp: Vec<_> = xrs.iter().collect();
    let (wr, br) = (rounded_leaf(w_c, DType::F16), rounded_leaf(b_c, DType::F16));
    let gr_ref = ref_fn(&xrp, &wr, &br).backward_with(&quant_f16(go_c)).unwrap();
    let xgs: Vec<_> = xs_c.iter().map(|t| leaf(t, tc.dev_tc, DType::F32)).collect();
    let xgp: Vec<_> = xgs.iter().collect();
    let (wg, bg, scale) = (leaf(w_c, tc.dev_tc, DType::F32), leaf(b_c, tc.dev_tc, DType::F32), 65536.0f32);
    let y_amp = with_autocast(true, || gpu_fn(&xgp, &wg, &bg));
    assert_eq!(y_amp.dtype(), DType::F16);
    let g_amp =
        y_amp.backward_with(&to_dev(&go_c.mul_scalar(scale).unwrap(), tc.dev_tc, DType::F16)).unwrap();
    assert_eq!((g_amp.get(&wg).unwrap().dtype(), g_amp.get(&bg).unwrap().dtype()), (DType::F32, DType::F32));
    let mut pairs: Vec<(&str, &Tensor, &Tensor)> = xgs.iter().zip(&xrs).map(|(g, r)| ("dx", g, r)).collect();
    pairs.extend([("dw", &wg, &wr), ("db", &bg, &br)]);
    check_unscaled_grads(&g_amp, &gr_ref, scale, &pairs, 4e-2, tag);
}

#[track_caller]
pub(crate) fn check_conv_nan(
    tc: &TcDevs,
    xs_c: &[Tensor],
    w_c: &Tensor,
    ref_fn: impl Fn(&[Tensor], &Tensor) -> Tensor,
    gpu_fn: impl Fn(&[Tensor], &Tensor) -> Tensor,
    tag: &str,
) {
    let y_ref = ref_fn(xs_c, w_c);
    for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 4e-2) {
        let xs_g: Vec<_> = xs_c.iter().map(|t| to_dev(t, dev, dt)).collect();
        let yg = gpu_fn(&xs_g, &to_dev(w_c, dev, dt));
        assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("{tag} {name}"));
    }
}

pub(crate) fn conv_params(stride: usize, pad: usize, dilation: usize, groups: usize) -> Conv2dParams {
    Conv2dParams { stride: [stride, stride], padding: [pad, pad], dilation: [dilation, dilation], groups }
}
pub(crate) fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}
pub(crate) fn zeros_on(shape: impl Into<Shape>, dt: DType, dev: Device) -> Tensor {
    Tensor::zeros_with(shape, dt, dev).unwrap()
}
pub(crate) fn full_on(shape: impl Into<Shape>, val: f32, dt: DType, dev: Device) -> Tensor {
    Tensor::full_with(shape, val as f64, dt, dev).unwrap()
}
pub(crate) fn to_dev(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let g = t.to_device(dev).unwrap();
    if g.dtype() == dt { g } else { g.to_dtype(dt).unwrap() }
}
pub(crate) fn gpu_vec(v: Vec<f32>, shape: impl Into<Shape>, dev: Device, dt: DType) -> Tensor {
    to_dev(&Tensor::from_vec(v, shape).unwrap(), dev, dt)
}
pub(crate) fn leaf(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    to_dev(t, dev, dt).detach().requires_grad_()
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
pub(crate) fn check_conv(
    v: &ConvPass,
    r: &ConvPass,
    y: &Tensor,
    yr: &Tensor,
    gg: &Grads,
    gr: &Grads,
    tag: &str,
) {
    let half = y.dtype() == DType::F16;
    close(y, yr, if half { 3e-2 } else { 5e-4 }, &format!("{tag} fwd"));
    let (atol, rtol) = if half { (6e-2, 5e-2) } else { (2e-3, 2e-3) };
    check_grad(gg, gr, &v.w, &r.w, atol, rtol, &format!("{tag} dw"));
    if !half && let (Some(b), Some(br)) = (&v.b, &r.b) {
        check_grad(gg, gr, b, br, 1e-3, 1e-3, &format!("{tag} db"));
    }
}

#[track_caller]
pub(crate) fn check_dx(gg: &Grads, gr: &Grads, x: &Tensor, xr: &Tensor, label: &str) {
    let (atol, rtol) = if x.dtype() == DType::F16 { (5e-2, 4e-2) } else { (1e-3, 1e-3) };
    check_grad(gg, gr, x, xr, atol, rtol, label);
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
    let leaves: Vec<_> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let grads = eval_weighted(&leaves).sum_all().unwrap().backward().unwrap();
    let (eps, dev, mut pick) = (1e-3f32, inputs[0].device(), Rng::seed(9099));
    for (idx, leaf) in leaves.iter().enumerate() {
        let (ana, base, shape) = (f32s(grads.get(leaf).unwrap()), f32s(&leaf.detach()), leaf.dims().to_vec());
        let n = base.len();
        let count = max_samples.map_or(n, |m| n.min(m));
        for k in 0..count {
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

pub(crate) fn loss_settings(reg_max: usize, topk: usize, eps_free: bool) -> folo_gpu::detect::LossSettings {
    use folo_gpu::detect::{BoxLossKind, ClsLossKind, LossSettings, TalSettings};
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk,
            topk2: None,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free,
            nwd_weight: 0.0,
            stal_min_px: 0.0,
        },
        mal_gamma: 0.0,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: 0.0,
        dfl_crps_weight: 0.0,
    }
}

pub(crate) fn sigmoid_cpu(x: f32) -> f32 {
    match x {
        v if v.is_nan() => v,
        v if v <= -88.722_84 => 0.0,
        v if v >= 0.0 => 1.0 / (1.0 + (-v).exp()),
        v => v.exp() / (1.0 + v.exp()),
    }
}

pub(crate) fn fuse_cls_iou_cpu(p_cls: f32, p_iou: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        return p_cls;
    }
    if alpha == 1.0 {
        return p_iou;
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    if alpha == 0.5 { (s * p_iou).sqrt() } else { s.powf(1.0 - alpha) * p_iou.powf(alpha) }
}

/// CPU reference for DFL side `(mean, second_moment, entropy)` on one side's `rm` logits.
pub(crate) fn cpu_dfl_side(logits: &[f32]) -> (f32, f32, f32) {
    let m = logits.iter().copied().fold(logits[0], f32::max);
    if logits.iter().any(|v| v.is_nan()) || !m.is_finite() {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    let (mut z, mut e, mut e2, mut su) = (0.0f64, 0.0, 0.0, 0.0);
    for (k, &v) in logits.iter().enumerate() {
        let (u, kf) = ((v - m) as f64, k as f64);
        let p = u.exp();
        (z, e, e2, su) = (z + p, e + p * kf, e2 + p * kf * kf, su + if p > 0.0 { p * u } else { 0.0 });
    }
    ((e / z) as f32, (e2 / z) as f32, (z.ln() - su / z).max(0.0) as f32)
}

pub(crate) fn make_anchors(levels: &[(usize, usize, f32)]) -> (Tensor, Vec<f32>, usize) {
    let a: usize = levels.iter().map(|&(h, w, _)| h * w).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in levels {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    (Tensor::from_vec(anc.clone(), [3, a]).unwrap(), anc, a)
}

pub(crate) fn make_grid_anchors(size: usize, strides: &[usize]) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (mut pts, mut strs) = (Vec::new(), Vec::new());
    for &st in strides {
        let g = size / st;
        for (y, x) in (0..g).flat_map(|y| (0..g).map(move |x| (y, x))) {
            pts.push([x as f32 + 0.5, y as f32 + 0.5]);
            strs.push(st as f32);
        }
    }
    (pts, strs)
}

pub(crate) fn expected_detect_winners(
    cls_ref: &[f32],
    iou_ref: Option<&[f32]>,
    (img, a, nc): (usize, usize, usize),
    (conf, alpha): (f32, f32),
) -> Vec<(u32, u32, f32)> {
    let use_iou = iou_ref.is_some() && alpha > 0.0;
    let mut out = Vec::new();
    for an in 0..a {
        let p_iou = if use_iou { sigmoid_cpu(iou_ref.unwrap()[img * a + an]) } else { 1.0 };
        let (mut bc, mut bs) = (0u32, f32::NEG_INFINITY);
        for c in 0..nc {
            let p = sigmoid_cpu(cls_ref[(img * nc + c) * a + an]);
            let sc = if use_iou { fuse_cls_iou_cpu(p, p_iou, alpha) } else { p };
            if c == 0 || sc > bs {
                (bc, bs) = (c as u32, sc);
            }
        }
        if bs.partial_cmp(&conf) == Some(Ordering::Greater) {
            out.push((an as u32, bc, bs));
        }
    }
    out
}

pub(crate) type SitePartOwned = (Tensor, Tensor, Tensor, usize, f32, usize);
pub(crate) type SitePartRef<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, usize, f32, usize);

pub(crate) fn site_parts(v: &[SitePartOwned]) -> Vec<SitePartRef<'_>> {
    v.iter().map(|(r, s, c, w, st, beg)| (r, s, c, *w, *st, *beg)).collect()
}

pub(crate) fn gather_site_levels(
    (cls_4d, box_3d, iou_3d): (&[Tensor], &[Tensor], Option<&[Tensor]>),
    levels: &[(usize, usize, f32)],
    (b, rm, conf, dev, dt): (usize, usize, f32, Device, DType),
) -> (Vec<SitePartOwned>, Vec<Tensor>) {
    let (mut parts, mut iou_sites, mut start) = (Vec::new(), Vec::new(), 0usize);
    for (l, &(h, w, stride)) in levels.iter().enumerate() {
        let cap = h * w;
        let (sites, recs, _) = cls_4d[l].detect_class_sites(&ClassSites { conf, cap }).unwrap().unwrap();
        let (sv, bx_f, io_f) =
            (sites.to_vec::<u32>().unwrap(), f32s(&box_3d[l]), iou_3d.map(|v| f32s(&v[l])));
        let (mut raw_s, mut iou_s) = (vec![0.0f32; b * 4 * rm * cap], vec![0.0f32; b * cap]);
        for img in 0..b {
            let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
            for s in 0..(row[0] as usize).min(cap) {
                let j = row[1 + s] as usize;
                (0..4 * rm)
                    .for_each(|r| raw_s[(img * 4 * rm + r) * cap + s] = bx_f[(img * 4 * rm + r) * cap + j]);
                if let Some(ref io) = io_f {
                    iou_s[img * cap + s] = io[img * cap + j];
                }
            }
        }
        parts.push((gpu_vec(raw_s, [b, 4 * rm, cap], dev, dt), sites, recs, w, stride, start));
        if io_f.is_some() {
            iou_sites.push(gpu_vec(iou_s, [b, 1, cap], dev, dt));
        }
        start += cap;
    }
    (parts, iou_sites)
}

pub(crate) fn peaked_qkv_vecs(
    nq: usize,
    nkv: usize,
    hd: usize,
    go_val: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut q, mut go, mut k, mut v) =
        (vec![0.0f32; nq * hd], vec![0.0f32; nq * hd], vec![0.0f32; nkv * hd], vec![0.0f32; nkv * hd]);
    (0..nq).for_each(|i| (q[i * hd], go[i * hd]) = (1.0, go_val));
    (1..nkv).for_each(|j| (k[j * hd], v[j * hd]) = (-20.0, 1000.0));
    (q, k, v, go)
}

pub(crate) fn flash_params(
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
    save_lse: bool,
) -> FlashAttnParams {
    FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse }
}

pub(crate) fn call_flash_fwd(
    be: &dyn Backend,
    [q, k, v]: [&Tensor; 3],
    fp: &FlashAttnParams,
) -> folo_core::Result<(Storage, Option<Storage>)> {
    q.with_view(|qv| k.with_view(|kv| v.with_view(|vv| be.flash_attn(qv, kv, vv, fp))))
}

pub(crate) fn call_flash_bwd(
    be: &dyn Backend,
    [q, k, v, o, go, lse]: [&Tensor; 6],
    fp: &FlashAttnParams,
    need: [bool; 3],
) -> folo_core::Result<[Option<Storage>; 3]> {
    q.with_view(|qv| {
        k.with_view(|kv| {
            v.with_view(|vv| {
                o.with_view(|ov| {
                    go.with_view(|gv| {
                        lse.with_view(|lv| be.flash_attn_backward(qv, kv, vv, ov, gv, lv, fp, need))
                    })
                })
            })
        })
    })
}
