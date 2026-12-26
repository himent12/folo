//! Unified GPU integration test suite (one compiled binary for fast linking and zero harness duplication).

mod amp_and_rope2d;
mod amp_shadow_and_oom;
mod conv_add;
mod conv_cat_train;
mod conv_up2x;
mod coop_small_n;
mod det_box_spec;
mod detect_aux;
mod detect_iou;
mod distill_feat;
mod fdr_train;
mod flash_attn;
mod flash_attn_edges;
mod fused_world_ops;
mod group_norm_split;
mod inline_dfl_sppf_upcat;
mod peak_suppress;
mod pool_plan_vram;
mod qkv_rope;
mod ws_repconv;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockWriteGuard};

use folo_core::Storage;
use folo_core::backend::{Backend, Conv2dParams, FlashAttnParams};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Grads, Shape, Tensor, with_no_grad};
use folo_gpu::kernels::coop;
use folo_gpu::{ForwardPlans, GpuContext, GpuOptions, TracedOp, poison_uninit};
use folo_nn::Module;
use half::f16;

/// Shared read lock for ordinary tests; `poison_uninit(true)` sections acquire a write lock via
/// [`PoisonGuard::enable`] so injected poison fills never race concurrent trace / plan assertions.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());
static SHARED_GPU_LOCK: Mutex<()> = Mutex::new(());
static NEXT_GPU_ORD: AtomicUsize = AtomicUsize::new(10);

pub(crate) struct PoisonGuard {
    _write: RwLockWriteGuard<'static, ()>,
}

impl PoisonGuard {
    pub(crate) fn enable() -> Self {
        let write = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        poison_uninit(true);
        Self { _write: write }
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

fn gpu_dev() -> Option<(Device, GpuContext)> {
    let ctx = GpuContext::shared().map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}")).ok()?;
    if !is_usable_adapter(&ctx) {
        return None;
    }
    let dev = folo_gpu::init().ok()?;
    Some((dev, ctx))
}

pub(crate) fn shared_gpu_locked() -> Option<(MutexGuard<'static, ()>, GpuContext, Device)> {
    let (dev, ctx) = gpu_dev()?;
    let guard = SHARED_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    Some((guard, ctx, dev))
}

pub(crate) fn private_dev_opts(opts: GpuOptions) -> Option<(Device, GpuContext)> {
    let ctx = GpuContext::with_options(&opts)
        .map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}"))
        .ok()?;
    if !is_usable_adapter(&ctx) {
        return None;
    }
    let dev = Device::Gpu(NEXT_GPU_ORD.fetch_add(1, Ordering::Relaxed));
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

pub(crate) fn private_dev() -> Option<(Device, GpuContext)> {
    private_dev_opts(GpuOptions::from_env())
}

fn private_dev_with_buffers(min: u32) -> Option<(Device, GpuContext)> {
    private_dev().filter(|(_, ctx)| ctx.caps().max_storage_buffers >= min)
}

fn float_dtypes(has_f16: bool) -> &'static [DType] {
    if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

pub(crate) fn private_no_f16_dev() -> Option<(Device, GpuContext)> {
    private_dev_opts(GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() })
}

pub(crate) struct TcDevs {
    pub dev_tc: Device,
    pub ctx_tc: GpuContext,
    pub dev_notc: Device,
    pub ctx_notc: GpuContext,
}

type GpuMode<'a> = (&'static str, Device, &'a GpuContext, bool);

impl TcDevs {
    /// Group by precision so both F16 paths use one rounded F32 reference.
    fn conv_modes(&self) -> Vec<(DType, Vec<GpuMode<'_>>)> {
        let mut modes = vec![(DType::F32, vec![("F32", self.dev_tc, &self.ctx_tc, false)])];
        if self.has_f16() {
            modes.push((DType::F16, self.f16_modes()));
        }
        modes
    }

    pub(crate) fn new() -> Option<Self> {
        let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
        let (dev_tc, ctx_tc) = private_dev_opts(tc_opts)?;
        let (dev_notc, ctx_notc) = private_dev()?;
        ctx_notc.set_tensor_cores(false);
        check_tc_enabled(&ctx_tc);
        Some(Self { dev_tc, ctx_tc, dev_notc, ctx_notc })
    }

    pub(crate) fn has_f16(&self) -> bool {
        self.ctx_tc.caps().shader_f16
    }

    pub(crate) fn has_tc(&self) -> bool {
        self.ctx_tc.tensor_cores()
    }

    /// `(label, dev, ctx, is_tc)` modes for F16 testing: always non-TC, plus TC when supported.
    pub(crate) fn f16_modes(&self) -> Vec<GpuMode<'_>> {
        let mut m = vec![("F16 non-TC", self.dev_notc, &self.ctx_notc, false)];
        if self.has_tc() {
            m.push(("F16 TC", self.dev_tc, &self.ctx_tc, true));
        }
        m
    }

    /// `(label, dev, dt, is_tc, tol)` targets covering F32, F16 non-TC, and F16 TC.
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
}

pub(crate) fn check_tc_enabled(ctx: &GpuContext) {
    if coop::adapter_unavailable_reason(ctx.adapter()).is_none() && ctx.caps().shader_f16 {
        assert!(
            ctx.tensor_cores(),
            "adapter supports tensor cores but context disabled them: {}",
            ctx.tensor_cores_status()
        );
    }
}

pub(crate) fn private_coop_ctx() -> Option<(GpuContext, MutexGuard<'static, ()>)> {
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
            let opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
            let ctx = GpuContext::with_options(&opts).expect("private coop context on qualifying adapter");
            assert!(
                ctx.caps().coop_f16 && ctx.tensor_cores(),
                "{}: {}",
                base.summary().name,
                ctx.tensor_cores_status()
            );
            Some(ctx)
        })
        .clone()?;
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(ctx.set_tensor_cores(true), "expected tensor cores to enable: {}", ctx.tensor_cores_status());
    Some((ctx, guard))
}

/// A native run uploads the full input before slicing. The fallback uploads the CPU view.
struct ConvInput {
    raw: Tensor,
    slice: Option<(usize, usize)>,
}

impl ConvInput {
    fn dense(raw: Tensor) -> Self {
        Self { raw, slice: None }
    }

    fn channels(raw: Tensor, strided: bool, offset: usize, count: usize) -> Self {
        Self { raw, slice: strided.then_some((offset, count)) }
    }

    fn view(&self, t: &Tensor) -> Tensor {
        match self.slice {
            Some((offset, count)) => t.narrow(1, offset, count).unwrap(),
            None => t.clone(),
        }
    }
}

/// Seeded CPU tensors shared across native, tensor-core and no-shader-f16 runs.
struct ConvFixture {
    inputs: Vec<ConvInput>,
    weight: Tensor,
    bias: Option<Tensor>,
    upstream: Tensor,
}

/// Differentiable inputs and matching upstream gradient for one device and precision.
struct ConvPass {
    xs: Vec<Tensor>,
    w: Tensor,
    b: Option<Tensor>,
    go: Tensor,
}

impl ConvPass {
    fn refs(&self) -> Vec<&Tensor> {
        self.xs.iter().collect()
    }
}

impl ConvFixture {
    fn reference(&self, dt: DType) -> ConvPass {
        let round = |t: &Tensor| rounded(t, dt);
        let var = |t: &Tensor| round(t).detach().requires_grad_();
        ConvPass {
            xs: self.inputs.iter().map(|x| var(&x.view(&x.raw))).collect(),
            w: var(&self.weight),
            b: self.bias.as_ref().map(var),
            go: round(&self.upstream),
        }
    }

    fn upload(&self, dev: Device, dt: DType, fallback: bool) -> ConvPass {
        let xs = self
            .inputs
            .iter()
            .map(|x| {
                if fallback {
                    leaf(&x.view(&x.raw), dev, dt)
                } else if x.slice.is_some() {
                    x.view(&to_dev(&x.raw, dev, dt)).requires_grad_()
                } else {
                    leaf(&x.raw, dev, dt)
                }
            })
            .collect();
        ConvPass {
            xs,
            w: leaf(&self.weight, dev, dt),
            b: leaf_opt(self.bias.as_ref(), dev, dt),
            go: to_dev(&self.upstream, dev, dt),
        }
    }
}

#[track_caller]
fn check_grad(got: &Grads, want: &Grads, x: &Tensor, reference: &Tensor, atol: f32, rtol: f32, label: &str) {
    let actual = got.get(x).unwrap_or_else(|| panic!("{label}: missing gradient"));
    let expected = want.get(reference).unwrap_or_else(|| panic!("{label}: missing reference gradient"));
    assert_close(actual, expected, atol, rtol, label);
}

#[track_caller]
fn check_conv(v: &ConvPass, r: &ConvPass, y: &Tensor, yr: &Tensor, gg: &Grads, gr: &Grads, tag: &str) {
    let half = y.dtype() == DType::F16;
    let fwd = if half { 3e-2 } else { 5e-4 };
    assert_close(y, yr, fwd, fwd, &format!("{tag} fwd"));
    let (atol, rtol) = if half { (6e-2, 5e-2) } else { (2e-3, 2e-3) };
    check_grad(gg, gr, &v.w, &r.w, atol, rtol, &format!("{tag} dw"));
    if !half && let (Some(b), Some(br)) = (&v.b, &r.b) {
        check_grad(gg, gr, b, br, 1e-3, 1e-3, &format!("{tag} db"));
    }
}

#[track_caller]
fn check_dx(gg: &Grads, gr: &Grads, x: &Tensor, xr: &Tensor, label: &str) {
    let (atol, rtol) = if x.dtype() == DType::F16 { (5e-2, 4e-2) } else { (1e-3, 1e-3) };
    check_grad(gg, gr, x, xr, atol, rtol, label);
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

pub(crate) fn to_dev(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let g = t.to_device(dev).unwrap();
    if g.dtype() == dt { g } else { g.to_dtype(dt).unwrap() }
}

pub(crate) fn leaf(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    to_dev(t, dev, dt).detach().requires_grad_()
}

pub(crate) fn leaf_opt(t: Option<&Tensor>, dev: Device, dt: DType) -> Option<Tensor> {
    t.map(|x| leaf(x, dev, dt))
}

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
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

/// CPU reference value for a GPU input of this precision, with arithmetic kept in F32.
fn rounded(t: &Tensor, dt: DType) -> Tensor {
    if dt == DType::F16 { quant_f16(t) } else { t.clone() }
}

pub(crate) fn copy_module_tensors(dst: &dyn Module, src: &dyn Module) {
    with_no_grad(|| {
        for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    });
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    let mut worst = (0usize, 0.0f32, 0.0f32, 0.0f32);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        let diff = (a - b).abs();
        if (!(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs())
            && (!a.is_finite() || !b.is_finite() || diff > worst.3)
        {
            worst = (i, a, b, diff);
        }
    }
    if !g.is_empty() && (worst.3 > 0.0 || !g[worst.0].is_finite() || !w[worst.0].is_finite()) {
        let (i, a, b, diff) = worst;
        if !(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs() {
            panic!("{label}[{i}]: got {a}, want {b}, diff {diff} (atol={atol}, rtol={rtol})");
        }
    }
}

#[track_caller]
pub(crate) fn assert_nan_pattern_matches(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else if a == b {
            continue;
        } else {
            assert!(
                a.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }
}

struct TraceGuard<'a> {
    ctx: &'a GpuContext,
    active: bool,
}

impl<'a> TraceGuard<'a> {
    fn begin(ctx: &'a GpuContext) -> Self {
        ctx.trace_begin();
        Self { ctx, active: true }
    }
    fn end(mut self) -> Vec<TracedOp> {
        self.active = false;
        self.ctx.trace_end()
    }
}

impl Drop for TraceGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.ctx.trace_end();
        }
    }
}

pub(crate) fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<TracedOp>) {
    let g = TraceGuard::begin(ctx);
    let r = f();
    (r, g.end())
}

#[track_caller]
pub(crate) fn assert_registered(ctx: &GpuContext, tag: &str) {
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "{tag}: unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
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
    let list_ext = |f: &mut dyn FnMut(&Tensor)| ext.iter().for_each(f);
    with_no_grad(|| {
        for step in 0..4 {
            let x = make_in();
            let direct = run_op(&x).unwrap();
            let planned =
                plans.run(&[key], &x, &list_ext, |inp| Ok::<_, CoreError>(vec![run_op(inp)?])).unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "{label} step {step} bit-exact");
        }
    });
    assert!(
        plans.replays() >= 2 && plans.refusal().is_none(),
        "{label}: expected replays >= 2 (replays={}, refusal={:?})",
        plans.replays(),
        plans.refusal()
    );
}

/// Compare the capture and first replay to eager outputs, counting only the replay's dispatches.
#[track_caller]
fn check_replay(
    ctx: &GpuContext,
    dispatches: u64,
    eager: &[&Tensor],
    run: impl Fn(&ForwardPlans) -> Result<Vec<Tensor>, CoreError>,
) {
    let plans = ForwardPlans::with_enabled(true);
    let execute = || with_no_grad(|| run(&plans).unwrap());
    let (_warmup, recorded) = (execute(), execute());
    assert!(plans.refusal().is_none(), "plan refusal: {:?}", plans.refusal());
    ctx.sync().unwrap();
    let (rep, before) = (plans.replays(), ctx.work_stats().dispatches);
    let replay = execute();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - before), (rep + 1, dispatches));
    for (i, want) in eager.iter().enumerate() {
        assert_eq!(f32_bits(&recorded[i]), f32_bits(want), "capture output {i}");
        assert_eq!(f32_bits(&replay[i]), f32_bits(&recorded[i]), "replay output {i}");
    }
}

/// Finite-difference gradient check on GPU (`F32`, central differences `eps = 1e-3`, `f64` sum).
#[track_caller]
pub(crate) fn gpu_finite_diff_check(
    inputs: &[Tensor],
    eval_weighted: impl Fn(&[Tensor]) -> Tensor,
    tol: f32,
    label: &str,
) {
    let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let grads = eval_weighted(&leaves).sum_all().unwrap().backward().unwrap();
    let eps = 1e-3f32;
    let dev = inputs[0].device();
    for (idx, leaf) in leaves.iter().enumerate() {
        let analytic = grads.get(leaf).unwrap().to_vec::<f32>().unwrap();
        let base = leaf.detach().to_vec::<f32>().unwrap();
        let shape = leaf.dims().to_vec();
        for j in 0..base.len() {
            let eval_at = |delta: f32| -> f64 {
                let mut buf = base.clone();
                buf[j] += delta;
                let mut args: Vec<Tensor> = inputs.iter().map(Tensor::detach).collect();
                args[idx] = Tensor::from_vec(buf, shape.as_slice()).unwrap().to_device(dev).unwrap();
                with_no_grad(|| eval_weighted(&args).to_vec::<f32>().unwrap().iter().map(|&v| v as f64).sum())
            };
            let num = ((eval_at(eps) - eval_at(-eps)) / (2.0 * eps as f64)) as f32;
            assert!(
                (analytic[j] - num).abs() <= tol,
                "{label} input {idx}[{j}]: analytic={}, numeric={num}, diff={} > tol={tol}",
                analytic[j],
                (analytic[j] - num).abs()
            );
        }
    }
}

fn loss_settings(reg_max: usize, topk: usize, eps_free: bool) -> folo_gpu::detect::LossSettings {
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

fn sigmoid_cpu(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x <= -88.722_84 {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn fuse_cls_iou_cpu(p_cls: f32, p_iou: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        return p_cls;
    }
    if alpha == 1.0 {
        return p_iou;
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    if alpha == 0.5 { (s * p_iou).sqrt() } else { s.powf(1.0 - alpha) * p_iou.powf(alpha) }
}

fn make_anchors(levels: &[(usize, usize, f32)]) -> (Tensor, Vec<f32>, usize) {
    let a: usize = levels.iter().map(|&(h, w, _)| h * w).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in levels {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    (Tensor::from_vec(anc.clone(), [3, a]).unwrap(), anc, a)
}

fn call_flash_fwd(
    be: &dyn Backend,
    [q, k, v]: [&Tensor; 3],
    fp: &FlashAttnParams,
) -> folo_core::Result<(Storage, Option<Storage>)> {
    q.with_view(|qv| k.with_view(|kv| v.with_view(|vv| be.flash_attn(qv, kv, vv, fp))))
}

fn call_flash_bwd(
    be: &dyn Backend,
    [q, k, v]: [&Tensor; 3],
    o: &Tensor,
    go: &Tensor,
    lse: &Tensor,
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
