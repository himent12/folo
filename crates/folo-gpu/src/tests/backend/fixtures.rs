//! Shared fixtures of the backend tests (also used by the other test modules): the GPU device, seeded inputs,
//! subgroup override guards, trace helpers, and CPU-versus-GPU comparisons of outputs and gradients.

use folo_core::backend::Backend;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Layout, NormAct, Result, Shape, Storage, Tensor};

pub(super) use crate::tests::{
    assert_registered, f32_v, q_tensor as f16_round, sg_guard as force_no_subgroups, trace_with as trace_ops,
};

/// The registered GPU device, or `None` (with a note) when there is no suitable adapter.
pub(crate) fn device() -> Option<Device> {
    crate::tests::ctx()?;
    crate::init().map_err(|e| eprintln!("note: skipping GPU backend test: {e}")).ok()
}

/// `let dev = dev!();`: the GPU device or an early return.
macro_rules! dev {
    () => {
        match $crate::tests::backend::device() {
            Some(d) => d,
            None => return,
        }
    };
}
pub(crate) use dev;

pub(crate) fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}

pub(super) fn randn_w(shape: &[usize], seed: u64) -> Tensor {
    randn(shape, seed).add_scalar(1.0).unwrap()
}

pub(super) fn randn_s(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    randn(shape, seed).mul_scalar(scale).unwrap()
}

pub(super) fn f16_randn(shape: &[usize], seed: u64) -> Tensor {
    f16_round(&randn(shape, seed))
}

pub(super) fn uniform(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(shape, lo, hi, &mut Rng::seed(seed))
}

/// Return `[F32, F16]` when `dev` supports native F16 compute, else `[F32]`.
pub(crate) fn f16_dtypes(dev: Device) -> &'static [DType] {
    if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] }
}

pub(super) fn cpu_f32(t: &Tensor) -> Tensor {
    if t.dtype() == DType::F16 { t.to_dtype(DType::F32).unwrap() } else { t.clone() }
}

pub(super) fn to_dev(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let g = t.to_device(dev).unwrap();
    if g.dtype() == dt { g } else { g.to_dtype(dt).unwrap() }
}

pub(super) fn to_dev_all<const N: usize>(ts: [&Tensor; N], dev: Device, dt: DType) -> [Tensor; N] {
    ts.map(|t| to_dev(t, dev, dt))
}

pub(super) fn lift(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    to_dev(t, dev, dt).detach().requires_grad_()
}

pub(super) fn lift_all<const N: usize>(ts: [&Tensor; N], dev: Device, dt: DType) -> [Tensor; N] {
    ts.map(|t| lift(t, dev, dt))
}

pub(super) fn f32_t(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F32).unwrap()
}

pub(super) fn bits_v(t: &Tensor) -> Vec<u32> {
    f32_v(t).into_iter().map(f32::to_bits).collect()
}

pub(super) fn for_portable(mut f: impl FnMut(bool)) {
    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        f(portable);
    }
}

#[track_caller]
pub(super) fn assert_f16_ov4(vals: &[f32]) {
    assert!(
        vals[0] == f32::INFINITY
            && (vals[1] - 65_504.0).abs() < 1.0
            && vals[2].is_nan()
            && (vals[3] - 1.0).abs() < 1e-2,
        "unexpected f16 overflow/NaN lanes: {vals:?}"
    );
}

pub(super) fn g_slice(v: &[f32], s: impl Into<Shape>, dev: Device) -> Tensor {
    Tensor::from_slice(v, s).unwrap().to_device(dev).unwrap()
}

pub(super) fn g_vec(v: Vec<f32>, s: impl Into<Shape>, dev: Device) -> Tensor {
    Tensor::from_vec(v, s).unwrap().to_device(dev).unwrap()
}

pub(super) fn g_full(s: impl Into<Shape>, v: f64, dev: Device) -> Tensor {
    Tensor::full_with(s, v, DType::F32, dev).unwrap()
}

#[track_caller]
pub(super) fn close_t(gpu: &Tensor, cpu: &Tensor, tol: f32, what: &str) {
    assert_close_t(gpu, cpu, tol, tol, what);
}

pub(super) fn gn_film(
    x: &Tensor,
    g: usize,
    wb: [Option<&Tensor>; 2],
    film: [Option<&Tensor>; 2],
    eps: f32,
    act: NormAct,
) -> Result<Tensor> {
    x.group_norm_film_act(g, wb[0], wb[1], film[0], film[1], eps, act)
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(super) fn check_selective_grads<F>(
    dev: Device,
    inputs: &[Tensor],
    need: &[bool],
    go: &Tensor,
    atol: f32,
    rtol: f32,
    what: &str,
    f: F,
) where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let run = |d: Device| {
        let ts: Vec<Tensor> = inputs
            .iter()
            .zip(need)
            .map(|(t, &req)| {
                let x = t.to_device(d).unwrap().detach();
                if req { x.requires_grad_() } else { x }
            })
            .collect();
        let gr = f(&ts).unwrap().backward_with(&go.to_device(d).unwrap()).unwrap();
        ts.iter()
            .zip(need)
            .map(|(t, &req)| {
                if req {
                    Some(gr.get(t).unwrap().clone())
                } else {
                    assert!(gr.get(t).is_none(), "{what}: unexpected grad");
                    None
                }
            })
            .collect::<Vec<_>>()
    };
    for (i, (g, c)) in run(dev).iter().zip(&run(Device::Cpu)).enumerate() {
        if let (Some(g), Some(c)) = (g, c) {
            assert_close_t(g, c, atol, rtol, &format!("{what} idx={i}"));
        }
    }
}

#[track_caller]
pub(super) fn check_plans_replay_many<F>(key: u64, ins: &[&Tensor], ext: &[&Tensor], f: F, what: &str)
where
    F: Fn(&[&Tensor]) -> Result<Vec<Tensor>>,
{
    let _ng = folo_core::no_grad();
    let plans = crate::ForwardPlans::with_enabled(true);
    let outs: Vec<_> = (0..4)
        .map(|_| {
            plans
                .run_many(&[key], ins, &|v| ext.iter().for_each(|t| v(t)), &f)
                .unwrap()
                .iter()
                .map(|t| t.to_vec::<f32>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(
        plans.replays() >= 2 && plans.refusal().is_none(),
        "{what}: replays={} refusal={:?}",
        plans.replays(),
        plans.refusal()
    );
    assert_eq!(outs[0], outs[3], "{what}: ForwardPlans replay must be bit-identical");
}

pub(super) fn trace_groups<R>(
    ctx: &crate::GpuContext,
    f: impl FnOnce() -> R,
) -> (R, Vec<(&'static str, [u32; 3])>) {
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().iter().map(|o| (o.name, o.groups)).collect())
}

#[track_caller]
pub(super) fn assert_traced_ops<R>(ctx: &crate::GpuContext, want: &[&str], f: impl FnOnce() -> R) -> R {
    let (r, ops) = trace_ops(ctx, f);
    assert_eq!(ops, want);
    r
}

/// Fresh [`crate::GpuContext`] + [`crate::GpuBackend`] for isolated dispatch-trace and registry checks.
pub(crate) struct FreshCtx {
    pub ctx: crate::GpuContext,
    pub backend: crate::GpuBackend,
    pub dev: Device,
}

impl FreshCtx {
    pub fn new(dev: Device) -> Self {
        let ctx = crate::GpuContext::new().unwrap();
        let backend = crate::GpuBackend::new(ctx.clone(), dev);
        Self { ctx, backend, dev }
    }
    pub fn full(&self, dims: &[usize], dt: DType, val: f64) -> (Shape, Layout, Storage) {
        let s = Shape::new(dims);
        let b = self.backend.full(self.dev, dt, s.numel(), val).unwrap();
        let l = Layout::contiguous(s.clone());
        (s, l, b)
    }
    pub fn groups<R>(&self, f: impl FnOnce() -> R) -> (R, Vec<(&'static str, [u32; 3])>) {
        trace_groups(&self.ctx, f)
    }
    #[track_caller]
    pub fn assert_ops<R>(&self, want: &[&str], f: impl FnOnce() -> R) -> R {
        assert_traced_ops(&self.ctx, want, f)
    }
    #[track_caller]
    pub fn assert_groups<R>(&self, want: &[(&str, [u32; 3])], f: impl FnOnce() -> R) -> R {
        let (r, g) = self.groups(f);
        assert_eq!(g, want);
        r
    }
    #[track_caller]
    pub fn assert_registered(&self) {
        assert_registered(&self.ctx);
    }
}

#[track_caller]
pub(super) fn check_same(dev: Device, x: &Tensor, what: &str, f: impl Fn(&Tensor) -> Tensor) {
    assert_same(&f(&x.to_device(dev).unwrap()), &f(x), what);
}

/// Asserts two f32 tensors (on any devices) match elementwise within `atol + rtol·|cpu|`.
#[track_caller]
pub(crate) fn assert_close_t(gpu: &Tensor, cpu: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!((gpu.shape(), gpu.dtype()), (cpu.shape(), cpu.dtype()), "{what}: shape/dtype");
    crate::tests::assert_close(&f32_v(gpu), &f32_v(cpu), atol, rtol, what);
}

#[track_caller]
pub(super) fn assert_same(gpu: &Tensor, cpu: &Tensor, what: &str) {
    assert_eq!((gpu.shape(), gpu.dtype()), (cpu.shape(), cpu.dtype()), "{what}: shape/dtype");
    assert!(gpu.device().is_gpu(), "{what}: result left the GPU");
    let (g, c) = (gpu.to_cpu_storage().unwrap(), cpu.to_cpu_storage().unwrap());
    assert_eq!(g.as_bytes(), c.as_bytes(), "{what}: {g:?} vs {c:?}");
}

/// Runs `f` on CPU and GPU copies of `inputs`; compares outputs and, when the output requires grad, the
/// gradient of every f32 input for a random output gradient.
#[track_caller]
pub(crate) fn check<F>(dev: Device, inputs: &[Tensor], atol: f32, rtol: f32, what: &str, f: F)
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let mk = |t: &Tensor, d: Device| -> Tensor {
        let t = t.to_device(d).unwrap().detach();
        if t.dtype() == DType::F32 { t.requires_grad_() } else { t }
    };
    let cpu: Vec<Tensor> = inputs.iter().map(|t| mk(t, Device::Cpu)).collect();
    let gpu: Vec<Tensor> = inputs.iter().map(|t| mk(t, dev)).collect();
    let yc = f(&cpu).unwrap_or_else(|e| panic!("{what}: cpu: {e}"));
    let yg = f(&gpu).unwrap_or_else(|e| panic!("{what}: gpu: {e}"));
    assert!(yg.device().is_gpu(), "{what}: result left the GPU");
    if yc.dtype() == DType::F32 {
        assert_close_t(&yg, &yc, atol, rtol, what);
    } else {
        assert_same(&yg, &yc, what);
    }
    if !yc.requires_grad() {
        return;
    }
    let seed = randn(yc.dims(), 0xfeed);
    let gc = yc.backward_with(&seed).unwrap();
    let gg = yg.backward_with(&seed.to_device(dev).unwrap()).unwrap_or_else(|e| panic!("{what}: bwd: {e}"));
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        if c.dtype() != DType::F32 {
            continue;
        }
        match (gc.get(c), gg.get(g)) {
            (Some(a), Some(b)) => {
                assert!(b.device().is_gpu(), "{what}: grad {i} left the GPU");
                assert_close_t(b, a, atol, rtol, &format!("{what}: grad of input {i}"));
            }
            (None, None) => {}
            (a, b) => panic!("{what}: grad {i} present on cpu {} / gpu {}", a.is_some(), b.is_some()),
        }
    }
}

/// Single-input shorthand for [`check`].
#[track_caller]
pub(super) fn check_one<F>(dev: Device, x: &Tensor, atol: f32, rtol: f32, what: &str, f: F)
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    check(dev, std::slice::from_ref(x), atol, rtol, what, |v| f(&v[0]));
}

/// Compares native GPU `F16` forward and backward of `f` against CPU `F32` on `F16`-rounded inputs.
#[track_caller]
pub(super) fn check_f16_fwd_bwd<F>(
    dev: Device,
    inputs: &[Tensor],
    seed: u64,
    fwd_tol: Option<f32>,
    bwd_tols: &[f32],
    what: &str,
    f: F,
) where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let qs: Vec<Tensor> = inputs.iter().map(|t| t.to_dtype(DType::F16).unwrap()).collect();
    let cpu: Vec<Tensor> = qs.iter().map(|t| f32_t(t).detach().requires_grad_()).collect();
    let gpu: Vec<Tensor> = qs.iter().map(|t| t.to_device(dev).unwrap().detach().requires_grad_()).collect();
    let (yc, yg) = (f(&cpu).unwrap(), f(&gpu).unwrap());
    assert_eq!(yg.dtype(), DType::F16, "{what}: fwd dtype");
    if let Some(tol) = fwd_tol {
        assert_close_t(&f32_t(&yg), &yc, tol, tol, &format!("{what} fwd"));
    }
    let gy = randn(yc.dims(), seed).to_dtype(DType::F16).unwrap();
    let (gc, gg) =
        (yc.backward_with(&f32_t(&gy)).unwrap(), yg.backward_with(&gy.to_device(dev).unwrap()).unwrap());
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        match (gc.get(c), gg.get(g)) {
            (Some(a), Some(b)) => {
                assert!(b.device().is_gpu() && b.dtype() == DType::F16, "{what}: grad {i} dev/dtype");
                let tol = bwd_tols.get(i).copied().unwrap_or_else(|| *bwd_tols.last().unwrap());
                assert_close_t(&f32_t(b), a, tol, tol, &format!("{what} grad {i}"));
            }
            (None, None) => {}
            (a, b) => panic!("{what}: grad {i} present on cpu {} / gpu {}", a.is_some(), b.is_some()),
        }
    }
}

/// Checks mixed-param `(F16,F16), (F16,F32), (F32,F16)` F16 norm forward+backward against an F32 reference.
#[track_caller]
pub(super) fn check_norm_mixed_params(
    dev: Device,
    (x_q, w_q, b_q, gu_q): (&Tensor, &Tensor, &Tensor, &Tensor),
    dx_tol: f32,
    tag: &str,
    norm: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
) {
    let (xr, wr, br) = (lift(x_q, dev, DType::F32), lift(w_q, dev, DType::F32), lift(b_q, dev, DType::F32));
    let y_ref = norm(&xr, &wr, &br).unwrap();
    let g_ref = y_ref.backward_with(&gu_q.to_device(dev).unwrap()).unwrap();
    let gu = to_dev(gu_q, dev, DType::F16);
    let rnd = |t: &Tensor, dt| if dt == DType::F16 { f16_round(t) } else { t.clone() };
    for (w_dt, b_dt) in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
        let (xa, wa, ba) = (lift(x_q, dev, DType::F16), lift(w_q, dev, w_dt), lift(b_q, dev, b_dt));
        let ya = norm(&xa, &wa, &ba).unwrap();
        assert_eq!(ya.dtype(), DType::F16);
        assert_close_t(&f32_t(&ya), &y_ref, 4e-3, 4e-3, &format!("{tag} y"));
        let ga = ya.backward_with(&gu).unwrap();
        let (dx, dw, db) = (ga.get(&xa).unwrap(), ga.get(&wa).unwrap(), ga.get(&ba).unwrap());
        assert_eq!((dx.dtype(), dw.dtype(), db.dtype()), (DType::F16, w_dt, b_dt));
        assert_close_t(&f32_t(dx), g_ref.get(&xr).unwrap(), dx_tol, 6e-3, &format!("{tag} dx"));
        assert_close_t(&f32_t(dw), &rnd(g_ref.get(&wr).unwrap(), w_dt), 2e-2, 6e-3, &format!("{tag} dw"));
        assert_close_t(&f32_t(db), &rnd(g_ref.get(&br).unwrap(), b_dt), 2e-2, 6e-3, &format!("{tag} db"));
    }
}

/// Mixed-precision AdaLN and group norm share [input, weight, bias, scale, shift].
/// The CPU sees the supplied F32 parameters even when the device casts them to F16.
#[track_caller]
pub(super) fn check_modulated_norm(
    dev: Device,
    inputs: [&Tensor; 5],
    upstream: &Tensor,
    param_dtype: DType,
    label: &str,
    grad_names: [&str; 2],
    forward: impl Fn(&[Tensor; 5]) -> Result<Tensor>,
) {
    let cpu = inputs.map(|t| t.detach().requires_grad_());
    let yc = forward(&cpu).unwrap();
    let gc = yc.backward_with(upstream).unwrap();
    let gpu = std::array::from_fn(|i| lift(inputs[i], dev, if i == 0 { DType::F16 } else { param_dtype }));
    let yg = forward(&gpu).unwrap();
    assert_eq!(yg.dtype(), DType::F16);
    assert_close_t(&f32_t(&yg), &yc, 3e-2, 2e-2, &format!("{label} fwd"));
    let gg = yg.backward_with(&to_dev(upstream, dev, DType::F16)).unwrap();
    for (i, name) in [(0, "dx"), (1, "dw"), (3, grad_names[0]), (4, grad_names[1])] {
        let got = gg.get(&gpu[i]).unwrap();
        assert_eq!(got.dtype(), if i == 0 { DType::F16 } else { param_dtype }, "{label} {name}");
        assert_close_t(&f32_t(got), gc.get(&cpu[i]).unwrap(), if i == 0 { 6e-2 } else { 8e-2 }, 3e-2, name);
    }
}
