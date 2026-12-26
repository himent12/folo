//! Shared fixtures of the backend tests (also used by the other test modules): the GPU device, seeded inputs,
//! subgroup override guards, trace helpers, and CPU-versus-GPU comparisons of outputs and gradients.

use folo_core::backend::Backend;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Layout, Result, Shape, Storage, Tensor};

/// The registered GPU device, or `None` (with a note) when there is no suitable adapter.
pub(crate) fn device() -> Option<Device> {
    crate::tests::ctx()?;
    match crate::init() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("note: skipping GPU backend test: {e}");
            None
        }
    }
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

/// RAII guard for [`crate::kernels::FORCE_NO_SUBGROUPS`].
pub(super) struct ForceNoSubgroups(bool);

impl Drop for ForceNoSubgroups {
    fn drop(&mut self) {
        crate::kernels::FORCE_NO_SUBGROUPS.set(self.0);
    }
}

pub(super) fn force_no_subgroups(v: bool) -> ForceNoSubgroups {
    ForceNoSubgroups(crate::kernels::FORCE_NO_SUBGROUPS.replace(v))
}

pub(crate) fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}

pub(super) fn uniform(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(shape, lo, hi, &mut Rng::seed(seed))
}

pub(super) fn f16_round(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

pub(super) fn f16_dtypes(dev: Device) -> Vec<DType> {
    if folo_core::backend::computes_f16(dev) { vec![DType::F32, DType::F16] } else { vec![DType::F32] }
}

pub(super) fn cpu_f32(t: &Tensor) -> Tensor {
    if t.dtype() == DType::F16 { t.to_dtype(DType::F32).unwrap() } else { t.clone() }
}

pub(super) fn to_dev(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let g = t.to_device(dev).unwrap();
    if g.dtype() == dt { g } else { g.to_dtype(dt).unwrap() }
}

pub(super) fn lift(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    to_dev(t, dev, dt).detach().requires_grad_()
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
    let mut outs = Vec::new();
    for _ in 0..4 {
        let res = plans.run_many(&[key], ins, &|v| ext.iter().for_each(|t| v(t)), &f).unwrap();
        outs.push(res.iter().map(|t| t.to_vec::<f32>().unwrap()).collect::<Vec<_>>());
    }
    assert!(
        plans.replays() >= 2 && plans.refusal().is_none(),
        "{what}: replays={} refusal={:?}",
        plans.replays(),
        plans.refusal()
    );
    assert_eq!(outs[0], outs[3], "{what}: ForwardPlans replay must be bit-identical");
}

pub(super) fn trace_ops<R>(ctx: &crate::GpuContext, f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().iter().map(|o| o.name).collect())
}

pub(super) fn trace_groups<R>(
    ctx: &crate::GpuContext,
    f: impl FnOnce() -> R,
) -> (R, Vec<(&'static str, [u32; 3])>) {
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().iter().map(|o| (o.name, o.groups)).collect())
}

/// Fresh [`crate::GpuContext`] + [`crate::GpuBackend`] for isolated dispatch-trace and registry checks.
pub(super) struct FreshCtx {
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

    pub fn ops<R>(&self, f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
        trace_ops(&self.ctx, f)
    }

    pub fn groups<R>(&self, f: impl FnOnce() -> R) -> (R, Vec<(&'static str, [u32; 3])>) {
        trace_groups(&self.ctx, f)
    }

    #[track_caller]
    pub fn assert_registered(&self) {
        assert!(self.ctx.kernels_without_registry().is_empty(), "{:?}", self.ctx.kernels_without_registry());
    }
}

#[track_caller]
pub(super) fn check_same(dev: Device, x: &Tensor, what: &str, f: impl Fn(&Tensor) -> Tensor) {
    assert_same(&f(&x.to_device(dev).unwrap()), &f(x), what);
}

/// Asserts two f32 tensors (on any devices) match elementwise within `atol + rtol·|cpu|`.
#[track_caller]
pub(crate) fn assert_close_t(gpu: &Tensor, cpu: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}: shape");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}: dtype");
    let g = gpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let c = cpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    crate::tests::assert_close(&g, &c, atol, rtol, what);
}

#[track_caller]
pub(super) fn assert_same(gpu: &Tensor, cpu: &Tensor, what: &str) {
    assert_eq!(gpu.shape(), cpu.shape(), "{what}: shape");
    assert_eq!(gpu.dtype(), cpu.dtype(), "{what}: dtype");
    assert!(gpu.device().is_gpu(), "{what}: result left the GPU");
    let (g, c) = (gpu.to_cpu_storage().unwrap(), cpu.to_cpu_storage().unwrap());
    // Compare bit patterns so NaN payloads and signed zeros count.
    assert_eq!(g.as_bytes(), c.as_bytes(), "{what}: {g:?} vs {c:?}");
}

/// Runs `f` on CPU and GPU copies of `inputs`; compares outputs and, when the output requires grad, the
/// gradient of every f32 input for a random output gradient.
#[track_caller]
pub(crate) fn check<F>(dev: Device, inputs: &[Tensor], atol: f32, rtol: f32, what: &str, f: F)
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let lift = |t: &Tensor, d: Device| -> Tensor {
        let t = t.to_device(d).unwrap().detach();
        if t.dtype() == DType::F32 { t.requires_grad_() } else { t }
    };
    let cpu: Vec<Tensor> = inputs.iter().map(|t| lift(t, Device::Cpu)).collect();
    let gpu: Vec<Tensor> = inputs.iter().map(|t| lift(t, dev)).collect();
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
    let gg = yg
        .backward_with(&seed.to_device(dev).unwrap())
        .unwrap_or_else(|e| panic!("{what}: gpu backward: {e}"));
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
    let cpu: Vec<Tensor> =
        qs.iter().map(|t| t.to_dtype(DType::F32).unwrap().detach().requires_grad_()).collect();
    let gpu: Vec<Tensor> = qs.iter().map(|t| t.to_device(dev).unwrap().detach().requires_grad_()).collect();
    let yc = f(&cpu).unwrap();
    let yg = f(&gpu).unwrap();
    assert_eq!(yg.dtype(), DType::F16, "{what}: fwd dtype");
    if let Some(tol) = fwd_tol {
        assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, tol, tol, &format!("{what} fwd"));
    }
    let gy = randn(yc.dims(), seed).to_dtype(DType::F16).unwrap();
    let gc = yc.backward_with(&gy.to_dtype(DType::F32).unwrap()).unwrap();
    let gg = yg.backward_with(&gy.to_device(dev).unwrap()).unwrap();
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        match (gc.get(c), gg.get(g)) {
            (Some(a), Some(b)) => {
                assert!(b.device().is_gpu(), "{what}: grad {i} left the GPU");
                assert_eq!(b.dtype(), DType::F16, "{what}: grad {i} dtype");
                let tol = bwd_tols.get(i).copied().unwrap_or_else(|| *bwd_tols.last().unwrap());
                assert_close_t(&b.to_dtype(DType::F32).unwrap(), a, tol, tol, &format!("{what} grad {i}"));
            }
            (None, None) => {}
            (a, b) => panic!("{what}: grad {i} present on cpu {} / gpu {}", a.is_some(), b.is_some()),
        }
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
    assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, 3e-2, 2e-2, &format!("{label} fwd"));
    let gg = yg.backward_with(&to_dev(upstream, dev, DType::F16)).unwrap();
    for (i, name) in [(0, "dx"), (1, "dw"), (3, grad_names[0]), (4, grad_names[1])] {
        let got = gg.get(&gpu[i]).unwrap();
        assert_eq!(got.dtype(), if i == 0 { DType::F16 } else { param_dtype }, "{label} {name}");
        let want = gc.get(&cpu[i]).unwrap();
        let atol = if i == 0 { 6e-2 } else { 8e-2 };
        assert_close_t(&got.to_dtype(DType::F32).unwrap(), want, atol, 3e-2, &format!("{label} {name}"));
    }
}
