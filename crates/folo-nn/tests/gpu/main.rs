//! folo-nn on the GPU: moving modules/optimizers/EMAs, fused train-mode BatchNorm and Conv+BN+act inference,
//! multi-tensor optimizer/clipping kernels, and MuSGD's fused Muon step (`muon.rs`, `optim.rs`).
//!
//! Skips early when no hardware adapter is available (or on software adapters unless `FOLO_GPU_TEST_SOFTWARE=1`).

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Grads, Tensor, no_grad};
use folo_nn::optim::*;
use folo_nn::*;

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

macro_rules! gpu {
    () => {
        match gpu() {
            Some(d) => d,
            None => return,
        }
    };
}

mod muon;
mod optim;

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

pub(crate) fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub(crate) fn to_dev(t: &Tensor, dev: Device) -> Tensor {
    t.to_device(dev).unwrap()
}

pub(crate) fn to_gpu_leaf(t: &Tensor, dev: Device) -> Tensor {
    t.detach().to_device(dev).unwrap().requires_grad_()
}

pub(crate) fn gpu_zeros(shape: &[usize], dev: Device) -> Tensor {
    Tensor::zeros_with(shape, DType::F32, dev).unwrap()
}

pub(crate) fn randomize_bn(bn: &BatchNorm2d, c: usize, rng: &mut Rng) {
    let _g = no_grad();
    bn.weight.copy_from(&Tensor::rand_uniform([c], 0.5, 1.5, rng)).unwrap();
    bn.bias.copy_from(&Tensor::rand_uniform([c], -0.5, 0.5, rng)).unwrap();
    bn.running_mean.copy_from(&Tensor::rand_uniform([c], -0.3, 0.3, rng)).unwrap();
    bn.running_var.copy_from(&Tensor::rand_uniform([c], 0.2, 2.0, rng)).unwrap();
}

#[track_caller]
pub(crate) fn assert_bits_eq(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    let (g, w) = (bits(got), bits(want));
    assert_eq!(g.len(), w.len(), "{what}: len");
    assert_eq!(g, w, "{what}");
}

#[track_caller]
pub(crate) fn close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    let (g, w) = (f32s(got), f32s(want));
    assert_eq!(g.len(), w.len(), "{what}: len");
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{what}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

#[track_caller]
pub(crate) fn close_named(
    got: &[NamedTensor],
    want: &[NamedTensor],
    dev: Device,
    atol: f32,
    rtol: f32,
    what: &str,
) {
    assert_eq!(got.len(), want.len(), "{what}: len");
    for (g, c) in got.iter().zip(want) {
        assert_eq!(g.tensor.device(), dev, "{what} {}", c.name);
        close(&g.tensor, &c.tensor, atol, rtol, &format!("{what} {}", c.name));
    }
}

pub(crate) fn paired_grads(
    cpu_ps: &[Tensor],
    gpu_ps: &[Tensor],
    dev: Device,
    mut mk: impl FnMut(usize, &Tensor) -> Option<Tensor>,
) -> (Grads, Grads) {
    assert_eq!(cpu_ps.len(), gpu_ps.len());
    let (mut gc, mut gg) = (Grads::default(), Grads::default());
    for (i, (pc, pg)) in cpu_ps.iter().zip(gpu_ps).enumerate() {
        if let Some(g) = mk(i, pc) {
            gg.insert(pg, to_dev(&g, dev));
            gc.insert(pc, g);
        }
    }
    (gc, gg)
}

pub(crate) fn assert_all_kernels_registered() {
    assert_eq!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry(), Vec::<String>::new());
}

fn dot_grads(ps: &[Tensor], gs: &[Tensor]) -> Grads {
    assert_eq!(ps.len(), gs.len());
    let mut loss = Tensor::zeros_with([], DType::F32, ps[0].device()).unwrap();
    for (p, g) in ps.iter().zip(gs) {
        loss = loss.add(&p.mul(&to_dev(g, p.device())).unwrap().sum_all().unwrap()).unwrap();
    }
    loss.backward().unwrap()
}

struct Net {
    a: ConvBnAct,
    b: ConvBnAct,
    head: Conv2d,
}

impl Net {
    fn new(seed: u64) -> Self {
        let rng = &mut Rng::seed(seed);
        Net {
            a: ConvBnAct::new(3, 8, 3, 1, 1, Activation::Silu, rng),
            b: ConvBnAct::new(8, 8, 3, 2, 1, Activation::Silu, rng),
            head: Conv2d::new(Conv2dConfig::new(8, 4, 1), rng),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.head.forward(&self.b.forward(&self.a.forward(x).unwrap()).unwrap()).unwrap()
    }
}

impl Module for Net {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("a", &self.a);
        f("b", &self.b);
        f("head", &self.head);
    }
}

#[test]
fn tensor_to_device_in_place() {
    let dev = gpu!();
    let t = Tensor::randn([4, 5], 0.0, 1.0, &mut Rng::seed(1)).requires_grad_();
    let view = t.narrow(1, 1, 2).unwrap();
    let (id, before) = (t.id(), f32s(&t));
    let y = t.mul(&t).unwrap().sum_all().unwrap();
    t.to_device_(dev).unwrap();
    assert_eq!((t.device(), view.device(), t.id()), (dev, dev, id));
    assert!(t.requires_grad() && t.is_leaf());
    assert_eq!(f32s(&t), before);
    assert_eq!(f32s(&view), f32s(&t.narrow(1, 1, 2).unwrap()));
    assert!(matches!(y.backward(), Err(CoreError::ModifiedInPlace { .. })));
    assert!(t.mul_scalar(2.0).unwrap().to_device_(Device::Cpu).is_err());
    assert_eq!(t.square().unwrap().sum_all().unwrap().backward().unwrap().get(&t).unwrap().device(), dev);
    t.to_device_(Device::Cpu).unwrap();
    assert_eq!((t.device(), t.id(), f32s(&t)), (Device::Cpu, id, before));
    let i = Tensor::arange_i64(-3, 5);
    i.to_device_(dev).unwrap();
    assert_eq!(i.to_vec::<i64>().unwrap(), (-3..5).collect::<Vec<_>>());
}

#[test]
fn module_to_device_round_trip() {
    let dev = gpu!();
    let mut net = Net::new(3);
    net.a.bn.as_ref().unwrap().running_mean.copy_from(&Tensor::full([8], 0.25)).unwrap();
    net.eval();
    let before = net.named_tensors();
    let values: Vec<Vec<f32>> = before.iter().map(|t| f32s(&t.tensor)).collect();
    net.to_device(dev).unwrap();
    let after = net.named_tensors();
    assert_eq!(after.len(), before.len());
    for ((b, a), v) in before.iter().zip(&after).zip(&values) {
        assert_eq!((&a.name, a.kind, a.tensor.id()), (&b.name, b.kind, b.tensor.id()));
        assert_eq!((a.tensor.device(), a.tensor.requires_grad()), (dev, a.kind == TensorKind::Parameter));
        assert_eq!(&f32s(&a.tensor), v, "{}", a.name);
    }
    assert!(!net.is_training());
    net.to_device(Device::Cpu).unwrap();
    let back = net.named_tensors();
    assert_eq!(back.len(), values.len());
    for (t, v) in back.iter().zip(&values) {
        assert_eq!((t.tensor.device(), &f32s(&t.tensor)), (Device::Cpu, v));
    }
}

#[test]
fn training_steps_on_gpu_match_cpu() {
    let dev = gpu!();
    let x = Tensor::rand_uniform([2, 3, 16, 16], -1.0, 1.0, &mut Rng::seed(4));
    let xg = to_dev(&x, dev);
    for kind in [OptimKind::Sgd, OptimKind::AdamW, OptimKind::MuSgd] {
        let make = || {
            let net = Net::new(5);
            let sg = StandardGroups::from_module(&net);
            let opt: Box<dyn Optimizer> = match kind {
                OptimKind::AdamW => Box::new(AdamW::new(sg.into_groups(1e-3, 0.9, 5e-4)).unwrap()),
                OptimKind::Sgd => Box::new(Sgd::new(sg.into_groups(0.05, 0.9, 5e-4)).unwrap()),
                OptimKind::MuSgd => Box::new(
                    MuSgd::new(sg.into_boosted_groups(0.05, 0.9, 5e-4, |n| n.starts_with("head."), 3.0))
                        .unwrap(),
                ),
            };
            let ema = ModelEma::with_params(Net::new(6), &net, 0.9, 2.0).unwrap();
            (net, opt, ema)
        };
        let step = |net: &Net, opt: &mut Box<dyn Optimizer>, ema: &mut ModelEma<Net>, x: &Tensor| {
            let out = net.forward(x);
            let loss = out.square().unwrap().mean_all().unwrap().add(&out.mean_all().unwrap()).unwrap();
            opt.step(&loss.backward().unwrap()).unwrap();
            ema.update(net).unwrap();
        };
        let ((cpu, mut cpu_opt, mut cpu_ema), (mut gn, mut g_opt, mut g_ema)) = (make(), make());
        for _ in 0..2 {
            step(&cpu, &mut cpu_opt, &mut cpu_ema, &x);
            step(&gn, &mut g_opt, &mut g_ema, &x);
        }
        gn.to_device(dev).unwrap();
        g_opt.to_device(dev).unwrap();
        g_ema.to_device(dev).unwrap();
        assert!(g_opt.state_tensors().unwrap().iter().all(|(_, t)| t.device() == dev));
        for _ in 0..3 {
            step(&cpu, &mut cpu_opt, &mut cpu_ema, &x);
            step(&gn, &mut g_opt, &mut g_ema, &xg);
        }
        let what = kind.as_str();
        close_named(&gn.named_tensors(), &cpu.named_tensors(), dev, 2e-4, 2e-3, &format!("{what} model"));
        let (cs, gs) = (cpu_opt.state_tensors().unwrap(), g_opt.state_tensors().unwrap());
        assert_eq!(cs.len(), gs.len());
        for ((n, c), (_, g)) in cs.iter().zip(&gs) {
            close(g, c, 2e-4, 2e-3, &format!("{what} state {n}"));
        }
        close_named(
            &g_ema.module().named_tensors(),
            &cpu_ema.module().named_tensors(),
            dev,
            2e-4,
            2e-3,
            &format!("{what} ema"),
        );
    }
    assert_all_kernels_registered();
}

#[test]
fn ema_follows_its_source_device() {
    let dev = gpu!();
    let mut net = Net::new(7);
    net.to_device(dev).unwrap();
    let ema = ModelEma::new(Net::new(8), &net).unwrap();
    let (es, ms) = (ema.module().named_tensors(), net.named_tensors());
    assert_eq!(es.len(), ms.len());
    for (e, m) in es.iter().zip(&ms) {
        assert_eq!((e.tensor.device(), f32s(&e.tensor)), (dev, f32s(&m.tensor)));
    }
}

fn composite_bn(x: &Tensor, g: &Tensor, b: &Tensor, eps: f64) -> Tensor {
    let c = g.numel();
    let d = x.sub(&x.mean([0, 2, 3], true).unwrap()).unwrap();
    let inv =
        d.square().unwrap().mean([0, 2, 3], true).unwrap().add_scalar(eps as f32).unwrap().rsqrt().unwrap();
    d.mul(&inv)
        .unwrap()
        .mul(&g.reshape([1, c, 1, 1]).unwrap())
        .unwrap()
        .add(&b.reshape([1, c, 1, 1]).unwrap())
        .unwrap()
}

fn check_bn_bwd(
    y: &Tensor,
    want: &Tensor,
    w: &Tensor,
    leaves: [(&Tensor, &str); 3],
    atol: f32,
    rtol: f32,
    what: &str,
) {
    let g1 = y.mul(w).unwrap().sum_all().unwrap().backward().unwrap();
    let g2 = want.mul(w).unwrap().sum_all().unwrap().backward().unwrap();
    for (t, name) in leaves {
        close(g1.get(t).unwrap(), g2.get(t).unwrap(), atol, rtol, &format!("{what} {name}"));
    }
}

#[test]
fn fused_batch_norm_matches_composite() {
    let dev = gpu!();
    let cases: [(&[usize], Activation); 5] = [
        (&[3, 5, 7, 6], Activation::Silu),
        (&[2, 4, 8, 8], Activation::Identity),
        (&[4, 6, 48, 40], Activation::Relu),
        (&[16, 3, 2, 2], Activation::Silu),
        (&[2, 3, 5, 5], Activation::Hardswish),
    ];
    for (i, &(shape, act)) in cases.iter().enumerate() {
        let rng = &mut Rng::seed(10 + i as u64);
        let c = shape[1];
        let x = to_gpu_leaf(&Tensor::randn(shape, 0.7, 2.0, rng), dev);
        let g = to_gpu_leaf(&Tensor::rand_uniform([c], 0.5, 1.5, rng), dev);
        let b = to_gpu_leaf(&Tensor::rand_uniform([c], -0.5, 0.5, rng), dev);
        let (rm, rv) = (
            to_dev(&Tensor::rand_uniform([c], -0.2, 0.2, rng), dev),
            to_dev(&Tensor::rand_uniform([c], 0.5, 1.5, rng), dev),
        );
        let (rm0, rv0, eps, mom) = (f32s(&rm), f32s(&rv), 1e-3, 0.1);
        let bn = BatchNorm2d::from_tensors(g.clone(), b.clone(), rm.clone(), rv.clone(), eps, mom).unwrap();
        let y = bn.forward_act(&x, act).unwrap();
        if act != Activation::Hardswish {
            assert_eq!(y.grad_fn_name(), Some("batch_norm2d_act"), "case {i}");
        }
        let want = act.forward(&composite_bn(&x, &g, &b, eps)).unwrap();
        let what = format!("case {i} {shape:?} {act:?}");
        close(&y, &want, 2e-5, 2e-5, &format!("{what} y"));
        let w = to_dev(&Tensor::randn(shape, 0.0, 1.0, rng), dev);
        check_bn_bwd(&y, &want, &w, [(&x, "dx"), (&g, "dweight"), (&b, "dbias")], 2e-4, 1e-3, &what);

        let (n, hw) = ((shape[0] * shape[2] * shape[3]) as f64, shape[2] * shape[3]);
        let (xs, rm_got, rv_got) = (f32s(&x), f32s(&rm), f32s(&rv));
        for ch in 0..c {
            let vals: Vec<f64> = (0..shape[0])
                .flat_map(|bi| xs[(bi * c + ch) * hw..(bi * c + ch + 1) * hw].iter().map(|&v| v as f64))
                .collect();
            let mean = vals.iter().sum::<f64>() / n;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            let (em, ev) =
                ((1.0 - mom) * rm0[ch] as f64 + mom * mean, (1.0 - mom) * rv0[ch] as f64 + mom * var);
            assert!((rm_got[ch] as f64 - em).abs() <= 1e-5 + 1e-5 * em.abs(), "{what} running_mean[{ch}]");
            assert!((rv_got[ch] as f64 - ev).abs() <= 1e-5 + 1e-4 * ev.abs(), "{what} running_var[{ch}]");
        }
    }
}

#[test]
fn fused_batch_norm_grad_check() {
    let dev = gpu!();
    let rng = &mut Rng::seed(21);
    let inputs = [
        Tensor::randn([2, 3, 5, 4], 0.3, 1.5, rng),
        Tensor::rand_uniform([3], 0.5, 1.5, rng),
        Tensor::rand_uniform([3], -0.5, 0.5, rng),
    ];
    let f = |v: &[Tensor]| {
        let bn = BatchNorm2d::from_tensors(
            v[1].to_device(dev)?,
            v[2].to_device(dev)?,
            Tensor::zeros_with([3], DType::F32, dev)?,
            Tensor::ones([3]).to_device(dev)?,
            1e-3,
            0.03,
        )
        .map_err(|e| CoreError::Autograd(e.to_string()))?;
        let y = bn
            .forward_act(&v[0].to_device(dev)?, Activation::Silu)
            .map_err(|e| CoreError::Autograd(e.to_string()))?;
        if folo_core::is_grad_enabled() {
            assert_eq!(y.grad_fn_name(), Some("batch_norm2d_act"));
        }
        y.to_device(Device::Cpu)
    };
    grad_check_with(f, &inputs, &GradCheck { eps: 1e-2, atol: 3e-3, rtol: 2e-2, max_checks: 48, seed: 7 })
        .unwrap();
}

#[test]
fn conv_bn_act_inference_parity() {
    let dev = gpu!();
    for (i, &(c1, c2, k, s, groups, act)) in [
        (8, 16, 3, 1, 1, Activation::Silu),
        (16, 16, 3, 2, 16, Activation::Silu),
        (8, 12, 1, 1, 1, Activation::Identity),
    ]
    .iter()
    .enumerate()
    {
        let rng = &mut Rng::seed(30 + i as u64);
        let mut m = ConvBnAct::new(c1, c2, k, s, groups, act, rng);
        randomize_bn(m.bn.as_ref().unwrap(), c2, rng);
        m.eval();
        let x = Tensor::randn([2, c1, 13, 11], 0.0, 1.0, rng);
        let want = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        m.to_device(dev).unwrap();
        let xg = to_dev(&x, dev);
        let what = format!("case {i}");
        {
            let _g = no_grad();
            close(&m.forward(&xg).unwrap(), &want, 1e-4, 1e-4, &format!("{what} folded on the fly"));
        }
        let y = m.forward(&xg).unwrap();
        close(&y, &want, 1e-4, 1e-4, &format!("{what} composite"));
        assert!(y.sum_all().unwrap().backward().unwrap().get(&m.bn.as_ref().unwrap().weight).is_some());
        m.fuse_().unwrap();
        assert_eq!(m.conv.weight.device(), dev);
        let _g = no_grad();
        close(&m.forward(&xg).unwrap(), &want, 1e-4, 1e-4, &format!("{what} fused"));
    }
}

#[test]
fn fused_optimizer_kernels_match_cpu() {
    let dev = gpu!();
    let rng = &mut Rng::seed(40);
    let p0 = Tensor::randn([3, 7, 13], 0.0, 1.0, rng);
    let grads: Vec<Tensor> = (0..3).map(|_| Tensor::randn([3, 7, 13], 0.0, 0.5, rng)).collect();
    type Make = fn(ParamGroup) -> Box<dyn Optimizer>;
    let sgd: Make = |g| Box::new(Sgd::new(vec![g]).unwrap());
    let adamw: Make = |g| Box::new(AdamW::new(vec![g]).unwrap());
    for (what, make, mom, wd, nesterov) in [
        ("sgd plain", sgd, 0.0, 0.0, false),
        ("sgd decay", sgd, 0.0, 1e-2, false),
        ("sgd momentum", sgd, 0.9, 0.0, false),
        ("sgd nesterov + decay", sgd, 0.937, 5e-4, true),
        ("adamw", adamw, 0.9, 0.0, false),
        ("adamw decay", adamw, 0.9, 0.05, false),
    ] {
        let run = |d: Device| {
            let p = to_gpu_leaf(&Tensor::from_vec(f32s(&p0), p0.shape().clone()).unwrap(), d);
            let mut opt = make(
                ParamGroup::new("g", vec![("p".into(), p.clone())])
                    .lr(0.01)
                    .momentum(mom)
                    .weight_decay(wd)
                    .nesterov(nesterov),
            );
            for gr in &grads {
                opt.step(&dot_grads(std::slice::from_ref(&p), std::slice::from_ref(gr))).unwrap();
            }
            (p, opt.state_tensors().unwrap())
        };
        let ((pc, sc), (pg, sg)) = (run(Device::Cpu), run(dev));
        assert_eq!(pg.device(), dev);
        close(&pg, &pc, 1e-6, 1e-5, what);
        assert_eq!(sc.len(), sg.len());
        for ((n, c), (_, g)) in sc.iter().zip(&sg) {
            close(g, c, 1e-6, 1e-5, &format!("{what} {n}"));
        }
    }
    let (e, m) = (Tensor::randn([1000], 0.0, 1.0, rng), Tensor::randn([1000], 0.0, 1.0, rng));
    let (eg, mg) = (to_dev(&e, dev), to_dev(&m, dev));
    assert!(eg.optimizer_step_(&mg, &[], &folo_core::backend::OptimStep::Axpby { a: 0.9, b: 0.1 }).unwrap());
    close(&eg, &e.mul_scalar(0.9).unwrap().add(&m.mul_scalar(0.1).unwrap()).unwrap(), 1e-6, 1e-6, "axpby");
}

#[test]
fn multi_tensor_updates_match_single() {
    use folo_core::backend::OptimStep;
    let dev = gpu!();
    let rng = &mut Rng::seed(41);
    let sizes: Vec<usize> = (0..37).map(|i| [1, 255, 256, 257, 1000, 3, 4099][i % 7] + i).collect();
    let make = |rng: &mut Rng| -> Vec<Tensor> {
        sizes.iter().map(|&n| to_dev(&Tensor::randn([n], 0.0, 1.0, rng), dev)).collect()
    };
    let copy = |ts: &[Tensor]| -> Vec<Tensor> { ts.iter().map(|t| t.mul_scalar(1.0).unwrap()).collect() };
    let (p0, g, s0, s1) = (make(rng), make(rng), make(rng), make(rng));
    let s1: Vec<Tensor> = s1.iter().map(|t| t.abs().unwrap()).collect();
    let steps = [
        (OptimStep::Sgd { lr: 0.01, momentum: 0.0, weight_decay: 0.0, nesterov: false }, 0),
        (OptimStep::Sgd { lr: 0.01, momentum: 0.0, weight_decay: 5e-4, nesterov: false }, 0),
        (OptimStep::Sgd { lr: 0.01, momentum: 0.937, weight_decay: 5e-4, nesterov: true }, 1),
        (OptimStep::Sgd { lr: 0.02, momentum: 0.9, weight_decay: 0.0, nesterov: false }, 1),
        (
            OptimStep::AdamW {
                decay: Some(0.999),
                beta1: 0.9,
                one_minus_beta1: 0.1,
                beta2: 0.999,
                one_minus_beta2: 0.001,
                step_size: 0.01,
                bc2_sqrt: 0.05,
                eps: 1e-8,
            },
            2,
        ),
        (OptimStep::Axpby { a: 0.9, b: 0.1 }, 0),
    ];
    for (step, ns) in steps {
        let mk_state = || -> Vec<Vec<Tensor>> {
            let (c0, c1) = (copy(&s0), copy(&s1));
            (0..sizes.len()).map(|i| [&c0[i], &c1[i]].into_iter().take(ns).cloned().collect()).collect()
        };
        let ((pa, sa), (pb, sb)) = ((copy(&p0), mk_state()), (copy(&p0), mk_state()));
        for i in 0..sizes.len() {
            assert!(pa[i].optimizer_step_(&g[i], &sa[i].iter().collect::<Vec<_>>(), &step).unwrap());
        }
        let (ps, gs): (Vec<&Tensor>, Vec<&Tensor>) = (pb.iter().collect(), g.iter().collect());
        let ss: Vec<Vec<&Tensor>> = sb.iter().map(|s| s.iter().collect()).collect();
        assert!(Tensor::optimizer_step_many_(&ps, &gs, &ss, &step).unwrap(), "{step:?}");
        for i in 0..sizes.len() {
            assert_eq!(f32s(&pa[i]), f32s(&pb[i]), "{step:?} param {i}");
            assert_eq!(sa[i].len(), sb[i].len());
            for (a, b) in sa[i].iter().zip(&sb[i]) {
                assert_eq!(f32s(a), f32s(b), "{step:?} state {i}");
            }
        }
    }
    let (none, axpby) = (vec![Vec::new(), Vec::new()], OptimStep::Axpby { a: 1.0, b: 1.0 });
    assert!(!Tensor::optimizer_step_many_(&[&p0[0], &p0[0]], &[&g[0], &g[1]], &none, &axpby).unwrap());
    assert!(!Tensor::optimizer_step_many_(&[&p0[0], &p0[1]], &[&g[0], &p0[0]], &none, &axpby).unwrap());

    let stacked = to_dev(&Tensor::randn([5, 4, 33], 0.0, 1.0, rng), dev);
    let views: Vec<Tensor> =
        (0..5).map(|i| stacked.narrow(0, i, 1).unwrap().reshape([4, 3, 11]).unwrap()).collect();
    let base: Vec<Tensor> = (0..5).map(|_| to_dev(&Tensor::randn([4, 3, 11], 0.0, 1.0, rng), dev)).collect();
    let (pa, pb) = (copy(&base), copy(&base));
    assert!(
        Tensor::optimizer_step_many_(
            &pb.iter().collect::<Vec<_>>(),
            &views.iter().collect::<Vec<_>>(),
            &vec![Vec::new(); 5],
            &OptimStep::Axpby { a: 1.0, b: -0.002 }
        )
        .unwrap()
    );
    assert_eq!(pa.len(), views.len());
    for (p, v) in pa.iter().zip(&views) {
        p.add_scaled_assign(v, -0.002).unwrap();
    }
    assert_eq!(pa.len(), pb.len());
    for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
        assert_eq!(f32s(a), f32s(b), "view {i}");
    }

    for overflow in [false, true] {
        let (xa, xb) = (copy(&p0), copy(&p0));
        if overflow {
            for x in [&xa[20], &xb[20]] {
                x.copy_from(&to_dev(&Tensor::full([sizes[20]], 3e38f32), dev)).unwrap();
            }
        }
        let (fa, fb) = (
            Tensor::zeros_with([1], DType::U32, dev).unwrap(),
            Tensor::zeros_with([1], DType::U32, dev).unwrap(),
        );
        for x in &xa {
            assert!(x.unscale_check_(4.0, &fa).unwrap());
        }
        assert!(Tensor::unscale_check_many_(&xb.iter().collect::<Vec<_>>(), 4.0, &fb).unwrap());
        assert_eq!(xa.len(), xb.len());
        for (a, b) in xa.iter().zip(&xb) {
            assert_eq!(f32s(a), f32s(b));
        }
        assert_eq!(
            (fa.to_vec::<u32>().unwrap()[0] != 0, fb.to_vec::<u32>().unwrap()[0] != 0),
            (overflow, overflow)
        );
    }
}

#[test]
fn fused_batch_norm_without_running_stats() {
    let dev = gpu!();
    let rng = &mut Rng::seed(41);
    let x = Tensor::randn([2, 3, 5, 3], 1.0, 3.0, rng);
    let (g, b) = (Tensor::rand_uniform([3], 0.5, 1.5, rng), Tensor::rand_uniform([3], -0.5, 0.5, rng));
    let (xg, gg, bg) = (to_dev(&x, dev), to_dev(&g, dev), to_dev(&b, dev));
    let out = xg.batch_norm_act_train(&gg, &bg, 1e-3, None, None).unwrap().expect("fused kernels");
    close(&out.y, &composite_bn(&x, &g, &b, 1e-3), 2e-5, 2e-5, "y");
    let (dx, dw, db) = xg
        .batch_norm_act_train_backward(&xg.ones_like().unwrap(), &gg, &bg, &out.mean, &out.invstd, None)
        .unwrap()
        .expect("fused kernels");
    close(&db, &Tensor::full([3], 30.0), 1e-4, 1e-5, "db");
    close(&dw, &Tensor::zeros([3]), 1e-4, 0.0, "dw");
    close(&dx, &Tensor::zeros([2, 3, 5, 3]), 1e-5, 0.0, "dx");
}

#[test]
fn fused_batch_norm_large_mean() {
    let dev = gpu!();
    let rng = &mut Rng::seed(42);
    let (eps, shape) = (1e-3f64, [4usize, 2, 6, 5]);
    let x = Tensor::randn(shape, 0.0, 0.5, rng).add_scalar(1000.0).unwrap();
    let (xg, g, b) = (
        to_gpu_leaf(&x, dev),
        to_gpu_leaf(&Tensor::full([2], 1.5), dev),
        to_gpu_leaf(&Tensor::full([2], 0.25), dev),
    );
    let bn = BatchNorm2d::from_tensors(
        g.clone(),
        b.clone(),
        gpu_zeros(&[2], dev),
        to_dev(&Tensor::ones([2]), dev),
        eps,
        0.1,
    )
    .unwrap();
    let y = bn.forward_act(&xg, Activation::Silu).unwrap();
    assert_eq!(y.grad_fn_name(), Some("batch_norm2d_act"));
    let (xs, ys, hw) = (f32s(&x), f32s(&y), shape[2] * shape[3]);
    for ch in 0..2 {
        let idx: Vec<usize> =
            (0..shape[0]).flat_map(|n| ((n * 2 + ch) * hw)..((n * 2 + ch + 1) * hw)).collect();
        let n = idx.len() as f64;
        let mean = idx.iter().map(|&i| xs[i] as f64).sum::<f64>() / n;
        let var = idx.iter().map(|&i| (xs[i] as f64 - mean).powi(2)).sum::<f64>() / n;
        for &i in &idx {
            let z = (xs[i] as f64 - mean) / (var + eps).sqrt() * 1.5 + 0.25;
            assert!((ys[i] as f64 - z / (1.0 + (-z).exp())).abs() <= 2e-3, "y[{i}]");
        }
    }
    let want = Activation::Silu.forward(&composite_bn(&xg, &g, &b, eps)).unwrap();
    let w = to_dev(&Tensor::randn(shape, 0.0, 1.0, rng), dev);
    check_bn_bwd(&y, &want, &w, [(&xg, "dx"), (&g, "dweight"), (&b, "dbias")], 5e-3, 5e-3, "large_mean");
    for v in [1e6f32, 1e30] {
        let out = to_dev(&Tensor::full([2, 1, 2, 2], v), dev)
            .batch_norm_act_train(&to_dev(&Tensor::ones([1]), dev), &gpu_zeros(&[1], dev), eps, None, None)
            .unwrap()
            .expect("fused kernels");
        assert_eq!(f32s(&out.y), vec![0.0; 8], "constant {v}");
    }
}

#[test]
fn fused_batch_norm_huge_mean() {
    let dev = gpu!();
    let xs: Vec<f32> = (0..8).map(|i| if i % 2 == 0 { 1e20 + 1e15 } else { 1e20 - 1e15 }).collect();
    let mean = xs.iter().map(|&a| a as f64).sum::<f64>() / 8.0;
    let var = xs.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / 8.0;
    let x = to_gpu_leaf(&Tensor::from_vec(xs.clone(), [2, 1, 2, 2]).unwrap(), dev);
    let (g, b) = (to_gpu_leaf(&Tensor::ones([1]), dev), to_gpu_leaf(&Tensor::zeros([1]), dev));
    let rv = to_dev(&Tensor::ones([1]), dev);
    let bn =
        BatchNorm2d::from_tensors(g.clone(), b.clone(), gpu_zeros(&[1], dev), rv.clone(), 1e-3, 0.5).unwrap();
    let y = bn.forward_act(&x, Activation::Identity).unwrap();
    let ys = f32s(&y);
    assert_eq!(ys.len(), xs.len());
    for (i, (&yv, &xv)) in ys.iter().zip(&xs).enumerate() {
        let want = (xv as f64 - mean) / (var + 1e-3).sqrt();
        assert!((yv as f64 - want).abs() <= 1e-3, "y[{i}]: {yv} vs {want}");
    }
    let rv_want = 0.5 + 0.5 * var * 8.0 / 7.0;
    assert!((f32s(&rv)[0] as f64 - rv_want).abs() <= 1e-3 * rv_want);
    let w = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, -0.5], [2, 1, 2, 2]).unwrap();
    let grads = y.mul(&to_dev(&w, dev)).unwrap().sum_all().unwrap().backward().unwrap();
    let wv = f32s(&w);
    assert_eq!(ys.len(), wv.len());
    let dg_want: f64 = ys.iter().zip(&wv).map(|(&a, &b)| a as f64 * b as f64).sum();
    assert!((f32s(grads.get(&b).unwrap())[0] - wv.iter().sum::<f32>()).abs() <= 1e-5);
    assert!((f32s(grads.get(&g).unwrap())[0] as f64 - dg_want).abs() <= 1e-3 * (1.0 + dg_want.abs()));
    assert!(f32s(grads.get(&x).unwrap()).iter().all(|d| d.is_finite() && d.abs() < 1e-13));
}

#[test]
fn grad_accumulator_on_gpu_matches_cpu() {
    let dev = gpu!();
    let rng = &mut Rng::seed(21);
    let shapes: [&[usize]; 3] = [&[8, 3, 3, 3], &[8], &[5, 7]];
    let params: Vec<Tensor> =
        shapes.iter().map(|s| Tensor::randn(*s, 0.0, 1.0, rng).requires_grad_()).collect();
    let dparams: Vec<Tensor> = params.iter().map(|p| to_gpu_leaf(p, dev)).collect();
    let passes: Vec<Vec<Tensor>> =
        (0..3).map(|_| shapes.iter().map(|s| Tensor::randn(*s, 0.0, 2.0, rng)).collect()).collect();
    for max_norm in [1e9, 5.0] {
        let (mut cpu, mut gpu) = (GradAccumulator::new(&params), GradAccumulator::new(&dparams));
        for gs in &passes {
            cpu.add(&dot_grads(&params, gs)).unwrap();
            gpu.add(&dot_grads(&dparams, gs)).unwrap();
        }
        let n = cpu.clip_grad_norm(max_norm).unwrap();
        gpu.clip_grad_norm(max_norm).unwrap();
        assert!(max_norm > 1e8 || n > max_norm);
        assert_eq!(params.len(), dparams.len());
        for (p, d) in params.iter().zip(&dparams) {
            let (c, g) = (cpu.grad(p).unwrap(), gpu.grad(d).unwrap());
            assert_eq!(g.device(), dev);
            close(g, c, 1e-5, 1e-5, &format!("grad, max_norm {max_norm}"));
        }
        let (cn, gn, gn2) = (
            cpu.global_norm().unwrap(),
            gpu.global_norm().unwrap(),
            global_grad_norm(&dparams, &gpu).unwrap(),
        );
        assert!((gn - cn).abs() <= 1e-4 * (1.0 + cn) && (gn2 - cn).abs() <= 1e-4 * (1.0 + cn));
    }

    let (mut owned_gpu, mut ref_gpu) = (GradAccumulator::new(&dparams), GradAccumulator::new(&dparams));
    let g0 = dot_grads(&dparams, &passes[0]);
    let orig_handle = g0.get(&dparams[0]).unwrap().clone();
    ref_gpu.add(&g0).unwrap();
    owned_gpu.add_owned(g0).unwrap();
    assert!(owned_gpu.grad(&dparams[0]).unwrap().same_storage(&orig_handle));
    let g1 = dot_grads(&dparams, &passes[1]);
    ref_gpu.add(&g1).unwrap();
    owned_gpu.add_owned(g1).unwrap();
    for d in &dparams {
        close(owned_gpu.grad(d).unwrap(), ref_gpu.grad(d).unwrap(), 1e-6, 1e-6, "add_owned gpu");
    }

    let dp = gpu_zeros(&[4], dev).requires_grad_();
    let mut eacc = GradAccumulator::new(std::slice::from_ref(&dp));
    let mut put = |vals: [f32; 4]| {
        eacc.zero();
        let mut g = Grads::default();
        g.insert(&dp, to_dev(&Tensor::from_slice(&vals, [4]).unwrap(), dev));
        eacc.add_owned(g).unwrap();
        eacc.global_norm().unwrap()
    };
    assert_eq!(put([0.0; 4]), 0.0);
    let tiny = f32::from_bits(1);
    let want_tiny = 2.0 * (tiny as f64);
    assert!((put([tiny; 4]) - want_tiny).abs() <= 1e-12 * want_tiny);
    let (want_max, got_max) = (2.0 * (f32::MAX as f64), put([f32::MAX; 4]));
    assert!(got_max.is_finite() && (got_max - want_max).abs() <= 1e-5 * want_max);
    assert_eq!(put([1.0, f32::INFINITY, 2.0, 3.0]), f64::INFINITY);
    assert!(put([1.0, f32::INFINITY, f32::NAN, 3.0]).is_nan());

    let dp2 = gpu_zeros(&[4], dev).requires_grad_();
    let shared_g = to_dev(&Tensor::from_slice(&[3.0f32, 0.0, 0.0, 0.0], [4]).unwrap(), dev);
    let mut shared_map = Grads::default();
    shared_map.insert(&dp, shared_g.clone());
    shared_map.insert(&dp2, shared_g);
    assert!((global_grad_norm(&[dp, dp2], &shared_map).unwrap() - 18.0f64.sqrt()).abs() <= 1e-6);
}

#[test]
fn running_stats_all_finite_on_gpu() {
    let dev = gpu!();
    let mut m = Sequential::new().push(BatchNorm2d::new(3)).push(BatchNorm2d::new(4));
    m.to_device(dev).unwrap();
    assert!(RunningStats::all_finite(&m).unwrap());
    let mut snap = RunningStats::capture_training(&m).unwrap();
    assert!(snap.len() == 4 && snap.all_finite_live().unwrap());
    let buf = m.named_buffers().into_iter().nth(3).unwrap().1;
    let write_buf = |vals: &[f32]| {
        let _g = no_grad();
        buf.copy_from(&to_dev(&Tensor::from_slice(vals, [4]).unwrap(), dev)).unwrap();
    };
    write_buf(&[1.5, 2.5, 3.5, 4.5]);
    snap.recapture().unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut v = f32s(&buf);
        v[1] = bad;
        write_buf(&v);
        assert!(!RunningStats::all_finite(&m).unwrap() && !snap.all_finite_live().unwrap(), "{bad}");
        snap.restore().unwrap();
        assert!(RunningStats::all_finite(&m).unwrap() && snap.all_finite_live().unwrap());
        assert_eq!(f32s(&buf), [1.5, 2.5, 3.5, 4.5]);
    }
    m.eval();
    assert!(RunningStats::all_finite_eval(&m).unwrap());
    {
        let _g = no_grad();
        buf.fill_assign(f32::INFINITY).unwrap();
    }
    assert!(!RunningStats::all_finite_eval(&m).unwrap());
}

#[test]
fn clip_reductions_match_tensor_ops() {
    use folo_core::backend::NormReduce;
    let dev = gpu!();
    let _g = no_grad();
    let rng = &mut Rng::seed(43);
    let sizes: Vec<usize> = (0..37).map(|i| [1, 255, 256, 257, 1000, 3, 40_000][i % 7] + i).collect();
    let xs: Vec<Tensor> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| to_dev(&Tensor::randn([n], 0.0, [1e-3, 1.0, 50.0][i % 3], rng), dev))
        .collect();
    let refs: Vec<&Tensor> = xs.iter().collect();
    let cat = |v: Vec<Tensor>| Tensor::cat(&v.iter().collect::<Vec<_>>(), 0).unwrap();

    let peak =
        Tensor::norm_partials_many(&refs, NormReduce::AbsMax, None).unwrap().unwrap().max_all().unwrap();
    let old = cat(xs.iter().map(|b| b.abs().unwrap().max_all().unwrap().reshape([1]).unwrap()).collect())
        .max_all()
        .unwrap();
    assert_eq!(f32s(&peak), f32s(&old), "peak");

    let h = peak.sqrt().unwrap().recip().unwrap();
    let parts = Tensor::norm_partials_many(&refs, NormReduce::ScaledSquares, Some(&h)).unwrap().unwrap();
    let p = parts.numel();
    assert_eq!(p, sizes.iter().map(|n| n.div_ceil(256)).sum::<usize>());
    let new = parts.sum_all().unwrap().item::<f32>().unwrap() as f64;
    let old = cat(xs
        .iter()
        .map(|b| {
            b.mul(&h).unwrap().mul(&h).unwrap().square().unwrap().sum_all().unwrap().reshape([1]).unwrap()
        })
        .collect())
    .sum_all()
    .unwrap()
    .item::<f32>()
    .unwrap() as f64;
    let hv = h.item::<f32>().unwrap();
    let exact: f64 = xs
        .iter()
        .flat_map(f32s)
        .map(|x| {
            let t = (x * hv) * hv;
            (t * t) as f64
        })
        .sum();
    let bound = (16 + p.div_ceil(256)) as f64 * f64::powi(2.0, -24) * exact;
    assert!((new - exact).abs() <= bound && (old - exact).abs() <= 4.0 * bound);

    let nan = to_dev(&Tensor::from_slice(&[1.0f32, f32::NAN, -3.0], [3]).unwrap(), dev);
    let parts = Tensor::norm_partials_many(&[&nan, &xs[0]], NormReduce::AbsMax, None).unwrap().unwrap();
    let want = cat(vec![nan.abs().unwrap().max_all().unwrap().reshape([1]).unwrap(), xs[0].abs().unwrap()])
        .max_all()
        .unwrap();
    assert_bits_eq(&parts.max_all().unwrap(), &want, "NaN peak");

    let (f1, f2) = (
        to_dev(&Tensor::from_slice(&[0.37f32], [1]).unwrap(), dev),
        to_dev(&Tensor::from_slice(&[1.9f32], [1]).unwrap(), dev),
    );
    let (a, b): (Vec<Tensor>, Vec<Tensor>) =
        xs.iter().map(|x| (x.mul_scalar(1.0).unwrap(), x.mul_scalar(1.0).unwrap())).unzip();
    for x in &a {
        x.mul_assign(&f1).unwrap();
        x.mul_assign(&f2).unwrap();
    }
    assert!(Tensor::scale_many_(&b.iter().collect::<Vec<_>>(), &f1, &f2).unwrap());
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(f32s(x), f32s(y), "scaled tensor {i}");
    }
    assert!(!Tensor::scale_many_(&[&b[0], &f1], &f1, &f2).unwrap());
}

#[test]
fn device_clip_over_many_buffers() {
    let dev = gpu!();
    let rng = &mut Rng::seed(44);
    let params: Vec<Tensor> =
        (0..40).map(|i| gpu_zeros(&[[3, 300, 1, 257][i % 4] + i], dev).requires_grad_()).collect();
    let gs: Vec<Tensor> =
        params.iter().map(|p| to_dev(&Tensor::randn(p.shape().clone(), 0.0, 1.0, rng), dev)).collect();
    let norm = |acc: &GradAccumulator| {
        params
            .iter()
            .map(|p| f32s(acc.grad(p).unwrap()).iter().map(|&x| (x as f64).powi(2)).sum::<f64>())
            .sum::<f64>()
            .sqrt()
    };
    for scale in [1e-3f32, 1.0] {
        let mut acc = GradAccumulator::new(&params);
        let scaled: Vec<Tensor> = gs.iter().map(|g| g.mul_scalar(scale).unwrap()).collect();
        acc.add(&dot_grads(&params, &scaled)).unwrap();
        let before: Vec<Vec<f32>> = params.iter().map(|p| f32s(acc.grad(p).unwrap())).collect();
        let n0 = norm(&acc);
        acc.clip_grad_norm(10.0).unwrap();
        if n0 <= 10.0 {
            assert_eq!(params.len(), before.len());
            for (p, b) in params.iter().zip(&before) {
                assert_eq!(&f32s(acc.grad(p).unwrap()), b, "unclipped gradient changed");
            }
        } else {
            assert!((norm(&acc) - 10.0).abs() < 1e-4);
        }
    }
}

#[test]
fn device_clip_survives_huge_finite_gradients() {
    let dev = gpu!();
    for vals in [[1e20f32, -2e20, 3e19, 0.0], [1e38, -1e38, 3e38, 2e38]] {
        let p = Tensor::zeros([4]).requires_grad_();
        let dp = to_gpu_leaf(&p, dev);
        let g = Tensor::from_slice(&vals, [4]).unwrap();
        let (mut cpu, mut gpu) =
            (GradAccumulator::new(std::slice::from_ref(&p)), GradAccumulator::new(std::slice::from_ref(&dp)));
        cpu.add(&dot_grads(std::slice::from_ref(&p), std::slice::from_ref(&g))).unwrap();
        gpu.add(&dot_grads(std::slice::from_ref(&dp), std::slice::from_ref(&g))).unwrap();
        cpu.clip_grad_norm(10.0).unwrap();
        gpu.clip_grad_norm(10.0).unwrap();
        let (c, d) = (cpu.grad(&p).unwrap(), gpu.grad(&dp).unwrap());
        close(d, c, 1e-5, 1e-5, "clipped huge gradient");
        let v = f32s(d);
        assert!((v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt() - 10.0).abs() < 1e-3, "{v:?}");
    }
}
