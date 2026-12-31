//! folo-nn on the GPU: moving modules/optimizers/EMAs, fused train-mode BatchNorm and Conv+BN+act inference,
//! multi-tensor optimizer/clipping kernels, and MuSGD's fused Muon step (`muon.rs`, `optim.rs`).
//!
//! Skips early when no hardware adapter is available (or on software adapters unless `FOLO_GPU_TEST_SOFTWARE=1`).

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Grads, Tensor, no_grad};
use folo_nn::optim::*;
use folo_nn::*;

#[path = "../common/mod.rs"]
mod common;

pub(crate) use common::{
    assert_all_finite, assert_bits_eq, close_or_nan_tol, close_tol as close, f32s, gpu, gpu_zeros, grads_map,
    paired_grads, randomize_bn, to_dev, to_gpu_leaf,
};

macro_rules! gpu {
    () => {
        match gpu() {
            Some(d) => d,
            None => return,
        }
    };
}

mod checkpoint;
mod lora;
mod muon;
mod optim;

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

pub(crate) fn assert_all_kernels_registered() {
    assert_eq!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry(), Vec::<String>::new());
}

fn dot_grads(ps: &[Tensor], gs: &[Tensor]) -> Grads {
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
fn device_movement_and_training_steps_match_cpu() {
    let dev = gpu!();
    let t = Tensor::randn([4, 5], 0.0, 1.0, &mut Rng::seed(1)).requires_grad_();
    let view = t.narrow(1, 1, 2).unwrap();
    let (id, before) = (t.id(), f32s(&t));
    let y = t.mul(&t).unwrap().sum_all().unwrap();
    t.to_device_(dev).unwrap();
    assert_eq!(
        (t.device(), view.device(), t.id(), t.requires_grad(), t.is_leaf()),
        (dev, dev, id, true, true)
    );
    assert_eq!((f32s(&t), f32s(&view)), (before.clone(), f32s(&t.narrow(1, 1, 2).unwrap())));
    assert!(matches!(y.backward(), Err(CoreError::ModifiedInPlace { .. })));
    assert!(t.mul_scalar(2.0).unwrap().to_device_(Device::Cpu).is_err());
    assert_eq!(t.square().unwrap().sum_all().unwrap().backward().unwrap().get(&t).unwrap().device(), dev);
    t.to_device_(Device::Cpu).unwrap();
    assert_eq!((t.device(), t.id(), f32s(&t)), (Device::Cpu, id, before));
    let i = Tensor::arange_i64(-3, 5);
    i.to_device_(dev).unwrap();
    assert_eq!(i.to_vec::<i64>().unwrap(), (-3..5).collect::<Vec<_>>());

    let mut net = Net::new(3);
    net.a.bn.as_ref().unwrap().running_mean.copy_from(&Tensor::full([8], 0.25)).unwrap();
    net.eval();
    let before_nt = net.named_tensors();
    let vals: Vec<Vec<f32>> = before_nt.iter().map(|t| f32s(&t.tensor)).collect();
    net.to_device(dev).unwrap();
    for ((b, a), v) in before_nt.iter().zip(net.named_tensors()).zip(&vals) {
        assert_eq!(
            (&a.name, a.kind, a.tensor.id(), a.tensor.device(), a.tensor.requires_grad()),
            (&b.name, b.kind, b.tensor.id(), dev, a.kind == TensorKind::Parameter)
        );
        assert_eq!(&f32s(&a.tensor), v, "{}", a.name);
    }
    assert!(!net.is_training());
    let ema_dev = ModelEma::new(Net::new(8), &net).unwrap();
    for (e, m) in ema_dev.module().named_tensors().iter().zip(net.named_tensors()) {
        assert_eq!((e.tensor.device(), f32s(&e.tensor)), (dev, f32s(&m.tensor)));
    }
    net.to_device(Device::Cpu).unwrap();
    for (nt, v) in net.named_tensors().iter().zip(&vals) {
        assert_eq!((nt.tensor.device(), &f32s(&nt.tensor)), (Device::Cpu, v));
    }

    // Full training steps (SGD, AdamW, MuSgd + EMA) match CPU.
    let x = Tensor::rand_uniform([2, 3, 16, 16], -1.0, 1.0, &mut Rng::seed(4));
    let xg = to_dev(&x, dev);
    for kind in [OptimKind::Sgd, OptimKind::AdamW, OptimKind::MuSgd] {
        let make = || {
            let n = Net::new(5);
            let sg = StandardGroups::from_module(&n);
            let opt: Box<dyn Optimizer> = match kind {
                OptimKind::AdamW => Box::new(AdamW::new(sg.into_groups(1e-3, 0.9, 5e-4)).unwrap()),
                OptimKind::Sgd => Box::new(Sgd::new(sg.into_groups(0.05, 0.9, 5e-4)).unwrap()),
                OptimKind::MuSgd => Box::new(
                    MuSgd::new(sg.into_boosted_groups(0.05, 0.9, 5e-4, |k| k.starts_with("head."), 3.0))
                        .unwrap(),
                ),
            };
            let ema = ModelEma::with_params(Net::new(6), &n, 0.9, 2.0).unwrap();
            (n, opt, ema)
        };
        let step = |n: &Net, o: &mut Box<dyn Optimizer>, e: &mut ModelEma<Net>, inp: &Tensor| {
            let out = n.forward(inp);
            let loss = out.square().unwrap().mean_all().unwrap().add(&out.mean_all().unwrap()).unwrap();
            o.step(&loss.backward().unwrap()).unwrap();
            e.update(n).unwrap();
        };
        let ((cpu, mut co, mut ce), (mut gn, mut go, mut ge)) = (make(), make());
        for _ in 0..2 {
            step(&cpu, &mut co, &mut ce, &x);
            step(&gn, &mut go, &mut ge, &x);
        }
        gn.to_device(dev).unwrap();
        go.to_device(dev).unwrap();
        ge.to_device(dev).unwrap();
        assert!(go.state_tensors().unwrap().iter().all(|(_, t)| t.device() == dev));
        for _ in 0..3 {
            step(&cpu, &mut co, &mut ce, &x);
            step(&gn, &mut go, &mut ge, &xg);
        }
        let what = kind.as_str();
        close_named(&gn.named_tensors(), &cpu.named_tensors(), dev, 2e-4, 2e-3, what);
        for ((n, c), (_, g)) in co.state_tensors().unwrap().iter().zip(&go.state_tensors().unwrap()) {
            close(g, c, 2e-4, 2e-3, &format!("{what} {n}"));
        }
        close_named(&ge.module().named_tensors(), &ce.module().named_tensors(), dev, 2e-4, 2e-3, what);
    }
    assert_all_kernels_registered();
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

fn check_bn_bwd(y: &Tensor, want: &Tensor, w: &Tensor, leaves: [&Tensor; 3], tol: f32, what: &str) {
    let g1 = y.mul(w).unwrap().sum_all().unwrap().backward().unwrap();
    let g2 = want.mul(w).unwrap().sum_all().unwrap().backward().unwrap();
    for t in leaves {
        close(g1.get(t).unwrap(), g2.get(t).unwrap(), tol, tol * 5.0, what);
    }
}

#[test]
fn fused_batch_norm_and_conv_bn_act_parity() {
    let dev = gpu!();
    for (i, &(shape, act)) in [
        (&[3usize, 5, 7, 6][..], Activation::Silu),
        (&[2, 4, 8, 8], Activation::Identity),
        (&[4, 6, 48, 40], Activation::Relu),
        (&[2, 3, 5, 5], Activation::Hardswish),
    ]
    .iter()
    .enumerate()
    {
        let rng = &mut Rng::seed(10 + i as u64);
        let c = shape[1];
        let x = to_gpu_leaf(&Tensor::randn(shape, 0.7, 2.0, rng), dev);
        let g = to_gpu_leaf(&Tensor::rand_uniform([c], 0.5, 1.5, rng), dev);
        let b = to_gpu_leaf(&Tensor::rand_uniform([c], -0.5, 0.5, rng), dev);
        let rm = to_dev(&Tensor::rand_uniform([c], -0.2, 0.2, rng), dev);
        let rv = to_dev(&Tensor::rand_uniform([c], 0.5, 1.5, rng), dev);
        let (rm0, rv0, eps, mom) = (f32s(&rm), f32s(&rv), 1e-3, 0.1);
        let bn = BatchNorm2d::from_tensors(g.clone(), b.clone(), rm.clone(), rv.clone(), eps, mom).unwrap();
        let y = bn.forward_act(&x, act).unwrap();
        if act != Activation::Hardswish {
            assert_eq!(y.grad_fn_name(), Some("batch_norm2d_act"), "case {i}");
            assert_eq!(y.storage_ref_count(), 1, "case {i}: the graph must not pin the output");
        }
        let want = act.forward(&composite_bn(&x, &g, &b, eps)).unwrap();
        close(&y, &want, 2e-5, 2e-5, &format!("bn {i}"));
        check_bn_bwd(&y, &want, &to_dev(&Tensor::randn(shape, 0.0, 1.0, rng), dev), [&x, &g, &b], 2e-4, "bn");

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
            assert!((rm_got[ch] as f64 - em).abs() <= 1e-5 + 1e-5 * em.abs());
            assert!((rv_got[ch] as f64 - ev).abs() <= 1e-5 + 1e-4 * ev.abs());
        }
    }

    // Without running stats + large mean/constant/huge (1e20 ± 1e15) + finite-diff grad check.
    let rng = &mut Rng::seed(41);
    let (x, g, b) = (
        Tensor::randn([2, 3, 5, 3], 1.0, 3.0, rng),
        Tensor::rand_uniform([3], 0.5, 1.5, rng),
        Tensor::rand_uniform([3], -0.5, 0.5, rng),
    );
    let (xg, gg, bg) = (to_dev(&x, dev), to_dev(&g, dev), to_dev(&b, dev));
    let out = xg.batch_norm_act_train(&gg, &bg, 1e-3, None, None).unwrap().expect("fused");
    close(&out.y, &composite_bn(&x, &g, &b, 1e-3), 2e-5, 2e-5, "no_running");
    let (dx, dw, db) = xg
        .batch_norm_act_train_backward(&xg.ones_like().unwrap(), &gg, &bg, &out.mean, &out.invstd, None)
        .unwrap()
        .expect("fused");
    close(&db, &Tensor::full([3], 30.0), 1e-4, 1e-5, "db");
    close(&dw, &Tensor::zeros([3]), 1e-4, 0.0, "dw");
    close(&dx, &Tensor::zeros([2, 3, 5, 3]), 1e-5, 0.0, "dx");

    for v in [1e6f32, 1e30] {
        let out = to_dev(&Tensor::full([2, 1, 2, 2], v), dev)
            .batch_norm_act_train(&to_dev(&Tensor::ones([1]), dev), &gpu_zeros(&[1], dev), 1e-3, None, None)
            .unwrap()
            .expect("fused");
        assert_eq!(f32s(&out.y), vec![0.0; 8]);
    }
    let xs: Vec<f32> = (0..8).map(|i| if i % 2 == 0 { 1e20 + 1e15 } else { 1e20 - 1e15 }).collect();
    let mean = xs.iter().map(|&a| a as f64).sum::<f64>() / 8.0;
    let var = xs.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / 8.0;
    let (xh, gh, bh) = (
        to_gpu_leaf(&Tensor::from_vec(xs.clone(), [2, 1, 2, 2]).unwrap(), dev),
        to_gpu_leaf(&Tensor::ones([1]), dev),
        to_gpu_leaf(&Tensor::zeros([1]), dev),
    );
    let rvh = to_dev(&Tensor::ones([1]), dev);
    let yh = BatchNorm2d::from_tensors(gh.clone(), bh.clone(), gpu_zeros(&[1], dev), rvh.clone(), 1e-3, 0.5)
        .unwrap()
        .forward_act(&xh, Activation::Identity)
        .unwrap();
    let ys = f32s(&yh);
    for (i, (&yv, &xv)) in ys.iter().zip(&xs).enumerate() {
        assert!((yv as f64 - (xv as f64 - mean) / (var + 1e-3).sqrt()).abs() <= 1e-3, "huge y[{i}]");
    }
    let rv_want = 0.5 + 0.5 * var * 8.0 / 7.0;
    assert!((f32s(&rvh)[0] as f64 - rv_want).abs() <= 1e-3 * rv_want);
    let wh = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, -0.5], [2, 1, 2, 2]).unwrap();
    let g_h = yh.mul(&to_dev(&wh, dev)).unwrap().sum_all().unwrap().backward().unwrap();
    assert!(f32s(g_h.get(&xh).unwrap()).iter().all(|d| d.is_finite() && d.abs() < 1e-13));
    let wv = f32s(&wh);
    let db_want: f32 = wv.iter().sum();
    let dg_want: f32 = wv.iter().zip(&ys).map(|(w, y)| w * y).sum();
    assert!((f32s(g_h.get(&bh).unwrap())[0] - db_want).abs() < 1e-3);
    assert!((f32s(g_h.get(&gh).unwrap())[0] - dg_want).abs() < 1e-2);

    // Ordinary large-mean (1000 ± 0.5) SiLU forward/backward vs CPU reference.
    let x1k = Tensor::from_vec(
        (0..8).map(|i| 1000.0f32 + if i % 2 == 0 { 0.5 } else { -0.5 }).collect(),
        [2, 1, 2, 2],
    )
    .unwrap();
    let (g1k, b1k) =
        (Tensor::from_slice(&[1.3f32], [1]).unwrap(), Tensor::from_slice(&[-0.2f32], [1]).unwrap());
    let run_1k = |d: Device| {
        let (x, g, b) = (to_gpu_leaf(&x1k, d), to_gpu_leaf(&g1k, d), to_gpu_leaf(&b1k, d));
        let y = BatchNorm2d::from_tensors(
            g.clone(),
            b.clone(),
            gpu_zeros(&[1], d),
            to_dev(&Tensor::ones([1]), d),
            1e-3,
            0.1,
        )
        .unwrap()
        .forward_act(&x, Activation::Silu)
        .unwrap();
        let gr = y.mul(&to_dev(&wh, d)).unwrap().sum_all().unwrap().backward().unwrap();
        (y, gr.get(&x).unwrap().clone(), gr.get(&g).unwrap().clone(), gr.get(&b).unwrap().clone())
    };
    let ((yc, dxc, dgc, dbc), (yg, dxg, dgg, dbg)) = (run_1k(Device::Cpu), run_1k(dev));
    for (got, want, tag) in [(&yg, &yc, "y"), (&dxg, &dxc, "dx"), (&dgg, &dgc, "dg"), (&dbg, &dbc, "db")] {
        close(got, want, 1e-4, 1e-4, &format!("1000 silu {tag}"));
    }

    let inputs = [
        Tensor::randn([2, 3, 5, 4], 0.3, 1.5, rng),
        Tensor::rand_uniform([3], 0.5, 1.5, rng),
        Tensor::rand_uniform([3], -0.5, 0.5, rng),
    ];
    grad_check_with(
        |v| {
            let bn = BatchNorm2d::from_tensors(
                v[1].to_device(dev)?,
                v[2].to_device(dev)?,
                gpu_zeros(&[3], dev),
                to_dev(&Tensor::ones([3]), dev),
                1e-3,
                0.03,
            )
            .map_err(|e| CoreError::Autograd(e.to_string()))?;
            let y = bn
                .forward_act(&v[0].to_device(dev)?, Activation::Silu)
                .map_err(|e| CoreError::Autograd(e.to_string()))?;
            y.to_device(Device::Cpu)
        },
        &inputs,
        &GradCheck { eps: 1e-2, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 7 },
    )
    .unwrap();

    // ConvBnAct inference parity (folded, composite w/ grad, fused).
    for (i, &(c1, c2, k, s, groups, act)) in [
        (8, 16, 3, 1, 1, Activation::Silu),
        (16, 16, 3, 2, 16, Activation::Silu),
        (8, 12, 1, 1, 1, Activation::Identity),
    ]
    .iter()
    .enumerate()
    {
        let r = &mut Rng::seed(30 + i as u64);
        let mut m = ConvBnAct::new(c1, c2, k, s, groups, act, r);
        randomize_bn(m.bn.as_ref().unwrap(), c2, r);
        m.eval();
        let x = Tensor::randn([2, c1, 13, 11], 0.0, 1.0, r);
        let want = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        m.to_device(dev).unwrap();
        let xg = to_dev(&x, dev);
        {
            let _g = no_grad();
            close(&m.forward(&xg).unwrap(), &want, 1e-4, 1e-4, "folded");
        }
        let y = m.forward(&xg).unwrap();
        close(&y, &want, 1e-4, 1e-4, "composite");
        assert!(y.sum_all().unwrap().backward().unwrap().get(&m.bn.as_ref().unwrap().weight).is_some());
        m.fuse_().unwrap();
        assert_eq!(m.conv.weight.device(), dev);
        let _g = no_grad();
        close(&m.forward(&xg).unwrap(), &want, 1e-4, 1e-4, "fused");
    }
}

#[test]
fn fused_optimizer_and_multi_tensor_kernels() {
    use folo_core::backend::OptimStep;
    let dev = gpu!();
    let rng = &mut Rng::seed(40);
    let p0 = Tensor::randn([3, 7, 13], 0.0, 1.0, rng);
    let grads: Vec<Tensor> = (0..3).map(|_| Tensor::randn([3, 7, 13], 0.0, 0.5, rng)).collect();
    for (what, is_adam, mom, wd, nesterov) in [
        ("sgd plain", false, 0.0, 0.0, false),
        ("sgd decay", false, 0.0, 1e-2, false),
        ("sgd mom", false, 0.9, 0.0, false),
        ("sgd nest+wd", false, 0.937, 5e-4, true),
        ("adamw", true, 0.9, 0.0, false),
        ("adamw wd", true, 0.9, 0.05, false),
    ] {
        let run = |d: Device| {
            let p = to_gpu_leaf(&Tensor::from_vec(f32s(&p0), p0.shape().clone()).unwrap(), d);
            let g = ParamGroup::new("g", vec![("p".into(), p.clone())])
                .lr(0.01)
                .momentum(mom)
                .weight_decay(wd)
                .nesterov(nesterov);
            let mut opt: Box<dyn Optimizer> = if is_adam {
                Box::new(AdamW::new(vec![g]).unwrap())
            } else {
                Box::new(Sgd::new(vec![g]).unwrap())
            };
            for gr in &grads {
                opt.step(&dot_grads(std::slice::from_ref(&p), std::slice::from_ref(gr))).unwrap();
            }
            (p, opt.state_tensors().unwrap())
        };
        let ((pc, sc), (pg, sg)) = (run(Device::Cpu), run(dev));
        close(&pg, &pc, 1e-6, 1e-5, what);
        for ((n, c), (_, g)) in sc.iter().zip(&sg) {
            close(g, c, 1e-6, 1e-5, &format!("{what} {n}"));
        }
    }

    // Multi-tensor updates match single-tensor updates across SGD, AdamW, Axpby, views, and unscale_check_many_.
    let sizes: Vec<usize> = (0..25).map(|i| [1, 255, 256, 257, 1000, 3, 4099][i % 7] + i).collect();
    let make = |r: &mut Rng| {
        sizes.iter().map(|&n| to_dev(&Tensor::randn([n], 0.0, 1.0, r), dev)).collect::<Vec<_>>()
    };
    let copy = |ts: &[Tensor]| ts.iter().map(|t| t.mul_scalar(1.0).unwrap()).collect::<Vec<_>>();
    let (p0, g, s0) = (make(rng), make(rng), make(rng));
    let s1: Vec<Tensor> = make(rng).into_iter().map(|t| t.abs().unwrap()).collect();
    for (step, ns) in [
        (OptimStep::Sgd { lr: 0.01, momentum: 0.0, weight_decay: 5e-4, nesterov: false }, 0),
        (OptimStep::Sgd { lr: 0.01, momentum: 0.937, weight_decay: 5e-4, nesterov: true }, 1),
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
    ] {
        let mk_s = || {
            let (c0, c1) = (copy(&s0), copy(&s1));
            (0..sizes.len())
                .map(|i| [&c0[i], &c1[i]].into_iter().take(ns).cloned().collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let ((pa, sa), (pb, sb)) = ((copy(&p0), mk_s()), (copy(&p0), mk_s()));
        for i in 0..sizes.len() {
            assert!(pa[i].optimizer_step_(&g[i], &sa[i].iter().collect::<Vec<_>>(), &step).unwrap());
        }
        let ss: Vec<Vec<&Tensor>> = sb.iter().map(|s| s.iter().collect()).collect();
        assert!(
            Tensor::optimizer_step_many_(
                &pb.iter().collect::<Vec<_>>(),
                &g.iter().collect::<Vec<_>>(),
                &ss,
                &step
            )
            .unwrap()
        );
        for i in 0..sizes.len() {
            assert_eq!(f32s(&pa[i]), f32s(&pb[i]), "{step:?}[{i}]");
            for (a, b) in sa[i].iter().zip(&sb[i]) {
                assert_eq!(f32s(a), f32s(b), "{step:?} state {i}");
            }
        }
    }
    let (none, axpby) = (vec![Vec::new(); 2], OptimStep::Axpby { a: 1.0, b: 1.0 });
    assert!(!Tensor::optimizer_step_many_(&[&p0[0], &p0[0]], &[&g[0], &g[1]], &none, &axpby).unwrap());
    assert!(!Tensor::optimizer_step_many_(&[&p0[0], &p0[1]], &[&g[0], &p0[0]], &none, &axpby).unwrap());

    // Strided views + unscale_check_many_.
    let stacked = to_dev(&Tensor::randn([5, 4, 33], 0.0, 1.0, rng), dev);
    let views: Vec<Tensor> =
        (0..5).map(|i| stacked.narrow(0, i, 1).unwrap().reshape([4, 3, 11]).unwrap()).collect();
    let base: Vec<Tensor> = (0..5).map(|_| to_dev(&Tensor::randn([4, 3, 11], 0.0, 1.0, rng), dev)).collect();
    let (pa, pb) = (copy(&base), copy(&base));
    let step = OptimStep::Axpby { a: 1.0, b: -0.002 };
    assert!(
        Tensor::optimizer_step_many_(
            &pb.iter().collect::<Vec<_>>(),
            &views.iter().collect::<Vec<_>>(),
            &vec![Vec::new(); 5],
            &step
        )
        .unwrap()
    );
    for ((a, b), v) in pa.iter().zip(&pb).zip(&views) {
        a.add_scaled_assign(v, -0.002).unwrap();
        assert_eq!(f32s(a), f32s(b));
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
fn grad_accumulator_running_stats_and_clip_reductions_on_gpu() {
    use folo_core::backend::NormReduce;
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
        for (p, d) in params.iter().zip(&dparams) {
            assert_eq!(gpu.grad(d).unwrap().device(), dev);
            close(gpu.grad(d).unwrap(), cpu.grad(p).unwrap(), 1e-5, 1e-5, "acc clip");
        }
        let (cn, gn, gn2) = (
            cpu.global_norm().unwrap(),
            gpu.global_norm().unwrap(),
            global_grad_norm(&dparams, &gpu).unwrap(),
        );
        assert!((gn - cn).abs() <= 1e-4 * (1.0 + cn) && (gn2 - cn).abs() <= 1e-4 * (1.0 + cn));
    }

    // add_owned adopts GPU storage without copy on pass 1 and matches add on pass 2.
    let (mut owned, mut ref_acc) = (GradAccumulator::new(&dparams), GradAccumulator::new(&dparams));
    let g0 = dot_grads(&dparams, &passes[0]);
    let orig = g0.get(&dparams[0]).unwrap().clone();
    ref_acc.add(&g0).unwrap();
    owned.add_owned(g0).unwrap();
    assert!(owned.grad(&dparams[0]).unwrap().same_storage(&orig));
    let g1 = dot_grads(&dparams, &passes[1]);
    ref_acc.add(&g1).unwrap();
    owned.add_owned(g1).unwrap();
    for d in &dparams {
        close(owned.grad(d).unwrap(), ref_acc.grad(d).unwrap(), 1e-6, 1e-6, "add_owned");
    }

    // Extreme global norms (0, subnormal, f32::MAX, +Inf, NaN, aliased).
    let dp = gpu_zeros(&[4], dev).requires_grad_();
    let mut eacc = GradAccumulator::new(std::slice::from_ref(&dp));
    let mut put = |vals: [f32; 4]| {
        eacc.zero();
        let mut g = Grads::default();
        g.insert(&dp, to_dev(&Tensor::from_slice(&vals, [4]).unwrap(), dev));
        eacc.add_owned(g).unwrap();
        eacc.global_norm().unwrap()
    };
    let tiny = f32::from_bits(1);
    assert_eq!(put([0.0; 4]), 0.0);
    assert!((put([tiny; 4]) - 2.0 * tiny as f64).abs() <= 1e-12 * 2.0 * tiny as f64);
    let got_max = put([f32::MAX; 4]);
    assert!(got_max.is_finite() && (got_max - 2.0 * f32::MAX as f64).abs() <= 1e-5 * 2.0 * f32::MAX as f64);
    assert_eq!(put([1.0, f32::INFINITY, 2.0, 3.0]), f64::INFINITY);
    assert!(put([1.0, f32::INFINITY, f32::NAN, 3.0]).is_nan());
    let dp2 = gpu_zeros(&[4], dev).requires_grad_();
    let sg = to_dev(&Tensor::from_slice(&[3.0f32, 0.0, 0.0, 0.0], [4]).unwrap(), dev);
    let mut sm = Grads::default();
    sm.insert(&dp, sg.clone());
    sm.insert(&dp2, sg);
    assert!((global_grad_norm(&[dp, dp2], &sm).unwrap() - 18.0f64.sqrt()).abs() <= 1e-6);

    // RunningStats all_finite / capture_training / restore / eval on GPU.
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
        write_buf(&[1.5, bad, 3.5, 4.5]);
        assert!(!RunningStats::all_finite(&m).unwrap() && !snap.all_finite_live().unwrap());
        snap.restore().unwrap();
        assert!(RunningStats::all_finite(&m).unwrap() && f32s(&buf) == [1.5, 2.5, 3.5, 4.5]);
    }
    m.eval();
    assert!(RunningStats::all_finite_eval(&m).unwrap());
    {
        let _g = no_grad();
        buf.fill_assign(f32::INFINITY).unwrap();
    }
    assert!(!RunningStats::all_finite_eval(&m).unwrap());

    // norm_partials_many (AbsMax, ScaledSquares, NaN), scale_many_, and huge-finite clip.
    {
        let _g = no_grad();
        let sizes: Vec<usize> = (0..25).map(|i| [1, 255, 256, 257, 1000, 3, 40_000][i % 7] + i).collect();
        let xs: Vec<Tensor> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| to_dev(&Tensor::randn([n], 0.0, [1e-3, 1.0, 50.0][i % 3], rng), dev))
            .collect();
        let refs: Vec<&Tensor> = xs.iter().collect();
        let peak =
            Tensor::norm_partials_many(&refs, NormReduce::AbsMax, None).unwrap().unwrap().max_all().unwrap();
        let want_peak = xs.iter().flat_map(f32s).map(f32::abs).fold(0.0f32, f32::max);
        assert_eq!(peak.item::<f32>().unwrap(), want_peak);
        let h = peak.sqrt().unwrap().recip().unwrap();
        let parts = Tensor::norm_partials_many(&refs, NormReduce::ScaledSquares, Some(&h)).unwrap().unwrap();
        let p = parts.numel();
        assert_eq!(p, sizes.iter().map(|n| n.div_ceil(256)).sum::<usize>());
        let hv = h.item::<f32>().unwrap();
        let exact: f64 = xs.iter().flat_map(f32s).map(|x| ((x * hv) * hv).powi(2) as f64).sum();
        assert!(
            (parts.sum_all().unwrap().item::<f32>().unwrap() as f64 - exact).abs()
                <= (16 + p.div_ceil(256)) as f64 * f64::powi(2.0, -24) * exact
        );

        let nan = to_dev(&Tensor::from_slice(&[1.0f32, f32::NAN, -3.0], [3]).unwrap(), dev);
        assert!(
            Tensor::norm_partials_many(&[&nan, &xs[0]], NormReduce::AbsMax, None)
                .unwrap()
                .unwrap()
                .max_all()
                .unwrap()
                .item::<f32>()
                .unwrap()
                .is_nan()
        );

        let (f1, f2) = (to_dev(&Tensor::full([1], 0.37), dev), to_dev(&Tensor::full([1], 1.9), dev));
        let (a, b): (Vec<Tensor>, Vec<Tensor>) =
            xs.iter().map(|x| (x.mul_scalar(1.0).unwrap(), x.mul_scalar(1.0).unwrap())).unzip();
        assert!(Tensor::scale_many_(&b.iter().collect::<Vec<_>>(), &f1, &f2).unwrap());
        for (x, y) in a.iter().zip(&b) {
            x.mul_assign(&f1).unwrap();
            x.mul_assign(&f2).unwrap();
            assert_eq!(f32s(x), f32s(y));
        }
        assert!(!Tensor::scale_many_(&[&b[0], &f1], &f1, &f2).unwrap());
    }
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
        close(gpu.grad(&dp).unwrap(), cpu.grad(&p).unwrap(), 1e-5, 1e-5, "huge clip");
    }
}

#[test]
fn fused_batch_norm_checks_what_its_backward_reads() {
    let dev = gpu!();
    let rng = &mut Rng::seed(734);
    for act in [Activation::Identity, Activation::Silu, Activation::Relu] {
        let x = to_gpu_leaf(&Tensor::randn([2, 4, 5, 5], 0.3, 1.5, rng), dev);
        let mut bn = BatchNorm2d::new(4);
        randomize_bn(&bn, 4, rng);
        bn.to_device(dev).unwrap();
        let seed = to_dev(&Tensor::randn([2, 4, 5, 5], 0.0, 1.0, rng), dev);
        let zero = |t: &Tensor| folo_core::with_no_grad(|| t.fill_assign(0.0)).unwrap();

        let y = bn.forward_act(&x, act).unwrap();
        assert_eq!(y.grad_fn_name(), Some("batch_norm2d_act"), "{act:?}");
        let want = y.backward_with(&seed).unwrap();
        zero(&y);
        let got = y.backward_with(&seed).unwrap();
        for t in [&x, &bn.weight, &bn.bias] {
            assert_bits_eq(got.get(t).unwrap(), want.get(t).unwrap(), &format!("{act:?}: output written"));
        }
        // Unlike the CPU kernel, this one reads the scale and shift again.
        for (name, t) in [("weight", &bn.weight), ("bias", &bn.bias), ("input", &x)] {
            let y = bn.forward_act(&x, act).unwrap();
            zero(t);
            let err = y.backward_with(&seed).unwrap_err();
            assert!(
                matches!(err, CoreError::ModifiedInPlace { op: "batch_norm2d_act", .. }),
                "{act:?} {name}: {err}"
            );
        }
    }
}

/// `Linear` under autocast as the graph of separate ops its one node replaces.
fn amp_linear_composite(l: &Linear, x: &Tensor) -> folo_core::Result<Tensor> {
    let (o, i) = l.weight.dims2()?;
    let mut dims = x.dims().to_vec();
    *dims.last_mut().unwrap() = o;
    let mut y = x.reshape([x.numel() / i, i])?.matmul(&l.weight.t()?)?;
    match &l.bias {
        Some(b) if b.dtype() == DType::F16 => y = y.add(b)?,
        Some(b) => {
            let out = folo_core::with_no_grad(|| y.add(&b.to_dtype(DType::F16)?))?;
            let (gy, gb) = (y.requires_grad(), b.requires_grad());
            y = Tensor::custom_op("bias", &[&y, b], out, move |g| {
                let sum = gb.then(|| g.reduce_sum_as([0], false, DType::F32)).transpose()?;
                Ok(vec![gy.then(|| g.clone()), sum])
            })?;
        }
        None => {}
    }
    y.reshape(dims)
}

#[test]
fn autocast_linear_with_frozen_computed_and_native_f16_operands() {
    let dev = gpu!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let mut rng = Rng::seed(739);
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Params {
        Leaves,
        Computed,
        NativeF16,
    }
    for params in [Params::Leaves, Params::Computed, Params::NativeF16] {
        // Which of input, weight and bias are frozen.
        for frozen in 0..7 {
            let dtype = if params == Params::NativeF16 { DType::F16 } else { DType::F32 };
            let [x, w, b] = [(0, vec![2, 5, 16]), (1, vec![12, 16]), (2, vec![12])].map(|(bit, dims)| {
                let t = to_dev(&Tensor::randn(dims, 0.0, 1.0, &mut rng), dev);
                let t = if bit == 0 { t } else { t.to_dtype(dtype).unwrap() };
                t.set_requires_grad(frozen >> bit & 1 == 0);
                t
            });
            let run = |f: &dyn Fn(&Linear, &Tensor) -> Tensor| {
                let _amp = folo_core::autocast();
                let of = |t: &Tensor| match params {
                    Params::Computed => t.mul_scalar(1.5).unwrap(),
                    _ => t.clone(),
                };
                let l = Linear::from_tensors(of(&w), Some(of(&b))).unwrap();
                // The layer runs twice, so every gradient of a parameter is a sum.
                f(&l, &x).add(&f(&l, &x.silu().unwrap())).unwrap()
            };
            let what = format!("{params:?}, frozen {frozen:03b}");
            let y = run(&|l, x| l.forward(x).unwrap());
            let want_y = run(&|l, x| amp_linear_composite(l, x).unwrap());
            assert_eq!(y.dtype(), DType::F16, "{what}");
            assert_bits_eq(&y, &want_y, &what);
            let seed =
                to_dev(&Tensor::randn(y.dims(), 0.0, 1.0, &mut rng), dev).to_dtype(DType::F16).unwrap();
            let (got, want) = (y.backward_with(&seed).unwrap(), want_y.backward_with(&seed).unwrap());
            assert_eq!(got.len(), want.len(), "{what}");
            for t in [&x, &w, &b] {
                assert_eq!(got.get(t).is_some(), t.requires_grad(), "{what}: {:?}", t.dims());
                if let Some(g) = got.get(t) {
                    assert_eq!(g.dtype(), t.dtype(), "{what}: {:?}", t.dims());
                    assert_bits_eq(g, want.get(t).unwrap(), &format!("{what}: {:?}", t.dims()));
                }
            }

            // One call on its own takes an F32 seed for its F16 output, whatever dtype its parameters have.
            let _amp = folo_core::autocast();
            let y = Linear::from_tensors(w.clone(), Some(b.clone())).unwrap().forward(&x).unwrap();
            let seed = to_dev(&Tensor::randn(y.dims(), 0.0, 1.0, &mut rng), dev);
            let narrow = y.backward_with(&seed.to_dtype(DType::F16).unwrap()).unwrap();
            let wide = y.backward_with(&seed).unwrap();
            assert_eq!(wide.len(), narrow.len(), "{what}");
            for t in [&x, &w, &b].into_iter().filter(|t| t.requires_grad()) {
                let (g, n) = (wide.get(t).unwrap(), narrow.get(t).unwrap());
                assert_eq!(g.dtype(), t.dtype(), "{what}: F32 seed");
                close(g, n, 2e-2, 2e-2, &format!("{what}: F32 seed"));
            }
        }
    }

    // Without autocast the product is F32, and an operand that F16 cannot hold survives an F16 seed.
    let x = to_gpu_leaf(&Tensor::ones([1, 1]), dev);
    let l = Linear::from_tensors(to_gpu_leaf(&Tensor::full([1, 1], 65536.0), dev), None).unwrap();
    let seed = to_dev(&Tensor::ones([1, 1]), dev).to_dtype(DType::F16).unwrap();
    let grads = l.forward(&x).unwrap().backward_with(&seed).unwrap();
    assert_eq!(
        (f32s(grads.get(&x).unwrap()), f32s(grads.get(&l.weight).unwrap())),
        (vec![65536.0], vec![1.0])
    );
    assert_all_kernels_registered();
}

#[test]
fn autocast_linear_matches_the_composite_bit_for_bit() {
    let dev = gpu!();
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let mut rng = Rng::seed(735);
    for (has_bias, dims) in [(true, vec![2, 9, 32]), (false, vec![2, 9, 32]), (true, vec![18, 32])] {
        let mut l = Linear::new(32, 24, has_bias, &mut rng);
        l.to_device(dev).unwrap();
        for x_dtype in [DType::F32, DType::F16] {
            let leaf = to_gpu_leaf(&Tensor::randn(dims.clone(), 0.0, 1.0, &mut rng), dev);
            let run = |f: &dyn Fn(&Tensor) -> Tensor, seed_dtype: DType| {
                let _amp = folo_core::autocast();
                let y = f(&leaf.to_dtype(x_dtype).unwrap());
                assert_eq!(y.dtype(), DType::F16);
                let g = y.backward_with(&y.detach().to_dtype(seed_dtype).unwrap()).unwrap();
                (y, g)
            };
            let what = format!("bias {has_bias} {dims:?} {x_dtype}");
            let linear = |x: &Tensor| l.forward(x).unwrap();
            let (y, got) = run(&linear, DType::F16);
            let (want_y, want) = run(&|x| amp_linear_composite(&l, x).unwrap(), DType::F16);
            assert_bits_eq(&y, &want_y, &what);
            // The composite's last `reshape` turns down an F32 seed for its F16 output; the one node takes it.
            let (_, seeded_f32) = run(&linear, DType::F32);
            assert_eq!((got.len(), seeded_f32.len()), (want.len(), want.len()), "{what}");
            for t in [Some(&leaf), Some(&l.weight), l.bias.as_ref()].into_iter().flatten() {
                let (g, w, s) = (got.get(t).unwrap(), want.get(t).unwrap(), seeded_f32.get(t).unwrap());
                assert_eq!((g.dtype(), s.dtype()), (w.dtype(), w.dtype()), "{what}");
                assert_bits_eq(g, w, &what);
                close(s, w, 2e-2, 2e-2, &what);
            }
        }
    }
    assert_all_kernels_registered();
}
