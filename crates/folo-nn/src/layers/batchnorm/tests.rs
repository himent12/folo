//! Unit tests for [`BatchNorm2d`], its fused CPU training kernel, and [`RunningStats`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};

use super::cpu::{ACT_NONE, ACT_RELU, ACT_SILU, FORCE_FALLBACK, train_cpu};
use super::{
    BN_EPS, BatchNorm2d, LiveFiniteCheck, RunningStats, is_bn_stats_update_enabled, no_bn_stats_update,
};
use crate::layers::container::Sequential;
use crate::layers::simple::Activation;
use crate::module::{Forward, Module, TensorKind};

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
}

fn weighted_grads(y: &Tensor, w: &Tensor, targets: [&Tensor; 3]) -> [Vec<u32>; 3] {
    let gr = y.mul(w).unwrap().sum_all().unwrap().backward().unwrap();
    targets.map(|t| bits(gr.get(t).unwrap()))
}

fn rand_case(dims: [usize; 4], seed: u64, mean: f32, std: f32) -> (Tensor, Tensor, Tensor, Tensor) {
    let mut rng = Rng::seed(seed);
    (
        Tensor::randn(dims, mean, std, &mut rng).requires_grad_(),
        Tensor::rand_uniform([dims[1]], 0.5, 1.5, &mut rng).requires_grad_(),
        Tensor::rand_uniform([dims[1]], -0.5, 0.5, &mut rng).requires_grad_(),
        Tensor::randn(dims, 0.0, 1.0, &mut rng),
    )
}

fn seed_bn(c: usize, seed: u64, with_running: bool) -> BatchNorm2d {
    let bn = BatchNorm2d::new(c);
    let mut r = Rng::seed(seed);
    let _g = no_grad();
    bn.weight.copy_from(&Tensor::rand_uniform([c], 0.5, 1.5, &mut r)).unwrap();
    bn.bias.copy_from(&Tensor::rand_uniform([c], -0.5, 0.5, &mut r)).unwrap();
    if with_running {
        bn.running_mean.copy_from(&Tensor::rand_uniform([c], -0.2, 0.2, &mut r)).unwrap();
        bn.running_var.copy_from(&Tensor::rand_uniform([c], 0.5, 1.5, &mut r)).unwrap();
    }
    bn
}

#[test]
fn fused_matches_composite() {
    let (x, g, b, w) = rand_case([3, 4, 5, 6], 9, 0.7, 2.0);
    let (y1, m1, v1) = train_cpu::<ACT_NONE>(&x, &g, &b, BN_EPS).unwrap();
    let mean = x.mean([0, 2, 3], true).unwrap();
    let diff = x.sub(&mean).unwrap();
    let var = diff.square().unwrap().mean([0, 2, 3], true).unwrap();
    let inv = var.add_scalar(BN_EPS as f32).unwrap().rsqrt().unwrap();
    let y2 = diff
        .mul(&inv.mul(&g.reshape([1, 4, 1, 1]).unwrap()).unwrap())
        .unwrap()
        .add(&b.reshape([1, 4, 1, 1]).unwrap())
        .unwrap();
    let near = |a: &Tensor, b: &Tensor, tol: f32| {
        let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
        assert_eq!(a.len(), b.len());
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst <= tol, "max diff {worst}");
    };
    near(&y1, &y2, 1e-5);
    near(&m1, &mean.reshape([4]).unwrap(), 1e-5);
    near(&v1, &var.reshape([4]).unwrap(), 1e-4);
    let (g1, g2) = (
        y1.mul(&w).unwrap().sum_all().unwrap().backward().unwrap(),
        y2.mul(&w).unwrap().sum_all().unwrap().backward().unwrap(),
    );
    for t in [&x, &g, &b] {
        near(g1.get(t).unwrap(), g2.get(t).unwrap(), 1e-4);
    }
}

#[test]
fn fused_activation_is_bitwise_bn_then_act() {
    for act in [Activation::Silu, Activation::Relu] {
        for dims in [[3, 4, 5, 6], [2, 3, 1, 13], [4, 2, 8, 8], [2, 3, 33, 17], [2, 128, 19, 17]] {
            let mut rng = Rng::seed(11);
            let x = Tensor::randn(dims, 0.3, 1.5, &mut rng).requires_grad_();
            let w = Tensor::randn(dims, 0.0, 1.0, &mut rng);
            let run = |fused: bool| {
                let bn = seed_bn(dims[1], 5, false);
                let y = if fused {
                    bn.forward_act(&x, act).unwrap()
                } else {
                    act.forward(&bn.forward(&x).unwrap()).unwrap()
                };
                (
                    bits(&y),
                    weighted_grads(&y, &w, [&x, &bn.weight, &bn.bias]),
                    bits(&bn.running_mean),
                    bits(&bn.running_var),
                )
            };
            assert_eq!(run(true), run(false), "{act:?} {dims:?}");
        }
    }
}

#[test]
fn one_pass_statistics_match_two_pass_reference() {
    type Case = ([usize; 4], fn(usize) -> f32);
    let cases: [Case; 10] = [
        ([3, 2, 7, 9], |i| 1.0e4 + ((i * 7919) % 101) as f32 * 1e-2),
        ([2, 2, 16, 20], |i| 1.0e7 + ((i * 7919) % 3) as f32),
        ([2, 3, 4, 4], |i| if i % 48 < 16 { 3.25 } else { ((i * 31) % 17) as f32 - 8.0 }),
        ([5, 2, 1, 1], |i| (i as f32 * 0.37).sin() * 100.0),
        ([2, 2, 30, 30], |i| if i % 900 == 0 { 1.0e6 } else { (i % 13) as f32 * 0.1 }),
        ([1, 1, 200, 200], |i| if i == 0 { 1.0e6 } else { 0.1 }),
        ([1, 1, 2, 2], |i| [1.0e16, -1.0e16, 1.0, 1.0][i]),
        ([1, 1, 1, 2], |i| [0.0, f32::INFINITY][i]),
        ([1, 1, 1, 2], |i| [0.0, f32::NAN][i]),
        ([2, 1, 3, 100], |i| if i == 150 { f32::INFINITY } else { i as f32 }),
    ];
    for (dims, f) in cases {
        let [nb, c, h, w] = dims;
        let hw = h * w;
        let data: Vec<f32> = (0..nb * c * hw).map(f).collect();
        let x = Tensor::from_vec(data.clone(), dims).unwrap();
        let (_, mean, var) =
            train_cpu::<ACT_NONE>(&x, &Tensor::ones([c]), &Tensor::zeros([c]), BN_EPS).unwrap();
        let (mean, var) = (mean.to_vec::<f32>().unwrap(), var.to_vec::<f32>().unwrap());
        for ch in 0..c {
            let planes = || (0..nb).map(|i| &data[(i * c + ch) * hw..(i * c + ch + 1) * hw]);
            let old_sum = |p: &[f32]| {
                let (mut acc, (chunks, rest)) = ([0f64; 8], p.as_chunks::<8>());
                for chunk in chunks {
                    for i in 0..8 {
                        acc[i] += chunk[i] as f64;
                    }
                }
                acc.iter().sum::<f64>() + rest.iter().map(|&v| v as f64).sum::<f64>()
            };
            let n = (nb * hw) as f64;
            let old_mean = (planes().map(old_sum).sum::<f64>() / n) as f32;
            assert_eq!(mean[ch].to_bits(), old_mean.to_bits(), "{dims:?} ch {ch}");
            let vals: Vec<f64> = planes().flatten().map(|&v| v as f64).collect();
            let m = vals.iter().sum::<f64>() / n;
            let v = vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
            let close =
                |got: f32, want: f64| (got as f64 - want).abs() <= 2.0 * f32::EPSILON as f64 * want.abs();
            assert!(
                close(var[ch], v) || (v == 0.0 && var[ch] == 0.0) || (v.is_nan() && var[ch].is_nan()),
                "{dims:?} ch {ch}"
            );
            if dims == [2, 2, 16, 20] {
                let naive = vals.iter().map(|x| x * x).sum::<f64>() / n - m * m;
                assert!(!close(naive as f32, v));
            }
        }
    }
    let stats = |dims: [usize; 4], data: Vec<f32>| {
        let (_, m, v) = train_cpu::<ACT_NONE>(
            &Tensor::from_vec(data, dims).unwrap(),
            &Tensor::ones([1]),
            &Tensor::zeros([1]),
            BN_EPS,
        )
        .unwrap();
        (m.to_vec::<f32>().unwrap()[0], v.to_vec::<f32>().unwrap()[0])
    };
    let mut data = vec![0.1f32; 1_000_000];
    data[0] = 1.0e6;
    let (n, k, r) = (1.0e6f64, 1.0e6f64, 0.1f32 as f64);
    let want = (k - r) * (k - r) * (n - 1.0) / (n * n);
    let (_, v) = stats([1, 1, 1000, 1000], data);
    assert!((v as f64 - want).abs() <= f32::EPSILON as f64 * want);
    assert_eq!(stats([1, 1, 2, 2], vec![1.0e16, -1.0e16, 1.0, 1.0]).0, 0.5);
    let (m, v) = stats([1, 1, 1, 2], vec![0.0, f32::INFINITY]);
    assert!(m == f32::INFINITY && v.is_nan());
    let (m, v) = stats([1, 1, 1, 2], vec![0.0, f32::NAN]);
    assert!(m.is_nan() && v.is_nan());
}

#[test]
fn avx2_and_fallback_are_bitwise_equal() {
    use std::sync::atomic::Ordering::SeqCst;
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_FALLBACK.store(false, SeqCst);
        }
    }
    for dims in [[3, 2, 1, 1], [2, 3, 5, 7], [2, 2, 16, 16], [1, 2, 17, 19], [2, 3, 33, 17], [2, 128, 19, 17]]
    {
        let (x, gamma, beta, w) = rand_case(dims, 13, 0.3, 1.5);
        let run = |fallback: bool| {
            let _reset = Reset;
            FORCE_FALLBACK.store(fallback, SeqCst);
            let (y, m, v) = train_cpu::<ACT_SILU>(&x, &gamma, &beta, BN_EPS).unwrap();
            (bits(&y), bits(&m), bits(&v), weighted_grads(&y, &w, [&x, &gamma, &beta]))
        };
        assert_eq!(run(false), run(true), "{dims:?}");
    }
}

#[test]
fn channel_par_matches_plane_par_bitwise() {
    let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let p8 = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for dims in [[2, 16, 19, 17], [1, 16, 17, 15]] {
        let (x, gamma, beta, w) = rand_case(dims, 29, 0.2, 1.4);
        let eval = |pool: &rayon::ThreadPool, act: u8| {
            pool.install(|| {
                let (y, m, v) = match act {
                    ACT_SILU => train_cpu::<ACT_SILU>(&x, &gamma, &beta, BN_EPS).unwrap(),
                    ACT_RELU => train_cpu::<ACT_RELU>(&x, &gamma, &beta, BN_EPS).unwrap(),
                    _ => train_cpu::<ACT_NONE>(&x, &gamma, &beta, BN_EPS).unwrap(),
                };
                (bits(&y), bits(&m), bits(&v), weighted_grads(&y, &w, [&x, &gamma, &beta]))
            })
        };
        for act in [ACT_NONE, ACT_SILU, ACT_RELU] {
            assert_eq!(eval(&p1, act), eval(&p8, act), "{dims:?} act={act}");
        }
    }
}

#[test]
fn running_stats_recapture_and_capture_training() {
    let (bn_train, bn_eval) = (BatchNorm2d::new(4), BatchNorm2d::new(4));
    bn_eval.eval();
    let model = Sequential::new().push_named("train_bn", bn_train).push_named("eval_bn", bn_eval);
    let bufs = |m: &Sequential| {
        m.named_buffers().iter().map(|(_, t)| t.to_vec::<f32>().unwrap()).collect::<Vec<_>>()
    };
    let fill = |t: &Tensor, v: f32| {
        let _g = no_grad();
        t.fill_assign(v).unwrap();
    };

    assert_eq!(RunningStats::capture(&model).unwrap().len(), 4);
    let mut active = RunningStats::capture_training(&model).unwrap();
    assert_eq!((active.len(), active.is_empty()), (2, false));
    assert!(
        active.all_finite_live().unwrap()
            && matches!(active.prepare_live_finite_check().unwrap(), LiveFiniteCheck::Ready(true))
    );

    model.forward(&Tensor::randn([2, 4, 4, 4], 0.5, 1.5, &mut Rng::seed(7))).unwrap();
    assert!(
        active.all_finite_live().unwrap()
            && matches!(active.prepare_live_finite_check().unwrap(), LiveFiniteCheck::Ready(true))
    );
    let after_step1 = bufs(&model);

    active.recapture().unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        model.forward(&Tensor::full([2, 4, 4, 4], bad)).unwrap();
        assert!(
            !active.all_finite_live().unwrap()
                && matches!(active.prepare_live_finite_check().unwrap(), LiveFiniteCheck::Ready(false))
        );
        assert!(!RunningStats::all_finite(&model).unwrap());
        active.restore().unwrap();
        assert!(
            active.all_finite_live().unwrap()
                && matches!(active.prepare_live_finite_check().unwrap(), LiveFiniteCheck::Ready(true))
        );
        assert_eq!(bufs(&model), after_step1, "restore after {bad}");
    }

    model.eval();
    assert!(RunningStats::all_finite_eval(&model).unwrap());
    let mut frozen = RunningStats::capture_training(&model).unwrap();
    assert!(frozen.is_empty());
    assert_eq!(frozen.len(), 0);
    frozen.recapture().unwrap();
    frozen.restore().unwrap();
    assert!(frozen.all_finite_live().unwrap());
    let (_, buf) = model.named_buffers().into_iter().nth(3).unwrap();
    fill(&buf, f32::INFINITY);
    assert!(!RunningStats::all_finite_eval(&model).unwrap());
    fill(&buf, 1.0);
    assert!(RunningStats::all_finite_eval(&model).unwrap());

    struct BufOnly(Tensor);
    impl Module for BufOnly {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("buf", &self.0, TensorKind::Buffer);
        }
    }
    let m = BufOnly(Tensor::full([3], 1.5));
    let mut snap = RunningStats::capture(&m).unwrap();
    {
        let _g = no_grad();
        m.0.to_dtype_(DType::F16).unwrap();
    }
    fill(&m.0, 2.5);
    snap.recapture().unwrap();
    fill(&m.0, 9.0);
    snap.restore().unwrap();
    assert_eq!(m.0.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(), [2.5; 3]);
}

#[test]
fn no_bn_stats_update_preserves_train_forward_and_skips_running_stats() {
    assert!(is_bn_stats_update_enabled());
    {
        let _outer = no_bn_stats_update();
        assert!(!is_bn_stats_update_enabled());
        {
            let _inner = no_bn_stats_update();
            assert!(!is_bn_stats_update_enabled());
        }
        assert!(!is_bn_stats_update_enabled());
    }
    assert!(is_bn_stats_update_enabled());
    assert!(
        std::panic::catch_unwind(|| {
            let _g = no_bn_stats_update();
            assert!(!is_bn_stats_update_enabled());
            panic!("simulated unwind");
        })
        .is_err()
    );
    assert!(is_bn_stats_update_enabled());

    for act in [Activation::Identity, Activation::Silu, Activation::Relu] {
        let mut rng = Rng::seed(42);
        let x1 = Tensor::randn([2, 6, 5, 5], 1.3, 2.2, &mut rng).requires_grad_();
        let (x2, w) = (x1.detach().requires_grad_(), Tensor::randn([2, 6, 5, 5], 0.0, 1.0, &mut rng));
        let (bn_ref, bn_guard) = (BatchNorm2d::new(6), BatchNorm2d::new(6));
        let (init_rm, init_rv) = (bits(&bn_guard.running_mean), bits(&bn_guard.running_var));

        let y_ref = bn_ref.forward_act(&x1, act).unwrap();
        let g_ref = weighted_grads(&y_ref, &w, [&x1, &bn_ref.weight, &bn_ref.bias]);
        let (y_guard, g_guard) = {
            let _no_stats = no_bn_stats_update();
            let y = bn_guard.forward_act(&x2, act).unwrap();
            (y.clone(), weighted_grads(&y, &w, [&x2, &bn_guard.weight, &bn_guard.bias]))
        };
        assert_eq!((bits(&y_guard), g_guard), (bits(&y_ref), g_ref), "{act:?}");
        assert_eq!((bits(&bn_guard.running_mean), bits(&bn_guard.running_var)), (init_rm.clone(), init_rv));
        assert_ne!(bits(&bn_ref.running_mean), init_rm);

        bn_guard.forward_act(&x2, act).unwrap();
        assert_eq!(
            (bits(&bn_guard.running_mean), bits(&bn_guard.running_var)),
            (bits(&bn_ref.running_mean), bits(&bn_ref.running_var))
        );
    }
}

#[test]
fn f16_input_with_f32_master_params_eval_and_train() {
    let x_f32 = Tensor::randn([2, 3, 2, 4], 0.4, 1.2, &mut Rng::seed(77))
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let g_up_f32 = Tensor::full([2, 3, 2, 4], 8192.0f32);
    let g_up_f16 = g_up_f32.to_dtype(DType::F16).unwrap();

    for (training, act) in
        [(false, Activation::Identity), (true, Activation::Identity), (true, Activation::Silu)]
    {
        let mk_bn = || {
            let bn = seed_bn(3, 88, true);
            if !training {
                bn.eval();
            }
            bn
        };
        let (bn16, bn32) = (mk_bn(), mk_bn());
        let (x16, x32) =
            (x_f32.to_dtype(DType::F16).unwrap().detach().requires_grad_(), x_f32.detach().requires_grad_());
        let (y16, y32) = (bn16.forward_act(&x16, act).unwrap(), bn32.forward_act(&x32, act).unwrap());
        assert_eq!(y16.dtype(), DType::F16, "training={training} {act:?}");
        let (y16v, y32v) =
            (y16.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(), y32.to_vec::<f32>().unwrap());
        assert_eq!(y16v.len(), y32v.len());
        for (i, (&a, &b)) in y16v.iter().zip(&y32v).enumerate() {
            assert!((a - b).abs() <= 2e-3 + 2e-3 * b.abs(), "y[{i}]: {a} vs {b}");
        }
        assert_eq!((bn16.running_mean.dtype(), bn16.running_var.dtype()), (DType::F32, DType::F32));
        assert_eq!(bn16.running_mean.to_vec::<f32>().unwrap(), bn32.running_mean.to_vec::<f32>().unwrap());
        assert_eq!(bn16.running_var.to_vec::<f32>().unwrap(), bn32.running_var.to_vec::<f32>().unwrap());

        let (g16, g32) = (y16.backward_with(&g_up_f16).unwrap(), y32.backward_with(&g_up_f32).unwrap());
        let (dw16, db16, dx16) =
            (g16.get(&bn16.weight).unwrap(), g16.get(&bn16.bias).unwrap(), g16.get(&x16).unwrap());
        assert_eq!((dw16.dtype(), db16.dtype(), dx16.dtype()), (DType::F32, DType::F32, DType::F16));
        assert!(dw16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        assert!(db16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(dw16.to_vec::<f32>().unwrap(), g32.get(&bn32.weight).unwrap().to_vec::<f32>().unwrap());
        assert_eq!(db16.to_vec::<f32>().unwrap(), g32.get(&bn32.bias).unwrap().to_vec::<f32>().unwrap());
        if act == Activation::Identity {
            assert_eq!(db16.to_vec::<f32>().unwrap(), vec![131_072.0; 3]);
        }
    }
}
