//! ModelEma hand-computed values, bit-exact 100-step parity, aliasing, and thread-count determinism.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::*;

use crate::{VecModule, bits, close, f32s, in_threads};

#[test]
fn ema_values() {
    let live = Conv2d::from_tensors(
        Conv2dConfig::new(1, 1, 1),
        Tensor::full([1, 1, 1, 1], 2.0).requires_grad_(),
        Some(Tensor::zeros([1]).requires_grad_()),
    )
    .unwrap();
    let shadow = Conv2d::from_tensors(
        Conv2dConfig::new(1, 1, 1),
        Tensor::zeros([1, 1, 1, 1]),
        Some(Tensor::zeros([1])),
    )
    .unwrap();
    let mut ema = ModelEma::new(shadow, &live).unwrap();
    assert_eq!(f32s(&ema.module().weight), [2.0]);
    assert!(!ema.module().weight.requires_grad());
    let d = |u: f64| 0.9999 * (1.0 - (-u / 2000.0).exp());
    assert!((d(1.0) - 4.99825e-4).abs() < 1e-9);
    let mut want = 2.0f64;
    for (u, v) in [(1.0, 4.0f32), (2.0, 6.0)] {
        {
            let _g = no_grad();
            live.weight.fill_assign(v).unwrap();
        }
        ema.update(&live).unwrap();
        want = d(u) * want + (1.0 - d(u)) * v as f64;
        close(&f32s(&ema.module().weight), &[want], 1e-6);
    }
    assert_eq!(ema.updates(), 2);
    let bn = BatchNorm2d::new(2);
    let mut e2 = ModelEma::new(BatchNorm2d::new(2), &bn).unwrap();
    bn.forward(&Tensor::full([2, 2, 2, 2], 3.0)).unwrap();
    e2.update(&bn).unwrap();
    close(&f32s(&e2.module().running_mean), &[(1.0 - d(1.0)) * (0.03 * 3.0); 2], 1e-6);
}

struct EmaMixedNet {
    seq: Sequential,
    list: ModuleList<Conv2d>,
    big: Tensor,
    odd: Tensor,
    int_buf: Tensor,
}

impl EmaMixedNet {
    fn new(rng: &mut Rng) -> Self {
        EmaMixedNet {
            seq: Sequential::new()
                .push_named("stem", ConvBnAct::new(3, 17, 3, 1, 1, Activation::Silu, rng))
                .push_named("bn", BatchNorm2d::new(17)),
            list: ModuleList::new(vec![
                Conv2d::new(Conv2dConfig::new(17, 31, 3), rng),
                Conv2d::new(Conv2dConfig::new(31, 33, 1), rng),
            ]),
            big: Tensor::randn([65_573], 0.0, 1.0, rng).requires_grad_(),
            odd: Tensor::randn([39], 0.0, 1.0, rng).requires_grad_(),
            int_buf: Tensor::zeros_with([4], DType::I64, Device::Cpu).unwrap(),
        }
    }
}

impl Module for EmaMixedNet {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("big", &self.big, TensorKind::Parameter);
        f("odd", &self.odd, TensorKind::Parameter);
        f("int_buf", &self.int_buf, TensorKind::Buffer);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("seq", &self.seq);
        f("", &self.list);
    }
}

fn tracked_tensors(m: &dyn Module) -> Vec<(String, Tensor)> {
    m.named_tensors()
        .into_iter()
        .filter(|t| t.kind == TensorKind::Parameter || t.tensor.dtype() == DType::F32)
        .map(|t| (t.name, t.tensor))
        .collect()
}

fn perturb_tracked(m: &dyn Module, rng: &mut Rng) {
    let _g = no_grad();
    for (_, t) in tracked_tensors(m) {
        t.add_assign(&Tensor::randn(t.shape().clone(), 0.0, 0.05, rng)).unwrap();
    }
}

fn tracked_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    tracked_tensors(m).into_iter().map(|(n, t)| (n, bits(&t))).collect()
}

#[test]
fn ema_bit_exact_100_steps_and_resume_reset() {
    let mut rng = Rng::seed(42);
    let live = EmaMixedNet::new(&mut rng);
    let mut ema = ModelEma::with_params(EmaMixedNet::new(&mut rng), &live, 0.999, 50.0).unwrap();
    let mut ref_state: Vec<Vec<f32>> = tracked_tensors(&live).into_iter().map(|(_, t)| f32s(&t)).collect();

    let x = Tensor::randn([2, 3, 4, 4], 0.0, 1.0, &mut rng);
    for step in 1..=100u64 {
        perturb_tracked(&live, &mut rng);
        if step % 25 == 0 {
            let _ = live.seq.forward(&x).unwrap();
        }
        ema.update(&live).unwrap();
        let d = 0.999 * (1.0 - (-(step as f64) / 50.0).exp());
        let (d32, w) = (d as f32, (1.0 - d) as f32);
        let cur = tracked_tensors(&live);
        assert_eq!(ref_state.len(), cur.len());
        for (e, (_, m)) in ref_state.iter_mut().zip(cur) {
            let mv = f32s(&m);
            assert_eq!(e.len(), mv.len());
            for (ev, m_el) in e.iter_mut().zip(mv) {
                *ev = *ev * d32 + m_el * w;
            }
        }
    }
    assert_eq!(ema.updates(), 100);
    let got_all = tracked_bits(ema.module());
    assert_eq!(got_all.len(), ref_state.len());
    for ((name, got), want) in got_all.iter().zip(&ref_state) {
        assert_eq!(got, &want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "tensor `{name}` diverged");
    }

    let saved: std::collections::HashMap<String, Tensor> = ema
        .ema_tensors()
        .into_iter()
        .map(|(n, t)| (n, Tensor::from_vec(f32s(&t), t.shape().clone()).unwrap()))
        .collect();
    let mut ema_b = ModelEma::with_params(EmaMixedNet::new(&mut rng), &live, 0.5, 5.0).unwrap();
    ema_b.restore(&saved, ema.updates(), ema.contract()).unwrap();
    assert_eq!(tracked_bits(ema.module()), tracked_bits(ema_b.module()));
    for _ in 0..15 {
        perturb_tracked(&live, &mut rng);
        ema.update(&live).unwrap();
        ema_b.update(&live).unwrap();
    }
    assert_eq!(tracked_bits(ema.module()), tracked_bits(ema_b.module()));

    ema.reset(&live).unwrap();
    assert_eq!(ema.updates(), 0);
    let mut fresh = ModelEma::with_params(EmaMixedNet::new(&mut rng), &live, 0.999, 50.0).unwrap();
    for _ in 0..5 {
        perturb_tracked(&live, &mut rng);
        ema.update(&live).unwrap();
        fresh.update(&live).unwrap();
    }
    assert_eq!(tracked_bits(ema.module()), tracked_bits(fresh.module()));
}

#[test]
fn ema_mismatches_non_contiguous_aliasing_and_thread_determinism() {
    let live = VecModule::single("weight", Tensor::full([4], 2.0).requires_grad_());
    let mut ema = ModelEma::new(VecModule::single("weight", Tensor::zeros([4])), &live).unwrap();
    ema.update(&live).unwrap();
    let before = tracked_bits(ema.module());
    assert!(ema.update(&VecModule::single("other", Tensor::full([4], 9.0))).is_err());
    assert!(ema.update(&VecModule::single("weight", Tensor::full([5], 9.0))).is_err());
    assert!(
        ema.update(&VecModule::single(
            "weight",
            Tensor::full_with([4], 9.0, DType::F16, Device::Cpu).unwrap()
        ))
        .is_err()
    );
    assert!(ema.update(&Sequential::new()).is_err());
    assert_eq!((ema.updates(), tracked_bits(ema.module())), (1, before));

    let base_live = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
    let mut ema_nc = ModelEma::with_params(
        VecModule::single("w", Tensor::zeros([3, 2]).t().unwrap()),
        &VecModule::single("w", base_live.clone()),
        0.9,
        10.0,
    )
    .unwrap();
    let mut ema_c = ModelEma::with_params(
        VecModule::single("w", Tensor::zeros([2, 3])),
        &VecModule::single("w", base_live.clone()),
        0.9,
        10.0,
    )
    .unwrap();
    {
        let _g = no_grad();
        base_live.add_assign(&Tensor::full([2, 3], 1.5)).unwrap();
    }
    ema_nc.update(&VecModule::single("w", base_live.clone())).unwrap();
    ema_c.update(&VecModule::single("w", base_live)).unwrap();
    assert_eq!(tracked_bits(ema_nc.module()), tracked_bits(ema_c.module()));

    let src_t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]).unwrap().t().unwrap();
    let src_c = Tensor::from_vec(f32s(&src_t), [2, 3]).unwrap();
    let mk_s = || {
        ModelEma::with_params(
            VecModule::single("w", Tensor::zeros([2, 3])),
            &VecModule::single("w", Tensor::full([2, 3], 2.0)),
            0.9,
            10.0,
        )
        .unwrap()
    };
    let (mut s_nc, mut s_c) = (mk_s(), mk_s());
    s_nc.update(&VecModule::single("w", src_t)).unwrap();
    s_c.update(&VecModule::single("w", src_c)).unwrap();
    assert_eq!(tracked_bits(s_nc.module()), tracked_bits(s_c.module()));

    let mut rng = Rng::seed(99);
    let m_live = EmaMixedNet::new(&mut rng);
    let mut e1 = ModelEma::with_params(EmaMixedNet::new(&mut rng), &m_live, 0.99, 10.0).unwrap();
    let mut e4 = ModelEma::with_params(EmaMixedNet::new(&mut rng), &m_live, 0.99, 10.0).unwrap();
    perturb_tracked(&m_live, &mut rng);
    in_threads(1, || e1.update(&m_live).unwrap());
    in_threads(4, || e4.update(&m_live).unwrap());
    assert_eq!(tracked_bits(e1.module()), tracked_bits(e4.module()));

    let pair = |a: Tensor, b: Tensor| VecModule::params([("a", a), ("b", b)]);
    let w0 = Tensor::from_slice(&[2.0f32, 4.0, 6.0, 8.0], [2, 2]).unwrap();
    let mut ema_al = ModelEma::with_params(
        pair(Tensor::zeros([2, 2]), Tensor::zeros([2, 2])),
        &pair(w0.clone(), w0),
        0.5,
        1.0,
    )
    .unwrap();
    let (d32, w) = (ema_al.decay_at(1) as f32, (1.0 - ema_al.decay_at(1)) as f32);
    let alias_src = pair(ema_al.module().0[0].1.detach(), ema_al.module().0[1].1.t().unwrap());
    ema_al.update(&alias_src).unwrap();
    assert_eq!(
        bits(&ema_al.module().0[0].1),
        [2.0f32, 4.0, 6.0, 8.0].iter().map(|&v| (v * d32 + v * w).to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        bits(&ema_al.module().0[1].1),
        [2.0f32, 4.0, 6.0, 8.0]
            .iter()
            .zip([2.0f32, 6.0, 4.0, 8.0])
            .map(|(&e, m)| (e * d32 + m * w).to_bits())
            .collect::<Vec<_>>()
    );

    let n = 65_552;
    let mut ema_cross = ModelEma::with_params(
        pair(Tensor::zeros([n]), Tensor::zeros([n])),
        &pair(Tensor::full([n], 1.0), Tensor::full([n], 3.0)),
        0.8,
        2.0,
    )
    .unwrap();
    let crossed = pair(ema_cross.module().0[1].1.clone(), ema_cross.module().0[0].1.clone());
    let (d1_32, w1) = (ema_cross.decay_at(1) as f32, (1.0 - ema_cross.decay_at(1)) as f32);
    ema_cross.update(&crossed).unwrap();
    let a_want = 1.0f32 * d1_32 + 3.0f32 * w1;
    let b_want = 3.0f32 * d1_32 + a_want * w1;
    assert_eq!(
        (f32s(&ema_cross.module().0[0].1)[0].to_bits(), f32s(&ema_cross.module().0[1].1)[0].to_bits()),
        (a_want.to_bits(), b_want.to_bits())
    );

    let tied_w = Tensor::full([n], 2.0);
    let mut ema_tied = ModelEma::with_params(
        pair(tied_w.clone(), tied_w),
        &pair(Tensor::full([n], 2.0), Tensor::full([n], 2.0)),
        0.8,
        2.0,
    )
    .unwrap();
    ema_tied.update(&pair(Tensor::full([n], 5.0), Tensor::full([n], 9.0))).unwrap();
    assert_eq!(
        f32s(&ema_tied.module().0[0].1)[0].to_bits(),
        ((2.0f32 * d1_32 + 5.0f32 * w1) * d1_32 + 9.0f32 * w1).to_bits()
    );

    let with_buf = |w: Tensor, b: Tensor| {
        VecModule(vec![("w".into(), w, TensorKind::Parameter), ("buf".into(), b, TensorKind::Buffer)])
    };
    let live_b = with_buf(Tensor::full([4], 1.0), Tensor::full([4], 2.0));
    let mut ema_b = ModelEma::new(with_buf(Tensor::zeros([4]), Tensor::zeros([4])), &live_b).unwrap();
    assert_eq!(ema_b.ema_tensors().len(), 2);
    live_b.0[1].1.to_dtype_(DType::F16).unwrap();
    ema_b.module().0[1].1.to_dtype_(DType::F16).unwrap();
    assert_eq!(ema_b.ema_tensors().len(), 1);
    ema_b.update(&live_b).unwrap();
}

#[test]
fn ema_over_1024_tensors_parallel_and_cross_alias_safe() {
    let count = 1050usize;
    let make = |val: f32| {
        VecModule::params((0..count).map(|i| {
            (format!("p{i}"), Tensor::full([if i == 0 { 40_000 } else { 4 }], val + (i as f32) * 1e-3))
        }))
    };
    let live = make(1.0);
    let mut ema = ModelEma::with_params(make(0.0), &live, 0.9, 10.0).unwrap();
    let updated_live = make(3.0);
    ema.update(&updated_live).unwrap();
    let (d32, w) = (ema.decay_at(1) as f32, (1.0 - ema.decay_at(1)) as f32);
    for i in [0, 1, 512, count - 1] {
        let want = (1.0 + (i as f32) * 1e-3) * d32 + (3.0 + (i as f32) * 1e-3) * w;
        assert_eq!(f32s(&ema.module().0[i].1)[0].to_bits(), want.to_bits());
    }
    let mut crossed_ts = updated_live.0.clone();
    crossed_ts[1].1 = ema.module().0[2].1.clone();
    crossed_ts[2].1 = ema.module().0[1].1.clone();
    let (prev1, prev2) = (f32s(&ema.module().0[1].1)[0], f32s(&ema.module().0[2].1)[0]);
    ema.update(&VecModule(crossed_ts)).unwrap();
    let (d2_32, w2) = (ema.decay_at(2) as f32, (1.0 - ema.decay_at(2)) as f32);
    let want1 = prev1 * d2_32 + prev2 * w2;
    let want2 = prev2 * d2_32 + want1 * w2;
    assert_eq!(
        (f32s(&ema.module().0[1].1)[0].to_bits(), f32s(&ema.module().0[2].1)[0].to_bits()),
        (want1.to_bits(), want2.to_bits())
    );
}
