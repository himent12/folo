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
    assert_eq!((f32s(&ema.module().weight), ema.module().weight.requires_grad()), (vec![2.0], false));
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
        for (e, (_, m)) in ref_state.iter_mut().zip(tracked_tensors(&live)) {
            for (ev, m_el) in e.iter_mut().zip(f32s(&m)) {
                *ev = *ev * d32 + m_el * w;
            }
        }
    }
    assert_eq!(ema.updates(), 100);
    for ((name, got), want) in tracked_bits(ema.module()).iter().zip(&ref_state) {
        assert_eq!(got, &want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "`{name}` diverged");
    }

    let saved: std::collections::HashMap<String, Tensor> = ema
        .ema_tensors()
        .into_iter()
        .map(|(n, t)| (n, Tensor::from_vec(f32s(&t), t.shape().clone()).unwrap()))
        .collect();
    let mut ema_b = ModelEma::with_params(EmaMixedNet::new(&mut rng), &live, 0.5, 5.0).unwrap();
    ema_b.restore(&saved, ema.updates(), ema.contract()).unwrap();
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
fn ema_mismatches_non_contiguous_aliasing_and_parallel_safety() {
    let live = VecModule::single("weight", Tensor::full([4], 2.0).requires_grad_());
    let mut ema = ModelEma::new(VecModule::single("weight", Tensor::zeros([4])), &live).unwrap();
    ema.update(&live).unwrap();
    let before = tracked_bits(ema.module());
    for bad in [
        VecModule::single("other", Tensor::full([4], 9.0)),
        VecModule::single("weight", Tensor::full([5], 9.0)),
        VecModule::single("weight", Tensor::full_with([4], 9.0, DType::F16, Device::Cpu).unwrap()),
    ] {
        assert!(ema.update(&bad).is_err());
    }
    assert!(ema.update(&Sequential::new()).is_err());
    assert_eq!((ema.updates(), tracked_bits(ema.module())), (1, before));

    // Non-contiguous EMA & non-contiguous source match contiguous bitwise.
    let base = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
    let mut ema_nc = ModelEma::with_params(
        VecModule::single("w", Tensor::zeros([3, 2]).t().unwrap()),
        &VecModule::single("w", base.clone()),
        0.9,
        10.0,
    )
    .unwrap();
    let mut ema_c = ModelEma::with_params(
        VecModule::single("w", Tensor::zeros([2, 3])),
        &VecModule::single("w", base.clone()),
        0.9,
        10.0,
    )
    .unwrap();
    {
        let _g = no_grad();
        base.add_assign(&Tensor::full([2, 3], 1.5)).unwrap();
    }
    ema_nc.update(&VecModule::single("w", base.clone())).unwrap();
    ema_c.update(&VecModule::single("w", base)).unwrap();
    assert_eq!(tracked_bits(ema_nc.module()), tracked_bits(ema_c.module()));

    let src_t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]).unwrap().t().unwrap();
    let (mut s_nc, mut s_c) = (
        ModelEma::with_params(
            VecModule::single("w", Tensor::zeros([2, 3])),
            &VecModule::single("w", Tensor::full([2, 3], 2.0)),
            0.9,
            10.0,
        )
        .unwrap(),
        ModelEma::with_params(
            VecModule::single("w", Tensor::zeros([2, 3])),
            &VecModule::single("w", Tensor::full([2, 3], 2.0)),
            0.9,
            10.0,
        )
        .unwrap(),
    );
    s_nc.update(&VecModule::single("w", src_t.clone())).unwrap();
    s_c.update(&VecModule::single("w", Tensor::from_vec(f32s(&src_t), [2, 3]).unwrap())).unwrap();
    assert_eq!(tracked_bits(s_nc.module()), tracked_bits(s_c.module()));

    // Thread-count determinism.
    let mut rng = Rng::seed(99);
    let ml = EmaMixedNet::new(&mut rng);
    let (mut e1, mut e4) = (
        ModelEma::with_params(EmaMixedNet::new(&mut rng), &ml, 0.99, 10.0).unwrap(),
        ModelEma::with_params(EmaMixedNet::new(&mut rng), &ml, 0.99, 10.0).unwrap(),
    );
    perturb_tracked(&ml, &mut rng);
    in_threads(1, || e1.update(&ml).unwrap());
    in_threads(4, || e4.update(&ml).unwrap());
    assert_eq!(tracked_bits(e1.module()), tracked_bits(e4.module()));

    // Self-alias, transposed alias, cross-alias, tied storage, and F16 buffer skipping.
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
    let (d1, w1) = (ema_cross.decay_at(1) as f32, (1.0 - ema_cross.decay_at(1)) as f32);
    let crossed = pair(ema_cross.module().0[1].1.clone(), ema_cross.module().0[0].1.clone());
    ema_cross.update(&crossed).unwrap();
    let aw = 1.0f32 * d1 + 3.0f32 * w1;
    assert_eq!(
        (f32s(&ema_cross.module().0[0].1)[0].to_bits(), f32s(&ema_cross.module().0[1].1)[0].to_bits()),
        (aw.to_bits(), (3.0f32 * d1 + aw * w1).to_bits())
    );

    let tied = Tensor::full([n], 2.0);
    let mut ema_tied = ModelEma::with_params(
        pair(tied.clone(), tied),
        &pair(Tensor::full([n], 2.0), Tensor::full([n], 2.0)),
        0.8,
        2.0,
    )
    .unwrap();
    ema_tied.update(&pair(Tensor::full([n], 5.0), Tensor::full([n], 9.0))).unwrap();
    assert_eq!(
        f32s(&ema_tied.module().0[0].1)[0].to_bits(),
        ((2.0f32 * d1 + 5.0f32 * w1) * d1 + 9.0f32 * w1).to_bits()
    );

    let with_buf = |w: Tensor, b: Tensor| {
        VecModule(vec![("w".into(), w, TensorKind::Parameter), ("buf".into(), b, TensorKind::Buffer)])
    };
    let lb = with_buf(Tensor::full([4], 1.0), Tensor::full([4], 2.0));
    let mut eb = ModelEma::new(with_buf(Tensor::zeros([4]), Tensor::zeros([4])), &lb).unwrap();
    assert_eq!(eb.ema_tensors().len(), 2);
    lb.0[1].1.to_dtype_(DType::F16).unwrap();
    eb.module().0[1].1.to_dtype_(DType::F16).unwrap();
    assert_eq!(eb.ema_tensors().len(), 1);
    eb.update(&lb).unwrap();

    // >1024 tensors parallel + cross-alias safety.
    let count = 1050usize;
    let mk = |val: f32| {
        VecModule::params((0..count).map(|i| {
            (format!("p{i}"), Tensor::full([if i == 0 { 40_000 } else { 4 }], val + i as f32 * 1e-3))
        }))
    };
    let mut em = ModelEma::with_params(mk(0.0), &mk(1.0), 0.9, 10.0).unwrap();
    let ul = mk(3.0);
    em.update(&ul).unwrap();
    let (d, ww) = (em.decay_at(1) as f32, (1.0 - em.decay_at(1)) as f32);
    for i in [0, 1, 512, count - 1] {
        assert_eq!(
            f32s(&em.module().0[i].1)[0].to_bits(),
            ((1.0 + i as f32 * 1e-3) * d + (3.0 + i as f32 * 1e-3) * ww).to_bits()
        );
    }
    let mut cts = ul.0.clone();
    cts[1].1 = em.module().0[2].1.clone();
    cts[2].1 = em.module().0[1].1.clone();
    let (p1, p2) = (f32s(&em.module().0[1].1)[0], f32s(&em.module().0[2].1)[0]);
    em.update(&VecModule(cts)).unwrap();
    let (d2, w2) = (em.decay_at(2) as f32, (1.0 - em.decay_at(2)) as f32);
    let want1 = p1 * d2 + p2 * w2;
    assert_eq!(
        (f32s(&em.module().0[1].1)[0].to_bits(), f32s(&em.module().0[2].1)[0].to_bits()),
        (want1.to_bits(), (p2 * d2 + want1 * w2).to_bits())
    );
}
