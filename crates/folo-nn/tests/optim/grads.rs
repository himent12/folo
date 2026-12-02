//! Gradient accumulation, global norm, clipping, and AMP unscale+clip tests.

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::*;

use crate::{assert_bits_eq, f32s, grads_for, grads_map, in_threads, param, vec1};

#[test]
fn accumulation_and_clipping() {
    let (p, q) = (param(&[1.0, 2.0]), param(&[3.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), q.clone()]);
    let y = p.sum_all().unwrap().add(&q.mul(&vec1(&[1.0])).unwrap().sum_all().unwrap()).unwrap();
    acc.add(&y.backward().unwrap()).unwrap();
    acc.add(&grads_for(&p, &[3.0, 4.0])).unwrap();
    assert_eq!(
        (acc.passes(), f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (2, vec![4.0, 5.0], vec![1.0])
    );
    // ‖g‖ = sqrt(16 + 25 + 1) = sqrt(42); clipped to 1 by 1 / (n + 1e-6).
    assert!((acc.clip_grad_norm(1.0).unwrap() - 42f64.sqrt()).abs() < 1e-12);
    let c = (1.0 / (42f64.sqrt() + 1e-6)) as f32;
    assert_eq!(f32s(acc.grad(&p).unwrap()), [4.0 * c, 5.0 * c]);
    assert!((acc.global_norm().unwrap() - 1.0).abs() < 1e-5);
    assert_eq!(acc.clip_grad_norm(10.0).unwrap(), acc.global_norm().unwrap(), "below the limit: unchanged");
    acc.zero();
    assert!(!acc.has_grads() && acc.grad(&p).is_none());
    acc.add(&grads_for(&q, &[2.0])).unwrap();
    assert!(acc.grad(&p).is_none() && f32s(acc.grad(&q).unwrap()) == [2.0]);
}

#[test]
fn accumulator_with_duplicate_handles() {
    let (p, q) = (param(&[1.0]), param(&[1.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), p.clone(), q.clone()]);
    let mut grads = grads_for(&p, &[2.0]);
    grads.insert(&q, vec1(&[7.0]));
    acc.add(&grads).unwrap();
    assert_eq!((f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())), (vec![2.0], vec![7.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), p.clone()]);
    acc.add(&grads_for(&p, &[3.0])).unwrap();
    assert!(f32s(acc.grad(&p).unwrap()) == [3.0] && acc.grad(&q).is_none());
}

#[test]
fn unscale_clip_and_global_norm_large_cpu_parity() {
    let mut rng = Rng::seed(123);
    let shapes: [&[usize]; 4] = [&[32, 32, 3, 3], &[64, 32, 3, 3], &[144, 32, 3, 3], &[37]];
    let params: Vec<Tensor> =
        shapes.iter().map(|s| Tensor::randn(*s, 0.0, 1.0, &mut rng).requires_grad_()).collect();
    assert!(params.iter().map(Tensor::numel).sum::<usize>() > 65_536);
    let (mut grads, mut ref_vecs) = (Grads::default(), Vec::new());
    for p in &params {
        let g = Tensor::randn(p.shape().clone(), 0.0, 4.0, &mut rng);
        ref_vecs.push(f32s(&g));
        grads.insert(p, g);
    }
    let (mut acc, mut acc1, mut acc4) =
        (GradAccumulator::new(&params), GradAccumulator::new(&params), GradAccumulator::new(&params));
    for a in [&mut acc, &mut acc1, &mut acc4] {
        a.add(&grads).unwrap();
    }

    assert_eq!(
        in_threads(1, || acc1.global_norm().unwrap()).to_bits(),
        in_threads(4, || acc4.global_norm().unwrap()).to_bits(),
        "global_norm must be thread-count deterministic"
    );

    let (inv_scale, max_norm) = (0.25f32, 5.0f64);
    assert!(in_threads(1, || acc1.unscale_clip(inv_scale, max_norm).unwrap()));
    assert!(in_threads(4, || acc4.unscale_clip(inv_scale, max_norm).unwrap()));
    for p in &params {
        assert_bits_eq(acc1.grad(p).unwrap(), acc4.grad(p).unwrap(), "unscale_clip bitwise deterministic");
    }

    assert!(acc.unscale_clip(inv_scale, max_norm).unwrap());
    let mut ref_sq = 0.0f64;
    for v in &mut ref_vecs {
        for x in v.iter_mut() {
            *x *= inv_scale;
            ref_sq += (*x as f64) * (*x as f64);
        }
    }
    let ref_n = ref_sq.sqrt();
    assert!(ref_n > max_norm);
    let c = (max_norm / (ref_n + 1e-6)) as f32;
    assert_eq!(params.len(), ref_vecs.len());
    for (p, want) in params.iter().zip(&mut ref_vecs) {
        want.iter_mut().for_each(|x| *x *= c);
        let got = f32s(acc.grad(p).unwrap());
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }
    assert!((acc.global_norm().unwrap() - max_norm).abs() < 1e-3);

    let v = param(&[1.0, 2.0, 3.0]);
    let mut bacc = GradAccumulator::new(std::slice::from_ref(&v));
    let sg = grads_map(&[(&v, vec1(&[2.5]))]);
    bacc.add(&sg).unwrap();
    bacc.add(&sg).unwrap();
    assert_eq!(f32s(bacc.grad(&v).unwrap()), [5.0, 5.0, 5.0]);

    for clip in [0.0, 10.0] {
        acc.zero();
        let mut bad_grads = Grads::default();
        for (i, p) in params.iter().enumerate() {
            let mut v = vec![1.0f32; p.numel()];
            if i == 2 {
                v[1234] = f32::INFINITY;
            }
            bad_grads.insert(p, Tensor::from_vec(v, p.shape().clone()).unwrap());
        }
        acc.add(&bad_grads).unwrap();
        assert!(!acc.unscale_clip(0.5, clip).unwrap(), "clip={clip}");
    }
}

#[test]
fn add_owned_adopts_unaliased_and_falls_back_safely() {
    let (p, q) = (param(&[1.0, 2.0, 3.0]), param(&[4.0, 5.0, 6.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), q.clone()]);

    let (gp, gq) = (vec1(&[1.5, -2.5, 3.5]), vec1(&[0.5, 1.0, -1.5]));
    acc.add_owned(grads_map(&[(&p, gp.clone()), (&q, gq.clone())])).unwrap();
    assert!(acc.grad(&p).unwrap().same_storage(&gp) && acc.grad(&q).unwrap().same_storage(&gq));
    assert_eq!(f32s(acc.grad(&p).unwrap()), [1.5, -2.5, 3.5]);

    let mut acc_ref = GradAccumulator::new(&[p.clone(), q.clone()]);
    let g1 = grads_map(&[(&p, vec1(&[1.5, -2.5, 3.5])), (&q, vec1(&[0.5, 1.0, -1.5]))]);
    let g2 = grads_map(&[(&p, vec1(&[2.0, 4.0, -1.0])), (&q, vec1(&[-0.5, 3.0, 2.5]))]);
    acc_ref.add(&g1).unwrap();
    acc_ref.add(&g2).unwrap();
    acc.add_owned(g2).unwrap();
    assert_eq!(
        (acc.passes(), f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (2, f32s(acc_ref.grad(&p).unwrap()), f32s(acc_ref.grad(&q).unwrap()))
    );

    acc.zero();
    let shared = vec1(&[1.0, 2.0, 3.0]);
    acc.add_owned(grads_map(&[(&p, shared.clone()), (&q, shared.clone())])).unwrap();
    assert!(!acc.grad(&p).unwrap().same_storage(&shared) && !acc.grad(&q).unwrap().same_storage(&shared));
    assert!(!acc.grad(&p).unwrap().same_storage(acc.grad(&q).unwrap()));
    acc.add_owned(grads_for(&p, &[10.0, 20.0, 30.0])).unwrap();
    assert_eq!(
        (f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (vec![11.0, 22.0, 33.0], vec![1.0, 2.0, 3.0])
    );

    acc.zero();
    let big = vec1(&[0.0, 7.0, 8.0, 9.0]);
    acc.add_owned(grads_map(&[(&p, p.detach()), (&q, big.narrow(0, 1, 3).unwrap())])).unwrap();
    assert!(!acc.grad(&p).unwrap().same_storage(&p) && !acc.grad(&q).unwrap().same_storage(&big));
    assert_eq!(
        (f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (vec![1.0, 2.0, 3.0], vec![7.0, 8.0, 9.0])
    );

    acc.zero();
    acc.add_owned(grads_map(&[(&p, vec1(&[2.5]))])).unwrap();
    acc.add_owned(grads_map(&[(&p, vec1(&[1.5]))])).unwrap();
    assert_eq!(f32s(acc.grad(&p).unwrap()), [4.0, 4.0, 4.0]);

    let self_alias = acc.grad(&p).unwrap().clone();
    acc.add(&grads_map(&[(&p, self_alias)])).unwrap();
    assert_eq!(f32s(acc.grad(&p).unwrap()), [8.0, 8.0, 8.0]);

    let big_n = 40_000usize;
    let (bp0, bp1) = (Tensor::zeros([big_n]).requires_grad_(), Tensor::zeros([big_n]).requires_grad_());
    let mut bacc = GradAccumulator::new(&[bp0.clone(), bp1.clone()]);
    bacc.add_owned(grads_map(&[(&bp0, Tensor::full([big_n], 2.0)), (&bp1, Tensor::full([big_n], 5.0))]))
        .unwrap();
    let cross =
        grads_map(&[(&bp0, bacc.grad(&bp1).unwrap().clone()), (&bp1, bacc.grad(&bp0).unwrap().clone())]);
    bacc.add(&cross).unwrap();
    assert_eq!((f32s(bacc.grad(&bp0).unwrap())[0], f32s(bacc.grad(&bp1).unwrap())[0]), (7.0, 7.0));
}

#[test]
fn extreme_norm_subnormal_safe_clipping_and_unit_unscale() {
    let (p, q) = (param(&[0.0, 0.0]), param(&[0.0, 0.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), q.clone()]);
    let v = f32::MAX * 0.25;
    acc.add_owned(grads_map(&[(&p, vec1(&[3.0 * (v / 5.0), 0.0])), (&q, vec1(&[0.0, 4.0 * (v / 5.0)]))]))
        .unwrap();

    let n = acc.global_norm().unwrap();
    assert!(n.is_finite() && (n - v as f64).abs() <= 1e-6 * v as f64, "norm={n}");
    assert_eq!(global_grad_norm(&[p.clone(), q.clone()], &acc).unwrap().to_bits(), n.to_bits());

    let max_norm = 1e-10;
    assert_eq!(acc.clip_grad_norm(max_norm).unwrap().to_bits(), n.to_bits());
    let (gp, gq) = (f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap()));
    assert!(
        (gp[0] as f64 - 0.6 * max_norm).abs() <= 1e-5 * max_norm
            && (gq[1] as f64 - 0.8 * max_norm).abs() <= 1e-5 * max_norm
    );
    assert!((acc.global_norm().unwrap() - max_norm).abs() <= 1e-5 * max_norm);

    acc.zero();
    let tiny = f32::from_bits(1);
    acc.add_owned(grads_for(&p, &[tiny, tiny])).unwrap();
    let want_tiny = 2.0f64.sqrt() * (tiny as f64);
    assert!((acc.global_norm().unwrap() - want_tiny).abs() <= 1e-12 * want_tiny);

    acc.zero();
    acc.add_owned(grads_for(&p, &[3.0, 4.0])).unwrap();
    assert!(acc.unscale_clip(1.0, 0.0).unwrap() && f32s(acc.grad(&p).unwrap()) == [3.0, 4.0]);
    assert!(acc.unscale_clip(1.0, 1.0).unwrap() && (acc.global_norm().unwrap() - 1.0).abs() < 1e-5);
    acc.zero();
    acc.add_owned(grads_for(&p, &[1.0, f32::NAN])).unwrap();
    assert!(!acc.unscale_clip(1.0, 0.0).unwrap() && !acc.unscale_clip(1.0, 1.0).unwrap());

    acc.zero();
    acc.add_owned(grads_for(&p, &[1.0, -2.0])).unwrap();
    assert!(acc.unscale_clip(1.0, 1e-100).unwrap() && f32s(acc.grad(&p).unwrap()) == [0.0, 0.0]);
    acc.zero();
    acc.add_owned(grads_for(&p, &[f32::MAX, 0.0])).unwrap();
    let _ = acc.clip_grad_norm(1e-42).unwrap();
    let clipped = f32s(acc.grad(&p).unwrap());
    assert!(clipped.iter().all(|x| x.is_finite()) && clipped[0] > 0.0, "clipped={clipped:?}");
}

#[test]
fn empty_slot_aliases_valid_slot_in_same_pass() {
    for owned in [false, true] {
        let (q, p) = (param(&[0.0, 0.0]), param(&[0.0, 0.0]));
        let mut acc = GradAccumulator::new(&[q.clone(), p.clone()]);
        let add = |acc: &mut GradAccumulator, g: Grads| {
            if owned { acc.add_owned(g).unwrap() } else { acc.add(&g).unwrap() }
        };
        add(&mut acc, grads_for(&p, &[2.0, -4.0]));
        let p_buf = acc.grad(&p).unwrap().clone();
        add(&mut acc, grads_map(&[(&q, p_buf), (&p, vec1(&[3.0, 5.0]))]));
        assert_eq!(
            (f32s(acc.grad(&q).unwrap()), f32s(acc.grad(&p).unwrap())),
            (vec![2.0, -4.0], vec![5.0, 1.0])
        );
    }
}
