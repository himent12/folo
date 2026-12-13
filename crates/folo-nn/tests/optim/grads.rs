//! Gradient accumulation, global norm, clipping, and AMP unscale+clip tests.

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::*;

use crate::{assert_bits_eq, f32s, grads_for, grads_map, in_threads, param, vec1};

#[test]
fn accumulation_clipping_and_duplicate_handles() {
    let (p, q) = (param(&[1.0, 2.0]), param(&[3.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), q.clone()]);
    acc.add(
        &p.sum_all()
            .unwrap()
            .add(&q.mul(&vec1(&[1.0])).unwrap().sum_all().unwrap())
            .unwrap()
            .backward()
            .unwrap(),
    )
    .unwrap();
    acc.add(&grads_for(&p, &[3.0, 4.0])).unwrap();
    assert_eq!(
        (acc.passes(), f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (2, vec![4.0, 5.0], vec![1.0])
    );
    assert!((acc.clip_grad_norm(1.0).unwrap() - 42f64.sqrt()).abs() < 1e-12);
    let c = (1.0 / (42f64.sqrt() + 1e-6)) as f32;
    assert_eq!(f32s(acc.grad(&p).unwrap()), [4.0 * c, 5.0 * c]);
    assert!(
        (acc.global_norm().unwrap() - 1.0).abs() < 1e-5
            && acc.clip_grad_norm(10.0).unwrap() == acc.global_norm().unwrap()
    );
    acc.zero();
    assert!(!acc.has_grads() && acc.grad(&p).is_none());
    acc.add(&grads_for(&q, &[2.0])).unwrap();
    assert!(acc.grad(&p).is_none() && f32s(acc.grad(&q).unwrap()) == [2.0]);

    // Duplicate parameter handles in GradAccumulator::new.
    let mut dup = GradAccumulator::new(&[p.clone(), p.clone(), q.clone()]);
    let mut g = grads_for(&p, &[2.0, 3.0]);
    g.insert(&q, vec1(&[7.0]));
    dup.add(&g).unwrap();
    assert_eq!((f32s(dup.grad(&p).unwrap()), f32s(dup.grad(&q).unwrap())), (vec![2.0, 3.0], vec![7.0]));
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
        in_threads(4, || acc4.global_norm().unwrap()).to_bits()
    );
    let (inv_scale, max_norm) = (0.25f32, 5.0f64);
    assert!(
        in_threads(1, || acc1.unscale_clip(inv_scale, max_norm).unwrap())
            && in_threads(4, || acc4.unscale_clip(inv_scale, max_norm).unwrap())
    );
    for p in &params {
        assert_bits_eq(acc1.grad(p).unwrap(), acc4.grad(p).unwrap(), "unscale_clip determinism");
    }

    assert!(acc.unscale_clip(inv_scale, max_norm).unwrap());
    let mut ref_sq = 0.0f64;
    for v in &mut ref_vecs {
        for x in v.iter_mut() {
            *x *= inv_scale;
            ref_sq += (*x as f64) * (*x as f64);
        }
    }
    let c = (max_norm / (ref_sq.sqrt() + 1e-6)) as f32;
    for (p, want) in params.iter().zip(&mut ref_vecs) {
        want.iter_mut().for_each(|x| *x *= c);
        for (a, b) in f32s(acc.grad(p).unwrap()).iter().zip(want.iter()) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()));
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
        let mut bad = Grads::default();
        for (i, p) in params.iter().enumerate() {
            let mut vv = vec![1.0f32; p.numel()];
            if i == 2 {
                vv[1234] = f32::INFINITY;
            }
            bad.insert(p, Tensor::from_vec(vv, p.shape().clone()).unwrap());
        }
        acc.add(&bad).unwrap();
        assert!(!acc.unscale_clip(0.5, clip).unwrap());
    }
}

#[test]
fn add_owned_aliasing_and_extreme_norm_clipping() {
    let (p, q) = (param(&[1.0, 2.0, 3.0]), param(&[4.0, 5.0, 6.0]));
    let mut acc = GradAccumulator::new(&[p.clone(), q.clone()]);
    let (gp, gq) = (vec1(&[1.5, -2.5, 3.5]), vec1(&[0.5, 1.0, -1.5]));
    acc.add_owned(grads_map(&[(&p, gp.clone()), (&q, gq.clone())])).unwrap();
    assert!(acc.grad(&p).unwrap().same_storage(&gp) && acc.grad(&q).unwrap().same_storage(&gq));
    let mut acc_ref = GradAccumulator::new(&[p.clone(), q.clone()]);
    acc_ref.add(&grads_map(&[(&p, vec1(&[1.5, -2.5, 3.5])), (&q, vec1(&[0.5, 1.0, -1.5]))])).unwrap();
    let g2 = grads_map(&[(&p, vec1(&[2.0, 4.0, -1.0])), (&q, vec1(&[-0.5, 3.0, 2.5]))]);
    acc_ref.add(&g2).unwrap();
    acc.add_owned(g2).unwrap();
    assert_eq!(
        (acc.passes(), f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (2, f32s(acc_ref.grad(&p).unwrap()), f32s(acc_ref.grad(&q).unwrap()))
    );

    // Shared storage, param-aliased, sliced, broadcast, self-aliased, cross-aliased, and empty-slot alias.
    acc.zero();
    let shared = vec1(&[1.0, 2.0, 3.0]);
    acc.add_owned(grads_map(&[(&p, shared.clone()), (&q, shared.clone())])).unwrap();
    assert!(
        !acc.grad(&p).unwrap().same_storage(&shared)
            && !acc.grad(&p).unwrap().same_storage(acc.grad(&q).unwrap())
    );
    acc.add_owned(grads_for(&p, &[10.0, 20.0, 30.0])).unwrap();
    assert_eq!(
        (f32s(acc.grad(&p).unwrap()), f32s(acc.grad(&q).unwrap())),
        (vec![11.0, 22.0, 33.0], vec![1.0, 2.0, 3.0])
    );

    acc.zero();
    let big = vec1(&[0.0, 7.0, 8.0, 9.0]);
    acc.add_owned(grads_map(&[(&p, p.detach()), (&q, big.narrow(0, 1, 3).unwrap())])).unwrap();
    assert!(!acc.grad(&p).unwrap().same_storage(&p) && !acc.grad(&q).unwrap().same_storage(&big));

    acc.zero();
    acc.add_owned(grads_map(&[(&p, vec1(&[2.5]))])).unwrap();
    acc.add_owned(grads_map(&[(&p, vec1(&[1.5]))])).unwrap();
    let self_a = acc.grad(&p).unwrap().clone();
    acc.add(&grads_map(&[(&p, self_a)])).unwrap();
    assert_eq!(f32s(acc.grad(&p).unwrap()), [8.0, 8.0, 8.0]);

    let (bp0, bp1) = (Tensor::zeros([40_000]).requires_grad_(), Tensor::zeros([40_000]).requires_grad_());
    let mut bacc = GradAccumulator::new(&[bp0.clone(), bp1.clone()]);
    bacc.add_owned(grads_map(&[(&bp0, Tensor::full([40_000], 2.0)), (&bp1, Tensor::full([40_000], 5.0))]))
        .unwrap();
    let cross =
        grads_map(&[(&bp0, bacc.grad(&bp1).unwrap().clone()), (&bp1, bacc.grad(&bp0).unwrap().clone())]);
    bacc.add(&cross).unwrap();
    assert_eq!((f32s(bacc.grad(&bp0).unwrap())[0], f32s(bacc.grad(&bp1).unwrap())[0]), (7.0, 7.0));

    for owned in [false, true] {
        let (q, p) = (param(&[0.0, 0.0]), param(&[0.0, 0.0]));
        let mut a = GradAccumulator::new(&[q.clone(), p.clone()]);
        let add = |a: &mut GradAccumulator, g: Grads| {
            if owned { a.add_owned(g).unwrap() } else { a.add(&g).unwrap() }
        };
        add(&mut a, grads_for(&p, &[2.0, -4.0]));
        let p_buf = a.grad(&p).unwrap().clone();
        add(&mut a, grads_map(&[(&q, p_buf), (&p, vec1(&[3.0, 5.0]))]));
        assert_eq!((f32s(a.grad(&q).unwrap()), f32s(a.grad(&p).unwrap())), (vec![2.0, -4.0], vec![5.0, 1.0]));
    }

    // Extreme finite, subnormal, unit unscale, and tiny max_norm.
    let (ep, eq) = (param(&[0.0, 0.0]), param(&[0.0, 0.0]));
    let mut eacc = GradAccumulator::new(&[ep.clone(), eq.clone()]);
    let v = f32::MAX * 0.25;
    eacc.add_owned(grads_map(&[(&ep, vec1(&[3.0 * (v / 5.0), 0.0])), (&eq, vec1(&[0.0, 4.0 * (v / 5.0)]))]))
        .unwrap();
    let n = eacc.global_norm().unwrap();
    assert!(n.is_finite() && (n - v as f64).abs() <= 1e-6 * v as f64);
    assert_eq!(global_grad_norm(&[ep.clone(), eq.clone()], &eacc).unwrap().to_bits(), n.to_bits());
    let mn = 1e-10;
    assert_eq!(eacc.clip_grad_norm(mn).unwrap().to_bits(), n.to_bits());
    assert!((eacc.global_norm().unwrap() - mn).abs() <= 1e-5 * mn);

    eacc.zero();
    let tiny = f32::from_bits(1);
    eacc.add_owned(grads_for(&ep, &[tiny, tiny])).unwrap();
    assert!(
        (eacc.global_norm().unwrap() - 2.0f64.sqrt() * tiny as f64).abs()
            <= 1e-12 * 2.0f64.sqrt() * tiny as f64
    );

    eacc.zero();
    eacc.add_owned(grads_for(&ep, &[3.0, 4.0])).unwrap();
    assert!(eacc.unscale_clip(1.0, 0.0).unwrap() && f32s(eacc.grad(&ep).unwrap()) == [3.0, 4.0]);
    assert!(eacc.unscale_clip(1.0, 1.0).unwrap() && (eacc.global_norm().unwrap() - 1.0).abs() < 1e-5);
    eacc.zero();
    eacc.add_owned(grads_for(&ep, &[1.0, f32::NAN])).unwrap();
    assert!(!eacc.unscale_clip(1.0, 0.0).unwrap() && !eacc.unscale_clip(1.0, 1.0).unwrap());
    eacc.zero();
    eacc.add_owned(grads_for(&ep, &[1.0, -2.0])).unwrap();
    assert!(eacc.unscale_clip(1.0, 1e-100).unwrap() && f32s(eacc.grad(&ep).unwrap()) == [0.0, 0.0]);
    eacc.zero();
    eacc.add_owned(grads_for(&ep, &[f32::MAX, 0.0])).unwrap();
    let _ = eacc.clip_grad_norm(1e-42).unwrap();
    let clipped = f32s(eacc.grad(&ep).unwrap());
    assert!(clipped.iter().all(|x| x.is_finite()) && clipped[0] > 0.0);
}
