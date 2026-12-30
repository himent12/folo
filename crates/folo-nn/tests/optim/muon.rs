//! Newton-Schulz, Polar-FOLO orthogonalisation, and MuSGD reference step tests.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::optim::*;

use crate::{G1, G2, bits, close, f32s, grads_map, param, sgd_ref_f64};

/// Newton–Schulz / Polar-FOLO in `f64` on a row-major `rows x cols` matrix.
pub(super) fn ortho_f64(m: &[f64], rows: usize, cols: usize, ortho: MuonOrtho) -> Vec<f64> {
    let t = rows > cols;
    let (r, c) = if t { (cols, rows) } else { (rows, cols) };
    let at = |i: usize, j: usize| if t { m[j * cols + i] } else { m[i * cols + j] };
    let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-7;
    let mut x: Vec<f64> = (0..r * c).map(|k| at(k / c, k % c) / norm).collect();
    let mul = |p: &[f64], q: &[f64], n: usize, k: usize, m: usize| {
        (0..n * m)
            .map(|idx| (0..k).map(|l| p[(idx / m) * k + l] * q[l * m + idx % m]).sum())
            .collect::<Vec<f64>>()
    };
    let lincomb = |a: &[f64], ca: f64, b: &[f64], cb: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(p, q)| ca * p + cb * q).collect()
    };
    let gram_pair = |x: &[f64]| {
        let xt: Vec<f64> = (0..c * r).map(|k| x[(k % r) * c + k / r]).collect();
        let am = mul(x, &xt, r, c, r);
        let aa = mul(&am, &am, r, r, r);
        (am, aa)
    };
    if let Some(cs9) = ortho.cs9_schedule() {
        for (step, &(g, d, e, xi, c4)) in cs9.iter().enumerate() {
            let (am, aa) = gram_pair(&x);
            let inv_a = if step == 0 {
                let a8 = aa.iter().map(|v| v * v).sum::<f64>().powf(0.125) + 1e-7 / norm;
                if a8 == 0.0 { 0.0 } else { 1.0 / a8 }
            } else {
                1.0
            };
            let (ia2, ia4) = (inv_a * inv_a, inv_a.powi(4));
            let mut sm = lincomb(&am, g as f64 * ia2, &aa, ia4);
            (0..r).for_each(|i| sm[i * r + i] += d as f64);
            let bm = lincomb(&am, e as f64 * ia2, &mul(&sm, &sm, r, r, r), c4 as f64);
            x = lincomb(&x, xi as f64 * inv_a, &mul(&bm, &x, r, r, c), inv_a);
        }
    } else {
        for (step, &(a, b, cc)) in ortho.schedule().iter().enumerate() {
            let (am, aa) = gram_pair(&x);
            let inv_a = if step == 0 && ortho.schatten4() {
                let al = am.iter().map(|v| v * v).sum::<f64>().sqrt().sqrt() + 1e-7 / norm;
                if al == 0.0 { 0.0 } else { 1.0 / al }
            } else {
                1.0
            };
            let (ia2, ia4) = (inv_a * inv_a, inv_a.powi(4));
            let bm = lincomb(&am, b as f64 * ia2, &aa, cc as f64 * ia4);
            x = lincomb(&x, a as f64 * inv_a, &mul(&bm, &x, r, r, c), inv_a);
        }
    }
    if t { (0..rows * cols).map(|k| x[(k % cols) * rows + k / cols]).collect() } else { x }
}

fn scaled_ortho_ref(t: &Tensor, ortho: MuonOrtho) -> Vec<f64> {
    let d = t.dims();
    let v: Vec<f64> = f32s(t).into_iter().map(f64::from).collect();
    let scale = muon_scale(d) as f64;
    ortho_f64(&v, d[0], t.numel() / d[0], ortho).into_iter().map(|x| x * scale).collect()
}

#[test]
fn ortho_schedules_match_f64_overflow_nan_and_contract() {
    let mut rng = Rng::seed(17);
    let ts: Vec<Tensor> = [&[3usize, 5][..], &[6, 2], &[4, 2, 1, 3], &[1, 6]]
        .iter()
        .map(|s| Tensor::randn(*s, 0.0, 1.0, &mut rng))
        .collect();
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        let many = if ortho == MuonOrtho::Ns5 {
            orthogonalize_many(&ts).unwrap()
        } else {
            orthogonalize_many_with(&ts, ortho).unwrap()
        };
        for (t, o) in ts.iter().zip(&many) {
            let ov = f32s(o);
            close(&ov, &scaled_ortho_ref(t, ortho), 2e-4);
            let single = if ortho == MuonOrtho::Ns5 {
                orthogonalize(t).unwrap()
            } else {
                orthogonalize_with(t, ortho).unwrap()
            };
            close(&f32s(&single), &ov.iter().map(|&x| x as f64).collect::<Vec<_>>(), 1e-5);
        }
    }
    assert_eq!(
        (muon_scale(&[8, 4, 3, 3]), muon_scale(&[2, 3, 1]), muon_scale(&[4, 6])),
        (1.0, 3f32.sqrt(), 1.0)
    );

    let g = Tensor::randn([16, 64], 0.0, 1.0, &mut rng);
    let ortho_err = |ortho: MuonOrtho| -> f64 {
        let o = orthogonalize_with(&g, ortho).unwrap();
        let oot = f32s(&o.matmul(&o.t().unwrap().contiguous().unwrap()).unwrap());
        let s: f64 = (0..16)
            .flat_map(|i| (0..16).map(move |j| (i, j)))
            .map(|(i, j)| (oot[i * 16 + j] as f64 - if i == j { 1.0 } else { 0.0 }).powi(2))
            .sum();
        (s / 16.0).sqrt()
    };
    let e_ns5 = ortho_err(MuonOrtho::Ns5);
    for ortho in [MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        assert!(ortho_err(ortho) < e_ns5 * 0.5, "{ortho:?}");
    }

    // Frobenius overflow & NaN propagation.
    let mut nan_data = vec![0.25_f32; 16];
    nan_data[5] = f32::NAN;
    let batch = [
        Tensor::from_slice(&[2e19_f32], [1, 1]).unwrap(),
        Tensor::from_vec(vec![1e19_f32; 256], [16, 16]).unwrap(),
        Tensor::from_vec(vec![1e38_f32; 16], [4, 4]).unwrap(),
        Tensor::from_vec(nan_data, [4, 4]).unwrap(),
    ];
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        let many = orthogonalize_many_with(&batch, ortho).unwrap();
        for (idx, t) in batch.iter().enumerate() {
            let (one, got) = (f32s(&orthogonalize_with(t, ortho).unwrap()), f32s(&many[idx]));
            if idx == 3 {
                assert!(got.iter().all(|v| v.is_nan()) && one.iter().all(|v| v.is_nan()));
            } else if ortho == MuonOrtho::Ns5 {
                assert!(got.iter().all(|&v| v == 0.0) && one.iter().all(|&v| v == 0.0));
            } else {
                let want = scaled_ortho_ref(t, ortho);
                assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0));
                close(&got, &want, 2e-4);
                close(&one, &want, 2e-4);
            }
        }
    }

    // Polar3Cs9 edge cases + contract round-trip.
    let rank1: Vec<f32> = (0..8).flat_map(|i| (0..12).map(move |j| ((i + 1) * (j + 1)) as f32)).collect();
    for t in [
        Tensor::from_vec(vec![1e-30f32; 16], [4, 4]).unwrap(),
        Tensor::from_slice(&[3.0f32, -4.0, 12.0, 0.5, -2.5], [1, 5]).unwrap(),
        Tensor::from_vec(rank1, [8, 12]).unwrap(),
    ] {
        let got = f32s(&orthogonalize_with(&t, MuonOrtho::Polar3Cs9).unwrap());
        assert!(got.iter().all(|v| v.is_finite()));
        close(&got, &scaled_ortho_ref(&t, MuonOrtho::Polar3Cs9), 2e-4);
    }
    let w = Tensor::randn([8, 16], 0.0, 0.2, &mut Rng::seed(99)).requires_grad_();
    let grp =
        |t: &Tensor| vec![ParamGroup::new("decay", vec![("w".into(), t.clone())]).lr(0.01).momentum(0.9)];
    let mut opt = MuSgd::with_ortho(grp(&w), MuSgdWeights::default(), MuonOrtho::Polar3Cs9).unwrap();
    let js = serde_json::to_string(&opt.contract()).unwrap();
    assert!(js.contains("\"polar3_cs9\""));
    let mut opt2 = MuSgd::new(grp(&w)).unwrap();
    opt2.apply_contract(&serde_json::from_str(&js).unwrap()).unwrap();
    assert_eq!(opt2.ortho(), MuonOrtho::Polar3Cs9);
    let leg_js = serde_json::to_string(
        &MuSgd::with_ortho(grp(&w), MuSgdWeights::default(), MuonOrtho::Ns5).unwrap().contract(),
    )
    .unwrap();
    assert!(!leg_js.contains("muon_ortho"));
    opt.apply_contract(&serde_json::from_str(&leg_js).unwrap()).unwrap();
    assert_eq!(opt.ortho(), MuonOrtho::Ns5);

    // Input immutability & cross-aliasing safety.
    let m = Tensor::randn([8, 12], 0.0, 1.0, &mut Rng::seed(123));
    let before = bits(&m);
    let _ = orthogonalize_with(&m, MuonOrtho::Polar4).unwrap();
    assert_eq!(before, bits(&m));
    let (pa, pb) = (
        Tensor::from_slice(&[0.5f32, -0.3, 0.2, 0.4], [2, 2]).unwrap().requires_grad_(),
        Tensor::from_slice(&[-0.1f32, 0.6, -0.4, 0.2], [2, 2]).unwrap().requires_grad_(),
    );
    let mut mopt = MuSgd::new(vec![
        ParamGroup::new("decay", vec![("a".into(), pa.clone()), ("b".into(), pb.clone())])
            .lr(0.05)
            .momentum(0.9),
    ])
    .unwrap();
    let (ba, bb) = (mopt.muon_buffer(0, 0).unwrap().clone(), mopt.muon_buffer(0, 1).unwrap().clone());
    {
        let _g = no_grad();
        ba.copy_from(&Tensor::from_slice(&[0.1f32, 0.2, -0.1, 0.3], [2, 2]).unwrap()).unwrap();
        bb.copy_from(&Tensor::from_slice(&[-0.2f32, 0.1, 0.4, -0.1], [2, 2]).unwrap()).unwrap();
    }
    mopt.step(&grads_map(&[(&pa, bb), (&pb, ba)])).unwrap();
}

/// On the CPU a weight's direction depends on that weight alone: not on the others in the list (which share its column
/// count here, 16 times apart in rows), nor on the thread count. The GEMMs of the largest one split across threads.
#[test]
fn cpu_directions_do_not_depend_on_companions_or_threads() {
    let mut rng = Rng::seed(41);
    let shapes: [&[usize]; 10] = [
        &[64, 64],
        &[32, 64],
        &[64, 4],
        &[64, 1, 8, 8],
        &[7, 64],
        &[64, 16, 2, 2],
        &[9, 1, 3, 3],
        &[1, 64],
        &[256, 512],
        &[0, 64],
    ];
    let us: Vec<Tensor> = shapes.iter().map(|s| Tensor::randn(*s, 0.0, 0.3, &mut rng)).collect();
    let pools = [1, 4].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        let alone: Vec<_> = us.iter().map(|u| orthogonalize_with(u, ortho).unwrap()).collect();
        for (u, o) in us.iter().zip(&alone).filter(|(u, _)| u.numel() > 0) {
            close(&f32s(o), &scaled_ortho_ref(u, ortho), 5e-4);
        }
        for pool in &pools {
            let many = pool.install(|| orthogonalize_many_with(&us, ortho).unwrap());
            for (o, want) in many.iter().zip(&alone) {
                assert_eq!(o.dims(), want.dims());
                assert!(bits(o) == bits(want), "{ortho:?} {:?}", want.dims());
            }
        }
    }
}

/// The CPU does not compute in `F16`: such a matrix is refused in a list as it is alone, whether or not another one
/// shares its column count.
#[test]
fn an_f16_matrix_is_refused_on_the_cpu() {
    let randn = |s: [usize; 2]| Tensor::randn(s, 0.0, 0.3, &mut Rng::seed(43));
    let half = randn([64, 64]).to_dtype(DType::F16).unwrap();
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar3Cs9] {
        assert!(orthogonalize_with(&half, ortho).is_err());
        for companion in [randn([32, 64]), randn([5, 9])] {
            assert!(orthogonalize_many_with(&[companion, half.clone()], ortho).is_err());
        }
    }
}

#[test]
fn musgd_matches_reference_steps() {
    for (weights, ortho) in [
        (MuSgdWeights::default(), MuonOrtho::Polar4),
        (MuSgdWeights::default(), MuonOrtho::Ns5),
        (MuSgdWeights::default(), MuonOrtho::Polar5),
        (MuSgdWeights::default(), MuonOrtho::Polar3Cs9),
        (MuSgdWeights { muon: 0.5, sgd: 0.5 }, MuonOrtho::Polar4),
        (MuSgdWeights { muon: 0.5, sgd: 0.5 }, MuonOrtho::Ns5),
    ] {
        let w =
            Tensor::from_slice(&[0.3f32, -0.2, 0.5, 0.1, 0.4, -0.6], [2, 3, 1, 1]).unwrap().requires_grad_();
        let h = Tensor::from_slice(&[0.2f32, -0.1, 0.3, 0.7], [2, 2, 1, 1]).unwrap().requires_grad_();
        let bn = param(&[1.0, 0.9]);
        let (lr, mu, wd) = (0.05f64, 0.9f64, 0.01f64);
        let groups = vec![
            ParamGroup::new("decay", vec![("w".into(), w.clone())]).lr(lr).momentum(mu).weight_decay(wd),
            ParamGroup::new("decay.cls", vec![("h".into(), h.clone())])
                .lr(3.0 * lr)
                .momentum(mu)
                .weight_decay(wd),
            ParamGroup::new("bn", vec![("bn".into(), bn.clone())]).lr(lr).momentum(mu),
        ];
        let mut opt = if ortho == MuonOrtho::default() {
            MuSgd::with_weights(groups, weights).unwrap()
        } else {
            MuSgd::with_ortho(groups, weights, ortho).unwrap()
        };
        assert_eq!((opt.kind(), opt.weights(), opt.ortho()), (OptimKind::MuSgd, weights, ortho));
        let gw = [[0.1f32, -0.3, 0.2, 0.05, 0.4, -0.1], [-0.2, 0.1, 0.3, 0.2, -0.05, 0.15]];
        let gh = [[0.3f32, 0.1, -0.2, 0.4], [0.1, -0.1, 0.2, 0.05]];
        let gb = [G1, G2];
        let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
        let (mut rw, mut rh, mut rb) = (f(&f32s(&w)), f(&f32s(&h)), vec![1.0, 0.9]);
        let (mut mw, mut mh, mut sw, mut sh, mut sb) =
            (vec![0.0; 6], vec![0.0; 4], vec![0.0; 6], vec![0.0; 4], vec![0.0; 2]);
        let muon = |p: &mut [f64], m: &mut [f64], s: &mut [f64], g: &[f64], lr: f64| {
            for (mi, gi) in m.iter_mut().zip(g) {
                *mi = mu * *mi + (1.0 - mu) * gi;
            }
            let u: Vec<f64> = m.iter().zip(g).map(|(mi, gi)| mu * mi + (1.0 - mu) * gi).collect();
            for (pi, oi) in p.iter_mut().zip(&ortho_f64(&u, 2, u.len() / 2, ortho)) {
                *pi -= weights.muon * lr * oi;
            }
            sgd_ref_f64(p, s, g, weights.sgd * lr, mu, wd, false);
        };
        for k in 0..2 {
            let dot = |p: &Tensor, g: &[f32]| {
                p.mul(&Tensor::from_slice(g, p.shape().clone()).unwrap()).unwrap().sum_all().unwrap()
            };
            opt.step(
                &dot(&w, &gw[k])
                    .add(&dot(&h, &gh[k]))
                    .unwrap()
                    .add(&dot(&bn, &gb[k]))
                    .unwrap()
                    .backward()
                    .unwrap(),
            )
            .unwrap();
            muon(&mut rw, &mut mw, &mut sw, &f(&gw[k]), lr);
            muon(&mut rh, &mut mh, &mut sh, &f(&gh[k]), 3.0 * lr);
            sgd_ref_f64(&mut rb, &mut sb, &f(&gb[k]), lr, mu, 0.0, false);
            close(&f32s(&w), &rw, 1e-5);
            close(&f32s(&h), &rh, 1e-5);
            close(&f32s(&bn), &rb, 1e-6);
        }
        assert_eq!(
            opt.state_tensors().unwrap().iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            [
                "w.momentum_buffer",
                "h.momentum_buffer",
                "bn.momentum_buffer",
                "w.muon_buffer",
                "h.muon_buffer"
            ]
        );
        close(&f32s(opt.muon_buffer(0, 0).unwrap()), &mw, 1e-6);
        let c = opt.contract();
        assert_eq!((c.kind, c.groups[1].lr, c.groups[1].momentum), (OptimKind::MuSgd, 3.0 * lr, Some(mu)));
    }
    assert!(
        MuSgd::with_weights(
            vec![ParamGroup::new("decay", vec![("w".into(), param(&[1.0]))])],
            MuSgdWeights { muon: f64::NAN, sgd: 1.0 }
        )
        .is_err()
    );
}
