//! MuSGD's fused Muon update (`Tensor::muon_step_many_`) against CPU tensor ops across Ns5 / Polar-FOLO /
//! Conv-GeoMuon, plus multi-group fused `MuSgd` (`decay` + `decay.cls`).

use super::*;

fn refs(v: &[Tensor]) -> Vec<&Tensor> {
    v.iter().collect()
}

#[track_caller]
fn close_or_nan(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{what}[{i}]: {a} vs {b}");
        assert!(b.is_nan() || (a - b).abs() <= 2e-4 + 2e-3 * b.abs(), "{what}[{i}]: {a} vs {b}");
    }
}

fn make_pmg(shapes: &[&[usize]], count: usize, rng: &mut Rng) -> (Vec<Tensor>, Vec<Tensor>, Vec<Tensor>) {
    let mut mk =
        |hi: f32| (0..count).map(|k| Tensor::rand_uniform(shapes[k % shapes.len()], -hi, hi, rng)).collect();
    (mk(1.0), mk(1.0), mk(0.5))
}

fn check_fused_vs_ref(
    dev: Device,
    ps: &[Tensor],
    ms: &[Tensor],
    gs: &[Tensor],
    orthos: &[MuonOrtho],
    label: &str,
    mut extra: impl FnMut(MuonOrtho, bool, &[Tensor]),
) {
    let up = |ts: &[Tensor]| ts.iter().map(|t| to_dev(t, dev)).collect::<Vec<_>>();
    let scales: Vec<f32> = ms.iter().map(|m| muon_scale(m.dims())).collect();
    for &ortho in orthos {
        for nesterov in [false, true] {
            let (pg, mg, gg) = (up(ps), up(ms), up(gs));
            let settings = match ortho.cs9_schedule() {
                Some(cs9) => folo_core::backend::MuonSettings::from_cs9(0.9, nesterov, cs9, NS_EPS, 1.0),
                None => folo_core::backend::MuonSettings::from_schedule(
                    0.9,
                    nesterov,
                    ortho.schedule(),
                    ortho.schatten4(),
                    NS_EPS,
                    1.0,
                ),
            };
            {
                let _g = no_grad();
                assert!(
                    Tensor::muon_step_many_(&refs(&pg), &refs(&mg), &refs(&gg), &scales, &settings).unwrap()
                );
            }
            for (a, b) in mg.iter().zip(ms).chain(gg.iter().zip(gs)) {
                assert_bits_eq(a, b, "read-only");
            }
            let us: Vec<Tensor> = ms
                .iter()
                .zip(gs)
                .map(|(m, g)| {
                    if nesterov {
                        g.mul_scalar(0.1).unwrap().add(&m.mul_scalar(0.9).unwrap()).unwrap()
                    } else {
                        m.clone()
                    }
                })
                .collect();
            let os = orthogonalize_many_with(&us, ortho).unwrap();
            for (i, ((got, p), o)) in pg.iter().zip(ps).zip(&os).enumerate() {
                let want = p.add(&o.mul_scalar(-1.0).unwrap()).unwrap();
                close_or_nan(got, &want, &format!("{ortho:?} nest={nesterov} {label}[{i}]"));
            }
            extra(ortho, nesterov, &pg);
        }
    }
}

fn run_5param_musgd(
    dev: Device,
    shapes: [&[usize]; 5],
    seed: u64,
    ortho: MuonOrtho,
    geo: MuonGeoMode,
    dw_mask: bool,
    steps: usize,
) {
    let mut rng = Rng::seed(seed);
    let cpu_ps: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            Tensor::rand_uniform(
                *s,
                if i == 4 { 0.5 } else { -0.5 },
                if i == 4 { 1.5 } else { 0.5 },
                &mut rng,
            )
            .requires_grad_()
        })
        .collect();
    let gpu_ps: Vec<Tensor> = cpu_ps.iter().map(|t| to_gpu_leaf(t, dev)).collect();
    let mk = |ps: &[Tensor]| {
        let mut g0 =
            ParamGroup::new("decay", vec![("w0".into(), ps[0].clone()), ("w1".into(), ps[1].clone())])
                .lr(0.02)
                .momentum(0.937)
                .weight_decay(5e-4);
        let mut g1 =
            ParamGroup::new("decay.cls", vec![("cls".into(), ps[2].clone()), ("dw".into(), ps[3].clone())])
                .lr(0.06)
                .momentum(0.937)
                .weight_decay(5e-4);
        if dw_mask {
            (g0, g1) = (g0.with_depthwise(vec![false, false]), g1.with_depthwise(vec![false, true]));
        }
        let g2 = ParamGroup::new("bn", vec![("bn".into(), ps[4].clone())]).lr(0.02).momentum(0.937);
        MuSgd::with_ortho_and_geo(vec![g0, g1, g2], MuSgdWeights { muon: 0.5, sgd: 0.5 }, ortho, geo).unwrap()
    };
    let (mut co, mut go) = (mk(&cpu_ps), mk(&gpu_ps));
    for _ in 0..steps {
        let (gc, gg) = paired_grads(&cpu_ps, &gpu_ps, dev, |_, pc| {
            Some(Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, &mut rng))
        });
        co.step(&gc).unwrap();
        go.step(&gg).unwrap();
    }
    for (i, (pg, pc)) in gpu_ps.iter().zip(&cpu_ps).enumerate() {
        close_or_nan(pg, pc, &format!("{ortho:?}/{geo:?}[{i}]"));
    }
}

#[test]
fn fused_muon_parity_edge_cases_and_overflow() {
    let dev = gpu!();
    let shapes: [&[usize]; 7] =
        [&[16, 3, 3, 3], &[130, 40], &[200, 7, 3, 3], &[70, 300], &[1, 5], &[96, 96, 1, 1], &[33, 2, 3, 1]];
    let (ps, ms, gs) = make_pmg(&shapes, 14, &mut Rng::seed(11));
    check_fused_vs_ref(
        dev,
        &ps,
        &ms,
        &gs,
        &[MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9],
        "mat",
        |_, _, _| {},
    );

    let eshapes: [&[usize]; 6] = [&[8, 12], &[20, 30], &[160, 1152], &[24, 40], &[260, 290], &[0, 5]];
    let (ps, mut ms, mut gs) = make_pmg(&eshapes, eshapes.len(), &mut Rng::seed(12));
    (ms[0], gs[0]) = (Tensor::zeros(eshapes[0]), Tensor::zeros(eshapes[0]));
    (ms[1], gs[1]) = (ms[1].mul_scalar(1e-8).unwrap(), gs[1].mul_scalar(1e-8).unwrap());
    let mut g3 = f32s(&gs[3]);
    g3[77] = f32::NAN;
    gs[3] = Tensor::from_vec(g3, eshapes[3]).unwrap();
    check_fused_vs_ref(
        dev,
        &ps,
        &ms,
        &gs,
        &[MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar3Cs9],
        "edge",
        |_, nest, got| {
            assert_eq!(f32s(&got[0]), f32s(&ps[0]));
            assert!(f32s(&got[1]).iter().zip(&f32s(&ps[1])).any(|(x, y)| (x - y).abs() > 1e-3));
            assert_eq!(f32s(&got[3]).iter().filter(|x| x.is_nan()).count(), if nest { 24 * 40 } else { 0 });
            assert_eq!(got[5].dims(), [0, 5]);
        },
    );

    let rng = &mut Rng::seed(41);
    let mut mixed = vec![1.0f32; 16 * 64];
    (mixed[0], mixed[500]) = (3e14, 1e14);
    let ops = [
        Tensor::rand_uniform([1, 1], -1.0, 1.0, rng),
        Tensor::rand_uniform([16, 16], -1.0, 1.0, rng),
        Tensor::rand_uniform([4, 4], -1.0, 1.0, rng),
        Tensor::rand_uniform([16, 64], -1.0, 1.0, rng),
    ];
    let oms = [
        Tensor::from_slice(&[2e19_f32], [1, 1]).unwrap(),
        Tensor::from_vec(vec![1e19_f32; 256], [16, 16]).unwrap(),
        Tensor::from_vec(vec![1e38_f32; 16], [4, 4]).unwrap(),
        Tensor::from_vec(mixed, [16, 64]).unwrap(),
    ];
    check_fused_vs_ref(
        dev,
        &ops,
        &oms,
        &oms,
        &[MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9],
        "overflow",
        |_, _, got| {
            for (bt, at) in ops.iter().zip(got) {
                let (b, a) = (f32s(bt), f32s(at));
                assert!(
                    a.iter().all(|v| v.is_finite()) && b.iter().zip(&a).any(|(x, y)| (x - y).abs() > 1e-3)
                );
            }
        },
    );
}

#[test]
fn musgd_multi_group_geomuon_alias_and_overflow() {
    let dev = gpu!();
    let shapes: [&[usize]; 5] = [&[32, 16, 3, 3], &[70, 24, 1, 1], &[80, 64, 1, 1], &[64, 1, 3, 3], &[32]];
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        run_5param_musgd(dev, shapes, 31, ortho, MuonGeoMode::Legacy, false, 3);
    }
    run_5param_musgd(dev, shapes, 77, MuonOrtho::Polar4, MuonGeoMode::Geo, true, 4);

    // Same-device bitwise NS5 parity: multi-group folded LRs (including legacy contract without muon_ortho)
    // must match explicit per-group GPU steps bit-for-bit.
    let mut rng_bw = Rng::seed(59);
    let (w0, w1, g0, g1) = (
        Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng_bw),
        Tensor::rand_uniform([12, 8], -0.5, 0.5, &mut rng_bw),
        Tensor::rand_uniform([8, 12], -0.2, 0.2, &mut rng_bw),
        Tensor::rand_uniform([12, 8], -0.2, 0.2, &mut rng_bw),
    );
    let (p0_m, p1_m, p0_s, p1_s) =
        (to_gpu_leaf(&w0, dev), to_gpu_leaf(&w1, dev), to_gpu_leaf(&w0, dev), to_gpu_leaf(&w1, dev));
    let (g0_g, g1_g) = (to_dev(&g0, dev), to_dev(&g1, dev));
    let mut multi = MuSgd::new(vec![
        ParamGroup::new("g0", vec![("w0".into(), p0_m.clone())]).lr(0.03).momentum(0.9).weight_decay(0.01),
        ParamGroup::new("g1", vec![("w1".into(), p1_m.clone())]).lr(0.07).momentum(0.9).weight_decay(0.01),
    ])
    .unwrap();
    let mut s0 = MuSgd::new(vec![
        ParamGroup::new("g0", vec![("w0".into(), p0_s.clone())]).lr(0.03).momentum(0.9).weight_decay(0.01),
    ])
    .unwrap();
    let mut s1 = MuSgd::new(vec![
        ParamGroup::new("g1", vec![("w1".into(), p1_s.clone())]).lr(0.07).momentum(0.9).weight_decay(0.01),
    ])
    .unwrap();
    let (mut gm, mut gs0, mut gs1) = (Grads::default(), Grads::default(), Grads::default());
    gm.insert(&p0_m, g0_g.clone());
    gm.insert(&p1_m, g1_g.clone());
    gs0.insert(&p0_s, g0_g);
    gs1.insert(&p1_s, g1_g);
    for _ in 0..2 {
        multi.step(&gm).unwrap();
        s0.step(&gs0).unwrap();
        s1.step(&gs1).unwrap();
    }
    let mut legacy_val = serde_json::to_value(multi.contract()).unwrap();
    legacy_val.as_object_mut().unwrap().remove("muon_ortho");
    let legacy_contract: folo_nn::optim::OptimContract = serde_json::from_value(legacy_val).unwrap();
    multi.apply_contract(&legacy_contract).unwrap();
    assert_eq!(multi.ortho(), MuonOrtho::Ns5);
    assert_eq!(
        f32s(&p0_m).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f32s(&p0_s).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        f32s(&p1_m).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f32s(&p1_s).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Cross-group grad alias + folded scale overflow fallback.
    let mut rng = Rng::seed(71);
    let (i0, i1, g0c) = (
        Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([8, 12], -0.3, 0.3, &mut rng),
    );
    let ((p0c, p1c), (p0g, p1g), g0g) = (
        (i0.detach().requires_grad_(), i1.detach().requires_grad_()),
        (to_gpu_leaf(&i0, dev), to_gpu_leaf(&i1, dev)),
        to_dev(&g0c, dev),
    );
    let mk_al = |a: &Tensor, b: &Tensor| {
        MuSgd::with_ortho(
            vec![
                ParamGroup::new("decay", vec![("w0".into(), a.clone())]).lr(0.05).momentum(0.9),
                ParamGroup::new("decay.cls", vec![("w1".into(), b.clone())]).lr(0.15).momentum(0.9),
            ],
            MuSgdWeights { muon: 0.5, sgd: 0.0 },
            MuonOrtho::Polar4,
        )
        .unwrap()
    };
    let (mut oc, mut og) = (mk_al(&p0c, &p1c), mk_al(&p0g, &p1g));
    for _ in 0..2 {
        let (mut gc, mut gg) = (Grads::default(), Grads::default());
        gc.insert(&p0c, g0c.clone());
        gc.insert(&p1c, p0c.detach());
        gg.insert(&p0g, g0g.clone());
        gg.insert(&p1g, p0g.detach());
        oc.step(&gc).unwrap();
        og.step(&gg).unwrap();
    }
    close_or_nan(&p0g, &p0c, "alias w0");
    close_or_nan(&p1g, &p1c, "alias w1");

    let (a0, a1) = (
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
    );
    let (p0, p1) = (to_gpu_leaf(&a0, dev), to_gpu_leaf(&a1, dev));
    let mut ov = MuSgd::with_ortho(
        vec![
            ParamGroup::new("decay", vec![("w0".into(), p0.clone())]).lr(1.0).momentum(0.9),
            ParamGroup::new("decay.cls", vec![("w1".into(), p1.clone())]).lr(2.0e38).momentum(0.9),
        ],
        MuSgdWeights { muon: 1.0, sgd: 0.0 },
        MuonOrtho::Polar4,
    )
    .unwrap();
    let mut gs = Grads::default();
    gs.insert(&p0, gpu_zeros(&[17, 5], dev));
    gs.insert(&p1, gpu_zeros(&[17, 5], dev));
    ov.step(&gs).unwrap();
    assert_bits_eq(&p0, &a0, "w0 overflow");
    assert_bits_eq(&p1, &a1, "w1 overflow");

    // Depthwise edge cases (no-nesterov, zero grad, huge 1e20 grad).
    for (name, nest, scale, sgd_w) in
        [("dw_no_nest", false, 0.5f32, 0.5f64), ("dw_zero", true, 0.0, 0.0), ("dw_huge", true, 1e20, 0.0)]
    {
        let dc = Tensor::rand_uniform([32, 1, 3, 3], -0.5, 0.5, &mut rng).requires_grad_();
        let dg = to_gpu_leaf(&dc, dev);
        let mk = |p: &Tensor| {
            MuSgd::with_ortho_and_geo(
                vec![
                    ParamGroup::new("decay", vec![("dw".into(), p.clone())])
                        .with_depthwise(vec![true])
                        .lr(0.02)
                        .momentum(0.9)
                        .weight_decay(5e-4)
                        .nesterov(nest),
                ],
                MuSgdWeights { muon: 1.0, sgd: sgd_w },
                MuonOrtho::Polar4,
                MuonGeoMode::Geo,
            )
            .unwrap()
        };
        let (mut oc, mut og) = (mk(&dc), mk(&dg));
        for _ in 0..2 {
            let g = if scale == 0.0 {
                Tensor::zeros([32, 1, 3, 3])
            } else {
                Tensor::rand_uniform([32, 1, 3, 3], -scale, scale, &mut rng)
            };
            let (gc, gg) = paired_grads(std::slice::from_ref(&dc), std::slice::from_ref(&dg), dev, |_, _| {
                Some(g.clone())
            });
            oc.step(&gc).unwrap();
            og.step(&gg).unwrap();
        }
        assert!(f32s(&dg).iter().all(|v| v.is_finite()), "{name}");
        close_or_nan(&dg, &dc, name);
    }
    assert_all_kernels_registered();
}
