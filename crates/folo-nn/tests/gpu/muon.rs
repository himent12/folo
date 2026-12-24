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

#[track_caller]
fn close_norm_cautious(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{what}[{i}]: {a} vs {b}");
        assert!(b.is_nan() || (a - b).abs() <= 1e-4 + 1e-3 * b.abs(), "{what}[{i}]: {a} vs {b}");
    }
}

#[test]
fn musgd_fused_gpu_normuon_and_cautious_parity() {
    let dev = gpu!();
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    // Tall, wide, square, non-mult-4, >256 rows (dense & depthwise), 1x5, 5x1, plus 1-D BN param.
    let shapes: [&[usize]; 10] = [
        &[32, 16, 3, 3], // wide 4D (32 x 144)
        &[130, 40],      // tall 2D (trans=true)
        &[40, 130],      // wide 2D (trans=false)
        &[96, 96, 1, 1], // square 4D
        &[290, 17],      // tall >256 rows (trans=true, 2 workgroups in rowsq, >256 loop in update)
        &[1, 5],         // tiny wide
        &[5, 1],         // tiny tall
        &[64, 1, 3, 3],  // depthwise <=256 rows
        &[300, 1, 5, 5], // depthwise >256 rows
        &[32],           // BN (SGD-only)
    ];

    let configs = [
        ("normuon_polar4_geo", MuonOrtho::Polar4, MuonGeoMode::Geo, Some(0.95), false, true, true, 4),
        ("normuon_cs9_geo", MuonOrtho::Polar3Cs9, MuonGeoMode::Geo, Some(0.95), false, true, true, 3),
        ("normuon_ns5_legacy", MuonOrtho::Ns5, MuonGeoMode::Legacy, Some(0.0), false, false, false, 3),
        ("cautious_polar4_geo", MuonOrtho::Polar4, MuonGeoMode::Geo, None, true, true, true, 4),
        ("cautious_cs9_no_nest", MuonOrtho::Polar3Cs9, MuonGeoMode::Geo, None, true, false, true, 3),
        ("both_polar4_geo_multi", MuonOrtho::Polar4, MuonGeoMode::Geo, Some(0.95), true, true, true, 4),
        ("both_polar4_single", MuonOrtho::Polar4, MuonGeoMode::Geo, Some(0.95), true, true, false, 4),
        ("both_polar4_mixed_caut", MuonOrtho::Polar4, MuonGeoMode::Legacy, Some(0.95), false, true, true, 3),
    ];

    for (tag, ortho, geo, beta2, cautious_all, nesterov, multi_group, steps) in configs {
        let mut rng =
            Rng::seed(900 + steps as u64 + u64::from(cautious_all) * 17 + u64::from(multi_group) * 31);
        let cpu_ps: Vec<Tensor> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| {
                Tensor::rand_uniform(
                    *s,
                    if i == 9 { 0.5 } else { -0.5 },
                    if i == 9 { 1.5 } else { 0.5 },
                    &mut rng,
                )
                .requires_grad_()
            })
            .collect();
        let gpu_ps: Vec<Tensor> = cpu_ps.iter().map(|t| to_gpu_leaf(t, dev)).collect();
        let is_geo = geo == MuonGeoMode::Geo;
        let mixed_caut = tag == "both_polar4_mixed_caut";
        let mk = |ps: &[Tensor]| {
            let groups = if multi_group {
                let mut g0 = ParamGroup::new(
                    "decay",
                    vec![
                        ("w0".into(), ps[0].clone()),
                        ("w1".into(), ps[1].clone()),
                        ("w2".into(), ps[2].clone()),
                        ("w3".into(), ps[3].clone()),
                        ("dw0".into(), ps[7].clone()),
                    ],
                )
                .lr(0.02)
                .momentum(0.937)
                .weight_decay(5e-4)
                .nesterov(nesterov)
                .cautious(cautious_all || mixed_caut);
                let mut g1 = ParamGroup::new(
                    "decay.cls",
                    vec![
                        ("w4".into(), ps[4].clone()),
                        ("w5".into(), ps[5].clone()),
                        ("w6".into(), ps[6].clone()),
                        ("dw1".into(), ps[8].clone()),
                    ],
                )
                .lr(0.06)
                .momentum(0.937)
                .weight_decay(5e-4)
                .nesterov(nesterov)
                .cautious(cautious_all);
                if is_geo {
                    g0 = g0.with_depthwise(vec![false, false, false, false, true]);
                    g1 = g1.with_depthwise(vec![false, false, false, true]);
                }
                let g2 = ParamGroup::new("bn", vec![("bn".into(), ps[9].clone())])
                    .lr(0.02)
                    .momentum(0.937)
                    .cautious(cautious_all);
                vec![g0, g1, g2]
            } else {
                let mut g0 =
                    ParamGroup::new("decay", (0..9).map(|i| (format!("w{i}"), ps[i].clone())).collect())
                        .lr(0.03)
                        .momentum(0.9)
                        .weight_decay(5e-4)
                        .nesterov(nesterov)
                        .cautious(cautious_all);
                if is_geo {
                    g0 = g0.with_depthwise(vec![false, false, false, false, false, false, false, true, true]);
                }
                vec![
                    g0,
                    ParamGroup::new("bn", vec![("bn".into(), ps[9].clone())]).lr(0.03).cautious(cautious_all),
                ]
            };
            let mut opt =
                MuSgd::with_ortho_and_geo(groups, MuSgdWeights { muon: 0.5, sgd: 0.5 }, ortho, geo).unwrap();
            if let Some(b2) = beta2 {
                opt = opt.with_normuon(b2).unwrap();
            }
            opt
        };
        let (mut co, mut go) = (mk(&cpu_ps), mk(&gpu_ps));
        for step in 0..steps {
            // Exercise lr == 0 on step 0 for multi-group NorMuon+Cautious to confirm `v` still matches CPU!
            if tag == "both_polar4_geo_multi" && step == 0 {
                co.groups_mut()[0].lr = 0.0;
                go.groups_mut()[0].lr = 0.0;
            } else if tag == "both_polar4_geo_multi" && step == 1 {
                co.groups_mut()[0].lr = 0.02;
                go.groups_mut()[0].lr = 0.02;
            }
            let (gc, gg) = paired_grads(&cpu_ps, &gpu_ps, dev, |_, pc| {
                Some(Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, &mut rng))
            });
            co.step(&gc).unwrap();
            go.step(&gg).unwrap();
        }
        for (i, (pg, pc)) in gpu_ps.iter().zip(&cpu_ps).enumerate() {
            close_norm_cautious(pg, pc, &format!("{tag} p[{i}]"));
        }
        if beta2.is_some() {
            for (gi, g) in co.groups().iter().enumerate() {
                for pi in 0..g.params.len() {
                    if let (Some(vc), Some(vg)) = (co.normuon_buffer(gi, pi), go.normuon_buffer(gi, pi)) {
                        close_norm_cautious(vg, vc, &format!("{tag} v[{gi}][{pi}]"));
                    }
                }
            }
        }
    }

    // Verify fused GPU path keeps dispatch count tiny (does NOT fall back to per-tensor tensor ops).
    // Check with 16 params (unfused Muon+NorMuon+Cautious+CautiousSGD takes >400 dispatches; fused takes ~28).
    let mut rng = Rng::seed(4242);
    let many_ps: Vec<Tensor> = (0..16)
        .map(|i| {
            let s: &[usize] = if i % 4 == 3 { &[32, 1, 3, 3] } else { &[32, 16, 3, 3] };
            to_gpu_leaf(&Tensor::rand_uniform(s, -0.5, 0.5, &mut rng), dev)
        })
        .collect();
    let g0 = ParamGroup::new(
        "decay",
        many_ps[..8].iter().enumerate().map(|(i, p)| (format!("a{i}"), p.clone())).collect(),
    )
    .with_depthwise(vec![false, false, false, true, false, false, false, true])
    .lr(0.02)
    .momentum(0.9)
    .cautious(true);
    let g1 = ParamGroup::new(
        "decay.cls",
        many_ps[8..].iter().enumerate().map(|(i, p)| (format!("b{i}"), p.clone())).collect(),
    )
    .with_depthwise(vec![false, false, false, true, false, false, false, true])
    .lr(0.06)
    .momentum(0.9)
    .cautious(true);
    let mut fused_opt = MuSgd::with_ortho_and_geo(
        vec![g0, g1],
        MuSgdWeights { muon: 0.5, sgd: 0.5 },
        MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap()
    .with_normuon(0.95)
    .unwrap();
    let mut gg = Grads::default();
    for p in &many_ps {
        gg.insert(p, to_dev(&Tensor::rand_uniform(p.shape().clone(), -0.2, 0.2, &mut rng), dev));
    }
    let before_d = ctx.work_stats().dispatches;
    fused_opt.step(&gg).unwrap();
    let used_d = ctx.work_stats().dispatches - before_d;
    // Unfused per-tensor NorMuon + Cautious + Cautious SGD over 16 params takes >450 dispatches; fused takes ~30
    // (generous ceiling of 120 tolerates concurrent GPU tests sharing `ctx.work_stats()`).
    assert!(used_d <= 120, "expected fused GPU NorMuon+Cautious fast path, got {used_d} dispatches");
    assert_all_kernels_registered();
}

#[test]
fn musgd_fused_gpu_normuon_cautious_edges_and_aliasing() {
    let dev = gpu!();
    let mut rng = Rng::seed(777);

    // 1. All-disagreeing gradients (`active == 0`) on BOTH dense and depthwise, with and without NorMuon!
    for with_norm in [false, true] {
        let p_dense_c = Tensor::rand_uniform([16, 24], -0.5, 0.5, &mut rng).requires_grad_();
        let p_dw_c = Tensor::rand_uniform([16, 1, 3, 3], -0.5, 0.5, &mut rng).requires_grad_();
        let (p_dense_g, p_dw_g) = (to_gpu_leaf(&p_dense_c, dev), to_gpu_leaf(&p_dw_c, dev));
        let mk = |pd: &Tensor, pw: &Tensor| {
            let grp = ParamGroup::new("decay", vec![("d".into(), pd.clone()), ("dw".into(), pw.clone())])
                .with_depthwise(vec![false, true])
                .lr(0.1)
                .momentum(0.95)
                .nesterov(false)
                .cautious(true);
            let mut opt = MuSgd::with_ortho_and_geo(
                vec![grp],
                MuSgdWeights { muon: 1.0, sgd: 0.0 },
                MuonOrtho::Polar4,
                MuonGeoMode::Geo,
            )
            .unwrap();
            if with_norm {
                opt = opt.with_normuon(0.95).unwrap();
            }
            opt
        };
        let (mut oc, mut og) = (mk(&p_dense_c, &p_dw_c), mk(&p_dense_g, &p_dw_g));
        // Step 1: all positive gradients -> strong positive momentum and positive O.
        let (gc1, gg1) = paired_grads(
            &[p_dense_c.clone(), p_dw_c.clone()],
            &[p_dense_g.clone(), p_dw_g.clone()],
            dev,
            |_, p| Some(Tensor::full(p.shape().clone(), 10.0f32)),
        );
        oc.step(&gc1).unwrap();
        og.step(&gg1).unwrap();
        let (mid_d, mid_w) = (f32s(&p_dense_g), f32s(&p_dw_g));
        // Step 2: tiny negative gradients -> momentum stays positive, O stays positive, ALL signs disagree -> active == 0!
        let (gc2, gg2) = paired_grads(
            &[p_dense_c.clone(), p_dw_c.clone()],
            &[p_dense_g.clone(), p_dw_g.clone()],
            dev,
            |_, p| Some(Tensor::full(p.shape().clone(), -1e-4f32)),
        );
        oc.step(&gc2).unwrap();
        og.step(&gg2).unwrap();
        assert_eq!(f32s(&p_dense_g), mid_d, "all-disagree dense with_norm={with_norm}");
        assert_eq!(f32s(&p_dw_g), mid_w, "all-disagree dw with_norm={with_norm}");
        close_norm_cautious(&p_dense_g, &p_dense_c, "all-disagree dense parity");
        close_norm_cautious(&p_dw_g, &p_dw_c, "all-disagree dw parity");
    }

    // 2. Tiny normal gradients (o*g underflows f32!) + zero gradients + huge gradients (1e20) + zero-size shapes!
    {
        let shapes: [&[usize]; 5] = [&[8, 12], &[12, 8], &[16, 1, 3, 3], &[0, 5], &[5, 0]];
        let mut ps_c: Vec<Tensor> =
            shapes.iter().map(|s| Tensor::rand_uniform(*s, -1.0, 1.0, &mut rng)).collect();
        ps_c[0] = Tensor::zeros([8, 12]);
        let ms_c: Vec<Tensor> = vec![
            Tensor::full([8, 12], 1e-10f32),
            Tensor::zeros([12, 8]),
            Tensor::full([16, 1, 3, 3], 1e20f32),
            Tensor::zeros([0, 5]),
            Tensor::zeros([5, 0]),
        ];
        let gs_c: Vec<Tensor> = vec![
            Tensor::full([8, 12], 1e-37f32),
            Tensor::zeros([12, 8]),
            Tensor::full([16, 1, 3, 3], 1e20f32),
            Tensor::zeros([0, 5]),
            Tensor::zeros([5, 0]),
        ];
        let vs_c: Vec<Tensor> = shapes.iter().map(|s| Tensor::zeros([s[0]])).collect();
        let (ps_g, ms_g, gs_g, vs_g): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = (
            ps_c.iter().map(|t| to_dev(t, dev)).collect(),
            ms_c.iter().map(|t| to_dev(t, dev)).collect(),
            gs_c.iter().map(|t| to_dev(t, dev)).collect(),
            vs_c.iter().map(|t| to_dev(t, dev)).collect(),
        );
        let scales = [muon_scale_geo(&[8, 12]), muon_scale_geo(&[12, 8]), 1.0, 1.0, 1.0];
        let dws = [false, false, true, false, false];
        let settings = folo_core::backend::MuonSettings::from_schedule(
            0.9,
            false,
            MuonOrtho::Polar4.schedule(),
            true,
            NS_EPS,
            0.05,
        )
        .with_normuon(0.95, 1e-10)
        .with_cautious(true);
        {
            let _g = no_grad();
            assert!(
                Tensor::muon_step_many_ext_(
                    &refs(&ps_g),
                    &refs(&ms_g),
                    &refs(&gs_g),
                    Some(&refs(&vs_g)),
                    &scales,
                    None,
                    &dws,
                    &settings,
                )
                .unwrap()
            );
        }
        // Tiny normal o (~1e-3) and g (1e-37) have o*g underflow to 0, yet same_sign must still move strictly negative!
        assert!(f32s(&ps_g[0]).iter().all(|a| a.is_finite() && *a < 0.0));
        // Zero grad/momentum -> unchanged.
        assert_bits_eq(&ps_g[1], &ps_c[1], "zero grad param");
        assert_bits_eq(&vs_g[1], &vs_c[1], "zero grad v");
        // Huge 1e20 depthwise -> finite and updated.
        assert!(
            f32s(&ps_g[2]).iter().all(|v| v.is_finite())
                && f32s(&vs_g[2]).iter().all(|v| v.is_finite() && *v > 0.0)
        );
        // Zero-size shapes -> unchanged and no crash.
        assert_eq!(ps_g[3].dims(), [0, 5]);
        assert_eq!(ps_g[4].dims(), [5, 0]);
        assert_bits_eq(&vs_g[4], &vs_c[4], "5x0 v untouched");
    }

    // 3. NaN propagation under NorMuon + Cautious (dense and depthwise).
    for dw in [false, true] {
        let shape: &[usize] = if dw { &[8, 1, 3, 3] } else { &[8, 12] };
        let pc = Tensor::rand_uniform(shape, -0.5, 0.5, &mut rng).requires_grad_();
        let pg = to_gpu_leaf(&pc, dev);
        let mk = |p: &Tensor| {
            MuSgd::with_ortho_and_geo(
                vec![
                    ParamGroup::new("decay", vec![("w".into(), p.clone())])
                        .with_depthwise(vec![dw])
                        .lr(0.05)
                        .momentum(0.9)
                        .cautious(true),
                ],
                MuSgdWeights { muon: 1.0, sgd: 0.0 },
                MuonOrtho::Polar4,
                MuonGeoMode::Geo,
            )
            .unwrap()
            .with_normuon(0.95)
            .unwrap()
        };
        let (mut oc, mut og) = (mk(&pc), mk(&pg));
        let mut gv = vec![0.2f32; pc.numel()];
        gv[3] = f32::NAN;
        let g = Tensor::from_vec(gv, shape).unwrap();
        let (gc, gg) =
            paired_grads(std::slice::from_ref(&pc), std::slice::from_ref(&pg), dev, |_, _| Some(g.clone()));
        oc.step(&gc).unwrap();
        og.step(&gg).unwrap();
        close_norm_cautious(&pg, &pc, if dw { "nan dw" } else { "nan dense" });
        assert!(f32s(&pg).iter().all(|v| v.is_nan()), "dw={dw} all NaN");
    }

    // 4. Aliasing safety: v-to-v alias, v-to-grad alias, and cross-group param-to-grad alias!
    {
        let p0 = to_dev(&Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng), dev);
        let p1 = to_dev(&Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng), dev);
        let m0 = to_dev(&Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng), dev);
        let m1 = to_dev(&Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng), dev);
        let g0 = to_dev(&Tensor::rand_uniform([8, 12], -0.2, 0.2, &mut rng), dev);
        let v0 = gpu_zeros(&[8], dev);
        let settings = folo_core::backend::MuonSettings::from_schedule(
            0.9,
            true,
            MuonOrtho::Polar4.schedule(),
            true,
            NS_EPS,
            0.05,
        )
        .with_normuon(0.95, 1e-10)
        .with_cautious(true);
        let (p0_before, v0_before) = (f32s(&p0), f32s(&v0));
        {
            let _g = no_grad();
            // Duplicate v0 aliases itself -> must return Ok(false) without mutating.
            assert!(
                !Tensor::muon_step_many_ext_(
                    &[&p0, &p1],
                    &[&m0, &m1],
                    &[&g0, &g0],
                    Some(&[&v0, &v0]),
                    &[1.0, 1.0],
                    None,
                    &[false, false],
                    &settings,
                )
                .unwrap()
            );
            // Grad aliases v0 (same storage reshaped) -> must return Ok(false) without mutating.
            let v_big = gpu_zeros(&[8, 1], dev);
            let v_1d = v_big.reshape([8]).unwrap();
            let p_small = to_dev(&Tensor::rand_uniform([8, 1], -0.5, 0.5, &mut rng), dev);
            let m_small = to_dev(&Tensor::rand_uniform([8, 1], -0.5, 0.5, &mut rng), dev);
            assert!(
                !Tensor::muon_step_many_ext_(
                    &[&p_small],
                    &[&m_small],
                    &[&v_big],
                    Some(&[&v_1d]),
                    &[1.0],
                    None,
                    &[false],
                    &settings,
                )
                .unwrap()
            );
        }
        assert_eq!(f32s(&p0), p0_before);
        assert_eq!(f32s(&v0), v0_before);

        // Cross-group grad alias under MuSgd with NorMuon + Cautious must match CPU!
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
                    ParamGroup::new("decay", vec![("w0".into(), a.clone())])
                        .lr(0.05)
                        .momentum(0.9)
                        .cautious(true),
                    ParamGroup::new("decay.cls", vec![("w1".into(), b.clone())])
                        .lr(0.15)
                        .momentum(0.9)
                        .cautious(true),
                ],
                MuSgdWeights { muon: 0.5, sgd: 0.0 },
                MuonOrtho::Polar4,
            )
            .unwrap()
            .with_normuon(0.95)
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
        close_norm_cautious(&p0g, &p0c, "norm+caut alias w0");
        close_norm_cautious(&p1g, &p1c, "norm+caut alias w1");
        close_norm_cautious(
            og.normuon_buffer(0, 0).unwrap(),
            oc.normuon_buffer(0, 0).unwrap(),
            "norm+caut alias v0",
        );
        close_norm_cautious(
            og.normuon_buffer(1, 0).unwrap(),
            oc.normuon_buffer(1, 0).unwrap(),
            "norm+caut alias v1",
        );
    }
    assert_all_kernels_registered();
}
