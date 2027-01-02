//! MuSGD's fused Muon update (`Tensor::muon_step_many_`) against CPU tensor ops across Ns5 / Polar-FOLO /
//! Conv-GeoMuon, plus multi-group fused `MuSgd` (`decay` + `decay.cls`).

use folo_core::backend::MuonSettings;

use super::*;

fn up_all(ts: &[Tensor], dev: Device) -> Vec<Tensor> {
    ts.iter().map(|t| to_dev(t, dev)).collect()
}

#[track_caller]
fn close_or_nan(got: &Tensor, want: &Tensor, what: &str) {
    close_or_nan_tol(got, want, 2e-4, 2e-3, what);
}

#[track_caller]
fn close_nc(got: &Tensor, want: &Tensor, what: &str) {
    close_or_nan_tol(got, want, 1e-4, 1e-3, what);
}

fn muon_settings(ortho: MuonOrtho, mu: f32, nesterov: bool, lr: f32) -> MuonSettings {
    match ortho.cs9_schedule() {
        Some(cs9) => MuonSettings::from_cs9(mu, nesterov, cs9, NS_EPS, lr),
        None => MuonSettings::from_schedule(mu, nesterov, ortho.schedule(), ortho.schatten4(), NS_EPS, lr),
    }
}

fn make_paired_params(
    shapes: &[&[usize]],
    bn_idx: usize,
    rng: &mut Rng,
    dev: Device,
) -> (Vec<Tensor>, Vec<Tensor>) {
    let cpu_ps: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let (lo, hi) = if i == bn_idx { (0.5, 1.5) } else { (-0.5, 0.5) };
            Tensor::rand_uniform(*s, lo, hi, rng).requires_grad_()
        })
        .collect();
    let gpu_ps = cpu_ps.iter().map(|t| to_gpu_leaf(t, dev)).collect();
    (cpu_ps, gpu_ps)
}

fn assert_normuon_parity(co: &MuSgd, go: &MuSgd, tag: &str) {
    let mut checked = 0usize;
    for (gi, g) in co.groups().iter().enumerate() {
        for pi in 0..g.params.len() {
            match (co.normuon_buffer(gi, pi), go.normuon_buffer(gi, pi)) {
                (Some(vc), Some(vg)) => {
                    close_nc(vg, vc, &format!("{tag} v[{gi}][{pi}]"));
                    checked += 1;
                }
                (None, None) => {}
                (c, g) => {
                    panic!("{tag} v[{gi}][{pi}]: buffer mismatch (cpu={}, gpu={})", c.is_some(), g.is_some())
                }
            }
        }
    }
    assert!(checked > 0, "{tag}: expected at least one NorMuon buffer");
}

fn mk_group(name: &str, ps: Vec<(String, Tensor)>, dws: &[bool], lr: f64, mom: f64, wd: f64) -> ParamGroup {
    let g = ParamGroup::new(name, ps).lr(lr).momentum(mom).weight_decay(wd);
    if dws.is_empty() { g } else { g.with_depthwise(dws.to_vec()) }
}

fn mk_geo_musgd(groups: Vec<ParamGroup>, weights: MuSgdWeights, with_norm: bool) -> MuSgd {
    let opt = MuSgd::with_ortho_and_geo(groups, weights, MuonOrtho::Polar4, MuonGeoMode::Geo).unwrap();
    if with_norm { opt.with_normuon(0.95).unwrap() } else { opt }
}

fn muon_ext(
    ps: &[&Tensor],
    ms: &[&Tensor],
    gs: &[&Tensor],
    vs: Option<&[&Tensor]>,
    scales: &[f32],
    dws: &[bool],
    settings: &MuonSettings,
) -> bool {
    no_grad_run(|| Tensor::muon_step_many_ext_(ps, ms, gs, vs, scales, None, dws, settings).unwrap())
}

fn check_cross_group_alias_musgd(dev: Device, rng: &mut Rng, cautious: bool, with_norm: bool, label: &str) {
    let (i0, i1, g0c) = (
        Tensor::rand_uniform([8, 12], -0.5, 0.5, rng),
        Tensor::rand_uniform([8, 12], -0.5, 0.5, rng),
        Tensor::rand_uniform([8, 12], -0.3, 0.3, rng),
    );
    let ((p0c, p1c), (p0g, p1g), g0g) = (
        (i0.detach().requires_grad_(), i1.detach().requires_grad_()),
        (to_gpu_leaf(&i0, dev), to_gpu_leaf(&i1, dev)),
        to_dev(&g0c, dev),
    );
    let mk_al = |a: &Tensor, b: &Tensor| {
        let opt = MuSgd::with_ortho(
            vec![
                mk_group("decay", vec![("w0".into(), a.clone())], &[], 0.05, 0.9, 0.0).cautious(cautious),
                mk_group("decay.cls", vec![("w1".into(), b.clone())], &[], 0.15, 0.9, 0.0).cautious(cautious),
            ],
            MuSgdWeights { muon: 0.5, sgd: 0.0 },
            MuonOrtho::Polar4,
        )
        .unwrap();
        if with_norm { opt.with_normuon(0.95).unwrap() } else { opt }
    };
    let (mut oc, mut og) = (mk_al(&p0c, &p1c), mk_al(&p0g, &p1g));
    for _ in 0..2 {
        oc.step(&grads_map(&[(&p0c, g0c.clone()), (&p1c, p0c.detach())])).unwrap();
        og.step(&grads_map(&[(&p0g, g0g.clone()), (&p1g, p0g.detach())])).unwrap();
    }
    let cmp = if with_norm || cautious { close_nc } else { close_or_nan };
    cmp(&p0g, &p0c, &format!("{label} w0"));
    cmp(&p1g, &p1c, &format!("{label} w1"));
    if with_norm {
        assert_normuon_parity(&oc, &og, label);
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
    let scales: Vec<f32> = ms.iter().map(|m| muon_scale(m.dims())).collect();
    for &ortho in orthos {
        for nesterov in [false, true] {
            let (pg, mg, gg) = (up_all(ps, dev), up_all(ms, dev), up_all(gs, dev));
            let settings = muon_settings(ortho, 0.9, nesterov, 1.0);
            assert!(no_grad_run(|| {
                Tensor::muon_step_many_(&refs(&pg), &refs(&mg), &refs(&gg), &scales, &settings).unwrap()
            }));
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
            for (i, ((got, p), o)) in
                pg.iter().zip(ps).zip(&orthogonalize_many_with(&us, ortho).unwrap()).enumerate()
            {
                close_or_nan(
                    got,
                    &p.add(&o.mul_scalar(-1.0).unwrap()).unwrap(),
                    &format!("{ortho:?} nest={nesterov} {label}[{i}]"),
                );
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
    let (cp, gp) = make_paired_params(&shapes, 4, &mut rng, dev);
    let mk = |ps: &[Tensor]| {
        let (d0, d1): (&[bool], &[bool]) =
            if dw_mask { (&[false, false], &[false, true]) } else { (&[], &[]) };
        let groups = vec![
            mk_group(
                "decay",
                vec![("w0".into(), ps[0].clone()), ("w1".into(), ps[1].clone())],
                d0,
                0.02,
                0.937,
                5e-4,
            ),
            mk_group(
                "decay.cls",
                vec![("cls".into(), ps[2].clone()), ("dw".into(), ps[3].clone())],
                d1,
                0.06,
                0.937,
                5e-4,
            ),
            mk_group("bn", vec![("bn".into(), ps[4].clone())], &[], 0.02, 0.937, 0.0),
        ];
        MuSgd::with_ortho_and_geo(groups, MuSgdWeights { muon: 0.5, sgd: 0.5 }, ortho, geo).unwrap()
    };
    let (mut co, mut go) = (mk(&cp), mk(&gp));
    for _ in 0..steps {
        step_opt_pair(&mut co, &mut go, &cp, &gp, dev, |_, pc| {
            Some(Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, &mut rng))
        });
    }
    for (i, (pg, pc)) in gp.iter().zip(&cp).enumerate() {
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
    let ops: [Tensor; 4] =
        [&[1, 1][..], &[16, 16], &[4, 4], &[16, 64]].map(|s| Tensor::rand_uniform(s, -1.0, 1.0, rng));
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

/// A list may mix devices, also within one column count: CPU directions keep the bits they have alone, and every
/// direction comes back at its own index on its own device.
#[test]
fn gpu_companions_do_not_change_cpu_directions() {
    let dev = gpu!();
    let mut rng = Rng::seed(19);
    let cpu: Vec<Tensor> = [[32usize, 64], [64, 64], [7, 64], [48, 64], [64, 5], [16, 64]]
        .iter()
        .map(|s| Tensor::randn(*s, 0.0, 0.3, &mut rng))
        .collect();
    let on_gpu = |i: usize| i == 1 || i == 3;
    let us: Vec<Tensor> =
        cpu.iter().enumerate().map(|(i, t)| if on_gpu(i) { to_dev(t, dev) } else { t.clone() }).collect();
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar3Cs9] {
        let many = orthogonalize_many_with(&us, ortho).unwrap();
        for (i, (u, o)) in us.iter().zip(&many).enumerate() {
            let what = format!("{ortho:?} matrix {i}");
            assert_eq!((o.dims(), o.device()), (u.dims(), u.device()), "{what}");
            let alone = orthogonalize_with(&cpu[i], ortho).unwrap();
            if on_gpu(i) {
                close_or_nan(&to_dev(o, Device::Cpu), &alone, &what);
            } else {
                assert_bits_eq(o, &alone, &what);
            }
        }
    }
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
    let grp = |n, wn: &str, p: &Tensor, lr| mk_group(n, vec![(wn.into(), p.clone())], &[], lr, 0.9, 0.01);
    let mut multi = MuSgd::new(vec![grp("g0", "w0", &p0_m, 0.03), grp("g1", "w1", &p1_m, 0.07)]).unwrap();
    let mut s0 = MuSgd::new(vec![grp("g0", "w0", &p0_s, 0.03)]).unwrap();
    let mut s1 = MuSgd::new(vec![grp("g1", "w1", &p1_s, 0.07)]).unwrap();
    let (gm, gs0, gs1) = (
        grads_map(&[(&p0_m, g0_g.clone()), (&p1_m, g1_g.clone())]),
        grads_map(&[(&p0_s, g0_g)]),
        grads_map(&[(&p1_s, g1_g)]),
    );
    for _ in 0..2 {
        multi.step(&gm).unwrap();
        s0.step(&gs0).unwrap();
        s1.step(&gs1).unwrap();
    }
    let mut legacy_val = serde_json::to_value(multi.contract()).unwrap();
    legacy_val.as_object_mut().unwrap().remove("muon_ortho");
    multi.apply_contract(&serde_json::from_value(legacy_val).unwrap()).unwrap();
    assert_eq!(multi.ortho(), MuonOrtho::Ns5);
    assert_bits_eq(&p0_m, &p0_s, "multi vs single p0");
    assert_bits_eq(&p1_m, &p1_s, "multi vs single p1");

    // Cross-group grad alias + folded scale overflow fallback.
    let mut rng = Rng::seed(71);
    check_cross_group_alias_musgd(dev, &mut rng, false, false, "alias");

    let (a0, a1) = (
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
    );
    let (p0, p1) = (to_gpu_leaf(&a0, dev), to_gpu_leaf(&a1, dev));
    let mut ov = MuSgd::with_ortho(
        vec![
            mk_group("decay", vec![("w0".into(), p0.clone())], &[], 1.0, 0.9, 0.0),
            mk_group("decay.cls", vec![("w1".into(), p1.clone())], &[], 2.0e38, 0.9, 0.0),
        ],
        MuSgdWeights { muon: 1.0, sgd: 0.0 },
        MuonOrtho::Polar4,
    )
    .unwrap();
    ov.step(&grads_map(&[(&p0, gpu_zeros(&[17, 5], dev)), (&p1, gpu_zeros(&[17, 5], dev))])).unwrap();
    assert_bits_eq(&p0, &a0, "w0 overflow");
    assert_bits_eq(&p1, &a1, "w1 overflow");

    // Depthwise edge cases (no-nesterov, zero grad, huge 1e20 grad).
    for (name, nest, scale, sgd_w) in
        [("dw_no_nest", false, 0.5f32, 0.5f64), ("dw_zero", true, 0.0, 0.0), ("dw_huge", true, 1e20, 0.0)]
    {
        let dc = Tensor::rand_uniform([32, 1, 3, 3], -0.5, 0.5, &mut rng).requires_grad_();
        let dg = to_gpu_leaf(&dc, dev);
        let mk = |p: &Tensor| {
            let g =
                mk_group("decay", vec![("dw".into(), p.clone())], &[true], 0.02, 0.9, 5e-4).nesterov(nest);
            mk_geo_musgd(vec![g], MuSgdWeights { muon: 1.0, sgd: sgd_w }, false)
        };
        let (mut oc, mut og) = (mk(&dc), mk(&dg));
        for _ in 0..2 {
            let g = if scale == 0.0 {
                Tensor::zeros([32, 1, 3, 3])
            } else {
                Tensor::rand_uniform([32, 1, 3, 3], -scale, scale, &mut rng)
            };
            step_opt_pair(
                &mut oc,
                &mut og,
                std::slice::from_ref(&dc),
                std::slice::from_ref(&dg),
                dev,
                |_, _| Some(g.clone()),
            );
        }
        assert_all_finite(&dg, name);
        close_or_nan(&dg, &dc, name);
    }
    assert_all_kernels_registered();
}

#[test]
fn musgd_fused_gpu_normuon_and_cautious_parity() {
    let dev = gpu!();
    let shapes: [&[usize]; 10] = [
        &[32, 16, 3, 3],
        &[130, 40],
        &[40, 130],
        &[96, 96, 1, 1],
        &[290, 17],
        &[1, 5],
        &[5, 1],
        &[64, 1, 3, 3],
        &[300, 1, 5, 5],
        &[32],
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
        let (cp, gp) = make_paired_params(&shapes, 9, &mut rng, dev);
        let (is_geo, mixed_caut) = (geo == MuonGeoMode::Geo, tag == "both_polar4_mixed_caut");
        let mk = |ps: &[Tensor]| {
            let pick = |idxs: &[usize]| idxs.iter().map(|&i| (format!("w{i}"), ps[i].clone())).collect();
            let grp = |n, idxs: &[usize], m: &'static [bool], lr, mom, wd, nest, caut| {
                mk_group(n, pick(idxs), if is_geo { m } else { &[] }, lr, mom, wd)
                    .nesterov(nest)
                    .cautious(caut)
            };
            let groups = if multi_group {
                vec![
                    grp(
                        "decay",
                        &[0, 1, 2, 3, 7],
                        &[false, false, false, false, true],
                        0.02,
                        0.937,
                        5e-4,
                        nesterov,
                        cautious_all || mixed_caut,
                    ),
                    grp(
                        "decay.cls",
                        &[4, 5, 6, 8],
                        &[false, false, false, true],
                        0.06,
                        0.937,
                        5e-4,
                        nesterov,
                        cautious_all,
                    ),
                    grp("bn", &[9], &[], 0.02, 0.937, 0.0, true, cautious_all),
                ]
            } else {
                vec![
                    grp(
                        "decay",
                        &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                        &[false, false, false, false, false, false, false, true, true],
                        0.03,
                        0.9,
                        5e-4,
                        nesterov,
                        cautious_all,
                    ),
                    grp("bn", &[9], &[], 0.03, 0.0, 0.0, false, cautious_all),
                ]
            };
            let opt =
                MuSgd::with_ortho_and_geo(groups, MuSgdWeights { muon: 0.5, sgd: 0.5 }, ortho, geo).unwrap();
            if let Some(b2) = beta2 { opt.with_normuon(b2).unwrap() } else { opt }
        };
        let (mut co, mut go) = (mk(&cp), mk(&gp));
        for step in 0..steps {
            if tag == "both_polar4_geo_multi" && step <= 1 {
                let lr = if step == 0 { 0.0 } else { 0.02 };
                (co.groups_mut()[0].lr, go.groups_mut()[0].lr) = (lr, lr);
            }
            step_opt_pair(&mut co, &mut go, &cp, &gp, dev, |_, pc| {
                Some(Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, &mut rng))
            });
        }
        for (i, (pg, pc)) in gp.iter().zip(&cp).enumerate() {
            close_nc(pg, pc, &format!("{tag} p[{i}]"));
        }
        if beta2.is_some() {
            assert_normuon_parity(&co, &go, tag);
        }
    }

    // Work counters cover an entire context. Give just the dispatch probe a private device
    // so parallel optimizer tests on the shared GPU cannot consume its dispatch budget.
    let ctx = folo_gpu::GpuContext::new().unwrap();
    let dev = Device::Gpu(1);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let mut rng = Rng::seed(4242);
    let many_ps: Vec<Tensor> = (0..16)
        .map(|i| {
            let s: &[usize] = if i % 4 == 3 { &[32, 1, 3, 3] } else { &[32, 16, 3, 3] };
            to_gpu_leaf(&Tensor::rand_uniform(s, -0.5, 0.5, &mut rng), dev)
        })
        .collect();
    let dws = [false, false, false, true, false, false, false, true];
    let many_groups: Vec<ParamGroup> =
        [("decay", 0.02, "a", &many_ps[..8]), ("decay.cls", 0.06, "b", &many_ps[8..])]
            .into_iter()
            .map(|(n, lr, pfx, sl)| {
                let named = sl.iter().enumerate().map(|(i, p)| (format!("{pfx}{i}"), p.clone())).collect();
                mk_group(n, named, &dws, lr, 0.9, 0.0).cautious(true)
            })
            .collect();
    let mut fused_opt = mk_geo_musgd(many_groups, MuSgdWeights { muon: 0.5, sgd: 0.5 }, true);
    let mut gg = Grads::default();
    for p in &many_ps {
        gg.insert(p, to_dev(&Tensor::rand_uniform(p.shape().clone(), -0.2, 0.2, &mut rng), dev));
    }
    let before_d = ctx.work_stats().dispatches;
    fused_opt.step(&gg).unwrap();
    let used_d = ctx.work_stats().dispatches - before_d;
    assert!(
        (1..=120).contains(&used_d),
        "expected fused GPU NorMuon+Cautious fast path, got {used_d} dispatches"
    );
    assert_eq!(ctx.kernels_without_registry(), Vec::<String>::new());
    assert_all_kernels_registered();
}

#[test]
fn musgd_fused_gpu_normuon_cautious_edges_and_aliasing() {
    let dev = gpu!();
    let mut rng = Rng::seed(777);

    let mk = |ps: &[Tensor], names: &[&str], dws: &[bool], lr, mom, nest, with_norm| {
        let named = names.iter().zip(ps).map(|(n, p)| ((*n).into(), p.clone())).collect();
        mk_geo_musgd(
            vec![mk_group("decay", named, dws, lr, mom, 0.0).nesterov(nest).cautious(true)],
            MuSgdWeights { muon: 1.0, sgd: 0.0 },
            with_norm,
        )
    };
    let nc_settings = |nest: bool| {
        muon_settings(MuonOrtho::Polar4, 0.9, nest, 0.05).with_normuon(0.95, 1e-10).with_cautious(true)
    };

    // 1. All-disagreeing gradients (`active == 0`) on BOTH dense and depthwise, with and without NorMuon!
    for with_norm in [false, true] {
        let cp = vec![
            Tensor::rand_uniform([16, 24], -0.5, 0.5, &mut rng).requires_grad_(),
            Tensor::rand_uniform([16, 1, 3, 3], -0.5, 0.5, &mut rng).requires_grad_(),
        ];
        let gp: Vec<Tensor> = cp.iter().map(|t| to_gpu_leaf(t, dev)).collect();
        let (mut oc, mut og) = (
            mk(&cp, &["d", "dw"], &[false, true], 0.1, 0.95, false, with_norm),
            mk(&gp, &["d", "dw"], &[false, true], 0.1, 0.95, false, with_norm),
        );
        step_opt_pair(&mut oc, &mut og, &cp, &gp, dev, |_, p| Some(Tensor::full(p.shape().clone(), 10.0f32)));
        let mid: Vec<Vec<f32>> = gp.iter().map(f32s).collect();
        step_opt_pair(&mut oc, &mut og, &cp, &gp, dev, |_, p| {
            Some(Tensor::full(p.shape().clone(), -1e-4f32))
        });
        for (i, tag) in [(0, "dense"), (1, "dw")] {
            assert_eq!(f32s(&gp[i]), mid[i], "all-disagree {tag} with_norm={with_norm}");
            close_nc(&gp[i], &cp[i], &format!("all-disagree {tag} parity"));
        }
    }

    // 2. Tiny normal gradients (o*g underflows f32!) + zero gradients + huge gradients (1e20) + zero-size shapes!
    {
        let shapes: [&[usize]; 5] = [&[8, 12], &[12, 8], &[16, 1, 3, 3], &[0, 5], &[5, 0]];
        let mut ps_c: Vec<Tensor> =
            shapes.iter().map(|s| Tensor::rand_uniform(*s, -1.0, 1.0, &mut rng)).collect();
        ps_c[0] = Tensor::zeros([8, 12]);
        let [ms_c, gs_c] = [1e-10f32, 1e-37].map(|tiny| {
            vec![
                Tensor::full([8, 12], tiny),
                Tensor::zeros([12, 8]),
                Tensor::full([16, 1, 3, 3], 1e20),
                Tensor::zeros([0, 5]),
                Tensor::zeros([5, 0]),
            ]
        });
        let vs_c: Vec<Tensor> = shapes.iter().map(|s| Tensor::zeros([s[0]])).collect();
        let (ps_g, ms_g, gs_g, vs_g) =
            (up_all(&ps_c, dev), up_all(&ms_c, dev), up_all(&gs_c, dev), up_all(&vs_c, dev));
        let scales = [muon_scale_geo(&[8, 12]), muon_scale_geo(&[12, 8]), 1.0, 1.0, 1.0];
        let settings = nc_settings(false);
        assert!(muon_ext(
            &refs(&ps_g),
            &refs(&ms_g),
            &refs(&gs_g),
            Some(&refs(&vs_g)),
            &scales,
            &[false, false, true, false, false],
            &settings
        ));
        assert!(f32s(&ps_g[0]).iter().all(|a| a.is_finite() && *a < 0.0));
        assert_bits_eq(&ps_g[1], &ps_c[1], "zero grad param");
        assert_bits_eq(&vs_g[1], &vs_c[1], "zero grad v");
        assert!(
            f32s(&ps_g[2]).iter().all(|v| v.is_finite())
                && f32s(&vs_g[2]).iter().all(|v| v.is_finite() && *v > 0.0)
        );
        assert_eq!((ps_g[3].dims(), ps_g[4].dims()), (&[0, 5][..], &[5, 0][..]));
        assert_bits_eq(&vs_g[4], &vs_c[4], "5x0 v untouched");
    }

    // 3. NaN propagation under NorMuon + Cautious (dense and depthwise).
    for dw in [false, true] {
        let shape: &[usize] = if dw { &[8, 1, 3, 3] } else { &[8, 12] };
        let pc = Tensor::rand_uniform(shape, -0.5, 0.5, &mut rng).requires_grad_();
        let pg = to_gpu_leaf(&pc, dev);
        let (mut oc, mut og) = (
            mk(std::slice::from_ref(&pc), &["w"], &[dw], 0.05, 0.9, true, true),
            mk(std::slice::from_ref(&pg), &["w"], &[dw], 0.05, 0.9, true, true),
        );
        let mut gv = vec![0.2f32; pc.numel()];
        gv[3] = f32::NAN;
        let g = Tensor::from_vec(gv, shape).unwrap();
        step_opt_pair(&mut oc, &mut og, std::slice::from_ref(&pc), std::slice::from_ref(&pg), dev, |_, _| {
            Some(g.clone())
        });
        close_nc(&pg, &pc, if dw { "nan dw" } else { "nan dense" });
        assert!(f32s(&pg).iter().all(|v| v.is_nan()), "dw={dw} all NaN");
    }

    // 4. Aliasing safety: v-to-v alias, v-to-grad alias, and cross-group param-to-grad alias!
    {
        let mut ru = |s: &[usize], hi: f32| to_dev(&Tensor::rand_uniform(s, -hi, hi, &mut rng), dev);
        let (p0, p1, m0, m1, g0) =
            (ru(&[8, 12], 0.5), ru(&[8, 12], 0.5), ru(&[8, 12], 0.5), ru(&[8, 12], 0.5), ru(&[8, 12], 0.2));
        let v0 = gpu_zeros(&[8], dev);
        let settings = nc_settings(true);
        let (p0_before, v0_before) = (f32s(&p0), f32s(&v0));
        assert!(!muon_ext(
            &[&p0, &p1],
            &[&m0, &m1],
            &[&g0, &g0],
            Some(&[&v0, &v0]),
            &[1.0, 1.0],
            &[false, false],
            &settings
        ));
        let v_big = gpu_zeros(&[8, 1], dev);
        let (v_1d, p_s, m_s) = (v_big.reshape([8]).unwrap(), ru(&[8, 1], 0.5), ru(&[8, 1], 0.5));
        assert!(!muon_ext(&[&p_s], &[&m_s], &[&v_big], Some(&[&v_1d]), &[1.0], &[false], &settings));
        assert_eq!((f32s(&p0), f32s(&v0)), (p0_before, v0_before));
        check_cross_group_alias_musgd(dev, &mut rng, true, true, "norm+caut alias");
    }
    assert_all_kernels_registered();
}
