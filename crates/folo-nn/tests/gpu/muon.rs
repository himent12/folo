//! MuSGD's fused Muon update (`Tensor::muon_step_many_`) against CPU tensor ops across Ns5 / Polar-FOLO /
//! Conv-GeoMuon, plus multi-group fused `MuSgd` (`decay` + `decay.cls`).

use super::*;

fn refs(v: &[Tensor]) -> Vec<&Tensor> {
    v.iter().collect()
}

#[track_caller]
fn close_or_nan(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    let (g, w) = (f32s(got), f32s(want));
    assert_eq!(g.len(), w.len(), "{what}: len");
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{what}[{i}]: got {a}, want {b}");
        assert!(b.is_nan() || (a - b).abs() <= 2e-4 + 2e-3 * b.abs(), "{what}[{i}]: got {a}, want {b}");
    }
}

fn make_pmg(shapes: &[&[usize]], count: usize, rng: &mut Rng) -> (Vec<Tensor>, Vec<Tensor>, Vec<Tensor>) {
    let (mut ps, mut ms, mut gs) =
        (Vec::with_capacity(count), Vec::with_capacity(count), Vec::with_capacity(count));
    for k in 0..count {
        let s = shapes[k % shapes.len()];
        ps.push(Tensor::rand_uniform(s, -1.0, 1.0, rng));
        ms.push(Tensor::rand_uniform(s, -1.0, 1.0, rng));
        gs.push(Tensor::rand_uniform(s, -0.5, 0.5, rng));
    }
    (ps, ms, gs)
}

fn fused(
    dev: Device,
    ps: &[Tensor],
    ms: &[Tensor],
    gs: &[Tensor],
    nesterov: bool,
    ortho: MuonOrtho,
) -> Vec<Tensor> {
    let up = |ts: &[Tensor]| ts.iter().map(|t| to_dev(t, dev)).collect::<Vec<_>>();
    let (pg, mg, gg) = (up(ps), up(ms), up(gs));
    let scales: Vec<f32> = ms.iter().map(|m| muon_scale(m.dims())).collect();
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
    let _g = no_grad();
    assert!(
        Tensor::muon_step_many_(&refs(&pg), &refs(&mg), &refs(&gg), &scales, &settings).unwrap(),
        "GPU kernel"
    );
    assert_eq!((mg.len(), gg.len()), (ms.len(), gs.len()));
    for (a, b) in mg.iter().zip(ms).chain(gg.iter().zip(gs)) {
        assert_bits_eq(a, b, "momenta and gradients are only read");
    }
    pg
}

fn reference(ps: &[Tensor], ms: &[Tensor], gs: &[Tensor], nesterov: bool, ortho: MuonOrtho) -> Vec<Tensor> {
    let mu = 0.9f32;
    assert_eq!(ms.len(), gs.len());
    let us: Vec<Tensor> = ms
        .iter()
        .zip(gs)
        .map(|(m, g)| {
            if nesterov {
                g.mul_scalar(1.0 - mu).unwrap().add(&m.mul_scalar(mu).unwrap()).unwrap()
            } else {
                m.clone()
            }
        })
        .collect();
    let os = orthogonalize_many_with(&us, ortho).unwrap();
    assert_eq!(ps.len(), os.len());
    ps.iter().zip(&os).map(|(p, o)| p.add(&o.mul_scalar(-1.0).unwrap()).unwrap()).collect()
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
    for &ortho in orthos {
        for nesterov in [false, true] {
            let (got, want) =
                (fused(dev, ps, ms, gs, nesterov, ortho), reference(ps, ms, gs, nesterov, ortho));
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                close_or_nan(
                    g,
                    w,
                    &format!("{ortho:?} nesterov {nesterov}: {label}[{i}] {:?}", ps[i].dims()),
                );
            }
            extra(ortho, nesterov, &got);
        }
    }
}

fn run_cpu_gpu_steps(
    dev: Device,
    ps: (&[Tensor], &[Tensor]),
    opts: (&mut dyn Optimizer, &mut dyn Optimizer),
    steps: usize,
    rng: &mut Rng,
    label: &str,
) {
    let ((cpu_ps, gpu_ps), (cpu_opt, gpu_opt)) = (ps, opts);
    for _ in 0..steps {
        let (gc, gg) = paired_grads(cpu_ps, gpu_ps, dev, |_, pc| {
            Some(Tensor::rand_uniform(pc.shape().clone(), -0.3, 0.3, rng))
        });
        cpu_opt.step(&gc).unwrap();
        gpu_opt.step(&gg).unwrap();
    }
    assert_eq!(gpu_ps.len(), cpu_ps.len());
    for (i, (pg, pc)) in gpu_ps.iter().zip(cpu_ps).enumerate() {
        close_or_nan(pg, pc, &format!("{label} param {i} {:?}", pc.dims()));
    }
}

fn make_5param_musgd(
    dev: Device,
    shapes: [&[usize]; 5],
    seed: u64,
    ortho: MuonOrtho,
    geo: MuonGeoMode,
    dw_mask: bool,
) -> (Vec<Tensor>, Vec<Tensor>, MuSgd, MuSgd, Rng) {
    let mut rng = Rng::seed(seed);
    let cpu_ps: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let (lo, hi) = if i == 4 { (0.5, 1.5) } else { (-0.5, 0.5) };
            Tensor::rand_uniform(*s, lo, hi, &mut rng).requires_grad_()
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
    let (cpu_opt, gpu_opt) = (mk(&cpu_ps), mk(&gpu_ps));
    (cpu_ps, gpu_ps, cpu_opt, gpu_opt, rng)
}

#[test]
fn fused_muon_matches_tensor_ops() {
    let dev = gpu!();
    let shapes: [&[usize]; 9] = [
        &[16, 3, 3, 3],
        &[130, 40],
        &[200, 7, 3, 3],
        &[70, 300],
        &[1, 5],
        &[5, 1, 1, 1],
        &[96, 96, 1, 1],
        &[3, 9],
        &[33, 2, 3, 1],
    ];
    let (ps, ms, gs) = make_pmg(&shapes, 20, &mut Rng::seed(11));
    check_fused_vs_ref(
        dev,
        &ps,
        &ms,
        &gs,
        &[MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9],
        "matrix",
        |_, _, _| {},
    );
}

#[test]
fn fused_muon_edge_cases() {
    let dev = gpu!();
    let shapes: [&[usize]; 7] =
        [&[8, 12], &[20, 30], &[160, 1152], &[24, 40], &[260, 290], &[16, 3, 3, 3], &[0, 5]];
    let (ps, mut ms, mut gs) = make_pmg(&shapes, shapes.len(), &mut Rng::seed(12));
    (ms[0], gs[0]) = (Tensor::zeros(shapes[0]), Tensor::zeros(shapes[0]));
    (ms[1], gs[1]) = (ms[1].mul_scalar(1e-8).unwrap(), gs[1].mul_scalar(1e-8).unwrap());
    let mut g3 = f32s(&gs[3]);
    g3[77] = f32::NAN;
    gs[3] = Tensor::from_vec(g3, shapes[3]).unwrap();
    check_fused_vs_ref(
        dev,
        &ps,
        &ms,
        &gs,
        &[MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar3Cs9],
        "matrix",
        |ortho, nesterov, got| {
            assert_eq!(f32s(&got[0]), f32s(&ps[0]), "{ortho:?} zero");
            let (a, b) = (f32s(&got[1]), f32s(&ps[1]));
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3), "{ortho:?} near zero");
            let nans = f32s(&got[3]).iter().filter(|x| x.is_nan()).count();
            assert_eq!(nans, if nesterov { 24 * 40 } else { 0 }, "{ortho:?} nesterov {nesterov}: NaN grad");
            assert_eq!(got[6].dims(), [0, 5]);
        },
    );
}

#[test]
fn musgd_multi_group_gpu_matches_cpu() {
    let dev = gpu!();
    let shapes: [&[usize]; 5] = [&[32, 16, 3, 3], &[70, 24, 1, 1], &[80, 64, 1, 1], &[64, 1, 3, 3], &[32]];
    for ortho in [MuonOrtho::Ns5, MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9] {
        let (cpu_ps, gpu_ps, mut cpu_opt, mut gpu_opt, mut rng) =
            make_5param_musgd(dev, shapes, 31, ortho, MuonGeoMode::Legacy, false);
        run_cpu_gpu_steps(
            dev,
            (&cpu_ps, &gpu_ps),
            (&mut cpu_opt, &mut gpu_opt),
            3,
            &mut rng,
            &format!("{ortho:?} multi-group"),
        );
    }
    assert_all_kernels_registered();
}

#[test]
fn fused_muon_frobenius_overflow_finite() {
    let dev = gpu!();
    let rng = &mut Rng::seed(41);
    let ps = [
        Tensor::rand_uniform([1, 1], -1.0, 1.0, rng),
        Tensor::rand_uniform([16, 16], -1.0, 1.0, rng),
        Tensor::rand_uniform([4, 4], -1.0, 1.0, rng),
        Tensor::rand_uniform([16, 64], -1.0, 1.0, rng),
    ];
    let mut mixed = vec![1.0_f32; 16 * 64];
    (mixed[0], mixed[500]) = (3e14, 1e14);
    let ms = [
        Tensor::from_slice(&[2e19_f32], [1, 1]).unwrap(),
        Tensor::from_vec(vec![1e19_f32; 16 * 16], [16, 16]).unwrap(),
        Tensor::from_vec(vec![1e38_f32; 16], [4, 4]).unwrap(),
        Tensor::from_vec(mixed, [16, 64]).unwrap(),
    ];
    let gs = ms.clone();
    check_fused_vs_ref(
        dev,
        &ps,
        &ms,
        &gs,
        &[MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Polar3Cs9],
        "overflow",
        |ortho, nesterov, got| {
            assert_eq!(ps.len(), got.len());
            for (i, (before_t, after_t)) in ps.iter().zip(got).enumerate() {
                let (before, after) = (f32s(before_t), f32s(after_t));
                assert_eq!(before.len(), after.len());
                assert!(
                    after.iter().all(|v| v.is_finite())
                        && before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-3),
                    "{ortho:?} nesterov {nesterov}: overflow[{i}]"
                );
            }
        },
    );
}

#[test]
fn polar_cross_group_grad_alias_matches_cpu() {
    let dev = gpu!();
    let mut rng = Rng::seed(71);
    let (init0, init1) = (
        Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([8, 12], -0.5, 0.5, &mut rng),
    );
    let g0_cpu = Tensor::rand_uniform([8, 12], -0.3, 0.3, &mut rng);
    let (p0_cpu, p1_cpu) = (init0.detach().requires_grad_(), init1.detach().requires_grad_());
    let (p0_gpu, p1_gpu) = (to_gpu_leaf(&init0, dev), to_gpu_leaf(&init1, dev));
    let g0_gpu = to_dev(&g0_cpu, dev);

    let make_opt = |p0: &Tensor, p1: &Tensor| {
        MuSgd::with_ortho(
            vec![
                ParamGroup::new("decay", vec![("w0".into(), p0.clone())]).lr(0.05).momentum(0.9),
                ParamGroup::new("decay.cls", vec![("w1".into(), p1.clone())]).lr(0.15).momentum(0.9),
            ],
            MuSgdWeights { muon: 0.5, sgd: 0.0 },
            MuonOrtho::Polar4,
        )
        .unwrap()
    };
    let (mut cpu_opt, mut gpu_opt) = (make_opt(&p0_cpu, &p1_cpu), make_opt(&p0_gpu, &p1_gpu));
    for _ in 0..2 {
        let (mut g_cpu, mut g_gpu) = (Grads::default(), Grads::default());
        g_cpu.insert(&p0_cpu, g0_cpu.clone());
        g_cpu.insert(&p1_cpu, p0_cpu.detach());
        g_gpu.insert(&p0_gpu, g0_gpu.clone());
        g_gpu.insert(&p1_gpu, p0_gpu.detach());
        assert!(
            p0_cpu.same_storage(g_cpu.get(&p1_cpu).unwrap())
                && p0_gpu.same_storage(g_gpu.get(&p1_gpu).unwrap())
        );
        cpu_opt.step(&g_cpu).unwrap();
        gpu_opt.step(&g_gpu).unwrap();
    }
    close_or_nan(&p0_gpu, &p0_cpu, "cross-group alias w0");
    close_or_nan(&p1_gpu, &p1_cpu, "cross-group alias w1");
}

#[test]
fn polar_folded_scale_overflow_falls_back_cleanly() {
    let dev = gpu!();
    let mut rng = Rng::seed(61);
    let (p0_init, p1_init) = (
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
        Tensor::rand_uniform([17, 5], -1.0, 1.0, &mut rng),
    );
    let (p0, p1) = (to_gpu_leaf(&p0_init, dev), to_gpu_leaf(&p1_init, dev));
    let mut opt = MuSgd::with_ortho(
        vec![
            ParamGroup::new("decay", vec![("w0".into(), p0.clone())]).lr(1.0).momentum(0.9),
            ParamGroup::new("decay.cls", vec![("w1".into(), p1.clone())]).lr(2.0e38).momentum(0.9),
        ],
        MuSgdWeights { muon: 1.0, sgd: 0.0 },
        MuonOrtho::Polar4,
    )
    .unwrap();
    let mut grads = Grads::default();
    grads.insert(&p0, gpu_zeros(&[17, 5], dev));
    grads.insert(&p1, gpu_zeros(&[17, 5], dev));
    opt.step(&grads).unwrap();
    assert_bits_eq(&p0, &p0_init, "w0 folded scale overflow");
    assert_bits_eq(&p1, &p1_init, "w1 folded scale overflow");
}

#[test]
fn ns5_multi_group_matches_per_group_steps() {
    let dev = gpu!();
    let mut rng = Rng::seed(53);
    let shapes: [&[usize]; 3] = [&[13, 7, 3, 1], &[17, 5], &[9, 4, 2, 1]];
    let init: Vec<Tensor> = shapes.iter().map(|s| Tensor::rand_uniform(*s, -1.0, 1.0, &mut rng)).collect();
    let mk_ps = || init.iter().map(|t| to_gpu_leaf(t, dev)).collect::<Vec<_>>();
    let (ps_opt, ps_res, ps_ref) = (mk_ps(), mk_ps(), mk_ps());
    let ms_ref: Vec<Tensor> = shapes.iter().map(|s| gpu_zeros(s, dev)).collect();

    let (weights, lr0, lr1, mu, wd) =
        (MuSgdWeights { muon: 0.2, sgd: 1.0 }, 0.02_f64, 0.06_f64, 0.937_f64, 5e-4_f64);
    let make_groups = |ps: &[Tensor]| {
        vec![
            ParamGroup::new("decay", vec![("w0".into(), ps[0].clone()), ("w1".into(), ps[1].clone())])
                .lr(lr0)
                .momentum(mu)
                .weight_decay(wd),
            ParamGroup::new("decay.cls", vec![("w2".into(), ps[2].clone())])
                .lr(lr1)
                .momentum(mu)
                .weight_decay(wd),
        ]
    };
    let mut opt = MuSgd::with_ortho(make_groups(&ps_opt), weights, MuonOrtho::Ns5).unwrap();
    let legacy_contract = opt.contract();
    assert_eq!(legacy_contract.muon_ortho, None);
    let mut resumed = MuSgd::with_weights(make_groups(&ps_res), weights).unwrap();
    assert_eq!(resumed.ortho(), MuonOrtho::Polar4);
    resumed.apply_contract(&legacy_contract).unwrap();
    assert_eq!(resumed.ortho(), MuonOrtho::Ns5);
    let mut sgd_ref = Sgd::new(make_groups(&ps_ref)).unwrap();

    for _ in 0..2 {
        let gs: Vec<Tensor> =
            shapes.iter().map(|s| to_dev(&Tensor::rand_uniform(*s, -0.3, 0.3, &mut rng), dev)).collect();
        let (mut g_opt, mut g_res, mut g_ref) = (Grads::default(), Grads::default(), Grads::default());
        assert_eq!((ps_opt.len(), ps_res.len(), ps_ref.len()), (gs.len(), gs.len(), gs.len()));
        for (((po, pr), pf), g) in ps_opt.iter().zip(&ps_res).zip(&ps_ref).zip(&gs) {
            g_opt.insert(po, g.clone());
            g_res.insert(pr, g.clone());
            g_ref.insert(pf, g.clone());
        }
        opt.step(&g_opt).unwrap();
        resumed.step(&g_res).unwrap();
        {
            let _ng = no_grad();
            let mu32 = mu as f32;
            let step_axpby = folo_core::backend::OptimStep::Axpby { a: mu32, b: 1.0 - mu32 };
            for (idxs, lr) in [
                (&[0usize, 1][..], (weights.muon * lr0) as f32),
                (&[2usize][..], (weights.muon * lr1) as f32),
            ] {
                let p_sl: Vec<&Tensor> = idxs.iter().map(|&i| &ps_ref[i]).collect();
                let m_sl: Vec<&Tensor> = idxs.iter().map(|&i| &ms_ref[i]).collect();
                let g_sl: Vec<&Tensor> = idxs.iter().map(|&i| &gs[i]).collect();
                assert!(
                    Tensor::optimizer_step_many_(&m_sl, &g_sl, &vec![Vec::new(); idxs.len()], &step_axpby)
                        .unwrap()
                );
                let scales: Vec<f32> = p_sl.iter().map(|p| muon_scale(p.dims())).collect();
                assert!(scales.iter().all(|&s| s > 1.0));
                let settings = folo_core::backend::MuonSettings::from_schedule(
                    mu32,
                    true,
                    MuonOrtho::Ns5.schedule(),
                    false,
                    NS_EPS,
                    lr,
                );
                assert!(Tensor::muon_step_many_(&p_sl, &m_sl, &g_sl, &scales, &settings).unwrap());
            }
        }
        sgd_ref.step(&g_ref).unwrap();
    }
    assert_eq!((ps_opt.len(), ps_res.len(), ps_ref.len()), (shapes.len(), shapes.len(), shapes.len()));
    for (i, (((po, pr), pf), shape)) in ps_opt.iter().zip(&ps_res).zip(&ps_ref).zip(&shapes).enumerate() {
        assert_bits_eq(po, pf, &format!("Ns5 param {i} {shape:?}"));
        assert_bits_eq(pr, pf, &format!("pre-Polar resume param {i} {shape:?}"));
    }
}

#[test]
fn conv_geomuon_gpu_matches_cpu() {
    let dev = gpu!();
    let shapes: [&[usize]; 5] = [&[32, 16, 3, 3], &[128, 16, 1, 1], &[64, 64, 1, 1], &[64, 1, 3, 3], &[32]];
    let (cpu_ps, gpu_ps, mut cpu_opt, mut gpu_opt, mut rng) =
        make_5param_musgd(dev, shapes, 77, MuonOrtho::Polar4, MuonGeoMode::Geo, true);
    run_cpu_gpu_steps(dev, (&cpu_ps, &gpu_ps), (&mut cpu_opt, &mut gpu_opt), 4, &mut rng, "Geo");

    for (case_name, nesterov, scale, sgd_w) in [
        ("dw_no_nesterov", false, 0.5f32, 0.5f64),
        ("dw_zero_grad", true, 0.0, 0.0),
        ("dw_huge_grad", true, 1e20, 0.0),
    ] {
        let dw_c = Tensor::rand_uniform([32, 1, 3, 3], -0.5, 0.5, &mut rng).requires_grad_();
        let dw_g = to_gpu_leaf(&dw_c, dev);
        let mk_dw = |p: &Tensor| {
            MuSgd::with_ortho_and_geo(
                vec![
                    ParamGroup::new("decay", vec![("dw".into(), p.clone())])
                        .with_depthwise(vec![true])
                        .lr(0.02)
                        .momentum(0.9)
                        .weight_decay(5e-4)
                        .nesterov(nesterov),
                ],
                MuSgdWeights { muon: 1.0, sgd: sgd_w },
                MuonOrtho::Polar4,
                MuonGeoMode::Geo,
            )
            .unwrap()
        };
        let (mut oc, mut og) = (mk_dw(&dw_c), mk_dw(&dw_g));
        for _ in 0..2 {
            let g = if scale == 0.0 {
                Tensor::zeros([32, 1, 3, 3])
            } else {
                Tensor::rand_uniform([32, 1, 3, 3], -scale, scale, &mut rng)
            };
            let (gc, gg) =
                paired_grads(std::slice::from_ref(&dw_c), std::slice::from_ref(&dw_g), dev, |_, _| {
                    Some(g.clone())
                });
            oc.step(&gc).unwrap();
            og.step(&gg).unwrap();
        }
        assert!(f32s(&dw_g).iter().all(|v| v.is_finite()), "{case_name}: non-finite GPU weight");
        close_or_nan(&dw_g, &dw_c, case_name);
    }
    assert_all_kernels_registered();
}
