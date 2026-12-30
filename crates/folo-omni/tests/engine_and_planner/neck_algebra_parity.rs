//! Parity, autograd/finite-difference gradient, GPU F16 AMP `GradScaler`, and GPU `ForwardPlans`
//! replay tests for `OmniNeck` algebraic optimizations (`p2_proj` `SPD->Conv2x2` & `Conv1x1` up-split).

use folo_nn::amp::{GradScaler, ScaleUpdate, unscale_};
use folo_vision::model::v2::space_to_depth_2x2;

use super::*;

fn ref_cast(t: &Tensor, dt: DType) -> Tensor {
    if t.dtype() == dt { t.clone() } else { t.to_dtype(dt).unwrap() }
}

fn ref_up(x: &Tensor, [th, tw]: [usize; 2]) -> Tensor {
    let (_, _, h, w) = x.dims4().unwrap();
    if th == 2 * h && tw == 2 * w {
        x.upsample_nearest2d(2).unwrap()
    } else if th == h && tw == w {
        x.clone()
    } else {
        x.upsample_nearest2d(2).unwrap().narrow(2, 0, th).unwrap().narrow(3, 0, tw).unwrap()
    }
}

fn ref_cat(first: Tensor, rest: &[&Tensor]) -> Tensor {
    let dt = first.dtype();
    let mut parts = Vec::with_capacity(1 + rest.len());
    parts.push(first);
    parts.extend(rest.iter().map(|t| ref_cast(t, dt)));
    Tensor::cat(&parts, 1).unwrap()
}

fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
    let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
    let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
    let stage = |proj: &ConvGnSilu, res: &GnResBlock, a: Tensor, rest: &[&Tensor]| {
        res.forward(&proj.forward(&ref_cat(a, rest)).unwrap()).unwrap()
    };
    let td4 = stage(&neck.td4_proj, &neck.td4_res, ref_up(&pyr.p5, [h4, w4]), &[&pyr.p4]);
    let p2_spd = neck.p2_proj.forward(&space_to_depth_2x2(&pyr.s2).unwrap()).unwrap();
    let n3 = stage(&neck.out3_proj, &neck.out3_res, ref_up(&td4, [h3, w3]), &[&pyr.p3, &p2_spd]);
    let n4 = stage(&neck.out4_proj, &neck.out4_res, neck.down3.forward(&n3).unwrap(), &[&td4]);
    let n5 = stage(&neck.out5_proj, &neck.out5_res, neck.down4.forward(&n4).unwrap(), &[&pyr.p5]);
    let n2 = neck.out2_proj.as_ref().zip(neck.out2_res.as_ref()).map(|(proj, res)| {
        let (_, _, h2, w2) = pyr.s2.dims4().unwrap();
        stage(proj, res, ref_up(&n3, [h2, w2]), &[&pyr.s2])
    });
    OmniNeckFeatures { n2, n3, n4, n5 }
}

fn make_pyramid(
    b: usize,
    hw2: [usize; 2],
    hw3: [usize; 2],
    hw4: [usize; 2],
    hw5: [usize; 2],
    rng: &mut Rng,
) -> PerceptionPyramid {
    let [c0, c1, c2, c3, c4, c5] = OmniScale::TinyTest.spec().encoder;
    PerceptionPyramid {
        s0: Tensor::zeros([b, c0, hw2[0] * 4, hw2[1] * 4]),
        s1: Tensor::zeros([b, c1, hw2[0] * 2, hw2[1] * 2]),
        s2: Tensor::randn([b, c2, hw2[0], hw2[1]], 0.0, 0.4, rng),
        p3: Tensor::randn([b, c3, hw3[0], hw3[1]], 0.0, 0.4, rng),
        p4: Tensor::randn([b, c4, hw4[0], hw4[1]], 0.0, 0.4, rng),
        p5: Tensor::randn([b, c5, hw5[0], hw5[1]], 0.0, 0.4, rng),
        scene_vec: Tensor::zeros([b, 2 * c5]),
    }
}

fn pyr_to(pyr: &PerceptionPyramid, dev: Device, dt: DType, req_grad: bool) -> PerceptionPyramid {
    let mv = |t: &Tensor| {
        let x = t.detach().to_dtype(dt).unwrap().to_device(dev).unwrap();
        if req_grad { x.requires_grad_() } else { x }
    };
    PerceptionPyramid {
        s0: mv(&pyr.s0),
        s1: mv(&pyr.s1),
        s2: mv(&pyr.s2),
        p3: mv(&pyr.p3),
        p4: mv(&pyr.p4),
        p5: mv(&pyr.p5),
        scene_vec: mv(&pyr.scene_vec),
    }
}

fn loss_weights(out: &OmniNeckFeatures, std: f32, rng: &mut Rng) -> [Tensor; 3] {
    [&out.n3, &out.n4, &out.n5].map(|t| Tensor::randn(t.dims(), 0.0, std, rng).to_device(t.device()).unwrap())
}

fn check_finite_difference(target: &Tensor, gradient: &[f32], loss: impl Fn() -> Tensor) {
    let values = target.to_vec::<f32>().unwrap();
    for idx in (0..values.len()).step_by((values.len() / 6).max(1)) {
        let _ng = no_grad();
        let eval = |delta: f32| {
            let mut v = values.clone();
            v[idx] += delta;
            target.copy_from(&Tensor::from_vec(v, target.dims()).unwrap()).unwrap();
            loss().to_vec::<f32>().unwrap()[0]
        };
        let num = (eval(1e-3) - eval(-1e-3)) / 2e-3;
        target.copy_from(&Tensor::from_vec(values.clone(), target.dims()).unwrap()).unwrap();
        assert!(
            (num - gradient[idx]).abs() <= 2e-2 + 2e-2 * num.abs(),
            "fd[{idx}]: {} vs {num}",
            gradient[idx]
        );
    }
}

fn neck_on(cfg: &OmniModelConfig, seed: u64, dev: Device, dt: DType) -> OmniNeck {
    let mut n = OmniNeck::new(cfg, &mut Rng::seed(seed)).unwrap();
    if dt != DType::F32 {
        n.to_dtype(dt).unwrap();
    }
    n.to_device(dev).unwrap();
    n.eval();
    n
}

fn check_vision_replays(base_m: &FoloOmniModel, dev: Device, sz: u32, phase: u8) {
    let nms = nms_conf_iou(0.25, 0.45);
    let img = make_test_image(sz, sz, phase);
    for dt in gpu_dtypes(dev) {
        let dm = clone_eval_on(base_m, dev, dt);
        for _ in 0..5 {
            let _ = dm.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        }
        assert_eq!((dm.vision_plan_replays(), dm.vision_plan_refusal()), (3, None));
    }
}

fn neck_pair_on(cfg: &OmniModelConfig, seed: u64, dev: Device) -> (OmniNeck, OmniNeck) {
    let mk = || {
        let mut n = OmniNeck::new(cfg, &mut Rng::seed(seed)).unwrap();
        if !dev.is_cpu() {
            n.to_device(dev).unwrap();
        }
        n
    };
    (mk(), mk())
}

/// Distance between neighbouring F16 values at the largest magnitude in `t`, at least the subnormal 2^-24. Tensor cores and the plain kernels
/// round at different points, so two correct F16 results can be a few of these apart.
fn f16_step(t: &Tensor) -> f32 {
    let max = to_cpu_f32(t).iter().fold(0.0f32, |m, v| m.max(v.abs()));
    (max.log2().floor() - 10.0).max(-24.0).exp2()
}

fn check_gpu_neck_grids(
    cfg: &OmniModelConfig,
    seed: u64,
    dev: Device,
    grids: &[(&str, PerceptionPyramid)],
    check_n2: bool,
) {
    let exact = neck_on(cfg, seed, dev, DType::F32);
    for dt in gpu_dtypes(dev) {
        let gn = neck_on(cfg, seed, dev, dt);
        let _ng = no_grad();
        for (lbl, pyr) in grids {
            let gp = pyr_to(pyr, dev, dt, false);
            let (got, want) = (gn.forward(&gp).unwrap(), ref_neck_forward(&gn, &gp));
            let chk = |g: &Tensor, w: &Tensor, what: &str| {
                let (md, me) = max_and_mean_abs_diff(g, w);
                let (max_tol, mean_tol) =
                    if dt == DType::F32 { (1e-5, 1e-5) } else { (4.0 * f16_step(w), 1e-3) };
                assert!(
                    md < max_tol && me < mean_tol,
                    "{lbl} {dt:?} {what}: max {md} (limit {max_tol}), mean {me} (limit {mean_tol})"
                );
            };
            let levels = |o: &OmniNeckFeatures| {
                if check_n2 {
                    vec![o.n2.clone().unwrap()]
                } else {
                    vec![o.n3.clone(), o.n4.clone(), o.n5.clone()]
                }
            };
            for (g, w) in levels(&got).iter().zip(&levels(&want)) {
                chk(g, w, "fused vs reference");
            }
            if dt != DType::F32 {
                let full = exact.forward(&pyr_to(pyr, dev, DType::F32, false)).unwrap();
                for (g, f) in levels(&got).iter().zip(&levels(&full)) {
                    chk(g, f, "fused vs F32");
                }
            }
        }
    }
}

fn neck_loss(out: &OmniNeckFeatures, w: &[Tensor; 3], mean: bool) -> Tensor {
    let f = |t: &Tensor, wt: &Tensor| {
        let p = t.to_dtype(DType::F32).unwrap().mul(wt).unwrap();
        if mean { p.mean_all().unwrap() } else { p.sum_all().unwrap() }
    };
    f(&out.n3, &w[0]).add(&f(&out.n4, &w[1])).unwrap().add(&f(&out.n5, &w[2])).unwrap()
}

#[test]
fn omni_neck_algebra_forward_autograd_amp_and_gpu_plans() {
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    let mut rng = Rng::seed(2010);
    let neck = OmniNeck::new(&cfg, &mut rng).unwrap();
    neck.eval();

    let grids = [
        ("even", make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng)),
        ("odd_p3p4", make_pyramid(2, [10, 10], [5, 5], [3, 3], [2, 2], &mut rng)),
        ("equal_p4p5", make_pyramid(1, [4, 4], [2, 2], [1, 1], [1, 1], &mut rng)),
        ("large_gpu", make_pyramid(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng)),
    ];

    for (lbl, pyr) in &grids[..3] {
        let g_grad = neck.forward(pyr).unwrap();
        let (g_ng, want) = {
            let _ng = no_grad();
            (neck.forward(pyr).unwrap(), ref_neck_forward(&neck, pyr))
        };
        for (a, b, w) in [
            (&g_grad.n3, &g_ng.n3, &want.n3),
            (&g_grad.n4, &g_ng.n4, &want.n4),
            (&g_grad.n5, &g_ng.n5, &want.n5),
        ] {
            assert_bits_eq(a, b, lbl);
            assert_max_abs(b, w, 1e-5, lbl);
        }
    }
    assert!(neck.forward(&make_pyramid(1, [7, 9], [4, 5], [2, 3], [1, 2], &mut rng)).is_err());

    for pyr in [&grids[0].1, &make_pyramid(1, [10, 6], [5, 3], [3, 2], [2, 1], &mut rng)] {
        let (n_opt, n_ref) = neck_pair_on(&cfg, 2021, Device::Cpu);
        let (p_opt, p_ref) =
            (pyr_to(pyr, Device::Cpu, DType::F32, true), pyr_to(pyr, Device::Cpu, DType::F32, true));
        let (o_opt, o_ref) = (n_opt.forward(&p_opt).unwrap(), ref_neck_forward(&n_ref, &p_ref));
        let ws = loss_weights(&o_opt, 0.5, &mut Rng::seed(2022));
        let (g_o, g_r) = (
            neck_loss(&o_opt, &ws, false).backward().unwrap(),
            neck_loss(&o_ref, &ws, false).backward().unwrap(),
        );
        for (a, b) in
            [(&p_opt.s2, &p_ref.s2), (&p_opt.p3, &p_ref.p3), (&p_opt.p4, &p_ref.p4), (&p_opt.p5, &p_ref.p5)]
        {
            assert_max_abs(g_o.get(a).unwrap(), g_r.get(b).unwrap(), 1e-4, "cpu input grad");
        }
        for ((_, t1), (_, t2)) in n_opt.named_parameters().into_iter().zip(n_ref.named_parameters()) {
            assert_max_abs(g_o.get(&t1).unwrap(), g_r.get(&t2).unwrap(), 1e-4, "cpu param grad");
        }
    }
    let n_fd = OmniNeck::new(&cfg, &mut Rng::seed(2025)).unwrap();
    let p_fd = pyr_to(
        &make_pyramid(1, [6, 6], [3, 3], [2, 2], [1, 1], &mut Rng::seed(2026)),
        Device::Cpu,
        DType::F32,
        true,
    );
    let o_fd = n_fd.forward(&p_fd).unwrap();
    let ws_fd = loss_weights(&o_fd, 0.3, &mut Rng::seed(2027));
    let fd_g = neck_loss(&o_fd, &ws_fd, false).backward().unwrap();
    for target in [
        &p_fd.s2,
        &p_fd.p5,
        &n_fd.p2_proj.conv.weight,
        &n_fd.td4_proj.conv.weight,
        &n_fd.out3_proj.conv.weight,
    ] {
        check_finite_difference(target, &fd_g.get(target).unwrap().to_vec::<f32>().unwrap(), || {
            neck_loss(&n_fd.forward(&p_fd).unwrap(), &ws_fd, false)
        });
    }

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_gpu_neck_grids(&cfg, 2010, dev, &grids, false);

    for pyr in [&grids[3].1, &make_pyramid(2, [66, 66], [33, 33], [17, 17], [9, 9], &mut rng)] {
        let (no, nr) = neck_pair_on(&cfg, 2041, dev);
        let (po, pr) = (pyr_to(pyr, dev, DType::F32, true), pyr_to(pyr, dev, DType::F32, true));
        let (oo, or) = (no.forward(&po).unwrap(), ref_neck_forward(&nr, &pr));
        let ws = loss_weights(&oo, 0.5, &mut Rng::seed(2042));
        let (go, gr) =
            (neck_loss(&oo, &ws, true).backward().unwrap(), neck_loss(&or, &ws, true).backward().unwrap());
        for ((_, t1), (_, t2)) in no.named_parameters().into_iter().zip(nr.named_parameters()) {
            assert_max_abs(go.get(&t1).unwrap(), gr.get(&t2).unwrap(), 5e-4, "gpu f32 param");
        }
        if !gpu_supports_f16(dev) {
            continue;
        }
        let (ao, ar) = neck_pair_on(&cfg, 2041, dev);
        let (pao, par) = (pyr_to(pyr, dev, DType::F16, true), pyr_to(pyr, dev, DType::F16, true));
        let (oao, oar) = (
            with_autocast(true, || ao.forward(&pao).unwrap()),
            with_autocast(true, || ref_neck_forward(&ar, &par)),
        );
        assert_eq!((oao.n3.dtype(), oao.n4.dtype(), oao.n5.dtype()), (DType::F16, DType::F16, DType::F16));
        let mut sc = GradScaler::new();
        let (gao, gar) = (
            neck_loss(&oao, &ws, true).mul_scalar(sc.scale() as f32).unwrap().backward().unwrap(),
            neck_loss(&oar, &ws, true).mul_scalar(sc.scale() as f32).unwrap().backward().unwrap(),
        );
        let (ap_o, ap_r) = (ao.named_parameters(), ar.named_parameters());
        let og: Vec<Tensor> = ap_o
            .iter()
            .map(|(_, t)| {
                let g = gao.get(t).unwrap();
                assert_eq!(g.dtype(), DType::F32);
                g.clone()
            })
            .collect();
        let rg: Vec<Tensor> = ap_r.iter().map(|(_, t)| gar.get(t).unwrap().clone()).collect();
        assert!(unscale_(&og.iter().collect::<Vec<_>>(), sc.inv_scale()).unwrap());
        assert!(unscale_(&rg.iter().collect::<Vec<_>>(), sc.inv_scale()).unwrap());
        assert_eq!(sc.update(false), ScaleUpdate::Kept);
        for (((name, _), g1), g2) in ap_o.iter().zip(&og).zip(&rg) {
            let (md, me) = max_and_mean_abs_diff(g1, g2);
            assert!(md < 2e-2 && me < 2e-3, "amp {name}: md={md} me={me}");
            if matches!(
                name.as_str(),
                "p2_proj.conv.weight" | "td4_proj.conv.weight" | "out3_proj.conv.weight"
            ) {
                assert!(to_cpu_f32(g1).iter().any(|v| v.abs() > 1e-6));
            }
        }
    }

    let base_m = make_tiny_model(disc_act(4), 2, 8, false, 2030);
    for sz in [64u32, 256] {
        check_vision_replays(&base_m, dev, sz, 7);
    }
}

#[test]
fn omni_neck_p2_algebra_forward_autograd_and_gpu_plans() {
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_p2_head(true);
    let mut rng = Rng::seed(2110);
    let neck = OmniNeck::new(&cfg, &mut rng).unwrap();
    neck.eval();

    let grids = [
        ("even", make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng)),
        ("odd_p3p4", make_pyramid(2, [10, 10], [5, 5], [3, 3], [2, 2], &mut rng)),
        ("large_gpu", make_pyramid(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng)),
    ];

    for (lbl, pyr) in &grids[..2] {
        let g_grad = neck.forward(pyr).unwrap();
        let (g_ng, want) = {
            let _ng = no_grad();
            (neck.forward(pyr).unwrap(), ref_neck_forward(&neck, pyr))
        };
        assert_bits_eq(g_grad.n2.as_ref().unwrap(), g_ng.n2.as_ref().unwrap(), lbl);
        assert_max_abs(g_ng.n2.as_ref().unwrap(), want.n2.as_ref().unwrap(), 1e-5, lbl);
    }

    let pyr = &grids[0].1;
    let (n_opt, n_ref) = neck_pair_on(&cfg, 2121, Device::Cpu);
    let (p_opt, p_ref) =
        (pyr_to(pyr, Device::Cpu, DType::F32, true), pyr_to(pyr, Device::Cpu, DType::F32, true));
    let (o_opt, o_ref) = (n_opt.forward(&p_opt).unwrap(), ref_neck_forward(&n_ref, &p_ref));
    let mut wr = Rng::seed(2122);
    let ws = loss_weights(&o_opt, 0.5, &mut wr);
    let w2 = Tensor::randn(o_opt.n2.as_ref().unwrap().dims(), 0.0, 0.5, &mut wr);
    let loss_with_n2 = |out: &OmniNeckFeatures| {
        let n2 = out.n2.as_ref().unwrap().to_dtype(DType::F32).unwrap().mul(&w2).unwrap().sum_all().unwrap();
        neck_loss(out, &ws, false).add(&n2).unwrap()
    };
    let (g_o, g_r) = (loss_with_n2(&o_opt).backward().unwrap(), loss_with_n2(&o_ref).backward().unwrap());
    assert_max_abs(g_o.get(&p_opt.s2).unwrap(), g_r.get(&p_ref.s2).unwrap(), 1e-4, "p2 cpu s2 grad");
    for ((name, t1), (_, t2)) in n_opt.named_parameters().into_iter().zip(n_ref.named_parameters()) {
        assert_max_abs(g_o.get(&t1).unwrap(), g_r.get(&t2).unwrap(), 1e-4, &format!("p2 grad {name}"));
    }
    let out2_w = &n_opt.out2_proj.as_ref().unwrap().conv.weight;
    let gvec = g_o.get(out2_w).unwrap().to_vec::<f32>().unwrap();
    assert!(gvec.iter().any(|v| v.abs() > 1e-5));
    check_finite_difference(out2_w, &gvec, || loss_with_n2(&n_opt.forward(&p_opt).unwrap()));

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_gpu_neck_grids(&cfg, 2110, dev, &grids, true);
    let base_m = new_model(tiny_disc_cfg([64, 64], 3, 2, 4).with_p2_head(true).with_o2o_head(true), 2130);
    check_vision_replays(&base_m, dev, 64, 9);
}
