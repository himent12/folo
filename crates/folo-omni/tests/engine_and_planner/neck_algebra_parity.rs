//! Parity, autograd/finite-difference gradient, GPU F16 AMP `GradScaler`, and GPU `ForwardPlans`
//! replay tests for `OmniNeck` algebraic optimizations (`p2_proj` `SPD->Conv2x2` & `Conv1x1` up-split).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_nn::Module;
use folo_nn::amp::{GradScaler, ScaleUpdate, unscale_};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, space_to_depth_2x2};
use folo_vision::nms::NmsConfig;
use folo_world::WorldActionConfig;

use folo_omni::{OmniNeck, OmniNeckFeatures, OmniScale, PerceptionPyramid};

use super::{
    assert_bits_eq, assert_max_abs, clone_eval_on, gpu, gpu_plan_lock, gpu_supports_f16, make_test_image,
    make_tiny_model, max_and_mean_abs_diff, tiny_disc_cfg, to_cpu_f32,
};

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

fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
    let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
    let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
    let up5 = ref_up(&pyr.p5, [h4, w4]);
    let td4 = neck
        .td4_res
        .forward(
            &neck
                .td4_proj
                .forward(&Tensor::cat(&[up5.clone(), ref_cast(&pyr.p4, up5.dtype())], 1).unwrap())
                .unwrap(),
        )
        .unwrap();
    let p2_spd = neck.p2_proj.forward(&space_to_depth_2x2(&pyr.s2).unwrap()).unwrap();
    let up4 = ref_up(&td4, [h3, w3]);
    let n3 = neck
        .out3_res
        .forward(
            &neck
                .out3_proj
                .forward(
                    &Tensor::cat(
                        &[up4.clone(), ref_cast(&pyr.p3, up4.dtype()), ref_cast(&p2_spd, up4.dtype())],
                        1,
                    )
                    .unwrap(),
                )
                .unwrap(),
        )
        .unwrap();
    let d3 = neck.down3.forward(&n3).unwrap();
    let n4 = neck
        .out4_res
        .forward(
            &neck
                .out4_proj
                .forward(&Tensor::cat(&[d3.clone(), ref_cast(&td4, d3.dtype())], 1).unwrap())
                .unwrap(),
        )
        .unwrap();
    let d4 = neck.down4.forward(&n4).unwrap();
    let n5 = neck
        .out5_res
        .forward(
            &neck
                .out5_proj
                .forward(&Tensor::cat(&[d4.clone(), ref_cast(&pyr.p5, d4.dtype())], 1).unwrap())
                .unwrap(),
        )
        .unwrap();
    let n2 = match (&neck.out2_proj, &neck.out2_res) {
        (Some(proj), Some(res)) => {
            let (_, _, h2, w2) = pyr.s2.dims4().unwrap();
            let up3 = ref_up(&n3, [h2, w2]);
            let cat = Tensor::cat(&[up3.clone(), ref_cast(&pyr.s2, up3.dtype())], 1).unwrap();
            Some(res.forward(&proj.forward(&cat).unwrap()).unwrap())
        }
        _ => None,
    };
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

    // 1. CPU F32 forward parity + grad == no_grad bit-identical + odd s2 error fallback.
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

    // 2. CPU autograd backward parity (even & odd) + central finite-diff on s2, p5, p2_proj, td4_proj, out3_proj.
    for pyr in [&grids[0].1, &make_pyramid(1, [10, 6], [5, 3], [3, 2], [2, 1], &mut rng)] {
        let (n_opt, n_ref) = (
            OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap(),
            OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap(),
        );
        let (p_opt, p_ref) =
            (pyr_to(pyr, Device::Cpu, DType::F32, true), pyr_to(pyr, Device::Cpu, DType::F32, true));
        let (o_opt, o_ref) = (n_opt.forward(&p_opt).unwrap(), ref_neck_forward(&n_ref, &p_ref));
        let mut wr = Rng::seed(2022);
        let ws = [
            Tensor::randn(o_opt.n3.dims(), 0.0, 0.5, &mut wr),
            Tensor::randn(o_opt.n4.dims(), 0.0, 0.5, &mut wr),
            Tensor::randn(o_opt.n5.dims(), 0.0, 0.5, &mut wr),
        ];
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
    let mut wr = Rng::seed(2027);
    let ws_fd = [
        Tensor::randn(o_fd.n3.dims(), 0.0, 0.3, &mut wr),
        Tensor::randn(o_fd.n4.dims(), 0.0, 0.3, &mut wr),
        Tensor::randn(o_fd.n5.dims(), 0.0, 0.3, &mut wr),
    ];
    let fd_g = neck_loss(&o_fd, &ws_fd, false).backward().unwrap();
    for target in [
        &p_fd.s2,
        &p_fd.p5,
        &n_fd.p2_proj.conv.weight,
        &n_fd.td4_proj.conv.weight,
        &n_fd.out3_proj.conv.weight,
    ] {
        let ana = target.to_vec::<f32>().unwrap();
        let gvec = fd_g.get(target).unwrap().to_vec::<f32>().unwrap();
        for idx in (0..ana.len()).step_by((ana.len() / 6).max(1)) {
            let eval = |delta: f32| {
                let mut v = ana.clone();
                v[idx] += delta;
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(v, target.dims()).unwrap()).unwrap();
                neck_loss(&n_fd.forward(&p_fd).unwrap(), &ws_fd, false).to_vec::<f32>().unwrap()[0]
            };
            let num = (eval(1e-3) - eval(-1e-3)) / 2e-3;
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(ana.clone(), target.dims()).unwrap()).unwrap();
            }
            assert!((num - gvec[idx]).abs() <= 2e-2 + 2e-2 * num.abs(), "fd[{idx}]: {} vs {num}", gvec[idx]);
        }
    }

    // 3. GPU F32 / F16 / AMP forward & large-split autograd parity + detect_image ForwardPlans replays.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut gn = OmniNeck::new(&cfg, &mut Rng::seed(2010)).unwrap();
        if dt != DType::F32 {
            gn.to_dtype(dt).unwrap();
        }
        gn.to_device(dev).unwrap();
        gn.eval();
        let _ng = no_grad();
        for (_, pyr) in &grids {
            let gp = pyr_to(pyr, dev, dt, false);
            let (got, want) = (gn.forward(&gp).unwrap(), ref_neck_forward(&gn, &gp));
            for (g, w) in [(&got.n3, &want.n3), (&got.n4, &want.n4), (&got.n5, &want.n5)] {
                let (md, me) = max_and_mean_abs_diff(g, w);
                if dt == DType::F32 {
                    assert!(md < 1e-5);
                } else {
                    assert!(md < 1e-2 && me < 1e-3);
                }
            }
        }
    }

    // Large GPU split (even & odd) F32 + F16 AMP GradScaler autograd parity.
    for pyr in [&grids[3].1, &make_pyramid(2, [66, 66], [33, 33], [17, 17], [9, 9], &mut rng)] {
        let (mut no, mut nr) = (
            OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap(),
            OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap(),
        );
        no.to_device(dev).unwrap();
        nr.to_device(dev).unwrap();
        let (po, pr) = (pyr_to(pyr, dev, DType::F32, true), pyr_to(pyr, dev, DType::F32, true));
        let (oo, or) = (no.forward(&po).unwrap(), ref_neck_forward(&nr, &pr));
        let mut wr = Rng::seed(2042);
        let ws = [
            Tensor::randn(oo.n3.dims(), 0.0, 0.5, &mut wr).to_device(dev).unwrap(),
            Tensor::randn(oo.n4.dims(), 0.0, 0.5, &mut wr).to_device(dev).unwrap(),
            Tensor::randn(oo.n5.dims(), 0.0, 0.5, &mut wr).to_device(dev).unwrap(),
        ];
        let (go, gr) =
            (neck_loss(&oo, &ws, true).backward().unwrap(), neck_loss(&or, &ws, true).backward().unwrap());
        for ((_, t1), (_, t2)) in no.named_parameters().into_iter().zip(nr.named_parameters()) {
            assert_max_abs(go.get(&t1).unwrap(), gr.get(&t2).unwrap(), 5e-4, "gpu f32 param");
        }
        if !gpu_supports_f16(dev) {
            continue;
        }
        let (mut ao, mut ar) = (
            OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap(),
            OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap(),
        );
        ao.to_device(dev).unwrap();
        ar.to_device(dev).unwrap();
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

    // GPU detect_image 100% ForwardPlans replays at 64x64 & 256x256 (F32 & F16).
    let base_m = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2030);
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for sz in [64u32, 256] {
            let dm = clone_eval_on(&base_m, dev, dt);
            let img = make_test_image(sz, sz, 7);
            for _ in 0..5 {
                let _ = dm.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            }
            assert_eq!((dm.vision_plan_replays(), dm.vision_plan_refusal()), (3, None));
        }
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

    // 1. CPU F32 forward parity (`conv_gn_silu_up_split` for `out2_proj`) + grad == no_grad bit-exact.
    for (lbl, pyr) in &grids[..2] {
        let g_grad = neck.forward(pyr).unwrap();
        let (g_ng, want) = {
            let _ng = no_grad();
            (neck.forward(pyr).unwrap(), ref_neck_forward(&neck, pyr))
        };
        assert_bits_eq(g_grad.n2.as_ref().unwrap(), g_ng.n2.as_ref().unwrap(), lbl);
        assert_max_abs(g_ng.n2.as_ref().unwrap(), want.n2.as_ref().unwrap(), 1e-5, lbl);
    }

    // 2. CPU autograd backward parity + central finite-diff on `out2_proj.conv.weight`.
    let pyr = &grids[0].1;
    let (n_opt, n_ref) = (
        OmniNeck::new(&cfg, &mut Rng::seed(2121)).unwrap(),
        OmniNeck::new(&cfg, &mut Rng::seed(2121)).unwrap(),
    );
    let (p_opt, p_ref) =
        (pyr_to(pyr, Device::Cpu, DType::F32, true), pyr_to(pyr, Device::Cpu, DType::F32, true));
    let (o_opt, o_ref) = (n_opt.forward(&p_opt).unwrap(), ref_neck_forward(&n_ref, &p_ref));
    let mut wr = Rng::seed(2122);
    let ws = [
        Tensor::randn(o_opt.n3.dims(), 0.0, 0.5, &mut wr),
        Tensor::randn(o_opt.n4.dims(), 0.0, 0.5, &mut wr),
        Tensor::randn(o_opt.n5.dims(), 0.0, 0.5, &mut wr),
    ];
    let w2 = Tensor::randn(o_opt.n2.as_ref().unwrap().dims(), 0.0, 0.5, &mut wr);
    let loss_with_n2 = |out: &OmniNeckFeatures| {
        neck_loss(out, &ws, false)
            .add(&out.n2.as_ref().unwrap().to_dtype(DType::F32).unwrap().mul(&w2).unwrap().sum_all().unwrap())
            .unwrap()
    };
    let (g_o, g_r) = (loss_with_n2(&o_opt).backward().unwrap(), loss_with_n2(&o_ref).backward().unwrap());
    assert_max_abs(g_o.get(&p_opt.s2).unwrap(), g_r.get(&p_ref.s2).unwrap(), 1e-4, "p2 cpu s2 grad");
    for ((name, t1), (_, t2)) in n_opt.named_parameters().into_iter().zip(n_ref.named_parameters()) {
        assert_max_abs(g_o.get(&t1).unwrap(), g_r.get(&t2).unwrap(), 1e-4, &format!("p2 grad {name}"));
    }
    let out2_w = &n_opt.out2_proj.as_ref().unwrap().conv.weight;
    let ana = out2_w.to_vec::<f32>().unwrap();
    let gvec = g_o.get(out2_w).unwrap().to_vec::<f32>().unwrap();
    assert!(gvec.iter().any(|v| v.abs() > 1e-5), "out2_proj weight grad must be non-zero");
    for idx in (0..ana.len()).step_by((ana.len() / 6).max(1)) {
        let eval = |delta: f32| {
            let mut v = ana.clone();
            v[idx] += delta;
            let _ng = no_grad();
            out2_w.copy_from(&Tensor::from_vec(v, out2_w.dims()).unwrap()).unwrap();
            loss_with_n2(&n_opt.forward(&p_opt).unwrap()).to_vec::<f32>().unwrap()[0]
        };
        let num = (eval(1e-3) - eval(-1e-3)) / 2e-3;
        {
            let _ng = no_grad();
            out2_w.copy_from(&Tensor::from_vec(ana.clone(), out2_w.dims()).unwrap()).unwrap();
        }
        assert!((num - gvec[idx]).abs() <= 2e-2 + 2e-2 * num.abs(), "out2 fd[{idx}]: {} vs {num}", gvec[idx]);
    }

    // 3. GPU F32/F16 forward parity + `detect_image` ForwardPlans replays with `p2_head = true`.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut gn = OmniNeck::new(&cfg, &mut Rng::seed(2110)).unwrap();
        if dt != DType::F32 {
            gn.to_dtype(dt).unwrap();
        }
        gn.to_device(dev).unwrap();
        gn.eval();
        let _ng = no_grad();
        for (_, p) in &grids {
            let gp = pyr_to(p, dev, dt, false);
            let (got, want) = (gn.forward(&gp).unwrap(), ref_neck_forward(&gn, &gp));
            let (md, me) = max_and_mean_abs_diff(got.n2.as_ref().unwrap(), want.n2.as_ref().unwrap());
            if dt == DType::F32 {
                assert!(md < 1e-5, "gpu p2 f32 md={md}");
            } else {
                assert!(md < 1e-2 && me < 1e-3, "gpu p2 f16 md={md} me={me}");
            }
        }
    }
    let base_m = folo_omni::FoloOmniModel::new(
        tiny_disc_cfg([64, 64], 3, 2, 4).with_p2_head(true).with_o2o_head(true),
        &mut Rng::seed(2130),
    )
    .unwrap();
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let dm = clone_eval_on(&base_m, dev, dt);
        let img = make_test_image(64, 64, 9);
        for _ in 0..5 {
            let _ = dm.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        }
        assert_eq!((dm.vision_plan_replays(), dm.vision_plan_refusal()), (3, None));
    }
}
