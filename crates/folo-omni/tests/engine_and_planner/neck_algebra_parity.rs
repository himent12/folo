//! Parity, autograd/finite-difference gradient, GPU F16 AMP `GradScaler`, and GPU `ForwardPlans`
//! replay tests for `OmniNeck` algebraic optimizations (`p2_proj` `SPD->Conv2x2` & `Conv1x1` up-split).

use folo_nn::amp::{GradScaler, ScaleUpdate, unscale_};
use folo_vision::model::v2::space_to_depth_2x2;

use super::*;

fn ref_up(x: &Tensor, [th, tw]: [usize; 2]) -> Tensor {
    let (_, _, h, w) = x.dims4().unwrap();
    if th == h && tw == w {
        x.clone()
    } else {
        x.upsample_nearest2d(2).unwrap().narrow(2, 0, th).unwrap().narrow(3, 0, tw).unwrap()
    }
}

fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
    let stage = |proj: &ConvGnSilu, res: &GnResBlock, a: Tensor, rest: &[&Tensor]| {
        let dt = a.dtype();
        let mut parts = vec![a];
        parts.extend(
            rest.iter().map(|t| if t.dtype() == dt { (*t).clone() } else { t.to_dtype(dt).unwrap() }),
        );
        res.forward(&proj.forward(&Tensor::cat(&parts, 1).unwrap()).unwrap()).unwrap()
    };
    let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
    let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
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

fn make_pyr(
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
        s2: randn([b, c2, hw2[0], hw2[1]], 0.4, rng),
        p3: randn([b, c3, hw3[0], hw3[1]], 0.4, rng),
        p4: randn([b, c4, hw4[0], hw4[1]], 0.4, rng),
        p5: randn([b, c5, hw5[0], hw5[1]], 0.4, rng),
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

fn neck_on(cfg: &OmniModelConfig, seed: u64, dev: Device, dt: DType, eval: bool) -> OmniNeck {
    let mut n = OmniNeck::new(cfg, &mut Rng::seed(seed)).unwrap();
    if dt != DType::F32 {
        n.to_dtype(dt).unwrap();
    }
    if !dev.is_cpu() {
        n.to_device(dev).unwrap();
    }
    if eval {
        n.eval();
    }
    n
}

fn f16_step(t: &Tensor) -> f32 {
    let max = to_cpu_f32(t).iter().fold(0.0f32, |m, v| m.max(v.abs()));
    (max.log2().floor() - 10.0).max(-24.0).exp2()
}

fn neck_loss(out: &OmniNeckFeatures, w: &[Tensor; 3], mean: bool) -> Tensor {
    let f = |t: &Tensor, wt: &Tensor| {
        let p = t.to_dtype(DType::F32).unwrap().mul(wt).unwrap();
        if mean { p.mean_all().unwrap() } else { p.sum_all().unwrap() }
    };
    f(&out.n3, &w[0]).add(&f(&out.n4, &w[1])).unwrap().add(&f(&out.n5, &w[2])).unwrap()
}

#[test]
fn omni_neck_algebra_and_p2_forward_autograd_amp_and_gpu_plans() {
    let mut rng = Rng::seed(2010);
    let grids = [
        make_pyr(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng),
        make_pyr(2, [10, 10], [5, 5], [3, 3], [2, 2], &mut rng),
        make_pyr(1, [4, 4], [2, 2], [1, 1], [1, 1], &mut rng),
        make_pyr(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng),
    ];

    // 1. CPU forward & autograd parity + finite-diff check for both 3-level and p2_head=true.
    for p2 in [false, true] {
        let cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_p2_head(p2);
        let neck = neck_on(&cfg, 2010, Device::Cpu, DType::F32, true);
        for pyr in &grids[..3] {
            let (g_grad, (g_ng, want)) = (
                neck.forward(pyr).unwrap(),
                folo_core::with_no_grad(|| (neck.forward(pyr).unwrap(), ref_neck_forward(&neck, pyr))),
            );
            assert_bits_eq(&g_grad.n3, &g_ng.n3, "n3 grad vs nograd");
            assert_max_abs(&g_ng.n3, &want.n3, 1e-5, "n3 ref");
            assert_max_abs(&g_ng.n5, &want.n5, 1e-5, "n5 ref");
            if p2 {
                assert_max_abs(g_ng.n2.as_ref().unwrap(), want.n2.as_ref().unwrap(), 1e-5, "n2 ref");
            }
        }
        if !p2 {
            assert!(neck.forward(&make_pyr(1, [7, 9], [4, 5], [2, 3], [1, 2], &mut rng)).is_err());
        }

        let (n_opt, n_ref) = (
            neck_on(&cfg, 2021, Device::Cpu, DType::F32, false),
            neck_on(&cfg, 2021, Device::Cpu, DType::F32, false),
        );
        let (p_opt, p_ref) = (
            pyr_to(&grids[0], Device::Cpu, DType::F32, true),
            pyr_to(&grids[0], Device::Cpu, DType::F32, true),
        );
        let (o_opt, o_ref) = (n_opt.forward(&p_opt).unwrap(), ref_neck_forward(&n_ref, &p_ref));
        let mut wr = Rng::seed(2022);
        let ws = [&o_opt.n3, &o_opt.n4, &o_opt.n5].map(|t| randn(t.dims(), 0.5, &mut wr));
        let w2 = p2.then(|| randn(o_opt.n2.as_ref().unwrap().dims(), 0.5, &mut wr));
        let eval_l = |o: &OmniNeckFeatures| {
            let base = neck_loss(o, &ws, false);
            if let Some(ref w2t) = w2 {
                base.add(&o.n2.as_ref().unwrap().mul(w2t).unwrap().sum_all().unwrap()).unwrap()
            } else {
                base
            }
        };
        let (g_o, g_r) = (eval_l(&o_opt).backward().unwrap(), eval_l(&o_ref).backward().unwrap());
        assert_max_abs(g_o.get(&p_opt.s2).unwrap(), g_r.get(&p_ref.s2).unwrap(), 1e-4, "s2 grad");
        for ((_, t1), (_, t2)) in n_opt.named_parameters().into_iter().zip(n_ref.named_parameters()) {
            assert_max_abs(g_o.get(&t1).unwrap(), g_r.get(&t2).unwrap(), 1e-4, "param grad");
        }
        let fd_params = if p2 {
            vec![n_opt.out2_proj.as_ref().unwrap().conv.weight.clone()]
        } else {
            vec![
                p_opt.s2.clone(),
                n_opt.p2_proj.conv.weight.clone(),
                n_opt.td4_proj.conv.weight.clone(),
                n_opt.out3_proj.conv.weight.clone(),
            ]
        };
        check_param_grads_with(
            &fd_params,
            || eval_l(&n_opt.forward(&p_opt).unwrap()),
            1e-3,
            2e-2,
            2e-2,
            |g| (0..g.len()).step_by((g.len() / 6).max(1)).collect(),
        );
    }

    // 2. GPU F32 & F16 forward parity + F16 AMP GradScaler parity + vision plan replays.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    for dt in gpu_dtypes(dev) {
        let gn = neck_on(&cfg, 2010, dev, dt, true);
        let _ng = no_grad();
        let gp = pyr_to(&grids[3], dev, dt, false);
        let (got, want) = (gn.forward(&gp).unwrap(), ref_neck_forward(&gn, &gp));
        let (md, me) = max_and_mean_abs_diff(&got.n3, &want.n3);
        let (max_tol, mean_tol) =
            if dt == DType::F32 { (1e-5, 1e-5) } else { (4.0 * f16_step(&want.n3), 1e-3) };
        assert!(md < max_tol && me < mean_tol, "{dt:?}: md={md} me={me}");
    }
    if gpu_supports_f16(dev) {
        let (ao, ar) =
            (neck_on(&cfg, 2041, dev, DType::F32, false), neck_on(&cfg, 2041, dev, DType::F32, false));
        let (pao, par) = (pyr_to(&grids[3], dev, DType::F16, true), pyr_to(&grids[3], dev, DType::F16, true));
        let (oao, oar) = (
            with_autocast(true, || ao.forward(&pao).unwrap()),
            with_autocast(true, || ref_neck_forward(&ar, &par)),
        );
        let ws = [&oao.n3, &oao.n4, &oao.n5]
            .map(|t| randn(t.dims(), 0.5, &mut Rng::seed(2042)).to_device(dev).unwrap());
        let mut sc = GradScaler::new();
        let (gao, gar) = (
            neck_loss(&oao, &ws, true).mul_scalar(sc.scale() as f32).unwrap().backward().unwrap(),
            neck_loss(&oar, &ws, true).mul_scalar(sc.scale() as f32).unwrap().backward().unwrap(),
        );
        let og: Vec<Tensor> =
            ao.named_parameters().iter().map(|(_, t)| gao.get(t).unwrap().clone()).collect();
        let rg: Vec<Tensor> =
            ar.named_parameters().iter().map(|(_, t)| gar.get(t).unwrap().clone()).collect();
        assert!(
            unscale_(&og.iter().collect::<Vec<_>>(), sc.inv_scale()).unwrap()
                && unscale_(&rg.iter().collect::<Vec<_>>(), sc.inv_scale()).unwrap()
                && sc.update(false) == ScaleUpdate::Kept
        );
        for (g1, g2) in og.iter().zip(&rg) {
            let (md, me) = max_and_mean_abs_diff(g1, g2);
            assert!(md < 2e-2 && me < 2e-3);
        }
    }
    let dm = clone_eval_on(&make_tiny_model(disc_act(4), 2, 8, false, 2030), dev, DType::F32);
    let img = make_test_image(64, 64, 7);
    for _ in 0..5 {
        let _ = dm.detect_image(&img, &nms_conf_iou(0.25, 0.45), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    }
    assert_eq!((dm.vision_plan_replays(), dm.vision_plan_refusal()), (3, None));
}
