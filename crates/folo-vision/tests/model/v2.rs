//! FOLO v2 detector family (`folo2-n/s/m/l/x`): alignment, param budgets, `WS-QARepConv3x3`
//! fusion/equivalence, block grad checks, `iou_head`, and CPU/GPU/AMP/F16 parity.

use folo_core::testing::{GradCheck, grad_check, grad_check_with};
use folo_nn::{Forward, fuse_conv_bn, init};
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloBlock, FullPadGate, HeadOutputV2, HyperContext, MAL_CLS_BIAS_PRIOR,
    PeakSuppress, ScalingV2, WsQARepConv3x3, fuse_cls_iou_scores, iou_quality_loss, space_to_depth_2x2,
};

use crate::*;

fn check_rep_fusion(mut layer: WsQARepConv3x3) {
    let bn = layer.bn.as_ref().unwrap();
    let (weight, bias) = fuse_conv_bn(
        &layer.effective_weight().unwrap(),
        None,
        &bn.weight,
        &bn.bias,
        &bn.running_mean,
        &bn.running_var,
        bn.eps,
    )
    .unwrap();
    layer.fuse_().unwrap();
    let conv = layer.fused.as_ref().unwrap();
    for (actual, expected) in [(&conv.weight, weight), (conv.bias.as_ref().unwrap(), bias)] {
        assert!(actual.dims() == expected.dims() && !actual.requires_grad());
        for (i, (a, e)) in f32s(actual).into_iter().zip(f32s(&expected)).enumerate() {
            assert!(a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()), "tap {i}: {a:?} vs {e:?}");
        }
    }
}

#[test]
fn v2_scaling_budgets_priors_groups_buffers_and_invariants() {
    // 1. Backbone buffer reuse preserves live taps
    {
        let mut m = v2_model(v2_cfg("n", 3), Some(37));
        m.eval();
        m.fuse().unwrap();
        let (_g, x) = (no_grad(), rand_img_tensor(1, 64, 96, 17));
        let saved = m.forward_training_taps(&x, false).unwrap();
        let (bb, pyr) = (saved.backbone_taps.each_ref().map(f32s), saved.neck_pyramid.each_ref().map(f32s));
        assert_eq!(folo_core::cpu::in_pool(|| m.forward_features(&x)).unwrap().each_ref().map(f32s), pyr);
        folo_core::cpu::in_pool(|| m.forward_features(&rand_img_tensor(1, 64, 96, 18))).unwrap();
        assert_eq!(
            (saved.backbone_taps.each_ref().map(f32s), saved.neck_pyramid.each_ref().map(f32s)),
            (bb, pyr)
        );
    }

    // 2. Scaling alignment & param budgets across n/s/m/l/x
    let (x, mut prev) = (rand_img_tensor(1, 64, 96, 7), 0usize);
    for (scale, budget) in [
        ("n", 1_970_000..=2_000_000),
        ("s", 7_150_000..=7_220_000),
        ("m", 18_100_000..=18_250_000),
        ("l", 24_950_000..=25_200_000),
        ("x", 47_100_000..=47_400_000),
    ] {
        let cfg = v2_cfg(scale, 80);
        let s = ScalingV2::of(&cfg);
        assert_eq!(folo_nn::io::scale_row_v2(scale), Some((1.0, s.width, s.max_channels as u32)));
        assert!(
            [64, 128, 256, 512, 1024].iter().all(|&b| s.ch(b).is_multiple_of(16))
                && s.c_box.is_multiple_of(16)
                && s.c_cls.is_multiple_of(16)
        );
        let mut m = v2_model(cfg, None);
        let tp = m.num_parameters();
        m.fuse().unwrap();
        let fused = m.num_parameters();
        assert!(fused < tp && fused > prev && budget.contains(&fused), "folo2-{scale}: {fused}");
        prev = fused;
        if scale == "n" {
            let (_g, out) = (no_grad(), m.forward(&x).unwrap());
            assert_eq!(
                (out.box_raw.dims(), out.cls_raw.dims(), out.iou_raw.is_none()),
                (&[1, 64, 126][..], &[1, 80, 126][..], true)
            );
        }
    }

    // 3. MAL bias prior, validation, StandardGroups, PeakSuppress, FullPad isolation, HyperContext
    let b0 = |m: &FoloV2Model| f32s(m.head.levels[0].cls_branch.out.bias.as_ref().unwrap())[0];
    assert!(
        (b0(&v2_model(v2_cfg("n", 80).with_iou_head(true).with_spd_stem(false), None))
            - init::cls_bias_prior(80, 8))
        .abs()
            < 1e-5
    );
    assert!(
        (b0(&v2_model(v2_cfg("n", 80).with_mal_bias_prior(true).with_iou_head(true), None))
            - MAL_CLS_BIAS_PRIOR)
            .abs()
            < 1e-5
    );
    for bad in [
        FoloV2Config { reg_max: 1, ..v2_cfg("n", 4) },
        FoloV2Config { bn_eps: f64::NAN, ..v2_cfg("n", 4) },
        FoloV2Config { bn_momentum: 1.5, ..v2_cfg("n", 4) },
    ] {
        assert!(bad.validate().is_err());
    }
    let sg =
        folo_nn::optim::StandardGroups::from_module(&v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), None));
    assert!(
        sg.bn.iter().any(|(n, _)| n.ends_with(".gamma_id"))
            && sg.bn.iter().any(|(n, _)| n.ends_with(".alpha_raw"))
    );

    let mut rng = CoreRng::seed(55);
    let ps = PeakSuppress::new(8, 3, &mut Init::new(&mut rng));
    let (logits, feat) = (unif(&mut rng, [1, 3, 6, 6], 2.0), unif(&mut rng, [1, 8, 6, 6], 1.0));
    let (z, z_max, z_o2o) =
        (f32s(&logits), f32s(&logits.max_pool2d(3, 1, 1).unwrap()), f32s(&ps.apply(&logits, &feat).unwrap()));
    assert!(
        (0..z.len()).all(|i| z_o2o[i] <= z[i] + 1e-6
            && ((z[i] - z_max[i]).abs() >= 1e-6 || (z_o2o[i] - z[i]).abs() < 1e-6))
    );

    let m_fp = v2_model(v2_cfg("n", 4).with_fullpad(true), Some(9));
    m_fp.eval();
    let (x_fp, _g) = (rand_img_tensor(1, 64, 64, 11), no_grad());
    let [p3_0, p4_0, p5_0] = m_fp.forward_features(&x_fp).unwrap();
    init::constant_(m_fp.neck.pad_p3.as_ref().unwrap().proj.bias.as_ref().unwrap(), 0.5).unwrap();
    let [p3_1, p4_1, p5_1] = m_fp.forward_features(&x_fp).unwrap();
    assert!(f32s(&p3_0) != f32s(&p3_1) && f32s(&p4_0) == f32s(&p4_1) && f32s(&p5_0) == f32s(&p5_1));

    let hc = HyperContext::new(16, 4, &mut Init::new(&mut CoreRng::seed(71)));
    hc.eval();
    let mk = |h, w| {
        Tensor::from_vec(
            (0..16).flat_map(|c| std::iter::repeat_n(0.1 * (c as f32 + 1.0), h * w)).collect(),
            [1, 16, h, w],
        )
        .unwrap()
    };
    let (y4, y8) = (f32s(&hc.forward(&mk(4, 4)).unwrap()), f32s(&hc.forward(&mk(8, 8)).unwrap()));
    assert!((0..16).all(|c| (y4[c * 16] - y8[c * 64]).abs() < 1e-5));
}

#[test]
fn ws_qarep_fusion_aliases_equivalence_and_o2o_detach() {
    let mut rng = CoreRng::seed(2013);
    for (ci, co) in [(1, 1), (3, 5), (64, 64)] {
        let layer = WsQARepConv3x3::new(ci, co, &mut Init::new(&mut rng));
        randomize_bn_params(&layer, 417, (0.2, 1.4), (-0.4, 0.4));
        if let Some(id) = &layer.branches.as_ref().unwrap().gamma_id {
            init::copy_(id, &unif(&mut rng, [co], 1.5)).unwrap();
        }
        check_rep_fusion(layer);
    }
    let mut arng = CoreRng::seed(219);
    let mut layer = WsQARepConv3x3::new(7, 7, &mut Init::new(&mut arng));
    let br = layer.branches.as_mut().unwrap();
    let shared = unif(&mut arng, [7 * 7 * 9 + 1], 0.3);
    let before = f32s(&shared);
    let view = |st: usize, h: usize, w: usize| {
        shared.narrow(0, st, 7 * 7 * h * w).unwrap().reshape([7, 7, h, w]).unwrap()
    };
    (br.w3x3, br.w1x3, br.w3x1) = (view(1, 3, 3), view(2, 1, 3), view(3, 3, 1));
    check_rep_fusion(layer);
    assert_eq!(f32s(&shared), before);
    let mut lt = WsQARepConv3x3::new(7, 7, &mut Init::new(&mut arng));
    let brt = lt.branches.as_mut().unwrap();
    brt.w3x3 = brt.w3x3.transpose(2, 3).unwrap();
    brt.w3x1 = brt.w1x3.transpose(0, 1).unwrap().transpose(2, 3).unwrap();
    check_rep_fusion(lt);
    let lz = WsQARepConv3x3::new(3, 3, &mut Init::new(&mut CoreRng::seed(51)));
    init::copy_(&lz.bn.as_ref().unwrap().weight, &Tensor::from_slice(&[1.0f32, -1.0, 1.0], [3]).unwrap())
        .unwrap();
    let b = lz.branches.as_ref().unwrap();
    for t in [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1] {
        init::constant_(t, -0.0).unwrap();
    }
    init::copy_(
        b.gamma_id.as_ref().unwrap(),
        &Tensor::from_vec(vec![-1.0, 1.0, f32::INFINITY], [3]).unwrap(),
    )
    .unwrap();
    check_rep_fusion(lz);

    // Forward/backward algebraic equivalence
    for (ci, co) in [(8usize, 8usize), (8, 16)] {
        let mut r = CoreRng::seed(101 + co as u64);
        let l = WsQARepConv3x3::new(ci, co, &mut Init::new(&mut r));
        if let Some(g) = &l.branches.as_ref().unwrap().gamma_id {
            init::copy_(g, &Tensor::rand_uniform([co], 0.5, 1.5, &mut r)).unwrap();
        }
        let bn = l.bn.as_ref().unwrap();
        init::copy_(&bn.weight, &Tensor::rand_uniform([co], 0.7, 1.3, &mut r)).unwrap();
        init::copy_(&bn.bias, &unif(&mut r, [co], 0.2)).unwrap();
        let (xv, proj, rm0, rv0) = (
            f32s(&unif(&mut r, [2, ci, 8, 8], 1.0)),
            unif(&mut r, [2, co, 8, 8], 1.0),
            f32s(&bn.running_mean),
            f32s(&bn.running_var),
        );
        let xw = Tensor::from_vec(xv.clone(), [2, ci, 8, 8]).unwrap().requires_grad_();
        let yw = l.forward(&xw).unwrap();
        let gw = yw.mul(&proj).unwrap().sum_all().unwrap().backward().unwrap();
        init::copy_(&bn.running_mean, &Tensor::from_vec(rm0, [co]).unwrap()).unwrap();
        init::copy_(&bn.running_var, &Tensor::from_vec(rv0, [co]).unwrap()).unwrap();
        let xr = Tensor::from_vec(xv, [2, ci, 8, 8]).unwrap().requires_grad_();
        let yr = l.forward_explicit_branches(&xr).unwrap();
        let gr = yr.mul(&proj).unwrap().sum_all().unwrap().backward().unwrap();
        assert_rel_close(&f32s(&yw), &f32s(&yr), 1e-5, "WS-QARep fwd");
        assert_rel_close(&f32s(gw.get(&xw).unwrap()), &f32s(gr.get(&xr).unwrap()), 1e-4, "WS-QARep dX");
        for (name, p) in l.named_parameters() {
            assert_rel_close(&f32s(gw.get(&p).unwrap()), &f32s(gr.get(&p).unwrap()), 1e-4, &name);
        }
    }

    // Full model fuse parity + O2O detach routing
    let mut m = v2_model(v2_cfg("n", 6).with_head(HeadMode::O2o).with_iou_head(true), Some(42));
    randomize_bn_params(&m, 99, (0.75, 1.35), (-0.15, 0.15));
    m.eval();
    let x = rand_img_tensor(1, 64, 64, 12);
    let h0 = run_v2_both_heads(&m, &x);
    m.fuse().unwrap();
    m.fuse().unwrap();
    assert!(
        m.is_fused() && m.backbone.cnn().stage2.reps().iter().all(|r| r.is_fused() && r.branches.is_none())
    );
    assert_v2_heads_close(&h0, &run_v2_both_heads(&m, &x), 1e-4, "v2 fuse");

    let (m_det, mut m_nodet) = (
        v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), Some(73)),
        v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), Some(73)),
    );
    m_nodet.head.o2o_detach = false;
    let (s, mut r74) = (ScalingV2::of(m_det.config()), CoreRng::seed(74));
    let feats = [
        Tensor::randn([2, s.ch(256), 8, 8], 0., 0.5, &mut r74),
        Tensor::randn([2, s.ch(512), 4, 4], 0., 0.5, &mut r74),
        Tensor::randn([2, s.ch(1024), 2, 2], 0., 0.5, &mut r74),
    ];
    let run_head = |m: &FoloV2Model| {
        let f = feats.each_ref().map(|t| t.detach().requires_grad_());
        let refs = [&f[0], &f[1], &f[2]];
        let (b_m, _, _) = m.head.forward(refs).unwrap();
        let (b_o, c_o, _) = m.head.forward_o2o(refs, Some(&b_m)).unwrap().unwrap();
        (f, mean_sq(&b_o).add(&mean_sq(&c_o)).unwrap().backward().unwrap())
    };
    let ((fa, ga), (fb, gb)) = (run_head(&m_det), run_head(&m_nodet));
    let w0 = &m_det.head.levels[0].box_branch.out.weight;
    assert!(
        ga.get(&fa[0]).is_none()
            && gb.get(&fb[0]).is_some()
            && f32s(ga.get(w0).unwrap()).iter().any(|&v| v.abs() > 1e-8)
    );
}

#[test]
fn grad_check_all_v2_blocks() {
    let mut rng = CoreRng::seed(2026);
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 77 };
    grad_check(|v| nn_err(space_to_depth_2x2(&v[0])), &[unif(&mut rng, [1, 3, 4, 4], 1.0)]).unwrap();
    let rep = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut rng));
    rep.eval();
    grad_check_with(|v| nn_err(rep.forward(&v[0])), &[unif(&mut rng, [1, 4, 4, 4], 0.8)], &opts).unwrap();
    for m in [2usize, 3] {
        let blk = FoloBlock::new(8, 8, m, 4, &mut Init::new(&mut rng));
        blk.eval();
        grad_check_with(|v| nn_err(blk.forward(&v[0])), &[unif(&mut rng, [1, 8, 4, 4], 0.5)], &opts).unwrap();
    }
    let hyper = HyperContext::new(8, 4, &mut Init::new(&mut rng));
    hyper.eval();
    grad_check_with(
        |v| {
            let (y, g) = nn_err(hyper.forward_with_scene(&v[0]))?;
            y.narrow(1, 0, 4)?.add(&g.reshape([1, 4, 1, 1])?.broadcast_to([1, 4, 4, 4])?)
        },
        &[unif(&mut rng, [1, 8, 4, 4], 0.5)],
        &opts,
    )
    .unwrap();
    let gate = FullPadGate::new(4, 6, &mut Init::new(&mut rng)).unwrap();
    init::copy_(&gate.proj.weight, &unif(&mut rng, [6, 4], 0.4)).unwrap();
    grad_check_with(
        |v| nn_err(gate.forward(&v[0], &v[1])),
        &[unif(&mut rng, [1, 6, 4, 4], 0.8), unif(&mut rng, [1, 4], 0.8)],
        &opts,
    )
    .unwrap();
    let ps = PeakSuppress::new(4, 3, &mut Init::new(&mut rng));
    grad_check_with(
        |v| nn_err(ps.apply(&v[0], &v[1])),
        &[unif(&mut rng, [1, 3, 4, 4], 1.0), unif(&mut rng, [1, 4, 4, 4], 0.8)],
        &opts,
    )
    .unwrap();

    let mut prng = CoreRng::seed(75);
    let rep_tr = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut prng));
    let (xt, br) = (Tensor::randn([2, 4, 5, 5], 0., 0.6, &mut prng), rep_tr.branches.as_ref().unwrap());
    grad_check_with(
        |inputs| {
            let mut copy = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut CoreRng::seed(75)));
            let b = copy.branches.as_mut().unwrap();
            (b.w1x1, b.gamma_id) = (inputs[0].clone(), Some(inputs[1].clone()));
            copy.forward(&xt).unwrap().square()?.mean_all()
        },
        &[br.w1x1.clone(), br.gamma_id.clone().unwrap()],
        &GradCheck { eps: 1e-3, atol: 3e-3, rtol: 2e-2, ..Default::default() },
    )
    .unwrap();
}

#[test]
fn cpu_gpu_forward_backward_amp_and_f16_stability_parity() {
    let _lock = gpu_lock();
    let Some(gpu) = gpu_dev() else { return };
    let cfg = v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true);
    let (mut m_cpu, mut m_gpu) = (v2_model(cfg.clone(), Some(31)), v2_model(cfg.clone(), Some(31)));
    for m in [&m_cpu, &m_gpu] {
        randomize_bn_params(m, 61, (0.75, 1.35), (-0.15, 0.15));
    }
    m_gpu.to_device(gpu).unwrap();
    let x_cpu = rand_img_tensor(2, 64, 64, 19);
    let x_gpu = on_dev(&x_cpu, gpu);
    m_cpu.fuse().unwrap();
    m_gpu.fuse().unwrap();
    assert_v2_heads_close(
        &run_v2_both_heads(&m_cpu, &x_cpu),
        &run_v2_both_heads(&m_gpu, &x_gpu),
        5e-3,
        "cpu_vs_gpu",
    );

    let mut m_tr = v2_model(cfg, Some(31));
    m_tr.to_device(gpu).unwrap();
    let out_tr = m_tr.forward(&x_gpu).unwrap();
    let (ob, oc) = out_tr.o2o.unwrap();
    let loss = pyr_mean_sq(&[&out_tr.box_raw, &out_tr.cls_raw, &out_tr.iou_raw.unwrap(), &ob, &oc], false);
    assert!(
        f32s(loss.backward().unwrap().get(m_tr.backbone.first_weight()).unwrap())
            .iter()
            .all(|v| v.is_finite())
    );

    if folo_core::backend::computes_f16(gpu) {
        m_gpu.to_dtype(DType::F16).unwrap();
        let o16 = {
            let _g = no_grad();
            m_gpu.forward(&x_gpu.to_dtype(DType::F16).unwrap()).unwrap()
        };
        assert_eq!((o16.box_raw.dtype(), o16.cls_raw.dtype()), (DType::F16, DType::F16));

        let mut m_amp = v2_model(v2_cfg("n", 5).with_head(HeadMode::O2o), Some(33));
        m_amp.to_device(gpu).unwrap();
        let out_amp = folo_core::with_autocast(true, || m_amp.forward(&x_gpu).unwrap());
        let (ob, oc) = out_amp.o2o.expect("o2o under autocast");
        let g = pyr_mean_sq(&[&out_amp.box_raw, &ob, &oc], true).backward().unwrap();
        assert!(
            f32s(g.get(&m_amp.head.o2o_cls.as_ref().unwrap()[0].suppress.alpha_raw).unwrap())
                .iter()
                .all(|v| v.is_finite())
        );

        let mut rng = CoreRng::seed(2027);
        let (mut hc, mut pad) = (
            HyperContext::new(16, 8, &mut Init::new(&mut rng)),
            FullPadGate::new(8, 16, &mut Init::new(&mut rng)).unwrap(),
        );
        init::copy_(&pad.proj.weight, &unif(&mut rng, [16, 8], 0.05)).unwrap();
        hc.to_device(gpu).unwrap();
        pad.to_device(gpu).unwrap();
        let xl = on_dev(&unif(&mut rng, [1, 16, 8, 8], 30.0), gpu).requires_grad_();
        let (ya, ga, pa) = folo_core::with_autocast(true, || {
            let (y, g) = hc.forward_with_scene(&xl).unwrap();
            let p = pad.forward(&y, &g).unwrap();
            (y, g, p)
        });
        assert!(
            (ga.dtype(), ya.dtype()) == (DType::F32, DType::F32)
                && f32s(mean_sq_f32(&pa).backward().unwrap().get(&xl).unwrap()).iter().all(|v| v.is_finite())
        );
    }
}

#[test]
fn lazyalign_iou_quality_loss_grad_check_and_score_fusion() {
    use folo_vision::Xyxy;
    use folo_vision::loss::{ImageTargets, LossConfig, assign_batch};

    let mut rng = CoreRng::seed(909);
    let model = FoloV2Model::with_rng(v2_cfg("n", 3).with_iou_head(true), &mut rng).unwrap();
    let out = model.forward(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng)).unwrap();
    let iou_raw = out.iou_raw.expect("iou_raw");
    let targets = [
        ImageTargets { boxes: vec![Xyxy::new(8., 8., 40., 40.)], labels: vec![0], weights: None },
        ImageTargets {
            boxes: vec![Xyxy::new(16., 12., 52., 56.), Xyxy::new(4., 20., 28., 48.)],
            labels: vec![1, 2],
            weights: None,
        },
    ];
    let lcfg = LossConfig::default();
    let asg = assign_batch(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &lcfg).unwrap();
    let iou_probe = Tensor::randn(iou_raw.shape().clone(), 0.0, 0.7, &mut rng);
    let (box_leaf, iou_leaf) = (out.box_raw.detach().requires_grad_(), iou_probe.detach().requires_grad_());
    let g = iou_quality_loss(&iou_leaf, &box_leaf, &out.anchors, &asg, out.reg_max, 1.5)
        .unwrap()
        .backward()
        .unwrap();
    assert!(g.get(&box_leaf).is_none() && f32s(g.get(&iou_leaf).unwrap()).iter().any(|&v| v.abs() > 1e-6));
    let box_const = out.box_raw.detach();
    grad_check_with(
        |v| iou_quality_loss(&v[0], &box_const, &out.anchors, &asg, out.reg_max, 1.5),
        &[iou_probe],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 32, seed: 42 },
    )
    .unwrap();

    // Zero-fg / zero-gain / poison NaN + invalid config + score fusion + empty anchors
    let empty_asg = assign_batch(
        &out.box_raw,
        &out.cls_raw,
        &out.anchors,
        &[ImageTargets::default(), ImageTargets::default()],
        &lcfg,
    )
    .unwrap();
    let mut poison = vec![0.0f32; iou_raw.numel()];
    (poison[0], poison[1]) = (f32::NAN, f32::INFINITY);
    let iou_z = Tensor::from_vec(poison, iou_raw.shape().clone()).unwrap().requires_grad_();
    for (a_ref, gain) in [(&empty_asg, 1.0f32), (&asg, 0.0f32)] {
        let lz = iou_quality_loss(&iou_z, &out.box_raw, &out.anchors, a_ref, out.reg_max, gain).unwrap();
        assert!(
            lz.item::<f32>().unwrap() == 0.0
                && f32s(lz.backward().unwrap().get(&iou_z).unwrap()).iter().all(|&v| v == 0.0)
        );
    }
    let mut zero_s = out.anchors.clone();
    zero_s.strides[asg.anchor[0] as usize] = 0.0;
    for (anc, gain) in [(&out.anchors, -0.5), (&out.anchors, f32::NAN), (&zero_s, 1.0)] {
        assert!(iou_quality_loss(&iou_raw, &out.box_raw, anc, &asg, out.reg_max, gain).is_err());
    }

    let (iou_logits, base, p0, p1) =
        ([0.0f32, 2.0], [0.8f32, 0.2, 0.5, 0.9], 0.5f32, 1.0 / (1.0 + (-2.0f32).exp()));
    for (alpha, want) in [
        (0.0, base),
        (
            DEFAULT_IOU_FUSION_ALPHA,
            [(0.8 * p0).sqrt(), (0.2 * p0).sqrt(), (0.5 * p1).sqrt(), (0.9 * p1).sqrt()],
        ),
        (1.0, [p0, p0, p1, p1]),
    ] {
        let mut s = base.to_vec();
        fuse_cls_iou_scores(&mut s, &iou_logits, 2, alpha);
        assert_rel_close(&s, &want, 1e-6, &format!("alpha={alpha}"));
    }
    model.eval();
    let mut dout = {
        let _ng = no_grad();
        model.forward(&rand_img_tensor(1, 64, 64, 456)).unwrap()
    };
    let a = dout.num_anchors();
    let (mut cls_data, mut iou_data) = (vec![-20.0f32; 3 * a], vec![0.0f32; a]);
    (cls_data[0], cls_data[1], iou_data[0], iou_data[1]) = (2.0, 1.0, -4.0, 4.0);
    dout.cls_raw = Tensor::from_vec(cls_data, [1, 3, a]).unwrap();
    dout.iou_raw = Some(Tensor::from_vec(iou_data, [1, 1, a]).unwrap());
    let nms = NmsConfig { conf: 0.05, iou: 0.99, max_det: 10, ..Default::default() };
    let (dr, df) = (dout.detections(&nms, 0.0).unwrap(), dout.detections(&nms, 0.5).unwrap());
    assert!(
        dr[0].len() == 2
            && df[0].len() == 2
            && dr[0][0].bbox != df[0][0].bbox
            && dout.decode_images(-0.1).is_err()
            && dout.detections(&nms, f32::NAN).is_err()
    );
    let empty = HeadOutputV2 {
        box_raw: Tensor::zeros([2, 64, 0]),
        cls_raw: Tensor::zeros([2, 3, 0]),
        iou_raw: Some(Tensor::zeros([2, 1, 0])),
        aux_box_raw: vec![],
        mode: HeadMode::O2m,
        o2o: None,
        anchors: folo_vision::decode::Anchors::default(),
        reg_max: 16,
        num_classes: 3,
    };
    assert_eq!(empty.detections(&nms, 0.5).unwrap(), vec![vec![]; 2]);
}
