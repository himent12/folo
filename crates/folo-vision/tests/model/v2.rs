//! Tests for the FOLO v2 detector family (`folo2-n/s/m/l/x`): `ceil16` alignment & CrossKD lock,
//! param budgets & shapes, `WS-QARepConv3x3` algebraic equivalence, `fuse()` parity, grad checks,
//! `PeakSuppress`, `FullPAD-Lite` relocation isolation, `iou_head` supervision/fusion, and CPU/GPU parity.

use folo_core::testing::{GradCheck, grad_check, grad_check_with};
use folo_nn::{Forward, init};
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloBlock, FullPadGate, HeadOutputV2, HyperContext, MAL_CLS_BIAS_PRIOR,
    PeakSuppress, ScalingV2, WsQARepConv3x3, fuse_cls_iou_scores, iou_quality_loss, space_to_depth_2x2,
};

use crate::*;

#[test]
fn scaling_alignment_and_crosskd_lock() {
    for scale in ["n", "s", "m", "l", "x"] {
        let cfg = v2_cfg(scale, 80);
        let s = ScalingV2::of(&cfg);
        assert_eq!(folo_nn::io::scale_row_v2(scale), Some((1.0, s.width, s.max_channels as u32)));
        for base in [64, 128, 256, 512, 1024] {
            let c = s.ch(base);
            assert!(
                c >= 16 && c.is_multiple_of(16) && (base < 128 || (c / 2).is_multiple_of(16)),
                "{scale} {base}={c}"
            );
        }
        assert!(s.c_box.is_multiple_of(16) && s.c_cls.is_multiple_of(16));
        let sp = ScalingV2::of(&cfg.with_plus(true));
        assert_eq!(
            (sp.bb_m, sp.stage5_m, sp.out3_m, sp.out5_m),
            (s.bb_m + 1, s.stage5_m + 1, s.out3_m + 1, s.out5_m + 1)
        );
        if matches!(scale, "n" | "s") {
            assert_eq!((s.c_box, s.c_cls), (32, 64));
        }
    }
}

#[test]
fn all_scales_shapes_and_fused_param_counts() {
    let (x, mut prev) = (rand_img_tensor(1, 64, 96, 7), 0usize);
    for (scale, budget) in [
        ("n", 1_970_000..=2_000_000),
        ("s", 7_150_000..=7_220_000),
        ("m", 18_100_000..=18_250_000),
        ("l", 24_950_000..=25_200_000),
        ("x", 47_100_000..=47_400_000),
    ] {
        let mut m = v2_model(v2_cfg(scale, 80), None);
        let train_params = m.num_parameters();
        assert_eq!(m.anchors(640, 640).len(), 8_400, "{scale}");
        m.fuse().unwrap();
        let fused = m.num_parameters();
        assert!(fused < train_params && fused > prev && budget.contains(&fused), "folo2-{scale}: {fused}");
        prev = fused;
        if matches!(scale, "n" | "s") {
            let (_g, out) = (no_grad(), m.forward(&x).unwrap());
            assert_eq!(
                (out.box_raw.dims(), out.cls_raw.dims(), out.num_anchors(), out.iou_raw.is_none()),
                (&[1, 64, 126][..], &[1, 80, 126][..], 126, true)
            );
            assert_eq!(out.into_head_output().box_raw.dims(), &[1, 64, 126]);
        }
    }
}

#[test]
fn ws_qarep_algebraic_equivalence_forward_and_backward() {
    for (c_in, c_out) in [(8usize, 8usize), (8, 16)] {
        let mut rng = CoreRng::seed(101 + c_out as u64);
        let layer = WsQARepConv3x3::new(c_in, c_out, &mut Init::new(&mut rng));
        if let Some(g) = &layer.branches.as_ref().unwrap().gamma_id {
            init::copy_(g, &Tensor::rand_uniform([c_out], 0.5, 1.5, &mut rng)).unwrap();
        }
        let bn = layer.bn.as_ref().unwrap();
        init::copy_(&bn.weight, &Tensor::rand_uniform([c_out], 0.7, 1.3, &mut rng)).unwrap();
        init::copy_(&bn.bias, &unif(&mut rng, [c_out], 0.2)).unwrap();
        let (x_vec, proj) =
            (f32s(&unif(&mut rng, [2, c_in, 8, 8], 1.0)), unif(&mut rng, [2, c_out, 8, 8], 1.0));
        let (rm0, rv0) = (f32s(&bn.running_mean), f32s(&bn.running_var));

        let x_ws = Tensor::from_vec(x_vec.clone(), [2, c_in, 8, 8]).unwrap().requires_grad_();
        let y_ws = layer.forward(&x_ws).unwrap();
        let g_ws = y_ws.mul(&proj).unwrap().sum_all().unwrap().backward().unwrap();

        init::copy_(&bn.running_mean, &Tensor::from_vec(rm0, [c_out]).unwrap()).unwrap();
        init::copy_(&bn.running_var, &Tensor::from_vec(rv0, [c_out]).unwrap()).unwrap();
        let x_ref = Tensor::from_vec(x_vec, [2, c_in, 8, 8]).unwrap().requires_grad_();
        let y_ref = layer.forward_explicit_branches(&x_ref).unwrap();
        let g_ref = y_ref.mul(&proj).unwrap().sum_all().unwrap().backward().unwrap();

        assert_rel_close(&f32s(&y_ws), &f32s(&y_ref), 1e-5, &format!("WS-QARep fwd ({c_in}->{c_out})"));
        assert_rel_close(
            &f32s(g_ws.get(&x_ws).unwrap()),
            &f32s(g_ref.get(&x_ref).unwrap()),
            1e-4,
            &format!("WS-QARep dX ({c_in}->{c_out})"),
        );
        for (name, p) in layer.named_parameters() {
            assert_rel_close(
                &f32s(g_ws.get(&p).unwrap()),
                &f32s(g_ref.get(&p).unwrap()),
                1e-4,
                &format!("WS-QARep {name}"),
            );
        }
    }
}

#[test]
fn full_model_fuse_parity_o2m_iou_and_o2o() {
    let mut m = v2_model(v2_cfg("n", 6).with_head(HeadMode::O2o).with_iou_head(true), Some(42));
    randomize_bn_params(&m, 99, (0.75, 1.35), (-0.15, 0.15));
    if let Some(g) = &m.neck.pad_p3 {
        init::copy_(&g.proj.weight, &unif(&mut CoreRng::seed(5), g.proj.weight.shape().clone(), 0.1))
            .unwrap();
    }
    m.eval();
    let x = rand_img_tensor(1, 64, 64, 12);
    let run = |m: &FoloV2Model| {
        let _g = no_grad();
        (m.forward_head(&x, HeadMode::O2m).unwrap(), m.forward_head(&x, HeadMode::O2o).unwrap())
    };
    let (m0, o0) = run(&m);
    m.fuse().unwrap();
    assert!(m.is_fused());
    m.fuse().unwrap();
    assert!(m.backbone.stage2.reps().iter().all(|r| r.is_fused() && r.branches.is_none() && r.bn.is_none()));
    let (m1, o1) = run(&m);
    for (tag, a, b) in [
        ("box", &m0.box_raw, &m1.box_raw),
        ("cls", &m0.cls_raw, &m1.cls_raw),
        ("iou", m0.iou_raw.as_ref().unwrap(), m1.iou_raw.as_ref().unwrap()),
        ("o2o", &o0.cls_raw, &o1.cls_raw),
    ] {
        assert_rel_close(&f32s(a), &f32s(b), 1e-4, &format!("fuse parity {tag}"));
    }
}

#[test]
fn grad_check_all_v2_blocks() {
    fn nn<T>(r: folo_nn::Result<T>) -> folo_core::Result<T> {
        r.map_err(|e| folo_core::Error::Autograd(e.to_string()))
    }
    let mut rng = CoreRng::seed(2026);
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 77 };

    grad_check(|v| nn(space_to_depth_2x2(&v[0])), &[unif(&mut rng, [1, 3, 4, 4], 1.0)]).unwrap();
    let rep = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut rng));
    rep.eval();
    grad_check_with(|v| nn(rep.forward(&v[0])), &[unif(&mut rng, [1, 4, 4, 4], 0.8)], &opts).unwrap();
    for m in [2usize, 3] {
        let blk = FoloBlock::new(8, 8, m, 4, &mut Init::new(&mut rng));
        blk.eval();
        grad_check_with(|v| nn(blk.forward(&v[0])), &[unif(&mut rng, [1, 8, 4, 4], 0.5)], &opts).unwrap();
    }
    let hyper = HyperContext::new(8, 4, &mut Init::new(&mut rng));
    hyper.eval();
    grad_check_with(
        |v| {
            let (y, g) = nn(hyper.forward_with_scene(&v[0]))?;
            y.narrow(1, 0, 4)?.add(&g.reshape([1, 4, 1, 1])?.broadcast_to([1, 4, 4, 4])?)
        },
        &[unif(&mut rng, [1, 8, 4, 4], 0.5)],
        &opts,
    )
    .unwrap();
    let gate = FullPadGate::new(4, 6, &mut Init::new(&mut rng)).unwrap();
    init::copy_(&gate.proj.weight, &unif(&mut rng, [6, 4], 0.4)).unwrap();
    grad_check_with(
        |v| nn(gate.forward(&v[0], &v[1])),
        &[unif(&mut rng, [1, 6, 4, 4], 0.8), unif(&mut rng, [1, 4], 0.8)],
        &opts,
    )
    .unwrap();
    let ps = PeakSuppress::new(4, 3, &mut Init::new(&mut rng));
    grad_check_with(
        |v| nn(ps.apply(&v[0], &v[1])),
        &[unif(&mut rng, [1, 3, 4, 4], 1.0), unif(&mut rng, [1, 4, 4, 4], 0.8)],
        &opts,
    )
    .unwrap();
}

#[test]
fn peak_suppress_preserves_peaks_and_suppresses_neighbors() {
    let mut rng = CoreRng::seed(55);
    let ps = PeakSuppress::new(8, 3, &mut Init::new(&mut rng));
    let (logits, feat) = (unif(&mut rng, [1, 3, 6, 6], 2.0), unif(&mut rng, [1, 8, 6, 6], 1.0));
    let (z, z_max, z_o2o) =
        (f32s(&logits), f32s(&logits.max_pool2d(3, 1, 1).unwrap()), f32s(&ps.apply(&logits, &feat).unwrap()));
    let (mut peaks, mut suppressed) = (0usize, 0usize);
    for i in 0..z.len() {
        assert!(z_o2o[i] <= z[i] + 1e-6, "monotonicity at {i}");
        if (z[i] - z_max[i]).abs() < 1e-6 {
            assert!((z_o2o[i] - z[i]).abs() < 1e-6, "peak altered at {i}");
            peaks += 1;
        } else if z_max[i] - z[i] > 0.25 {
            assert!(z_o2o[i] < z[i] - 1e-3, "non-peak not suppressed at {i}");
            suppressed += 1;
        }
    }
    assert!(peaks > 0 && suppressed > 0);
}

#[test]
fn fullpad_identity_init_and_relocation_isolation() {
    let m = v2_model(v2_cfg("n", 4).with_fullpad(true), Some(9));
    m.eval();
    let x = rand_img_tensor(1, 64, 64, 11);
    let feats = || {
        let _g = no_grad();
        m.forward_features(&x).unwrap()
    };
    let [p3_0, p4_0, p5_0] = feats();
    init::constant_(m.neck.pad_p3.as_ref().unwrap().proj.bias.as_ref().unwrap(), 0.5).unwrap();
    let [p3_1, p4_1, p5_1] = feats();
    assert!(f32s(&p3_0) != f32s(&p3_1) && f32s(&p4_0) == f32s(&p4_1) && f32s(&p5_0) == f32s(&p5_1));
}

#[test]
fn iou_head_alignment_mal_bias_and_v1_stem_fallback() {
    let m_bce = v2_model(v2_cfg("n", 80).with_iou_head(true).with_spd_stem(false), None);
    let b0 = |m: &FoloV2Model| f32s(m.head.levels[0].cls_branch.out.bias.as_ref().unwrap())[0];
    assert!(!m_bce.backbone.stem.spd && (b0(&m_bce) - init::cls_bias_prior(80, 8)).abs() < 1e-5);
    let m_mal = v2_model(v2_cfg("n", 80).with_mal_bias_prior(true).with_iou_head(true), None);
    assert!((b0(&m_mal) - MAL_CLS_BIAS_PRIOR).abs() < 1e-5);
    m_mal.eval();
    let (_g, out) = (no_grad(), m_mal.forward(&Tensor::zeros([1, 3, 64, 64])).unwrap());
    assert_eq!((out.box_raw.dims(), out.iou_raw.unwrap().dims()), (&[1, 64, 84][..], &[1, 1, 84][..]));
}

#[test]
fn cpu_gpu_forward_and_backward_parity() {
    let _lock = gpu_lock();
    let Some(gpu) = gpu_dev() else { return };
    let cfg = v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true);
    let (mut m_cpu, mut m_gpu) = (v2_model(cfg.clone(), Some(31)), v2_model(cfg.clone(), Some(31)));
    for m in [&m_cpu, &m_gpu] {
        randomize_bn_params(m, 61, (0.75, 1.35), (-0.15, 0.15));
    }
    m_gpu.to_device(gpu).unwrap();
    let (x_cpu, x_gpu) = (rand_img_tensor(2, 64, 64, 19), on_dev(&rand_img_tensor(2, 64, 64, 19), gpu));

    m_cpu.fuse().unwrap();
    m_gpu.fuse().unwrap();
    {
        let _g = no_grad();
        let (cm, gm) = (
            m_cpu.forward_head(&x_cpu, HeadMode::O2m).unwrap(),
            m_gpu.forward_head(&x_gpu, HeadMode::O2m).unwrap(),
        );
        let (co, go) = (
            m_cpu.forward_head(&x_cpu, HeadMode::O2o).unwrap(),
            m_gpu.forward_head(&x_gpu, HeadMode::O2o).unwrap(),
        );
        for (tag, c, g) in [
            ("box", &cm.box_raw, &gm.box_raw),
            ("cls", &cm.cls_raw, &gm.cls_raw),
            ("iou", cm.iou_raw.as_ref().unwrap(), gm.iou_raw.as_ref().unwrap()),
            ("o2o", &co.cls_raw, &go.cls_raw),
        ] {
            assert_rel_close(&f32s(c), &f32s(g), 5e-3, &format!("CPU vs GPU fused {tag}"));
        }
    }

    let has_f16 = folo_core::backend::computes_f16(gpu);
    if has_f16 {
        m_gpu.to_dtype(DType::F16).unwrap();
        let (_g, o16) = (no_grad(), m_gpu.forward(&x_gpu.to_dtype(DType::F16).unwrap()).unwrap());
        assert_eq!((o16.box_raw.dtype(), o16.cls_raw.dtype()), (DType::F16, DType::F16));
    }

    let mut m_train = v2_model(cfg, Some(31));
    m_train.to_device(gpu).unwrap();
    let out_tr = m_train.forward(&x_gpu).unwrap();
    let mut loss = mean_sq(&out_tr.box_raw)
        .add(&mean_sq(&out_tr.cls_raw))
        .unwrap()
        .add(&mean_sq(&out_tr.iou_raw.unwrap()))
        .unwrap();
    if let Some((ob, oc)) = out_tr.o2o {
        loss = loss.add(&mean_sq(&ob)).unwrap().add(&mean_sq(&oc)).unwrap();
    }
    let grads = loss.backward().unwrap();
    assert!(f32s(grads.get(&m_train.backbone.stem.conv.conv.weight).unwrap()).iter().all(|v| v.is_finite()));

    if has_f16 {
        let mut m_amp = v2_model(v2_cfg("n", 5).with_head(HeadMode::O2o), Some(33));
        m_amp.to_device(gpu).unwrap();
        let out_amp = {
            let _ac = folo_core::autocast();
            m_amp.forward(&x_gpu).unwrap()
        };
        let (ob, oc) = out_amp.o2o.expect("o2o under autocast");
        let g = mean_sq_f32(&out_amp.box_raw)
            .add(&mean_sq_f32(&ob))
            .unwrap()
            .add(&mean_sq_f32(&oc))
            .unwrap()
            .backward()
            .unwrap();
        assert!(
            f32s(g.get(&m_amp.head.o2o_cls.as_ref().unwrap()[0].suppress.alpha_raw).unwrap())
                .iter()
                .all(|v| v.is_finite())
        );

        let mut rng_l = CoreRng::seed(37);
        let (lin_ref, mut lin_gpu) = (
            folo_nn::Linear::new(16, 8, true, &mut rng_l),
            folo_nn::Linear::new(16, 8, true, &mut CoreRng::seed(37)),
        );
        lin_gpu.to_device(gpu).unwrap();
        let xl = Tensor::randn([4, 16], 0.0, 0.5, &mut rng_l);
        let xl_g = on_dev(&xl, gpu);
        let g_ref = mean_sq(&lin_ref.forward(&xl).unwrap()).backward().unwrap();
        let y_amp = {
            let _ac = folo_core::autocast();
            lin_gpu.forward(&xl_g).unwrap()
        };
        let g_lin = mean_sq_f32(&y_amp).backward().unwrap();
        let b_gpu = lin_gpu.bias.as_ref().unwrap();
        assert_eq!((y_amp.dtype(), g_lin.get(b_gpu).unwrap().dtype()), (DType::F16, DType::F32));
        close_slice(
            &f32s(g_lin.get(b_gpu).unwrap()),
            &f32s(g_ref.get(lin_ref.bias.as_ref().unwrap()).unwrap()),
            5e-3,
            0.0,
            "Linear autocast master bias",
        );
        let bad_lin = folo_nn::Linear::from_tensors(
            lin_gpu.weight.clone(),
            Some(on_dev(&Tensor::from_vec(vec![0u32; 8], [8]).unwrap(), gpu)),
        )
        .unwrap();
        let _ac = folo_core::autocast();
        assert!(bad_lin.forward(&xl_g).is_err());
    }
}

#[test]
fn v2_config_validation_o2o_detach_and_hypercontext_invariance() {
    let base = v2_cfg("n", 4);
    for bad in [
        FoloV2Config { reg_max: 1, ..base.clone() },
        FoloV2Config { bn_eps: -2.0, ..base.clone() },
        FoloV2Config { bn_eps: f64::NAN, ..base.clone() },
        FoloV2Config { bn_momentum: 1.5, ..base },
    ] {
        assert!(bad.validate().is_err());
    }
    {
        let mut rng = CoreRng::seed(71);
        let hc = HyperContext::new(16, 4, &mut Init { rng: &mut rng, bn_eps: 1e-3, bn_momentum: 0.03 });
        hc.eval();
        let _g = no_grad();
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

    let new_o2o = |s| v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), Some(s));
    let (m_det, mut m_nodet) = (new_o2o(73), new_o2o(73));
    m_nodet.head.o2o_detach = false;
    assert!(m_det.head.o2o_detach);
    let (s, mut rng) = (ScalingV2::of(m_det.config()), CoreRng::seed(74));
    let base_feats = [
        Tensor::randn([2, s.ch(256), 8, 8], 0.0, 0.5, &mut rng),
        Tensor::randn([2, s.ch(512), 4, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, s.ch(1024), 2, 2], 0.0, 0.5, &mut rng),
    ];
    let run_head = |m: &FoloV2Model, inc_o2m: bool| {
        let f = base_feats.each_ref().map(|t| t.detach().requires_grad_());
        let refs = [&f[0], &f[1], &f[2]];
        let (b_m, _, _) = m.head.forward(refs).unwrap();
        let (b_o, c_o, _) = m.head.forward_o2o(refs, Some(&b_m)).unwrap().unwrap();
        let mut loss = mean_sq(&b_o).add(&mean_sq(&c_o)).unwrap();
        if inc_o2m {
            loss = loss.add(&mean_sq(&b_m)).unwrap();
        }
        (f, loss.backward().unwrap())
    };
    let ((fa, ga), (fb, gb)) = (run_head(&m_det, false), run_head(&m_nodet, false));
    assert!(ga.get(&fa[0]).is_none() && gb.get(&fb[0]).is_some());
    assert!(
        f32s(ga.get(&m_det.head.levels[0].box_branch.out.weight).unwrap()).iter().any(|&v| v.abs() > 1e-8)
    );
    for lvl in 0..3 {
        let (ba, bb) = (&m_det.head.levels[lvl].box_branch, &m_nodet.head.levels[lvl].box_branch);
        for (a, b) in [(&ba.conv0.bn, &bb.conv0.bn), (&ba.conv1.bn, &bb.conv1.bn)] {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            assert_eq!(
                (f32s(&a.running_mean), f32s(&a.running_var)),
                (f32s(&b.running_mean), f32s(&b.running_var))
            );
        }
    }

    let m_frozen = new_o2o(76);
    for lvl in &m_frozen.head.levels {
        lvl.box_branch.conv0.bn.as_ref().unwrap().eval();
        lvl.box_branch.conv1.bn.as_ref().unwrap().eval();
    }
    assert!(run_head(&m_frozen, true).1.get(&m_frozen.head.levels[0].box_branch.out.weight).is_some());

    let mut rng_c = CoreRng::seed(77);
    let lin = folo_nn::Linear::new(8, 4, false, &mut rng_c);
    let bad = folo_nn::Linear::from_tensors(
        lin.weight.clone(),
        Some(Tensor::from_vec(vec![0u32; 4], [4]).unwrap()),
    )
    .unwrap();
    {
        let _ac = folo_core::autocast();
        assert!(bad.forward(&Tensor::randn([2, 8], 0.0, 0.5, &mut rng_c)).is_err());
    }

    let mut rng = CoreRng::seed(75);
    let rep = WsQARepConv3x3::new(4, 4, &mut Init { rng: &mut rng, bn_eps: 1e-3, bn_momentum: 0.03 });
    let (x_t, br) = (Tensor::randn([2, 4, 5, 5], 0.0, 0.6, &mut rng), rep.branches.as_ref().unwrap());
    grad_check_with(
        |inputs| {
            let mut copy = WsQARepConv3x3::new(
                4,
                4,
                &mut Init { rng: &mut CoreRng::seed(75), bn_eps: 1e-3, bn_momentum: 0.03 },
            );
            copy.branches.as_mut().unwrap().w1x1 = inputs[0].clone();
            copy.branches.as_mut().unwrap().gamma_id = Some(inputs[1].clone());
            copy.forward(&x_t).unwrap().square()?.mean_all()
        },
        &[br.w1x1.clone(), br.gamma_id.clone().unwrap()],
        &GradCheck { eps: 1e-3, atol: 3e-3, rtol: 2e-2, ..Default::default() },
    )
    .unwrap();
}

#[test]
fn standard_groups_excludes_v2_gamma_id_and_alpha_raw_from_weight_decay() {
    let model = v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), None);
    let sg = folo_nn::optim::StandardGroups::from_module(&model);
    assert!(
        sg.bn.iter().any(|(n, _)| n.ends_with(".gamma_id"))
            && sg.bn.iter().any(|(n, _)| n.ends_with(".alpha_raw"))
            && [&sg.decay, &sg.bias]
                .iter()
                .all(|l| l.iter().all(|(n, _)| !n.ends_with(".gamma_id") && !n.ends_with(".alpha_raw")))
    );
    assert_eq!(sg.into_groups(0.01, 0.937, 5e-4).iter().find(|g| g.name == "bn").unwrap().weight_decay, 0.0);
}

#[test]
fn hypercontext_and_fullpad_f16_stability_and_f32_scene_pooling() {
    let mut rng = CoreRng::seed(2027);
    let (mut hc, mut pad) = (
        HyperContext::new(16, 8, &mut Init::new(&mut rng)),
        FullPadGate::new(8, 16, &mut Init::new(&mut rng)).unwrap(),
    );
    init::copy_(&pad.proj.weight, &unif(&mut rng, [16, 8], 0.05)).unwrap();
    hc.eval();
    pad.eval();

    let x_f32 = unif(&mut rng, [1, 16, 8, 8], 30.0);
    let (y_ref, g_ref) = hc.forward_with_scene(&x_f32).unwrap();
    let p_ref = pad.forward(&y_ref, &g_ref).unwrap();
    assert!(
        g_ref.dtype() == DType::F32
            && f32s(&y_ref).iter().all(|v| v.is_finite())
            && f32s(&p_ref).iter().all(|v| v.is_finite())
    );

    let _lock = gpu_lock();
    if let Some(gpu) = gpu_dev()
        && folo_core::backend::computes_f16(gpu)
    {
        let mut hc_amp = HyperContext::new(16, 8, &mut Init::new(&mut CoreRng::seed(2027)));
        let mut pad_amp = FullPadGate::new(8, 16, &mut Init::new(&mut CoreRng::seed(2028))).unwrap();
        init::copy_(&pad_amp.proj.weight, &unif(&mut CoreRng::seed(2029), [16, 8], 0.05)).unwrap();
        hc_amp.to_device(gpu).unwrap();
        pad_amp.to_device(gpu).unwrap();
        let x_g = on_dev(&x_f32, gpu).requires_grad_();
        let (y_amp, g_amp, p_amp) = {
            let _ac = folo_core::autocast();
            let (y, g) = hc_amp.forward_with_scene(&x_g).unwrap();
            let p = pad_amp.forward(&y, &g).unwrap();
            (y, g, p)
        };
        assert_eq!((g_amp.dtype(), y_amp.dtype()), (DType::F32, DType::F32));
        assert!(
            f32s(&g_amp).iter().all(|v| v.is_finite())
                && f32s(mean_sq_f32(&p_amp).backward().unwrap().get(&x_g).unwrap())
                    .iter()
                    .all(|v| v.is_finite())
        );

        for m in [&mut hc as &mut dyn Module, &mut pad as &mut dyn Module] {
            m.to_device(gpu).unwrap();
            m.to_dtype(DType::F16).unwrap();
        }
        let _ng = no_grad();
        let (y_f16, g_f16) =
            hc.forward_with_scene(&on_dev(&x_f32, gpu).to_dtype(DType::F16).unwrap()).unwrap();
        let p_f16 = pad.forward(&y_f16, &g_f16).unwrap();
        assert_eq!((g_f16.dtype(), y_f16.dtype()), (DType::F32, DType::F16));
        assert!(f32s(&p_f16.to_dtype(DType::F32).unwrap()).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn lazyalign_iou_quality_loss_grad_check_and_zero_fg() {
    use folo_vision::Xyxy;
    use folo_vision::loss::{ImageTargets, LossConfig, assign_batch};

    let mut rng = CoreRng::seed(909);
    let model = FoloV2Model::with_rng(v2_cfg("n", 3).with_iou_head(true), &mut rng).unwrap();
    let out = model.forward(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng)).unwrap();
    let iou_raw = out.iou_raw.expect("iou_raw");
    let targets = [
        ImageTargets { boxes: vec![Xyxy::new(8.0, 8.0, 40.0, 40.0)], labels: vec![0] },
        ImageTargets {
            boxes: vec![Xyxy::new(16.0, 12.0, 52.0, 56.0), Xyxy::new(4.0, 20.0, 28.0, 48.0)],
            labels: vec![1, 2],
        },
    ];
    let lcfg = LossConfig::default();
    let asg = assign_batch(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &lcfg).unwrap();
    assert!(asg.num_fg() > 0);

    let iou_probe = Tensor::randn(iou_raw.shape().clone(), 0.0, 0.7, &mut rng);
    let (box_leaf, iou_leaf) = (out.box_raw.detach().requires_grad_(), iou_probe.detach().requires_grad_());
    let g = iou_quality_loss(&iou_leaf, &box_leaf, &out.anchors, &asg, out.reg_max, 1.5)
        .unwrap()
        .backward()
        .unwrap();
    let g_iou = f32s(g.get(&iou_leaf).unwrap());
    assert!(
        g.get(&box_leaf).is_none()
            && g_iou.iter().any(|&v| v.abs() > 1e-6)
            && g_iou.iter().all(|v| v.is_finite())
    );

    let box_const = out.box_raw.detach();
    grad_check_with(
        |v| iou_quality_loss(&v[0], &box_const, &out.anchors, &asg, out.reg_max, 1.5),
        &[iou_probe],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 32, seed: 42 },
    )
    .unwrap();

    let g_e2e = iou_quality_loss(&iou_raw, &out.box_raw, &out.anchors, &asg, out.reg_max, 1.0)
        .unwrap()
        .backward()
        .unwrap();
    assert!(model.head.levels.iter().any(|lvl| {
        g_e2e
            .get(&lvl.box_branch.iou_out.as_ref().unwrap().weight)
            .is_some_and(|t| f32s(t).iter().any(|&v| v.abs() > 1e-8))
    }));

    let empty_asg = assign_batch(
        &out.box_raw,
        &out.cls_raw,
        &out.anchors,
        &[ImageTargets::default(), ImageTargets::default()],
        &lcfg,
    )
    .unwrap();
    assert_eq!(empty_asg.num_fg(), 0);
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

    let (mut bad_img, mut bad_strides, mut zero_stride) =
        (asg.clone(), out.anchors.clone(), out.anchors.clone());
    bad_img.image.pop();
    bad_strides.strides.pop();
    zero_stride.strides[asg.anchor[0] as usize] = 0.0;
    for (anc, a_ref, gain) in [
        (&out.anchors, &asg, -0.5),
        (&out.anchors, &asg, f32::NAN),
        (&out.anchors, &bad_img, 1.0),
        (&bad_strides, &asg, 1.0),
        (&zero_stride, &asg, 1.0),
    ] {
        assert!(iou_quality_loss(&iou_raw, &out.box_raw, anc, a_ref, out.reg_max, gain).is_err());
    }
}

#[test]
fn lazyalign_iou_score_fusion_and_detections() {
    let (iou_logits, base) = ([0.0f32, 2.0], [0.8f32, 0.2, 0.5, 0.9]);
    let (p0, p1) = (0.5f32, 1.0 / (1.0 + (-2.0f32).exp()));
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
        if alpha == 0.0 {
            assert_eq!(s, want);
        } else {
            assert_rel_close(&s, &want, 1e-6, &format!("alpha={alpha}"));
        }
    }

    let model = v2_model(v2_cfg("n", 3).with_iou_head(true), Some(123));
    model.eval();
    let mut out = {
        let _ng = no_grad();
        model.forward(&rand_img_tensor(1, 64, 64, 456)).unwrap()
    };
    let a = out.num_anchors();
    let (mut cls_data, mut iou_data) = (vec![-20.0f32; 3 * a], vec![0.0f32; a]);
    (cls_data[0], cls_data[1], iou_data[0], iou_data[1]) = (2.0, 1.0, -4.0, 4.0);
    out.cls_raw = Tensor::from_vec(cls_data, [1, 3, a]).unwrap();
    out.iou_raw = Some(Tensor::from_vec(iou_data, [1, 1, a]).unwrap());

    let nms = NmsConfig { conf: 0.05, iou: 0.99, max_det: 10, ..Default::default() };
    let (dets_raw, dets_fused) = (out.detections(&nms, 0.0).unwrap(), out.detections(&nms, 0.5).unwrap());
    assert!(
        dets_raw[0].len() == 2
            && dets_fused[0].len() == 2
            && dets_raw[0][0].bbox != dets_fused[0][0].bbox
            && dets_fused[0][0].score > dets_fused[0][1].score
            && out.decode_images(-0.1).is_err()
            && out.decode_images(1.5).is_err()
            && out.detections(&nms, f32::NAN).is_err()
    );

    let empty_out = HeadOutputV2 {
        box_raw: Tensor::zeros([2, 64, 0]),
        cls_raw: Tensor::zeros([2, 3, 0]),
        iou_raw: Some(Tensor::zeros([2, 1, 0])),
        mode: HeadMode::O2m,
        o2o: None,
        anchors: folo_vision::decode::Anchors { points: vec![], strides: vec![], levels: vec![] },
        reg_max: 16,
        num_classes: 3,
    };
    assert_eq!(empty_out.decode_images(0.5).unwrap(), vec![(vec![], vec![]); 2]);
    assert_eq!(empty_out.detections(&nms, 0.5).unwrap(), vec![vec![]; 2]);
}
