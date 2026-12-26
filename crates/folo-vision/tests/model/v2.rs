//! Tests for the FOLO v2 detector family (`folo2-n/s/m/l/x`): `ceil16` alignment & CrossKD lock,
//! param budgets & shapes, `WS-QARepConv3x3` algebraic equivalence, `fuse()` parity, grad checks,
//! `PeakSuppress`, `FullPAD-Lite` relocation isolation, `iou_head` supervision/fusion, and CPU/GPU parity.

use folo_core::testing::{GradCheck, grad_check, grad_check_with};
use folo_nn::{Forward, fuse_conv_bn, init};
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloBlock, FullPadGate, HeadOutputV2, HyperContext, MAL_CLS_BIAS_PRIOR,
    PeakSuppress, ScalingV2, WsQARepConv3x3, fuse_cls_iou_scores, iou_quality_loss, space_to_depth_2x2,
};

use crate::*;

#[test]
fn v2_scaling_budgets_shapes_priors_groups_and_invariants() {
    // Scaling alignment, CrossKD lock, budgets, and shapes across n/s/m/l/x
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
        for base in [64, 128, 256, 512, 1024] {
            let c = s.ch(base);
            assert!(c >= 16 && c.is_multiple_of(16) && (base < 128 || (c / 2).is_multiple_of(16)));
        }
        assert!(s.c_box.is_multiple_of(16) && s.c_cls.is_multiple_of(16));
        assert!(!matches!(scale, "n" | "s") || (s.c_box, s.c_cls) == (32, 64));
        let sp = ScalingV2::of(&cfg.clone().with_plus(true));
        assert_eq!(
            (sp.bb_m, sp.stage5_m, sp.out3_m, sp.out5_m),
            (s.bb_m + 1, s.stage5_m + 1, s.out3_m + 1, s.out5_m + 1)
        );

        let mut m = v2_model(cfg, None);
        let train_params = m.num_parameters();
        assert_eq!(m.anchors(640, 640).len(), 8_400, "{scale}");
        m.fuse().unwrap();
        let fused = m.num_parameters();
        assert!(fused < train_params && fused > prev && budget.contains(&fused), "folo2-{scale}: {fused}");
        prev = fused;
        if matches!(scale, "n" | "s") {
            let (_g, out) = (no_grad(), m.forward(&x).unwrap());
            assert_eq!(
                (out.box_raw.dims(), out.cls_raw.dims(), out.iou_raw.is_none()),
                (&[1, 64, 126][..], &[1, 80, 126][..], true)
            );
            assert_eq!(out.into_head_output().box_raw.dims(), &[1, 64, 126]);
        }
    }

    // MAL bias prior, v1 stem fallback, config validation, and StandardGroups weight decay exclusion
    let m_bce = v2_model(v2_cfg("n", 80).with_iou_head(true).with_spd_stem(false), None);
    let b0 = |m: &FoloV2Model| f32s(m.head.levels[0].cls_branch.out.bias.as_ref().unwrap())[0];
    assert!(!m_bce.backbone.stem.spd && (b0(&m_bce) - init::cls_bias_prior(80, 8)).abs() < 1e-5);
    let m_mal = v2_model(v2_cfg("n", 80).with_mal_bias_prior(true).with_iou_head(true), None);
    assert!((b0(&m_mal) - MAL_CLS_BIAS_PRIOR).abs() < 1e-5);
    let base = v2_cfg("n", 4);
    for bad in [
        FoloV2Config { reg_max: 1, ..base.clone() },
        FoloV2Config { bn_eps: -2.0, ..base.clone() },
        FoloV2Config { bn_eps: f64::NAN, ..base.clone() },
        FoloV2Config { bn_momentum: 1.5, ..base },
    ] {
        assert!(bad.validate().is_err());
    }
    let sg =
        folo_nn::optim::StandardGroups::from_module(&v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), None));
    assert!(
        sg.bn.iter().any(|(n, _)| n.ends_with(".gamma_id"))
            && sg.bn.iter().any(|(n, _)| n.ends_with(".alpha_raw"))
    );
    assert!(
        [&sg.decay, &sg.bias]
            .iter()
            .all(|l| l.iter().all(|(n, _)| !n.ends_with(".gamma_id") && !n.ends_with(".alpha_raw")))
    );

    // PeakSuppress monotonicity + FullPad relocation isolation + HyperContext spatial invariance
    let mut rng = CoreRng::seed(55);
    let ps = PeakSuppress::new(8, 3, &mut Init::new(&mut rng));
    let (logits, feat) = (unif(&mut rng, [1, 3, 6, 6], 2.0), unif(&mut rng, [1, 8, 6, 6], 1.0));
    let (z, z_max, z_o2o) =
        (f32s(&logits), f32s(&logits.max_pool2d(3, 1, 1).unwrap()), f32s(&ps.apply(&logits, &feat).unwrap()));
    let (mut peaks, mut suppressed) = (0, 0);
    for i in 0..z.len() {
        assert!(z_o2o[i] <= z[i] + 1e-6);
        if (z[i] - z_max[i]).abs() < 1e-6 {
            assert!((z_o2o[i] - z[i]).abs() < 1e-6);
            peaks += 1;
        } else if z_max[i] - z[i] > 0.25 {
            assert!(z_o2o[i] < z[i] - 1e-3);
            suppressed += 1;
        }
    }
    assert!(peaks > 0 && suppressed > 0);

    let m_fp = v2_model(v2_cfg("n", 4).with_fullpad(true), Some(9));
    m_fp.eval();
    let x_fp = rand_img_tensor(1, 64, 64, 11);
    let [p3_0, p4_0, p5_0] = {
        let _g = no_grad();
        m_fp.forward_features(&x_fp).unwrap()
    };
    init::constant_(m_fp.neck.pad_p3.as_ref().unwrap().proj.bias.as_ref().unwrap(), 0.5).unwrap();
    let [p3_1, p4_1, p5_1] = {
        let _g = no_grad();
        m_fp.forward_features(&x_fp).unwrap()
    };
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
    let _g = no_grad();
    let (y4, y8) = (f32s(&hc.forward(&mk(4, 4)).unwrap()), f32s(&hc.forward(&mk(8, 8)).unwrap()));
    assert!((0..16).all(|c| (y4[c * 16] - y8[c * 64]).abs() < 1e-5));
}

fn check_rep_fusion(mut layer: WsQARepConv3x3) {
    // The unfused tensor path pads each branch and sums in order before the independent BN fold.
    let bn = layer.bn.as_ref().unwrap();
    let w = layer.effective_weight().unwrap();
    let (weight, bias) =
        fuse_conv_bn(&w, None, &bn.weight, &bn.bias, &bn.running_mean, &bn.running_var, bn.eps).unwrap();
    layer.fuse_().unwrap();
    let conv = layer.fused.as_ref().unwrap();
    for (actual, expected) in [(&conv.weight, weight), (conv.bias.as_ref().unwrap(), bias)] {
        assert_eq!(actual.dims(), expected.dims());
        assert!(!actual.requires_grad());
        for (i, (a, e)) in f32s(actual).into_iter().zip(f32s(&expected)).enumerate() {
            assert!(a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()), "tap {i}: {a:?} vs {e:?}");
        }
    }
}

#[test]
fn ws_qarep_final_fusion_matches_padded_branches_and_bn() {
    let mut rng = CoreRng::seed(2013);
    for (ci, co) in [(1, 1), (3, 5), (5, 3), (64, 64)] {
        let layer = WsQARepConv3x3::new(ci, co, &mut Init::new(&mut rng));
        randomize_bn_params(&layer, 417, (0.2, 1.4), (-0.4, 0.4));
        if let Some(id) = &layer.branches.as_ref().unwrap().gamma_id {
            init::copy_(id, &unif(&mut rng, [co], 1.5)).unwrap();
        }
        check_rep_fusion(layer);
    }
}

#[test]
fn ws_qarep_final_fusion_respects_strides_offsets_and_aliases() {
    let mut rng = CoreRng::seed(219);
    let c = 7;
    let mut layer = WsQARepConv3x3::new(c, c, &mut Init::new(&mut rng));
    let br = layer.branches.as_mut().unwrap();
    let shared = unif(&mut rng, [c * c * 9 + 1], 0.3);
    let before = f32s(&shared);
    let view = |start, h, w| shared.narrow(0, start, c * c * h * w).unwrap().reshape([c, c, h, w]).unwrap();
    br.w3x3 = view(1, 3, 3);
    br.w1x3 = view(2, 1, 3);
    br.w3x1 = view(3, 3, 1);
    assert!(br.w3x3.same_storage(&br.w1x3) && br.w3x3.same_storage(&br.w3x1));
    check_rep_fusion(layer);
    assert_eq!(f32s(&shared), before);

    let mut layer = WsQARepConv3x3::new(c, c, &mut Init::new(&mut rng));
    let br = layer.branches.as_mut().unwrap();
    br.w3x3 = br.w3x3.transpose(2, 3).unwrap();
    br.w3x1 = br.w1x3.transpose(0, 1).unwrap().transpose(2, 3).unwrap();
    check_rep_fusion(layer);
}

#[test]
fn ws_qarep_final_fusion_preserves_padding_and_identity_zero_signs() {
    for ci in [2, 3] {
        let layer = WsQARepConv3x3::new(ci, 3, &mut Init::new(&mut CoreRng::seed(51)));
        init::copy_(
            &layer.bn.as_ref().unwrap().weight,
            &Tensor::from_slice(&[1.0f32, -1.0, 1.0], [3]).unwrap(),
        )
        .unwrap();
        let br = layer.branches.as_ref().unwrap();
        for t in [&br.w3x3, &br.w1x3, &br.w3x1, &br.w1x1] {
            init::constant_(t, -0.0).unwrap();
        }
        if let Some(id) = &br.gamma_id {
            init::copy_(id, &Tensor::from_vec(vec![-1.0, 1.0, f32::INFINITY], [3]).unwrap()).unwrap();
        }
        check_rep_fusion(layer);
    }
}

#[test]
fn ws_qarep_equivalence_full_model_fuse_parity_and_o2o_detach() {
    // WS-QARepConv3x3 forward & backward equivalence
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

        assert_rel_close(&f32s(&y_ws), &f32s(&y_ref), 1e-5, "WS-QARep fwd");
        assert_rel_close(
            &f32s(g_ws.get(&x_ws).unwrap()),
            &f32s(g_ref.get(&x_ref).unwrap()),
            1e-4,
            "WS-QARep dX",
        );
        for (name, p) in layer.named_parameters() {
            assert_rel_close(&f32s(g_ws.get(&p).unwrap()), &f32s(g_ref.get(&p).unwrap()), 1e-4, &name);
        }
    }

    // Full model fuse parity across o2m, iou, and o2o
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
    m.fuse().unwrap();
    assert!(
        m.is_fused()
            && m.backbone
                .stage2
                .reps()
                .iter()
                .all(|r| r.is_fused() && r.branches.is_none() && r.bn.is_none())
    );
    let (m1, o1) = run(&m);
    for (tag, a, b) in [
        ("box", &m0.box_raw, &m1.box_raw),
        ("cls", &m0.cls_raw, &m1.cls_raw),
        ("iou", m0.iou_raw.as_ref().unwrap(), m1.iou_raw.as_ref().unwrap()),
        ("o2o", &o0.cls_raw, &o1.cls_raw),
    ] {
        assert_rel_close(&f32s(a), &f32s(b), 1e-4, tag);
    }

    // O2O detach routing + BN stat preservation
    let (m_det, mut m_nodet) = (
        v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), Some(73)),
        v2_model(v2_cfg("n", 4).with_head(HeadMode::O2o), Some(73)),
    );
    m_nodet.head.o2o_detach = false;
    let (s, mut rng) = (ScalingV2::of(m_det.config()), CoreRng::seed(74));
    let feats = [
        Tensor::randn([2, s.ch(256), 8, 8], 0., 0.5, &mut rng),
        Tensor::randn([2, s.ch(512), 4, 4], 0., 0.5, &mut rng),
        Tensor::randn([2, s.ch(1024), 2, 2], 0., 0.5, &mut rng),
    ];
    let run_head = |m: &FoloV2Model| {
        let f = feats.each_ref().map(|t| t.detach().requires_grad_());
        let refs = [&f[0], &f[1], &f[2]];
        let (b_m, _, _) = m.head.forward(refs).unwrap();
        let (b_o, c_o, _) = m.head.forward_o2o(refs, Some(&b_m)).unwrap().unwrap();
        (f, mean_sq(&b_o).add(&mean_sq(&c_o)).unwrap().backward().unwrap())
    };
    let ((fa, ga), (fb, gb)) = (run_head(&m_det), run_head(&m_nodet));
    assert!(
        ga.get(&fa[0]).is_none()
            && gb.get(&fb[0]).is_some()
            && f32s(ga.get(&m_det.head.levels[0].box_branch.out.weight).unwrap())
                .iter()
                .any(|&v| v.abs() > 1e-8)
    );
    assert_eq!(
        f32s(&m_det.head.levels[0].box_branch.conv0.bn.as_ref().unwrap().running_mean),
        f32s(&m_nodet.head.levels[0].box_branch.conv0.bn.as_ref().unwrap().running_mean)
    );
    assert_eq!(
        f32s(&m_det.head.levels[0].box_branch.conv0.bn.as_ref().unwrap().running_var),
        f32s(&m_nodet.head.levels[0].box_branch.conv0.bn.as_ref().unwrap().running_var)
    );
    m_det.head.levels[0].box_branch.eval();
    let (_, g_frozen) = run_head(&m_det);
    assert!(
        f32s(g_frozen.get(&m_det.head.levels[0].box_branch.out.weight).unwrap())
            .iter()
            .any(|&v| v.abs() > 1e-8)
    );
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

    // WS-QARepConv3x3 training-mode parameter grad check (w1x1 + gamma_id)
    let mut prng = CoreRng::seed(75);
    let rep_tr = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut prng));
    let (xt, br) = (Tensor::randn([2, 4, 5, 5], 0., 0.6, &mut prng), rep_tr.branches.as_ref().unwrap());
    grad_check_with(
        |inputs| {
            let mut copy = WsQARepConv3x3::new(4, 4, &mut Init::new(&mut CoreRng::seed(75)));
            copy.branches.as_mut().unwrap().w1x1 = inputs[0].clone();
            copy.branches.as_mut().unwrap().gamma_id = Some(inputs[1].clone());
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
            assert_rel_close(&f32s(c), &f32s(g), 5e-3, tag);
        }
    }

    let mut m_tr = v2_model(cfg, Some(31));
    m_tr.to_device(gpu).unwrap();
    let out_tr = m_tr.forward(&x_gpu).unwrap();
    let mut loss = mean_sq(&out_tr.box_raw)
        .add(&mean_sq(&out_tr.cls_raw))
        .unwrap()
        .add(&mean_sq(&out_tr.iou_raw.unwrap()))
        .unwrap();
    if let Some((ob, oc)) = out_tr.o2o {
        loss = loss.add(&mean_sq(&ob)).unwrap().add(&mean_sq(&oc)).unwrap();
    }
    assert!(
        f32s(loss.backward().unwrap().get(&m_tr.backbone.stem.conv.conv.weight).unwrap())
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

        // HyperContext + FullPadGate f32 scene pooling stability under AMP & f16
        let mut rng = CoreRng::seed(2027);
        let (mut hc, mut pad) = (
            HyperContext::new(16, 8, &mut Init::new(&mut rng)),
            FullPadGate::new(8, 16, &mut Init::new(&mut rng)).unwrap(),
        );
        init::copy_(&pad.proj.weight, &unif(&mut rng, [16, 8], 0.05)).unwrap();
        hc.to_device(gpu).unwrap();
        pad.to_device(gpu).unwrap();
        let xl = on_dev(&unif(&mut rng, [1, 16, 8, 8], 30.0), gpu).requires_grad_();
        let (ya, ga, pa) = {
            let _ac = folo_core::autocast();
            let (y, g) = hc.forward_with_scene(&xl).unwrap();
            let p = pad.forward(&y, &g).unwrap();
            (y, g, p)
        };
        assert!(
            ga.dtype() == DType::F32
                && ya.dtype() == DType::F32
                && f32s(mean_sq_f32(&pa).backward().unwrap().get(&xl).unwrap()).iter().all(|v| v.is_finite())
        );
        hc.eval();
        hc.to_dtype(DType::F16).unwrap();
        pad.to_dtype(DType::F16).unwrap();
        let (_ng, (y16, g16)) =
            (no_grad(), hc.forward_with_scene(&xl.detach().to_dtype(DType::F16).unwrap()).unwrap());
        assert!(
            g16.dtype() == DType::F32
                && y16.dtype() == DType::F16
                && f32s(&pad.forward(&y16, &g16).unwrap().to_dtype(DType::F32).unwrap())
                    .iter()
                    .all(|v| v.is_finite())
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

    // Zero-fg / zero-gain / bad-input validation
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
    let mut zero_stride = out.anchors.clone();
    zero_stride.strides[asg.anchor[0] as usize] = 0.0;
    for (anc, gain) in [(&out.anchors, -0.5), (&out.anchors, f32::NAN), (&zero_stride, 1.0)] {
        assert!(iou_quality_loss(&iou_raw, &out.box_raw, anc, &asg, out.reg_max, gain).is_err());
    }

    // Score fusion + detections ranking + empty anchor edge case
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
            && df[0][0].score > df[0][1].score
    );
    assert!(
        dout.decode_images(-0.1).is_err()
            && dout.decode_images(1.5).is_err()
            && dout.detections(&nms, f32::NAN).is_err()
    );
    let empty = HeadOutputV2 {
        box_raw: Tensor::zeros([2, 64, 0]),
        cls_raw: Tensor::zeros([2, 3, 0]),
        iou_raw: Some(Tensor::zeros([2, 1, 0])),
        aux_box_raw: Vec::new(),
        mode: HeadMode::O2m,
        o2o: None,
        anchors: folo_vision::decode::Anchors::default(),
        reg_max: 16,
        num_classes: 3,
    };
    assert_eq!(empty.detections(&nms, 0.5).unwrap(), vec![vec![]; 2]);
}
