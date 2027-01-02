//! GPU parity and end-to-end F32/AMP tests for soft-weighted pseudo-label training (`pseudo_weight_gamma` & `pseudo_ignore_below`).

use folo_core::autocast;
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::{TrainConfig, TrainOptions, Trainer};

use crate::loss::{MATH_OPTS, case, check_parity, gpu_gts_boxes, gpu_loss_settings, to_gpu_gts};
use crate::*;

#[test]
fn gpu_soft_weights_pseudo_ignore_multiscale_and_validation_match_cpu() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, base_tgts) = case(505, 64, 3);
    let mut mixed_tgts = base_tgts.clone();
    mixed_tgts[0].weights = Some((0..mixed_tgts[0].len()).map(|j| [1.0, 0.35, 0.72][j % 3]).collect());
    (mixed_tgts[1].weights, mixed_tgts[2].weights) = (None, None);
    mixed_tgts[3].weights = Some((0..mixed_tgts[3].len()).map(|j| [0.0, 0.45, 1.0][j % 3]).collect());

    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let raw_boxes = gpu_gts_boxes(&base_tgts);
    let tal_default = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce).tal;
    let asg_none =
        folo_gpu::detect::assign(&bd, &cd, &at, &to_gpu_gts(&raw_boxes, &base_tgts), 16, &tal_default)
            .unwrap();
    assert!(
        !asg_none.desc.has_gt_weights
            && asg_none.desc.meta_words() == asg_none.desc.gt_count_offset() + asg_none.desc.b
    );
    let asg_w =
        folo_gpu::detect::assign(&bd, &cd, &at, &to_gpu_gts(&raw_boxes, &mixed_tgts), 16, &tal_default)
            .unwrap();
    assert!(
        asg_w.desc.has_gt_weights
            && asg_w.desc.meta_words() == asg_w.desc.gt_weight_offset() + asg_w.desc.b * asg_w.desc.g
    );

    let g_base = detection_loss(&bd, &cd, &anc, &base_tgts, &LossConfig::default()).unwrap();
    let bits4 = |o: &folo_vision::loss::LossOutput| {
        [o.total_value, o.items.box_, o.items.cls, o.items.dfl].map(f32::to_bits)
    };
    let g_mix = detection_loss(&bd, &cd, &anc, &mixed_tgts, &LossConfig::default()).unwrap();
    let g_gam = detection_loss(
        &bd,
        &cd,
        &anc,
        &base_tgts,
        &LossConfig { pseudo_weight_gamma: 2.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!((bits4(&g_mix), bits4(&g_gam)), (bits4(&g_base), bits4(&g_base)));

    let qfl_tal = TalConfig { eps_free: true, nwd_weight: 0.5, ..Default::default() };
    for (tag, cfg) in [
        ("bce_g1", LossConfig { pseudo_weight_gamma: 1.0, ..Default::default() }),
        ("bce_g2", LossConfig { pseudo_weight_gamma: 2.0, ..Default::default() }),
        ("mal_g1.5", LossConfig { mal_gamma: 2.0, pseudo_weight_gamma: 1.5, ..Default::default() }),
        (
            "vfl_rpiou_ot",
            LossConfig {
                cls_loss: ClsLossKind::Vfl,
                box_loss: BoxLossKind::Rpiou,
                dfl_ot_weight: 0.25,
                pseudo_weight_gamma: 1.25,
                ..Default::default()
            },
        ),
        (
            "qfl_saeiou_crps_nwd",
            LossConfig {
                cls_loss: ClsLossKind::Qfl,
                box_loss: BoxLossKind::Saeiou,
                nwd_weight: 0.5,
                dfl_crps_weight: 0.3,
                pseudo_weight_gamma: 0.75,
                tal: qfl_tal,
                ..Default::default()
            },
        ),
        ("o2o_g1.5", LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::o2o() }),
    ] {
        let r = check_parity(dev, &anc, (&bx, &cx), &mixed_tgts, &cfg, MATH_OPTS, tag);
        assert!(
            (r.got.target_score_sum - r.want.target_score_sum).abs()
                <= 1e-5 + 1e-5 * r.want.target_score_sum.abs(),
            "{tag}"
        );
        let (ga, ca) = (
            assign_batch_device(&bd, &cd, &anc, &mixed_tgts, &cfg).unwrap(),
            assign_batch(&bx, &cx, &anc, &mixed_tgts, &cfg).unwrap(),
        );
        assert!(
            ga.anchor == ca.anchor && ga.score.iter().zip(&ca.score).all(|(&g, &c)| (g - c).abs() < 1e-5),
            "{tag}"
        );
    }

    let (lo, hi) = folo_data::multi_scale_bounds(128, 0.25);
    assert_eq!((lo, hi), (96, 160));
    for side in [lo, hi, 128, lo] {
        let (a_ms, bx_ms, cx_ms, mut t_ms) = case(707, side, 3);
        t_ms[0].weights = Some(vec![1., 0.65, 0.15, 0.25]);
        let tal = TalConfig { min_box_size: 24., ..Default::default() };
        for (cls_loss, mal_gamma) in [(ClsLossKind::Bce, 1.5), (ClsLossKind::Vfl, 0.), (ClsLossKind::Qfl, 0.)]
        {
            let cfg = LossConfig {
                cls_loss,
                mal_gamma,
                pseudo_weight_gamma: 1.5,
                pseudo_ignore_below: 0.3,
                tal,
                ..Default::default()
            };
            check_parity(
                dev,
                &a_ms,
                (&bx_ms, &cx_ms),
                &t_ms,
                &cfg,
                MATH_OPTS,
                &format!("{cls_loss:?} {side}"),
            );
        }
    }

    let (anc6, bx6, cx6, base6) = case(606, 64, 3);
    let mut tgts = base6.clone();
    tgts[0].boxes.extend([Xyxy::new(10., 10., 42., 42.), Xyxy::new(14., 14., 46., 46.)]);
    tgts[0].labels.extend([1, 2]);
    let n0 = tgts[0].len();
    tgts[0].weights = Some(
        (0..n0)
            .map(|j| if j >= n0 - 2 { [0.15, 0.22][j - (n0 - 2)] } else { [1., 0.6, 0.2][j % 3] })
            .collect(),
    );
    tgts[1].weights = Some(vec![0.12; tgts[1].len()]);
    (tgts[2].weights, tgts[3].weights) = (None, None);

    let (bd6, cd6) = (on_dev(&bx6, dev), on_dev(&cx6, dev));
    let ign = LossConfig { pseudo_ignore_below: 0.3, ..Default::default() };
    for (tag, cfg) in [
        ("bce_ign", ign),
        ("bce_ign_soft", LossConfig { pseudo_weight_gamma: 0.75, ..ign }),
        ("mal_ign", LossConfig { mal_gamma: 2.0, ..ign }),
        ("vfl_ign", LossConfig { cls_loss: ClsLossKind::Vfl, pseudo_weight_gamma: 1.0, ..ign }),
        (
            "qfl_ign_o2o",
            LossConfig { cls_loss: ClsLossKind::Qfl, pseudo_ignore_below: 0.3, ..LossConfig::o2o() },
        ),
    ] {
        check_parity(dev, &anc6, (&bx6, &cx6), &tgts, &cfg, MATH_OPTS, tag);
        let (ga, ca) = (
            assign_batch_device(&bd6, &cd6, &anc6, &tgts, &cfg).unwrap(),
            assign_batch(&bx6, &cx6, &anc6, &tgts, &cfg).unwrap(),
        );
        assert!(
            ga.anchor == ca.anchor && ga.ignore_cls == ca.ignore_cls && !ga.ignore_cls.is_empty(),
            "{tag}"
        );
    }

    let all_ign: Vec<_> =
        base6.iter().map(|t| ImageTargets { weights: Some(vec![0.1; t.len()]), ..t.clone() }).collect();
    let ((bd_a, cd_a), (bc_a, cc_a)) = (
        (on_dev(&bx6, dev).requires_grad_(), on_dev(&cx6, dev).requires_grad_()),
        (bx6.detach().requires_grad_(), cx6.detach().requires_grad_()),
    );
    let (lg_a, lc_a) = (
        detection_loss(&bd_a, &cd_a, &anc6, &all_ign, &ign).unwrap(),
        detection_loss(&bc_a, &cc_a, &anc6, &all_ign, &ign).unwrap(),
    );
    assert!(
        lg_a.num_fg == 0
            && lc_a.num_fg == 0
            && (lg_a.items.cls - lc_a.items.cls).abs() <= 1e-4 * lc_a.items.cls.abs().max(1.)
    );
    let (dcls_g, dcls_c) = (
        f32s(lg_a.total.backward().unwrap().get(&cd_a).unwrap()),
        f32s(lc_a.total.backward().unwrap().get(&cc_a).unwrap()),
    );
    assert!(dcls_g.iter().zip(&dcls_c).all(|(&g, &c)| (g - c).abs() <= 1e-4 + 1e-4 * c.abs()));
    let cpu_all_asg = assign_batch(&bx6, &cx6, &anc6, &all_ign, &ign).unwrap();
    assert!(!cpu_all_asg.ignore_cls.is_empty() && cpu_all_asg.ignore_cls.iter().all(|&i| dcls_g[i] == 0.0));

    let mut cx_nan_v = f32s(&cx6);
    cx_nan_v[assign_batch(&bx6, &cx6, &anc6, &tgts, &ign).unwrap().ignore_cls[0]] = f32::NAN;
    let cx_nan = on_dev(&Tensor::from_vec(cx_nan_v, cx6.shape()).unwrap(), dev);
    assert!(!detection_loss(&bd6, &cx_nan, &anc6, &tgts, &ign).unwrap().is_finite());

    let anc32 = make_anchors(32, 32, &[8], 0.5);
    let at32 = folo_gpu::detect::AnchorTable { points: &anc32.points, strides: &anc32.strides };
    let (bx32, cx32) =
        (on_dev(&Tensor::zeros([1, 64, anc32.len()]), dev), on_dev(&Tensor::zeros([1, 2, anc32.len()]), dev));
    for bad_w in [&[0.5f32, 0.5][..], &[-0.1][..], &[1.1][..], &[f32::NAN][..]] {
        let gts = [folo_gpu::detect::ImageGt {
            boxes: &[[4., 4., 24., 24.]],
            labels: &[0],
            weights: Some(bad_w),
            ..Default::default()
        }];
        assert!(folo_gpu::detect::assign(&bx32, &cx32, &at32, &gts, 16, &tal_default).is_err());
    }
    for labels in [&[][..], &[2][..]] {
        let gts = [folo_gpu::detect::ImageGt {
            ignore_boxes: &[[4., 4., 24., 24.]],
            ignore_labels: labels,
            ..Default::default()
        }];
        assert!(folo_gpu::detect::assign(&bx32, &cx32, &at32, &gts, 16, &tal_default).is_err());
    }
}

#[test]
fn gpu_amp_soft_weighted_loss_and_trainer_smoke() {
    let (dev, _ctx, _lock) = gpu_tc!();
    let mut m_gpu = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(71)).unwrap();
    m_gpu.to_device(dev).unwrap();
    let x_gpu = rand_input([2, 3, 64, 64], 72, dev, DType::F16);
    let out_gpu = {
        let _a = autocast();
        m_gpu.forward(&x_gpu).unwrap()
    };
    assert_eq!(out_gpu.box_raw.dtype(), DType::F16);
    let (bg_f32, cg_f32) = (
        out_gpu.box_raw.to_dtype(DType::F32).unwrap().detach().requires_grad_(),
        out_gpu.cls_raw.to_dtype(DType::F32).unwrap().detach().requires_grad_(),
    );
    let (bc_f32, cc_f32) = (
        on_dev(&bg_f32, Device::Cpu).detach().requires_grad_(),
        on_dev(&cg_f32, Device::Cpu).detach().requires_grad_(),
    );
    let tgts = [
        ImageTargets { boxes: vec![Xyxy::new(8., 8., 40., 44.)], labels: vec![0], weights: Some(vec![0.4]) },
        ImageTargets {
            boxes: vec![Xyxy::new(16., 10., 56., 50.)],
            labels: vec![1],
            weights: Some(vec![1.0]),
        },
    ];
    let cfg = LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::default() };
    let (lg, lc) = (
        detection_loss(&bg_f32, &cg_f32, &out_gpu.anchors, &tgts, &cfg).unwrap(),
        detection_loss(&bc_f32, &cc_f32, &out_gpu.anchors, &tgts, &cfg).unwrap(),
    );
    assert!((lg.total_value - lc.total_value).abs() <= 1e-4 * lc.total_value.abs().max(1.0));
    let (gg, gc) = (lg.total.backward().unwrap(), lc.total.backward().unwrap());
    assert!(
        f32s(gg.get(&bg_f32).unwrap())
            .iter()
            .zip(&f32s(gc.get(&bc_f32).unwrap()))
            .all(|(g, c)| (g - c).abs() <= 1e-4 + 1e-3 * c.abs())
    );

    let dir = TestDir::new("gpu-amp-soft");
    let (_, td, _, _) = write_soft_yolo_dataset(dir.path(), 6, 0.34, 93, 0.35);
    let mut tcfg = TrainConfig {
        arch: "folo2-n".into(),
        imgsz: 64,
        multi_scale: 0.25,
        aux_head_gain: 0.3,
        v2_fdr_loops: Some(2),
        ..gpu_train_cfg(1, 2, 2, true)
    };
    (
        tcfg.loss.golsd_weight,
        tcfg.loss.mal_gamma,
        tcfg.loss.pseudo_weight_gamma,
        tcfg.loss.pseudo_ignore_below,
    ) = (0.5, 1.5, 1.0, 0.5);
    assert!(
        Trainer::new(tcfg, td, TrainOptions::default()).unwrap().run().unwrap().epochs[0]
            .train_loss
            .total
            .is_finite()
    );
}
