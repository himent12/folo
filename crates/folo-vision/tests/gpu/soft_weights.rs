//! GPU parity and end-to-end F32/AMP tests for soft-weighted pseudo-label training (`loss.pseudo_weight_gamma`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, autocast};
use folo_test_support::TestDir;
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::{TrainConfig, TrainOptions, Trainer};

use crate::common::gpu::{f32s, gpu_train_cfg, on_dev};
use crate::common::write_soft_yolo_dataset;
use crate::loss::{MATH_OPTS, case, check_parity, gpu_gts_boxes, gpu_loss_settings, to_gpu_gts};
use crate::{gpu, gpu_tc};

#[test]
fn gpu_soft_weighted_tal_and_loss_parity_unweighted_fast_path_and_validation() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, base_tgts) = case(505, 64, 3);
    // Mix: image 0 has mixed real (1.0) + pseudo (0.35, 0.72), image 1 has unweighted None (implicit 1.0),
    // image 2 is empty (0 boxes), image 3 has zero-weight edge case (0.0) + pseudo (0.45) + real (1.0).
    let mut mixed_tgts = base_tgts.clone();
    mixed_tgts[0].weights = Some((0..mixed_tgts[0].len()).map(|j| [1.0, 0.35, 0.72][j % 3]).collect());
    (mixed_tgts[1].weights, mixed_tgts[2].weights) = (None, None);
    mixed_tgts[3].weights = Some((0..mixed_tgts[3].len()).map(|j| [0.0, 0.45, 1.0][j % 3]).collect());

    // 1. Zero-overhead unweighted fast path: gamma=0.0 ignores Some(weights), and weights=None with gamma>0
    //    both set `has_gt_weights = false` (no extra META words) and are bit-exact to unweighted GPU loss.
    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let raw_boxes = gpu_gts_boxes(&base_tgts);
    let tal_default = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce).tal;
    let asg_none =
        folo_gpu::detect::assign(&bd, &cd, &at, &to_gpu_gts(&raw_boxes, &base_tgts), 16, &tal_default)
            .unwrap();
    assert!(!asg_none.desc.has_gt_weights);
    assert_eq!(asg_none.desc.meta_words(), asg_none.desc.gt_count_offset() + asg_none.desc.b);

    let asg_w =
        folo_gpu::detect::assign(&bd, &cd, &at, &to_gpu_gts(&raw_boxes, &mixed_tgts), 16, &tal_default)
            .unwrap();
    assert!(asg_w.desc.has_gt_weights);
    assert_eq!(asg_w.desc.meta_words(), asg_w.desc.gt_weight_offset() + asg_w.desc.b * asg_w.desc.g);

    let g_base = detection_loss(&bd, &cd, &anc, &base_tgts, &LossConfig::default()).unwrap();
    let g_ign = detection_loss(&bd, &cd, &anc, &mixed_tgts, &LossConfig::default()).unwrap();
    let g_none_g2 = detection_loss(
        &bd,
        &cd,
        &anc,
        &base_tgts,
        &LossConfig { pseudo_weight_gamma: 2.0, ..LossConfig::default() },
    )
    .unwrap();
    for (got, tag) in [(&g_ign, "gamma=0"), (&g_none_g2, "weights=None")] {
        assert_eq!(got.total_value.to_bits(), g_base.total_value.to_bits(), "{tag}");
        assert_eq!(got.items.box_.to_bits(), g_base.items.box_.to_bits(), "{tag}");
        assert_eq!(got.items.cls.to_bits(), g_base.items.cls.to_bits(), "{tag}");
        assert_eq!(got.items.dfl.to_bits(), g_base.items.dfl.to_bits(), "{tag}");
    }

    // 2. CPU <-> GPU parity (< 1e-5 assignment scores, forward items, and backward dbox/dcls)
    //    across BCE/MAL/VFL/QFL, CIoU/R-PIoU/S-AEIoU, NWD, OT-DFL, CRPS-DFL, o2m, and o2o.
    let cases = [
        ("bce_ciou_g1", LossConfig { pseudo_weight_gamma: 1.0, ..LossConfig::default() }),
        ("bce_ciou_g2", LossConfig { pseudo_weight_gamma: 2.0, ..LossConfig::default() }),
        ("mal_g1.5", LossConfig { mal_gamma: 2.0, pseudo_weight_gamma: 1.5, ..LossConfig::default() }),
        (
            "vfl_rpiou_ot",
            LossConfig {
                cls_loss: ClsLossKind::Vfl,
                box_loss: BoxLossKind::Rpiou,
                dfl_ot_weight: 0.25,
                pseudo_weight_gamma: 1.25,
                ..LossConfig::default()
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
                tal: TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::default() },
                ..LossConfig::default()
            },
        ),
        ("o2o_g1.5", LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::o2o() }),
    ];
    for (tag, cfg) in cases {
        let r = check_parity(dev, &anc, (&bx, &cx), &mixed_tgts, &cfg, MATH_OPTS, tag);
        assert!(
            (r.got.target_score_sum - r.want.target_score_sum).abs()
                <= 1e-5 + 1e-5 * r.want.target_score_sum.abs(),
            "{tag}: tss {} vs {}",
            r.got.target_score_sum,
            r.want.target_score_sum
        );
        // Tight < 1e-5 check on assign_batch_device scores vs CPU assign_batch.
        let gpu_asg = assign_batch_device(&bd, &cd, &anc, &mixed_tgts, &cfg).unwrap();
        let cpu_asg = assign_batch(&bx, &cx, &anc, &mixed_tgts, &cfg).unwrap();
        assert_eq!(gpu_asg.anchor, cpu_asg.anchor, "{tag}");
        for (k, (&gs, &cs)) in gpu_asg.score.iter().zip(&cpu_asg.score).enumerate() {
            assert!((gs - cs).abs() < 1e-5, "{tag} score[{k}]: gpu {gs} vs cpu {cs}");
        }
    }

    // 3. Direct folo_gpu::detect validation rejects mismatched length, negative, > 1.0, and NaN weights.
    let anc32 = make_anchors(32, 32, &[8], 0.5);
    let at32 = folo_gpu::detect::AnchorTable { points: &anc32.points, strides: &anc32.strides };
    let bx32 = on_dev(&Tensor::zeros([1, 64, anc32.len()]), dev);
    let cx32 = on_dev(&Tensor::zeros([1, 2, anc32.len()]), dev);
    let tal_s = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce).tal;
    for bad_w in [&[0.5f32, 0.5][..], &[-0.1][..], &[1.1][..], &[f32::NAN][..]] {
        let gts = [folo_gpu::detect::ImageGt {
            boxes: &[[4., 4., 24., 24.]],
            labels: &[0],
            weights: Some(bad_w),
            ..Default::default()
        }];
        assert!(folo_gpu::detect::assign(&bx32, &cx32, &at32, &gts, 16, &tal_s).is_err(), "{bad_w:?}");
    }
}

#[test]
fn gpu_amp_soft_weighted_loss_and_trainer_smoke() {
    let (dev, _ctx, _lock) = gpu_tc!();

    // 1. F16 autocast forward + F32 soft-weighted detection_loss parity with CPU reference.
    let mut m_gpu = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(71)).unwrap();
    m_gpu.to_device(dev).unwrap();
    let x_cpu = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(72));
    let x_gpu = on_dev(&x_cpu, dev).to_dtype(DType::F16).unwrap();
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
        bg_f32.to_device(folo_core::Device::Cpu).unwrap().detach().requires_grad_(),
        cg_f32.to_device(folo_core::Device::Cpu).unwrap().detach().requires_grad_(),
    );
    let tgts = [
        ImageTargets {
            boxes: vec![Xyxy::new(8.0, 8.0, 40.0, 44.0)],
            labels: vec![0],
            weights: Some(vec![0.4]),
        },
        ImageTargets {
            boxes: vec![Xyxy::new(16.0, 10.0, 56.0, 50.0)],
            labels: vec![1],
            weights: Some(vec![1.0]),
        },
    ];
    let cfg = LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::default() };
    let lg = detection_loss(&bg_f32, &cg_f32, &out_gpu.anchors, &tgts, &cfg).unwrap();
    let lc = detection_loss(&bc_f32, &cc_f32, &out_gpu.anchors, &tgts, &cfg).unwrap();
    assert!((lg.total_value - lc.total_value).abs() <= 1e-4 * lc.total_value.abs().max(1.0));
    let (gg, gc) = (lg.total.backward().unwrap(), lc.total.backward().unwrap());
    for (g, c) in f32s(gg.get(&bg_f32).unwrap()).iter().zip(&f32s(gc.get(&bc_f32).unwrap())) {
        assert!((g - c).abs() <= 1e-4 + 1e-3 * c.abs());
    }

    // 2. End-to-end GPU AMP Trainer run on a soft-weighted YOLO dataset (`folo2-n` + `pseudo_weight_gamma=1.0`).
    let dir = TestDir::new("gpu-amp-soft");
    let (_, td, _, _) = write_soft_yolo_dataset(dir.path(), 6, 0.34, 93, 0.35);
    let mut tcfg = TrainConfig { arch: "folo2-n".into(), ..gpu_train_cfg(1, 2, 2, true) };
    tcfg.imgsz = 64;
    tcfg.multi_scale = 0.25;
    tcfg.aux_head_gain = 0.3;
    tcfg.v2_fdr_loops = Some(2);
    tcfg.loss.golsd_weight = 0.5;
    tcfg.loss.mal_gamma = 1.5;
    tcfg.loss.pseudo_weight_gamma = 1.0;
    tcfg.loss.pseudo_ignore_below = 0.5;
    let sum = Trainer::new(tcfg, td, TrainOptions::default()).unwrap().run().unwrap();
    assert!(sum.epochs[0].train_loss.total.is_finite());
}

#[test]
fn multi_scale_soft_targets_and_gradients_match_cpu_on_revisited_grids() {
    let (dev, _lock) = gpu!();
    let (lo, hi) = folo_data::multi_scale_bounds(128, 0.25);
    assert_eq!((lo, hi), (96, 160));
    for side in [lo, hi, 128, lo] {
        let (anc, bx, cx, mut targets) = case(707, side, 3);
        targets[0].weights = Some(vec![1., 0.65, 0.15, 0.25]);
        for (kind, gamma) in [(ClsLossKind::Bce, 1.5), (ClsLossKind::Vfl, 0.), (ClsLossKind::Qfl, 0.)] {
            let cfg = LossConfig {
                cls_loss: kind,
                mal_gamma: gamma,
                pseudo_weight_gamma: 1.5,
                pseudo_ignore_below: 0.3,
                tal: TalConfig { min_box_size: 24., ..Default::default() },
                ..Default::default()
            };
            check_parity(dev, &anc, (&bx, &cx), &targets, &cfg, MATH_OPTS, &format!("{kind:?} {side}"));
        }
    }
}

#[test]
fn gpu_pseudo_ignore_below_matches_cpu_across_losses_and_edge_cases() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, base_tgts) = case(606, 64, 3);
    // Mix: image 0 has real (1.0) + overlapping low-conf ignore boxes (0.15, 0.22) + mid pseudo (0.6);
    // image 1 has ALL boxes below threshold (0 active GTs); image 2 is empty; image 3 has unweighted None.
    let mut tgts = base_tgts.clone();
    tgts[0].boxes.push(Xyxy::new(10.0, 10.0, 42.0, 42.0));
    tgts[0].labels.push(1);
    tgts[0].boxes.push(Xyxy::new(14.0, 14.0, 46.0, 46.0));
    tgts[0].labels.push(2);
    let n0 = tgts[0].len();
    tgts[0].weights = Some(
        (0..n0)
            .map(|j| if j >= n0 - 2 { [0.15, 0.22][j - (n0 - 2)] } else { [1.0, 0.6, 0.2][j % 3] })
            .collect(),
    );
    tgts[1].weights = Some(vec![0.12; tgts[1].len()]);
    tgts[2].weights = None;
    tgts[3].weights = None;

    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    for (tag, cfg) in [
        ("bce_ign", LossConfig { pseudo_ignore_below: 0.3, ..LossConfig::default() }),
        (
            "bce_ign_soft",
            LossConfig { pseudo_ignore_below: 0.3, pseudo_weight_gamma: 0.75, ..LossConfig::default() },
        ),
        ("mal_ign", LossConfig { mal_gamma: 2.0, pseudo_ignore_below: 0.3, ..LossConfig::default() }),
        (
            "vfl_ign",
            LossConfig {
                cls_loss: ClsLossKind::Vfl,
                pseudo_ignore_below: 0.3,
                pseudo_weight_gamma: 1.0,
                ..LossConfig::default()
            },
        ),
        (
            "qfl_ign_o2o",
            LossConfig { cls_loss: ClsLossKind::Qfl, pseudo_ignore_below: 0.3, ..LossConfig::o2o() },
        ),
    ] {
        let _r = check_parity(dev, &anc, (&bx, &cx), &tgts, &cfg, MATH_OPTS, tag);
        let gpu_asg = assign_batch_device(&bd, &cd, &anc, &tgts, &cfg).unwrap();
        let cpu_asg = assign_batch(&bx, &cx, &anc, &tgts, &cfg).unwrap();
        assert_eq!(gpu_asg.anchor, cpu_asg.anchor, "{tag}: anchors");
        assert_eq!(gpu_asg.ignore_cls, cpu_asg.ignore_cls, "{tag}: ignore_cls");
        assert!(!gpu_asg.ignore_cls.is_empty(), "{tag}: expected non-empty ignore_cls");
    }

    // All-ignored batch (`d.g == 0` on GPU) still masks ignored anchors and matches CPU loss & grad.
    let all_ign_tgts: Vec<ImageTargets> =
        base_tgts.iter().map(|t| ImageTargets { weights: Some(vec![0.1; t.len()]), ..t.clone() }).collect();
    let cfg_ign = LossConfig { pseudo_ignore_below: 0.3, ..LossConfig::default() };
    let (bd_all, cd_all) = (on_dev(&bx, dev).requires_grad_(), on_dev(&cx, dev).requires_grad_());
    let (bc_all, cc_all) = (bx.detach().requires_grad_(), cx.detach().requires_grad_());
    let lg_all = detection_loss(&bd_all, &cd_all, &anc, &all_ign_tgts, &cfg_ign).unwrap();
    let lc_all = detection_loss(&bc_all, &cc_all, &anc, &all_ign_tgts, &cfg_ign).unwrap();
    assert_eq!((lg_all.num_fg, lc_all.num_fg), (0, 0));
    assert!((lg_all.items.cls - lc_all.items.cls).abs() <= 1e-4 * lc_all.items.cls.abs().max(1.0));
    let (gg_all, gc_all) = (lg_all.total.backward().unwrap(), lc_all.total.backward().unwrap());
    let (dcls_g, dcls_c) = (f32s(gg_all.get(&cd_all).unwrap()), f32s(gc_all.get(&cc_all).unwrap()));
    for (k, (&g, &c)) in dcls_g.iter().zip(&dcls_c).enumerate() {
        assert!((g - c).abs() <= 1e-4 + 1e-4 * c.abs(), "all_ignored dcls[{k}]: {g} vs {c}");
    }
    let cpu_all_asg = assign_batch(&bx, &cx, &anc, &all_ign_tgts, &cfg_ign).unwrap();
    assert!(!cpu_all_asg.ignore_cls.is_empty());
    for &idx in &cpu_all_asg.ignore_cls {
        assert_eq!(dcls_g[idx], 0.0, "all_ignored GPU grad[{idx}] must be 0");
    }

    // NaN logit at an ignored index still flags non-finite on GPU.
    let cpu_asg = assign_batch(&bx, &cx, &anc, &tgts, &cfg_ign).unwrap();
    let mut cx_nan_v = f32s(&cx);
    cx_nan_v[cpu_asg.ignore_cls[0]] = f32::NAN;
    let cx_nan_d = on_dev(&Tensor::from_vec(cx_nan_v, cx.shape()).unwrap(), dev);
    let out_nan = detection_loss(&bd, &cx_nan_d, &anc, &tgts, &cfg_ign).unwrap();
    assert!(!out_nan.is_finite());

    // Direct folo_gpu::detect validation rejects mismatched ignore lengths and out-of-range ignore classes.
    let anc32 = make_anchors(32, 32, &[8], 0.5);
    let at32 = folo_gpu::detect::AnchorTable { points: &anc32.points, strides: &anc32.strides };
    let bx32 = on_dev(&Tensor::zeros([1, 64, anc32.len()]), dev);
    let cx32 = on_dev(&Tensor::zeros([1, 2, anc32.len()]), dev);
    let tal_s = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce).tal;
    let bad_len = [folo_gpu::detect::ImageGt {
        ignore_boxes: &[[4., 4., 24., 24.]],
        ignore_labels: &[],
        ..Default::default()
    }];
    let bad_cls = [folo_gpu::detect::ImageGt {
        ignore_boxes: &[[4., 4., 24., 24.]],
        ignore_labels: &[2],
        ..Default::default()
    }];
    assert!(folo_gpu::detect::assign(&bx32, &cx32, &at32, &bad_len, 16, &tal_s).is_err());
    assert!(folo_gpu::detect::assign(&bx32, &cx32, &at32, &bad_cls, 16, &tal_s).is_err());
}
