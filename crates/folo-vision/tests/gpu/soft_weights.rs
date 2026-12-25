//! GPU parity and end-to-end F32/AMP tests for soft-weighted pseudo-label training (`loss.pseudo_weight_gamma`).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, autocast};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{ImageFormat, open};
use folo_test_support::TestDir;
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

use crate::common::gpu::{f32s, gpu_train_cfg, on_dev};
use crate::loss::{MATH_OPTS, case, check_parity, gpu_loss_settings};
use crate::{gpu, gpu_tc};

#[test]
fn gpu_soft_weighted_tal_and_loss_parity_unweighted_fast_path_and_validation() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, base_tgts) = case(505, 64, 3);
    // Mix: image 0 has mixed real (1.0) + pseudo (0.35, 0.72), image 1 has unweighted None (implicit 1.0),
    // image 2 is empty (0 boxes), image 3 has zero-weight edge case (0.0) + pseudo (0.45) + real (1.0).
    let mut mixed_tgts = base_tgts.clone();
    mixed_tgts[0].weights = Some(
        (0..mixed_tgts[0].len())
            .map(|j| match j % 3 {
                0 => 1.0,
                1 => 0.35,
                _ => 0.72,
            })
            .collect(),
    );
    mixed_tgts[1].weights = None;
    mixed_tgts[2].weights = None;
    mixed_tgts[3].weights = Some(
        (0..mixed_tgts[3].len())
            .map(|j| match j % 3 {
                0 => 0.0,
                1 => 0.45,
                _ => 1.0,
            })
            .collect(),
    );

    // 1. Zero-overhead unweighted fast path: gamma=0.0 ignores Some(weights), and weights=None with gamma>0
    //    both set `has_gt_weights = false` (no extra META words) and are bit-exact to unweighted GPU loss.
    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let raw_boxes: Vec<Vec<[f32; 4]>> =
        base_tgts.iter().map(|t| t.boxes.iter().copied().map(Xyxy::to_array).collect()).collect();
    let gts_none: Vec<_> = raw_boxes
        .iter()
        .zip(&base_tgts)
        .map(|(b, t)| folo_gpu::detect::ImageGt { boxes: b, labels: &t.labels, weights: None })
        .collect();
    let tal_default = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce).tal;
    let asg_none = folo_gpu::detect::assign(&bd, &cd, &at, &gts_none, 16, &tal_default).unwrap();
    assert!(!asg_none.desc.has_gt_weights);
    assert_eq!(asg_none.desc.meta_words(), asg_none.desc.gt_count_offset() + asg_none.desc.b);

    let gts_w: Vec<_> = raw_boxes
        .iter()
        .zip(&mixed_tgts)
        .map(|(b, t)| folo_gpu::detect::ImageGt {
            boxes: b,
            labels: &t.labels,
            weights: t.weights.as_deref(),
        })
        .collect();
    let asg_w = folo_gpu::detect::assign(&bd, &cd, &at, &gts_w, 16, &tal_default).unwrap();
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
        let gts =
            [folo_gpu::detect::ImageGt { boxes: &[[4., 4., 24., 24.]], labels: &[0], weights: Some(bad_w) }];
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
    write_yolo(
        &SyntheticConfig {
            images: 6,
            val_fraction: 0.34,
            imgsz: 64,
            seed: 93,
            classes: vec!["circle".into(), "square".into()],
            ..Default::default()
        },
        dir.path(),
        ImageFormat::Png,
    )
    .unwrap();
    let base = open(dir.path()).unwrap();
    let mut lines = String::new();
    for (i, e) in base.train.entries().iter().enumerate() {
        let name = e.image.file_name().unwrap().to_str().unwrap();
        let sc = if i % 2 == 0 { 1.0f32 } else { 0.5f32 };
        lines.push_str(&format!(
            "{{\"file\":\"{name}\",\"is_pseudo\":{},\"scores\":{}}}\n",
            i % 2 != 0,
            serde_json::to_string(&vec![sc; e.boxes.len()]).unwrap()
        ));
    }
    std::fs::write(dir.join("soft_scores.jsonl"), lines).unwrap();
    let loaded = open(dir.path()).unwrap();
    let td = TrainData { train: Arc::new(loaded.train), val: Arc::new(loaded.val), classes: loaded.classes };
    let mut tcfg = TrainConfig { arch: "folo2-n".into(), ..gpu_train_cfg(1, 2, 2, true) };
    tcfg.imgsz = 64;
    tcfg.loss.pseudo_weight_gamma = 1.0;
    let sum = Trainer::new(tcfg, td, TrainOptions::default()).unwrap().run().unwrap();
    assert!(sum.epochs[0].train_loss.total.is_finite());
}
