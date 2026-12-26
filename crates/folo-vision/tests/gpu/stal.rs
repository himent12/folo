//! GPU parity and edge-case tests for Small-Target-Aware Label Assignment (`loss.tal.stal_min_px`).

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::{Anchors, make_anchors};
use folo_vision::loss::{
    BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
    detection_loss_host, device_loss_supported, go_lsd_loss_for_assignment,
};
use folo_vision::model::v2::iou_quality_loss as iou_quality_loss_host;

use crate::common::gpu::{close_slice, f32s, on_dev};
use crate::gpu;
use crate::loss::{
    MATH_OPTS, assert_same_assignment, check_parity, gpu_loss_settings, single_anchor, single_gt,
};

#[track_caller]
fn check_assignment(
    dev: Device,
    bx: &Tensor,
    cx: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> folo_vision::loss::BatchAssignment {
    let got = assign_batch_device(&on_dev(bx, dev), &on_dev(cx, dev), anchors, targets, cfg).unwrap();
    let want = assign_batch(bx, cx, anchors, targets, cfg).unwrap();
    assert_same_assignment(&got, &want);
    got
}

fn stal_mixed_targets() -> Vec<ImageTargets> {
    vec![
        // Image 0: tiny 4x4, 8x20, 20x8, 12x12, near-border [0, 0, 4, 4], and a normal 64x64 box.
        ImageTargets {
            boxes: vec![
                Xyxy::new(30.0, 30.0, 34.0, 34.0),   // 4x4 strictly between stride-8 centers
                Xyxy::new(10.0, 40.0, 18.0, 60.0),   // 8x20 (sqrt=12.65 < 16)
                Xyxy::new(50.0, 12.0, 70.0, 20.0),   // 20x8 (sqrt=12.65 < 16)
                Xyxy::new(84.0, 84.0, 96.0, 96.0),   // 12x12 (sqrt=12 < 16)
                Xyxy::new(0.0, 0.0, 4.0, 4.0),       // near-border 4x4
                Xyxy::new(40.0, 40.0, 104.0, 104.0), // normal 64x64 overlapping small boxes
            ],
            labels: vec![0, 1, 2, 3, 4, 1],
            weights: None,
        },
        // Image 1: empty (0 GTs) in a mixed batch.
        ImageTargets::default(),
        // Image 2: occluded 4x4 inside large 100x100 + boundary 16x16 (not small at 16, small at 24) + 4x100 (sqrt=20).
        ImageTargets {
            boxes: vec![
                Xyxy::new(10.0, 10.0, 110.0, 110.0), // large 100x100
                Xyxy::new(50.0, 50.0, 54.0, 54.0),   // occluded 4x4
                Xyxy::new(2.0, 90.0, 18.0, 106.0),   // 16x16 exact boundary
                Xyxy::new(112.0, 4.0, 116.0, 104.0), // 4x100 (sqrt=20: >=16, <24)
            ],
            labels: vec![0, 2, 3, 4],
            weights: None,
        },
        // Image 3: negative-border tiny box + cluster of tiny boxes competing for nearby anchors.
        ImageTargets {
            boxes: vec![
                Xyxy::new(-2.0, -2.0, 2.0, 2.0),
                Xyxy::new(60.0, 60.0, 64.0, 64.0),
                Xyxy::new(61.0, 61.0, 65.0, 65.0),
                Xyxy::new(62.0, 62.0, 66.0, 66.0),
            ],
            labels: vec![1, 0, 2, 3],
            weights: None,
        },
    ]
}

#[test]
fn gpu_stal_assign_and_loss_parity_across_scales_o2m_o2o_and_aux_losses() {
    let (dev, _lock) = gpu!();
    let anchors = make_anchors(128, 128, &[8, 16, 32], 0.5);
    let (b, nc, r, a) = (4usize, 5usize, 16usize, anchors.len());
    let mut rng = Rng::seed(0x57A1_2026);
    let bx = Tensor::randn([b, 4 * r, a], 0.0, 1.4, &mut rng);
    let cx = Tensor::rand_uniform([b, nc, a], -5.5, 2.0, &mut rng);
    let tgts = stal_mixed_targets();

    // 1. Explicit device_loss_supported check for STAL configs.
    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    for stal_min_px in [0.0f32, 16.0, 24.0] {
        let cfg =
            LossConfig { tal: TalConfig { stal_min_px, ..TalConfig::default() }, ..LossConfig::default() };
        assert!(
            device_loss_supported(&bd, &cfg),
            "expected device_loss_supported for stal_min_px={stal_min_px}"
        );
        assert!(
            device_loss_supported(&bd, &cfg.o2o_branch(true)),
            "expected device_loss_supported for o2o stal_min_px={stal_min_px}"
        );
    }

    // 2. Full assign_batch + detection_loss (forward items + dbox + dcls) parity across STAL modes.
    let stal16 = TalConfig { stal_min_px: 16.0, ..Default::default() };
    let no_min = TalConfig { min_box_size: 0.0, ..stal16 };
    let o2o = TalConfig { stal_min_px: 16.0, ..TalConfig::o2o() };
    let eps_free = |tal| TalConfig { eps_free: true, nwd_weight: 0.25, ..tal };
    let loss = |tal| LossConfig { tal, ..Default::default() };
    let rpiou = LossConfig {
        box_loss: BoxLossKind::Rpiou,
        nwd_weight: 0.25,
        dfl_ot_weight: 0.25,
        ..loss(eps_free(stal16))
    };
    let o2o24 = TalConfig { stal_min_px: 24.0, ..o2o };
    let vfl = LossConfig {
        cls_loss: ClsLossKind::Vfl,
        box_loss: BoxLossKind::Saeiou,
        dfl_crps_weight: 0.25,
        ..loss(eps_free(o2o24))
    };
    let qfl = LossConfig { cls_loss: ClsLossKind::Qfl, ..loss(TalConfig { topk: 1, ..no_min }) };
    let cases = [
        ("stal16_o2m_default", loss(stal16)),
        ("stal24_o2m_default", loss(TalConfig { stal_min_px: 24.0, ..stal16 })),
        ("stal16_minbox0", loss(no_min)),
        ("stal16_o2o", loss(o2o)),
        ("stal24_o2o_minbox0", loss(TalConfig { min_box_size: 0.0, ..o2o24 })),
        ("stal16_epsfree_nwd_rpiou", rpiou),
        ("stal24_vfl_saeiou_crps_o2o", vfl),
        ("stal16_qfl_topk1", qfl),
    ];
    for (tag, cfg) in &cases {
        let r = check_parity(dev, &anchors, (&bx, &cx), &tgts, cfg, MATH_OPTS, tag);
        assert!(r.got.num_fg > 0, "{tag}: expected foreground positives");
    }

    // 3. Soft-weighted pseudo-labels + STAL (weights must multiply AFTER zero-score lift & rescue).
    let mut w_tgts = tgts.clone();
    w_tgts[0].weights = Some(vec![0.4, 0.8, 0.0, 1.0, 0.5, 0.7]);
    w_tgts[2].weights = Some(vec![1.0, 0.3, 0.6, 0.9]);
    w_tgts[3].weights = Some(vec![0.25, 0.5, 0.0, 1.0]);
    let w_cfg = LossConfig { pseudo_weight_gamma: 1.5, ..loss(no_min) };
    check_parity(dev, &anchors, (&bx, &cx), &w_tgts, &w_cfg, MATH_OPTS, "stal16_soft_weights");

    // 4. Zero-sync GPU `iou_quality_loss` and `go_lsd_loss` directly on STAL device Assignment vs host.
    let aux_cfg = LossConfig {
        box_loss: BoxLossKind::Rpiou,
        nwd_weight: 0.25,
        golsd_weight: 0.5,
        golsd_temp: 2.0,
        ..loss(eps_free(no_min))
    };
    let iou_h = Tensor::randn([b, 1, a], 0.0, 0.8, &mut rng).requires_grad_();
    let early_h = Tensor::randn([b, 4 * r, a], 0.0, 1.2, &mut rng).requires_grad_();
    let iou_d = on_dev(&iou_h.detach(), dev).requires_grad_();
    let early_d = on_dev(&early_h.detach(), dev).requires_grad_();
    let host_asg = assign_batch(&bx, &cx, &anchors, &tgts, &aux_cfg).unwrap();
    let host_iou = iou_quality_loss_host(&iou_h, &bx, &anchors, &host_asg, r, 0.5).unwrap();
    let host_golsd = go_lsd_loss_for_assignment(&early_h, &bx, &host_asg, r, 2.0, 0.5).unwrap();

    let raw_boxes: Vec<Vec<[f32; 4]>> =
        tgts.iter().map(|t| t.boxes.iter().copied().map(Xyxy::to_array).collect()).collect();
    let gts_gpu: Vec<_> = raw_boxes
        .iter()
        .zip(&tgts)
        .map(|(boxes, t)| folo_gpu::detect::ImageGt { boxes, labels: &t.labels, weights: None })
        .collect();
    let at = folo_gpu::detect::AnchorTable { points: &anchors.points, strides: &anchors.strides };
    let mut ls = gpu_loss_settings(&aux_cfg, folo_gpu::detect::ClsLossKind::Bce);
    ls.box_loss = folo_gpu::detect::BoxLossKind::Rpiou;
    let (dev_loss, dev_asg) =
        folo_gpu::detect::detection_loss_with_assignment(&bd, &cd, &at, &gts_gpu, &ls).unwrap();
    let gpu_iou = folo_gpu::detect::iou_quality_loss(&iou_d, &bd, &dev_asg, &dev_loss.stats, 0.5).unwrap();
    let gpu_golsd =
        folo_gpu::detect::go_lsd_loss(&early_d, &bd, &dev_asg, &dev_loss.stats, 2.0, 0.5).unwrap();

    let (hi_v, gi_v) =
        (host_iou.item::<f32>().unwrap(), gpu_iou.to_device(Device::Cpu).unwrap().item::<f32>().unwrap());
    let (hg_v, gg_v) =
        (host_golsd.item::<f32>().unwrap(), gpu_golsd.to_device(Device::Cpu).unwrap().item::<f32>().unwrap());
    assert!(
        (gi_v - hi_v).abs() <= 2e-4 * hi_v.abs().max(1e-3),
        "iou_quality_loss: gpu {gi_v} vs host {hi_v}"
    );
    assert!((gg_v - hg_v).abs() <= 2e-4 * hg_v.abs().max(1e-3), "go_lsd_loss: gpu {gg_v} vs host {hg_v}");

    let g_iou_h = f32s(host_iou.backward().unwrap().get(&iou_h).unwrap());
    let g_iou_d = f32s(gpu_iou.backward().unwrap().get(&iou_d).unwrap());
    close_slice(&g_iou_d, &g_iou_h, 2e-4, 2e-3, "stal_iou_quality_grad");

    let g_gl_h = f32s(host_golsd.backward().unwrap().get(&early_h).unwrap());
    let g_gl_d = f32s(gpu_golsd.backward().unwrap().get(&early_d).unwrap());
    close_slice(&g_gl_d, &g_gl_h, 2e-4, 2e-3, "stal_golsd_grad");

    assert!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry().is_empty());
}

#[test]
fn gpu_stal_edge_cases_wide_fallback_stealing_zero_score_lift_and_degenerate_gts() {
    let (dev, _lock) = gpu!();
    let r = 4usize;

    // 1. Wide fallback beyond `probe_k = 8` (mirrors CPU test 7b: 10 anchors, 5 small GTs -> g4 must take
    //    free anchors 8..9 instead of robbing g0 below `min_k`).
    let row = |n| Anchors {
        points: (0..n).map(|i| [0.5 + i as f32, 0.5]).collect(),
        strides: vec![8.; n],
        ..Default::default()
    };
    let anc10 = row(10);
    let bx10 = Tensor::zeros([1, 4 * r, 10]);
    let mut cls10 = vec![-4.6f32; 5 * 10];
    for g in 0..4 {
        cls10[g * 10 + 2 * g] = 4.6;
        cls10[g * 10 + 2 * g + 1] = 4.6;
    }
    let cx10 = Tensor::from_vec(cls10, [1, 5, 10]).unwrap();
    let tgts10 = vec![ImageTargets {
        boxes: vec![
            Xyxy::new(2.0, 2.0, 14.0, 6.0),
            Xyxy::new(18.0, 2.0, 30.0, 6.0),
            Xyxy::new(34.0, 2.0, 46.0, 6.0),
            Xyxy::new(50.0, 2.0, 62.0, 6.0),
            Xyxy::new(3.0, 2.5, 5.0, 5.5),
        ],
        labels: vec![0, 1, 2, 3, 4],
        weights: None,
    }];
    let cfg10 = LossConfig {
        reg_max: r,
        tal: TalConfig { min_box_size: 0.0, stal_min_px: 16.0, ..TalConfig::default() },
        ..LossConfig::default()
    };
    let got10 = check_assignment(dev, &bx10, &cx10, &anc10, &tgts10, &cfg10);
    for l in 0..5u32 {
        assert_eq!(got10.label.iter().filter(|&&x| x == l).count(), 2, "wide fallback count for label {l}");
    }
    check_parity(dev, &anc10, (&bx10, &cx10), &tgts10, &cfg10, MATH_OPTS, "wide_fallback_loss");

    // 2. Stealing 2 anchors from a large donor (3 anchors total -> large keeps 1, tiny steals 2) +
    //    last-resort mode-2 steal (`na = 2`, 2 small GTs -> `[1, 1]`).
    let anc3 = row(3);
    let bx3 = Tensor::full([1, 4 * r, 3], 0.25);
    let cx3 = Tensor::from_slice(&[3.0f32, 3.0, 3.0, -3.0, -3.0, -3.0], [1, 2, 3]).unwrap();
    let tgts3 = vec![ImageTargets {
        boxes: vec![Xyxy::new(0.0, 0.0, 24.0, 24.0), Xyxy::new(2.0, 2.0, 6.0, 6.0)],
        labels: vec![0, 1],
        weights: None,
    }];
    check_parity(dev, &anc3, (&bx3, &cx3), &tgts3, &cfg10, MATH_OPTS, "steal_from_large_donor");

    let anc2 = row(2);
    let bx2 = Tensor::zeros([1, 4 * r, 2]);
    let cx2 = Tensor::from_slice(&[4.0f32, 4.0, -4.0, -4.0], [1, 2, 2]).unwrap();
    let tgts2 = vec![ImageTargets {
        boxes: vec![Xyxy::new(1.0, 2.0, 15.0, 6.0), Xyxy::new(2.0, 2.5, 5.0, 5.5)],
        labels: vec![0, 1],
        weights: None,
    }];
    let got2 = check_assignment(dev, &bx2, &cx2, &anc2, &tgts2, &cfg10);
    assert_eq!(got2.label, vec![1, 0]);

    // 3. Zero-score lift (cls_raw = -100 -> sigmoid = 0 -> m = 0 -> t = 0 -> STAL lifts t >= 0.1).
    let cx_neg = Tensor::full([1, 2, 3], -100.0);
    let tgts_lift = single_gt(2., 2., 6., 6.);
    let got_lift = check_assignment(dev, &bx3, &cx_neg, &anc3, &tgts_lift, &cfg10);
    assert!(got_lift.num_fg() >= 2 && got_lift.score.iter().all(|s| (0.1..=1.0).contains(s)));
    let l_gpu = detection_loss(&on_dev(&bx3, dev), &on_dev(&cx_neg, dev), &anc3, &tgts_lift, &cfg10).unwrap();
    let l_host = detection_loss_host(&bx3, &cx_neg, &anc3, &tgts_lift, &cfg10).unwrap();
    assert!((l_gpu.total_value - l_host.total_value).abs() <= 2e-4 * l_host.total_value.abs().max(1.0));

    // 4. Degenerate GT boxes (NaN, zero-area, inverted) are NEVER rescued by STAL.
    let tgts_bad = vec![ImageTargets {
        boxes: vec![
            Xyxy::new(f32::NAN, 0.0, 4.0, 4.0),
            Xyxy::new(4.0, 4.0, 4.0, 8.0),
            Xyxy::new(8.0, 8.0, 4.0, 4.0),
        ],
        labels: vec![0, 0, 1],
        weights: None,
    }];
    let got_bad =
        assign_batch_device(&on_dev(&bx3, dev), &on_dev(&cx3, dev), &anc3, &tgts_bad, &cfg10).unwrap();
    let want_bad = assign_batch(&bx3, &cx3, &anc3, &tgts_bad, &cfg10).unwrap();
    assert_eq!(got_bad.num_fg(), 0);
    assert_eq!(want_bad.num_fg(), 0);

    // 5. `topk = 2` backfill truncation + equal-m anchor tie-breaking (1 in-box + 2 outside nearest -> 3 -> 2).
    let anc_thin = Anchors {
        points: vec![[8.0, 1.0], [9.0, 8.0], [7.0, 8.0]],
        strides: vec![1.0; 3],
        ..Default::default()
    };
    let bx_thin = Tensor::zeros([1, 4 * r, 3]);
    let cx_thin = Tensor::zeros([1, 2, 3]);
    // 1x16 at (8,8). Anchor 0 is inside, 1 and 2 are equally close.
    let tgts_thin = single_gt(7.5, 0., 8.5, 16.);
    let cfg_k2 = LossConfig { tal: TalConfig { topk: 2, ..cfg10.tal }, ..cfg10 };
    let got_thin = check_assignment(dev, &bx_thin, &cx_thin, &anc_thin, &tgts_thin, &cfg_k2);
    assert_eq!(got_thin.num_fg(), 2);

    // 6. Direct folo_gpu::detect validation rejects negative / NaN / Inf stal_min_px.
    let at3 = folo_gpu::detect::AnchorTable { points: &anc3.points, strides: &anc3.strides };
    let gts3 = [folo_gpu::detect::ImageGt { boxes: &[[2., 2., 6., 6.]], labels: &[0], weights: None }];
    let (bd3, cd3) = (on_dev(&bx3, dev), on_dev(&cx3, dev));
    for bad_stal in [-0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut tal = gpu_loss_settings(&cfg10, folo_gpu::detect::ClsLossKind::Bce).tal;
        tal.stal_min_px = bad_stal;
        assert!(folo_gpu::detect::assign(&bd3, &cd3, &at3, &gts3, r, &tal).is_err(), "{bad_stal}");
    }
}

#[test]
fn gpu_stal_subnormal_rounding_subnormal_divisor_and_extreme_exponents_match_host() {
    let (dev, _lock) = gpu!();
    let r = 4usize;

    // 1. Exact intermediate f32 rounding boundary (Greptile P1) + subnormal divisor (Neon B1):
    //    `beta = 6, u ≈ 3.0e-8, sqrt(score) ≈ 0.8, eps_free = true`:
    //    `u^6 ≈ 7.29e-46` rounds UP in IEEE-754 f32 to `2^-149`; `0.8 * 2^-149 ≈ 1.12e-45` rounds
    //    UP again to `m = 2^-149` (whereas unrounded `0.8 * 7.29e-46 ≈ 5.83e-46` rounds to `0` and
    //    would falsely trigger STAL lift to `0.1`). Then `mm = 2^-149` is a subnormal divisor, so
    //    `tal_targets` must use the exponent-split path to produce `t = (m / mm) * u ≈ 3.0e-8`.
    let bx = Tensor::zeros([1, 4 * r, 1]);
    let logit = (16.0f32 / 9.0).ln(); // sigmoid = 0.64, sqrt = 0.8
    let base = TalConfig {
        topk: 1,
        alpha: 0.5,
        beta: 6.0,
        eps: 0.0,
        eps_free: true,
        min_box_size: 0.0,
        stal_min_px: 16.0,
        ..Default::default()
    };
    let far = single_gt(0.77755, 2.5, 3.77755, 5.5);
    let near = single_gt(1.6, 2.5, 4.6, 5.5);

    // Without eps-free normalization, sigmoid(-9.2)^10 gives a subnormal divisor.
    let eps0 = TalConfig { alpha: 10.0, beta: 1.0, eps_free: false, ..base };
    // A zero class score with alpha=0 still exercises m=2^-149.
    let zero = TalConfig { alpha: 0.0, ..base };
    // u=exp(-5.7/12.8). Its 200.5th power is subnormal but the naive mantissa power overflows.
    let large = TalConfig { beta: 200.5, eps: 1e-9, ..base };
    for (tag, x, cls, targets, tal, lo, hi) in [
        ("rounding", 224.0, logit, &far, base, 1e-8, 1e-6),
        ("subnormal divisor", 12.0, -9.2, &near, eps0, 0.3, 0.7),
        ("zero alpha", 224.0, -100.0, &far, zero, 1e-8, 1e-6),
        ("large beta", 8.8, logit, &near, large, 0.5, f32::INFINITY),
    ] {
        let anchors = single_anchor([x, 4.0], 1.0);
        let cx = Tensor::full([1, 2, 1], cls);
        let cfg = LossConfig { reg_max: r, tal, ..Default::default() };
        let got = check_assignment(dev, &bx, &cx, &anchors, targets, &cfg);
        let score = got.score[0];
        assert!(
            score.is_finite() && score > lo && score < hi,
            "{tag}: expected score in ({lo},{hi}), got {score}"
        );
        if tag == "rounding" {
            assert_eq!(got.num_fg(), 1);
            check_parity(dev, &anchors, (&bx, &cx), targets, &cfg, MATH_OPTS, "stal_subnormal_epsfree");
        }
    }
}
