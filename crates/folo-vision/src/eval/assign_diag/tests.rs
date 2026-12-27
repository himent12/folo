use super::*;
use crate::decode::make_anchors;
use crate::loss::{ImageTargets, LossConfig, assign_batch};
use folo_core::{Tensor, rng::Rng};

#[test]
fn assignment_diagnostics_validate_exponents_before_nwd() {
    let mut cfg = AssignDiagConfig::default();
    cfg.tal.alpha = -1.0;
    cfg.tal.nwd_weight = 2.0;
    assert_eq!(cfg.validate().unwrap_err(), "tal.alpha must be finite and >= 0, got -1");
}

#[test]
fn bit_exact_positive_count_and_tss_parity_with_assign_batch() {
    let anchors = make_anchors(96, 320, &[8, 16, 32], 0.5);
    let (b, nc, rm, a) = (3usize, 2usize, 16usize, anchors.len());
    let mut rng = Rng::seed(1131);
    let box_raw = Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng);
    let cls_raw = Tensor::rand_uniform([b, nc, a], -5.0, 2.0, &mut rng);
    let iou_raw = Tensor::rand_uniform([b, 1, a], -3.0, 3.0, &mut rng);

    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(40.0, 30.0, 50.0, 52.0), Xyxy::new(47.0, 39.0, 50.0, 42.6)],
            labels: vec![0, 1],
            weights: None,
        },
        ImageTargets {
            boxes: vec![Xyxy::new(100.0, 20.0, 112.0, 44.0), Xyxy::new(200.5, 48.2, 203.5, 51.8)],
            labels: vec![0, 1],
            weights: None,
        },
        ImageTargets::default(),
    ];

    let configs = [
        ("default", TalConfig::default()),
        ("omni_nwd", TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::default() }),
        ("o2o_nwd", TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::o2o() }),
        ("stal_16", TalConfig { eps_free: true, nwd_weight: 0.5, stal_min_px: 16.0, ..TalConfig::default() }),
    ];

    for (label, tal) in configs {
        let lcfg = LossConfig { reg_max: rm, tal, ..LossConfig::default() };
        let asg = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &lcfg).unwrap();

        let mut acc =
            AssignDiagAccumulator::new(nc, AssignDiagConfig { tal, reg_max: rm, ..Default::default() });
        acc.add_batch(&box_raw, &cls_raw, Some(&iou_raw), &anchors, &targets).unwrap();
        let rep = acc.compute();

        assert_eq!(rep.overall.total_positives as usize, asg.num_fg(), "{label}: total positives");
        assert!(
            (rep.overall.target_score_sum - asg.target_score_sum()).abs() < 1e-6,
            "{label}: tss {} vs {}",
            rep.overall.target_score_sum,
            asg.target_score_sum()
        );
        let stride_sum: u64 = rep.overall.positives_by_stride.values().sum();
        assert_eq!(stride_sum, rep.overall.total_positives, "{label}: stride sum");
    }
}

#[test]
fn dfl_ceiling_conflict_stealing_stal_rescue_and_iou_suppression() {
    // 1. DFL geometry ceiling on a 3x3.6 ball sitting halfway between stride-8 anchors:
    //    anchors at (4,4), (12,4), (4,12), (12,12); ball centered at (8,8) -> [6.5, 6.2, 9.5, 9.8].
    let ball = Xyxy::new(6.5, 6.2, 9.5, 9.8);
    let ceil_m0 = dfl_ceiling_iou(&ball, [0.5, 0.5], 8.0, 16, 0);
    let ceil_m4 = dfl_ceiling_iou(&ball, [0.5, 0.5], 8.0, 16, 4);
    let ceil_s4 = dfl_ceiling_iou(&ball, [1.5, 1.5], 4.0, 16, 0); // stride-4 anchor at (6, 6)
    assert!((ceil_m0 - 10.8 / 31.9).abs() < 1e-3, "expected ~0.338, got {ceil_m0}");
    assert!(ceil_m4 > 0.999, "dfl_margin=4 should remove ceiling, got {ceil_m4}");
    assert!(ceil_s4 > ceil_m0 * 2.0, "stride-4 should lift ceiling ({ceil_s4} vs {ceil_m0})");

    // 2. Conflict stealing & STAL rescue + pre-NMS `p_cls` vs `iou_head` suppression:
    //    Single stride-8 level on 32x32 -> 4x4 = 16 anchors at (4,4), (12,4), ..., (28,28).
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let a = anchors.len();
    let rm = 16usize;
    // Player covers [0, 0, 24, 24]; ball [6.5, 6.2, 9.5, 9.8] shares same candidates.
    let targets = vec![ImageTargets {
        boxes: vec![Xyxy::new(0.0, 0.0, 24.0, 24.0), ball],
        labels: vec![0, 1],
        weights: None,
    }];
    // Set box logits so every anchor predicts closely around the player `[0, 0, 24, 24]`
    // (high `u_player ~ 1.0 >> u_ball`), causing the player to steal all shared candidate anchors.
    let mut box_v = vec![-10.0f32; 4 * rm * a];
    for an in 0..a {
        let [px, py] = anchors.points[an];
        let s = anchors.strides[an];
        let ltrb = [
            (px - 0.0 / s).clamp(0.0, (rm - 1) as f32).round() as usize,
            (py - 0.0 / s).clamp(0.0, (rm - 1) as f32).round() as usize,
            (24.0 / s - px).clamp(0.0, (rm - 1) as f32).round() as usize,
            (24.0 / s - py).clamp(0.0, (rm - 1) as f32).round() as usize,
        ];
        for (side, &bin) in ltrb.iter().enumerate() {
            box_v[(side * rm + bin) * a + an] = 10.0;
        }
    }
    // Set ball cls logit high (+0.5 -> p_cls ~ 0.622 > 0.25) on anchor 0 (4,4), but iou logit very low (-4.0 -> p_iou ~ 0.018),
    // so fused = sqrt(0.622 * 0.018) ~ 0.106 < 0.25!
    let mut cls_v = vec![-5.0f32; 2 * a];
    cls_v[a] = 0.5; // class 1, anchor 0
    let iou_v = vec![-4.0f32; a];

    let box_t = Tensor::from_vec(box_v, [1, 4 * rm, a]).unwrap();
    let cls_t = Tensor::from_vec(cls_v, [1, 2, a]).unwrap();
    let iou_t = Tensor::from_vec(iou_v, [1, 1, a]).unwrap();

    let base_tal = TalConfig { eps_free: true, nwd_weight: 0.5, min_box_size: 16.0, ..TalConfig::default() };
    let mut acc_no_stal =
        AssignDiagAccumulator::new(2, AssignDiagConfig { tal: base_tal, ..Default::default() });
    acc_no_stal.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    let r_no_stal = acc_no_stal.compute();
    let ball_diag = &r_no_stal.per_class[1].assign;
    assert_eq!(ball_diag.gt_without_inside_anchor, 1);
    assert_eq!(ball_diag.gt_conflict_stolen, 1);
    assert_eq!(ball_diag.gt_starved, 1);
    assert_eq!(ball_diag.total_positives, 0);
    // Pre-NMS separation: raw p_cls passes 0.25, fused score is killed by low iou_head!
    assert_eq!(ball_diag.gt_local_cls_above_conf, 1);
    assert_eq!(ball_diag.gt_local_fused_above_conf, 0);
    assert!(ball_diag.gt_local_max_p_cls.max > 0.60);
    assert!(ball_diag.gt_local_max_fused.max < 0.15);

    // With STAL enabled (`stal_min_px = 16.0`), the starved ball is rescued!
    let stal_tal = TalConfig { stal_min_px: 16.0, ..base_tal };
    let mut acc_stal =
        AssignDiagAccumulator::new(2, AssignDiagConfig { tal: stal_tal, ..Default::default() });
    acc_stal.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    let r_stal = acc_stal.compute();
    let ball_stal = &r_stal.per_class[1].assign;
    assert_eq!(ball_stal.gt_stal_rescued, 1);
    assert_eq!(ball_stal.gt_starved, 0);
    assert!(ball_stal.total_positives >= 2);

    // Merge invariance check.
    let mut acc_m1 = AssignDiagAccumulator::new(2, AssignDiagConfig { tal: stal_tal, ..Default::default() });
    let mut acc_m2 = AssignDiagAccumulator::new(2, AssignDiagConfig { tal: stal_tal, ..Default::default() });
    acc_m1.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    acc_m2.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    acc_m1.merge(acc_m2);
    let mut acc_double =
        AssignDiagAccumulator::new(2, AssignDiagConfig { tal: stal_tal, ..Default::default() });
    acc_double.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    acc_double.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    assert_eq!(acc_m1.compute(), acc_double.compute());
}

#[test]
fn dfl_margin_batch_parity_nonfinite_contract_and_edge_guards() {
    // 1. Sub-0.5 px box, mixed-axis box (`1.0 x 0.25`) with dfl_margin=1, and non-finite anchor_pt guard.
    let micro = Xyxy::new(3.875, 3.875, 4.125, 4.125); // 0.25x0.25 centered at stride-8 anchor (4, 4)
    assert!((dfl_ceiling_iou(&micro, [0.5, 0.5], 8.0, 16, 1) - 1.0).abs() < 1e-5);
    let mixed_axis = Xyxy::new(4.75, 3.875, 5.75, 4.125); // x needs expansion (w=1.0), y needs raw (h=0.25)
    assert!((dfl_ceiling_iou(&mixed_axis, [0.5, 0.5], 8.0, 16, 1) - 1.0).abs() < 1e-5);
    assert_eq!(dfl_ceiling_iou(&micro, [f32::INFINITY, 0.5], 8.0, 16, 0), 0.0);

    // 2. `AssignDiagConfig::validate()` rejects invalid TAL parameters.
    assert!(
        AssignDiagConfig { tal: TalConfig { nwd_weight: 1.5, ..TalConfig::default() }, ..Default::default() }
            .validate()
            .is_err()
    );
    assert!(
        AssignDiagConfig {
            tal: TalConfig { stal_min_px: -1.0, ..TalConfig::default() },
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    // 3. `anchors.dfl_margin = 4` end-to-end parity with `assign_batch` on margin-expanded targets,
    //    while preserving unexpanded size buckets & `gt_without_inside_anchor`, plus `iou_raw = None`.
    let mut anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    anchors.dfl_margin = 4;
    let (b, nc, rm, a) = (2usize, 2usize, 16usize, anchors.len());
    let mut rng = Rng::seed(2026);
    let box_raw = Tensor::rand_uniform([b, 4 * rm, a], -1.5, 1.5, &mut rng);
    let cls_raw = Tensor::rand_uniform([b, nc, a], -4.0, 1.0, &mut rng);
    let raw_targets = vec![
        ImageTargets { boxes: vec![Xyxy::new(5.0, 5.0, 7.0, 7.0)], labels: vec![1], weights: None }, // 2x2 tiny, no inside anchor
        ImageTargets { boxes: vec![Xyxy::new(20.0, 20.0, 40.0, 40.0)], labels: vec![0], weights: None }, // 20x20 normal
    ];
    let exp_targets: Vec<ImageTargets> = raw_targets
        .iter()
        .map(|t| ImageTargets {
            boxes: t
                .boxes
                .iter()
                .map(|b| Xyxy::new(b.x1 - 4.0, b.y1 - 4.0, b.x2 + 4.0, b.y2 + 4.0))
                .collect(),
            labels: t.labels.clone(),
            weights: t.weights.clone(),
        })
        .collect();
    let tal = TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::default() };
    let asg = assign_batch(
        &box_raw,
        &cls_raw,
        &anchors,
        &exp_targets,
        &LossConfig { reg_max: rm, tal, ..LossConfig::default() },
    )
    .unwrap();
    let mut acc = AssignDiagAccumulator::new(nc, AssignDiagConfig { tal, reg_max: rm, ..Default::default() });
    acc.add_batch(&box_raw, &cls_raw, None, &anchors, &raw_targets).unwrap();
    let rep = acc.compute();
    assert_eq!(rep.dfl_margin, 4);
    assert!(!rep.has_iou_head);
    assert_eq!(rep.overall.total_positives as usize, asg.num_fg());
    assert!((rep.overall.target_score_sum - asg.target_score_sum()).abs() < 1e-6);
    // Size buckets & inside-anchor reflect the original 2x2 box (not expanded 10x10).
    assert_eq!(rep.size_buckets[0].assign.gt_count, 1, "2x2 ball stays in tiny bucket");
    assert_eq!(rep.per_class[1].assign.gt_without_inside_anchor, 1);
    assert!(rep.per_class[1].assign.dfl_ceiling_iou.min > 0.999);
    assert_eq!(rep.overall.pos_p_iou.count, 0);

    // 4. Mixed finite/non-finite batch matches `assign_batch`'s batch-level skip without counting starvation.
    let mut bad_box_v = box_raw.to_vec::<f32>().unwrap();
    bad_box_v[0] = f32::NAN; // corrupt image 0 only; image 1 is finite
    let bad_box = Tensor::from_vec(bad_box_v, [b, 4 * rm, a]).unwrap();
    let bad_asg = assign_batch(
        &bad_box,
        &cls_raw,
        &anchors,
        &exp_targets,
        &LossConfig { reg_max: rm, tal, ..LossConfig::default() },
    )
    .unwrap();
    assert_eq!(bad_asg.num_fg(), 0);
    let mut acc_bad =
        AssignDiagAccumulator::new(nc, AssignDiagConfig { tal, reg_max: rm, ..Default::default() });
    acc_bad.add_batch(&bad_box, &cls_raw, None, &anchors, &raw_targets).unwrap();
    let rep_bad = acc_bad.compute();
    assert_eq!(rep_bad.nonfinite_batches, 1);
    assert_eq!(rep_bad.gt_skipped_nonfinite, 2);
    assert_eq!(rep_bad.overall.total_positives, 0);
    assert_eq!(rep_bad.overall.gt_starved, 0, "nonfinite batch must not be miscounted as TAL starvation");

    // 5. `topk2 == Some(0)` discards all picks without conflict; must not report conflict stealing.
    let tal_k0 = TalConfig { topk2: Some(0), ..tal };
    let mut acc_k0 =
        AssignDiagAccumulator::new(nc, AssignDiagConfig { tal: tal_k0, reg_max: rm, ..Default::default() });
    acc_k0.add_batch(&box_raw, &cls_raw, None, &anchors, &raw_targets).unwrap();
    let rep_k0 = acc_k0.compute();
    assert_eq!(rep_k0.overall.gt_conflict_stolen, 0);
}
