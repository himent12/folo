use super::*;
use crate::decode::{Anchors, make_anchors};
use crate::loss::{ImageTargets, LossConfig, assign_batch};
use folo_core::{Tensor, rng::Rng};

fn run_diag(
    nc: usize,
    tal: TalConfig,
    rm: usize,
    tensors: (&Tensor, &Tensor, Option<&Tensor>),
    anchors: &Anchors,
    targets: &[ImageTargets],
) -> AssignDiagReport {
    let mut acc = AssignDiagAccumulator::new(nc, AssignDiagConfig { tal, reg_max: rm, ..Default::default() });
    acc.add_batch(tensors.0, tensors.1, tensors.2, anchors, targets).unwrap();
    acc.compute()
}

#[test]
fn assignment_diagnostics_validate_exponents_before_nwd() {
    let mut cfg = AssignDiagConfig::default();
    (cfg.tal.alpha, cfg.tal.nwd_weight) = (-1.0, 2.0);
    assert_eq!(cfg.validate().unwrap_err(), "tal.alpha must be finite and >= 0, got -1");
}

#[test]
fn bit_exact_positive_count_and_tss_parity_with_assign_batch() {
    let anchors = make_anchors(96, 320, &[8, 16, 32], 0.5);
    let (b, nc, rm, a, mut rng) = (3usize, 2usize, 16usize, anchors.len(), Rng::seed(1131));
    let (box_raw, cls_raw, iou_raw) = (
        Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng),
        Tensor::rand_uniform([b, nc, a], -5.0, 2.0, &mut rng),
        Tensor::rand_uniform([b, 1, a], -3.0, 3.0, &mut rng),
    );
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
    for (label, tal) in [
        ("default", TalConfig::default()),
        ("omni_nwd", TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::default() }),
        ("o2o_nwd", TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::o2o() }),
        ("stal_16", TalConfig { eps_free: true, nwd_weight: 0.5, stal_min_px: 16.0, ..TalConfig::default() }),
    ] {
        let asg = assign_batch(
            &box_raw,
            &cls_raw,
            &anchors,
            &targets,
            &LossConfig { reg_max: rm, tal, ..Default::default() },
        )
        .unwrap();
        let rep = run_diag(nc, tal, rm, (&box_raw, &cls_raw, Some(&iou_raw)), &anchors, &targets);
        assert_eq!(rep.overall.total_positives as usize, asg.num_fg(), "{label}: total positives");
        assert!((rep.overall.target_score_sum - asg.target_score_sum()).abs() < 1e-6, "{label}: tss");
        assert_eq!(
            rep.overall.positives_by_stride.values().sum::<u64>(),
            rep.overall.total_positives,
            "{label}"
        );
    }
}

#[test]
fn dfl_ceiling_conflict_stealing_stal_rescue_and_iou_suppression() {
    // 1. DFL geometry ceiling on a 3x3.6 ball sitting halfway between stride-8 anchors.
    let ball = Xyxy::new(6.5, 6.2, 9.5, 9.8);
    let ceil_m0 = dfl_ceiling_iou(&ball, [0.5, 0.5], 8.0, 16, 0);
    assert!(
        (ceil_m0 - 10.8 / 31.9).abs() < 1e-3
            && dfl_ceiling_iou(&ball, [0.5, 0.5], 8.0, 16, 4) > 0.999
            && dfl_ceiling_iou(&ball, [1.5, 1.5], 4.0, 16, 0) > ceil_m0 * 2.0
    );

    // 2. Conflict stealing & STAL rescue + pre-NMS `p_cls` vs `iou_head` suppression.
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let (a, rm) = (anchors.len(), 16usize);
    let targets = vec![ImageTargets {
        boxes: vec![Xyxy::new(0.0, 0.0, 24.0, 24.0), ball],
        labels: vec![0, 1],
        weights: None,
    }];
    let mut box_v = vec![-10.0f32; 4 * rm * a];
    for an in 0..a {
        let ([px, py], s) = (anchors.points[an], anchors.strides[an]);
        for (side, d) in [px, py, 24.0 / s - px, 24.0 / s - py].into_iter().enumerate() {
            let bin = d.clamp(0.0, (rm - 1) as f32).round() as usize;
            box_v[(side * rm + bin) * a + an] = 10.0;
        }
    }
    let mut cls_v = vec![-5.0f32; 2 * a];
    cls_v[a] = 0.5;
    let (box_t, cls_t, iou_t) = (
        Tensor::from_vec(box_v, [1, 4 * rm, a]).unwrap(),
        Tensor::from_vec(cls_v, [1, 2, a]).unwrap(),
        Tensor::from_vec(vec![-4.0f32; a], [1, 1, a]).unwrap(),
    );

    let base_tal = TalConfig { eps_free: true, nwd_weight: 0.5, min_box_size: 16.0, ..TalConfig::default() };
    let r_no_stal = run_diag(2, base_tal, rm, (&box_t, &cls_t, Some(&iou_t)), &anchors, &targets);
    let bd = &r_no_stal.per_class[1].assign;
    assert_eq!(
        (
            bd.gt_without_inside_anchor,
            bd.gt_conflict_stolen,
            bd.gt_starved,
            bd.total_positives,
            bd.gt_local_cls_above_conf,
            bd.gt_local_fused_above_conf
        ),
        (1, 1, 1, 0, 1, 0)
    );
    assert!(bd.gt_local_max_p_cls.max > 0.60 && bd.gt_local_max_fused.max < 0.15);

    let stal_tal = TalConfig { stal_min_px: 16.0, ..base_tal };
    let r_stal = run_diag(2, stal_tal, rm, (&box_t, &cls_t, Some(&iou_t)), &anchors, &targets);
    let bs = &r_stal.per_class[1].assign;
    assert!(bs.gt_stal_rescued == 1 && bs.gt_starved == 0 && bs.total_positives >= 2);

    // Merge invariance check.
    let mk = || {
        let mut acc = AssignDiagAccumulator::new(2, AssignDiagConfig { tal: stal_tal, ..Default::default() });
        acc.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
        acc
    };
    let (mut m1, mut dbl) = (mk(), mk());
    m1.merge(mk());
    dbl.add_batch(&box_t, &cls_t, Some(&iou_t), &anchors, &targets).unwrap();
    assert_eq!(m1.compute(), dbl.compute());
}

#[test]
fn dfl_margin_batch_parity_nonfinite_contract_and_edge_guards() {
    let micro = Xyxy::new(3.875, 3.875, 4.125, 4.125);
    let mixed = Xyxy::new(4.75, 3.875, 5.75, 4.125);
    assert!(
        (dfl_ceiling_iou(&micro, [0.5, 0.5], 8.0, 16, 1) - 1.0).abs() < 1e-5
            && (dfl_ceiling_iou(&mixed, [0.5, 0.5], 8.0, 16, 1) - 1.0).abs() < 1e-5
            && dfl_ceiling_iou(&micro, [f32::INFINITY, 0.5], 8.0, 16, 0) == 0.0
    );
    for tal in [
        TalConfig { nwd_weight: 1.5, ..Default::default() },
        TalConfig { stal_min_px: -1.0, ..Default::default() },
    ] {
        assert!(AssignDiagConfig { tal, ..Default::default() }.validate().is_err());
    }

    let mut anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    anchors.dfl_margin = 4;
    let (b, nc, rm, a, mut rng) = (2usize, 2usize, 16usize, anchors.len(), Rng::seed(2026));
    let (box_raw, cls_raw) = (
        Tensor::rand_uniform([b, 4 * rm, a], -1.5, 1.5, &mut rng),
        Tensor::rand_uniform([b, nc, a], -4.0, 1.0, &mut rng),
    );
    let raw_targets = vec![
        ImageTargets { boxes: vec![Xyxy::new(5.0, 5.0, 7.0, 7.0)], labels: vec![1], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(20.0, 20.0, 40.0, 40.0)], labels: vec![0], weights: None },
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
    let lcfg = LossConfig { reg_max: rm, tal, ..Default::default() };
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &exp_targets, &lcfg).unwrap();
    let rep = run_diag(nc, tal, rm, (&box_raw, &cls_raw, None), &anchors, &raw_targets);
    assert_eq!(
        (
            rep.dfl_margin,
            rep.has_iou_head,
            rep.overall.total_positives as usize,
            rep.size_buckets[0].assign.gt_count,
            rep.per_class[1].assign.gt_without_inside_anchor,
            rep.overall.pos_p_iou.count
        ),
        (4, false, asg.num_fg(), 1, 1, 0)
    );
    assert!(
        (rep.overall.target_score_sum - asg.target_score_sum()).abs() < 1e-6
            && rep.per_class[1].assign.dfl_ceiling_iou.min > 0.999
    );

    let mut bad_box_v = box_raw.to_vec::<f32>().unwrap();
    bad_box_v[0] = f32::NAN;
    let bad_box = Tensor::from_vec(bad_box_v, [b, 4 * rm, a]).unwrap();
    assert_eq!(assign_batch(&bad_box, &cls_raw, &anchors, &exp_targets, &lcfg).unwrap().num_fg(), 0);
    let rep_bad = run_diag(nc, tal, rm, (&bad_box, &cls_raw, None), &anchors, &raw_targets);
    assert_eq!(
        (
            rep_bad.nonfinite_batches,
            rep_bad.gt_skipped_nonfinite,
            rep_bad.overall.total_positives,
            rep_bad.overall.gt_starved
        ),
        (1, 2, 0, 0)
    );
    let rep_k0 = run_diag(
        nc,
        TalConfig { topk2: Some(0), ..tal },
        rm,
        (&box_raw, &cls_raw, None),
        &anchors,
        &raw_targets,
    );
    assert_eq!(rep_k0.overall.gt_conflict_stolen, 0);
}
