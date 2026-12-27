//! CPU tests for opt-in soft-weighted pseudo-label training (`loss.pseudo_weight_gamma`):
//! `assign_weighted`, `assign_batch`, `detection_loss`, `dual_loss`, `iou_quality_loss`, `go_lsd_loss`,
//! finite-difference gradient checks, and end-to-end `Trainer` determinism & resume.

use std::sync::Arc;

use folo_api::{LogLevel, RunEvent};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{BBox, FileDataset, ImageEntry, ImageFormat, Split, open};
use folo_test_support::TestDir;
use folo_vision::assign::{TalConfig, assign, assign_weighted, pseudo_gt_weight};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    BoxLossKind, ClsLossKind, ImageTargets, LossConfig, assign_batch, detection_loss, dual_loss,
    go_lsd_loss_for_assignment, loss_with_assignment, targets_from_normalized_with_weights,
};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model, iou_quality_loss};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

use crate::common::{EventLog, assert_ckpts_eq, f32s, run_and_assert_resume_bit_exact, train_opts};
use crate::{micro_config, run_dir};

#[test]
fn pseudo_gt_weight_and_validation_contracts() {
    assert_eq!(pseudo_gt_weight(0.5, 0.0), 1.0);
    assert_eq!(pseudo_gt_weight(1.0, 2.5), 1.0);
    assert_eq!(pseudo_gt_weight(1.5, 2.0), 1.0);
    assert_eq!(pseudo_gt_weight(0.0, 1.0), 0.0);
    assert_eq!(pseudo_gt_weight(-0.3, 1.0), 0.0);
    assert_eq!(pseudo_gt_weight(0.5, 1.0), 0.5);
    assert_eq!(pseudo_gt_weight(0.5, 2.0), 0.25);
    assert!((pseudo_gt_weight(0.25, 0.5) - 0.5).abs() < 1e-6);

    for bad in [-0.01, 10.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = LossConfig { pseudo_weight_gamma: bad, ..LossConfig::default() };
        assert!(cfg.validate_params().is_err(), "expected error for gamma={bad}");
    }
    for ok in [0.0, 0.5, 1.0, 2.0, 10.0] {
        LossConfig { pseudo_weight_gamma: ok, ..LossConfig::default() }.validate_params().unwrap();
    }

    // targets_from_normalized_with_weights groups aligned weights and rejects mismatches / non-finite weights.
    let rows = [[0.0, 1.0, 0.5, 0.5, 0.2, 0.2], [1.0, 0.0, 0.25, 0.75, 0.1, 0.2]];
    let plain = targets_from_normalized_with_weights(&rows, None, 2, 64, 64).unwrap();
    assert!(plain[0].weights.is_none() && plain[1].weights.is_none());
    let weighted = targets_from_normalized_with_weights(&rows, Some(&[0.4, 1.0]), 2, 64, 64).unwrap();
    assert_eq!(weighted[0].weights, Some(vec![0.4]));
    assert_eq!(weighted[1].weights, Some(vec![1.0]));
    assert!(targets_from_normalized_with_weights(&rows, Some(&[0.4]), 2, 64, 64).is_err());
    assert!(targets_from_normalized_with_weights(&rows, Some(&[f32::NAN, 1.0]), 2, 64, 64).is_err());
}

#[test]
fn soft_weighted_tal_and_loss_hand_checked_scaling_and_bit_identity() {
    let anchors = make_anchors(64, 64, &[8, 16], 0.5);
    let (b, nc, r, a) = (2usize, 3usize, 16usize, anchors.len());
    let mut rng = Rng::seed(2026);
    let bx_cpu = Tensor::rand_uniform([b, 4 * r, a], -1.5, 2.5, &mut rng);
    let cx_cpu = Tensor::rand_uniform([b, nc, a], -3.5, 1.5, &mut rng);

    let gt_plain = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 6.0, 26.0, 26.0), Xyxy::new(34.0, 34.0, 58.0, 58.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(12.0, 14.0, 48.0, 50.0)], labels: vec![1], weights: None },
    ];
    let gt_ones = vec![
        ImageTargets { weights: Some(vec![1.0, 1.0]), ..gt_plain[0].clone() },
        ImageTargets { weights: Some(vec![1.0]), ..gt_plain[1].clone() },
    ];
    let gt_mixed = vec![
        ImageTargets { weights: Some(vec![1.0, 0.5]), ..gt_plain[0].clone() },
        ImageTargets { weights: Some(vec![0.5]), ..gt_plain[1].clone() },
    ];

    // 1. Direct `assign_weighted`: w=1.0 and gamma=0.0 match `assign` bit-for-bit; mixed [1.0, 0.5] scales
    //    only GT 1's positives by 0.5^gamma while keeping fg_mask/target_gt/labels/bboxes identical.
    let pts = anchors.points_px();
    let pd_scores = vec![0.6f32; a * nc];
    let pd_boxes: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 10.0, py - 10.0, px + 10.0, py + 10.0)).collect();
    let tal = TalConfig::default();
    let a_base = assign(&pd_scores, nc, &pd_boxes, &pts, &gt_plain[0].boxes, &gt_plain[0].labels, &tal);
    let a_ones = assign_weighted(
        &pd_scores,
        nc,
        &pd_boxes,
        &pts,
        &gt_plain[0].boxes,
        &gt_plain[0].labels,
        Some(&[1.0, 1.0]),
        2.0,
        &tal,
    );
    let a_g0 = assign_weighted(
        &pd_scores,
        nc,
        &pd_boxes,
        &pts,
        &gt_plain[0].boxes,
        &gt_plain[0].labels,
        Some(&[0.2, 0.7]),
        0.0,
        &tal,
    );
    assert_eq!(a_ones, a_base);
    assert_eq!(a_g0, a_base);

    let a_mix = assign_weighted(
        &pd_scores,
        nc,
        &pd_boxes,
        &pts,
        &gt_plain[0].boxes,
        &gt_plain[0].labels,
        Some(&[1.0, 0.5]),
        2.0,
        &tal,
    );
    assert_eq!(a_mix.fg_mask, a_base.fg_mask);
    assert_eq!(a_mix.target_gt, a_base.target_gt);
    assert_eq!(a_mix.target_labels, a_base.target_labels);
    assert_eq!(a_mix.target_bboxes, a_base.target_bboxes);
    let (mut saw_gt0, mut saw_gt1) = (false, false);
    for idx in 0..a {
        if a_base.fg_mask[idx] {
            if a_base.target_gt[idx] == 0 {
                saw_gt0 = true;
                assert_eq!(a_mix.target_scores[idx].to_bits(), a_base.target_scores[idx].to_bits());
            } else {
                saw_gt1 = true;
                assert!((a_mix.target_scores[idx] - 0.25 * a_base.target_scores[idx]).abs() < 1e-7);
            }
        }
    }
    assert!(saw_gt0 && saw_gt1);

    // 2. `detection_loss`: w=1.0 and gamma=0.0 are bit-identical to unweighted (loss + gradients).
    let run_loss = |tgts: &[ImageTargets], cfg: &LossConfig| {
        let (bl, cl) = (bx_cpu.detach().requires_grad_(), cx_cpu.detach().requires_grad_());
        let out = detection_loss(&bl, &cl, &anchors, tgts, cfg).unwrap();
        let g = out.total.backward().unwrap();
        (out, f32s(g.get(&bl).unwrap()), f32s(g.get(&cl).unwrap()))
    };
    let cfg_g0 = LossConfig::default();
    let cfg_g1 = LossConfig { pseudo_weight_gamma: 1.0, ..LossConfig::default() };
    let (l_plain, gb_plain, gc_plain) = run_loss(&gt_plain, &cfg_g0);
    let (l_ones, gb_ones, gc_ones) = run_loss(&gt_ones, &cfg_g1);
    let (l_ign, gb_ign, gc_ign) = run_loss(&gt_mixed, &cfg_g0);
    for (out, gb, gc, tag) in
        [(&l_ones, &gb_ones, &gc_ones, "w=1.0"), (&l_ign, &gb_ign, &gc_ign, "gamma=0.0")]
    {
        assert_eq!(out.total_value.to_bits(), l_plain.total_value.to_bits(), "{tag}: total");
        assert_eq!(out.items.box_.to_bits(), l_plain.items.box_.to_bits(), "{tag}: box");
        assert_eq!(out.items.cls.to_bits(), l_plain.items.cls.to_bits(), "{tag}: cls");
        assert_eq!(out.items.dfl.to_bits(), l_plain.items.dfl.to_bits(), "{tag}: dfl");
        assert_eq!(gb, &gb_plain, "{tag}: dbox");
        assert_eq!(gc, &gc_plain, "{tag}: dcls");
    }

    // 3. Hand-checked exact 0.5x / 0.25x positive scaling when tss <= 1.0 (floored at 1.0):
    //    Single positive anchor (`topk=1`) on a single-GT image -> unweighted t <= 1.0 -> tss_floor = 1.0,
    //    so box & dfl items and dbox gradients scale by EXACTLY w^gamma!
    let a1 = make_anchors(32, 32, &[8], 0.5);
    let n1 = a1.len();
    let mut rng1 = Rng::seed(77);
    let bx1 = Tensor::rand_uniform([1, 4 * r, n1], -1.0, 2.0, &mut rng1);
    let cx1 = Tensor::rand_uniform([1, 2, n1], -2.0, 1.0, &mut rng1);
    let gt1_base =
        [ImageTargets { boxes: vec![Xyxy::new(4.0, 4.0, 24.0, 24.0)], labels: vec![0], weights: None }];
    let gt1_half = [ImageTargets { weights: Some(vec![0.5]), ..gt1_base[0].clone() }];
    let cfg_k1 = LossConfig { tal: TalConfig { topk: 1, ..TalConfig::default() }, ..LossConfig::default() };
    let run1 = |tgts: &[ImageTargets], gamma: f32| {
        let c = LossConfig { pseudo_weight_gamma: gamma, ..cfg_k1 };
        let (bl, cl) = (bx1.detach().requires_grad_(), cx1.detach().requires_grad_());
        let out = detection_loss(&bl, &cl, &a1, tgts, &c).unwrap();
        let g = out.total.backward().unwrap();
        (out, f32s(g.get(&bl).unwrap()))
    };
    let (u1, gu1) = run1(&gt1_base, 0.0);
    assert!(u1.num_fg == 1 && u1.target_score_sum > 0.0 && u1.target_score_sum <= 1.0);
    for (gamma, factor) in [(1.0f32, 0.5f32), (2.0, 0.25)] {
        let (w1, gw1) = run1(&gt1_half, gamma);
        assert_eq!(w1.num_fg, 1);
        assert!((w1.target_score_sum - factor * u1.target_score_sum).abs() < 1e-6);
        assert!((w1.items.box_ - factor * u1.items.box_).abs() < 1e-5 * u1.items.box_.max(1.0));
        assert!((w1.items.dfl - factor * u1.items.dfl).abs() < 1e-5 * u1.items.dfl.max(1.0));
        for (g, u) in gw1.iter().zip(&gu1) {
            assert!((g - factor * u).abs() <= 1e-5 + 1e-5 * u.abs());
        }
    }

    // 4. `dual_loss` (`o2m` + `o2o`), `iou_quality_loss`, and `go_lsd_loss_for_assignment` inherit soft weights.
    let o2m_cfg = LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::default() };
    let o2o_cfg = o2m_cfg.o2o_branch(true);
    assert_eq!(o2o_cfg.pseudo_weight_gamma, 1.5);
    let asg_o2o_plain = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_plain, &LossConfig::o2o()).unwrap();
    let asg_o2o_w = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap();
    assert_eq!(asg_o2o_w.anchor, asg_o2o_plain.anchor);
    assert!(asg_o2o_w.target_score_sum() < asg_o2o_plain.target_score_sum());
    let l_m = detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2m_cfg).unwrap();
    let l_o = detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap();
    let d_out = dual_loss(&l_m, &l_o, 0.6).unwrap();
    assert!(d_out.is_finite());

    let v2 = FoloV2Model::with_rng(
        FoloV2Config::new("n", nc).unwrap().with_iou_head(true).with_fdr_loops(1),
        &mut Rng::seed(909),
    )
    .unwrap();
    let out_v2 = v2.forward(&Tensor::rand_uniform([b, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(910))).unwrap();
    let asg_v2_plain =
        assign_batch(&out_v2.box_raw, &out_v2.cls_raw, &out_v2.anchors, &gt_plain, &cfg_g0).unwrap();
    let asg_v2_w =
        assign_batch(&out_v2.box_raw, &out_v2.cls_raw, &out_v2.anchors, &gt_mixed, &o2m_cfg).unwrap();
    assert!(asg_v2_w.target_score_sum() < asg_v2_plain.target_score_sum());
    let liou_w = iou_quality_loss(
        out_v2.iou_raw.as_ref().unwrap(),
        &out_v2.box_raw,
        &out_v2.anchors,
        &asg_v2_w,
        out_v2.reg_max,
        1.0,
    )
    .unwrap();
    let lgolsd_w = go_lsd_loss_for_assignment(
        &out_v2.aux_box_raw[0],
        &out_v2.box_raw,
        &asg_v2_w,
        out_v2.reg_max,
        2.0,
        0.5,
    )
    .unwrap();
    assert!(liou_w.item::<f32>().unwrap().is_finite() && lgolsd_w.item::<f32>().unwrap().is_finite());

    // 5. Validation errors on mismatched/non-finite ImageTargets weights.
    let bad_len = vec![ImageTargets { weights: Some(vec![0.5]), ..gt_plain[0].clone() }, gt_plain[1].clone()];
    let bad_nan =
        vec![ImageTargets { weights: Some(vec![f32::NAN, 0.5]), ..gt_plain[0].clone() }, gt_plain[1].clone()];
    assert!(assign_batch(&bx_cpu, &cx_cpu, &anchors, &bad_len, &cfg_g1).is_err());
    assert!(assign_batch(&bx_cpu, &cx_cpu, &anchors, &bad_nan, &cfg_g1).is_err());
}

#[test]
fn soft_weighted_detection_loss_finite_difference_grad_check() {
    let anchors = make_anchors(32, 32, &[8, 16], 0.5);
    let (b, nc, r, a) = (2usize, 3usize, 4usize, anchors.len());
    let mut rng = Rng::seed(31415);
    let bx = Tensor::rand_uniform([b, 4 * r, a], -1.5, 1.5, &mut rng);
    let cx = Tensor::rand_uniform([b, nc, a], -2.0, 2.0, &mut rng);
    let tgts = [
        ImageTargets {
            boxes: vec![Xyxy::new(3.0, 4.0, 22.0, 27.0), Xyxy::new(14.0, 10.0, 30.0, 18.0)],
            labels: vec![0, 2],
            weights: Some(vec![1.0, 0.35]),
        },
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 2.0, 26.0, 20.0)],
            labels: vec![1],
            weights: Some(vec![0.6]),
        },
    ];
    for (tag, cfg) in [
        ("bce_ciou", LossConfig { reg_max: r, pseudo_weight_gamma: 1.5, ..LossConfig::default() }),
        (
            "vfl_rpiou",
            LossConfig {
                reg_max: r,
                cls_loss: ClsLossKind::Vfl,
                box_loss: BoxLossKind::Rpiou,
                pseudo_weight_gamma: 1.0,
                ..LossConfig::default()
            },
        ),
        (
            "qfl_ciou",
            LossConfig {
                reg_max: r,
                cls_loss: ClsLossKind::Qfl,
                pseudo_weight_gamma: 2.0,
                ..LossConfig::default()
            },
        ),
    ] {
        let asg = assign_batch(&bx, &cx, &anchors, &tgts, &cfg).unwrap();
        assert!(asg.num_fg() > 0, "{tag}");
        grad_check_with(
            |v| Ok(loss_with_assignment(&v[0], &v[1], &anchors, &asg, &cfg)?.total),
            &[bx.clone(), cx.clone()],
            &GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() },
        )
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
    }
}

fn soft_logs(log: &EventLog) -> Vec<(LogLevel, String)> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|event| match event {
            RunEvent::Log(line) if line.message.contains("pseudo_weight_gamma") => {
                Some((line.level, line.message.clone()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn startup_warns_for_missing_or_unit_training_scores_even_if_validation_has_scores() {
    let classes = vec!["circle".to_string()];
    let dataset = |split, weights| {
        let entry = ImageEntry {
            image: "never-decoded.png".into(),
            label: None,
            size: Some((64, 64)),
            boxes: vec![BBox::new(0, 0.5, 0.5, 0.2, 0.2)],
            weights,
        };
        Arc::new(FileDataset::new(split, classes.clone(), vec![entry]))
    };
    for weights in [None, Some(vec![1.0])] {
        let data = TrainData {
            train: dataset(Split::Train, weights),
            val: dataset(Split::Val, Some(vec![0.5])),
            classes: classes.clone(),
        };
        let mut cfg = micro_config(1);
        cfg.loss.pseudo_weight_gamma = 2.0;
        let (opts, log) = train_opts(None);
        opts.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        Trainer::new(cfg, data, opts).unwrap().run().unwrap();
        let logs = soft_logs(&log);
        assert!(
            logs.iter().any(|(level, msg)| *level == LogLevel::Warn && msg.contains("get()")),
            "{logs:?}"
        );
    }
}

#[test]
fn trainer_soft_weights_end_to_end_determinism_fast_path_and_resume() {
    let ds_dir = TestDir::new("soft-train-ds");
    write_yolo(
        &SyntheticConfig {
            images: 8,
            val_fraction: 0.25,
            imgsz: 64,
            seed: 91,
            classes: vec!["circle".into(), "square".into()],
            ..Default::default()
        },
        ds_dir.path(),
        ImageFormat::Png,
    )
    .unwrap();

    // Open plain first so we can capture the exact unweighted training checkpoint at gamma=0.0.
    let plain_loaded = open(ds_dir.path()).unwrap();
    let plain_td = TrainData {
        train: Arc::new(plain_loaded.train.clone()),
        val: Arc::new(plain_loaded.val.clone()),
        classes: plain_loaded.classes.clone(),
    };

    // Write soft_scores.jsonl: half real (1.0), half pseudo (0.35).
    let mut lines = String::new();
    let (mut soft, mut total) = (0, 0);
    for (idx, entry) in plain_loaded.train.entries().iter().enumerate() {
        let name = entry.image.file_name().unwrap().to_str().unwrap();
        let is_pseudo = idx % 2 == 1;
        total += entry.boxes.len();
        if is_pseudo {
            soft += entry.boxes.len();
        }
        let score = if is_pseudo { 0.35f32 } else { 1.0f32 };
        let scores: Vec<f32> = vec![score; entry.boxes.len()];
        lines.push_str(&format!(
            "{{\"file\":\"{name}\",\"is_pseudo\":{is_pseudo},\"scores\":{}}}\n",
            serde_json::to_string(&scores).unwrap()
        ));
    }
    std::fs::write(ds_dir.join("soft_scores.jsonl"), lines).unwrap();

    let soft_loaded = open(ds_dir.path()).unwrap();
    assert!(soft_loaded.train.entries().iter().any(|e| e.weights.is_some()));
    let soft_td = TrainData {
        train: Arc::new(soft_loaded.train.clone()),
        val: Arc::new(soft_loaded.val.clone()),
        classes: soft_loaded.classes.clone(),
    };

    // 1. gamma = 0.0 on soft-scored dataset is BIT-IDENTICAL to unweighted dataset!
    let cfg_g0 = TrainConfig { batch: 2, nbs: 4, ..micro_config(1) };
    let d_plain = run_dir("soft-g0-plain");
    let d_soft0 = run_dir("soft-g0-scored");
    let mut t_plain = Trainer::new(
        cfg_g0.clone(),
        plain_td,
        TrainOptions { run_dir: Some(d_plain.to_path_buf()), ..Default::default() },
    )
    .unwrap();
    let s_plain = t_plain.run().unwrap();
    let (opts, log) = train_opts(Some(d_soft0.path()));
    let mut t_soft0 = Trainer::new(cfg_g0.clone(), soft_td.clone(), opts).unwrap();
    let s_soft0 = t_soft0.run().unwrap();
    assert!(soft_logs(&log).is_empty());
    assert_eq!(s_plain.epochs[0].train_loss.total.to_bits(), s_soft0.epochs[0].train_loss.total.to_bits());
    assert_ckpts_eq(
        &d_plain.join("weights/last.folo"),
        &d_soft0.join("weights/last.folo"),
        "gamma=0 fast path",
    );

    // 2. gamma = 1.5 changes loss/weights vs gamma = 0.0 AND is bit-exact across 2-epoch resume
    //    for both `folo-n` (`o2o` dual head) and `folo2-n`!
    let mut cfg_v1 = TrainConfig { batch: 2, nbs: 4, head: HeadMode::O2o, ..micro_config(2) };
    cfg_v1.loss.pseudo_weight_gamma = 1.5;
    let d_v1_a = run_dir("soft-v1-a");
    let d_v1_b = run_dir("soft-v1-b");
    let (log_a, log_resumed) = run_and_assert_resume_bit_exact(
        cfg_v1.clone(),
        &soft_td,
        d_v1_a.path(),
        d_v1_b.path(),
        "soft-v1-o2o",
    );
    for log in [&log_a, &log_resumed] {
        let logs = soft_logs(log);
        assert_eq!(logs.len(), 1, "{logs:?}");
        assert_eq!(logs[0].0, LogLevel::Info);
        assert!(logs[0].1.contains(&format!("{soft}/{total} training boxes")), "{logs:?}");
    }
    // Verify epoch 0 loss with gamma=1.5 differs from gamma=0.0 on the exact same dataset/seed.
    let mut cfg_v1_g0 = cfg_v1;
    cfg_v1_g0.loss.pseudo_weight_gamma = 0.0;
    cfg_v1_g0.epochs = 1;
    let s_v1_g0 = Trainer::new(cfg_v1_g0, soft_td.clone(), TrainOptions::default()).unwrap().run().unwrap();
    let ep0_weighted = log_a
        .lock()
        .unwrap()
        .iter()
        .find_map(|ev| match ev {
            RunEvent::Epoch(ep) if ep.epoch == 1 => Some(ep.train_loss.total),
            _ => None,
        })
        .unwrap();
    assert_ne!(ep0_weighted.to_bits(), s_v1_g0.epochs[0].train_loss.total.to_bits());

    let mut cfg_v2 = TrainConfig { arch: "folo2-n".into(), batch: 2, nbs: 4, ..micro_config(2) };
    cfg_v2.loss.pseudo_weight_gamma = 1.5;
    let d_v2_a = run_dir("soft-v2-a");
    let d_v2_b = run_dir("soft-v2-b");
    run_and_assert_resume_bit_exact(cfg_v2, &soft_td, d_v2_a.path(), d_v2_b.path(), "soft-v2");
}
