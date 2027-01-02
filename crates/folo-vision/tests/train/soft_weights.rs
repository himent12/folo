//! CPU tests for opt-in soft-weighted pseudo-label training (`loss.pseudo_weight_gamma`):
//! `assign_weighted`, `assign_batch`, `detection_loss`, `dual_loss`, `iou_quality_loss`, `go_lsd_loss`,
//! finite-difference gradient checks, and end-to-end `Trainer` determinism & resume.

use std::sync::Arc;

use folo_api::{LogLevel, RunEvent};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_data::{BBox, FileDataset, ImageEntry, Split};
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

use crate::common::{
    EventLog, assert_ckpts_eq, f32s, run_and_assert_resume_bit_exact, train_opts, write_soft_yolo_dataset,
};
use crate::{micro_config, run_dir};

#[test]
fn pseudo_gt_weight_and_validation_contracts() {
    for (w, g, want) in [
        (0.5, 0.0, 1.0),
        (1.0, 2.5, 1.0),
        (1.5, 2.0, 1.0),
        (0.0, 1.0, 0.0),
        (-0.3, 1.0, 0.0),
        (0.5, 1.0, 0.5),
        (0.5, 2.0, 0.25),
    ] {
        assert_eq!(pseudo_gt_weight(w, g), want);
    }
    assert!((pseudo_gt_weight(0.25, 0.5) - 0.5).abs() < 1e-6);
    for bad in [-0.01, 10.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(LossConfig { pseudo_weight_gamma: bad, ..LossConfig::default() }.validate_params().is_err());
    }
    for ok in [0.0, 0.5, 1.0, 2.0, 10.0] {
        LossConfig { pseudo_weight_gamma: ok, ..LossConfig::default() }.validate_params().unwrap();
    }

    let rows = [[0.0, 1.0, 0.5, 0.5, 0.2, 0.2], [1.0, 0.0, 0.25, 0.75, 0.1, 0.2]];
    let plain = targets_from_normalized_with_weights(&rows, None, 2, 64, 64).unwrap();
    assert!(plain[0].weights.is_none() && plain[1].weights.is_none());
    let weighted = targets_from_normalized_with_weights(&rows, Some(&[0.4, 1.0]), 2, 64, 64).unwrap();
    assert_eq!((&weighted[0].weights, &weighted[1].weights), (&Some(vec![0.4]), &Some(vec![1.0])));
    assert!(targets_from_normalized_with_weights(&rows, Some(&[0.4]), 2, 64, 64).is_err());
    assert!(targets_from_normalized_with_weights(&rows, Some(&[f32::NAN, 1.0]), 2, 64, 64).is_err());
}

#[test]
fn soft_weighted_tal_and_loss_hand_checked_scaling_and_bit_identity() {
    let anchors = make_anchors(64, 64, &[8, 16], 0.5);
    let ((b, nc, r, a), mut rng) = ((2usize, 3usize, 16usize, anchors.len()), Rng::seed(2026));
    let (bx_cpu, cx_cpu) = (
        Tensor::rand_uniform([b, 4 * r, a], -1.5, 2.5, &mut rng),
        Tensor::rand_uniform([b, nc, a], -3.5, 1.5, &mut rng),
    );

    let gt_plain = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6., 6., 26., 26.), Xyxy::new(34., 34., 58., 58.)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(12., 14., 48., 50.)], labels: vec![1], weights: None },
    ];
    let with_w = |w0: Vec<f32>, w1: Vec<f32>| {
        vec![
            ImageTargets { weights: Some(w0), ..gt_plain[0].clone() },
            ImageTargets { weights: Some(w1), ..gt_plain[1].clone() },
        ]
    };
    let (gt_ones, gt_mixed) = (with_w(vec![1.0, 1.0], vec![1.0]), with_w(vec![1.0, 0.5], vec![0.5]));

    // 1. Direct `assign_weighted`
    let (pts, pd_scores, tal) = (anchors.points_px(), vec![0.6f32; a * nc], TalConfig::default());
    let pd_boxes: Vec<Xyxy> =
        pts.iter().map(|&[px, py]| Xyxy::new(px - 10., py - 10., px + 10., py + 10.)).collect();
    let a_base = assign(&pd_scores, nc, &pd_boxes, &pts, &gt_plain[0].boxes, &gt_plain[0].labels, &tal);
    let run_aw = |w: &[f32], g| {
        assign_weighted(
            &pd_scores,
            nc,
            &pd_boxes,
            &pts,
            &gt_plain[0].boxes,
            &gt_plain[0].labels,
            Some(w),
            g,
            &tal,
        )
    };
    assert_eq!((run_aw(&[1.0, 1.0], 2.0), run_aw(&[0.2, 0.7], 0.0)), (a_base.clone(), a_base.clone()));
    let a_mix = run_aw(&[1.0, 0.5], 2.0);
    assert_eq!(
        (&a_mix.fg_mask, &a_mix.target_gt, &a_mix.target_labels, &a_mix.target_bboxes),
        (&a_base.fg_mask, &a_base.target_gt, &a_base.target_labels, &a_base.target_bboxes)
    );
    let (mut saw_gt0, mut saw_gt1) = (false, false);
    for idx in (0..a).filter(|&i| a_base.fg_mask[i]) {
        if a_base.target_gt[idx] == 0 {
            saw_gt0 = true;
            assert_eq!(a_mix.target_scores[idx].to_bits(), a_base.target_scores[idx].to_bits());
        } else {
            saw_gt1 = true;
            assert!((a_mix.target_scores[idx] - 0.25 * a_base.target_scores[idx]).abs() < 1e-7);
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
    let (cfg_g0, cfg_g1) =
        (LossConfig::default(), LossConfig { pseudo_weight_gamma: 1.0, ..LossConfig::default() });
    let (l_plain, gb_plain, gc_plain) = run_loss(&gt_plain, &cfg_g0);
    let ((l_ones, gb_ones, gc_ones), (l_ign, gb_ign, gc_ign)) =
        (run_loss(&gt_ones, &cfg_g1), run_loss(&gt_mixed, &cfg_g0));
    let bits4 = |o: &folo_vision::loss::LossOutput| {
        [o.total_value, o.items.box_, o.items.cls, o.items.dfl].map(f32::to_bits)
    };
    for (out, gb, gc, tag) in
        [(&l_ones, &gb_ones, &gc_ones, "w=1.0"), (&l_ign, &gb_ign, &gc_ign, "gamma=0.0")]
    {
        assert_eq!((bits4(out), gb, gc), (bits4(&l_plain), &gb_plain, &gc_plain), "{tag}");
    }

    // 3. Hand-checked exact 0.5x / 0.25x positive scaling when tss <= 1.0 (floored at 1.0)
    let (a1, mut rng1) = (make_anchors(32, 32, &[8], 0.5), Rng::seed(77));
    let (bx1, cx1) = (
        Tensor::rand_uniform([1, 4 * r, a1.len()], -1.0, 2.0, &mut rng1),
        Tensor::rand_uniform([1, 2, a1.len()], -2.0, 1.0, &mut rng1),
    );
    let gt1_base =
        [ImageTargets { boxes: vec![Xyxy::new(4., 4., 24., 24.)], labels: vec![0], weights: None }];
    let gt1_half = [ImageTargets { weights: Some(vec![0.5]), ..gt1_base[0].clone() }];
    let cfg_k1 = LossConfig { tal: TalConfig { topk: 1, ..TalConfig::default() }, ..LossConfig::default() };
    let run1 = |tgts: &[ImageTargets], gamma: f32| {
        let (bl, cl) = (bx1.detach().requires_grad_(), cx1.detach().requires_grad_());
        let out = detection_loss(&bl, &cl, &a1, tgts, &LossConfig { pseudo_weight_gamma: gamma, ..cfg_k1 })
            .unwrap();
        let g = out.total.backward().unwrap();
        (out, f32s(g.get(&bl).unwrap()))
    };
    let (u1, gu1) = run1(&gt1_base, 0.0);
    assert!(u1.num_fg == 1 && u1.target_score_sum > 0.0 && u1.target_score_sum <= 1.0);
    for (gamma, factor) in [(1.0f32, 0.5f32), (2.0, 0.25)] {
        let (w1, gw1) = run1(&gt1_half, gamma);
        assert!(
            w1.num_fg == 1
                && (w1.target_score_sum - factor * u1.target_score_sum).abs() < 1e-6
                && (w1.items.box_ - factor * u1.items.box_).abs() < 1e-5 * u1.items.box_.max(1.0)
                && (w1.items.dfl - factor * u1.items.dfl).abs() < 1e-5 * u1.items.dfl.max(1.0)
                && gw1.iter().zip(&gu1).all(|(g, u)| (g - factor * u).abs() <= 1e-5 + 1e-5 * u.abs())
        );
    }

    // 4. `dual_loss`, `iou_quality_loss`, and `go_lsd_loss_for_assignment` inherit soft weights.
    let o2m_cfg = LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::default() };
    let o2o_cfg = o2m_cfg.o2o_branch(true);
    assert_eq!(o2o_cfg.pseudo_weight_gamma, 1.5);
    let asg_o2o_plain = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_plain, &LossConfig::o2o()).unwrap();
    let asg_o2o_w = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap();
    assert!(
        asg_o2o_w.anchor == asg_o2o_plain.anchor
            && asg_o2o_w.target_score_sum() < asg_o2o_plain.target_score_sum()
    );
    let l_m = detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2m_cfg).unwrap();
    let l_o = detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap();
    assert!(dual_loss(&l_m, &l_o, 0.6).unwrap().is_finite());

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

    for bad_w in [vec![0.5], vec![f32::NAN, 0.5]] {
        let bad = vec![ImageTargets { weights: Some(bad_w), ..gt_plain[0].clone() }, gt_plain[1].clone()];
        assert!(assign_batch(&bx_cpu, &cx_cpu, &anchors, &bad, &cfg_g1).is_err());
    }
}

#[test]
fn soft_weighted_detection_loss_finite_difference_grad_check() {
    let (anchors, mut rng) = (make_anchors(32, 32, &[8, 16], 0.5), Rng::seed(31415));
    let (b, nc, r, a) = (2usize, 3usize, 4usize, anchors.len());
    let (bx, cx) = (
        Tensor::rand_uniform([b, 4 * r, a], -1.5, 1.5, &mut rng),
        Tensor::rand_uniform([b, nc, a], -2.0, 2.0, &mut rng),
    );
    let tgts = [
        ImageTargets {
            boxes: vec![Xyxy::new(3., 4., 22., 27.), Xyxy::new(14., 10., 30., 18.)],
            labels: vec![0, 2],
            weights: Some(vec![1.0, 0.35]),
        },
        ImageTargets { boxes: vec![Xyxy::new(6., 2., 26., 20.)], labels: vec![1], weights: Some(vec![0.6]) },
    ];
    let gc = GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() };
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
            &gc,
        )
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
    }
}

fn log_lines(log: &EventLog, needle: &str) -> Vec<(LogLevel, String)> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|ev| match ev {
            RunEvent::Log(l) if l.message.contains(needle) => Some((l.level, l.message.clone())),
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
        let logs = log_lines(&log, "pseudo_weight_gamma");
        assert!(
            logs.iter().any(|(level, msg)| *level == LogLevel::Warn && msg.contains("get()")),
            "{logs:?}"
        );
    }
}

#[test]
fn trainer_soft_weights_end_to_end_determinism_fast_path_and_resume() {
    let ds_dir = TestDir::new("soft-train-ds");
    let (plain_td, soft_td, soft, total) = write_soft_yolo_dataset(ds_dir.path(), 8, 0.25, 91, 0.35);

    let cfg_g0 = TrainConfig { batch: 2, nbs: 4, ..micro_config(1) };
    let (d_plain, d_soft0) = (run_dir("soft-g0-plain"), run_dir("soft-g0-scored"));
    let s_plain = Trainer::new(
        cfg_g0.clone(),
        plain_td,
        TrainOptions { run_dir: Some(d_plain.to_path_buf()), ..Default::default() },
    )
    .unwrap()
    .run()
    .unwrap();
    let (opts, log) = train_opts(Some(d_soft0.path()));
    let s_soft0 = Trainer::new(cfg_g0, soft_td.clone(), opts).unwrap().run().unwrap();
    assert!(log_lines(&log, "pseudo_weight_gamma").is_empty());
    assert_eq!(s_plain.epochs[0].train_loss.total.to_bits(), s_soft0.epochs[0].train_loss.total.to_bits());
    assert_ckpts_eq(
        &d_plain.join("weights/last.folo"),
        &d_soft0.join("weights/last.folo"),
        "gamma=0 fast path",
    );

    let mut cfg_v1 = TrainConfig { batch: 2, nbs: 4, head: HeadMode::O2o, ..micro_config(2) };
    cfg_v1.loss.pseudo_weight_gamma = 1.5;
    let (d_v1_a, d_v1_b) = (run_dir("soft-v1-a"), run_dir("soft-v1-b"));
    let (log_a, log_resumed) = run_and_assert_resume_bit_exact(
        cfg_v1.clone(),
        &soft_td,
        d_v1_a.path(),
        d_v1_b.path(),
        "soft-v1-o2o",
    );
    assert_logged_count(&[&log_a, &log_resumed], "pseudo_weight_gamma", soft, total, true);
    let mut cfg_v1_g0 = cfg_v1;
    (cfg_v1_g0.loss.pseudo_weight_gamma, cfg_v1_g0.epochs) = (0.0, 1);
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
    let (d_v2_a, d_v2_b) = (run_dir("soft-v2-a"), run_dir("soft-v2-b"));
    run_and_assert_resume_bit_exact(cfg_v2, &soft_td, d_v2_a.path(), d_v2_b.path(), "soft-v2");
}

#[track_caller]
fn assert_logged_count(logs: &[&EventLog], needle: &str, soft: usize, total: usize, exact_info: bool) {
    let want = format!("{soft}/{total} training boxes");
    for log in logs {
        let msgs = log_lines(log, needle);
        if exact_info {
            assert!(msgs.len() == 1 && msgs[0].0 == LogLevel::Info && msgs[0].1.contains(&want), "{msgs:?}");
        } else {
            assert!(msgs.iter().any(|(_, m)| m.contains(&want)), "missing count log: {msgs:?}");
        }
    }
}

#[test]
fn pseudo_ignore_below_contracts_gradients_and_trainer_resume() {
    use folo_vision::assign::is_pseudo_ignore;

    assert!(!is_pseudo_ignore(0.0, 0.0) && !is_pseudo_ignore(0.2, 0.0));
    assert!(is_pseudo_ignore(0.0, 0.3) && is_pseudo_ignore(0.29, 0.3));
    assert!(!is_pseudo_ignore(0.3, 0.3) && !is_pseudo_ignore(1.0, 0.3));
    for bad in [-0.01, 1.0, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = LossConfig { pseudo_ignore_below: bad, ..LossConfig::default() };
        assert!(cfg.validate_params().is_err(), "expected error for pseudo_ignore_below={bad}");
    }
    for ok in [0.0, 0.1, 0.3, 0.99] {
        LossConfig { pseudo_ignore_below: ok, ..LossConfig::default() }.validate_params().unwrap();
    }

    // 1. Single-class ignore masks only that class; overlapping 2-class ignore masks all classes;
    //    active positive takes precedence over overlapping ignore; all-ignored image produces 0 fg + masked cls;
    //    NaN logit inside an ignored cell still triggers non-finite loss.
    let anchors = make_anchors(32, 32, &[8, 16], 0.5);
    let (b, nc, r, a) = (2usize, 3usize, 4usize, anchors.len());
    let mut rng = Rng::seed(4242);
    let bx = Tensor::rand_uniform([b, 4 * r, a], -1.5, 1.5, &mut rng);
    let cx = Tensor::rand_uniform([b, nc, a], -2.0, 2.0, &mut rng);
    let tgts = [
        ImageTargets {
            boxes: vec![
                Xyxy::new(2.0, 2.0, 22.0, 22.0),   // active (score 1.0, cls 0)
                Xyxy::new(10.0, 10.0, 30.0, 30.0), // ignore (score 0.2, cls 1)
                Xyxy::new(14.0, 14.0, 30.0, 30.0), // ignore (score 0.15, cls 2) -> overlaps cls 1
            ],
            labels: vec![0, 1, 2],
            weights: Some(vec![1.0, 0.2, 0.15]),
        },
        ImageTargets {
            // Image 1: ALL boxes below threshold -> 0 active GTs, only ignore mask.
            boxes: vec![Xyxy::new(4.0, 4.0, 28.0, 28.0)],
            labels: vec![1],
            weights: Some(vec![0.18]),
        },
    ];
    let cfg = LossConfig {
        reg_max: r,
        pseudo_ignore_below: 0.3,
        pseudo_weight_gamma: 0.5,
        ..LossConfig::default()
    };
    let asg = assign_batch(&bx, &cx, &anchors, &tgts, &cfg).unwrap();
    assert!(asg.inputs_finite && !asg.anchor.is_empty() && !asg.ignore_cls.is_empty());
    // Active positives come exclusively from image 0, class 0 (the only box >= 0.3).
    assert!(asg.image.iter().all(|&im| im == 0));
    assert!(asg.label.iter().all(|&l| l == 0));
    // No ignored index overlaps any foreground anchor of any class on image 0.
    let fg_anchors_0: std::collections::HashSet<usize> = asg.anchor.iter().map(|&k| k as usize).collect();
    for &idx in &asg.ignore_cls {
        let img = idx / (nc * a);
        let anc = idx % a;
        if img == 0 {
            assert!(!fg_anchors_0.contains(&anc), "positive anchor {anc} must override ignore");
        }
    }
    // Image 1 has single-class ignore (cls 1 only), so cls 0 and cls 2 on image 1 are never ignored.
    let img1_ignored_cls: std::collections::HashSet<usize> =
        asg.ignore_cls.iter().filter(|&&idx| idx / (nc * a) == 1).map(|&idx| (idx / a) % nc).collect();
    assert_eq!(img1_ignored_cls, std::collections::HashSet::from([1]));

    // 2. Ignored cells get exact 0.0 gradient and pass finite-difference gradient checks across BCE/MAL/VFL/QFL.
    for (tag, lcfg) in [
        ("bce", cfg),
        ("mal", LossConfig { mal_gamma: 2.0, ..cfg }),
        ("vfl", LossConfig { cls_loss: ClsLossKind::Vfl, ..cfg }),
        ("qfl", LossConfig { cls_loss: ClsLossKind::Qfl, ..cfg }),
    ] {
        let a_fix = assign_batch(&bx, &cx, &anchors, &tgts, &lcfg).unwrap();
        let (bl, cl) = (bx.detach().requires_grad_(), cx.detach().requires_grad_());
        let out = loss_with_assignment(&bl, &cl, &anchors, &a_fix, &lcfg).unwrap();
        let g = out.total.backward().unwrap();
        let dcls = f32s(g.get(&cl).unwrap());
        for &idx in &a_fix.ignore_cls {
            assert_eq!(dcls[idx], 0.0, "{tag}: ignored idx {idx} had non-zero grad {}", dcls[idx]);
        }
        let check = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 64, ..Default::default() };
        grad_check_with(
            |xs| Ok(loss_with_assignment(&xs[0], &xs[1], &anchors, &a_fix, &lcfg)?.total),
            &[bx.clone(), cx.clone()],
            &check,
        )
        .unwrap_or_else(|e| panic!("{tag} grad_check failed: {e}"));
    }

    // 3. NaN logit at an ignored index still produces non-finite loss (matches GPU finiteness guard).
    let mut cx_nan_v = f32s(&cx);
    cx_nan_v[asg.ignore_cls[0]] = f32::NAN;
    let cx_nan = Tensor::from_vec(cx_nan_v, [b, nc, a]).unwrap();
    let out_nan = detection_loss(&bx, &cx_nan, &anchors, &tgts, &cfg).unwrap();
    assert!(!out_nan.is_finite());

    // 4. End-to-end Trainer startup log + bit-exact resume with pseudo_ignore_below enabled.
    let dir = TestDir::new("pseudo-ignore-trainer");
    let (_, soft_td, soft, total) = write_soft_yolo_dataset(dir.path(), 6, 0.34, 41, 0.35);
    assert!(soft > 0 && soft < total);
    let mut tcfg = TrainConfig { batch: 2, nbs: 4, ..micro_config(2) };
    tcfg.loss.pseudo_ignore_below = 0.5;
    tcfg.loss.pseudo_weight_gamma = 0.5;
    let (d_a, d_b) = (run_dir("ign-a"), run_dir("ign-b"));
    let (log_a, log_b) =
        run_and_assert_resume_bit_exact(tcfg, &soft_td, d_a.path(), d_b.path(), "pseudo-ign");
    assert_logged_count(&[&log_a, &log_b], "pseudo_ignore_below", soft, total, false);
}
