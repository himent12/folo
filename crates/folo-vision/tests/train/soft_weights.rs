//! CPU tests for soft-weighted pseudo-label training (`pseudo_weight_gamma` & `pseudo_ignore_below`):
//! assigner, detection/dual/IoU/GO-LSD losses, finite-diff grad checks, and Trainer determinism & resume.

use std::sync::Arc;

use folo_api::{LogLevel, RunEvent};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_data::{BBox, FileDataset, ImageEntry, Split};
use folo_test_support::TestDir;
use folo_vision::assign::{TalConfig, assign, assign_weighted, is_pseudo_ignore, pseudo_gt_weight};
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

#[track_caller]
fn assert_logged_count(logs: &[&EventLog], needle: &str, soft: usize, total: usize, exact_info: bool) {
    let want = format!("{soft}/{total} training boxes");
    for log in logs {
        let msgs = log_lines(log, needle);
        if exact_info {
            assert!(msgs.len() == 1 && msgs[0].0 == LogLevel::Info && msgs[0].1.contains(&want), "{msgs:?}");
        } else {
            assert!(msgs.iter().any(|(_, m)| m.contains(&want)), "{msgs:?}");
        }
    }
}

#[test]
fn soft_weights_contracts_scaling_bit_identity_and_grad_check() {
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
    let weighted = targets_from_normalized_with_weights(&rows, Some(&[0.4, 1.0]), 2, 64, 64).unwrap();
    assert!(
        plain[0].weights.is_none()
            && plain[1].weights.is_none()
            && (&weighted[0].weights, &weighted[1].weights) == (&Some(vec![0.4]), &Some(vec![1.0]))
    );
    assert!(
        targets_from_normalized_with_weights(&rows, Some(&[0.4]), 2, 64, 64).is_err()
            && targets_from_normalized_with_weights(&rows, Some(&[f32::NAN, 1.0]), 2, 64, 64).is_err()
    );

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
    let with_w = |w0, w1| {
        vec![
            ImageTargets { weights: Some(w0), ..gt_plain[0].clone() },
            ImageTargets { weights: Some(w1), ..gt_plain[1].clone() },
        ]
    };
    let (gt_ones, gt_mixed) = (with_w(vec![1.0, 1.0], vec![1.0]), with_w(vec![1.0, 0.5], vec![0.5]));

    let (pts, pd_scores, tal) = (anchors.points_px(), vec![0.6f32; a * nc], TalConfig::default());
    let pd_boxes: Vec<_> =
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
    let (mut s0, mut s1) = (false, false);
    for idx in (0..a).filter(|&i| a_base.fg_mask[i]) {
        if a_base.target_gt[idx] == 0 {
            s0 = true;
            assert_eq!(a_mix.target_scores[idx].to_bits(), a_base.target_scores[idx].to_bits());
        } else {
            s1 = true;
            assert!((a_mix.target_scores[idx] - 0.25 * a_base.target_scores[idx]).abs() < 1e-7);
        }
    }
    assert!(s0 && s1);

    // Bit-identity for w=1.0 and gamma=0.0
    let run_loss = |tgts: &[ImageTargets], cfg: &LossConfig| {
        let (bl, cl) = (bx_cpu.detach().requires_grad_(), cx_cpu.detach().requires_grad_());
        let out = detection_loss(&bl, &cl, &anchors, tgts, cfg).unwrap();
        let g = out.total.backward().unwrap();
        (
            [out.total_value, out.items.box_, out.items.cls, out.items.dfl].map(f32::to_bits),
            f32s(g.get(&bl).unwrap()),
            f32s(g.get(&cl).unwrap()),
        )
    };
    let (cfg_g0, cfg_g1) =
        (LossConfig::default(), LossConfig { pseudo_weight_gamma: 1.0, ..LossConfig::default() });
    let plain_res = run_loss(&gt_plain, &cfg_g0);
    assert_eq!(run_loss(&gt_ones, &cfg_g1), plain_res);
    assert_eq!(run_loss(&gt_mixed, &cfg_g0), plain_res);

    // Hand-checked exact 0.5x / 0.25x scaling when tss <= 1.0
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

    // dual_loss, iou_quality_loss, go_lsd_loss_for_assignment inherit soft weights
    let o2m_cfg = LossConfig { pseudo_weight_gamma: 1.5, ..LossConfig::default() };
    let o2o_cfg = o2m_cfg.o2o_branch(true);
    assert_eq!(o2o_cfg.pseudo_weight_gamma, 1.5);
    let asg_p = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_plain, &LossConfig::o2o()).unwrap();
    let asg_w = assign_batch(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap();
    assert!(asg_w.anchor == asg_p.anchor && asg_w.target_score_sum() < asg_p.target_score_sum());
    assert!(
        dual_loss(
            &detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2m_cfg).unwrap(),
            &detection_loss(&bx_cpu, &cx_cpu, &anchors, &gt_mixed, &o2o_cfg).unwrap(),
            0.6
        )
        .unwrap()
        .is_finite()
    );

    let v2 = FoloV2Model::with_rng(
        FoloV2Config::new("n", nc).unwrap().with_iou_head(true).with_fdr_loops(1),
        &mut Rng::seed(909),
    )
    .unwrap();
    let out_v2 = v2.forward(&Tensor::rand_uniform([b, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(910))).unwrap();
    let asg_v2_p =
        assign_batch(&out_v2.box_raw, &out_v2.cls_raw, &out_v2.anchors, &gt_plain, &cfg_g0).unwrap();
    let asg_v2_w =
        assign_batch(&out_v2.box_raw, &out_v2.cls_raw, &out_v2.anchors, &gt_mixed, &o2m_cfg).unwrap();
    assert!(asg_v2_w.target_score_sum() < asg_v2_p.target_score_sum());
    assert!(
        iou_quality_loss(
            out_v2.iou_raw.as_ref().unwrap(),
            &out_v2.box_raw,
            &out_v2.anchors,
            &asg_v2_w,
            out_v2.reg_max,
            1.0
        )
        .unwrap()
        .item::<f32>()
        .unwrap()
        .is_finite()
    );
    assert!(
        go_lsd_loss_for_assignment(
            &out_v2.aux_box_raw[0],
            &out_v2.box_raw,
            &asg_v2_w,
            out_v2.reg_max,
            2.0,
            0.5
        )
        .unwrap()
        .item::<f32>()
        .unwrap()
        .is_finite()
    );
    for bad_w in [vec![0.5], vec![f32::NAN, 0.5]] {
        assert!(
            assign_batch(
                &bx_cpu,
                &cx_cpu,
                &anchors,
                &[ImageTargets { weights: Some(bad_w), ..gt_plain[0].clone() }, gt_plain[1].clone()],
                &cfg_g1
            )
            .is_err()
        );
    }

    // Finite-difference grad checks across BCE/CIoU, VFL/R-PIoU, QFL/CIoU
    let (a_gc, mut rng_gc) = (make_anchors(32, 32, &[8, 16], 0.5), Rng::seed(31415));
    let (bx_g, cx_g) = (
        Tensor::rand_uniform([2, 16, a_gc.len()], -1.5, 1.5, &mut rng_gc),
        Tensor::rand_uniform([2, 3, a_gc.len()], -2.0, 2.0, &mut rng_gc),
    );
    let tgts_g = [
        ImageTargets {
            boxes: vec![Xyxy::new(3., 4., 22., 27.), Xyxy::new(14., 10., 30., 18.)],
            labels: vec![0, 2],
            weights: Some(vec![1.0, 0.35]),
        },
        ImageTargets { boxes: vec![Xyxy::new(6., 2., 26., 20.)], labels: vec![1], weights: Some(vec![0.6]) },
    ];
    let gc = GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() };
    for (tag, cfg) in [
        ("bce_ciou", LossConfig { reg_max: 4, pseudo_weight_gamma: 1.5, ..LossConfig::default() }),
        (
            "vfl_rpiou",
            LossConfig {
                reg_max: 4,
                cls_loss: ClsLossKind::Vfl,
                box_loss: BoxLossKind::Rpiou,
                pseudo_weight_gamma: 1.0,
                ..LossConfig::default()
            },
        ),
        (
            "qfl_ciou",
            LossConfig {
                reg_max: 4,
                cls_loss: ClsLossKind::Qfl,
                pseudo_weight_gamma: 2.0,
                ..LossConfig::default()
            },
        ),
    ] {
        let asg = assign_batch(&bx_g, &cx_g, &a_gc, &tgts_g, &cfg).unwrap();
        assert!(asg.num_fg() > 0, "{tag}");
        grad_check_with(
            |v| Ok(loss_with_assignment(&v[0], &v[1], &a_gc, &asg, &cfg)?.total),
            &[bx_g.clone(), cx_g.clone()],
            &gc,
        )
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
    }
}

#[test]
fn trainer_soft_weights_startup_warning_fast_path_and_resume() {
    // Missing/unit training scores warn even when val has scores
    let classes = vec!["circle".to_string()];
    let mk_ds = |split, weights| {
        Arc::new(FileDataset::new(
            split,
            classes.clone(),
            vec![ImageEntry {
                image: "never.png".into(),
                label: None,
                size: Some((64, 64)),
                boxes: vec![BBox::new(0, 0.5, 0.5, 0.2, 0.2)],
                weights,
            }],
        ))
    };
    for weights in [None, Some(vec![1.0])] {
        let mut cfg = micro_config(1);
        cfg.loss.pseudo_weight_gamma = 2.0;
        let (opts, log) = train_opts(None);
        opts.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        Trainer::new(
            cfg,
            TrainData {
                train: mk_ds(Split::Train, weights),
                val: mk_ds(Split::Val, Some(vec![0.5])),
                classes: classes.clone(),
            },
            opts,
        )
        .unwrap()
        .run()
        .unwrap();
        assert!(
            log_lines(&log, "pseudo_weight_gamma")
                .iter()
                .any(|(lvl, m)| *lvl == LogLevel::Warn && m.contains("get()"))
        );
    }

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
    let (d_a, d_b) = (run_dir("soft-v1-a"), run_dir("soft-v1-b"));
    let (log_a, log_res) =
        run_and_assert_resume_bit_exact(cfg_v1.clone(), &soft_td, d_a.path(), d_b.path(), "soft-v1-o2o");
    assert_logged_count(&[&log_a, &log_res], "pseudo_weight_gamma", soft, total, true);
    let mut cfg_v1_g0 = cfg_v1;
    (cfg_v1_g0.loss.pseudo_weight_gamma, cfg_v1_g0.epochs) = (0.0, 1);
    let s_g0 = Trainer::new(cfg_v1_g0, soft_td.clone(), TrainOptions::default()).unwrap().run().unwrap();
    let ep0 = log_a
        .lock()
        .unwrap()
        .iter()
        .find_map(|ev| match ev {
            RunEvent::Epoch(e) if e.epoch == 1 => Some(e.train_loss.total),
            _ => None,
        })
        .unwrap();
    assert_ne!(ep0.to_bits(), s_g0.epochs[0].train_loss.total.to_bits());

    let mut cfg_v2 = TrainConfig { arch: "folo2-n".into(), batch: 2, nbs: 4, ..micro_config(2) };
    cfg_v2.loss.pseudo_weight_gamma = 1.5;
    run_and_assert_resume_bit_exact(
        cfg_v2,
        &soft_td,
        run_dir("soft-v2-a").path(),
        run_dir("soft-v2-b").path(),
        "soft-v2",
    );
}

#[test]
fn pseudo_ignore_below_contracts_gradients_and_trainer_resume() {
    assert!(
        !is_pseudo_ignore(0.0, 0.0)
            && !is_pseudo_ignore(0.2, 0.0)
            && is_pseudo_ignore(0.0, 0.3)
            && is_pseudo_ignore(0.29, 0.3)
            && !is_pseudo_ignore(0.3, 0.3)
            && !is_pseudo_ignore(1.0, 0.3)
    );
    for bad in [-0.01, 1.0, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(LossConfig { pseudo_ignore_below: bad, ..LossConfig::default() }.validate_params().is_err());
    }
    for ok in [0.0, 0.1, 0.3, 0.99] {
        LossConfig { pseudo_ignore_below: ok, ..LossConfig::default() }.validate_params().unwrap();
    }

    let anchors = make_anchors(32, 32, &[8, 16], 0.5);
    let ((b, nc, r, a), mut rng) = ((2usize, 3usize, 4usize, anchors.len()), Rng::seed(4242));
    let (bx, cx) = (
        Tensor::rand_uniform([b, 4 * r, a], -1.5, 1.5, &mut rng),
        Tensor::rand_uniform([b, nc, a], -2.0, 2.0, &mut rng),
    );
    let tgts = [
        ImageTargets {
            boxes: vec![
                Xyxy::new(2., 2., 22., 22.),
                Xyxy::new(10., 10., 30., 30.),
                Xyxy::new(14., 14., 30., 30.),
            ],
            labels: vec![0, 1, 2],
            weights: Some(vec![1.0, 0.2, 0.15]),
        },
        ImageTargets { boxes: vec![Xyxy::new(4., 4., 28., 28.)], labels: vec![1], weights: Some(vec![0.18]) },
    ];
    let cfg = LossConfig {
        reg_max: r,
        pseudo_ignore_below: 0.3,
        pseudo_weight_gamma: 0.5,
        ..LossConfig::default()
    };
    let asg = assign_batch(&bx, &cx, &anchors, &tgts, &cfg).unwrap();
    assert!(asg.inputs_finite && !asg.anchor.is_empty() && !asg.ignore_cls.is_empty());
    assert!(asg.image.iter().all(|&im| im == 0) && asg.label.iter().all(|&l| l == 0));
    let fg0: std::collections::HashSet<usize> = asg.anchor.iter().map(|&k| k as usize).collect();
    assert!(asg.ignore_cls.iter().filter(|&&idx| idx / (nc * a) == 0).all(|&idx| !fg0.contains(&(idx % a))));
    let img1_cls: std::collections::HashSet<usize> =
        asg.ignore_cls.iter().filter(|&&idx| idx / (nc * a) == 1).map(|&idx| (idx / a) % nc).collect();
    assert_eq!(img1_cls, std::collections::HashSet::from([1]));

    let check = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 64, ..Default::default() };
    for (tag, lcfg) in [
        ("bce", cfg),
        ("mal", LossConfig { mal_gamma: 2.0, ..cfg }),
        ("vfl", LossConfig { cls_loss: ClsLossKind::Vfl, ..cfg }),
        ("qfl", LossConfig { cls_loss: ClsLossKind::Qfl, ..cfg }),
    ] {
        let a_fix = assign_batch(&bx, &cx, &anchors, &tgts, &lcfg).unwrap();
        let (bl, cl) = (bx.detach().requires_grad_(), cx.detach().requires_grad_());
        let dcls = f32s(
            loss_with_assignment(&bl, &cl, &anchors, &a_fix, &lcfg)
                .unwrap()
                .total
                .backward()
                .unwrap()
                .get(&cl)
                .unwrap(),
        );
        assert!(a_fix.ignore_cls.iter().all(|&idx| dcls[idx] == 0.0), "{tag}");
        grad_check_with(
            |xs| Ok(loss_with_assignment(&xs[0], &xs[1], &anchors, &a_fix, &lcfg)?.total),
            &[bx.clone(), cx.clone()],
            &check,
        )
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
    }

    let mut cx_nan_v = f32s(&cx);
    cx_nan_v[asg.ignore_cls[0]] = f32::NAN;
    assert!(
        !detection_loss(&bx, &Tensor::from_vec(cx_nan_v, [b, nc, a]).unwrap(), &anchors, &tgts, &cfg)
            .unwrap()
            .is_finite()
    );

    let dir = TestDir::new("pseudo-ignore-trainer");
    let (_, soft_td, soft, total) = write_soft_yolo_dataset(dir.path(), 6, 0.34, 41, 0.35);
    assert!(soft > 0 && soft < total);
    let mut tcfg = TrainConfig { batch: 2, nbs: 4, ..micro_config(2) };
    (tcfg.loss.pseudo_ignore_below, tcfg.loss.pseudo_weight_gamma) = (0.5, 0.5);
    let (log_a, log_b) = run_and_assert_resume_bit_exact(
        tcfg,
        &soft_td,
        run_dir("ign-a").path(),
        run_dir("ign-b").path(),
        "pseudo-ign",
    );
    assert_logged_count(&[&log_a, &log_b], "pseudo_ignore_below", soft, total, false);
}
