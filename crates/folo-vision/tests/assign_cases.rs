//! Task-aligned assigner on small hand-checked cases, one group per rule of `docs/MODEL.md` §7.3 plus §10.3.

use folo_vision::Xyxy;
use folo_vision::assign::{Assignment, TalConfig, assign, dfl_targets};
use folo_vision::boxes::ciou_eps;
use folo_vision::decode::make_anchors;

fn close(a: f32, b: f64, tol: f64) -> bool {
    (a as f64 - b).abs() <= tol
}

fn with_topk(topk: usize) -> TalConfig {
    TalConfig { topk, ..TalConfig::default() }
}

fn pos(a: &Assignment) -> Vec<usize> {
    a.fg_mask.iter().enumerate().filter(|(_, f)| **f).map(|(i, _)| i).collect()
}

// ---- Rule 1: candidates (enlarged box, strict inside test) ----

#[test]
fn rule1_strict_inside_with_eps() {
    let gt = Xyxy::new(0.0, 0.0, 16.0, 16.0);
    let anchors = [[0.0, 8.0], [16.0, 8.0], [8.0, 0.0], [8.0, 16.0], [8.0, 8.0], [1e-3, 8.0], [8.0, 15.999]];
    assert_eq!(
        pos(&assign(&[0.5; 7], 1, &[gt; 7], &anchors, &[gt], &[0], &TalConfig::default())),
        vec![4, 5, 6]
    );
    assert_eq!(
        pos(&assign(
            &[0.5; 3],
            1,
            &[gt; 3],
            &[[5e-10, 8.0], [1e-9, 8.0], [2e-9, 8.0]],
            &[gt],
            &[0],
            &TalConfig::default()
        )),
        vec![2]
    );
}

#[test]
fn rule1_enlargement_is_about_the_centre_and_for_candidates_only() {
    let gt = Xyxy::new(4.0, 4.0, 10.0, 10.0);
    let anchors = [[7.0, 7.0], [14.5, 7.0], [-0.5, -0.5], [15.0, 7.0], [7.0, -1.0], [16.0, 7.0]];
    let a = assign(&[0.5; 6], 1, &[gt; 6], &anchors, &[gt], &[0], &TalConfig::default());
    assert_eq!(pos(&a), vec![0, 1, 2]);
    assert!(a.fg_mask.iter().zip(&a.target_bboxes).filter(|(f, _)| **f).all(|(_, b)| *b == gt));
    let off = TalConfig { min_box_size: 0.0, ..TalConfig::default() };
    assert_eq!(pos(&assign(&[0.5; 6], 1, &[gt; 6], &anchors, &[gt], &[0], &off)), vec![0]);
}

#[test]
fn rule1_only_the_short_side_is_enlarged() {
    let gt = Xyxy::new(0.0, 17.0, 40.0, 23.0);
    let anchors = [[20.0, 13.0], [20.0, 27.0], [20.0, 11.0], [-1.0, 20.0], [41.0, 20.0], [39.0, 20.0]];
    assert_eq!(
        pos(&assign(&[0.5; 6], 1, &[gt; 6], &anchors, &[gt], &[0], &TalConfig::default())),
        vec![0, 1, 5]
    );
}

#[test]
fn spec_small_gt_gets_p3_candidates_and_original_box_targets() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let gt = Xyxy::new(28.5, 28.5, 34.5, 34.5);
    let (preds, scores, pts) = (vec![gt; anchors.len()], vec![0.5; anchors.len()], anchors.points_px());
    let a = assign(&scores, 1, &preds, &pts, &[gt], &[0], &TalConfig::default());
    assert_eq!(pos(&a), vec![27, 28, 35, 36, 69]);
    assert_eq!(
        assign(&scores, 1, &preds, &pts, &[gt], &[0], &TalConfig { min_box_size: 0.0, ..Default::default() })
            .num_fg,
        0
    );

    let d = dfl_targets(&a, &anchors, 16);
    assert_eq!(
        (d[27], d[36], d[69], d[0]),
        ([0.0, 0.0, 0.8125, 0.8125], [0.9375, 0.9375, 0.0, 0.0], [0.0, 0.0, 0.65625, 0.65625], [0.0; 4])
    );
}

#[test]
fn spec_100px_gt_candidates_on_all_levels() {
    let anchors = make_anchors(256, 256, &[8, 16, 32], 0.5);
    let (gt, pts) = (Xyxy::new(50.0, 50.0, 150.0, 150.0), anchors.points_px());
    let preds: Vec<Xyxy> = (0..anchors.len()).map(|i| gt.translate((i % 7) as f32, (i % 5) as f32)).collect();
    let scores = vec![0.5; anchors.len()];
    let inside: Vec<usize> =
        (0..pts.len()).filter(|&i| pts[i].iter().all(|&v| v > 50.0 && v < 150.0)).collect();
    assert_eq!(inside.len(), 214);
    assert_eq!(pos(&assign(&scores, 1, &preds, &pts, &[gt], &[0], &with_topk(1000))), inside);

    let a = assign(&scores, 1, &preds, &pts, &[gt], &[0], &TalConfig::default());
    assert_eq!(a.num_fg, 10);
    let u = |i: usize| ciou_eps(&gt, &preds[i]).max(0.0);
    let mut ranked = inside;
    ranked.sort_by(|&x, &y| u(y).total_cmp(&u(x)).then(x.cmp(&y)));
    let mut want = ranked[..10].to_vec();
    want.sort();
    assert_eq!(pos(&a), want);
    let t_max = a.target_scores.iter().copied().fold(0.0f32, f32::max);
    let u_max = want.iter().map(|&i| u(i)).fold(0.0f32, f32::max);
    assert!((t_max - u_max).abs() < 1e-6);
}

// ---- Rule 2 & Rule 3: metric & top-k ----

#[test]
fn rule2_alignment_and_rule5_normalisation() {
    let anchors = [[5.0, 5.0], [15.0, 5.0], [25.0, 5.0], [35.0, 5.0], [20.0, 5.0]];
    let gt = Xyxy::new(0.0, 0.0, 20.0, 10.0);
    let preds = [gt, Xyxy::new(5.0, 0.0, 25.0, 10.0), gt, gt, gt];
    let scores = [0.0, 0.25, 0.0, 0.81, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9];
    let a = assign(&scores, 2, &preds, &anchors, &[gt], &[1], &TalConfig::default());

    assert_eq!(
        (a.fg_mask.as_slice(), a.num_fg, &a.target_labels[..2], a.target_bboxes[1]),
        (&[true, true, false, false, false][..], 2, &[1, 1][..], gt)
    );
    let align1 = 0.9 * (0.6f64 - 25.0 / 725.0).powi(6);
    assert!(close(a.target_scores[0], 1.0, 1e-6) && close(a.target_scores[1], align1 / 0.5, 1e-6));
    assert_eq!((a.target_labels[2], a.target_scores[2], a.target_bboxes[2]), (2, 0.0, Xyxy::default()));
    let dense = a.dense_scores(2);
    assert!(dense.len() == 10 && dense[0] == 0.0 && dense[2] == 0.0 && close(dense[1], 1.0, 1e-6));
}

#[test]
fn spec_ciou_identical_and_disjoint() {
    let b = Xyxy::new(0.0, 0.0, 20.0, 10.0);
    assert!(close(ciou_eps(&b, &b), 1.0, 1e-6) && ciou_eps(&b, &Xyxy::new(30.0, 0.0, 50.0, 10.0)) < 0.0);
}

#[test]
fn rule2_and_rule3_zero_metric_candidates_are_eligible() {
    let gts: Vec<Xyxy> =
        (0..12).map(|i| Xyxy::new(10.0 * i as f32, 0.0, 10.0 * i as f32 + 10.0, 10.0)).collect();
    let anchors: Vec<[f32; 2]> = (0..12).map(|i| [10.0 * i as f32 + 5.0, 5.0]).collect();
    let a = assign(
        &[0.9; 12],
        1,
        &[Xyxy::new(500.0, 500.0, 510.0, 510.0); 12],
        &anchors,
        &gts,
        &[0; 12],
        &TalConfig::default(),
    );
    assert_eq!((a.num_fg, &a.target_gt), (12, &(0..12).collect::<Vec<_>>()));
    assert!(a.target_scores.iter().all(|&s| s == 0.0) && a.dense_scores(1).iter().all(|&s| s == 0.0));
}

#[test]
fn rule3_topk_keeps_best_aligned() {
    let gt = Xyxy::new(0.0, 0.0, 120.0, 10.0);
    let anchors: Vec<[f32; 2]> = (0..12).map(|i| [5.0 + 10.0 * i as f32, 5.0]).collect();
    let scores: Vec<f32> = (0..12).map(|i| (i + 1) as f32 / 12.0).collect();
    let a = assign(&scores, 1, &[gt; 12], &anchors, &[gt], &[0], &TalConfig::default());
    assert!(a.num_fg == 10 && !a.fg_mask[0] && !a.fg_mask[1] && a.fg_mask[2..].iter().all(|&f| f));
    for (i, &score) in a.target_scores.iter().enumerate().take(12).skip(2) {
        assert!(close(score, ((i + 1) as f64 / 12.0).sqrt(), 1e-6));
    }
    assert_eq!(pos(&assign(&[0.5; 12], 1, &[gt; 12], &anchors, &[gt], &[0], &with_topk(3))), vec![0, 1, 2]);
    assert_eq!(assign(&[0.5; 12], 1, &[gt; 12], &anchors, &[gt], &[0], &with_topk(0)).num_fg, 0);
}

#[test]
fn rule3_ties_break_by_anchor_index_in_any_order() {
    let gt = Xyxy::new(0.0, 0.0, 60.0, 20.0);
    let anchors: Vec<[f32; 2]> = (0..6).map(|i| [5.0 + 10.0 * i as f32, 10.0]).collect();
    let pick = |k| {
        pos(&assign(&[0.25, 0.81, 0.25, 0.81, 0.64, 0.25], 1, &[gt; 6], &anchors, &[gt], &[0], &with_topk(k)))
    };
    assert_eq!(
        (pick(1), pick(3), pick(4), pick(5), pick(100)),
        (vec![1], vec![1, 3, 4], vec![0, 1, 3, 4], vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4, 5])
    );
}

// ---- Rule 4 & Rule 5: conflicts & normalisation ----

#[test]
fn rule4_conflicts_go_to_highest_overlap() {
    let (ga, gb) = (Xyxy::new(0.0, 0.0, 20.0, 20.0), Xyxy::new(10.0, 0.0, 30.0, 20.0));
    let a = assign(
        &[0.5; 6],
        2,
        &[ga, gb, gb],
        &[[5.0, 10.0], [15.0, 10.0], [25.0, 10.0]],
        &[ga, gb],
        &[0, 1],
        &TalConfig::default(),
    );
    assert_eq!(
        (a.fg_mask.as_slice(), a.target_gt.as_slice(), a.target_labels.as_slice()),
        (&[true, true, true][..], &[0, 1, 1][..], &[0, 1, 1][..])
    );
    assert!(a.target_scores.iter().all(|&s| close(s, 1.0, 1e-6)));
}

#[test]
fn rule4_conflicts_resolve_only_among_selecting_gts() {
    let (ga, gb, gc) =
        (Xyxy::new(0.0, 0.0, 40.0, 40.0), Xyxy::new(12.0, 0.0, 52.0, 40.0), Xyxy::new(5.0, 0.0, 45.0, 40.0));
    let a = assign(
        &[0.9, 0.01, 0.01, 0.9],
        2,
        &[gc, gc],
        &[[25.0, 20.0], [30.0, 20.0]],
        &[ga, gb, gc],
        &[0, 0, 1],
        &with_topk(1),
    );
    assert!(close(ciou_eps(&ga, &gc), 0.770881, 1e-5) && close(ciou_eps(&gb, &gc), 0.689264, 1e-5));
    assert_eq!(
        (
            a.fg_mask.as_slice(),
            a.target_gt.as_slice(),
            a.target_labels.as_slice(),
            a.target_bboxes.as_slice()
        ),
        (&[true, true][..], &[0, 2][..], &[0, 1][..], &[ga, gc][..])
    );
    assert!(close(a.target_scores[0], 0.770881, 1e-5) && close(a.target_scores[1], 1.0, 1e-5));
}

#[test]
fn rule4_equal_overlap_goes_to_smaller_gt_index() {
    let (ga, gb, pred) =
        (Xyxy::new(0.0, 0.0, 40.0, 40.0), Xyxy::new(10.0, 0.0, 50.0, 40.0), Xyxy::new(5.0, 0.0, 45.0, 40.0));
    assert_eq!(ciou_eps(&ga, &pred), ciou_eps(&gb, &pred));
    let a = assign(&[0.5, 0.5], 2, &[pred], &[[25.0, 20.0]], &[ga, gb], &[0, 1], &TalConfig::default());
    assert_eq!((a.target_gt[0], a.target_labels[0], a.target_bboxes[0]), (0, 0, ga));
    let a = assign(&[0.5, 0.5], 2, &[pred], &[[25.0, 20.0]], &[gb, ga], &[1, 0], &TalConfig::default());
    assert_eq!((a.target_gt[0], a.target_labels[0], a.target_bboxes[0]), (0, 1, gb));
}

#[test]
fn rule5_normalises_over_final_positives() {
    let (ga, gb) = (Xyxy::new(0.0, 0.0, 40.0, 40.0), Xyxy::new(20.0, 0.0, 60.0, 40.0));
    let preds = [Xyxy::new(11.0, 0.0, 51.0, 40.0), Xyxy::new(16.0, 0.0, 56.0, 40.0), gb];
    let a = assign(
        &[0.5; 3],
        1,
        &preds,
        &[[30.0, 20.0], [10.0, 20.0], [50.0, 20.0]],
        &[ga, gb],
        &[0, 0],
        &TalConfig::default(),
    );
    assert!(a.target_gt == [1, 0, 1] && a.fg_mask.iter().all(|&f| f));
    assert!(
        close(a.target_scores[1], 0.374517, 1e-5)
            && close(a.target_scores[0], 0.052752, 1e-5)
            && close(a.target_scores[2], 1.0, 1e-5)
    );
}

#[test]
fn rule5_m_max_and_u_max_come_from_different_anchors() {
    let gt = Xyxy::new(0.0, 0.0, 40.0, 40.0);
    let a = assign(
        &[0.01, 0.81],
        1,
        &[gt, Xyxy::new(2.0, 0.0, 42.0, 40.0)],
        &[[10.0, 20.0], [30.0, 20.0]],
        &[gt],
        &[0],
        &TalConfig::default(),
    );
    assert!(
        a.fg_mask == [true, true]
            && close(a.target_scores[1], 1.0, 1e-5)
            && close(a.target_scores[0], 0.204164, 1e-5)
    );
}

// ---- Empty inputs and grid ----

#[test]
fn no_gts_is_all_background() {
    let a = assign(
        &[0.9; 6],
        3,
        &[Xyxy::new(0.0, 0.0, 1.0, 1.0); 2],
        &[[0.5, 0.5]; 2],
        &[],
        &[],
        &TalConfig::default(),
    );
    assert_eq!(
        (a.num_fg, a.target_labels.as_slice(), a.target_scores.as_slice()),
        (0, &[3, 3][..], &[0.0, 0.0][..])
    );
}

#[test]
fn grid_assignment_and_dfl_targets() {
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let gt = Xyxy::new(0.0, 0.0, 16.0, 16.0);
    let a = assign(
        &vec![0.5; anchors.len()],
        1,
        &vec![gt; anchors.len()],
        &anchors.points_px(),
        &[gt],
        &[0],
        &TalConfig::default(),
    );
    assert_eq!(pos(&a), vec![0, 1, 4, 5]);
    let d = dfl_targets(&a, &anchors, 16);
    assert_eq!((d[0], d[5], d[2]), ([0.5, 0.5, 1.5, 1.5], [1.5, 1.5, 0.5, 0.5], [0.0; 4]));
}
