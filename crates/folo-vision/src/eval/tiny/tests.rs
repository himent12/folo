use super::*;
use crate::metrics::Evaluator;
use folo_core::rng::Rng;

fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

fn gt(x1: f32, y1: f32, x2: f32, y2: f32, class: u32) -> Truth {
    Truth { bbox: Xyxy::new(x1, y1, x2, y2), class }
}

#[test]
fn shifted_tiny_box_separates_iou_from_nwd_and_center_metrics() {
    // 3x3 ball shifted by 2 px: IoU = 3 / 15 = 0.20 (< 0.50), NWD(C=12.8) = exp(-2/12.8) = 0.855 (>= 0.50).
    let mut ev = TinyEvaluator::with_config(
        2,
        TinyEvalConfig { conf_thresh: 0.25, center_radius_px: 6.0, ..TinyEvalConfig::default() },
    );
    ev.add_image(&[det(12.0, 10.0, 15.0, 13.0, 0.40, 1)], &[gt(10.0, 10.0, 13.0, 13.0, 1)]);
    // Second image: ball predicted right on center, but below conf_thresh (0.20 < 0.25) -> 0 hits at 0.25, 1 hit any-conf.
    ev.add_image(&[det(20.0, 20.0, 23.0, 23.0, 0.20, 1)], &[gt(20.0, 20.0, 23.0, 23.0, 1)]);
    // Third image: false positive far away above conf_thresh, no GT.
    ev.add_image(&[det(100.0, 50.0, 103.0, 53.0, 0.30, 1)], &[]);

    let rep = ev.compute();
    assert_eq!((rep.num_images, rep.num_truths, rep.num_preds, rep.num_preds_above_conf), (3, 2, 3, 2));
    assert_eq!(rep.per_class.len(), 1);
    let ball = &rep.per_class[0];
    assert_eq!(ball.class, 1);
    assert_eq!(ball.center_hits, 1);
    assert_eq!(ball.center_fp, 1);
    assert_eq!(ball.any_conf_center_hits, 2);
    assert!((ball.center_recall - 0.5).abs() < 1e-6);
    assert!((ball.center_precision - 0.5).abs() < 1e-6);
    assert!((ball.center_f1 - 0.5).abs() < 1e-6);
    assert!((ball.mean_center_error_px - 2.0).abs() < 1e-6);
    assert!((ball.any_conf_center_recall - 1.0).abs() < 1e-6);
    assert!((ball.peak_pred_score - 0.40).abs() < 1e-6);
    assert!((ball.gt_near_peak_score.min - 0.20).abs() < 1e-6);
    assert!((ball.gt_near_peak_score.max - 0.40).abs() < 1e-6);
    // Image 1 missed IoU@0.50 (0.20), image 3 is FP at 0.30, image 2 hit IoU@0.50 at 0.20 -> prec at r=0.5 is 1/3.
    assert!(ball.ap50 < 0.20, "expected low IoU AP50, got {}", ball.ap50);
    // Both images matched NWD@0.50 (at scores 0.40 and 0.20; FP at 0.30): prec=1.0 at r=0.5, 2/3 at r=1.0 -> ~0.835.
    assert!(ball.nwd_ap50 > 0.80, "expected high NWD AP50, got {}", ball.nwd_ap50);
    assert_eq!(ball.iou50_hits_at_conf, 0);
    assert_eq!(ball.nwd50_hits_at_conf, 1);
    // Both GTs are 3x3 -> sqrt(9) = 3.0 < 4.0 -> "tiny" bucket.
    assert_eq!(ball.size_buckets[0].name, "tiny");
    assert_eq!(ball.size_buckets[0].truths, 2);
    assert_eq!(ball.size_buckets[0].iou50_hits, 0);
    assert_eq!(ball.size_buckets[0].nwd50_hits, 1);
    assert_eq!(ball.size_buckets[0].center_hits, 1);
}

#[test]
fn ap50_matches_standard_evaluator_and_merge_is_exact() {
    let mut rng = Rng::seed(1131);
    let nc = 3usize;
    let mut std_ev = Evaluator::new(nc);
    let mut tiny_full = TinyEvaluator::new(nc);
    let mut tiny_a = TinyEvaluator::new(nc);
    let mut tiny_b = TinyEvaluator::new(nc);

    for img in 0..24 {
        let mut truths = Vec::new();
        let mut preds = Vec::new();
        for _ in 0..4 {
            let c = (rng.next_u32() as usize % nc) as u32;
            let x = (rng.next_f32() * 260.0) + 10.0;
            let y = (rng.next_f32() * 60.0) + 10.0;
            let sz = match rng.next_u32() % 4 {
                0 => 3.0,
                1 => 6.0,
                2 => 12.0,
                _ => 22.0,
            };
            truths.push(gt(x, y, x + sz, y + sz, c));
            let jitter = (rng.next_f32() - 0.5) * 4.0;
            let sc = rng.next_f32();
            preds.push(det(x + jitter, y + jitter, x + sz + jitter, y + sz + jitter, sc, c));
        }
        // Extra background FP.
        preds.push(det(280.0, 2.0, 290.0, 12.0, rng.next_f32(), (img % nc) as u32));

        std_ev.add_image(&preds, &truths);
        tiny_full.add_image(&preds, &truths);
        if img < 12 {
            tiny_a.add_image(&preds, &truths);
        } else {
            tiny_b.add_image(&preds, &truths);
        }
    }
    tiny_a.merge(tiny_b);

    let std_rep = std_ev.compute();
    let full_rep = tiny_full.compute();
    let merged_rep = tiny_a.compute();

    assert_eq!(full_rep, merged_rep, "merge must match single-pass report identically");
    assert!((std_rep.map50 - full_rep.map50).abs() < 1e-6, "{} vs {}", std_rep.map50, full_rep.map50);
    for sc in &std_rep.per_class {
        let tc = full_rep.per_class.iter().find(|r| r.class == sc.class).unwrap();
        assert!((sc.map50 - tc.ap50).abs() < 1e-6, "class {}: {} vs {}", sc.class, sc.map50, tc.ap50);
    }
    let bucket_sum: u64 = full_rep.size_buckets.iter().map(|b| b.truths).sum();
    assert_eq!(bucket_sum, full_rep.num_truths);
}

#[test]
fn edge_cases_empty_malformed_and_fp_only_class() {
    let mut ev = TinyEvaluator::new(2);
    let empty = ev.compute();
    assert_eq!((empty.num_images, empty.num_truths, empty.map50, empty.center_recall), (0, 0, 0.0, 0.0));
    assert!(empty.per_class.is_empty());

    ev.add_image(
        &[
            det(f32::NAN, 0.0, 5.0, 5.0, 0.9, 0),
            det(10.0, 10.0, 14.0, 14.0, f32::NAN, 0),
            det(10.0, 10.0, 14.0, 14.0, 0.6, 1),
        ],
        &[gt(10.0, 10.0, 14.0, 14.0, 0)],
    );
    let rep = ev.compute();
    assert_eq!(rep.per_class.len(), 2);
    assert_eq!(rep.per_class[0].center_hits, 0);
    assert_eq!(rep.per_class[0].center_fp, 1); // NaN box cannot match center, still counts as FP
    assert_eq!(rep.per_class[1].truths, 0);
    assert_eq!(rep.per_class[1].center_fp, 1);
    assert_eq!(rep.map50, 0.0);
    assert!(TinyEvalConfig::default().validate().is_ok());
    assert!(TinyEvalConfig { conf_thresh: 1.5, ..TinyEvalConfig::default() }.validate().is_err());
    assert!(TinyEvalConfig { nwd_scale_c: 0.0, ..TinyEvalConfig::default() }.validate().is_err());
    assert!(
        TinyEvalConfig { size_edges_px: [8.0, 4.0, 16.0], ..TinyEvalConfig::default() }.validate().is_err()
    );
}

#[test]
fn zero_area_overflow_and_uncapped_center_diagnostics() {
    // 1. A zero-area clipped line next to a valid edge GT must NOT consume the GT or inflate near-GT peak,
    //    and a lower-scored valid box still matches the GT cleanly.
    let mut ev = TinyEvaluator::with_config(
        2,
        TinyEvalConfig { conf_thresh: 0.25, center_radius_px: 6.0, ..TinyEvalConfig::default() },
    );
    let edge_gt = gt(0.5, 10.0, 3.5, 13.0, 1);
    let zero_area_line = det(0.0, 10.0, 0.0, 13.0, 0.95, 1); // clipped to x=0 border
    let valid_low = det(1.0, 10.5, 4.0, 13.5, 0.40, 1);
    let huge_overflow = det(f32::MAX * 0.75, 0.0, f32::MAX, 10.0, 0.90, 1);
    ev.add_image(&[zero_area_line, huge_overflow, valid_low], &[edge_gt]);
    let rep = ev.compute();
    let ball = &rep.per_class[0];
    assert_eq!(ball.center_hits, 1, "valid box should match GT");
    assert_eq!(ball.center_fp, 2, "zero-area line and far huge box must count as FPs");
    assert!((ball.gt_near_peak_score.max - 0.40).abs() < 1e-6, "zero-area box must not inflate near-GT peak");

    // 2. `max_dets_per_class` caps AP accumulation, NOT center_fp / any_conf_center_hits / gt_near_peak_score.
    let mut ev_cap = TinyEvaluator::with_config(
        1,
        TinyEvalConfig {
            conf_thresh: 0.25,
            center_radius_px: 4.0,
            max_dets_per_class: Some(100),
            ..TinyEvalConfig::default()
        },
    );
    let mut preds = Vec::with_capacity(115);
    for i in 0..110 {
        preds.push(det(200.0 + (i as f32) * 0.1, 200.0, 204.0 + (i as f32) * 0.1, 204.0, 0.80, 0));
    }
    // Rank-111 prediction lands right on the GT below conf_thresh.
    preds.push(det(10.0, 10.0, 13.0, 13.0, 0.12, 0));
    ev_cap.add_image(&preds, &[gt(10.0, 10.0, 13.0, 13.0, 0)]);
    let cap_rep = ev_cap.compute();
    let c0 = &cap_rep.per_class[0];
    assert_eq!(c0.center_fp, 110, "all 110 above-conf FPs must be counted beyond AP's 100 cap");
    assert_eq!(c0.any_conf_center_hits, 1, "rank-111 nearby detection must still register any_conf hit");
    assert!((c0.gt_near_peak_score.max - 0.12).abs() < 1e-6);
    assert_eq!(c0.ap50, 0.0, "AP50 remains capped at top 100 predictions");
}
