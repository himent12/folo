use super::*;
use crate::decode::{side_precision, side_precisions, softmax_moments};
use crate::nms::{Detection, NmsConfig, nms_detections};

fn b(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
    Xyxy::new(x1, y1, x2, y2)
}

fn det(bbox: Xyxy, score: f32, class: u32) -> Detection {
    Detection { bbox, score, class }
}

#[test]
fn fuse_boxes_lone_precision_cluster_rules_and_infinities() {
    let boxes = [b(10., 10., 50., 60.), b(12., 10., 50., 60.), b(200., 0., 240., 40.)];
    let prec = |j: usize| [1.0 + j as f32, 2.0, 3.0, 4.0];
    for p in [None, Some(&prec as &dyn Fn(usize) -> [f32; 4])] {
        assert_eq!(
            fuse_boxes(&[0, 2], &boxes, &[0.9, 0.8, 0.7], &[0, 1, 0], false, 0.75, p),
            [boxes[0], boxes[2]]
        );
        assert_eq!(
            fuse_boxes_sebf(&[0, 2], &boxes, &[0.9, 0.8, 0.7], &[0, 1, 0], false, 0.75, None, 0.75, p),
            [boxes[0], boxes[2]]
        );
    }
    let ag = fuse_boxes(&[0], &boxes, &[0.9, 0.8, 0.7], &[0, 1, 0], true, 0.75, None);
    assert!((ag[0].x1 - (0.9 * 10.0 + 0.8 * 12.0) / 1.7).abs() < 1e-5);
    assert_eq!(
        fuse_boxes(&[0], &[b(0., 0., 10., 10.), b(1., 0., 10., 10.)], &[0.5, 0.5], &[0], true, 0.75, None)[0]
            .x1,
        0.5
    );

    let b2 = [b(10., 20., 110., 120.), b(12., 22., 108., 118.)];
    let p2 = |j: usize| if j == 0 { [9., 9., 1., 1.] } else { [1., 1., 9., 9.] };
    let mean = |a: f32, wa: f32, c: f32, wc: f32| (a * wa + c * wc) / (wa + wc);
    let got = fuse_boxes(&[0], &b2, &[0.8, 0.4], &[3, 3], false, 0.75, Some(&p2))[0];
    let want = [
        mean(10., 7.2, 12., 0.4),
        mean(20., 7.2, 22., 0.4),
        mean(110., 0.8, 108., 3.6),
        mean(120., 0.8, 118., 3.6),
    ];
    assert!(got.to_array().iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4));
    assert!(
        (fuse_boxes(&[0], &b2, &[0.8, 0.4], &[3, 3], false, 0.75, None)[0].x2 - mean(110., 0.8, 108., 0.4))
            .abs()
            < 1e-4
    );

    let cb = [b(0., 0., 10., 10.), b(0., 0., 10., 7.5), b(0., 0., 10., 7.0)];
    assert_eq!(fuse_boxes(&[0], &cb, &[0.5; 3], &[0; 3], false, 0.75, None)[0].y2, 8.75);
    assert_eq!(fuse_boxes(&[0], &cb, &[0.0; 3], &[0; 3], false, 0.75, None)[0], cb[0]);
    assert_eq!(
        fuse_boxes(
            &[0],
            &[cb[0], b(0., 0., 10., 9.), cb[1], cb[2]],
            &[0.5, 0.9, 0.5, 0.5],
            &[0, 1, 0, 0],
            false,
            0.75,
            None
        )[0]
        .y2,
        8.75
    );
    let got_nan = fuse_boxes(
        &[0],
        &[b(0., 0., 10., 10.), b(f32::NAN, 0., 5., 10.)],
        &[0.9, 0.8],
        &[0, 0],
        false,
        0.75,
        None,
    )[0];
    assert!(got_nan.x1 == 0.0 && got_nan.is_finite());

    let ib = [b(10., 10., 50., 50.), b(14., 14., 54., 54.)];
    assert_eq!(fuse_boxes(&[0], &ib, &[0.8, f32::INFINITY], &[0, 0], false, 0.5, None), [ib[0]]);
    assert_eq!(fuse_boxes(&[0], &[ib[0]], &[f32::INFINITY], &[0], false, 0.5, None), [ib[0]]);
    let inf_p = |j: usize| if j == 0 { [f32::INFINITY, 1., 1., 1.] } else { [1.; 4] };
    let f = fuse_boxes(&[0], &ib, &[0.8, 0.4], &[0, 0], false, 0.5, Some(&inf_p))[0];
    assert!(
        f.is_finite() && (f.x1 - 14.0).abs() < 1e-5 && (f.y1 - (0.8 * 10.0 + 0.4 * 14.0) / 1.2).abs() < 1e-4
    );
}

#[test]
fn sebf_ownership_outliers_fallback_determinism_and_agnostic_parity() {
    let boxes = [b(0., 0., 100., 100.), b(24., 0., 124., 100.), b(12., 0., 112., 100.)];
    let sebf = fuse_boxes_sebf(
        &[0, 1],
        &boxes,
        &[0.9, 0.85, 0.8],
        &[0; 3],
        false,
        0.75,
        Some(&[0, 1, 0]),
        0.78,
        None,
    );
    assert!(sebf[1] == boxes[1] && sebf[0].x1 > 0.0 && sebf[0].x1 < 12.0);

    let out_b = [b(0., 0., 100., 100.), b(0., 0., 100., 100.), b(0., 0., 100., 100.), b(0., 0., 120., 100.)];
    let dfl = fuse_boxes(&[0], &out_b, &[0.9, 0.85, 0.8, 0.8], &[0; 4], false, 0.75, None)[0];
    let sebf_o = fuse_boxes_sebf(
        &[0],
        &out_b,
        &[0.9, 0.85, 0.8, 0.8],
        &[0; 4],
        false,
        0.75,
        Some(&[0; 4]),
        0.78,
        None,
    )[0];
    assert!(sebf_o.x2 < dfl.x2);

    let nan_b = [b(0., 0., 10., 10.), b(f32::NAN, 0., 5., 10.)];
    assert_eq!(
        fuse_boxes_sebf(&[0], &nan_b, &[0.9, 0.8], &[0, 0], false, 0.75, Some(&[0, 0]), 0.78, None)[0],
        nan_b[0]
    );

    let inv_b = [b(0., 0., 10., 10.), b(-6., 0., 4., 10.), b(6., 0., 16., 10.)];
    let inv_p = |j: usize| match j {
        0 => [0., 1., 0., 1.],
        1 => [0., 1., 100., 1.],
        _ => [100., 1., 0., 1.],
    };
    assert_eq!(
        fuse_boxes_sebf(&[0], &inv_b, &[0.9, 0.8, 0.8], &[0; 3], false, 0.2, None, 0.2, Some(&inv_p))[0],
        inv_b[0]
    );

    let cfg = NmsConfig {
        conf: 0.0,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        fusion_iou: 0.78,
        agnostic: true,
        ..NmsConfig::default()
    };
    let owned_b = [b(0., 0., 10., 10.), b(1.3, 0., 11.3, 10.), b(0.5, 0., 10.5, 10.)];
    let dets =
        nms_detections(&[det(owned_b[0], 0.9, 0), det(owned_b[1], 0.8, 1), det(owned_b[2], 0.7, 2)], &cfg);
    assert!(dets.len() == 2 && dets[1].bbox == owned_b[1]);
    assert_eq!(
        fuse_boxes_sebf(&[0, 1], &owned_b, &[0.9, 0.8, 0.7], &[0, 1, 2], true, 0.78, None, 0.78, None)[1],
        owned_b[1]
    );

    let nan_ag = [b(f32::NAN, 0., 5.5, 10.), b(1.2, 0., 11.2, 10.), b(0., 0., 10., 10.)];
    let nan_in: Vec<Detection> =
        nan_ag.iter().enumerate().map(|(i, &bx)| det(bx, 0.9 - 0.1 * i as f32, i as u32)).collect();
    let nan_dets = nms_detections(&nan_in, &cfg);
    assert!(nan_dets.len() == 2 && nan_dets[1].bbox != nan_ag[1]);
    assert_eq!(
        fuse_boxes_sebf(&[0, 1], &nan_ag, &[0.9, 0.8, 0.7], &[0, 1, 2], true, 0.78, None, 0.78, None)[1],
        nan_dets[1].bbox
    );

    let same_cls: Vec<Detection> =
        nan_ag.iter().enumerate().map(|(i, &bx)| det(bx, 0.9 - 0.1 * i as f32, 0)).collect();
    let elc_dets = nms_detections(
        &same_cls,
        &NmsConfig { conf: 0.0, iou: 0.78, score: ScoreRule::Elc, agnostic: true, ..NmsConfig::default() },
    );
    let solo = elc_scores(&[0], &[nan_ag[1]], &[0.8], &[0], None, 0.78)[0];
    assert!(elc_dets.iter().find(|d| d.bbox == nan_ag[1]).unwrap().score > solo);

    let cross = [b(0., 0., 10., 10.), b(2., 0., 12., 10.), b(1., 0., 11., 10.)];
    let w_own = fuse_boxes_sebf(
        &[0, 1],
        &cross,
        &[0.9, 0.8, 0.7],
        &[0, 1, 1],
        true,
        0.75,
        Some(&[0, 1, 0]),
        0.75,
        None,
    );
    let wo_own = fuse_boxes_sebf(&[0, 1], &cross, &[0.9, 0.8, 0.7], &[0, 1, 1], true, 0.75, None, 0.75, None);
    assert!(wo_own == w_own && wo_own[1] == cross[1]);

    let det_b: Vec<Xyxy> =
        (0..40).map(|i| b(i as f32 * 0.37, 5.0 - i as f32 * 0.11, 60.0 + i as f32 * 0.2, 70.0)).collect();
    let det_s: Vec<f32> = (0..40).map(|i| 0.9 - i as f32 * 0.01).collect();
    let det_p = |j: usize| [1.0 / (1.0 + j as f32), 2.0, 0.5, 1.0 + (j % 3) as f32];
    let a = fuse_boxes(&[0, 7, 21], &det_b, &det_s, &[0; 40], false, 0.75, Some(&det_p));
    assert!(
        a == fuse_boxes(&[0, 7, 21], &det_b, &det_s, &[0; 40], false, 0.75, Some(&det_p)) && a[0] != det_b[0]
    );
    let s = fuse_boxes_sebf(&[0, 7, 21], &det_b, &det_s, &[0; 40], false, 0.75, None, 0.78, Some(&det_p));
    assert_eq!(
        s,
        fuse_boxes_sebf(&[0, 7, 21], &det_b, &det_s, &[0; 40], false, 0.75, None, 0.78, Some(&det_p))
    );
}

#[test]
fn dfl_precision_multilevel_censored_cgr_and_consensus_scores() {
    let mut row = vec![-30.0f32; 16];
    (row[3], row[4]) = (0.7f32.ln(), 0.3f32.ln());
    let (m, v) = softmax_moments(&row);
    let certain = 1.0 / (64.0 * DFL_FUSION_EPS);
    assert!((m - 3.3).abs() < 1e-5 && (v - 0.21).abs() < 1e-5);
    assert!(
        (side_precision(m, v, 8.0) / certain - 1.0).abs() < 1e-3
            && (side_precision(3.0, 0.0, 8.0) / certain - 1.0).abs() < 1e-6
    );
    let (mu, vu) = softmax_moments(&[0.0; 16]);
    assert!((mu - 7.5).abs() < 1e-5 && (vu - 21.25).abs() < 1e-4);
    assert!((side_precision(mu, vu, 8.0) - 1.0 / (64.0 * (21.0 + DFL_FUSION_EPS))).abs() < 1e-9);
    let four: Vec<f32> = std::iter::repeat_n(&row, 4).flatten().copied().collect();
    let (p8, p32) = (side_precisions(&four, 16, 8.0), side_precisions(&four, 16, 32.0));
    assert!((0..4).all(|s| (p8[s] / p32[s] - 16.0).abs() < 1e-3));

    let g: Vec<f32> = (0..64).map(|s| -((s % 16) as f32 - 4.0).powi(2) / 2.0).collect();
    let (gp8, gp32) = (side_precisions(&g, 16, 8.0), side_precisions(&g, 16, 32.0));
    let ml = fuse_boxes(
        &[1],
        &[b(100., 100., 200., 200.), b(104., 96., 204., 196.)],
        &[0.5, 0.5],
        &[0, 0],
        false,
        0.75,
        Some(&|j| if j == 0 { gp8 } else { gp32 }),
    )[0];
    assert!(
        (ml.x1 - 1704.0 / 17.0).abs() < 1e-3
            && (ml.y1 - 1696.0 / 17.0).abs() < 1e-3
            && (ml.x2 - 3404.0 / 17.0).abs() < 1e-3
    );

    let mut cens = vec![-30.0f32; 16];
    cens[15] = 10.0;
    let (mc, vc) = softmax_moments(&cens);
    assert!(
        (mc - 15.0).abs() < 1e-4
            && vc < 1e-4
            && (side_precision(mc, vc, 8.0) * 64.0 * DFL_FUSION_EPS - 1.0).abs() < 1e-3
    );

    let rb = [b(0., 0., 100., 100.), b(25., 0., 125., 100.)];
    let scgr = dfl_cgr_scores(&[0, 1], &rb, &rb, &[0.9, 0.4], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    let srep = dfl_repulse_scores(&[0, 1], &rb, &rb, &[0.9, 0.4], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    let wcgr = dfl_cgr_scores(&[0, 1], &rb, &rb, &[0.05, 0.04], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    let wrep = dfl_repulse_scores(&[0, 1], &rb, &rb, &[0.05, 0.04], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    assert!(
        wcgr[1] > wrep[1]
            && scgr[1] < srep[1]
            && scgr.iter().chain(&wcgr).all(|s| s.is_finite() && *s > 0.0 && *s < 1.0)
    );

    let cboxes = [
        b(0., 0., 10., 10.),
        b(0., 0., 10., 10.),
        b(100., 0., 110., 10.),
        b(100., 0., 110., 7.5),
        b(100., 0., 110., 7.0),
        b(200., 0., 210., 10.),
        b(200., 0., 210., 10.),
        b(200., 0., 210., 10.),
        b(200., 0., 210., 10.),
        b(200., 0., 210., 10.),
    ];
    let got = consensus_scores(
        &[0, 2, 5],
        &cboxes,
        &[0.8, 0.9, 0.4, 0.6, 0.9, 0.1, 0.5, 0.5, 0.5, 0.5],
        &[0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    assert_eq!(got[0], (0.8f32 as f64 / 10f64.sqrt()) as f32);
    assert_eq!(
        got[1],
        (0.4f32 as f64 * ((0.4f32 as f64 + 0.6f32 as f64) / 0.4f32 as f64).sqrt() / 10f64.sqrt()) as f32
    );
    assert!((got[1] - 0.2).abs() < 1e-6 && got[2].to_bits() == 0.1f32.to_bits());

    assert_eq!(consensus_scores(&[0], &[b(5., 5., 5., 9.)], &[0.5], &[0])[0], (0.5f64 / 10f64.sqrt()) as f32);
    let nb = [b(0., 0., 10., 10.), b(f32::NAN, 0., 5., 10.), b(0., 0., 10., 10.)];
    assert_eq!((overlap(&nb[1], nb[1].area(), &nb[0]), overlap(&nb[0], nb[0].area(), &nb[1])), (0.0, 0.0));
    assert_eq!(consensus_scores(&[0], &nb, &[0.5, 0.9, 0.0], &[0; 3])[0], (0.5f64 / 10f64.sqrt()) as f32);
    assert_eq!(
        consensus_scores(&[1], &nb, &[0.5, 0.9, 0.0], &[0; 3])[0],
        (0.9f32 as f64 / 10f64.sqrt()) as f32
    );
    assert_eq!(consensus_scores(&[2], &nb, &[0.5, 0.9, 0.0], &[0; 3]), [0.0]);
}

#[test]
fn dfl_cgr_diou_matches_concentric_duplicates_and_relaxes_offset_crowd_repulsion() {
    assert_eq!(ScoreRule::DflCgrDiou.as_str(), "dfl-cgr-diou");
    assert!(
        ScoreRule::DflCgrDiou.is_calibrated()
            && ScoreRule::DflCgrDiou.wants_dfl_entropy()
            && ScoreRule::DflCgrDiou.wants_strides()
            && !ScoreRule::DflCgrDiou.wants_bin_precisions()
    );
    let encoded = serde_json::to_string(&ScoreRule::DflCgrDiou).unwrap();
    assert_eq!(encoded, "\"dfl-cgr-diou\"");
    assert_eq!(serde_json::from_str::<ScoreRule>(&encoded).unwrap(), ScoreRule::DflCgrDiou);

    // Concentric duplicate (same center, rho = 0): DIoU == IoU, so scores match `dfl_cgr_scores` identically.
    let conc = [b(0., 0., 100., 100.), b(8., 8., 92., 92.)];
    let cgr_conc =
        dfl_cgr_scores(&[0, 1], &conc, &conc, &[0.9, 0.5], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    let diou_conc =
        dfl_cgr_diou_scores(&[0, 1], &conc, &conc, &[0.9, 0.5], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    assert_eq!(diou_conc, cgr_conc);

    // Adjacent overlapping same-class objects (e.g. crowded RBCs/pills): offset centers reduce false repulsion.
    let crowd = [b(0., 0., 100., 100.), b(35., 0., 135., 100.)];
    let cgr_crowd =
        dfl_cgr_scores(&[0, 1], &crowd, &crowd, &[0.9, 0.6], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    let diou_crowd =
        dfl_cgr_diou_scores(&[0, 1], &crowd, &crowd, &[0.9, 0.6], &[0, 0], Some(&[0, 1]), 0.78, None, None);
    assert_eq!(diou_crowd[0], cgr_crowd[0], "highest-scoring box receives no repulsion");
    assert!(
        diou_crowd[1] > cgr_crowd[1],
        "offset crowd neighbor should be penalized less: diou={} vs cgr={}",
        diou_crowd[1],
        cgr_crowd[1]
    );
    assert!(diou_crowd.iter().all(|s| s.is_finite() && *s > 0.0 && *s < 1.0));

    // Integration through `nms_detections` with SEBF + DflCgrDiou.
    let dets = [
        det(b(0., 0., 100., 100.), 0.90, 0),
        det(b(2., 1., 101., 99.), 0.80, 0),
        det(b(35., 0., 135., 100.), 0.60, 0),
    ];
    let cfg_cgr = NmsConfig {
        conf: 0.0,
        iou: 0.78,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflCgr,
        ..NmsConfig::default()
    };
    let cfg_diou = NmsConfig { score: ScoreRule::DflCgrDiou, ..cfg_cgr.clone() };
    let out_cgr = nms_detections(&dets, &cfg_cgr);
    let out_diou = nms_detections(&dets, &cfg_diou);
    assert_eq!(out_cgr.len(), 2);
    assert_eq!(out_diou.len(), 2);
    assert_eq!(out_diou[0].bbox, out_cgr[0].bbox);
    assert!(out_diou[1].score > out_cgr[1].score);
}

#[test]
fn prefilter_pathological_boundary_and_order_match_naive_bit_for_bit() {
    // Extreme dimensions force ordinary bounds. Verify the full accumulated
    // results, including the direct scan fallback for unordered thresholds.
    let mut boxes = vec![b(100.0, 100.0, 200.0, 200.0)];
    let dx_exact = 100.0f32 / 7.0;
    for delta in [-1e-5f32, 0.0, 1e-5] {
        let dx = dx_exact + delta;
        boxes.extend_from_slice(&[
            b(100.0 + dx, 100.0, 200.0 + dx, 200.0),
            b(100.0 - dx, 100.0, 200.0 - dx, 200.0),
            b(100.0, 100.0 + dx, 200.0, 200.0 + dx),
            b(100.0, 100.0 - dx, 200.0, 200.0 - dx),
            b(100.0, 100.0, 175.0 + delta * 10.0, 200.0),
            b(100.0, 100.0, 100.0 + 400.0 / 3.0 + delta * 10.0, 200.0),
        ]);
    }
    for i in 0..96 {
        let (x, y) = ((i % 12) as f32 * 45.0, (i / 12) as f32 * 45.0);
        boxes.push(b(x, y, x + 36.0, y + 36.0));
    }
    boxes.extend_from_slice(&[
        b(1e20, 1e20, 1e20 + 1e14, 1e20 + 1e14),
        b(-1e20, -1e20, -1e20 + 1e14, -1e20 + 1e14),
        b(0.0, 0.0, 1e25, 1e25),
        b(0.0, 0.0, 1e-22, 1e-22),
        b(f32::NAN, 0.0, 10.0, 10.0),
        b(0.0, f32::INFINITY, 10.0, 10.0),
        b(50.0, 50.0, 10.0, 10.0),
        b(5.0, 5.0, 5.0, 9.0),
    ]);
    let n = boxes.len();
    let scores: Vec<f32> = (0..n)
        .map(|i| match i % 7 {
            0 => 0.999_999,
            1 => 1e-6,
            2 => 0.5,
            6 => 0.5,
            _ => 0.123_456 + (i % 5) as f32 * 0.13,
        })
        .collect();
    let classes = vec![0u32; n];
    let kept: Vec<usize> = (0..n).step_by(2).collect();
    let prec = |j: usize| [1.0 + j as f32 * 0.017, 0.7, 3.1, 0.25];

    let naive_fuse = |thr: f32| -> Vec<[u32; 4]> {
        kept.iter()
            .map(|&k| {
                let (bk, ba) = (boxes[k], boxes[k].area());
                let (mut acc, mut sum) = ([0f64; 4], [0f64; 4]);
                for j in 0..n {
                    let o = overlap(&bk, ba, &boxes[j]);
                    if o.is_nan() || o < thr {
                        continue;
                    }
                    let (s, p, x) = (scores[j] as f64, prec(j), boxes[j].to_array());
                    for e in 0..4 {
                        let wt = s * p[e] as f64;
                        if wt.is_finite() && wt > 0.0 && x[e].is_finite() {
                            acc[e] += wt * x[e] as f64;
                            sum[e] += wt;
                        }
                    }
                }
                let old = bk.to_array();
                std::array::from_fn(|e| {
                    (if sum[e] > 0.0 && sum[e].is_finite() && acc[e].is_finite() {
                        (acc[e] / sum[e]) as f32
                    } else {
                        old[e]
                    })
                    .to_bits()
                })
            })
            .collect()
    };

    for thr in [0.75f32, 0.10, 0.0, -0.5, 1.25, f32::NAN] {
        let got: Vec<[u32; 4]> = fuse_boxes(&kept, &boxes, &scores, &classes, false, thr, Some(&prec))
            .into_iter()
            .map(|x| x.to_array().map(f32::to_bits))
            .collect();
        assert_eq!(got, naive_fuse(thr), "fuse_boxes thr={thr}");
    }

    let naive_cons: Vec<u32> = kept
        .iter()
        .map(|&k| {
            if scores[k].is_nan() || scores[k] <= 0.0 {
                return scores[k].to_bits();
            }
            let (bk, s) = (boxes[k], scores[k] as f64);
            let mass: f64 = if bk.is_finite() {
                let ba = bk.area();
                (0..n)
                    .filter(|&j| {
                        (j == k || (overlap(&bk, ba, &boxes[j]) >= CONSENSUS_IOU && boxes[j].is_finite()))
                            && scores[j] > 0.0
                    })
                    .map(|j| scores[j] as f64)
                    .sum()
            } else {
                s
            };
            ((s * (mass / s).min(CONSENSUS_CAP).sqrt() / CONSENSUS_CAP.sqrt()) as f32).to_bits()
        })
        .collect();
    let got_cons: Vec<u32> =
        consensus_scores(&kept, &boxes, &scores, &classes).into_iter().map(f32::to_bits).collect();
    assert_eq!(got_cons, naive_cons);
}

#[test]
fn inverse_owners_keep_input_order_class_membership_and_self() {
    let classes = [2, 2, 5, 2, 2, 2, 5, 5, 2];
    let keep = [3, 7, 4];
    let own = [0, 2, 1, 2, 2, 0, 0, u32::MAX, 9];
    for agnostic in [false, true] {
        let groups = Members::new(&keep, &classes, agnostic, &own);
        for (pos, &k) in keep.iter().enumerate() {
            let expected: Vec<_> = (0..own.len())
                .filter(|&j| j == k || (own[j] as usize == pos && (agnostic || classes[j] == classes[k])))
                .collect();
            assert_eq!(groups.of(pos, k).collect::<Vec<_>>(), expected);
        }
    }
}

#[test]
fn bands_preserve_all_eligible_pairs_in_order_across_class_and_word_boundaries() {
    // Interleaved classes, lengths 65, 65 and 64. Include equal boxes,
    // nested boxes, and horizontal and vertical shifts near a 3/4 IoU.
    let classes: Vec<_> = (0..194).map(|j| [u32::MAX, 1, 0][j % 3]).collect();
    let boxes: Vec<_> = (0..classes.len())
        .map(|j| {
            let x = ((j * 3) % 37) as f32 - 22.;
            let y = ((j * 5) % 41) as f32 - 12.;
            match j / 3 {
                0 | 1 => b(0., 0., 28., 28.),
                2 => b(4., 0., 32., 28.),
                3 => b(0., 4., 28., 32.),
                4 => b(0., 0., 28., 21.),
                _ => b(x, y, x + (j % 11 + 2) as f32, y + (j % 19 + 3) as f32),
            }
        })
        .collect();
    let keep: Vec<_> = (0..boxes.len()).collect();
    for thr in [0.01, 0.1, 0.75f32.next_down(), 0.75, 0.75f32.next_up(), 1.] {
        let compact: Vec<_> = classes.iter().map(|&id| id.min(2)).collect();
        for (classes, agnostic) in [(&classes, false), (&compact, false), (&classes, true)] {
            let mut index = Buckets::new(&keep, &boxes, classes, agnostic, thr);
            let mut removed = false;
            for (k, bb) in boxes.iter().enumerate() {
                let eligible = |&j: &usize| {
                    (agnostic || classes[k] == classes[j]) && overlap(bb, bb.area(), &boxes[j]) >= thr
                };
                let hits = index.of(k);
                removed |= hits.len() < 64;
                assert!(hits.iter().all(|&j| agnostic || classes[j] == classes[k]));
                assert!(
                    hits.iter().copied().filter(eligible).eq(keep.iter().copied().filter(eligible)),
                    "box {k}, IoU {thr}"
                );
            }
            assert!(removed);
        }
    }
}

#[test]
fn blocked_repulsion_matches_sequential_ties_and_penalties_bit_for_bit() {
    // Deliberately make the first maximum in group order differ from the
    // lowest original index. Tied block leaders are often penalized.
    let boxes: Vec<_> = (0..205)
        .map(|i| {
            let x = (i % 17) as f32;
            let y = ((i * 9) % 23) as f32;
            b(x, y, x + 7., y + 8.)
        })
        .collect();
    for n in [2, 63, 64, 65, 95, 96, 127, 128, 193, 205] {
        let group: Vec<_> = (0..n).map(|i| 204 - i * 19 % 205).collect();
        for (psi, use_diou) in [(0., false), (DFL_CGR_PSI, false), (DFL_CGR_PSI, true)] {
            let mut z: Vec<_> = (0..boxes.len()).map(|i| (i % 3) as f64 * 0.1).collect();
            let mut actual = z.clone();
            repulse_group(&group, &boxes, &mut actual, DFL_CGR_GAMMA, psi, use_diou);
            let mut remain = group.clone();
            while remain.len() > 1 {
                let pos = (0..remain.len())
                    .max_by(|&i, &j| z[remain[i]].total_cmp(&z[remain[j]]).then(j.cmp(&i)))
                    .unwrap();
                let best = remain.remove(pos);
                let bb = &boxes[best];
                let gate = if psi > 0. { branch_safe_sigmoid(z[best]).powf(psi) } else { 1. };
                for &kp in &remain {
                    let cb = &boxes[kp];
                    let o = if use_diou {
                        diou_pos(bb, bb.area(), cb)
                    } else {
                        overlap(bb, bb.area(), cb) as f64
                    };
                    if o > 0. {
                        let o2 = o * o;
                        z[kp] += DFL_CGR_GAMMA * (1. - gate * (o2 * o2)).max(DFL_REPULSE_FLOOR).ln();
                    }
                }
            }
            assert!(
                z.iter().zip(actual).all(|(a, b)| a.to_bits() == b.to_bits()),
                "len {n}, psi {psi}, diou {use_diou}"
            );
        }
    }
}
