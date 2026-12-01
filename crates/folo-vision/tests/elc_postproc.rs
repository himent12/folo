//! Tests for `--score elc`, `--score dfl-consensus`, and `--score dfl-repulse` (docs/MODEL.md §9.4):
//! hand-checked formulas, exclusive ghost-mass blocking, greedy sequential repulsion order, fallback,
//! class-local agnostic safety, NaN/extreme-score safety, determinism, and CPU candidate-first / val parity.

mod common;

use std::sync::Arc;

use common::{det_bits, lazy_dets_v1, rand_img_tensor, shapes_cfg};
use folo_core::no_grad;
use folo_core::rng::Rng;
use folo_data::Split;
use folo_data::synthetic::SyntheticDataset;
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::{bin_precision, dfl_entropy, side_precision, softmax_moments};
use folo_vision::fusion::{
    BoxFusion, DFL_CONSENSUS_BETA, DFL_CONSENSUS_SIG_REF, DFL_REPULSE_ALPHA, DFL_REPULSE_BETA,
    DFL_REPULSE_ENT_REF, DFL_REPULSE_GAMMA, DFL_REPULSE_R_REF, DFL_REPULSE_STRIDE_W, ELC_ALPHA, ELC_CAP,
    ELC_R_REF, ScoreRule, consensus_scores, dfl_consensus_scores, dfl_repulse_scores, elc_scores,
};
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::nms::{
    CALIBRATED_PRE_CONF, Detection, DflInputs, NmsConfig, nms_detections, non_max_suppression,
    non_max_suppression_with_dfl, non_max_suppression_with_inputs,
};
use folo_vision::val::{ValConfig, validate};

fn b(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
    Xyxy::new(x1, y1, x2, y2)
}

fn nms_cfg(score: ScoreRule, iou: f32) -> NmsConfig {
    NmsConfig { conf: 0.001, iou, multi_label: true, score, ..Default::default() }
}

fn ref_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

fn ref_elc(s: f32, mass: f64) -> f32 {
    let s64 = s as f64;
    let sc = s64.clamp(1e-6, 1.0 - 1e-6);
    ref_sigmoid((sc / (1.0 - sc)).ln() + ELC_ALPHA * ((mass / s64).clamp(1.0, ELC_CAP) / ELC_R_REF).ln())
        as f32
}

#[test]
fn hand_checked_elc_and_dfl_consensus() {
    let mut boxes = vec![
        b(0.0, 0.0, 10.0, 10.0),
        b(0.0, 0.0, 10.0, 10.0),
        b(100.0, 0.0, 110.0, 10.0),
        b(100.0, 0.0, 110.0, 7.5),
        b(100.0, 0.0, 110.0, 7.0),
    ];
    boxes.extend(std::iter::repeat_n(b(200.0, 0.0, 210.0, 10.0), 13));
    let mut scores = vec![0.1f32; boxes.len()];
    scores[..5].copy_from_slice(&[0.8, 0.9, 0.6, 0.3, 0.5]);
    let mut classes = vec![0u32; boxes.len()];
    classes[1] = 1;

    let got = elc_scores(&[0, 2, 5], &boxes, &scores, &classes, None, 0.70);
    assert_eq!(
        got,
        [ref_elc(0.8, 0.8f32 as f64), ref_elc(0.6, 0.6f32 as f64 + 0.3f32 as f64), ref_elc(0.1, 1.3f64)]
    );

    let s_sharp = dfl_consensus_scores(&[0], &boxes, &scores, &classes, None, 0.70, Some(&|_| [10.0; 4]))[0];
    let s_spread = dfl_consensus_scores(&[0], &boxes, &scores, &classes, None, 0.70, Some(&|_| [1.0; 4]))[0];
    let sc = (0.8f32 as f64).clamp(1e-6, 1.0 - 1e-6);
    let want_sharp = ref_sigmoid(
        (sc / (1.0 - sc)).ln() + ELC_ALPHA * (1.0 / ELC_R_REF).ln()
            - DFL_CONSENSUS_BETA * (10.0f64.sqrt().recip() / DFL_CONSENSUS_SIG_REF).ln(),
    ) as f32;
    assert!((s_sharp - want_sharp).abs() < 1e-6 && s_sharp > got[0] && got[0] > s_spread);
}

#[test]
fn exclusive_ownership_blocks_duplicate_ghost_mass() {
    let boxes = [b(0.0, 0.0, 100.0, 100.0), b(11.0, 0.0, 111.0, 100.0), b(25.0, 0.0, 125.0, 100.0)];
    let scores = [0.90f32, 0.80, 0.30];
    let ship = non_max_suppression(&boxes, &scores, 1, &nms_cfg(ScoreRule::Consensus, 0.65));
    assert!(ship.len() == 2 && ship[1].score > (0.30f32 as f64 / 10f64.sqrt()) as f32 * 1.5);

    let elc = non_max_suppression(&boxes, &scores, 1, &nms_cfg(ScoreRule::Elc, 0.65));
    assert_eq!(
        (elc.len(), elc[0].score, elc[1].score),
        (2, ref_elc(0.90, 0.90f32 as f64 + 0.80f32 as f64), ref_elc(0.30, 0.30f32 as f64))
    );
}

#[test]
fn dfl_consensus_falls_back_to_elc_without_bin_precisions() {
    let boxes = [b(0.0, 0.0, 40.0, 40.0), b(1.0, 1.0, 41.0, 41.0), b(100.0, 100.0, 140.0, 140.0)];
    let scores = [0.75f32, 0.55, 0.40];
    let (cfg_elc, cfg_dfl) = (nms_cfg(ScoreRule::Elc, 0.70), nms_cfg(ScoreRule::DflConsensus, 0.70));
    assert_eq!(
        non_max_suppression(&boxes, &scores, 1, &cfg_dfl),
        non_max_suppression(&boxes, &scores, 1, &cfg_elc)
    );
    let dets: Vec<_> =
        boxes.iter().zip(scores).map(|(&bbox, score)| Detection { bbox, score, class: 0 }).collect();
    assert_eq!(nms_detections(&dets, &cfg_dfl), nms_detections(&dets, &cfg_elc));
}

#[test]
fn agnostic_nms_keeps_elc_ownership_class_local() {
    let cfg = NmsConfig { agnostic: true, ..nms_cfg(ScoreRule::Elc, 0.70) };
    let want =
        non_max_suppression(&[b(0.0, 0.0, 50.0, 50.0), b(1.0, 0.0, 50.0, 50.0)], &[0.70, 0.50], 1, &cfg);
    let boxes_2c = [b(0.0, 0.0, 50.0, 50.0), b(1.0, 0.0, 50.0, 50.0), b(200.0, 200.0, 250.0, 250.0)];
    let got: Vec<_> = non_max_suppression(&boxes_2c, &[0.70, 0.60, 0.50, 0.0, 0.0, 0.95], 2, &cfg)
        .into_iter()
        .filter(|d| d.class == 0)
        .collect();
    assert_eq!(got, want);
}

#[test]
fn edge_cases_nan_safety_and_serde() {
    let boxes = [
        b(0.0, 0.0, 10.0, 10.0),
        b(f32::NAN, 0.0, 5.0, 10.0),
        b(5.0, 5.0, 5.0, 9.0),
        b(50.0, 50.0, 60.0, 60.0),
    ];
    let out = dfl_consensus_scores(
        &[0, 1, 2, 3],
        &boxes,
        &[1.0, 0.8, 1e-8, 0.0],
        &[0; 4],
        None,
        0.70,
        Some(&|j| if j == 1 { [f32::NAN; 4] } else { [5.0; 4] }),
    );
    assert!(
        out[0].is_finite()
            && out[0] > 0.99
            && out[0] <= 1.0
            && out[1].is_finite()
            && out[1] > 0.0
            && out[1] < 1.0
            && out[2].is_finite()
            && out[2] > 0.0
            && out[3] == 0.0
    );

    for rule in [ScoreRule::None, ScoreRule::Consensus] {
        assert_eq!(NmsConfig { conf: 0.25, score: rule, ..Default::default() }.candidate_conf(), 0.25);
    }
    for rule in [ScoreRule::Elc, ScoreRule::DflConsensus, ScoreRule::DflRepulse] {
        assert_eq!(
            NmsConfig { conf: 0.25, score: rule, ..Default::default() }.candidate_conf(),
            CALIBRATED_PRE_CONF
        );
        assert_eq!(NmsConfig { score: rule, ..NmsConfig::val() }.candidate_conf(), 0.001);
    }
    for (rule, s) in [
        (ScoreRule::None, "none"),
        (ScoreRule::Consensus, "consensus"),
        (ScoreRule::Elc, "elc"),
        (ScoreRule::DflConsensus, "dfl-consensus"),
        (ScoreRule::DflRepulse, "dfl-repulse"),
    ] {
        let json = serde_json::to_string(&rule).unwrap();
        assert_eq!(
            (rule.as_str(), json.as_str(), serde_json::from_str::<ScoreRule>(&json).unwrap()),
            (s, format!("\"{s}\"").as_str(), rule)
        );
    }

    let (m, v) = softmax_moments(&[
        -10.0, -2.0, 1.5, 2.0, -1.0, -5.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0,
        -10.0,
    ]);
    let (bp, sp) = (bin_precision(m, v), side_precision(m, v, 16.0));
    assert!((bp - sp * 256.0).abs() / bp < 1e-6);
}

#[test]
fn cpu_candidate_first_and_val_match_dense_bit_for_bit() {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(31)).unwrap();
    {
        let _g = no_grad();
        for t in m.named_tensors() {
            if t.name.contains("cls.") && t.name.ends_with(".out.bias") {
                t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
            }
        }
    }
    m.fuse().unwrap();
    let x = rand_img_tensor(2, 128, 128, 32);

    for fusion in [BoxFusion::None, BoxFusion::Dfl] {
        for score in [
            ScoreRule::None,
            ScoreRule::Consensus,
            ScoreRule::Elc,
            ScoreRule::DflConsensus,
            ScoreRule::DflRepulse,
        ] {
            for conf in [0.05f32, 0.25] {
                let nms = NmsConfig { conf, iou: 0.70, max_det: 300, fusion, score, ..Default::default() };
                let raw = m.predict_raw(&x, &nms).unwrap();
                let (dense, lazy) = (raw.output.detections(&nms).unwrap(), lazy_dets_v1(&m, &x, &nms));
                for i in 0..2 {
                    assert_eq!(
                        (det_bits(&dense[i]), det_bits(&lazy[i])),
                        (det_bits(&raw.images[i].detections), det_bits(&dense[i]))
                    );
                    if score.is_calibrated() && conf > CALIBRATED_PRE_CONF {
                        assert!(lazy[i].iter().all(|d| d.score > conf));
                    }
                }
            }
        }
    }

    let ds: Arc<dyn folo_data::Dataset> = Arc::new(
        SyntheticDataset::new(shapes_cfg(4, 0, 64, 7, &["circle", "square", "triangle"]), Split::Train)
            .unwrap(),
    );
    let mut vc = ValConfig { samples: 2, keep_detections: true, workers: 1, ..ValConfig::new(64, 2) };
    (vc.nms.fusion, vc.nms.score, vc.nms.conf) = (BoxFusion::Dfl, ScoreRule::DflConsensus, 0.05);
    let (r1, r2) = (validate(&m, ds.clone(), &vc).unwrap(), validate(&m, ds, &vc).unwrap());
    assert!(!r1.detections.is_empty() && r1.detections == r2.detections);

    let (boxes, sc, bp) =
        ([b(0.0, 0.0, 20.0, 20.0), b(1.0, 1.0, 21.0, 21.0)], [0.60f32, 0.40], [[10.0f32; 4]; 2]);
    let d_dfl = non_max_suppression_with_dfl(
        &boxes,
        &sc,
        None,
        Some(&bp),
        1,
        &nms_cfg(ScoreRule::DflConsensus, 0.70),
    );
    let d_elc = non_max_suppression_with_dfl(&boxes, &sc, None, None, 1, &nms_cfg(ScoreRule::Elc, 0.70));
    assert!(d_dfl[0].score > d_elc[0].score && consensus_scores(&[0], &boxes, &sc, &[0, 0]).len() == 1);
}

#[test]
fn elc_and_dfl_consensus_edge_case_regressions() {
    let (mn, vn) = softmax_moments(&[f32::NAN; 16]);
    assert_eq!((bin_precision(mn, vn), side_precision(mn, vn, 8.0)), (0.0, 0.0));
    let mut inf_logits = [0.0f32; 16];
    inf_logits[0] = f32::INFINITY;
    let (mi, vi) = softmax_moments(&inf_logits);
    assert_eq!(bin_precision(mi, vi), 0.0);

    let cfg_cap1 = NmsConfig { conf: 0.0, max_candidates: 1, ..nms_cfg(ScoreRule::DflConsensus, 0.70) };
    let dets = non_max_suppression_with_dfl(
        &[b(f32::NAN, 0.0, 10.0, 10.0), b(0.0, 0.0, 20.0, 20.0)],
        &[0.95, 0.50],
        None,
        Some(&[[0.0; 4], [2.0; 4]]),
        1,
        &cfg_cap1,
    );
    assert!(dets.len() == 1 && dets[0].bbox == b(0.0, 0.0, 20.0, 20.0));
    let dets_inf = non_max_suppression_with_dfl(
        &[b(5.0, 5.0, 25.0, 25.0), b(0.0, 0.0, 20.0, 20.0)],
        &[f32::INFINITY, 0.50],
        None,
        Some(&[[2.0; 4]; 2]),
        1,
        &cfg_cap1,
    );
    assert!(
        dets_inf.len() == 1 && dets_inf[0].bbox == b(0.0, 0.0, 20.0, 20.0) && dets_inf[0].score.is_finite()
    );

    let cluster_s =
        elc_scores(&[0], &[b(0.0, 0.0, 20.0, 20.0); 10], &[1e-15f32; 10], &[0u32; 10], None, 0.70)[0];
    let lone_s = elc_scores(&[0], &[b(0.0, 0.0, 20.0, 20.0)], &[1e-15f32], &[0u32], None, 0.70)[0];
    assert!(cluster_s > lone_s);

    let ag_boxes = [b(0.0, 0.0, 100.0, 100.0), b(5.0, 0.0, 105.0, 100.0), b(18.0, 0.0, 118.0, 100.0)];
    let out_ag = elc_scores(&[0, 2], &ag_boxes, &[0.90, 0.85, 0.30], &[1, 0, 0], None, 0.70);
    assert_eq!(out_ag[1].to_bits(), elc_scores(&[0], &[ag_boxes[2]], &[0.30], &[0], None, 0.70)[0].to_bits());
    assert!(
        !dfl_consensus_scores(
            &[0],
            &[b(0.0, 0.0, 20.0, 20.0), b(1.0, 1.0, 21.0, 21.0)],
            &[f32::INFINITY, 0.5],
            &[0, 0],
            None,
            0.70,
            None
        )[0]
        .is_nan()
    );
}

#[test]
fn hand_checked_dfl_repulse_and_greedy_order() {
    let boxes =
        [b(0.0, 0.0, 100.0, 100.0), b(0.0, 0.0, 100.0, 80.0), b(100.0 / 3.0, 0.0, 400.0 / 3.0, 100.0)];
    let (scores, ents, strides) = ([0.8f32, 0.4, 0.6], [0.8f32, 1.2, 1.5], [8.0f32, 16.0, 8.0]);
    let got = dfl_repulse_scores(
        &[0, 2],
        &boxes,
        &[boxes[0], boxes[2]],
        &scores,
        &[0; 3],
        None,
        0.75,
        Some(&|j| ents[j]),
        Some(&|j| strides[j]),
    );

    let (s0, s1, s2) = (0.8f32 as f64, 0.4f32 as f64, 0.6f32 as f64);
    let sq0 = s0 * s0.sqrt();
    let z0 = (s0 / (1.0 - s0)).ln()
        + DFL_REPULSE_ALPHA * (((sq0 + s1 * s1.sqrt()) / sq0).clamp(1.0, ELC_CAP) / DFL_REPULSE_R_REF).ln()
        - DFL_REPULSE_BETA
            * ((s0 * (0.8f32 as f64) + s1 * (1.2f32 as f64)) / (s0 + s1) - DFL_REPULSE_ENT_REF)
        + DFL_REPULSE_STRIDE_W * (s1 / (s0 + s1));
    let z2_init = (s2 / (1.0 - s2)).ln() + DFL_REPULSE_ALPHA * (1.0 / DFL_REPULSE_R_REF).ln();
    assert!(z0 > z2_init);
    let inter = (boxes[0].x2.min(boxes[2].x2) - boxes[0].x1.max(boxes[2].x1)).max(0.0) * 100.0;
    let z2 =
        z2_init + DFL_REPULSE_GAMMA * (1.0 - ((inter / (20000.0 - inter)) as f64).powi(4)).max(1e-4).ln();
    assert!((got[0] - ref_sigmoid(z0) as f32).abs() < 1e-6 && (got[1] - ref_sigmoid(z2) as f32).abs() < 1e-6);

    let chain = [b(0.0, 0.0, 100.0, 100.0), b(20.0, 0.0, 120.0, 100.0), b(40.0, 0.0, 140.0, 100.0)];
    let chain_out =
        dfl_repulse_scores(&[0, 1, 2], &chain, &chain, &[0.90, 0.80, 0.78], &[0; 3], None, 0.75, None, None);
    let ac_out = dfl_repulse_scores(
        &[0, 1],
        &[chain[0], chain[2]],
        &[chain[0], chain[2]],
        &[0.90, 0.78],
        &[0, 0],
        None,
        0.75,
        None,
        None,
    );
    assert!(chain_out[2].to_bits() == ac_out[1].to_bits() && chain_out[2] > chain_out[1]);

    let cfg_ag = NmsConfig { agnostic: true, ..nms_cfg(ScoreRule::DflRepulse, 0.75) };
    let pair = [b(0.0, 0.0, 100.0, 100.0), b(30.0, 0.0, 130.0, 100.0)];
    let (same_cls, diff_cls) = (
        non_max_suppression(&pair, &[0.8, 0.7], 1, &cfg_ag),
        non_max_suppression(&pair, &[0.8, 0.0, 0.0, 0.7], 2, &cfg_ag),
    );
    assert!(same_cls.len() == 2 && diff_cls.len() == 2 && diff_cls[1].score > same_cls[1].score + 0.01);

    let cfg_rep = nms_cfg(ScoreRule::DflRepulse, 0.75);
    let d_sharp = non_max_suppression_with_inputs(
        &boxes,
        &scores,
        DflInputs { entropy: Some(&[0.2; 3]), strides: Some(&strides), ..Default::default() },
        1,
        &cfg_rep,
    );
    let d_blur = non_max_suppression_with_inputs(
        &boxes,
        &scores,
        DflInputs { entropy: Some(&[2.7; 3]), strides: Some(&strides), ..Default::default() },
        1,
        &cfg_rep,
    );
    assert!(d_sharp[0].score > d_blur[0].score);

    let bad_boxes = [
        b(0.0, 0.0, 10.0, 10.0),
        b(f32::NAN, 0.0, 5.0, 10.0),
        b(5.0, 5.0, 5.0, 9.0),
        b(50.0, 50.0, 60.0, 60.0),
    ];
    let safe = dfl_repulse_scores(
        &[0, 1, 2, 3],
        &bad_boxes,
        &bad_boxes,
        &[1.0, 0.8, 1e-8, 0.0],
        &[0; 4],
        None,
        0.75,
        Some(&|_| f32::NAN),
        Some(&|_| -1.0),
    );
    assert!(
        safe[0].is_finite()
            && safe[0] > 0.99
            && safe[0] <= 1.0
            && safe[1].is_finite()
            && safe[1] > 0.0
            && safe[1] < 1.0
            && safe[2].is_finite()
            && safe[2] > 0.0
            && safe[3] == 0.0
    );

    let mut row = vec![-100.0f32; 64];
    for s in 0..4 {
        row[s * 16 + 3] = 50.0;
    }
    assert!(dfl_entropy(&row, 16) < 1e-5);
}
