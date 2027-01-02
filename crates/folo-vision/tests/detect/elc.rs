//! Tests for `--score elc`, `--score dfl-consensus`, and `--score dfl-repulse` (docs/MODEL.md §9.4).

use std::sync::Arc;

use crate::common::{det_bits, lazy_dets_v1, rand_img_tensor, shapes_cfg};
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
    CALIBRATED_PRE_CONF, DflInputs, NmsConfig, non_max_suppression, non_max_suppression_with_dfl,
    non_max_suppression_with_inputs,
};
use folo_vision::val::{ValConfig, validate};

fn b(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
    Xyxy::new(x1, y1, x2, y2)
}

fn nms_cfg(score: ScoreRule, iou: f32) -> NmsConfig {
    NmsConfig { conf: 0.001, iou, multi_label: true, score, ..Default::default() }
}

fn ref_sigmoid(z: f64) -> f64 {
    if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) }
}

fn ref_elc(s: f32, mass: f64) -> f32 {
    let sc = (s as f64).clamp(1e-6, 1.0 - 1e-6);
    ref_sigmoid((sc / (1.0 - sc)).ln() + ELC_ALPHA * ((mass / s as f64).clamp(1.0, ELC_CAP) / ELC_R_REF).ln())
        as f32
}

fn assert_safe_quartet(out: &[f32]) {
    assert!(
        out[0].is_finite()
            && out[0] > 0.99
            && out[0] <= 1.0
            && out[1].is_finite()
            && (0.0..1.0).contains(&out[1])
            && out[1] > 0.0
            && out[2].is_finite()
            && out[2] > 0.0
            && out[3] == 0.0
    );
}

#[test]
fn elc_dfl_consensus_and_repulse_math_safety_and_cpu_parity() {
    // 1. ELC & DFL-Consensus math, exclusive ownership, fallback, NaN/Inf safety
    let mut boxes = vec![
        b(0., 0., 10., 10.),
        b(0., 0., 10., 10.),
        b(100., 0., 110., 10.),
        b(100., 0., 110., 7.5),
        b(100., 0., 110., 7.),
    ];
    boxes.extend(std::iter::repeat_n(b(200., 0., 210., 10.), 13));
    let mut scores = vec![0.1f32; boxes.len()];
    scores[..5].copy_from_slice(&[0.8, 0.9, 0.6, 0.3, 0.5]);
    let mut classes = vec![0u32; boxes.len()];
    classes[1] = 1;
    let got = elc_scores(&[0, 2, 5], &boxes, &scores, &classes, None, 0.70);
    assert_eq!(
        got,
        [ref_elc(0.8, 0.8f32 as f64), ref_elc(0.6, 0.6f32 as f64 + 0.3f32 as f64), ref_elc(0.1, 1.3)]
    );
    let s_sharp = dfl_consensus_scores(&[0], &boxes, &scores, &classes, None, 0.70, Some(&|_| [10.0; 4]))[0];
    let s_spread = dfl_consensus_scores(&[0], &boxes, &scores, &classes, None, 0.70, Some(&|_| [1.0; 4]))[0];
    let sc = (0.8f32 as f64).clamp(1e-6, 1.0 - 1e-6);
    let want_sharp = ref_sigmoid(
        (sc / (1.0 - sc)).ln() + ELC_ALPHA * (1.0 / ELC_R_REF).ln()
            - DFL_CONSENSUS_BETA * (10.0f64.sqrt().recip() / DFL_CONSENSUS_SIG_REF).ln(),
    ) as f32;
    assert!((s_sharp - want_sharp).abs() < 1e-6 && s_sharp > got[0] && got[0] > s_spread);

    let ghost_b = [b(0., 0., 100., 100.), b(11., 0., 111., 100.), b(25., 0., 125., 100.)];
    let ghost_s = [0.90f32, 0.80, 0.30];
    let elc = non_max_suppression(&ghost_b, &ghost_s, 1, &nms_cfg(ScoreRule::Elc, 0.65));
    assert_eq!(
        (elc.len(), elc[0].score, elc[1].score),
        (2, ref_elc(0.90, 0.90f32 as f64 + 0.80f32 as f64), ref_elc(0.30, 0.30f32 as f64))
    );
    assert_eq!(
        non_max_suppression(&ghost_b, &ghost_s, 1, &nms_cfg(ScoreRule::DflConsensus, 0.70)),
        non_max_suppression(&ghost_b, &ghost_s, 1, &nms_cfg(ScoreRule::Elc, 0.70))
    );

    let bad_b = [b(0., 0., 10., 10.), b(f32::NAN, 0., 5., 10.), b(5., 5., 5., 9.), b(50., 50., 60., 60.)];
    assert_safe_quartet(&dfl_consensus_scores(
        &[0, 1, 2, 3],
        &bad_b,
        &[1.0, 0.8, 1e-8, 0.0],
        &[0; 4],
        None,
        0.70,
        Some(&|j| if j == 1 { [f32::NAN; 4] } else { [5.0; 4] }),
    ));
    let (mn, vn) = softmax_moments(&[f32::NAN; 16]);
    assert_eq!((bin_precision(mn, vn), side_precision(mn, vn, 8.0)), (0.0, 0.0));
    let cap1 = NmsConfig { conf: 0.0, max_candidates: 1, ..nms_cfg(ScoreRule::DflConsensus, 0.70) };
    let d1 = non_max_suppression_with_dfl(
        &[b(f32::NAN, 0., 10., 10.), b(0., 0., 20., 20.)],
        &[0.95, 0.50],
        None,
        Some(&[[0.; 4], [2.; 4]]),
        1,
        &cap1,
    );
    assert!(d1.len() == 1 && d1[0].bbox == b(0., 0., 20., 20.));
    let (m, v) = softmax_moments(&[
        -10., -2., 1.5, 2., -1., -5., -10., -10., -10., -10., -10., -10., -10., -10., -10., -10.,
    ]);
    assert!((bin_precision(m, v) - side_precision(m, v, 16.0) * 256.0).abs() / bin_precision(m, v) < 1e-6);

    // 2. DFL-Repulse math, chain invariance, entropy/agnostic/NaN safety
    let rboxes = [b(0., 0., 100., 100.), b(0., 0., 100., 80.), b(100. / 3., 0., 400. / 3., 100.)];
    let (rscores, rents, rstrides) = ([0.8f32, 0.4, 0.6], [0.8f32, 1.2, 1.5], [8.0f32, 16.0, 8.0]);
    let rgot = dfl_repulse_scores(
        &[0, 2],
        &rboxes,
        &[rboxes[0], rboxes[2]],
        &rscores,
        &[0; 3],
        None,
        0.75,
        Some(&|j| rents[j]),
        Some(&|j| rstrides[j]),
    );
    let (s0, s1, s2) = (0.8f32 as f64, 0.4f32 as f64, 0.6f32 as f64);
    let sq0 = s0 * s0.sqrt();
    let z0 = (s0 / (1.0 - s0)).ln()
        + DFL_REPULSE_ALPHA * (((sq0 + s1 * s1.sqrt()) / sq0).clamp(1.0, ELC_CAP) / DFL_REPULSE_R_REF).ln()
        - DFL_REPULSE_BETA
            * ((s0 * (0.8f32 as f64) + s1 * (1.2f32 as f64)) / (s0 + s1) - DFL_REPULSE_ENT_REF)
        + DFL_REPULSE_STRIDE_W * (s1 / (s0 + s1));
    let inter = (rboxes[0].x2.min(rboxes[2].x2) - rboxes[0].x1.max(rboxes[2].x1)).max(0.0) * 100.0;
    let z2 = (s2 / (1.0 - s2)).ln()
        + DFL_REPULSE_ALPHA * (1.0 / DFL_REPULSE_R_REF).ln()
        + DFL_REPULSE_GAMMA * (1.0 - ((inter / (20000.0 - inter)) as f64).powi(4)).max(1e-4).ln();
    assert!(
        (rgot[0] - ref_sigmoid(z0) as f32).abs() < 1e-6 && (rgot[1] - ref_sigmoid(z2) as f32).abs() < 1e-6
    );

    let chain = [b(0., 0., 100., 100.), b(20., 0., 120., 100.), b(40., 0., 140., 100.)];
    let chain_out =
        dfl_repulse_scores(&[0, 1, 2], &chain, &chain, &[0.90, 0.80, 0.78], &[0; 3], None, 0.75, None, None);
    let ac = [chain[0], chain[2]];
    let ac_out = dfl_repulse_scores(&[0, 1], &ac, &ac, &[0.90, 0.78], &[0, 0], None, 0.75, None, None);
    assert!(chain_out[2].to_bits() == ac_out[1].to_bits() && chain_out[2] > chain_out[1]);

    let cfg_rep = nms_cfg(ScoreRule::DflRepulse, 0.75);
    let run_rep = |ent| {
        non_max_suppression_with_inputs(
            &rboxes,
            &rscores,
            DflInputs { entropy: Some(&[ent; 3]), strides: Some(&rstrides), ..Default::default() },
            1,
            &cfg_rep,
        )
    };
    assert!(run_rep(0.2)[0].score > run_rep(2.7)[0].score);
    assert_safe_quartet(&dfl_repulse_scores(
        &[0, 1, 2, 3],
        &bad_b,
        &bad_b,
        &[1.0, 0.8, 1e-8, 0.0],
        &[0; 4],
        None,
        0.75,
        Some(&|_| f32::NAN),
        Some(&|_| -1.0),
    ));
    let mut row = vec![-100.0f32; 64];
    (0..4).for_each(|s| row[s * 16 + 3] = 50.0);
    assert!(
        dfl_entropy(&row, 16) < 1e-5
            && consensus_scores(&[0], &rboxes[..2], &rscores[..2], &[0, 0]).len() == 1
    );

    // 3. Bit-exact dense vs candidate-first CPU parity + validation determinism
    let mut model = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(31)).unwrap();
    {
        let _g = no_grad();
        for t in model.named_tensors() {
            if t.name.contains("cls.") && t.name.ends_with(".out.bias") {
                t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
            }
        }
    }
    model.fuse().unwrap();
    let x = rand_img_tensor(2, 128, 128, 32);
    for (fusion, score) in [
        (BoxFusion::None, ScoreRule::Consensus),
        (BoxFusion::Dfl, ScoreRule::Elc),
        (BoxFusion::Dfl, ScoreRule::DflConsensus),
        (BoxFusion::Dfl, ScoreRule::DflRepulse),
    ] {
        for conf in [0.05f32, 0.25] {
            let nms = NmsConfig { conf, iou: 0.70, max_det: 300, fusion, score, ..Default::default() };
            let raw = model.predict_raw(&x, &nms).unwrap();
            let (dense, lazy) = (raw.output.detections(&nms).unwrap(), lazy_dets_v1(&model, &x, &nms));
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
    let ds: Arc<dyn folo_data::Dataset> = Arc::new(
        SyntheticDataset::new(shapes_cfg(4, 0, 64, 7, &["circle", "square", "triangle"]), Split::Train)
            .unwrap(),
    );
    let mut vc = ValConfig { samples: 2, keep_detections: true, workers: 1, ..ValConfig::new(64, 2) };
    (vc.nms.fusion, vc.nms.score, vc.nms.conf) = (BoxFusion::Dfl, ScoreRule::DflConsensus, 0.05);
    let r1 = validate(&model, ds.clone(), &vc).unwrap();
    assert!(!r1.detections.is_empty() && r1.detections == validate(&model, ds, &vc).unwrap().detections);
}
