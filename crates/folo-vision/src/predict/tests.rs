use super::*;
use crate::model::ModelConfig;

#[test]
fn detailed_timing_defaults_false_and_toggles() {
    let model = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
    let mut pred = Predictor::new(model, PredictConfig { imgsz: 64, ..PredictConfig::default() }).unwrap();
    assert!(!pred.detailed_timing());
    let img = Image::new(64, 48, [120, 80, 40]);
    let p0 = pred.predict(&img).unwrap();
    pred.set_detailed_timing(true);
    assert!(pred.detailed_timing());
    let p1 = pred.predict(&img).unwrap();
    let pred2 = pred.with_detailed_timing(false);
    assert!(!pred2.detailed_timing() && p0.detections == p1.detections);
    assert!(p0.timing.total_ms >= 0.0 && p1.timing.total_ms >= 0.0);
}

#[test]
fn predict_config_validates_iou_alpha_and_nms_kind_and_runs_v2_iou_head() {
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config};
    use crate::nms::NmsKind;

    let def = PredictConfig::default();
    assert_eq!((def.iou_alpha, def.nms_kind), (DEFAULT_IOU_FUSION_ALPHA, NmsKind::Standard));
    assert!(!def.tta_hflip);
    let back: PredictConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(back, def);

    for bad_alpha in [-0.01, 1.0, 1.01, f32::NAN, f32::INFINITY] {
        let cfg = PredictConfig { iou_alpha: bad_alpha, ..def.clone() };
        assert!(matches!(cfg.validate(), Err(Error::Config(_))), "alpha={bad_alpha}");
    }
    for bad_sigma in [0.0, -0.5, f32::NAN, f32::INFINITY] {
        for nms_kind in
            [NmsKind::SoftGaussian { sigma: bad_sigma }, NmsKind::MatrixGaussian { sigma: bad_sigma }]
        {
            let cfg = PredictConfig { nms_kind, ..def.clone() };
            assert!(matches!(cfg.validate(), Err(Error::Config(_))));
        }
    }
    for nms_kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
        assert!(matches!(
            (PredictConfig { nms_kind, score: ScoreRule::DflCgr, ..def.clone() }).validate(),
            Err(Error::Config(_))
        ));
        assert!(matches!(
            (PredictConfig { nms_kind, fusion: BoxFusion::Sebf, ..def.clone() }).validate(),
            Err(Error::Config(_))
        ));
    }

    // FOLO v2 with `iou_head = true`: `iou_alpha` controls fusion between class and IoU logits.
    let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
    v2_cfg.iou_head = true;
    let model = FoloV2Model::new(v2_cfg).unwrap();
    // Bias `iou_out` strongly positive so `sigmoid(iou_raw) ~= 0.98`, cleanly separating alpha 0 / 0.5 / 1.0.
    {
        let _g = no_grad();
        for lv in &model.head.levels {
            if let Some(iou_out) = &lv.box_branch.iou_out
                && let Some(bias) = &iou_out.bias
            {
                bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    let opts = |alpha: f32, nms_kind| PredictConfig {
        imgsz: 64,
        conf: 0.0,
        max_det: 5,
        iou_alpha: alpha,
        nms_kind,
        ..def.clone()
    };
    let img = Image::new(64, 64, [110, 90, 70]);
    let mut pred = Predictor::new_v2(model, opts(0.0, NmsKind::Standard)).unwrap();
    let d0 = pred.predict(&img).unwrap().detections;
    pred.set_config(opts(0.5, NmsKind::Diou)).unwrap();
    let d5 = pred.predict(&img).unwrap().detections;
    pred.set_config(opts(0.9, NmsKind::SoftLinear)).unwrap();
    let d9 = pred.predict(&img).unwrap().detections;
    assert!(!d0.is_empty() && !d5.is_empty() && !d9.is_empty());
    assert!(
        d0[0].score < d5[0].score && d5[0].score < d9[0].score,
        "expected monotonic score increase with positive iou bias: a0={} a0.5={} a0.9={}",
        d0[0].score,
        d5[0].score,
        d9[0].score
    );
}

#[test]
fn tta_hflip_equivariance_single_and_pyramid_and_false_parity() {
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::tta::unflip_xyxy_h;

    let def = PredictConfig::default();
    assert!(!def.tta_hflip);
    let ser_def = serde_json::to_string(&def).unwrap();
    assert!(!ser_def.contains("tta_hflip"), "default false must be omitted from JSON: {ser_def}");
    let on_cfg = PredictConfig { tta_hflip: true, ..def.clone() };
    assert_eq!(
        serde_json::from_str::<PredictConfig>(&serde_json::to_string(&on_cfg).unwrap()).unwrap(),
        on_cfg
    );

    // Horizontally asymmetric RGB image (128x96 -> exact zero horizontal padding on 64/96 canvases).
    let mut img = Image::new(128, 96, [0; 3]);
    for y in 0..96u32 {
        for x in 0..128u32 {
            img.set_pixel(
                x,
                y,
                [((x * 3 + y) % 256) as u8, ((x + y * 5) % 256) as u8, (((x * 7) ^ (y * 11)) % 256) as u8],
            );
        }
    }
    img.fill_rect(10, 14, 44, 58, [240, 35, 30]);
    img.fill_rect(18, 62, 38, 86, [30, 210, 245]);
    let mir = img.oriented(2);

    let model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap().fused_eval_clone().unwrap();
    let base_cfg = PredictConfig {
        imgsz: 64,
        conf: 0.0,
        max_det: 16,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..def
    };
    let pred_off = Predictor::new(model.fused_eval_clone().unwrap(), base_cfg.clone()).unwrap();
    let pred_on = Predictor::new(model, PredictConfig { tta_hflip: true, ..base_cfg }).unwrap();

    let assert_equivariant = |orig: &[Detection], flipped: &[Detection], tag: &str| {
        assert!(!orig.is_empty(), "{tag}: expected detections");
        assert_eq!(orig.len(), flipped.len(), "{tag}: count mismatch");
        // Verify scores are sorted non-increasing in both outputs and every unflipped detection
        // matches a unique original detection within 1e-4 (allowing tied-score order swaps).
        assert!(orig.windows(2).all(|w| w[0].score >= w[1].score), "{tag}: orig unsorted");
        assert!(flipped.windows(2).all(|w| w[0].score >= w[1].score), "{tag}: flipped unsorted");
        let unflipped: Vec<Detection> =
            flipped.iter().map(|d| Detection { bbox: unflip_xyxy_h(d.bbox, img.width), ..*d }).collect();
        let mut used = vec![false; unflipped.len()];
        for (i, a) in orig.iter().enumerate() {
            let found = unflipped.iter().enumerate().position(|(j, b)| {
                !used[j]
                    && a.class == b.class
                    && (a.score - b.score).abs() <= 1e-4
                    && a.bbox
                        .to_array()
                        .into_iter()
                        .zip(b.bbox.to_array())
                        .all(|(u, v)| (u - v).abs() <= 1e-4)
            });
            let Some(j) = found else {
                panic!("{tag}[{i}]: no equivariant match for {a:?} in {unflipped:?}");
            };
            used[j] = true;
        }
    };

    // Single-scale 2-view horizontal-flip equivariance (standard + refine_edges + batch parity).
    let s_orig = pred_on.predict(&img).unwrap();
    let s_mir = pred_on.predict(&mir).unwrap();
    assert_equivariant(&s_orig.detections, &s_mir.detections, "single-scale hflip");
    let s_batch = pred_on.predict_batch(&[img.clone(), mir.clone()]).unwrap();
    assert_eq!(s_batch[0].detections, s_orig.detections);
    assert_eq!(s_batch[1].detections, s_mir.detections);

    let e_orig = pred_on.predict_with_edges(&img, true).unwrap();
    let e_mir = pred_on.predict_with_edges(&mir, true).unwrap();
    assert_equivariant(&e_orig.detections, &e_mir.detections, "single-scale refine_edges hflip");

    // Multi-scale 8-view pyramid (4 scales x 2 flips) equivariance, both plain and refined.
    let sides = [64, 96, 64, 96];
    let p_orig = pred_on.predict_pyramid(&img, sides).unwrap();
    let p_mir = pred_on.predict_pyramid(&mir, sides).unwrap();
    assert_equivariant(&p_orig.detections, &p_mir.detections, "pyramid 8-view hflip");

    let rp_orig = pred_on.predict_refined_pyramid(&img, sides).unwrap();
    let rp_mir = pred_on.predict_refined_pyramid(&mir, sides).unwrap();
    assert_equivariant(&rp_orig.detections, &rp_mir.detections, "refined-pyramid 8-view hflip");
    let rp_batch = pred_on.predict_batch_refined_pyramid(&[img.clone(), mir.clone()], sides).unwrap();
    assert_eq!(rp_batch[0].detections, rp_orig.detections);
    assert_eq!(rp_batch[1].detections, rp_mir.detections);

    // `tta_hflip = false` bit-exact single-pass and 4-view parity (different from 2x flipped views).
    let off_single = pred_off.predict(&img).unwrap();
    assert_eq!(
        off_single.detections,
        pred_off.predict_batch(std::slice::from_ref(&img)).unwrap()[0].detections
    );
    assert_ne!(off_single.detections, s_orig.detections);
    let off_pyr = pred_off.predict_refined_pyramid(&img, sides).unwrap();
    assert_ne!(off_pyr.detections, rp_orig.detections);
}
