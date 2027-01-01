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
fn a_graph_for_a_camera_has_the_canvas_of_its_pictures() {
    use crate::export::onnx::graph_size;

    for (size, canvas) in [
        ([1280, 720], [640, 384]),
        ([720, 1280], [384, 640]),
        ([320, 180], [640, 384]),
        ([1001, 333], [640, 224]),
        ([1000, 1], [640, 32]),
        ([48, 48], [640, 640]),
    ] {
        let image = Image::new(size[0], size[1], [0; 3]);
        let used = compute_letterboxes(&[ImageView::from(&image)], true, [640; 2]).unwrap()[0].out;
        assert_eq!((graph_size(640, Some(size)), used), (canvas, canvas), "{size:?}");
    }
    assert_eq!(graph_size(96, None), [96, 96]);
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
    let model = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_iou_head(true)).unwrap();
    // Bias `iou_out` strongly positive so `sigmoid(iou_raw) ~= 0.98`, cleanly separating alpha 0 / 0.5 / 1.0.
    crate::test_util::set_v2_iou_bias(&model, 4.0);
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
    let [s0, s5, s9] =
        [(0.0, NmsKind::Standard), (0.5, NmsKind::Diou), (0.9, NmsKind::SoftLinear)].map(|(alpha, kind)| {
            pred.set_config(opts(alpha, kind)).unwrap();
            let dets = pred.predict(&img).unwrap().detections;
            assert!(!dets.is_empty());
            dets[0].score
        });
    assert!(s0 < s5 && s5 < s9, "expected monotonic score increase: a0={s0} a0.5={s5} a0.9={s9}");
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

    // Single-scale 2-view & multi-scale 8-view horizontal-flip equivariance + batch parity.
    let sides = [64, 96, 64, 96];
    let pair = [img.clone(), mir.clone()];
    let (s_orig, s_mir) = (pred_on.predict(&img).unwrap(), pred_on.predict(&mir).unwrap());
    assert_equivariant(&s_orig.detections, &s_mir.detections, "single-scale hflip");
    let s_batch = pred_on.predict_batch(&pair).unwrap();
    assert_eq!((&s_batch[0].detections, &s_batch[1].detections), (&s_orig.detections, &s_mir.detections));
    assert_equivariant(
        &pred_on.predict_with_edges(&img, true).unwrap().detections,
        &pred_on.predict_with_edges(&mir, true).unwrap().detections,
        "single-scale refine_edges hflip",
    );
    assert_equivariant(
        &pred_on.predict_pyramid(&img, sides).unwrap().detections,
        &pred_on.predict_pyramid(&mir, sides).unwrap().detections,
        "pyramid 8-view hflip",
    );
    let (rp_orig, rp_mir) = (
        pred_on.predict_refined_pyramid(&img, sides).unwrap(),
        pred_on.predict_refined_pyramid(&mir, sides).unwrap(),
    );
    assert_equivariant(&rp_orig.detections, &rp_mir.detections, "refined-pyramid 8-view hflip");
    let rp_batch = pred_on.predict_batch_refined_pyramid(&pair, sides).unwrap();
    assert_eq!((&rp_batch[0].detections, &rp_batch[1].detections), (&rp_orig.detections, &rp_mir.detections));

    // `tta_hflip = false` bit-exact single-pass and 4-view parity (different from 2x flipped views).
    let off_single = pred_off.predict(&img).unwrap();
    assert_eq!(
        off_single.detections,
        pred_off.predict_batch(std::slice::from_ref(&img)).unwrap()[0].detections
    );
    assert_ne!(off_single.detections, s_orig.detections);
    assert_ne!(pred_off.predict_refined_pyramid(&img, sides).unwrap().detections, rp_orig.detections);
}

#[test]
fn classes_and_agnostic_nms_apply_to_every_kind_of_view() {
    use crate::boxes::box_iou;
    use crate::{TileConfig, TtaConfig};

    let def = PredictConfig::default();
    let json = serde_json::to_string(&def).unwrap();
    assert!(!json.contains("\"classes\"") && !json.contains("\"agnostic\""), "{json}");
    let set = PredictConfig { classes: Some(vec![0, 2]), agnostic: true, ..def.clone() };
    assert_eq!(serde_json::from_str::<PredictConfig>(&serde_json::to_string(&set).unwrap()).unwrap(), set);
    assert!(set.nms().agnostic && set.nms().classes == set.classes);

    let model = ModelConfig::new("n", 3).unwrap();
    let model = FoloModel::with_rng(model, &mut folo_core::rng::Rng::seed(3)).unwrap();
    // Every box reaches one stride to each side, so boxes of different anchors stay below the NMS threshold.
    let mut one_stride = [-20.0f32; 64];
    (0..4).for_each(|side| one_stride[side * 16 + 1] = 20.0);
    let guard = folo_core::no_grad();
    for level in &model.head.levels {
        let bias = level.box_branch.out.bias.as_ref().unwrap();
        bias.copy_from(&folo_core::Tensor::from_vec(one_stride.to_vec(), [64]).unwrap()).unwrap();
    }
    drop(guard);
    let base = PredictConfig { imgsz: 64, conf: 0.0, ..def };
    let mut pred = Predictor::new(model, base.clone()).unwrap();
    // Each anchor then has the same box for every class.
    pred.set_multi_label(true);
    let mut img = Image::new(96, 80, [90, 120, 60]);
    img.fill_rect(10, 12, 50, 60, [240, 30, 20]);
    let sides = [64, 96, 64, 96];
    let views = |pred: &mut Predictor, cfg: &PredictConfig| {
        pred.set_config(PredictConfig { tta_hflip: true, ..cfg.clone() }).unwrap();
        let hflip = pred.predict(&img).unwrap();
        pred.set_config(cfg.clone()).unwrap();
        let tile = TileConfig {
            tile_width: 64,
            tile_height: 64,
            merge_metric: crate::TileMergeMetric::Iou,
            merge_threshold: cfg.iou,
            class_agnostic: cfg.agnostic,
            max_det: cfg.max_det,
            ..TileConfig::default()
        };
        let tta = TtaConfig { class_agnostic: cfg.agnostic, ..TtaConfig::default() };
        [
            ("single", pred.predict(&img).unwrap()),
            ("hflip", hflip),
            ("pyramid", pred.predict_pyramid(&img, sides).unwrap()),
            ("pair", pred.predict_adaptive_pair(&img, [64, 96, 128, 160]).unwrap().0),
            ("tile", pred.predict_tiled(&img, &tile).unwrap()),
            ("tta", pred.predict_tta(&img, &tta).unwrap()),
        ]
        .map(|(view, p)| (view, p.detections))
    };
    // Whether two boxes of different classes overlap by more than the NMS threshold.
    let rivals = |dets: &[Detection]| {
        dets.iter().enumerate().any(|(i, a)| {
            dets[i + 1..].iter().any(|b| a.class != b.class && box_iou(&a.bbox, &b.bbox) > base.iou)
        })
    };
    for (view, dets) in views(&mut pred, &base) {
        assert!(rivals(&dets), "{view}: the default keeps overlapping boxes of different classes");
    }
    for (view, dets) in views(&mut pred, &PredictConfig { agnostic: true, ..base.clone() }) {
        assert!(!dets.is_empty() && !rivals(&dets), "{view}: class-agnostic NMS removes them");
    }
    for class in 0..3 {
        for (view, dets) in views(&mut pred, &PredictConfig { classes: Some(vec![class]), ..base.clone() }) {
            assert!(!dets.is_empty() && dets.iter().all(|d| d.class == class), "{view}: only class {class}");
        }
    }
}
