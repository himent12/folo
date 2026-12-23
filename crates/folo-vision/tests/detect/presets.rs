//! Tests for centralized inference preset resolution, checkpoint-aware defaults, override precedence,
//! unsupported combination handling, and automatic device/model latency-budget profiling.

use folo_api::{ImageSize, InferencePreset, InferenceTask};
use folo_core::rng::Rng;
use folo_data::Image;
use folo_nn::io::{FileKind, Metadata, ModelConfig};
use folo_vision::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, FoloModel, HeadMode};
use folo_vision::nms::NmsKind;
use folo_vision::preset::{
    COCO_CLASSES, CheckpointProfile, CheckpointTier, FAST_IOU, MultiViewMode, PREDICT_CONF, PresetOverrides,
    PresetTimingSamples, ProfileConfig, ProfileMeta, RANK_IOU, VAL_CONF, is_coco_classes, percentile,
    profile_predictor, recommend_profile, resolve_all_presets, resolve_inference, synthetic_probe_image,
};
use folo_vision::{PredictConfig, Predictor};

use super::common::{fused_v1, fused_v2};

fn coco_names() -> Vec<String> {
    COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()
}

fn coco_profile(arch: &str, family: &str, scale: &str) -> CheckpointProfile {
    CheckpointProfile {
        arch: arch.into(),
        family: family.into(),
        scale: scale.into(),
        default_head: HeadMode::O2m,
        has_o2o: false,
        has_iou_head: false,
        reg_max: 16,
        in_channels: 3,
        strides: [8, 16, 32],
        imgsz: 640,
        is_coco_classes: true,
        is_int8: false,
    }
}

#[test]
fn coco_o2m_presets_reconcile_benchmarks_without_conflating_predict_and_val() {
    let nano = coco_profile("folo-n", "folo", "n");
    let small = coco_profile("folo2-s", "folo2", "s");
    let ov = PresetOverrides::default();

    for profile in [&nano, &small] {
        // Fast: plain NMS (Nano 38.93 / Small 44.67 AP on COCO val2017)
        let pred_fast =
            resolve_inference(profile, Some(InferencePreset::Fast), InferenceTask::Predict, &ov).unwrap();
        let val_fast =
            resolve_inference(profile, Some(InferencePreset::Fast), InferenceTask::Val, &ov).unwrap();
        assert_eq!(
            (
                pred_fast.fusion,
                pred_fast.score,
                pred_fast.iou,
                pred_fast.refine_edges,
                pred_fast.conf,
                pred_fast.rect,
                pred_fast.multi_label
            ),
            (BoxFusion::None, ScoreRule::None, FAST_IOU, false, PREDICT_CONF, true, false)
        );
        assert_eq!(
            (
                val_fast.fusion,
                val_fast.score,
                val_fast.iou,
                val_fast.refine_edges,
                val_fast.conf,
                val_fast.rect,
                val_fast.multi_label
            ),
            (BoxFusion::None, ScoreRule::None, FAST_IOU, false, VAL_CONF, false, true)
        );

        // Balanced: SEBF + DFL-Rank at IoU 0.78, no edge refinement (Nano 40.14 / Small 45.58 AP)
        let pred_bal =
            resolve_inference(profile, Some(InferencePreset::Balanced), InferenceTask::Predict, &ov).unwrap();
        let val_bal =
            resolve_inference(profile, Some(InferencePreset::Balanced), InferenceTask::Val, &ov).unwrap();
        assert_eq!(
            (
                pred_bal.tier,
                pred_bal.fusion,
                pred_bal.fusion_iou,
                pred_bal.score,
                pred_bal.iou,
                pred_bal.refine_edges,
                pred_bal.conf,
                pred_bal.rect,
                pred_bal.multi_label
            ),
            (
                CheckpointTier::CocoO2m,
                BoxFusion::Sebf,
                FUSION_IOU,
                ScoreRule::DflRank,
                RANK_IOU,
                false,
                PREDICT_CONF,
                true,
                false
            )
        );
        assert_eq!(
            (
                val_bal.fusion,
                val_bal.score,
                val_bal.iou,
                val_bal.refine_edges,
                val_bal.conf,
                val_bal.rect,
                val_bal.multi_label
            ),
            (BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, false, VAL_CONF, false, true)
        );
        assert!(pred_bal.notes.is_empty() && val_bal.notes.is_empty());

        // Accurate: SEBF + DFL-Rank + RGB edge refinement (Nano 40.36 / Small 45.73 AP)
        let pred_acc =
            resolve_inference(profile, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
        let val_acc =
            resolve_inference(profile, Some(InferencePreset::Accurate), InferenceTask::Val, &ov).unwrap();
        assert_eq!(
            (
                pred_acc.fusion,
                pred_acc.score,
                pred_acc.iou,
                pred_acc.refine_edges,
                pred_acc.conf,
                pred_acc.rect,
                pred_acc.multi_label
            ),
            (BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, true, PREDICT_CONF, true, false)
        );
        assert_eq!(
            (
                val_acc.fusion,
                val_acc.score,
                val_acc.iou,
                val_acc.refine_edges,
                val_acc.conf,
                val_acc.rect,
                val_acc.multi_label
            ),
            (BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, true, VAL_CONF, false, true)
        );

        // Legacy (`preset = None`): preserves plain post-processing for reproducibility
        let legacy = resolve_inference(profile, None, InferenceTask::Val, &ov).unwrap();
        assert_eq!(legacy.preset, None);
        assert!(legacy.same_execution_as(&val_fast));
    }
}

#[test]
fn checkpoint_aware_resolution_never_applies_coco_fits_blindly_to_custom_o2o_or_iou_head() {
    let ov = PresetOverrides::default();

    // 1. Custom non-COCO o2m checkpoint: Balanced uses model-free SEBF (raw scores preserved),
    //    Accurate uses analytical SEBF + DFL-Loop; neither auto-enables COCO-fitted dfl-rank or refine_edges.
    let mut custom = coco_profile("folo-n", "folo", "n");
    custom.is_coco_classes = false;
    let c_fast =
        resolve_inference(&custom, Some(InferencePreset::Fast), InferenceTask::Predict, &ov).unwrap();
    let c_bal =
        resolve_inference(&custom, Some(InferencePreset::Balanced), InferenceTask::Predict, &ov).unwrap();
    let c_acc =
        resolve_inference(&custom, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (c_fast.tier, c_fast.fusion, c_fast.score, c_fast.iou, c_fast.refine_edges),
        (CheckpointTier::CustomO2m, BoxFusion::None, ScoreRule::None, FAST_IOU, false)
    );
    assert_eq!(
        (c_bal.tier, c_bal.fusion, c_bal.score, c_bal.iou, c_bal.refine_edges),
        (CheckpointTier::CustomO2m, BoxFusion::Sebf, ScoreRule::None, FAST_IOU, false)
    );
    assert_eq!(
        (c_acc.tier, c_acc.fusion, c_acc.score, c_acc.iou, c_acc.refine_edges),
        (CheckpointTier::CustomO2m, BoxFusion::Sebf, ScoreRule::DflLoop, RANK_IOU, false)
    );
    assert!(!c_bal.notes.is_empty() && !c_acc.notes.is_empty());

    // 2. FOLO v2 with native iou_head: preserves iou_head scoring, skips COCO-fitted dfl-rank & refine_edges.
    let mut iou_head = coco_profile("folo2-n", "folo2", "n");
    iou_head.has_iou_head = true;
    let i_bal =
        resolve_inference(&iou_head, Some(InferencePreset::Balanced), InferenceTask::Predict, &ov).unwrap();
    let i_acc =
        resolve_inference(&iou_head, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (i_bal.tier, i_bal.fusion, i_bal.score, i_bal.iou, i_bal.refine_edges, i_bal.iou_alpha),
        (
            CheckpointTier::IouHeadO2m,
            BoxFusion::Sebf,
            ScoreRule::None,
            FAST_IOU,
            false,
            DEFAULT_IOU_FUSION_ALPHA
        )
    );
    assert!(i_acc.same_execution_as(&i_bal));
    assert!(i_bal.notes[0].contains("iou_head") && i_acc.notes[0].contains("iou_head"));

    // 3. o2o (NMS-free) checkpoint: keeps top-k without NMS fusion/rescoring or auto refine_edges;
    //    explicitly switching `--head o2m` unlocks the COCO o2m tier cleanly.
    let mut o2o = coco_profile("folo-n", "folo", "n");
    o2o.default_head = HeadMode::O2o;
    o2o.has_o2o = true;
    let o_bal =
        resolve_inference(&o2o, Some(InferencePreset::Balanced), InferenceTask::Predict, &ov).unwrap();
    let o_acc =
        resolve_inference(&o2o, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (o_bal.tier, o_bal.head, o_bal.fusion, o_bal.score, o_bal.refine_edges),
        (CheckpointTier::O2o, HeadMode::O2o, BoxFusion::None, ScoreRule::None, false)
    );
    assert!(o_acc.same_execution_as(&o_bal));
    let o_as_o2m = resolve_inference(
        &o2o,
        Some(InferencePreset::Accurate),
        InferenceTask::Predict,
        &PresetOverrides { head: Some(HeadMode::O2m), ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (o_as_o2m.tier, o_as_o2m.head, o_as_o2m.fusion, o_as_o2m.score, o_as_o2m.refine_edges),
        (CheckpointTier::CocoO2m, HeadMode::O2m, BoxFusion::Sebf, ScoreRule::DflRank, true)
    );

    // 4. Non-standard in_channels (e.g. 4-channel RGBD) or non-16 reg_max never auto-enables COCO fits.
    let mut rgbd = coco_profile("folo2-n", "folo2", "n");
    rgbd.in_channels = 4;
    let rgbd_acc =
        resolve_inference(&rgbd, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (rgbd_acc.tier, rgbd_acc.score, rgbd_acc.refine_edges),
        (CheckpointTier::CustomO2m, ScoreRule::DflLoop, false)
    );
    // Explicit refine_edges on 4-channel model must fail clearly.
    let err = resolve_inference(
        &rgbd,
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &PresetOverrides { refine_edges: Some(true), ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains("3-channel RGB"), "{err}");
}

#[test]
fn explicit_overrides_win_and_unsupported_combinations_are_handled_clearly() {
    let coco = coco_profile("folo-n", "folo", "n");

    // Accurate + TTA gracefully skips auto refine_edges with a note; explicit refine_edges + TTA fails.
    let acc_tta = resolve_inference(
        &coco,
        Some(InferencePreset::Accurate),
        InferenceTask::Predict,
        &PresetOverrides { multi_view: MultiViewMode::Tta, ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (acc_tta.fusion, acc_tta.score, acc_tta.refine_edges),
        (BoxFusion::Sebf, ScoreRule::DflRank, false)
    );
    assert!(acc_tta.notes.iter().any(|n| n.contains("TTA")));

    let bad_tta_edges = resolve_inference(
        &coco,
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &PresetOverrides { refine_edges: Some(true), multi_view: MultiViewMode::Tta, ..Default::default() },
    )
    .unwrap_err();
    assert!(bad_tta_edges.to_string().contains("TTA"), "{bad_tta_edges}");

    // Explicit Soft-NMS override on Balanced clears preset SEBF + DFL-Rank cleanly with a note;
    // explicit Soft-NMS + explicit SEBF fails validation.
    let soft = resolve_inference(
        &coco,
        Some(InferencePreset::Balanced),
        InferenceTask::Predict,
        &PresetOverrides { nms_kind: Some(NmsKind::SoftLinear), ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (soft.nms_kind, soft.fusion, soft.score, soft.iou),
        (NmsKind::SoftLinear, BoxFusion::None, ScoreRule::None, FAST_IOU)
    );
    assert!(soft.notes.iter().any(|n| n.contains("soft/matrix NMS")));
    assert!(
        resolve_inference(
            &coco,
            Some(InferencePreset::Balanced),
            InferenceTask::Predict,
            &PresetOverrides {
                nms_kind: Some(NmsKind::SoftLinear),
                fusion: Some(BoxFusion::Sebf),
                ..Default::default()
            },
        )
        .is_err()
    );

    // Explicit `score = None` on Balanced without `--iou` drops preset IoU 0.78 back to 0.70;
    // explicit `score = None` WITH explicit `iou = 0.78` honors both.
    let score_off = resolve_inference(
        &coco,
        Some(InferencePreset::Balanced),
        InferenceTask::Val,
        &PresetOverrides { score: Some(ScoreRule::None), ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (score_off.fusion, score_off.score, score_off.iou),
        (BoxFusion::Sebf, ScoreRule::None, FAST_IOU)
    );
    assert!(score_off.overrides.contains(&"score".to_string()));

    let score_off_keep_iou = resolve_inference(
        &coco,
        Some(InferencePreset::Balanced),
        InferenceTask::Val,
        &PresetOverrides { score: Some(ScoreRule::None), iou: Some(0.78), ..Default::default() },
    )
    .unwrap();
    assert_eq!((score_off_keep_iou.score, score_off_keep_iou.iou), (ScoreRule::None, 0.78));

    // Explicit `head = o2o` on an o2m-only model fails clearly.
    assert!(
        resolve_inference(
            &coco,
            Some(InferencePreset::Balanced),
            InferenceTask::Predict,
            &PresetOverrides { head: Some(HeadMode::O2o), ..Default::default() },
        )
        .is_err()
    );

    // Unknown preset/task fail cleanly.
    assert!(
        resolve_inference(&coco, Some(InferencePreset::Unknown), InferenceTask::Predict, &Default::default())
            .is_err()
    );
    assert!(
        resolve_inference(
            &coco,
            Some(InferencePreset::Balanced),
            InferenceTask::Unknown,
            &Default::default()
        )
        .is_err()
    );
}

#[test]
fn detector_and_metadata_profiles_agree_across_v1_v2_coco_and_custom() {
    let mut v1 = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(7)).unwrap();
    v1.set_classes(coco_names()).unwrap();
    v1.set_imgsz(640);
    let d1 = Detector::from(v1);
    let p_det = d1.checkpoint_profile();
    let p_meta = CheckpointProfile::from_metadata(&d1.metadata().unwrap());
    assert_eq!(p_det, p_meta);
    assert!(p_det.is_coco_classes && is_coco_classes(d1.classes()));
    assert_eq!(p_det.tier_for(HeadMode::O2m), CheckpointTier::CocoO2m);

    // Non-COCO 80-class model must NOT match COCO classes.
    let mut custom80: Vec<String> = (0..80).map(|i| format!("part_{i}")).collect();
    assert!(!is_coco_classes(&custom80));
    custom80[0] = "person".into();
    assert!(!is_coco_classes(&custom80));

    // FOLO v2 with iou_head and o2o.
    let v2_cfg = FoloV2Config::new("n", 4).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    let v2 = FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(9)).unwrap();
    let d2 = Detector::from(v2);
    let p2_det = d2.checkpoint_profile();
    let p2_meta = CheckpointProfile::from_metadata(&d2.metadata().unwrap());
    assert_eq!(p2_det, p2_meta);
    assert_eq!(
        (p2_det.family.as_str(), p2_det.has_o2o, p2_det.has_iou_head, p2_det.default_head),
        ("folo2", true, true, HeadMode::O2o)
    );

    // Check Metadata -> EffectiveInference wire round-trip.
    let meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("s", 80).unwrap(), coco_names(), 640).unwrap();
    let resolved = resolve_inference(
        &CheckpointProfile::from_metadata(&meta),
        Some(InferencePreset::Accurate),
        InferenceTask::Predict,
        &PresetOverrides::default(),
    )
    .unwrap();
    let api = resolved.to_api();
    let rt: folo_api::EffectiveInference =
        serde_json::from_str(&serde_json::to_string(&api).unwrap()).unwrap();
    assert_eq!(rt, api);
    assert_eq!(
        (rt.fusion.as_str(), rt.score.as_str(), rt.iou, rt.refine_edges),
        ("sebf", "dfl-rank", RANK_IOU, true)
    );
}

#[test]
fn recommend_profile_selects_highest_feasible_distinct_tier_and_honors_override() {
    let coco = coco_profile("folo-n", "folo", "n");
    let resolved = resolve_all_presets(&coco, InferenceTask::Predict, &PresetOverrides::default()).unwrap();
    let mk_samples = |preset, vals: &[f64]| {
        let mut s = PresetTimingSamples::with_capacity(preset, vals.len());
        for &v in vals {
            s.push(v, v * 0.1, v * 0.8, v * 0.1, 5);
        }
        s
    };
    let samples = [
        mk_samples(InferencePreset::Fast, &[10.0, 10.5, 11.0, 11.5, 12.0]), // median 11.0
        mk_samples(InferencePreset::Balanced, &[14.0, 14.5, 15.0, 15.5, 16.0]), // median 15.0
        mk_samples(InferencePreset::Accurate, &[19.0, 19.5, 20.0, 20.5, 21.0]), // median 20.0
    ];
    let meta = || ProfileMeta {
        model_id: Some("m_1".into()),
        arch: "folo-n".into(),
        device: "cpu".into(),
        precision: "f32".into(),
        task: InferenceTask::Predict,
        probe_size: [640, 480],
        probe_source: "synthetic".into(),
        warmup: 3,
        repeats: 5,
    };

    // Budget 25 ms -> Accurate feasible
    let r = recommend_profile(meta(), &resolved, &samples, Some(25.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Accurate, InferencePreset::Accurate, false, Some(true))
    );
    assert_eq!(r.probe_size, ImageSize { width: 640, height: 480 });
    assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-9);

    // Budget 16 ms -> Balanced feasible, Accurate exceeds
    let r = recommend_profile(meta(), &resolved, &samples, Some(16.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, Some(true))
    );

    // Budget 12 ms -> Fast feasible, Balanced exceeds
    let r = recommend_profile(meta(), &resolved, &samples, Some(12.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Fast, Some(true))
    );

    // Budget 5 ms -> none feasible, recommends Fast with meets_budget = Some(false)
    let r = recommend_profile(meta(), &resolved, &samples, Some(5.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Fast, Some(false))
    );

    // Override preserved independently of recommendation
    let r =
        recommend_profile(meta(), &resolved, &samples, Some(12.0), Some(InferencePreset::Accurate)).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Accurate, true, Some(true))
    );
    assert!(r.reason.contains("overridden to accurate"));

    // No budget -> recommends Balanced checkpoint default
    let r = recommend_profile(meta(), &resolved, &samples, None, None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, None)
    );

    // When Accurate == Balanced (e.g. iou_head), never recommends redundant Accurate over Balanced.
    let mut iou = coco_profile("folo2-n", "folo2", "n");
    iou.has_iou_head = true;
    let iou_res = resolve_all_presets(&iou, InferenceTask::Predict, &PresetOverrides::default()).unwrap();
    let r = recommend_profile(meta(), &iou_res, &samples, Some(25.0), None).unwrap();
    assert_eq!(r.recommended, InferencePreset::Balanced);
    assert!(r.reason.contains("identical"));

    // When Balanced == Fast (e.g. explicit fusion=none + score=none on COCO) but Accurate differs via refine_edges,
    // a budget that fits Fast/Balanced but not Accurate must cite Accurate exceeding budget, not Balanced.
    let eq_fb_res = resolve_all_presets(
        &coco,
        InferenceTask::Predict,
        &PresetOverrides {
            fusion: Some(BoxFusion::None),
            score: Some(ScoreRule::None),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(eq_fb_res[1].same_execution_as(&eq_fb_res[0]) && !eq_fb_res[2].same_execution_as(&eq_fb_res[1]));
    let eq_fb_samples = [
        mk_samples(InferencePreset::Fast, &[10.0, 10.0, 10.0]),
        mk_samples(InferencePreset::Balanced, &[10.0, 10.0, 10.0]),
        mk_samples(InferencePreset::Accurate, &[18.0, 18.0, 18.0]),
    ];
    let r = recommend_profile(meta(), &eq_fb_res, &eq_fb_samples, Some(12.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Fast, Some(true)));
    assert!(
        r.reason.contains("balanced uses identical settings") && r.reason.contains("accurate median"),
        "{}",
        r.reason
    );

    // Deterministic non-monotonic timings when no tier meets a sub-0.05 ms budget:
    // must pick the lowest measured distinct median (Balanced here), preserve explicit override,
    // and never format `0.0001` as a misleading `0.0 ms`.
    let nonmono = [
        mk_samples(InferencePreset::Fast, &[22.028, 22.028, 22.028]),
        mk_samples(InferencePreset::Balanced, &[18.831, 18.831, 18.831]),
        mk_samples(InferencePreset::Accurate, &[19.947, 19.947, 19.947]),
    ];
    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, false, Some(false))
    );
    assert!(
        r.reason.contains("(balanced, median 18.83 ms")
            && r.reason.contains("0.0001 ms budget")
            && !r.reason.contains("0.0 ms"),
        "{}",
        r.reason
    );

    // Explicit override still selects the requested tier on non-monotonic over-budget timings.
    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), Some(InferencePreset::Accurate))
        .unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Accurate, true, Some(false))
    );
    assert!(r.reason.contains("overridden to accurate"), "{}", r.reason);

    // Stable tie-break on identical lowest distinct medians (`Fast` before `Balanced`, `Balanced` before `Accurate`),
    // and non-distinct duplicate tiers (like `Accurate == Balanced` on `iou_head`) are never preferred over their canonical tier.
    let tied_fb = [
        mk_samples(InferencePreset::Fast, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[20.0, 20.0, 20.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &tied_fb, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Fast, Some(false)));

    let tied_ba = [
        mk_samples(InferencePreset::Fast, &[22.0, 22.0, 22.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[18.0, 18.0, 18.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &tied_ba, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Balanced, Some(false)));

    let acc_faster_on_iou = [
        mk_samples(InferencePreset::Fast, &[20.0, 20.0, 20.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[17.0, 17.0, 17.0]),
    ];
    let r = recommend_profile(meta(), &iou_res, &acc_faster_on_iou, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Balanced, Some(false)));
}

#[test]
fn profile_predictor_runs_end_to_end_and_restores_predictor_state() {
    let mut model = fused_v1("n", 3, HeadMode::O2m, 11, false);
    model.set_imgsz(64);
    let initial_cfg = PredictConfig { imgsz: 64, conf: 0.42, iou: 0.55, ..Default::default() };
    let mut predictor = Predictor::new(model, initial_cfg.clone()).unwrap();
    predictor.set_conf_inclusive(true);

    let probe = synthetic_probe_image(64, 48);
    assert_eq!((probe.width, probe.height, probe.data.len()), (64, 48, 64 * 48 * 3));

    let cfg = ProfileConfig {
        budget_ms: Some(10_000.0),
        warmup: Some(1),
        repeats: Some(2),
        overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
        ..Default::default()
    };
    let report = profile_predictor(&mut predictor, Some(&[probe]), &cfg).unwrap();
    assert_eq!(report.presets.len(), 3);
    assert_eq!(report.probe_source, "image");
    assert_eq!((report.warmup, report.repeats), (1, 2));
    assert_eq!(report.meets_budget, Some(true));
    assert_eq!(report.recommended, InferencePreset::Accurate);
    assert!(
        report.presets.iter().all(|e| e.median_ms > 0.0 && e.p90_ms >= e.median_ms && e.max_ms >= e.min_ms)
    );

    // Predictor state must be restored exactly (including `head: None` and `conf_inclusive: true`).
    assert_eq!(predictor.config(), &initial_cfg);
    assert!(predictor.conf_inclusive());

    // Also verify default synthetic probe on a FOLO v2 o2o model.
    let v2 = fused_v2(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o), 13, None);
    let mut pred_v2 = Predictor::new_v2(v2, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    let v2_report = profile_predictor(
        &mut pred_v2,
        None,
        &ProfileConfig {
            warmup: Some(1),
            repeats: Some(2),
            overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (v2_report.probe_source.as_str(), v2_report.recommended),
        ("synthetic", InferencePreset::Balanced)
    );
    assert!(v2_report.presets.iter().all(|e| e.effective.head == "o2o" && !e.effective.refine_edges));
    // Identical execution tiers share exact measurements with zero spurious noise skew.
    assert_eq!(v2_report.presets[0].median_ms.to_bits(), v2_report.presets[1].median_ms.to_bits());
    assert_eq!(v2_report.presets[1].median_ms.to_bits(), v2_report.presets[2].median_ms.to_bits());

    // Also verify task = Val profiling applies multi_label + square canvas + conf 0.001 and restores state.
    let val_report = profile_predictor(
        &mut predictor,
        Some(&[synthetic_probe_image(64, 48)]),
        &ProfileConfig {
            task: InferenceTask::Val,
            warmup: Some(1),
            repeats: Some(2),
            overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(val_report.task, InferenceTask::Val);
    assert!(val_report.presets.iter().all(|e| {
        e.effective.multi_label && !e.effective.rect && (e.effective.conf - VAL_CONF).abs() < 1e-6
    }));
    assert_eq!(predictor.config(), &initial_cfg);
    assert!(predictor.conf_inclusive());

    // Reject invalid profile configs upfront without mutating predictor.
    let bad = ProfileConfig { budget_ms: Some(-1.0), ..Default::default() };
    assert!(profile_predictor(&mut pred_v2, None, &bad).is_err());
    let empty: [Image; 0] = [];
    assert!(profile_predictor(&mut pred_v2, Some(&empty), &ProfileConfig::default()).is_err());
}
