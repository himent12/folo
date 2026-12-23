//! Tests for centralized inference preset resolution, checkpoint-aware defaults, COCO-fit identity
//! propagation/invalidation, override precedence, and unsupported combination handling.

mod profile;

use folo_api::{InferencePreset, InferenceTask};
use folo_core::rng::Rng;
use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, FoloModel, HeadMode};
use folo_vision::nms::NmsKind;
use folo_vision::preset::{
    COCO_CLASSES, COCO_FIT_META_KEY, CheckpointProfile, CheckpointTier, FAST_IOU, MultiViewMode,
    PREDICT_CONF, PresetOverrides, RANK_IOU, VAL_CONF, is_coco_classes, propagate_coco_fit,
    resolve_inference,
};

pub(super) fn coco_names() -> Vec<String> {
    COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()
}

pub(super) fn coco_profile(arch: &str, family: &str, scale: &str) -> CheckpointProfile {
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
        coco_fit: true,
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

    // 4. Non-standard in_channels (e.g. 4-channel RGBD), non-3-stride pyramids, or reg_max < 2 never auto-enable COCO fits.
    let mut rgbd = coco_profile("folo2-n", "folo2", "n");
    rgbd.in_channels = 4;
    let rgbd_acc =
        resolve_inference(&rgbd, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (rgbd_acc.tier, rgbd_acc.score, rgbd_acc.refine_edges),
        (CheckpointTier::CustomO2m, ScoreRule::DflLoop, false)
    );
    let err = resolve_inference(
        &rgbd,
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &PresetOverrides { refine_edges: Some(true), ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains("3-channel RGB"), "{err}");

    // 5. NonStandard (`reg_max < 2`) takes precedence even if `has_iou_head` is set, and never runs DFL fusion/rescoring.
    let mut non_std = coco_profile("folo2-n", "folo2", "n");
    non_std.reg_max = 1;
    non_std.has_iou_head = true;
    let ns_bal =
        resolve_inference(&non_std, Some(InferencePreset::Balanced), InferenceTask::Predict, &ov).unwrap();
    let ns_acc =
        resolve_inference(&non_std, Some(InferencePreset::Accurate), InferenceTask::Predict, &ov).unwrap();
    assert_eq!(
        (ns_bal.tier, ns_bal.fusion, ns_bal.score, ns_bal.refine_edges),
        (CheckpointTier::NonStandard, BoxFusion::None, ScoreRule::None, false)
    );
    assert!(ns_acc.same_execution_as(&ns_bal));
    assert!(ns_acc.notes[0].contains("not auto-enabled"), "{}", ns_acc.notes[0]);

    // 6. Custom fine-tuned model retaining all 80 COCO class names WITHOUT `coco_fit` must stay in `CustomO2m`.
    let mut custom_80_coco_names = coco_profile("folo-n", "folo", "n");
    custom_80_coco_names.coco_fit = false;
    let ft_bal = resolve_inference(
        &custom_80_coco_names,
        Some(InferencePreset::Balanced),
        InferenceTask::Predict,
        &ov,
    )
    .unwrap();
    let ft_acc = resolve_inference(
        &custom_80_coco_names,
        Some(InferencePreset::Accurate),
        InferenceTask::Predict,
        &ov,
    )
    .unwrap();
    assert_eq!(
        (ft_bal.tier, ft_bal.fusion, ft_bal.score, ft_bal.iou, ft_bal.refine_edges),
        (CheckpointTier::CustomO2m, BoxFusion::Sebf, ScoreRule::None, FAST_IOU, false)
    );
    assert_eq!(
        (ft_acc.tier, ft_acc.fusion, ft_acc.score, ft_acc.iou, ft_acc.refine_edges),
        (CheckpointTier::CustomO2m, BoxFusion::Sebf, ScoreRule::DflLoop, RANK_IOU, false)
    );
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

    // Explicit Soft-NMS + fusion=None + score=None (without pinning iou) must also reset iou from 0.78 to 0.70,
    // and Gaussian NMS sigma must be preserved in EffectiveInference::nms_sigma.
    let soft_explicit = resolve_inference(
        &coco,
        Some(InferencePreset::Balanced),
        InferenceTask::Predict,
        &PresetOverrides {
            nms_kind: Some(NmsKind::SoftGaussian { sigma: 0.4 }),
            fusion: Some(BoxFusion::None),
            score: Some(ScoreRule::None),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (soft_explicit.iou, soft_explicit.to_api().nms_kind.as_str(), soft_explicit.to_api().nms_sigma),
        (FAST_IOU, "soft_gaussian", Some(0.4))
    );
    let mat_gauss = resolve_inference(
        &coco,
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &PresetOverrides { nms_kind: Some(NmsKind::MatrixGaussian { sigma: 0.6 }), ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (mat_gauss.to_api().nms_kind.as_str(), mat_gauss.to_api().nms_sigma),
        ("matrix_gaussian", Some(0.6))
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

    // Unknown preset/task and numeric/config validation boundaries fail cleanly.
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
    for bad_ov in [
        PresetOverrides { conf: Some(f32::NAN), ..Default::default() },
        PresetOverrides { iou: Some(f32::INFINITY), ..Default::default() },
        PresetOverrides { fusion_iou: Some(-0.1), ..Default::default() },
        PresetOverrides { iou_alpha: Some(1.0), ..Default::default() },
        PresetOverrides { iou_alpha: Some(f32::NAN), ..Default::default() },
        PresetOverrides { max_det: Some(0), ..Default::default() },
        PresetOverrides { imgsz: Some(650), ..Default::default() },
    ] {
        assert!(
            resolve_inference(&coco, Some(InferencePreset::Fast), InferenceTask::Predict, &bad_ov).is_err()
        );
    }
}

#[test]
fn detector_and_metadata_profiles_agree_across_v1_v2_coco_and_custom() {
    // 1. Fresh/fine-tuned 80-class COCO-named model without `coco_fit` stays `CustomO2m` (never blindly `CocoO2m`).
    let mut v1 = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(7)).unwrap();
    v1.set_classes(coco_names()).unwrap();
    v1.set_imgsz(640);
    let mut d1 = Detector::from(v1);
    let p_unmarked = d1.checkpoint_profile();
    let p_unmarked_meta = CheckpointProfile::from_metadata(&d1.metadata().unwrap());
    assert_eq!(p_unmarked, p_unmarked_meta);
    assert!(p_unmarked.is_coco_classes && !p_unmarked.coco_fit && is_coco_classes(d1.classes()));
    assert_eq!(p_unmarked.tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    // 2. Explicit `coco_fit` metadata round-trips through `Detector::metadata()`, `.folo` save/load, and `from_file`,
    //    while transfer-loading or in-place loads update/clear `coco_fit` atomically.
    d1.set_coco_fit(true);
    let p_det = d1.checkpoint_profile();
    let meta_fit = d1.metadata().unwrap();
    let p_meta = CheckpointProfile::from_metadata(&meta_fit);
    assert_eq!(p_det, p_meta);
    assert_eq!(meta_fit.extra.get(COCO_FIT_META_KEY).map(String::as_str), Some("true"));
    assert_eq!(p_det.tier_for(HeadMode::O2m), CheckpointTier::CocoO2m);

    let dir = TestDir::new("presets-coco-fit");
    let coco_path = dir.path().join("coco_marked.folo");
    d1.as_v1().unwrap().save(&coco_path).unwrap();
    let coco_file = ModelFile::open(&coco_path).unwrap();
    assert_eq!(CheckpointProfile::from_file(&coco_file).tier_for(HeadMode::O2m), CheckpointTier::CocoO2m);
    let loaded = Detector::from_file(&coco_file, Purpose::Inference).unwrap().0;
    assert!(
        loaded.coco_fit() && loaded.checkpoint_profile().tier_for(HeadMode::O2m) == CheckpointTier::CocoO2m
    );

    // Save an unmarked 80-class model and verify:
    // (a) transfer-loading it into an ALREADY `coco_fit = true` unfused model clears `coco_fit` (and saved metadata),
    // (b) strict inference loading of `coco_file` into an unmarked model adopts `coco_fit = true`,
    // (c) strict training loading clears `coco_fit = false`.
    let mut unmarked_v1 =
        FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(12)).unwrap();
    unmarked_v1.set_classes(coco_names()).unwrap();
    let unmarked_path = dir.path().join("custom_80.folo");
    unmarked_v1.save(&unmarked_path).unwrap();
    let unmarked_file = ModelFile::open(&unmarked_path).unwrap();

    loaded.transfer_from(&unmarked_file).unwrap();
    assert!(!loaded.coco_fit(), "in-place transfer_from must clear stale coco_fit");
    assert_eq!(loaded.checkpoint_profile().tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);
    assert!(!loaded.metadata().unwrap().extra.contains_key(COCO_FIT_META_KEY));

    unmarked_v1.load(&coco_file, LoadOptions::strict(Purpose::Inference)).unwrap();
    assert!(unmarked_v1.coco_fit(), "in-place strict inference load must adopt coco_fit");

    unmarked_v1.load(&coco_file, LoadOptions::strict(Purpose::Training)).unwrap();
    assert!(!unmarked_v1.coco_fit(), "strict training load must clear coco_fit");

    let mut fresh = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(8)).unwrap();
    fresh.set_classes(coco_names()).unwrap();
    fresh.transfer_from(&coco_file).unwrap();
    assert!(!fresh.coco_fit());
    assert_eq!(Detector::from(fresh).checkpoint_profile().tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    // Derived export metadata preserves `folo.coco_fit` for verified files, never grants it to unmarked files,
    // and strips stale/whitespace-padded `folo.coco_fit = " true "` when deriving from unmarked files.
    let mut derived_ok = coco_file.metadata().clone();
    derived_ok.extra.remove(COCO_FIT_META_KEY);
    propagate_coco_fit(&coco_file, &mut derived_ok);
    assert_eq!(derived_ok.extra.get(COCO_FIT_META_KEY).map(String::as_str), Some("true"));

    let mut derived_custom = unmarked_file.metadata().clone();
    derived_custom.extra.insert(COCO_FIT_META_KEY.into(), " true ".into());
    propagate_coco_fit(&unmarked_file, &mut derived_custom);
    assert!(!derived_custom.extra.contains_key(COCO_FIT_META_KEY));
    assert_eq!(
        CheckpointProfile::from_file(&unmarked_file).tier_for(HeadMode::O2m),
        CheckpointTier::CustomO2m
    );

    // 3. Reordered labels or non-3-stride pyramid stay `CustomO2m` even when `folo.coco_fit = "true"` is set.
    let mut bad_order = coco_names();
    bad_order.swap(0, 1);
    let mut meta_reordered =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 80).unwrap(), bad_order, 640).unwrap();
    meta_reordered.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
    assert_eq!(
        CheckpointProfile::from_metadata(&meta_reordered).tier_for(HeadMode::O2m),
        CheckpointTier::CustomO2m
    );

    let mut meta_4stride =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 80).unwrap(), coco_names(), 640).unwrap();
    meta_4stride.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
    meta_4stride.config.strides = vec![4, 8, 16, 32];
    let p_4stride = CheckpointProfile::from_metadata(&meta_4stride);
    assert_eq!(p_4stride.strides, [0, 0, 0]);
    assert_eq!(p_4stride.tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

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

    // Check Metadata (with explicit `folo.coco_fit = "true"`) -> EffectiveInference wire round-trip.
    let mut meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("s", 80).unwrap(), coco_names(), 640).unwrap();
    meta.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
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
        (rt.fusion.as_str(), rt.score.as_str(), rt.iou, rt.refine_edges, rt.nms_sigma),
        ("sebf", "dfl-rank", RANK_IOU, true, None)
    );
}
