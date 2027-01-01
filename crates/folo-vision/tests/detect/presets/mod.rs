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
    use InferencePreset::{Accurate, Balanced, Fast};
    use InferenceTask::{Predict, Val};
    let ov = PresetOverrides::default();
    for profile in [&nano, &small] {
        // COCO val2017 Nano/Small AP for plain NMS, ranked SEBF and RGB refinement.
        for (preset, fusion, score, iou, edges) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU, false), // 38.93 / 44.67
            (Balanced, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, false), // 40.14 / 45.58
            (Accurate, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, true), // 40.36 / 45.73
        ] {
            for (task, conf, rect, multi) in
                [(Predict, PREDICT_CONF, true, false), (Val, VAL_CONF, false, true)]
            {
                let r = resolve_inference(profile, Some(preset), task, &ov).unwrap();
                let case = format!("{} {preset:?} {task:?}", profile.arch);
                assert_eq!((r.fusion, r.score, r.iou, r.refine_edges), (fusion, score, iou, edges), "{case}");
                assert_eq!((r.conf, r.rect, r.multi_label), (conf, rect, multi), "{case}");
                if preset == Balanced {
                    assert_eq!((r.tier, r.fusion_iou), (CheckpointTier::CocoO2m, FUSION_IOU), "{case}");
                    assert!(r.notes.is_empty(), "{case}: {:?}", r.notes);
                }
                if (preset, task) == (Fast, Val) {
                    let legacy = resolve_inference(profile, None, Val, &ov).unwrap();
                    assert_eq!(legacy.preset, None);
                    assert!(legacy.same_execution_as(&r), "{case}");
                }
            }
        }
    }
}

#[test]
fn checkpoint_aware_resolution_never_applies_coco_fits_blindly_to_custom_o2o_or_iou_head() {
    use InferencePreset::{Accurate, Balanced, Fast};
    let predict = |profile: &CheckpointProfile, preset| {
        resolve_inference(profile, Some(preset), InferenceTask::Predict, &Default::default()).unwrap()
    };
    let tiers = |profile: &CheckpointProfile| [Balanced, Accurate].map(|preset| predict(profile, preset));

    // Either non-COCO classes or fine-tuning without coco_fit disables the COCO fits.
    let mut custom = coco_profile("folo-n", "folo", "n");
    custom.is_coco_classes = false;
    let mut fine_tuned = coco_profile("folo-n", "folo", "n");
    fine_tuned.coco_fit = false;
    for profile in [&custom, &fine_tuned] {
        for (preset, fusion, score, iou) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU),
            (Balanced, BoxFusion::Sebf, ScoreRule::None, FAST_IOU),
            (Accurate, BoxFusion::Sebf, ScoreRule::DflLoop, RANK_IOU),
        ] {
            let r = predict(profile, preset);
            assert_eq!(
                (r.tier, r.fusion, r.score, r.iou, r.refine_edges),
                (CheckpointTier::CustomO2m, fusion, score, iou, false),
                "{profile:?} {preset:?}"
            );
            // Only a model that `folo weights tables --coco-fit` accepts is told about the command.
            let names_command =
                r.notes.iter().any(|n| n.contains("folo weights tables FILE -o OUT --coco-fit"));
            assert_eq!(names_command, preset != Fast && profile.is_coco_classes, "{profile:?} {preset:?}");
            assert_eq!(r.notes.len(), usize::from(preset != Fast), "{profile:?} {preset:?}: {:?}", r.notes);
        }
    }

    // The note speaks of the preset's defaults, so it stays true when the rules are switched on by hand.
    let by_hand =
        PresetOverrides { score: Some(ScoreRule::DflRank), refine_edges: Some(true), ..Default::default() };
    for preset in [Balanced, Accurate] {
        let r = resolve_inference(&fine_tuned, Some(preset), InferenceTask::Predict, &by_hand).unwrap();
        assert_eq!((r.score, r.refine_edges), (ScoreRule::DflRank, true), "{preset:?}");
        let note = r.notes.iter().find(|n| n.contains("--coco-fit")).unwrap();
        assert!(note.contains(&format!("so by default the {} preset uses", preset.as_str())), "{note}");
    }

    // What the rules were not fitted on is named, and such a model keeps the notes without the command.
    assert!(fine_tuned.coco_mismatches().is_empty());
    type Edit = fn(&mut CheckpointProfile);
    let edits: [(&str, Edit); 5] = [
        ("80 COCO classes", |p| p.is_coco_classes = false),
        ("reg_max is 8", |p| p.reg_max = 8),
        ("strides", |p| p.strides = [4, 8, 16]),
        ("4 input channels", |p| p.in_channels = 4),
        ("iou_head", |p| p.has_iou_head = true),
    ];
    for (what, edit) in edits {
        let mut other = fine_tuned.clone();
        edit(&mut other);
        let found = other.coco_mismatches();
        assert!(found.len() == 1 && found[0].contains(what), "{what}: {found:?}");
        for r in tiers(&other) {
            assert!(
                !r.notes.is_empty() && r.notes.iter().all(|n| !n.contains("--coco-fit")),
                "{:?}",
                r.notes
            );
        }
    }

    // 2. FOLO v2 with native iou_head: preserves iou_head scoring, skips COCO-fitted dfl-rank & refine_edges.
    let mut iou_head = coco_profile("folo2-n", "folo2", "n");
    iou_head.has_iou_head = true;
    let [i_bal, i_acc] = tiers(&iou_head);
    assert_eq!(
        (i_bal.tier, i_bal.fusion, i_bal.score),
        (CheckpointTier::IouHeadO2m, BoxFusion::Sebf, ScoreRule::None)
    );
    assert_eq!((i_bal.iou, i_bal.refine_edges, i_bal.iou_alpha), (FAST_IOU, false, DEFAULT_IOU_FUSION_ALPHA));
    assert!(i_acc.same_execution_as(&i_bal));
    assert!(i_bal.notes[0].contains("iou_head") && i_acc.notes[0].contains("iou_head"));

    // 3. o2o (NMS-free) checkpoint: keeps top-k without NMS fusion/rescoring or auto refine_edges;
    //    explicitly switching `--head o2m` unlocks the COCO o2m tier cleanly.
    let mut o2o = coco_profile("folo-n", "folo", "n");
    o2o.default_head = HeadMode::O2o;
    o2o.has_o2o = true;
    let [o_bal, o_acc] = tiers(&o2o);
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
    let rgbd_acc = predict(&rgbd, Accurate);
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
    let [ns_bal, ns_acc] = tiers(&non_std);
    assert_eq!(
        (ns_bal.tier, ns_bal.fusion, ns_bal.score, ns_bal.refine_edges),
        (CheckpointTier::NonStandard, BoxFusion::None, ScoreRule::None, false)
    );
    assert!(ns_acc.same_execution_as(&ns_bal));
    assert!(ns_acc.notes[0].contains("not auto-enabled"), "{}", ns_acc.notes[0]);
}

#[test]
fn explicit_overrides_win_and_unsupported_combinations_are_handled_clearly() {
    let coco = coco_profile("folo-n", "folo", "n");
    use InferencePreset::{Accurate, Balanced, Fast};
    use InferenceTask::{Predict, Val};
    let resolve = |preset, task, ov| resolve_inference(&coco, Some(preset), task, &ov);
    // Accurate + TTA gracefully skips auto refine_edges with a note; explicit refine_edges + TTA fails.
    let tta = PresetOverrides { multi_view: MultiViewMode::Tta, ..Default::default() };
    let acc_tta = resolve(Accurate, Predict, tta.clone()).unwrap();
    assert_eq!(
        (acc_tta.fusion, acc_tta.score, acc_tta.refine_edges),
        (BoxFusion::Sebf, ScoreRule::DflRank, false)
    );
    assert!(acc_tta.notes.iter().any(|n| n.contains("TTA")));

    let bad_tta_edges =
        resolve(Fast, Predict, PresetOverrides { refine_edges: Some(true), ..tta }).unwrap_err();
    assert!(bad_tta_edges.to_string().contains("TTA"), "{bad_tta_edges}");

    // Explicit Soft-NMS override on Balanced clears preset SEBF + DFL-Rank cleanly with a note;
    // explicit Soft-NMS + explicit SEBF fails validation.
    let linear = PresetOverrides { nms_kind: Some(NmsKind::SoftLinear), ..Default::default() };
    let soft = resolve(Balanced, Predict, linear.clone()).unwrap();
    assert_eq!(
        (soft.nms_kind, soft.fusion, soft.score, soft.iou),
        (NmsKind::SoftLinear, BoxFusion::None, ScoreRule::None, FAST_IOU)
    );
    assert!(soft.notes.iter().any(|n| n.contains("soft/matrix NMS")));
    let explicit = PresetOverrides { fusion: Some(BoxFusion::Sebf), ..linear };
    assert!(resolve(Balanced, Predict, explicit).is_err());

    // Explicit Soft-NMS + fusion=None + score=None (without pinning iou) must also reset iou from 0.78 to 0.70,
    // and Gaussian NMS sigma must be preserved in EffectiveInference::nms_sigma.
    let soft = PresetOverrides {
        nms_kind: Some(NmsKind::SoftGaussian { sigma: 0.4 }),
        fusion: Some(BoxFusion::None),
        score: Some(ScoreRule::None),
        ..Default::default()
    };
    let matrix =
        PresetOverrides { nms_kind: Some(NmsKind::MatrixGaussian { sigma: 0.6 }), ..Default::default() };
    for (preset, ov, name, sigma) in
        [(Balanced, soft, "soft_gaussian", 0.4), (Fast, matrix, "matrix_gaussian", 0.6)]
    {
        let r = resolve(preset, Predict, ov).unwrap();
        let api = r.to_api();
        assert_eq!((api.nms_kind.as_str(), api.nms_sigma), (name, Some(sigma)));
        if preset == Balanced {
            assert_eq!(r.iou, FAST_IOU);
        }
    }

    // Explicit `score = None` on Balanced without `--iou` drops preset IoU 0.78 back to 0.70;
    // explicit `score = None` WITH explicit `iou = 0.78` honors both.
    for (iou, expected) in [(None, FAST_IOU), (Some(0.78), 0.78)] {
        let ov = PresetOverrides { score: Some(ScoreRule::None), iou, ..Default::default() };
        let r = resolve(Balanced, Val, ov).unwrap();
        assert_eq!((r.fusion, r.score, r.iou), (BoxFusion::Sebf, ScoreRule::None, expected));
        assert!(r.overrides.contains(&"score".to_string()));
    }

    let o2o = PresetOverrides { head: Some(HeadMode::O2o), ..Default::default() };
    assert!(resolve(Balanced, Predict, o2o).is_err());
    assert!(resolve(InferencePreset::Unknown, Predict, Default::default()).is_err());
    assert!(resolve(Balanced, InferenceTask::Unknown, Default::default()).is_err());
    for bad_ov in [
        PresetOverrides { conf: Some(f32::NAN), ..Default::default() },
        PresetOverrides { iou: Some(f32::INFINITY), ..Default::default() },
        PresetOverrides { fusion_iou: Some(-0.1), ..Default::default() },
        PresetOverrides { iou_alpha: Some(1.0), ..Default::default() },
        PresetOverrides { iou_alpha: Some(f32::NAN), ..Default::default() },
        PresetOverrides { max_det: Some(0), ..Default::default() },
        PresetOverrides { imgsz: Some(650), ..Default::default() },
    ] {
        assert!(resolve(Fast, Predict, bad_ov).is_err());
    }
}

#[test]
fn detector_and_metadata_profiles_agree_across_v1_v2_coco_and_custom() {
    let v1_with_coco = |seed| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(seed)).unwrap();
        m.set_classes(coco_names()).unwrap();
        m
    };
    // 1. Fresh/fine-tuned 80-class COCO-named model without `coco_fit` stays `CustomO2m` (never blindly `CocoO2m`).
    let mut v1 = v1_with_coco(7);
    v1.set_imgsz(640);
    let mut d1 = Detector::from(v1);
    let p_unmarked = d1.checkpoint_profile();
    assert_eq!(p_unmarked, CheckpointProfile::from_metadata(&d1.metadata().unwrap()));
    assert!(p_unmarked.is_coco_classes && !p_unmarked.coco_fit && is_coco_classes(d1.classes()));
    assert_eq!(p_unmarked.tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    // 2. Explicit `coco_fit` metadata round-trips through `Detector::metadata()`, `.folo` save/load, and `from_file`,
    //    while transfer-loading or in-place loads update/clear `coco_fit` atomically.
    d1.set_coco_fit(true);
    let meta_fit = d1.metadata().unwrap();
    assert_eq!(d1.checkpoint_profile(), CheckpointProfile::from_metadata(&meta_fit));
    assert_eq!(meta_fit.extra.get(COCO_FIT_META_KEY).map(String::as_str), Some("true"));
    assert_eq!(d1.checkpoint_profile().tier_for(HeadMode::O2m), CheckpointTier::CocoO2m);

    let dir = TestDir::new("presets-coco-fit");
    let save_open = |m: &FoloModel, name: &str| {
        let p = dir.path().join(name);
        m.save(&p).unwrap();
        ModelFile::open(&p).unwrap()
    };
    let coco_file = save_open(d1.as_v1().unwrap(), "coco_marked.folo");
    assert_eq!(CheckpointProfile::from_file(&coco_file).tier_for(HeadMode::O2m), CheckpointTier::CocoO2m);
    let loaded = Detector::from_file(&coco_file, Purpose::Inference).unwrap().0;
    assert!(
        loaded.coco_fit() && loaded.checkpoint_profile().tier_for(HeadMode::O2m) == CheckpointTier::CocoO2m
    );

    // Save an unmarked 80-class model and verify:
    // (a) transfer-loading it into an ALREADY `coco_fit = true` unfused model clears `coco_fit` (and saved metadata),
    // (b) strict inference loading of `coco_file` into an unmarked model adopts `coco_fit = true`,
    // (c) strict training loading clears `coco_fit = false`.
    let unmarked_v1 = v1_with_coco(12);
    let unmarked_file = save_open(&unmarked_v1, "custom_80.folo");

    loaded.transfer_from(&unmarked_file).unwrap();
    assert!(!loaded.coco_fit() && !loaded.metadata().unwrap().extra.contains_key(COCO_FIT_META_KEY));
    assert_eq!(loaded.checkpoint_profile().tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    for (purpose, want_fit) in [(Purpose::Inference, true), (Purpose::Training, false)] {
        unmarked_v1.load(&coco_file, LoadOptions::strict(purpose)).unwrap();
        assert_eq!(unmarked_v1.coco_fit(), want_fit, "{purpose:?}");
    }

    let fresh = v1_with_coco(8);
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

    let coco_meta = |scale: &str, classes: Vec<String>| {
        let mut m =
            Metadata::new(FileKind::Weights, ModelConfig::new(scale, 80).unwrap(), classes, 640).unwrap();
        m.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
        m
    };
    let mut bad_order = coco_names();
    bad_order.swap(0, 1);
    assert_eq!(
        CheckpointProfile::from_metadata(&coco_meta("n", bad_order)).tier_for(HeadMode::O2m),
        CheckpointTier::CustomO2m
    );

    let mut meta_4stride = coco_meta("n", coco_names());
    meta_4stride.config.strides = vec![4, 8, 16, 32];
    let p_4stride = CheckpointProfile::from_metadata(&meta_4stride);
    assert_eq!(
        (p_4stride.strides, p_4stride.tier_for(HeadMode::O2m)),
        ([0, 0, 0], CheckpointTier::CustomO2m)
    );

    let mut custom80: Vec<String> = (0..80).map(|i| format!("part_{i}")).collect();
    assert!(!is_coco_classes(&custom80));
    custom80[0] = "person".into();
    assert!(!is_coco_classes(&custom80));

    let v2_cfg = FoloV2Config::new("n", 4).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    let d2 = Detector::from(FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(9)).unwrap());
    let p2_det = d2.checkpoint_profile();
    assert_eq!(p2_det, CheckpointProfile::from_metadata(&d2.metadata().unwrap()));
    assert_eq!(
        (p2_det.family.as_str(), p2_det.has_o2o, p2_det.has_iou_head, p2_det.default_head),
        ("folo2", true, true, HeadMode::O2o)
    );

    let resolved = resolve_inference(
        &CheckpointProfile::from_metadata(&coco_meta("s", coco_names())),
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
