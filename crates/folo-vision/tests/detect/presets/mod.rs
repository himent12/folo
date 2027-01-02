//! Inference preset resolution, COCO-fit identity propagation/invalidation, and override precedence tests.

mod profile;

use folo_api::{InferencePreset, InferenceTask};
use folo_core::rng::Rng;
use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::model::{Detector, FoloModel, HeadMode};
use folo_vision::nms::NmsKind;
use folo_vision::preset::{
    COCO_CLASSES, COCO_FIT_META_KEY, CheckpointProfile, CheckpointTier, FAST_IOU, MultiViewMode,
    PREDICT_CONF, PresetOverrides, RANK_IOU, VAL_CONF, is_coco_classes, propagate_coco_fit,
    resolve_inference,
};

fn coco_names() -> Vec<String> {
    COCO_CLASSES.iter().map(|&s| s.to_string()).collect()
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
fn preset_resolution_tiers_overrides_and_errors() {
    use InferencePreset::{Accurate, Balanced, Fast};
    use InferenceTask::{Predict, Val};

    let ov = PresetOverrides::default();
    let coco = coco_profile("folo-n", "folo", "n");
    for profile in [&coco, &coco_profile("folo2-s", "folo2", "s")] {
        for (pr, fusion, score, iou, edges) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU, false),
            (Balanced, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, false),
            (Accurate, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, true),
        ] {
            for (task, conf, rect, multi) in
                [(Predict, PREDICT_CONF, true, false), (Val, VAL_CONF, false, true)]
            {
                let r = resolve_inference(profile, Some(pr), task, &ov).unwrap();
                assert_eq!(
                    (r.fusion, r.score, r.iou, r.refine_edges, r.conf, r.rect, r.multi_label),
                    (fusion, score, iou, edges, conf, rect, multi)
                );
                if pr == Balanced {
                    assert!(
                        r.tier == CheckpointTier::CocoO2m && r.fusion_iou == FUSION_IOU && r.notes.is_empty()
                    );
                }
            }
        }
    }
    let legacy = resolve_inference(&coco, None, Val, &ov).unwrap();
    assert!(
        legacy.preset.is_none()
            && legacy.same_execution_as(&resolve_inference(&coco, Some(Fast), Val, &ov).unwrap())
    );

    // Custom/unmarked/mismatched/iou_head/o2o/rgbd/non-standard tiers
    let pred = |p: &CheckpointProfile, pr| resolve_inference(p, Some(pr), Predict, &ov).unwrap();
    let mut custom = coco.clone();
    custom.is_coco_classes = false;
    let mut unmarked = coco.clone();
    unmarked.coco_fit = false;
    for p in [&custom, &unmarked] {
        for (pr, fusion, score, iou) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU),
            (Balanced, BoxFusion::Sebf, ScoreRule::None, FAST_IOU),
            (Accurate, BoxFusion::Sebf, ScoreRule::DflLoop, RANK_IOU),
        ] {
            let r = pred(p, pr);
            assert_eq!(
                (r.tier, r.fusion, r.score, r.iou, r.refine_edges),
                (CheckpointTier::CustomO2m, fusion, score, iou, false)
            );
            assert_eq!(r.notes.iter().any(|n| n.contains("--coco-fit")), pr != Fast && p.is_coco_classes);
        }
    }
    assert!(unmarked.coco_mismatches().is_empty());
    type ProfileEdit = (&'static str, fn(&mut CheckpointProfile));
    let edits: [ProfileEdit; 5] = [
        ("80 COCO classes", |p| p.is_coco_classes = false),
        ("reg_max is 8", |p| p.reg_max = 8),
        ("strides", |p| p.strides = [4, 8, 16]),
        ("4 input channels", |p| p.in_channels = 4),
        ("iou_head", |p| p.has_iou_head = true),
    ];
    for (what, edit) in edits {
        let mut other = unmarked.clone();
        edit(&mut other);
        let m = other.coco_mismatches();
        assert!(m.len() == 1 && m[0].contains(what), "{what}: {m:?}");
        assert!(pred(&other, Accurate).notes.iter().all(|n| !n.contains("--coco-fit")));
    }

    let mut iou_h = coco_profile("folo2-n", "folo2", "n");
    iou_h.has_iou_head = true;
    let ib = pred(&iou_h, Balanced);
    assert_eq!(
        (ib.tier, ib.fusion, ib.score, ib.iou_alpha),
        (CheckpointTier::IouHeadO2m, BoxFusion::Sebf, ScoreRule::None, DEFAULT_IOU_FUSION_ALPHA)
    );
    assert!(pred(&iou_h, Accurate).same_execution_as(&ib));

    let mut o2o = coco.clone();
    (o2o.default_head, o2o.has_o2o) = (HeadMode::O2o, true);
    assert_eq!(
        (pred(&o2o, Balanced).tier, pred(&o2o, Balanced).fusion),
        (CheckpointTier::O2o, BoxFusion::None)
    );
    assert!(pred(&o2o, Accurate).same_execution_as(&pred(&o2o, Balanced)));
    let o_as_o2m = resolve_inference(
        &o2o,
        Some(Accurate),
        Predict,
        &PresetOverrides { head: Some(HeadMode::O2m), ..ov.clone() },
    )
    .unwrap();
    assert_eq!(
        (o_as_o2m.tier, o_as_o2m.score, o_as_o2m.refine_edges),
        (CheckpointTier::CocoO2m, ScoreRule::DflRank, true)
    );

    let mut rgbd = coco_profile("folo2-n", "folo2", "n");
    rgbd.in_channels = 4;
    assert_eq!(
        (pred(&rgbd, Accurate).score, pred(&rgbd, Accurate).refine_edges),
        (ScoreRule::DflLoop, false)
    );
    assert!(
        resolve_inference(
            &rgbd,
            Some(Fast),
            Predict,
            &PresetOverrides { refine_edges: Some(true), ..ov.clone() }
        )
        .unwrap_err()
        .to_string()
        .contains("3-channel RGB")
    );

    let mut non_std = iou_h;
    non_std.reg_max = 1;
    assert!(
        pred(&non_std, Balanced).tier == CheckpointTier::NonStandard
            && pred(&non_std, Accurate).same_execution_as(&pred(&non_std, Balanced))
    );

    // Overrides & unsupported combinations
    let tta = PresetOverrides { multi_view: MultiViewMode::Tta, ..ov.clone() };
    let acc_tta = resolve_inference(&coco, Some(Accurate), Predict, &tta).unwrap();
    assert!(!acc_tta.refine_edges && acc_tta.notes.iter().any(|n| n.contains("TTA")));
    assert!(
        resolve_inference(&coco, Some(Fast), Predict, &PresetOverrides { refine_edges: Some(true), ..tta })
            .is_err()
    );

    let linear = PresetOverrides { nms_kind: Some(NmsKind::SoftLinear), ..ov.clone() };
    let soft = resolve_inference(&coco, Some(Balanced), Predict, &linear).unwrap();
    assert_eq!(
        (soft.nms_kind, soft.fusion, soft.score, soft.iou),
        (NmsKind::SoftLinear, BoxFusion::None, ScoreRule::None, FAST_IOU)
    );
    assert!(
        resolve_inference(
            &coco,
            Some(Balanced),
            Predict,
            &PresetOverrides { fusion: Some(BoxFusion::Sebf), ..linear }
        )
        .is_err()
    );

    let mg = resolve_inference(
        &coco,
        Some(Fast),
        Predict,
        &PresetOverrides { nms_kind: Some(NmsKind::MatrixGaussian { sigma: 0.6 }), ..ov.clone() },
    )
    .unwrap()
    .to_api();
    assert_eq!((mg.nms_kind.as_str(), mg.nms_sigma), ("matrix_gaussian", Some(0.6)));
    let no_sc = resolve_inference(
        &coco,
        Some(Balanced),
        Val,
        &PresetOverrides { score: Some(ScoreRule::None), ..ov.clone() },
    )
    .unwrap();
    assert_eq!((no_sc.iou, no_sc.overrides.contains(&"score".into())), (FAST_IOU, true));

    for bad in [
        PresetOverrides { head: Some(HeadMode::O2o), ..ov.clone() },
        PresetOverrides { conf: Some(f32::NAN), ..ov.clone() },
        PresetOverrides { iou: Some(f32::INFINITY), ..ov.clone() },
        PresetOverrides { fusion_iou: Some(-0.1), ..ov.clone() },
        PresetOverrides { iou_alpha: Some(1.0), ..ov.clone() },
        PresetOverrides { max_det: Some(0), ..ov.clone() },
        PresetOverrides { imgsz: Some(650), ..ov },
    ] {
        assert!(resolve_inference(&coco, Some(Balanced), Predict, &bad).is_err());
    }
    assert!(resolve_inference(&coco, Some(InferencePreset::Unknown), Predict, &Default::default()).is_err());
    assert!(resolve_inference(&coco, Some(Balanced), InferenceTask::Unknown, &Default::default()).is_err());
}

#[test]
fn coco_fit_metadata_propagation_and_invalidation() {
    let v1_coco = |seed| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(seed)).unwrap();
        m.set_classes(coco_names()).unwrap();
        m
    };
    let mut d1 = Detector::from(v1_coco(7));
    let p_un = d1.checkpoint_profile();
    assert!(
        p_un == CheckpointProfile::from_metadata(&d1.metadata().unwrap())
            && p_un.is_coco_classes
            && !p_un.coco_fit
            && is_coco_classes(d1.classes())
    );
    assert_eq!(p_un.tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    d1.set_coco_fit(true);
    let dir = TestDir::new("presets-coco-fit");
    let save_open = |m: &FoloModel, name: &str| {
        let p = dir.path().join(name);
        m.save(&p).unwrap();
        ModelFile::open(&p).unwrap()
    };
    let (coco_f, unmarked_v1) = (save_open(d1.as_v1().unwrap(), "coco.folo"), v1_coco(12));
    let unmarked_f = save_open(&unmarked_v1, "custom.folo");
    let loaded = Detector::from_file(&coco_f, Purpose::Inference).unwrap().0;
    assert!(
        loaded.coco_fit()
            && CheckpointProfile::from_file(&coco_f).tier_for(HeadMode::O2m) == CheckpointTier::CocoO2m
    );

    loaded.transfer_from(&unmarked_f).unwrap();
    assert!(!loaded.coco_fit());
    for (purpose, want) in [(Purpose::Inference, true), (Purpose::Training, false)] {
        unmarked_v1.load(&coco_f, LoadOptions::strict(purpose)).unwrap();
        assert_eq!(unmarked_v1.coco_fit(), want);
    }
    let fresh = v1_coco(8);
    fresh.transfer_from(&coco_f).unwrap();
    assert!(!fresh.coco_fit());

    let mut derived = coco_f.metadata().clone();
    derived.extra.remove(COCO_FIT_META_KEY);
    propagate_coco_fit(&coco_f, &mut derived);
    assert_eq!(derived.extra.get(COCO_FIT_META_KEY).map(String::as_str), Some("true"));
    propagate_coco_fit(&unmarked_f, &mut derived);
    assert!(!derived.extra.contains_key(COCO_FIT_META_KEY));

    let mut bad_order = coco_names();
    bad_order.swap(0, 1);
    let mut m_bad =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 80).unwrap(), bad_order, 640).unwrap();
    m_bad.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
    assert_eq!(CheckpointProfile::from_metadata(&m_bad).tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);
    m_bad.classes = coco_names();
    m_bad.config.strides = vec![4, 8, 16, 32];
    assert_eq!(CheckpointProfile::from_metadata(&m_bad).strides, [0, 0, 0]);
}
