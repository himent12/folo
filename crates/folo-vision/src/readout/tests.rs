//! Embedded readouts in the public model, prediction and validation paths.

use super::*;
use crate::model::{FoloModel, ModelConfig};
use crate::test_util::{det_bits, tiny_synth_dataset};
use crate::val::{ValConfig, validate, validate_refined_edges_detector};
use crate::{PredictConfig, Predictor, RankTable};
use folo_data::Image;
use folo_nn::io::{ModelFile, Purpose, save_weights};
use folo_test_support::TestDir;

fn rank(shift: f32) -> Arc<LoadedRankTable> {
    Arc::new(LoadedRankTable::Base(Box::new(RankTable {
        center: [0.; 25],
        gain: [1.; 25],
        bias: [0.; 12],
        output: [0.; 12],
        linear: [0.; 25],
        shift,
        input: [[0.; 12]; 25],
    })))
}

fn save(path: &std::path::Path, rank: &str, edge: &str) {
    let m = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    {
        let _guard = folo_core::no_grad();
        for level in &m.head.levels {
            let bias = level.cls_branch.out.bias.as_ref().unwrap();
            bias.copy_from(&folo_core::Tensor::from_slice(&[0.5f32, 0.25], [2]).unwrap()).unwrap();
        }
    }
    let mut meta = m.metadata().unwrap();
    meta.extra.insert(Metadata::RANK_TABLE.into(), rank.into());
    meta.extra.insert(Metadata::EDGE_TABLE.into(), edge.into());
    save_weights(path, &meta, &m).unwrap();
}

#[test]
fn embedded_readouts_match_explicit_prediction_and_validation_bit_for_bit() {
    let dir = TestDir::new("embedded-readouts");
    let path = dir.join("model.folo");
    let rank = rank(1.5);
    let mut edge = LoadedEdgeTable::builtin();
    edge.offset += 1.25;
    let edge = Arc::new(edge);
    save(&path, &rank.to_compact_json_string().unwrap(), &edge.to_json_string().unwrap());

    let cfg =
        PredictConfig { imgsz: 64, conf: 0., max_det: 16, score: ScoreRule::DflRank, ..Default::default() };
    assert!(serde_json::to_value(&cfg).unwrap().get("ignore_embedded_tables").is_none());
    crate::test_util::assert_serde_rt(&PredictConfig { ignore_embedded_tables: true, ..cfg.clone() });
    let mut auto = Predictor::open(&path, cfg.clone()).unwrap();
    let overrides = crate::preset::PresetOverrides {
        score: Some(cfg.score),
        refine_edges: Some(true),
        ..Default::default()
    };
    let r = crate::preset::resolve_inference(
        &auto.detector().checkpoint_profile(),
        None,
        folo_api::InferenceTask::Predict,
        &overrides,
    )
    .unwrap()
    .with_model_tables(auto.detector())
    .unwrap();
    assert!(r.notes.iter().all(|n| !n.contains("built-in table")));
    let img = Image::new(64, 64, [115; 3]);
    let predict = |p: &Predictor| det_bits(&p.predict_refined_edges(&img).unwrap().detections);
    let explicit = Predictor::open(
        &path,
        PredictConfig {
            ignore_embedded_tables: true,
            rank_table: Some(rank.clone()),
            edge_table: Some(edge.clone()),
            ..cfg.clone()
        },
    )
    .unwrap();
    let got = predict(&auto);
    assert!(!got.is_empty());
    assert_eq!(got, predict(&explicit));
    let builtin = Predictor::open(&path, PredictConfig { ignore_embedded_tables: true, ..cfg }).unwrap();
    assert_ne!(got[0].1, predict(&builtin)[0].1);
    let original = auto.config().clone();
    auto.set_config(PredictConfig { ignore_embedded_tables: true, ..original.clone() }).unwrap();
    assert_eq!(predict(&auto), predict(&builtin));
    auto.set_config(original).unwrap();
    assert_eq!(predict(&auto), got);

    let ds = tiny_synth_dataset(1, &["circle", "square"], 64, 13);
    let mut vc = ValConfig { keep_detections: true, workers: 0, ..ValConfig::new(64, 1) };
    (vc.nms.score, vc.nms.conf, vc.nms.max_det) = (ScoreRule::DflRank, 0., 16);
    let evaluate = |cfg: &ValConfig| {
        let r = validate_refined_edges_detector(auto.detector(), ds.clone(), cfg).unwrap();
        det_bits(&r.detections[0].1)
    };
    let got = evaluate(&vc);
    let plain = validate(auto.model(), ds.clone(), &vc).unwrap();
    assert_eq!(plain.detections[0].1[0].score.to_bits(), got[0].1);
    vc.ignore_embedded_tables = true;
    assert_ne!(got[0].1, evaluate(&vc)[0].1);
    vc.nms.rank_table = Some(rank);
    assert!(got.iter().zip(evaluate(&vc)).any(|(a, b)| a.2 != b.2));
    vc.edge_table = Some(edge);
    assert_eq!(got, evaluate(&vc));

    let file = ModelFile::open(&path).unwrap();
    let model = FoloModel::open(&path).unwrap();
    assert_eq!(model.fused_eval_clone().unwrap().metadata().unwrap().extra, file.metadata().extra);
    model.transfer_from(&file).unwrap();
    assert!(model.metadata().unwrap().extra.is_empty());
    let (train, _) = FoloModel::from_file(&file, Purpose::Training).unwrap();
    assert!(train.metadata().unwrap().extra.is_empty());
}

#[test]
fn invalid_tables_only_fail_when_selected() {
    let dir = TestDir::new("bad-embedded-readouts");
    let path = dir.join("model.folo");
    save(&path, "{", "{}");
    let cfg = PredictConfig { imgsz: 64, ..Default::default() };
    let pred = Predictor::open(&path, cfg.clone()).unwrap();
    let img = Image::new(64, 64, [100; 3]);
    pred.predict(&img).unwrap();
    assert!(
        matches!(pred.predict_refined_edges(&img), Err(Error::Config(msg)) if msg.contains("folo.edge_table"))
    );
    let mut cfg = PredictConfig { score: ScoreRule::DflRank, ..cfg };
    assert!(
        matches!(Predictor::open(&path, cfg.clone()), Err(Error::Config(msg)) if msg.contains("folo.rank_table"))
    );
    cfg.rank_table = Some(rank(0.));
    cfg.edge_table = Some(Arc::new(LoadedEdgeTable::builtin()));
    Predictor::open(&path, cfg).unwrap().predict_refined_edges(&img).unwrap();

    let ds = tiny_synth_dataset(1, &["circle", "square"], 64, 13);
    let mut vc = ValConfig { workers: 0, ..ValConfig::new(64, 1) };
    validate(pred.model(), ds.clone(), &vc).unwrap();
    assert!(
        matches!(validate_refined_edges_detector(pred.detector(), ds.clone(), &vc), Err(Error::Config(msg)) if msg.contains("folo.edge_table"))
    );
    vc.nms.score = ScoreRule::DflRank;
    assert!(
        matches!(validate(pred.model(), ds.clone(), &vc), Err(Error::Config(msg)) if msg.contains("folo.rank_table"))
    );
    vc.ignore_embedded_tables = true;
    validate_refined_edges_detector(pred.detector(), ds, &vc).unwrap();
}

#[test]
fn predictor_uses_the_current_weights_after_reload() {
    use folo_nn::io::LoadOptions;
    let dir = TestDir::new("readout-reload");
    let path = dir.join("source.folo");
    save(&path, &rank(1.5).to_compact_json_string().unwrap(), "{}");
    let cfg = PredictConfig { imgsz: 64, conf: 0., score: ScoreRule::DflRank, ..Default::default() };
    let pred = Predictor::open(&path, cfg.clone()).unwrap();
    // Only change the header of the exact fused model used by the predictor.
    let fused = dir.join("fused.folo");
    pred.model().save(&fused).unwrap();
    let source = ModelFile::open(&fused).unwrap();
    let img = Image::new(64, 64, [115; 3]);
    let predict = |p: &Predictor| det_bits(&p.predict(&img).unwrap().detections);
    let initial = predict(&pred);
    let reload = |json: Option<String>| {
        let mut bytes = Vec::new();
        source
            .write_with_metadata_edits(&mut bytes, |m| {
                m.remove(Metadata::RANK_TABLE);
                if let Some(json) = json {
                    m.insert(Metadata::RANK_TABLE.into(), json);
                }
            })
            .unwrap();
        let file = ModelFile::from_bytes(bytes).unwrap();
        pred.model().load(&file, LoadOptions::strict(Purpose::Inference)).unwrap();
    };
    let b = rank(-1.5);
    let explicit =
        Predictor::open(&fused, PredictConfig { rank_table: Some(b.clone()), ..cfg.clone() }).unwrap();
    let builtin = Predictor::open(&fused, PredictConfig { ignore_embedded_tables: true, ..cfg }).unwrap();
    for replacement in [Some(b.to_compact_json_string().unwrap()), None] {
        reload(replacement.clone());
        let current = predict(&pred);
        assert_ne!(initial, current);
        assert_eq!(current, predict(if replacement.is_some() { &explicit } else { &builtin }));
        reload(Some(rank(1.5).to_compact_json_string().unwrap()));
        assert_eq!(predict(&pred), initial);
    }
    reload(Some("{".into()));
    assert!(matches!(pred.predict(&img), Err(Error::Config(msg)) if msg.contains("folo.rank_table")));
}

fn iou_table() -> String {
    LoadedRankTable::Iou(Box::new(RankTable {
        center: [0.; 27],
        gain: [1.; 27],
        bias: [0.; 12],
        output: [0.; 12],
        linear: [0.; 27],
        shift: 0.,
        input: [[0.; 12]; 27],
    }))
    .to_compact_json_string()
    .unwrap()
}

#[test]
fn embedded_iou_table_rejects_a_detector_without_iou_head() {
    let dir = TestDir::new("readout-no-iou");
    let path = dir.join("model.folo");
    save(&path, &iou_table(), "{}");
    let cfg = PredictConfig { score: ScoreRule::DflRank, iou_alpha: 0., ..Default::default() };
    assert!(matches!(Predictor::open(&path, cfg), Err(Error::Config(msg)) if msg.contains("iou_head")));
}

#[test]
fn effective_o2o_head_ignores_malformed_and_iou_rank_tables() {
    use crate::model::HeadMode;
    use crate::preset::{PresetOverrides, resolve_inference};
    use crate::{FoloV2Config, FoloV2Model};
    let dir = TestDir::new("readout-o2o");
    let path = dir.join("model.folo");
    let m = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o).with_iou_head(true))
        .unwrap();
    let ds = tiny_synth_dataset(1, &["circle", "square"], 64, 3);
    for json in ["{".to_owned(), iou_table()] {
        let mut meta = m.metadata().unwrap();
        meta.extra.insert(Metadata::RANK_TABLE.into(), json);
        save_weights(&path, &meta, &m).unwrap();
        let cfg = PredictConfig { imgsz: 64, score: ScoreRule::DflRank, ..Default::default() };
        let mut p = Predictor::open(&path, cfg.clone()).unwrap();
        p.predict(&Image::new(64, 64, [120; 3])).unwrap();
        let ov = PresetOverrides { score: Some(cfg.score), head: Some(HeadMode::O2o), ..Default::default() };
        let r =
            resolve_inference(&p.detector().checkpoint_profile(), None, folo_api::InferenceTask::Val, &ov)
                .unwrap()
                .with_model_tables(p.detector())
                .unwrap();
        assert!(r.rank_table.is_none());
        let mut vc = ValConfig { workers: 0, ..ValConfig::new(64, 1) };
        vc.nms.score = cfg.score;
        crate::val::validate_detector(p.detector(), ds.clone(), &vc).unwrap();
        vc.head = Some(HeadMode::O2m);
        assert!(crate::val::validate_detector(p.detector(), ds.clone(), &vc).is_err());
        assert!(p.set_config(PredictConfig { head: vc.head, ..cfg.clone() }).is_err());
        p.set_config(PredictConfig { head: vc.head, ignore_embedded_tables: true, ..cfg.clone() }).unwrap();
        p.set_config(PredictConfig { head: Some(HeadMode::O2o), ..cfg }).unwrap();
    }
}

#[test]
fn balanced_and_accurate_auto_unlock_embedded_rank_and_edge_tables_while_fast_stays_fast() {
    use crate::fusion::BoxFusion;
    use crate::model::{Detector, HeadMode};
    use crate::nms::NmsKind;
    use crate::preset::{FAST_IOU, MultiViewMode, PresetOverrides, RANK_IOU, resolve_inference};
    use crate::{FoloV2Config, FoloV2Model};
    use folo_api::{InferencePreset, InferenceTask};

    let dir = TestDir::new("readout-auto-unlock");
    let save_v2 = |name: &str, iou_head: bool, rank_json: Option<&str>, edge_json: Option<&str>| {
        let p = dir.join(name);
        let m = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_iou_head(iou_head)).unwrap();
        let mut meta = m.metadata().unwrap();
        if let Some(r) = rank_json {
            meta.extra.insert(Metadata::RANK_TABLE.into(), r.into());
        }
        if let Some(e) = edge_json {
            meta.extra.insert(Metadata::EDGE_TABLE.into(), e.into());
        }
        save_weights(&p, &meta, &m).unwrap();
        Detector::open(&p).unwrap()
    };
    let rank25 = rank(1.25).to_compact_json_string().unwrap();
    let rank27 = iou_table();
    let edge_json = LoadedEdgeTable::builtin().to_json_string().unwrap();

    // 1. 25-feature rank table on non-COCO v2 without iou_head: Balanced & Accurate unlock DFL-Rank + SEBF + 0.78;
    //    Fast stays plain; `--no-embedded-tables`, explicit `--score none`, and Soft-NMS stay unforced.
    let d25 = save_v2("v2_r25.folo", false, Some(&rank25), None);
    let resolve = |det: &Detector, preset, ov: &PresetOverrides| {
        resolve_inference(&det.checkpoint_profile(), preset, InferenceTask::Predict, ov)
            .and_then(|r| r.with_model_tables(det))
    };
    for preset in [InferencePreset::Balanced, InferencePreset::Accurate] {
        let r = resolve(&d25, Some(preset), &PresetOverrides::default()).unwrap();
        assert_eq!(
            (r.score, r.fusion, r.iou, r.refine_edges),
            (ScoreRule::DflRank, BoxFusion::Sebf, RANK_IOU, false)
        );
        assert_eq!(r.rank_table.as_deref().map(LoadedRankTable::num_features), Some(25));
        assert!(r.notes.iter().all(|n| !n.contains("skips COCO-fitted dfl-rank")));
    }
    let fast25 = resolve(&d25, Some(InferencePreset::Fast), &PresetOverrides::default()).unwrap();
    assert_eq!((fast25.score, fast25.fusion, fast25.iou), (ScoreRule::None, BoxFusion::None, FAST_IOU));
    assert!(fast25.rank_table.is_none());
    let no_emb = resolve(
        &d25,
        Some(InferencePreset::Balanced),
        &PresetOverrides { ignore_embedded_tables: true, ..Default::default() },
    )
    .unwrap();
    assert_eq!((no_emb.score, no_emb.fusion, no_emb.iou), (ScoreRule::None, BoxFusion::Sebf, FAST_IOU));
    assert!(no_emb.rank_table.is_none());
    let explicit_none = resolve(
        &d25,
        Some(InferencePreset::Balanced),
        &PresetOverrides { score: Some(ScoreRule::None), ..Default::default() },
    )
    .unwrap();
    assert_eq!(explicit_none.score, ScoreRule::None);
    assert!(explicit_none.rank_table.is_none());
    let soft_nms = resolve(
        &d25,
        Some(InferencePreset::Balanced),
        &PresetOverrides { nms_kind: Some(NmsKind::SoftLinear), ..Default::default() },
    )
    .unwrap();
    assert_eq!((soft_nms.score, soft_nms.fusion), (ScoreRule::None, BoxFusion::None));
    assert!(soft_nms.rank_table.is_none());

    // 2. 27-feature IoU rank table + edge table on v2 with iou_head:
    //    Balanced unlocks BOTH tables AND auto-sets iou_alpha=0.0 with a clear note!
    let d27_both = save_v2("v2_r27_edge.folo", true, Some(&rank27), Some(&edge_json));
    let bal = resolve(&d27_both, Some(InferencePreset::Balanced), &PresetOverrides::default()).unwrap();
    assert_eq!(
        (bal.score, bal.fusion, bal.iou, bal.iou_alpha, bal.refine_edges),
        (ScoreRule::DflRank, BoxFusion::Sebf, RANK_IOU, 0.0, true)
    );
    assert_eq!(bal.rank_table.as_deref().map(LoadedRankTable::num_features), Some(27));
    assert!(bal.edge_table.is_some());
    assert!(bal.notes.iter().any(|n| n.contains("iou_alpha=0.0")), "{:?}", bal.notes);
    assert!(bal.notes.iter().all(|n| !n.contains("skipping COCO-fitted dfl-rank")));

    // Explicit `--iou-alpha 0.5` conflicts with the embedded 27-feature table; `--no-embedded-tables` avoids it.
    let err = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { iou_alpha: Some(0.5), ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains(LoadedRankTable::EMBEDDED_ALPHA_ERROR), "{err}");
    let no_emb27 = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { iou_alpha: Some(0.5), ignore_embedded_tables: true, ..Default::default() },
    )
    .unwrap();
    assert_eq!((no_emb27.score, no_emb27.iou_alpha, no_emb27.refine_edges), (ScoreRule::None, 0.5, false));

    // Explicit `--preset fast` keeps both tables off; `--no-refine-edges` suppresses only edge refinement;
    // multi-view (TTA) skips embedded edge refinement gracefully with a note while keeping the rank table.
    let fast27 = resolve(&d27_both, Some(InferencePreset::Fast), &PresetOverrides::default()).unwrap();
    assert_eq!(
        (fast27.score, fast27.fusion, fast27.iou, fast27.refine_edges),
        (ScoreRule::None, BoxFusion::None, FAST_IOU, false)
    );
    assert!(fast27.rank_table.is_none() && fast27.edge_table.is_none());
    let no_edges = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { refine_edges: Some(false), ..Default::default() },
    )
    .unwrap();
    assert!(!no_edges.refine_edges && no_edges.edge_table.is_none() && no_edges.rank_table.is_some());
    let tta = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { multi_view: MultiViewMode::Tta, ..Default::default() },
    )
    .unwrap();
    assert!(!tta.refine_edges && tta.edge_table.is_none() && tta.rank_table.is_some());
    assert!(tta.notes.iter().any(|n| n.contains("TTA")), "{:?}", tta.notes);

    // Explicit `--head o2m` with `--iou-alpha 0.0` does not emit the auto-zero note.
    let explicit_zero = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { head: Some(HeadMode::O2m), iou_alpha: Some(0.0), ..Default::default() },
    )
    .unwrap();
    assert_eq!(explicit_zero.iou_alpha, 0.0);
    assert!(explicit_zero.notes.iter().all(|n| !n.contains("auto-set iou_alpha=0.0")));

    // Explicit `--score dfl-rank` still gets paired `Sebf` + `RANK_IOU` (0.78) unless `--fusion` / `--iou` are overridden.
    let explicit_score = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides { score: Some(ScoreRule::DflRank), ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        (explicit_score.score, explicit_score.fusion, explicit_score.iou, explicit_score.iou_alpha),
        (ScoreRule::DflRank, BoxFusion::Sebf, RANK_IOU, 0.0)
    );
    let custom_fusion_iou = resolve(
        &d27_both,
        Some(InferencePreset::Balanced),
        &PresetOverrides {
            score: Some(ScoreRule::DflRank),
            fusion: Some(BoxFusion::Vote),
            iou: Some(0.65),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (custom_fusion_iou.score, custom_fusion_iou.fusion, custom_fusion_iou.iou),
        (ScoreRule::DflRank, BoxFusion::Vote, 0.65)
    );
}
