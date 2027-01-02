use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FloatDType, Metadata, ModelConfig, ModelFile, Namespace, Purpose,
    RngState, save_checkpoint, save_weights,
};
use folo_nn::optim::{ParamGroup, Sgd};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module};
use folo_test_support::TestDir;

use super::*;
use crate::edges::LoadedEdgeTable;
use crate::fusion::{LoadedRankTable, RankTable};
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::model::{Detector, FoloModel, HeadMode};
use crate::nms::NmsConfig;
use crate::predict::{PredictConfig, Predictor};
use crate::test_util::tiny_synth_dataset;
use crate::train::{TrainConfig, TrainData, TrainOptions, Trainer};

fn inflated_v2_config() -> FoloV2Config {
    FoloV2Config::new("n", 3)
        .unwrap()
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(2)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2)
}

fn make_inflated_v2_model(seed: u64) -> FoloV2Model {
    let mut rng = Rng::seed(seed);
    let mut m = FoloV2Model::with_rng(inflated_v2_config(), &mut rng).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();
    m
}

fn dummy_rank_table_json() -> String {
    LoadedRankTable::Base(Box::new(RankTable {
        center: [0.0; 25],
        gain: [1.0; 25],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: [0.0; 25],
        shift: 0.8,
        input: [[0.0; 12]; 25],
    }))
    .to_compact_json_string()
    .unwrap()
}

fn save_with_tables(model: &FoloV2Model, path: &Path) {
    let mut meta = model.metadata().unwrap();
    meta.extra.insert(Metadata::RANK_TABLE.into(), dummy_rank_table_json());
    meta.extra.insert(Metadata::EDGE_TABLE.into(), LoadedEdgeTable::builtin().to_json_string().unwrap());
    meta.extra.insert(quant::META_KEY.into(), r#"{"version":1}"#.into());
    save_weights(path, &meta, model).unwrap();
}

fn run_forward_and_predictor(bytes: Vec<u8>) -> (ModelFile, Detector) {
    let file = ModelFile::from_bytes(bytes).unwrap();
    let (det, report) = Detector::from_file(&file, Purpose::Inference).unwrap();
    assert!(report.missing.is_empty() && report.skipped.is_empty());

    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(99));
    let out = det.forward(&x).unwrap();
    assert_eq!(out.head.cls_raw.dims()[0], 1);
    assert_eq!(out.head.cls_raw.dims()[1], 3);
    assert!(out.head.box_raw.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    assert!(out.head.cls_raw.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };
    let dets = out.detections(&nms, 0.0).unwrap();
    assert_eq!(dets.len(), 1);

    let (det_pred, _) = Detector::from_file(&file, Purpose::Inference).unwrap();
    let pred_cfg = PredictConfig { imgsz: 64, ..PredictConfig::default() };
    let predictor = Predictor::from_detector(det_pred, pred_cfg).unwrap();
    let img = folo_data::Image::new(64, 64, [128, 128, 128]);
    let pred = predictor.predict(&img).unwrap();
    assert!(pred.detections.iter().all(|d| d.score.is_finite()));

    (file, det)
}

fn condense_and_verify(src_bytes: &[u8], opts: CondenseOptions) -> (CondenseReport, ModelFile, Detector) {
    let (bytes, report) = condense_bytes(src_bytes.to_vec(), &opts).unwrap();
    let (file, det) = run_forward_and_predictor(bytes);
    assert_eq!(report.after_params, det.num_parameters());
    (report, file, det)
}

#[test]
fn condense_v2_all_combinations_preserve_validity_and_forward_pass() {
    let dir = TestDir::new("vision-condense-combos");
    let orig = make_inflated_v2_model(7);
    let orig_params = orig.num_parameters();
    let src_path = dir.join("inflated.folo");
    save_with_tables(&orig, &src_path);
    let src_bytes = std::fs::read(&src_path).unwrap();
    let both_tables: Vec<String> = vec![Metadata::RANK_TABLE.into(), Metadata::EDGE_TABLE.into()];

    // 1. sparse_layers = 1 (prune outer layer1, keep layer0 + projections + residual heads)
    let (r_sl1, f_sl1, _) =
        condense_and_verify(&src_bytes, CondenseOptions { sparse_layers: Some(1), ..Default::default() });
    assert_eq!(
        (r_sl1.arch.as_str(), r_sl1.before_params, r_sl1.fused, r_sl1.dtype.as_str()),
        ("folo2-n", orig_params, false, "f32")
    );
    assert!(r_sl1.after_params < orig_params);
    assert_eq!(
        (&r_sl1.operations, &r_sl1.stripped_tables),
        (&vec!["sparse_layers:2->1".into()], &both_tables)
    );
    assert_eq!(
        (f_sl1.metadata().config.sparse_refine_k, f_sl1.metadata().config.sparse_refine_layers),
        (Some(32), Some(1))
    );
    assert!(f_sl1.metadata().rank_table_json().is_none() && f_sl1.metadata().edge_table_json().is_none());
    assert!(
        !f_sl1.metadata().extra.contains_key(quant::META_KEY)
            && f_sl1.metadata().extra.contains_key(CONDENSE_META_KEY)
    );

    // 2. sparse_layers = 0 (keep SparseQueryRefiner projections/heads, drop all decoder layers)
    let (r_sl0, f_sl0, _) =
        condense_and_verify(&src_bytes, CondenseOptions { sparse_layers: Some(0), ..Default::default() });
    assert!(r_sl0.after_params < r_sl1.after_params);
    assert_eq!(
        (f_sl0.metadata().config.sparse_refine_k, f_sl0.metadata().config.sparse_refine_layers),
        (Some(32), None)
    );

    // 3. sparse_k = 16 (runtime top-K reduction, zero weight/param change)
    let (r_sk16, f_sk16, _) =
        condense_and_verify(&src_bytes, CondenseOptions { sparse_k: Some(16), ..Default::default() });
    assert_eq!(
        (r_sk16.after_params, &r_sk16.operations, &r_sk16.stripped_tables),
        (orig_params, &vec!["sparse_k:32->16".into()], &both_tables)
    );
    assert_eq!(f_sk16.metadata().config.sparse_refine_k, Some(16));

    // 4. sparse_k = 0 (drop SparseQueryRefiner completely)
    let (r_sk0, f_sk0, _) =
        condense_and_verify(&src_bytes, CondenseOptions { sparse_k: Some(0), ..Default::default() });
    assert!(r_sk0.after_params < r_sl0.after_params && r_sk0.operations == vec!["sparse_k:32->0"]);
    assert_eq!(
        (f_sk0.metadata().config.sparse_refine_k, f_sk0.metadata().config.sparse_refine_layers),
        (None, None)
    );
    assert!(f_sk0.names(Namespace::Model).iter().all(|n| !n.starts_with("head.sparse.")));

    // 5. fdr_loops = 1 (keep shared FDR weights + step0, drop step1: 2 * 32 = 64 params on folo2-n)
    let (r_fdr1, f_fdr1, _) =
        condense_and_verify(&src_bytes, CondenseOptions { fdr_loops: Some(1), ..Default::default() });
    assert_eq!(orig_params - r_fdr1.after_params, 64);
    assert_eq!(
        (
            f_fdr1.metadata().config.fdr_loops,
            f_fdr1.metadata().config.fdr_edge_sample,
            f_fdr1.metadata().config.fdr_cls_ctx
        ),
        (Some(1), Some(true), Some(true))
    );

    // 6. fdr_loops = 0 (strip LoopedFdrHead + fdr_edge_sample + fdr_cls_ctx cleanly)
    let (r_fdr0, f_fdr0, _) =
        condense_and_verify(&src_bytes, CondenseOptions { fdr_loops: Some(0), ..Default::default() });
    assert!(r_fdr0.after_params < r_fdr1.after_params);
    assert_eq!(
        (
            f_fdr0.metadata().config.fdr_loops,
            f_fdr0.metadata().config.fdr_edge_sample,
            f_fdr0.metadata().config.fdr_cls_ctx
        ),
        (None, None, None)
    );
    assert!(f_fdr0.names(Namespace::Model).iter().all(|n| !n.starts_with("head.fdr.")));

    // 7. drop_o2o (drop head.o2o.* and switch head to o2m)
    let (r_o2m, f_o2m, d_o2m) =
        condense_and_verify(&src_bytes, CondenseOptions { drop_o2o: true, ..Default::default() });
    assert!(r_o2m.after_params < orig_params && r_o2m.operations == vec!["drop_o2o"]);
    assert_eq!(f_o2m.metadata().config.head, "o2m");
    assert!(!d_o2m.has_o2o() && f_o2m.names(Namespace::Model).iter().all(|n| !n.starts_with("head.o2o.")));

    // 8. fuse_bn only (folds Conv+BN + WsQARepConv3x3, preserves embedded tables!)
    let (r_fuse, f_fuse, d_fuse) =
        condense_and_verify(&src_bytes, CondenseOptions { fuse_bn: true, ..Default::default() });
    assert!(r_fuse.fused && r_fuse.after_params < orig_params && r_fuse.stripped_tables.is_empty());
    assert!(f_fuse.metadata().fused && d_fuse.is_fused());
    assert!(f_fuse.metadata().rank_table_json().is_some() && f_fuse.metadata().edge_table_json().is_some());

    // 9. dtype = F16 only (~50% smaller storage, preserves tables)
    let (r_f16, f_f16, _) =
        condense_and_verify(&src_bytes, CondenseOptions { dtype: Some(DType::F16), ..Default::default() });
    assert!(!r_f16.fused && r_f16.dtype == "f16" && r_f16.after_params == orig_params);
    assert!(r_f16.after_bytes * 10 < r_f16.before_bytes * 6, "expected ~50% smaller f16 file");
    assert_eq!(f_f16.metadata().dtype, FloatDType::F16);

    // 10. Full composition: sparse_k=0 + fdr_loops=0 + drop_o2o + fuse_bn + dtype=F16
    let (r_all, f_all, _) = condense_and_verify(
        &src_bytes,
        CondenseOptions {
            sparse_k: Some(0),
            fdr_loops: Some(0),
            drop_o2o: true,
            fuse_bn: true,
            dtype: Some(DType::F16),
            ..Default::default()
        },
    );
    assert!(r_all.fused && r_all.dtype == "f16" && r_all.after_params < r_fuse.after_params);
    assert!(r_all.after_bytes * 10 < r_all.before_bytes * 4 && r_all.stripped_tables == both_tables);
    assert!(f_all.metadata().fused && f_all.metadata().dtype == FloatDType::F16);
    assert_eq!(
        (
            f_all.metadata().config.head.as_str(),
            f_all.metadata().config.fdr_loops,
            f_all.metadata().config.sparse_refine_k
        ),
        ("o2m", None, None)
    );
}

#[test]
fn condense_checkpoint_strips_ema_and_optim_and_supports_recovery_finetune() {
    let dir = TestDir::new("vision-condense-finetune");
    let model = make_inflated_v2_model(11);
    let ema = ModelEma::new(make_inflated_v2_model(12), &model).unwrap();
    // Diverge live weights from EMA so we can verify condense prefers `ema.*`.
    let ema_bias_before = model.head.levels[0].box_branch.out.bias.as_ref().unwrap().to_vec::<f32>().unwrap();
    folo_nn::init::constant_(model.head.levels[0].box_branch.out.bias.as_ref().unwrap(), 9.5).unwrap();
    let opt = Sgd::new(vec![ParamGroup::new("all", model.named_parameters())]).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 10, 2, 0.01, 0.0, 0.1, 0.8).unwrap();

    let mut ckpt_meta = model.metadata().unwrap();
    ckpt_meta.kind = FileKind::Checkpoint;
    ckpt_meta.extra.insert(Metadata::RANK_TABLE.into(), dummy_rank_table_json());
    ckpt_meta.extra.insert(Metadata::EDGE_TABLE.into(), LoadedEdgeTable::builtin().to_json_string().unwrap());
    ckpt_meta.extra.insert(crate::train::WIOU_IOU_MEAN_KEY.into(), "0.512".into());
    ckpt_meta.extra.insert(crate::train::WIOU_IOU_MEAN_O2O_KEY.into(), "0.487".into());
    ckpt_meta.extra.insert(crate::train::NONFINITE_STREAK_KEY.into(), "3".into());
    ckpt_meta.extra.insert(Metadata::START_RECORD.into(), "ab".repeat(32));
    ckpt_meta.extra.insert(quant::META_KEY.into(), r#"{"version":1}"#.into());
    let ckpt_path = dir.join("last.folo");
    let rng_state = RngState::default();
    let train_json = serde_json::json!({});
    save_checkpoint(
        &ckpt_path,
        &ckpt_meta,
        &CheckpointParts {
            model: &model,
            ema: Some(&ema),
            optimizer: &opt,
            schedule: &sched,
            rng: &rng_state,
            epoch: 3,
            best: BestState { epoch: 2, fitness: Some(0.42) },
            train_config: &train_json,
        },
    )
    .unwrap();

    // Condense to an unfused F32 model ready for short recovery fine-tuning.
    let condensed_path = dir.join("condensed.folo");
    let report = condense_file(
        &ckpt_path,
        &condensed_path,
        &CondenseOptions {
            sparse_layers: Some(1),
            fdr_loops: Some(1),
            drop_o2o: true,
            fuse_bn: false,
            dtype: Some(DType::F32),
            ..CondenseOptions::default()
        },
    )
    .unwrap();
    assert!(!report.fused && report.dtype == "f32");
    assert_eq!(report.before_params, model.num_parameters());
    assert_eq!(report.stripped_tables, vec![Metadata::RANK_TABLE, Metadata::EDGE_TABLE]);

    let condensed_file = ModelFile::open(&condensed_path).unwrap();
    assert_eq!(condensed_file.metadata().kind, FileKind::Weights);
    assert!(!condensed_file.has_ema());
    assert!(condensed_file.names(Namespace::Optim).is_empty());
    for stale_key in [
        "folo.ema",
        "folo.optim",
        Metadata::RANK_TABLE,
        Metadata::EDGE_TABLE,
        Metadata::START_RECORD,
        quant::META_KEY,
        crate::train::NONFINITE_STREAK_KEY,
        crate::train::WIOU_IOU_MEAN_KEY,
        crate::train::WIOU_IOU_MEAN_O2O_KEY,
    ] {
        assert!(!condensed_file.metadata().extra.contains_key(stale_key), "stale key `{stale_key}` survived");
    }
    assert_eq!(
        condensed_file.tensor("head.box.p3.out.bias").unwrap().to_vec::<f32>().unwrap(),
        ema_bias_before,
        "condense must prefer ema.* weights over live model weights on checkpoints"
    );
    assert_eq!(condensed_file.metadata().config.sparse_refine_layers, Some(1));
    assert_eq!(condensed_file.metadata().config.fdr_loops, Some(1));
    assert_eq!(condensed_file.metadata().config.head, "o2m");

    // Immediately load condensed.folo via Trainer::new (--weights condensed.folo) and run 1 recovery epoch.
    let ds = tiny_synth_dataset(4, &["circle", "square", "triangle"], 64, 5);
    let data = TrainData {
        train: ds.clone(),
        val: ds,
        classes: vec!["circle".into(), "square".into(), "triangle".into()],
    };
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.epochs = 1;
    cfg.batch = 2;
    cfg.imgsz = 64;
    cfg.device = "cpu".into();
    cfg.workers = 0;
    cfg.augment.mosaic = 0.0;
    let run_dir = dir.join("recovery-run");
    let mut trainer = Trainer::new(
        cfg,
        data,
        TrainOptions {
            run_dir: Some(run_dir.clone()),
            weights: Some(condensed_path),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    assert_eq!(trainer.detector().num_parameters(), report.after_params);
    let summary = trainer.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    assert!(run_dir.join("weights").join("last.folo").is_file());
}

#[test]
fn condense_supports_fused_inputs_and_v1_models_and_rejects_invalid_targets() {
    let dir = TestDir::new("vision-condense-errors");
    let v2 = make_inflated_v2_model(21);
    let v2_path = dir.join("v2.folo");
    v2.save(&v2_path).unwrap();

    // Fused v2 model can still drop o2o / sparse / fdr / cast to f16, but rejects fuse_bn.
    let v2_fused_path = dir.join("v2-fused.folo");
    v2.export(&v2_fused_path, FloatDType::F32).unwrap();
    let err = condense_file(
        &v2_fused_path,
        &dir.join("v2-fused-again.folo"),
        &CondenseOptions { fuse_bn: true, ..CondenseOptions::default() },
    )
    .unwrap_err();
    assert_eq!(err.code(), "invalid_config", "{err}");
    assert!(err.to_string().contains("already fused"), "{err}");

    let v2_fused_slim = dir.join("v2-fused-slim.folo");
    let r = condense_file(
        &v2_fused_path,
        &v2_fused_slim,
        &CondenseOptions {
            sparse_k: Some(0),
            fdr_loops: Some(0),
            drop_o2o: true,
            dtype: Some(DType::F16),
            ..CondenseOptions::default()
        },
    )
    .unwrap();
    assert!(r.fused && r.dtype == "f16" && r.after_params < r.before_params);
    run_forward_and_predictor(std::fs::read(&v2_fused_slim).unwrap());

    // v1 model supports drop_o2o / fuse_bn / dtype, rejects v2-only options.
    let mut v1_cfg = ModelConfig::new("n", 2).unwrap();
    v1_cfg.head = "o2o".into();
    let mut v1 = FoloModel::with_rng(v1_cfg, &mut Rng::seed(3)).unwrap();
    v1.set_classes(vec!["a".into(), "b".into()]).unwrap();
    v1.set_imgsz(64);
    v1.eval();
    let v1_path = dir.join("v1.folo");
    v1.save(&v1_path).unwrap();

    let assert_invalid = |src: &Path, dst: &Path, opts: &[CondenseOptions]| {
        for opt in opts {
            let e = condense_file(src, dst, opt).unwrap_err();
            assert_eq!(e.code(), "invalid_config", "{opt:?} => {e}");
        }
    };
    let v2_only = [
        CondenseOptions { sparse_k: Some(0), ..Default::default() },
        CondenseOptions { sparse_layers: Some(0), ..Default::default() },
        CondenseOptions { fdr_loops: Some(0), ..Default::default() },
    ];
    assert_invalid(&v1_path, &dir.join("bad-v1.folo"), &v2_only);
    let v1_out = dir.join("v1-slim.folo");
    let rv1 = condense_file(
        &v1_path,
        &v1_out,
        &CondenseOptions { drop_o2o: true, fuse_bn: true, dtype: Some(DType::F16), ..Default::default() },
    )
    .unwrap();
    assert!(rv1.fused && rv1.dtype == "f16" && rv1.after_params < v1.num_parameters());
    let f_v1 = ModelFile::open(&v1_out).unwrap();
    assert_eq!(f_v1.metadata().config.head, "o2m");
    let (d_v1, _) = Detector::from_file(&f_v1, Purpose::Inference).unwrap();
    assert!(!d_v1.has_o2o());

    // Invalid option & target checks on v2.
    assert_invalid(
        &v2_path,
        &dir.join("bad.folo"),
        &[
            CondenseOptions::default(),
            CondenseOptions { sparse_layers: Some(3), ..Default::default() },
            CondenseOptions { sparse_layers: Some(5), ..Default::default() },
            CondenseOptions { sparse_k: Some(64), ..Default::default() },
            CondenseOptions { sparse_k: Some(8), ..Default::default() },
            CondenseOptions { sparse_k: Some(0), sparse_layers: Some(1), ..Default::default() },
            CondenseOptions { fdr_loops: Some(3), ..Default::default() },
            CondenseOptions { fdr_loops: Some(9), ..Default::default() },
            CondenseOptions { dtype: Some(DType::U8), ..Default::default() },
        ],
    );

    // Reject dropping non-existent o2o / sparse / fdr on plain v2-o2m.
    let mut plain_v2 = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(4)).unwrap();
    plain_v2.set_classes(vec!["a".into(), "b".into()]).unwrap();
    plain_v2.set_imgsz(64);
    let plain_path = dir.join("plain-v2.folo");
    plain_v2.save(&plain_path).unwrap();
    assert_invalid(
        &plain_path,
        &dir.join("bad-plain.folo"),
        &[CondenseOptions { drop_o2o: true, ..Default::default() }],
    );
    assert_invalid(&plain_path, &dir.join("bad-plain.folo"), &v2_only);

    // Reject overwriting source file (direct and via `missing/../v2.folo`).
    let drop_o2o = [CondenseOptions { drop_o2o: true, ..Default::default() }];
    assert_invalid(&v2_path, &v2_path, &drop_o2o);
    assert_invalid(&v2_path, &dir.join("sub/../v2.folo"), &drop_o2o);
}

#[test]
fn condense_sparse_refine_iter_handles_layer_pruning_and_full_strip() {
    assert_eq!((parse_ascii_uint("+1"), parse_ascii_uint(""), parse_ascii_uint("0")), (None, None, Some(0)));
    assert_eq!(parse_indexed_prefix("layer+1.norm1.weight", "layer"), None);

    let dir = TestDir::new("vision-condense-sparse-iter");
    let cfg = FoloV2Config::new("n", 3)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(3)
        .with_sparse_refine_iter(true);
    let mut orig = FoloV2Model::with_rng(cfg, &mut Rng::seed(41)).unwrap();
    orig.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    orig.set_imgsz(64);
    orig.eval();
    // Set distinct values on iter_gamma0 and iter_gamma1 so we verify exact retention.
    let gammas = orig.head.sparse.as_ref().unwrap().iter_gammas();
    assert_eq!(gammas.len(), 2);
    folo_nn::init::constant_(&gammas[0], 0.25).unwrap();
    folo_nn::init::constant_(&gammas[1], 0.75).unwrap();
    let src_path = dir.join("iter3.folo");
    orig.save(&src_path).unwrap();
    let src_bytes = std::fs::read(&src_path).unwrap();

    // Progressive pruning: 3->2 keeps iter_gamma0, 3->1 and 3->0 clear iter_gammas, sparse_k=0 strips all sparse.
    let mut prev_params = orig.num_parameters();
    for (opts, want_k, want_layers, want_iter, absent_prefix) in [
        (
            CondenseOptions { sparse_layers: Some(2), ..Default::default() },
            Some(32),
            Some(2),
            Some(true),
            None,
        ),
        (
            CondenseOptions { sparse_layers: Some(1), ..Default::default() },
            Some(32),
            Some(1),
            None,
            Some("head.sparse.iter_gamma"),
        ),
        (
            CondenseOptions { sparse_layers: Some(0), ..Default::default() },
            Some(32),
            None,
            None,
            Some("head.sparse.iter_gamma"),
        ),
        (CondenseOptions { sparse_k: Some(0), ..Default::default() }, None, None, None, Some("head.sparse.")),
    ] {
        let (r, f, _) = condense_and_verify(&src_bytes, opts);
        assert_eq!(r.before_params, orig.num_parameters());
        assert!(r.after_params < prev_params);
        prev_params = r.after_params;
        assert_eq!(
            (
                f.metadata().config.sparse_refine_k,
                f.metadata().config.sparse_refine_layers,
                f.metadata().config.sparse_refine_iter
            ),
            (want_k, want_layers, want_iter)
        );
        if let Some(prefix) = absent_prefix {
            assert!(f.names(Namespace::Model).iter().all(|n| !n.starts_with(prefix)));
        } else {
            assert!(
                f.info("head.sparse.iter_gamma0").is_some() && f.info("head.sparse.iter_gamma1").is_none()
            );
            assert_eq!(f.tensor("head.sparse.iter_gamma0").unwrap().to_vec::<f32>().unwrap(), vec![0.25; 64]);
        }
    }
}

#[test]
fn condense_nonfinite_and_f16_overflow_return_actionable_error_codes() {
    let dir = TestDir::new("vision-condense-finite-codes");
    let dst = dir.join("existing.folo");
    std::fs::write(&dst, b"preserve-me").unwrap();

    for (seed, name, val, opts, want_code) in [
        (
            51,
            "nan.folo",
            f32::NAN,
            CondenseOptions { drop_o2o: true, ..Default::default() },
            "invalid_weights",
        ),
        (
            52,
            "big.folo",
            100_000.0,
            CondenseOptions { dtype: Some(DType::F16), ..Default::default() },
            "invalid_config",
        ),
    ] {
        let m = make_inflated_v2_model(seed);
        folo_nn::init::constant_(m.head.levels[0].box_branch.out.bias.as_ref().unwrap(), val).unwrap();
        let src = dir.join(name);
        m.save(&src).unwrap();
        let err = condense_file(&src, &dst, &opts).unwrap_err();
        assert_eq!(err.code(), want_code, "{err}");
        assert_eq!(std::fs::read(&dst).unwrap(), b"preserve-me");
    }
}
