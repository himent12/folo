//! End-to-end tests of opt-in rolling epoch weight snapshots (`keep_last_epochs`) for SWA Model Soups.

use std::path::Path;

use folo_data::AugmentConfig;
use folo_nn::io::safetensors::Container;
use folo_nn::io::{FileKind, FoloFile, ModelFile, Namespace, Purpose, SoupOptions, Source, soup_to_bytes};
use folo_test_support::TestDir;
use folo_vision::model::Detector;
use folo_vision::train::{OptimizerChoice, ResumeOverrides, recalibrate_bn_stats};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{
    StopAfter, ckpt_tensors, epochs_of, gpu_dev, gpu_lock, shapes_cfg, synth_train_data, train_opts,
};

fn tiny_data() -> TrainData {
    synth_train_data(&shapes_cfg(1, 1, 64, 7, &["circle", "square"]))
}

fn tiny_v2_cfg(epochs: u32, keep_last_epochs: u32) -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.epochs = epochs;
    cfg.batch = 1;
    cfg.nbs = 1;
    cfg.imgsz = 64;
    cfg.device = "cpu".into();
    cfg.workers = 0;
    cfg.optimizer = OptimizerChoice::Musgd;
    cfg.lr0 = 0.01;
    cfg.warmup_epochs = 0.0;
    cfg.seed = 17;
    cfg.augment = AugmentConfig::none();
    cfg.aux_head_gain = 0.3;
    cfg.ema = true;
    cfg.keep_last_epochs = keep_last_epochs;
    cfg
}

fn epoch_snapshot_files(weights_dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(weights_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("epoch_") && n.ends_with(".folo"))
        .collect();
    names.sort();
    names
}

#[test]
fn keep_last_epochs_v2_aux_head_prunes_soups_resumes_and_matches_zero_baseline() {
    let dir = TestDir::new("train-keep-last-epochs");
    let data = tiny_data();
    let (dir_on, dir_off, dir_res) = (dir.join("on"), dir.join("off"), dir.join("resumed"));

    // 1. 4-epoch folo2-n with aux_head_gain = 0.3, EMA enabled, keep_last_epochs = 2.
    let (opts_on, log_on) = train_opts(Some(&dir_on));
    let mut tr_on = Trainer::new(tiny_v2_cfg(4, 2), data.clone(), opts_on).unwrap();
    let sum_on = tr_on.run().unwrap();
    assert_eq!(sum_on.epochs_completed, 4);

    let weights_on = dir_on.join("weights");
    assert!(weights_on.join("last.folo").is_file());
    assert!(weights_on.join("best.folo").is_file());
    assert_eq!(epoch_snapshot_files(&weights_on), ["epoch_003.folo", "epoch_004.folo"]);
    assert!(!weights_on.join("epoch_001.folo").exists());
    assert!(!weights_on.join("epoch_002.folo").exists());

    // 2. Inspect every retained epoch_NNN.folo: clean unfused FileKind::Weights with complete model + ema.*,
    //    zero training-only namespaces or ema.__* counters, valid header metadata, and refused by --resume.
    for (ep, fname) in [(3u32, "epoch_003.folo"), (4u32, "epoch_004.folo")] {
        let path = weights_on.join(fname);
        let raw_header = Container::read_header(&path).unwrap();
        let raw_meta = raw_header.metadata.as_ref().unwrap();
        assert_eq!(raw_meta.get("folo.fused").map(String::as_str), Some("false"), "{fname}");
        assert_eq!(raw_meta.get("folo.epoch").map(String::as_str), Some(ep.to_string().as_str()), "{fname}");
        assert!(raw_meta.contains_key("folo.metrics"), "{fname} should record epoch validation metrics");

        let ff = FoloFile::open(&path).unwrap();
        assert_eq!(ff.file_metadata().kind(), FileKind::Weights, "{fname}");
        assert!(!ff.file_metadata().fused(), "{fname}");
        assert!(ff.checkpoint().is_none(), "{fname}");
        assert!(ff.has_ema(), "{fname}");
        assert!(!ff.names(Namespace::Model).is_empty(), "{fname}");
        assert!(!ff.names(Namespace::Ema).is_empty(), "{fname}");
        for forbidden in [
            Namespace::Optim,
            Namespace::Sched,
            Namespace::AuxHead,
            Namespace::DistillAdapter,
            Namespace::Reserved,
        ] {
            assert!(ff.names(forbidden).is_empty(), "{fname} must not contain {forbidden:?}");
        }
        assert!(
            !ff.tensor_infos().iter().any(|t| t.name.starts_with("ema.__")),
            "{fname} must not contain ema.__* counters"
        );
        assert!(
            !ff.tensor_infos()
                .iter()
                .any(|t| t.name.contains("aux_head") || t.name.contains("distill_adapter")),
            "{fname} must not mention aux_head or distill_adapter"
        );

        let mf = ff.into_model_file().unwrap();
        let (_, rep_inf) = Detector::from_file(&mf, Purpose::Inference).unwrap();
        let (_, rep_tr) = Detector::from_file(&mf, Purpose::Training).unwrap();
        assert_eq!((rep_inf.source, rep_tr.source), (Source::Ema, Source::Model));
        Detector::open(&path).unwrap();
        assert_eq!(
            Trainer::resume(&path, data.clone(), TrainOptions::default(), ResumeOverrides::default())
                .err()
                .unwrap()
                .code(),
            "invalid_config"
        );
    }

    // 3. Retained epoch_004.folo model + ema.* tensors match last.folo bit-for-bit.
    let last_weights_only: Vec<_> = ckpt_tensors(&weights_on.join("last.folo"))
        .into_iter()
        .filter(|(n, _)| {
            matches!(Namespace::of(n), Namespace::Model)
                || (Namespace::of(n) == Namespace::Ema && !n.starts_with("ema.__"))
        })
        .collect();
    assert_eq!(ckpt_tensors(&weights_on.join("epoch_004.folo")), last_weights_only);
    assert_ne!(
        ckpt_tensors(&weights_on.join("epoch_003.folo")),
        ckpt_tensors(&weights_on.join("epoch_004.folo")),
        "consecutive epoch snapshots must capture distinct weights"
    );

    // 4. Retained snapshots feed directly into `folo_nn::io::soup_to_bytes`, BN recalibration, and fusion.
    let soup_inputs =
        vec![(weights_on.join("epoch_003.folo"), 1.0_f32), (weights_on.join("epoch_004.folo"), 1.0_f32)];
    let (ema_soup_bytes, ema_summary) = soup_to_bytes(&soup_inputs, &SoupOptions::default()).unwrap();
    assert_eq!(ema_summary.sources, [Source::Ema, Source::Ema]);
    assert!(!ema_summary.fused);
    let ema_soup_file = ModelFile::from_bytes(ema_soup_bytes).unwrap();
    assert_eq!(ema_soup_file.metadata().kind, FileKind::Weights);
    assert!(!ema_soup_file.metadata().fused);
    let (mut souped_det, _) = Detector::from_file(&ema_soup_file, Purpose::Inference).unwrap();
    let recal = recalibrate_bn_stats(&souped_det, data.train.clone(), 64, 1, 0, 0, 1).unwrap();
    assert!(recal.layers > 0 && recal.batches == 1 && !recal.restored_on_nonfinite);
    souped_det.fuse().unwrap();
    assert!(souped_det.is_fused());

    let (model_soup_bytes, model_summary) =
        soup_to_bytes(&soup_inputs, &SoupOptions { use_ema: false, fuse_bn: false }).unwrap();
    assert_eq!(model_summary.sources, [Source::Model, Source::Model]);
    ModelFile::from_bytes(model_soup_bytes).unwrap();

    // 5. keep_last_epochs = 0 writes no epoch_*.folo files and keeps training bit-identical.
    let (opts_off, log_off) = train_opts(Some(&dir_off));
    let mut tr_off = Trainer::new(tiny_v2_cfg(4, 0), data.clone(), opts_off).unwrap();
    assert_eq!(tr_off.run().unwrap().epochs_completed, 4);
    assert!(epoch_snapshot_files(&dir_off.join("weights")).is_empty());
    assert_eq!(
        ckpt_tensors(&weights_on.join("last.folo")),
        ckpt_tensors(&dir_off.join("weights/last.folo")),
        "keep_last_epochs=2 vs 0 must produce bit-identical last.folo tensors"
    );
    let (ep_on, ep_off) = (epochs_of(&log_on), epochs_of(&log_off));
    assert_eq!(ep_on.len(), ep_off.len());
    for (a, b) in ep_on.iter().zip(&ep_off) {
        assert_eq!((a.epoch, a.train_loss, &a.val), (b.epoch, b.train_loss, &b.val));
    }

    // 6. --resume preserves keep_last_epochs and continues pruning seamlessly across restarts.
    let first_opts =
        TrainOptions { after_epoch: Some(Box::new(StopAfter(2))), ..train_opts(Some(&dir_res)).0 };
    assert_eq!(
        Trainer::new(tiny_v2_cfg(4, 2), data.clone(), first_opts).unwrap().run().unwrap().epochs_completed,
        2
    );
    let weights_res = dir_res.join("weights");
    assert_eq!(epoch_snapshot_files(&weights_res), ["epoch_001.folo", "epoch_002.folo"]);

    let mut resumed = Trainer::resume(
        weights_res.join("last.folo"),
        data.clone(),
        train_opts(Some(&dir_res)).0,
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_eq!(resumed.config().keep_last_epochs, 2);
    assert_eq!(resumed.run().unwrap().epochs_completed, 4);
    assert_eq!(epoch_snapshot_files(&weights_res), ["epoch_003.folo", "epoch_004.folo"]);
    assert_eq!(ckpt_tensors(&weights_on.join("last.folo")), ckpt_tensors(&weights_res.join("last.folo")));
    assert_eq!(
        ckpt_tensors(&weights_on.join("epoch_003.folo")),
        ckpt_tensors(&weights_res.join("epoch_003.folo"))
    );
    assert_eq!(
        ckpt_tensors(&weights_on.join("epoch_004.folo")),
        ckpt_tensors(&weights_res.join("epoch_004.folo"))
    );
}

#[test]
fn keep_last_epochs_handles_no_ema_v1_fusion_no_run_dir_and_gpu() {
    let dir = TestDir::new("train-keep-last-epochs-variants");
    let data = tiny_data();

    // 1. EMA disabled: model-only unfused epoch snapshots prune and load cleanly.
    let mut cfg_no_ema = super::micro_config(2);
    cfg_no_ema.ema = false;
    cfg_no_ema.augment = AugmentConfig::none();
    cfg_no_ema.keep_last_epochs = 1;
    let dir_no_ema = dir.join("no-ema");
    Trainer::new(cfg_no_ema.clone(), data.clone(), train_opts(Some(&dir_no_ema)).0).unwrap().run().unwrap();
    let w_no_ema = dir_no_ema.join("weights");
    assert_eq!(epoch_snapshot_files(&w_no_ema), ["epoch_002.folo"]);
    let nf = FoloFile::open(w_no_ema.join("epoch_002.folo")).unwrap();
    assert_eq!(nf.file_metadata().kind(), FileKind::Weights);
    assert!(!nf.file_metadata().fused() && !nf.has_ema());
    Detector::open(w_no_ema.join("epoch_002.folo")).unwrap();

    // 2. FOLO v1 with EMA enabled: retained snapshots feed directly into fused soup_to_bytes.
    let mut cfg_v1 = super::micro_config(2);
    cfg_v1.augment = AugmentConfig::none();
    cfg_v1.keep_last_epochs = 2;
    let dir_v1 = dir.join("v1");
    Trainer::new(cfg_v1.clone(), data.clone(), train_opts(Some(&dir_v1)).0).unwrap().run().unwrap();
    let w_v1 = dir_v1.join("weights");
    assert_eq!(epoch_snapshot_files(&w_v1), ["epoch_001.folo", "epoch_002.folo"]);
    let (fused_bytes, fused_sum) = soup_to_bytes(
        &[(w_v1.join("epoch_001.folo"), 0.5), (w_v1.join("epoch_002.folo"), 0.5)],
        &SoupOptions { use_ema: true, fuse_bn: true },
    )
    .unwrap();
    assert!(fused_sum.fused && fused_sum.sources == [Source::Ema, Source::Ema]);
    let fused_mf = ModelFile::from_bytes(fused_bytes).unwrap();
    assert!(fused_mf.metadata().fused);

    // 3. Without run_dir (opts_dir: None), keep_last_epochs > 0 runs cleanly.
    let mut cfg_nodir = cfg_no_ema;
    cfg_nodir.epochs = 1;
    assert_eq!(
        Trainer::new(cfg_nodir, data.clone(), train_opts(None).0).unwrap().run().unwrap().epochs_completed,
        1
    );

    // 4. GPU smoke test when a hardware GPU adapter is available.
    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let mut gpu_cfg = tiny_v2_cfg(2, 1);
        gpu_cfg.device = dev.to_string();
        let dir_gpu = dir.join("gpu");
        Trainer::new(gpu_cfg, data, train_opts(Some(&dir_gpu)).0).unwrap().run().unwrap();
        let w_gpu = dir_gpu.join("weights");
        assert_eq!(epoch_snapshot_files(&w_gpu), ["epoch_002.folo"]);
        let gf = FoloFile::open(w_gpu.join("epoch_002.folo")).unwrap();
        assert_eq!(gf.file_metadata().kind(), FileKind::Weights);
        assert!(!gf.file_metadata().fused() && gf.has_ema());
        assert!(gf.names(Namespace::AuxHead).is_empty() && gf.names(Namespace::Optim).is_empty());
    }
}
