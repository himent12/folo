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
    TrainConfig {
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.01,
        aux_head_gain: 0.3,
        backbone_lr_scale: 0.1,
        backbone_layer_decay: 0.75,
        ema: true,
        keep_last_epochs,
        seed: 17,
        ..crate::common::tiny_v2(epochs, 1)
    }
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

#[track_caller]
fn assert_clean_weights_snapshot(path: &Path, want_ema: bool) -> FoloFile {
    let ff = FoloFile::open(path).unwrap();
    assert_eq!(ff.file_metadata().kind(), FileKind::Weights, "{path:?}");
    assert!(!ff.file_metadata().fused() && ff.checkpoint().is_none() && ff.has_ema() == want_ema, "{path:?}");
    assert!(!ff.names(Namespace::Model).is_empty() && ff.names(Namespace::Ema).is_empty() == !want_ema);
    for forbidden in [
        Namespace::Optim,
        Namespace::Sched,
        Namespace::AuxHead,
        Namespace::DistillAdapter,
        Namespace::Lora,
        Namespace::Reserved,
    ] {
        assert!(ff.names(forbidden).is_empty(), "{path:?} must not contain {forbidden:?}");
    }
    assert!(
        !ff.tensor_infos().iter().any(|t| t.name.starts_with("ema.__")
            || t.name.contains("aux_head")
            || t.name.contains("distill_adapter")),
        "{path:?} leaked training-only tensors"
    );
    ff
}

#[test]
fn keep_last_epochs_v2_aux_head_prunes_soups_resumes_and_matches_zero_baseline() {
    let dir = TestDir::new("train-keep-last-epochs");
    let data = tiny_data();
    let (dir_on, dir_off, dir_res) = (dir.join("on"), dir.join("off"), dir.join("resumed"));

    // 1. 4-epoch folo2-n with aux_head_gain = 0.3, EMA enabled, keep_last_epochs = 2.
    let (opts_on, log_on) = train_opts(Some(&dir_on));
    let mut tr_on = Trainer::new(tiny_v2_cfg(4, 2), data.clone(), opts_on).unwrap();
    assert_eq!(tr_on.run().unwrap().epochs_completed, 4);

    let weights_on = dir_on.join("weights");
    assert!(weights_on.join("last.folo").is_file() && weights_on.join("best.folo").is_file());
    assert_eq!(epoch_snapshot_files(&weights_on), ["epoch_003.folo", "epoch_004.folo"]);
    assert!(!weights_on.join("epoch_001.folo").exists() && !weights_on.join("epoch_002.folo").exists());

    // 2. Keep only retained epoch_NNN.folo; verify unfused weights, metadata, and resume refusal.
    for (ep, fname) in [(3u32, "epoch_003.folo"), (4u32, "epoch_004.folo")] {
        let path = weights_on.join(fname);
        let meta = Container::read_header(&path).unwrap().metadata.unwrap();
        assert_eq!(meta.get("folo.fused").map(String::as_str), Some("false"), "{fname}");
        assert_eq!(meta.get("folo.epoch").map(String::as_str), Some(ep.to_string().as_str()), "{fname}");
        assert!(meta.contains_key("folo.metrics"), "{fname}");

        let mf = assert_clean_weights_snapshot(&path, true).into_model_file().unwrap();
        assert_eq!(
            (
                Detector::from_file(&mf, Purpose::Inference).unwrap().1.source,
                Detector::from_file(&mf, Purpose::Training).unwrap().1.source,
            ),
            (Source::Ema, Source::Model)
        );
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
            Namespace::of(n) == Namespace::Model
                || (Namespace::of(n) == Namespace::Ema && !n.starts_with("ema.__"))
        })
        .collect();
    assert_eq!(ckpt_tensors(&weights_on.join("epoch_004.folo")), last_weights_only);
    assert_ne!(
        ckpt_tensors(&weights_on.join("epoch_003.folo")),
        ckpt_tensors(&weights_on.join("epoch_004.folo"))
    );

    // 4. Retained snapshots feed directly into `soup_to_bytes`, BN recalibration, and fusion.
    let soup_inputs =
        vec![(weights_on.join("epoch_003.folo"), 1.0_f32), (weights_on.join("epoch_004.folo"), 1.0_f32)];
    let (ema_bytes, ema_sum) = soup_to_bytes(&soup_inputs, &SoupOptions::default()).unwrap();
    let ema_file = ModelFile::from_bytes(ema_bytes).unwrap();
    assert!(
        !ema_sum.fused
            && ema_sum.sources == [Source::Ema; 2]
            && ema_file.metadata().kind == FileKind::Weights
            && !ema_file.metadata().fused
    );
    let (mut souped_det, _) = Detector::from_file(&ema_file, Purpose::Inference).unwrap();
    let recal = recalibrate_bn_stats(&souped_det, data.train.clone(), 64, 1, 0, 0, 1).unwrap();
    assert!(recal.layers > 0 && recal.batches == 1 && !recal.restored_on_nonfinite);
    souped_det.fuse().unwrap();
    assert!(souped_det.is_fused());

    let (model_bytes, model_sum) =
        soup_to_bytes(&soup_inputs, &SoupOptions { use_ema: false, fuse_bn: false }).unwrap();
    assert_eq!(model_sum.sources, [Source::Model; 2]);
    ModelFile::from_bytes(model_bytes).unwrap();

    // 5. keep_last_epochs = 0 writes no epoch_*.folo files and keeps training bit-identical.
    let (opts_off, log_off) = train_opts(Some(&dir_off));
    assert_eq!(
        Trainer::new(tiny_v2_cfg(4, 0), data.clone(), opts_off).unwrap().run().unwrap().epochs_completed,
        4
    );
    assert!(epoch_snapshot_files(&dir_off.join("weights")).is_empty());
    assert_eq!(ckpt_tensors(&weights_on.join("last.folo")), ckpt_tensors(&dir_off.join("weights/last.folo")));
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
        data,
        train_opts(Some(&dir_res)).0,
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_eq!(resumed.config().backbone_layer_decay, 0.75);
    assert_eq!(tr_on.param_groups().len(), resumed.param_groups().len());
    for (saved, loaded) in tr_on.param_groups().iter().zip(resumed.param_groups()) {
        assert_eq!((&saved.name, saved.base_lr), (&loaded.name, loaded.base_lr));
    }
    assert_eq!((resumed.config().keep_last_epochs, resumed.run().unwrap().epochs_completed), (2, 4));
    assert_eq!(epoch_snapshot_files(&weights_res), ["epoch_003.folo", "epoch_004.folo"]);
    for name in ["last.folo", "epoch_003.folo", "epoch_004.folo"] {
        assert_eq!(ckpt_tensors(&weights_on.join(name)), ckpt_tensors(&weights_res.join(name)), "{name}");
    }
}

#[test]
fn keep_last_epochs_handles_no_ema_v1_fusion_no_run_dir_and_gpu() {
    let (dir, data) = (TestDir::new("train-keep-last-epochs-variants"), tiny_data());
    let run = |cfg: TrainConfig, sub: Option<&str>| {
        let out = sub.map(|s| dir.join(s));
        let sum = Trainer::new(cfg, data.clone(), train_opts(out.as_deref()).0).unwrap().run().unwrap();
        (sum.epochs_completed, out.map(|p| p.join("weights")))
    };

    let cfg_no_ema = TrainConfig {
        ema: false,
        augment: AugmentConfig::none(),
        keep_last_epochs: 1,
        ..super::micro_config(2)
    };
    let w_no_ema = run(cfg_no_ema.clone(), Some("no-ema")).1.unwrap();
    assert_eq!(epoch_snapshot_files(&w_no_ema), ["epoch_002.folo"]);
    let _ = assert_clean_weights_snapshot(&w_no_ema.join("epoch_002.folo"), false);
    Detector::open(w_no_ema.join("epoch_002.folo")).unwrap();

    let w_v1 = run(
        TrainConfig { augment: AugmentConfig::none(), keep_last_epochs: 2, ..super::micro_config(2) },
        Some("v1"),
    )
    .1
    .unwrap();
    assert_eq!(epoch_snapshot_files(&w_v1), ["epoch_001.folo", "epoch_002.folo"]);
    let (fused_bytes, fused_sum) = soup_to_bytes(
        &[(w_v1.join("epoch_001.folo"), 0.5), (w_v1.join("epoch_002.folo"), 0.5)],
        &SoupOptions { use_ema: true, fuse_bn: true },
    )
    .unwrap();
    assert!(
        fused_sum.fused
            && fused_sum.sources == [Source::Ema; 2]
            && ModelFile::from_bytes(fused_bytes).unwrap().metadata().fused
    );
    assert_eq!(run(TrainConfig { epochs: 1, ..cfg_no_ema }, None).0, 1);

    let _lock = gpu_lock();
    if let Some(dev) = gpu_dev() {
        let w_gpu = run(TrainConfig { device: dev.to_string(), ..tiny_v2_cfg(2, 1) }, Some("gpu")).1.unwrap();
        assert_eq!(epoch_snapshot_files(&w_gpu), ["epoch_002.folo"]);
        let _ = assert_clean_weights_snapshot(&w_gpu.join("epoch_002.folo"), true);
    }
}
