//! End-to-end training & resume tests for opt-in Repeat-Factor Sampling (`TrainConfig::repeat_factor_t`).

use std::sync::Arc;

use folo_api::RunStatus;
use folo_data::{AugmentConfig, BBox, Image, InMemoryDataset, Sample, Split};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::train::ResumeOverrides;
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

use super::common::{StopAfter, assert_ckpts_eq, epochs_of, log_messages, train_opts};

fn imbalanced_train_data() -> TrainData {
    // N = 9 at imgsz = 64:
    // - 6 images with common class 0 (f_0 = 6/9 > 0.5 => r_0 = 1.0)
    // - 2 images with rare class 1 (f_1 = 2/9 => at t=0.5, r_1 = sqrt(2.25) = 1.5)
    // - 1 image with ultra-rare class 2 (f_2 = 1/9 => at t=0.5, r_2 = sqrt(4.5) ~= 2.1213)
    // Exact RFS epoch_len at t=0.5: base_total = 6 + 2 + 2 = 10, extra_count = floor(1.1213) = 1 => 11.
    let classes: Vec<String> = ["common", "rare", "ultra"].map(String::from).into();
    let mut train_samples = Vec::with_capacity(9);
    for k in 0..9usize {
        let mut data = vec![0u8; 64 * 64 * 3];
        for (idx, px) in data.iter_mut().enumerate() {
            *px = ((k * 37 + idx * 11) & 0xff) as u8;
        }
        let cls = match k {
            0..=5 => 0,
            6..=7 => 1,
            _ => 2,
        };
        train_samples.push(Sample {
            image: Image { width: 64, height: 64, data },
            boxes: vec![BBox::new(cls, 0.5, 0.5, 0.35, 0.35)],
            weights: None,
        });
    }
    let val_samples = vec![train_samples[0].clone(), train_samples[6].clone()];
    TrainData {
        train: Arc::new(InMemoryDataset {
            samples: train_samples,
            classes: classes.clone(),
            split: Split::Train,
        }),
        val: Arc::new(InMemoryDataset { samples: val_samples, classes: classes.clone(), split: Split::Val }),
        classes,
    }
}

fn rfs_cfg(epochs: u32, repeat_factor_t: f32) -> TrainConfig {
    TrainConfig {
        batch: 3,
        nbs: 3,
        warmup_epochs: 0.5,
        augment: AugmentConfig { mosaic: 0.5, fliplr: 0.5, close_mosaic: 1, ..AugmentConfig::none() },
        repeat_factor_t,
        ..super::micro_config(epochs)
    }
}

#[test]
fn repeat_factor_sampling_trains_increases_batches_logs_and_resumes_bit_exactly() {
    let dir = TestDir::new("train-rfs");
    let data = imbalanced_train_data();
    let (dir_off, dir_full, dir_res) = (dir.join("off"), dir.join("full"), dir.join("resumed"));

    // 1. Disabled baseline (`repeat_factor_t = 0.0`): 9 images / batch 3 => 3 batches/epoch, 6 total iters.
    let (opts_off, log_off) = train_opts(Some(&dir_off));
    let mut tr_off = Trainer::new(rfs_cfg(2, 0.0), data.clone(), opts_off).unwrap();
    assert_eq!(
        (
            tr_off.batches_per_epoch(),
            tr_off.schedule().contract().steps_per_epoch,
            tr_off.schedule().total_iters()
        ),
        (3, 3, 6)
    );
    let sum_off = tr_off.run().unwrap();
    assert_eq!((sum_off.status, sum_off.epochs_completed), (RunStatus::Completed, 2));
    assert!(
        !log_messages(&log_off).iter().any(|m| m.contains("repeat-factor sampling")),
        "disabled RFS must not emit RFS startup log"
    );
    let ckpt_off = ModelFile::open(dir_off.join("weights/last.folo")).unwrap();
    assert!(
        ckpt_off.checkpoint().unwrap().train.get("repeat_factor_t").is_none(),
        "default repeat_factor_t=0.0 must be omitted from checkpoint folo.train"
    );

    // 2. Enabled RFS (`repeat_factor_t = 0.5`): 11 samples / batch 3 => 4 batches/epoch, 8 total iters.
    let (opts_full, log_full) = train_opts(Some(&dir_full));
    let mut tr_full = Trainer::new(rfs_cfg(2, 0.5), data.clone(), opts_full).unwrap();
    assert_eq!(
        (
            tr_full.batches_per_epoch(),
            tr_full.schedule().contract().steps_per_epoch,
            tr_full.schedule().total_iters()
        ),
        (4, 4, 8)
    );
    let sum_full = tr_full.run().unwrap();
    assert_eq!(
        (sum_full.status, sum_full.epochs_completed, tr_full.schedule().step()),
        (RunStatus::Completed, 2, 8)
    );
    let msgs = log_messages(&log_full);
    assert!(
        msgs.iter().any(|m| {
            m.contains("repeat-factor sampling: t=0.5, epoch samples 9 -> 11 (1.22×, 4 batches/epoch)")
        }),
        "expected RFS startup log in {msgs:?}"
    );
    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir_full.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        (&cfg_json["train_images"], &cfg_json["batches_per_epoch"], &cfg_json["total_iters"]),
        (&serde_json::json!(9), &serde_json::json!(4), &serde_json::json!(8))
    );

    // 3. Pause after epoch 1 and `--resume`: must preserve repeat_factor_t, schedule contract, and match bit-for-bit.
    let first_opts =
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&dir_res)).0 };
    assert_eq!(
        Trainer::new(rfs_cfg(2, 0.5), data.clone(), first_opts).unwrap().run().unwrap().epochs_completed,
        1
    );
    let (opts_res2, log_res2) = train_opts(Some(&dir_res));
    let mut resumed =
        Trainer::resume(dir_res.join("weights/last.folo"), data, opts_res2, ResumeOverrides::default())
            .unwrap();
    assert_eq!(resumed.config().repeat_factor_t, 0.5);
    assert_eq!(
        (resumed.batches_per_epoch(), resumed.schedule().step(), resumed.schedule().total_iters()),
        (4, 4, 8)
    );
    assert_eq!(resumed.run().unwrap().epochs_completed, 2);

    let (ep_full, ep_res) = (&epochs_of(&log_full)[1], &epochs_of(&log_res2)[0]);
    assert_eq!(
        (ep_full.epoch, ep_full.train_loss, &ep_full.val),
        (ep_res.epoch, ep_res.train_loss, &ep_res.val)
    );
    assert_ckpts_eq(&dir_full.join("weights/last.folo"), &dir_res.join("weights/last.folo"), "rfs resume");
}

fn pseudo_data(rare_score: f32) -> TrainData {
    let mut data = imbalanced_train_data();
    let mut samples: Vec<_> = (0..data.train.len()).map(|i| data.train.get(i).unwrap()).collect();
    samples[6].weights = Some(vec![rare_score]);
    samples[7].weights = Some(vec![0.2]);
    samples[8].weights = Some(vec![0.15]);
    data.train = Arc::new(InMemoryDataset { samples, classes: data.classes.clone(), split: Split::Train });
    data
}

#[test]
fn rfs_pseudo_masks_change_epoch_length_and_resume_bit_exactly() {
    let dir = TestDir::new("rfs-positives");
    let mut cfg = TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) };
    cfg.loss.pseudo_ignore_below = 0.3;
    cfg.loss.pseudo_weight_gamma = 2.0;
    // Of the three rare images only #6 is active. Its score equals the cutoff before
    // gamma weighting. It gets two copies, for 10 samples instead of the legacy 11.
    let check = |t: &Trainer| {
        assert_eq!(t.batches_per_epoch(), 2);
        assert_eq!(t.schedule().contract().steps_per_epoch, 2);
        assert_eq!(t.schedule().total_iters(), 4);
    };
    let resumed = dir.join("resumed");
    let (full, rest) = super::common::run_and_assert_resume_bit_exact_with(
        cfg,
        &pseudo_data(0.3),
        &dir.join("full"),
        &resumed,
        "RFS positives",
        check,
        |t| {
            check(t);
            assert_eq!(t.schedule().step(), 2);
        },
    );
    assert_eq!((super::step_events(&full).len(), super::step_events(&rest).len()), (4, 2));
    let path = resumed.join("weights/last.folo");
    let file = ModelFile::open(&path).unwrap();
    assert_eq!(file.checkpoint().unwrap().train["rfs_positive_epoch_len"], 10);

    // Nine samples would also give two steps. Check the sample count before accepting a resume.
    let err = Trainer::resume(&path, pseudo_data(0.29), train_opts(None).0, ResumeOverrides::default())
        .err()
        .expect("changed sample count");
    assert!(err.to_string().contains("10 repeat-factor samples per epoch, got 9"), "{err}");
}

#[test]
fn rfs_legacy_checkpoint_keeps_counting_masks_across_saves() {
    let dir = TestDir::new("rfs-legacy");
    let data = pseudo_data(0.3);
    let cfg = TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) };
    let seed = dir.join("seed.folo");
    let legacy = dir.join("legacy.folo");
    // Recreate a pre-change checkpoint before the first step. Its schedule counted
    // all boxes even when the loss used ignore regions.
    let t = Trainer::new(cfg, data.clone(), train_opts(None).0).unwrap();
    t.save_checkpoint(&seed).unwrap();
    super::patch_safetensors_meta(&seed, &legacy, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        assert!(train.get("rfs_positive_epoch_len").is_none());
        train["loss"]["pseudo_ignore_below"] = serde_json::json!(0.3);
        map.insert("folo.train".into(), train.to_string());
    });
    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&dir)).0 };
    let mut first = super::resume(legacy, data.clone(), opts);
    assert_eq!(first.config().loss.pseudo_ignore_below, 0.3);
    assert_eq!(first.batches_per_epoch(), 3);
    assert_eq!(first.run().unwrap().epochs_completed, 1);
    let second = super::resume(dir.join("weights/last.folo"), data, train_opts(None).0);
    assert_eq!(
        (second.batches_per_epoch(), second.schedule().step(), second.schedule().total_iters()),
        (3, 3, 6)
    );
}
