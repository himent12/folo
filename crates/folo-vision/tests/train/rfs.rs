//! End-to-end training & resume tests for Repeat-Factor Sampling (`TrainConfig::repeat_factor_t`).

use std::sync::Arc;

use folo_api::RunStatus;
use folo_data::{AugmentConfig, BBox, Image, InMemoryDataset, Sample, Split};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::train::ResumeOverrides;
use folo_vision::{TrainConfig, TrainData, Trainer};

use super::common::{assert_ckpts_eq, epochs_of, log_messages, train_opts};
use super::{opts_stop, read_json, resume};

fn imbalanced_train_data() -> TrainData {
    // 6 common (cls 0), 2 rare (cls 1), 1 ultra-rare (cls 2) -> at t=0.5, RFS epoch_len = 11.
    let classes: Vec<String> = ["common", "rare", "ultra"].map(String::from).into();
    let train_samples: Vec<_> = (0..9usize)
        .map(|k| Sample {
            image: Image {
                width: 64,
                height: 64,
                data: (0..64 * 64 * 3).map(|i| ((k * 37 + i * 11) & 0xff) as u8).collect(),
            },
            boxes: vec![BBox::new(
                if k < 6 {
                    0
                } else if k < 8 {
                    1
                } else {
                    2
                },
                0.5,
                0.5,
                0.35,
                0.35,
            )],
            weights: None,
        })
        .collect();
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
fn repeat_factor_sampling_pseudo_masks_legacy_and_bit_exact_resume() {
    let (dir, data) = (TestDir::new("train-rfs"), imbalanced_train_data());
    let (dir_off, dir_full, dir_res) = (dir.join("off"), dir.join("full"), dir.join("resumed"));

    // 1. Disabled baseline vs enabled RFS (9 -> 11 samples, 3 -> 4 batches/epoch) + resume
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
    assert_eq!(tr_off.run().unwrap().epochs_completed, 2);
    assert!(!log_messages(&log_off).iter().any(|m| m.contains("repeat-factor sampling")));
    assert!(
        ModelFile::open(dir_off.join("weights/last.folo"))
            .unwrap()
            .checkpoint()
            .unwrap()
            .train
            .get("repeat_factor_t")
            .is_none()
    );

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
    assert!(log_messages(&log_full).iter().any(|m| {
        m.contains("repeat-factor sampling: t=0.5, epoch samples 9 -> 11 (1.22×, 4 batches/epoch)")
    }));
    let cfg_json = read_json(dir_full.join("config.json"));
    assert_eq!(
        (&cfg_json["train_images"], &cfg_json["batches_per_epoch"], &cfg_json["total_iters"]),
        (&serde_json::json!(9), &serde_json::json!(4), &serde_json::json!(8))
    );

    assert_eq!(
        Trainer::new(rfs_cfg(2, 0.5), data.clone(), opts_stop(&dir_res, 1))
            .unwrap()
            .run()
            .unwrap()
            .epochs_completed,
        1
    );
    let (opts_res2, log_res2) = train_opts(Some(&dir_res));
    let mut resumed = resume(dir_res.join("weights/last.folo"), data, opts_res2);
    assert_eq!(
        (
            resumed.config().repeat_factor_t,
            resumed.batches_per_epoch(),
            resumed.schedule().step(),
            resumed.schedule().total_iters()
        ),
        (0.5, 4, 4, 8)
    );
    assert_eq!(resumed.run().unwrap().epochs_completed, 2);
    let (ep_f, ep_r) = (&epochs_of(&log_full)[1], &epochs_of(&log_res2)[0]);
    assert_eq!((ep_f.epoch, ep_f.train_loss, &ep_f.val), (ep_r.epoch, ep_r.train_loss, &ep_r.val));
    assert_ckpts_eq(&dir_full.join("weights/last.folo"), &dir_res.join("weights/last.folo"), "rfs resume");

    // 2. RFS with pseudo_ignore_below counts only active positives (10 samples) and validates on resume
    let mut pcfg = TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) };
    (pcfg.loss.pseudo_ignore_below, pcfg.loss.pseudo_weight_gamma) = (0.3, 2.0);
    let check = |t: &Trainer| {
        assert_eq!(
            (t.batches_per_epoch(), t.schedule().contract().steps_per_epoch, t.schedule().total_iters()),
            (2, 2, 4)
        )
    };
    let p_res = dir.join("p-resumed");
    let (pf, pr) = super::common::run_and_assert_resume_bit_exact_with(
        pcfg,
        &pseudo_data(0.3),
        &dir.join("p-full"),
        &p_res,
        "RFS positives",
        check,
        |t| {
            check(t);
            assert_eq!(t.schedule().step(), 2);
        },
    );
    assert_eq!((super::step_events(&pf).len(), super::step_events(&pr).len()), (4, 2));
    let p_last = p_res.join("weights/last.folo");
    assert_eq!(ModelFile::open(&p_last).unwrap().checkpoint().unwrap().train["rfs_positive_epoch_len"], 10);
    let err = Trainer::resume(&p_last, pseudo_data(0.29), train_opts(None).0, ResumeOverrides::default())
        .err()
        .unwrap();
    assert!(err.to_string().contains("10 repeat-factor samples per epoch, got 9"));

    // 3. Legacy checkpoint without rfs_positive_epoch_len keeps counting masked boxes across saves
    let pdata = pseudo_data(0.3);
    let (seed_p, legacy_p, leg_dir) = (dir.join("seed.folo"), dir.join("legacy.folo"), dir.join("leg"));
    Trainer::new(TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) }, pdata.clone(), train_opts(None).0)
        .unwrap()
        .save_checkpoint(&seed_p)
        .unwrap();
    super::patch_safetensors_meta(&seed_p, &legacy_p, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        assert!(train.get("rfs_positive_epoch_len").is_none());
        train["loss"]["pseudo_ignore_below"] = serde_json::json!(0.3);
        map.insert("folo.train".into(), train.to_string());
    });
    let mut first = resume(legacy_p, pdata.clone(), opts_stop(&leg_dir, 1));
    assert_eq!(
        (
            first.config().loss.pseudo_ignore_below,
            first.batches_per_epoch(),
            first.run().unwrap().epochs_completed
        ),
        (0.3, 3, 1)
    );
    let second = resume(leg_dir.join("weights/last.folo"), pdata, train_opts(None).0);
    assert_eq!(
        (second.batches_per_epoch(), second.schedule().step(), second.schedule().total_iters()),
        (3, 3, 6)
    );
}
