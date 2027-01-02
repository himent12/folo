//! End-to-end training & resume tests for Repeat-Factor Sampling (`TrainConfig::repeat_factor_t`).

use std::sync::Arc;

use crate::*;
use folo_api::RunStatus;
use folo_data::{AugmentConfig, BBox, Image, InMemoryDataset, Sample, Split};
use folo_vision::train::ResumeOverrides;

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
            boxes: vec![BBox::new(if k < 6 { 0 } else { u32::from(k >= 8) + 1 }, 0.5, 0.5, 0.35, 0.35)],
            weights: None,
        })
        .collect();
    let val_samples = vec![train_samples[0].clone(), train_samples[6].clone()];
    let mk = |samples, split| Arc::new(InMemoryDataset { samples, classes: classes.clone(), split });
    TrainData { train: mk(train_samples, Split::Train), val: mk(val_samples, Split::Val), classes }
}

fn rfs_cfg(epochs: u32, repeat_factor_t: f32) -> TrainConfig {
    let mut c = micro_config(epochs);
    (c.batch, c.nbs, c.warmup_epochs, c.repeat_factor_t) = (3, 3, 0.5, repeat_factor_t);
    c.augment = AugmentConfig { mosaic: 0.5, fliplr: 0.5, close_mosaic: 1, ..AugmentConfig::none() };
    c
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
    let sched_stats = |t: &Trainer| {
        (t.batches_per_epoch(), t.schedule().contract().steps_per_epoch, t.schedule().total_iters())
    };
    let (opts_off, log_off) = train_opts(Some(&dir_off));
    let mut tr_off = Trainer::new(rfs_cfg(2, 0.0), data.clone(), opts_off).unwrap();
    assert_eq!(sched_stats(&tr_off), (3, 3, 6));
    assert_eq!(tr_off.run().unwrap().epochs_completed, 2);
    assert!(!log_messages(&log_off).iter().any(|m| m.contains("repeat-factor sampling")));
    assert!(
        mf(dir_off.join("weights/last.folo")).checkpoint().unwrap().train.get("repeat_factor_t").is_none()
    );

    let (opts_full, log_full) = train_opts(Some(&dir_full));
    let mut tr_full = Trainer::new(rfs_cfg(2, 0.5), data.clone(), opts_full).unwrap();
    assert_eq!(sched_stats(&tr_full), (4, 4, 8));
    let sum_full = tr_full.run().unwrap();
    assert_eq!(
        (sum_full.status, sum_full.epochs_completed, tr_full.schedule().step()),
        (RunStatus::Completed, 2, 8)
    );
    let needle = "repeat-factor sampling: t=0.5, epoch samples 9 -> 11 (1.22×, 4 batches/epoch)";
    assert!(log_messages(&log_full).iter().any(|m| m.contains(needle)));
    let cfg_json = read_json(dir_full.join("config.json"));
    assert_eq!(
        (&cfg_json["train_images"], &cfg_json["batches_per_epoch"], &cfg_json["total_iters"]),
        (&serde_json::json!(9), &serde_json::json!(4), &serde_json::json!(8))
    );

    assert_eq!(run_tr(rfs_cfg(2, 0.5), data.clone(), opts_stop(&dir_res, 1)).epochs_completed, 1);
    let (opts_res2, log_res2) = train_opts(Some(&dir_res));
    let mut resumed = resume(dir_res.join("weights/last.folo"), data, opts_res2);
    assert_eq!((resumed.config().repeat_factor_t, resumed.schedule().step()), (0.5, 4));
    assert_eq!(sched_stats(&resumed), (4, 4, 8));
    assert_eq!(resumed.run().unwrap().epochs_completed, 2);
    let (ep_f, ep_r) = (&epochs_of(&log_full)[1], &epochs_of(&log_res2)[0]);
    assert_eq!((ep_f.epoch, ep_f.train_loss, &ep_f.val), (ep_r.epoch, ep_r.train_loss, &ep_r.val));
    assert_ckpts_eq(&dir_full.join("weights/last.folo"), &dir_res.join("weights/last.folo"), "rfs resume");

    // 2. RFS with pseudo_ignore_below counts only active positives (10 samples) and validates on resume
    let mut pcfg = TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) };
    (pcfg.loss.pseudo_ignore_below, pcfg.loss.pseudo_weight_gamma) = (0.3, 2.0);
    let check = |t: &Trainer| assert_eq!(sched_stats(t), (2, 2, 4));
    let p_res = dir.join("p-resumed");
    let (pf, pr) = run_and_assert_resume_bit_exact_with(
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
    assert_eq!((step_events(&pf).len(), step_events(&pr).len()), (4, 2));
    let p_last = p_res.join("weights/last.folo");
    assert_eq!(mf(&p_last).checkpoint().unwrap().train["rfs_positive_epoch_len"], 10);
    let err = Trainer::resume(&p_last, pseudo_data(0.29), train_opts(None).0, ResumeOverrides::default())
        .err()
        .unwrap();
    assert!(err.to_string().contains("10 repeat-factor samples per epoch, got 9"));

    // 3. Legacy checkpoint without rfs_positive_epoch_len keeps counting masked boxes across saves
    let pdata = pseudo_data(0.3);
    let (seed_p, legacy_p, leg_dir) = (dir.join("seed.folo"), dir.join("legacy.folo"), dir.join("leg"));
    let leg_cfg = TrainConfig { batch: 5, nbs: 5, ..rfs_cfg(2, 0.5) };
    Trainer::new(leg_cfg, pdata.clone(), train_opts(None).0).unwrap().save_checkpoint(&seed_p).unwrap();
    patch_safetensors_meta(&seed_p, &legacy_p, |map| {
        let mut train: serde_json::Value = serde_json::from_str(&map["folo.train"]).unwrap();
        assert!(train.get("rfs_positive_epoch_len").is_none());
        train["loss"]["pseudo_ignore_below"] = serde_json::json!(0.3);
        map.insert("folo.train".into(), train.to_string());
    });
    let mut first = resume(legacy_p, pdata.clone(), opts_stop(&leg_dir, 1));
    assert_eq!((first.config().loss.pseudo_ignore_below, first.batches_per_epoch()), (0.3, 3));
    assert_eq!(first.run().unwrap().epochs_completed, 1);
    let second = resume(leg_dir.join("weights/last.folo"), pdata, train_opts(None).0);
    assert_eq!(
        (second.batches_per_epoch(), second.schedule().step(), second.schedule().total_iters()),
        (3, 3, 6)
    );
}
