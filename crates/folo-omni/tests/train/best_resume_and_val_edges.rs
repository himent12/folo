//! Regression tests for crash-safe best-checkpoint identity, standalone/corrupt resume recovery,
//! Joint non-finite rollout fitness isolation, sparse-label / rectangular / O2O `val_det_loss`,
//! and validation box-sidecar error checks.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    FrameBox, WorldBoxSidecar, WorldDataset, WorldSynthConfig, open_world, save_world_boxes,
    write_world_synth,
};
use folo_data::{ImageFormat, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer,
    load_omni_weights, save_omni_weights,
};
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_world::WorldActionConfig;

use crate::tiny_arena_model_cfg;

fn assert_models_bit_identical(a: &FoloOmniModel, b: &FoloOmniModel, label: &str) {
    let ta = a.named_tensors();
    let tb = b.named_tensors();
    assert_eq!(ta.len(), tb.len(), "{label}: tensor count mismatch");
    for (na, nb) in ta.iter().zip(&tb) {
        assert_eq!(na.name, nb.name, "{label}: tensor name mismatch");
        let va = na.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let vb = nb.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(va.len(), vb.len(), "{label}/{}: length mismatch", na.name);
        for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{label}/{}[{i}]: {x} != {y}", na.name);
        }
    }
}

fn make_tiny_vision_ds(
    dir: &TestDir,
    seed: u64,
) -> (Arc<dyn folo_data::Dataset>, Arc<dyn folo_data::Dataset>, OmniModelConfig) {
    let synth_cfg = SyntheticConfig { images: 6, imgsz: 32, seed, ..Default::default() };
    write_yolo(&synth_cfg, dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Val).clone());
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    (train_ds, val_ds, mcfg)
}

fn degrading_vision_cfg(epochs: u32) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs,
        batch_size: 4,
        lr0: 0.25,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        lr_min_ratio: 1.0,
        grad_clip: 5.0,
        use_ema: true,
        val_every: 1,
        seed: 505,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    }
}

#[test]
fn crash_recovery_promotes_staging_best_and_rejects_stale_best_in_other_run_dir() {
    let ds_dir = TestDir::new("omni-crash-rec-ds");
    let run_a = TestDir::new("omni-crash-rec-a");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 901);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(902)).unwrap();

    let mut trainer = OmniTrainer::new_vision(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        degrading_vision_cfg(3),
        Some(run_a.path().to_path_buf()),
    )
    .unwrap();
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best);
    let ep1_bytes = std::fs::read(run_a.path().join("weights/best.folo")).unwrap();

    let rep2 = trainer.train_epoch(1, None).unwrap().expect("epoch 2");
    assert!(rep2.is_best, "epoch 2 should improve over epoch 1");
    let ep2_expected = trainer.ema_model().unwrap().clone_weights().unwrap();
    let ep2_bytes = std::fs::read(run_a.path().join("weights/best.folo")).unwrap();
    assert_ne!(ep1_bytes, ep2_bytes);
    drop(trainer);

    // 1. Simulate a crash AFTER committing epoch 2's `last.folo` (pointing at `ep2_bytes` hash)
    //    and BEFORE renaming `best.staging.folo` -> `best.folo`: `best.folo` still holds epoch 1
    //    while `best.staging.folo` holds epoch 2.
    let wdir_a = run_a.path().join("weights");
    std::fs::write(wdir_a.join("best.staging.folo"), &ep2_bytes).unwrap();
    std::fs::write(wdir_a.join("best.folo"), &ep1_bytes).unwrap();

    let mut recovered = OmniTrainer::resume_vision(
        wdir_a.join("last.folo"),
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(run_a.path().to_path_buf()),
    )
    .unwrap();
    // `resume_vision` itself MUST remain strictly read-only on disk until `train_epoch()` runs
    // (so callers like `folo omni train` can claim the run-directory lock before any mutation).
    assert!(
        wdir_a.join("best.staging.folo").is_file(),
        "resume construction must remain read-only before training begins"
    );
    assert!(recovered.has_best_weights());
    let sum = recovered.run(None, None).unwrap();
    assert!(!sum.epoch_reports[0].is_best, "epoch 3 must degrade past epoch 2");
    assert!(
        !wdir_a.join("best.staging.folo").exists(),
        "train_epoch should atomically promote best.staging.folo -> best.folo"
    );
    let (promoted_disk, _) = load_omni_weights(wdir_a.join("best.folo")).unwrap();
    assert_models_bit_identical(&promoted_disk, &ep2_expected, "promoted best.folo");
    let best = recovered.into_best_model().unwrap();
    assert_models_bit_identical(&best, &ep2_expected, "crash-recovered into_best_model");

    // 2. Resume `run_a/weights/last.folo` into `run_b` which ALREADY contains an unrelated
    //    same-architecture `best.folo` from a completely different model seed.
    let run_b = TestDir::new("omni-crash-rec-b");
    let wdir_b = run_b.path().join("weights");
    std::fs::create_dir_all(&wdir_b).unwrap();
    let unrelated = FoloOmniModel::new(mcfg, &mut Rng::seed(12345)).unwrap();
    let meta = folo_omni::inspect_omni_meta(wdir_a.join("best.folo")).unwrap();
    save_omni_weights(wdir_b.join("best.folo"), &unrelated, &meta, None).unwrap();

    let mut extend_cfg = degrading_vision_cfg(4);
    extend_cfg.val_every = 0;
    let mut resumed_b = OmniTrainer::resume_vision_with_config(
        wdir_a.join("last.folo"),
        extend_cfg,
        train_ds,
        Some(val_ds),
        Some(run_b.path().to_path_buf()),
    )
    .unwrap();
    let sum_b = resumed_b.run(None, None).unwrap();
    assert_eq!(sum_b.best_epoch, Some(2));
    let best_b = resumed_b.into_best_model().unwrap();
    assert_models_bit_identical(&best_b, &ep2_expected, "stale best.folo in run_b must be replaced");
}

#[test]
fn standalone_resume_guards_mid_epoch_run_steps_and_persists_exact_peak_across_two_resumes() {
    let ds_dir = TestDir::new("omni-standalone-ds");
    let run1 = TestDir::new("omni-standalone-r1");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 911);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(912)).unwrap();

    // Part A: standalone `last.folo` saved AT exact peak (epoch 1, `best_step == step_count`)
    // without a sibling `best.folo` MUST recover epoch 1 and persist `best.folo` so a SECOND
    // resume after degraded epoch 2 still returns epoch 1!
    let mut trainer = OmniTrainer::new_vision(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        degrading_vision_cfg(4),
        Some(run1.path().to_path_buf()),
    )
    .unwrap();
    assert!(trainer.train_epoch(0, None).unwrap().unwrap().is_best);
    let ep1_expected = trainer.ema_model().unwrap().clone_weights().unwrap();

    // Copy ONLY `last.folo` (no `best.folo`) into an isolated dir for Part A.
    let standalone_peak_dir = TestDir::new("omni-standalone-peak");
    let standalone_peak = standalone_peak_dir.path().join("last.folo");
    std::fs::copy(run1.path().join("weights/last.folo"), &standalone_peak).unwrap();

    // Part B setup: now mutate `trainer` mid-epoch via `run_steps(1)` (while `epochs_completed`
    // stays 1!) and save a standalone mid-epoch checkpoint WITHOUT a sibling `best.folo`.
    let mid_outcome = trainer.run_steps(1, None, None).unwrap();
    assert_eq!(mid_outcome.steps_taken, 1);
    assert_eq!(trainer.epochs_completed(), 1);
    let mid_ckpt_dir = TestDir::new("omni-standalone-mid");
    let mid_ckpt = mid_ckpt_dir.path().join("last.folo");
    trainer.save_checkpoint(&mid_ckpt, u64::from(trainer.epochs_completed())).unwrap();
    drop(trainer);

    // Verify Part A: two consecutive resumes from `standalone_peak` preserve epoch 1!
    let dir_r1 = TestDir::new("omni-two-resume-1");
    let cfg3 = degrading_vision_cfg(4);
    let mut res1 = OmniTrainer::resume_vision_with_config(
        &standalone_peak,
        cfg3.clone(),
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(dir_r1.path().to_path_buf()),
    )
    .unwrap();
    assert!(
        !dir_r1.path().join("weights/best.folo").exists(),
        "resume construction must remain read-only before train_epoch runs"
    );
    assert!(res1.has_best_weights());
    let rep2 = res1.train_epoch(1, None).unwrap().expect("epoch 2");
    assert!(!rep2.is_best, "epoch 2 must degrade past epoch 1");
    assert!(
        dir_r1.path().join("weights/best.folo").is_file(),
        "recovered standalone exact peak must be persisted to dir_r1/weights/best.folo on epoch write"
    );
    drop(res1);

    let dir_r2 = TestDir::new("omni-two-resume-2");
    let mut cfg4 = cfg3;
    cfg4.val_every = 0;
    let mut res2 = OmniTrainer::resume_vision_with_config(
        dir_r1.path().join("weights/last.folo"),
        cfg4,
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(dir_r2.path().to_path_buf()),
    )
    .unwrap();
    let sum2 = res2.run(None, None).unwrap();
    assert_eq!(sum2.best_epoch, Some(1));
    let best2 = res2.into_best_model().unwrap();
    assert_models_bit_identical(&best2, &ep1_expected, "two consecutive resumes from standalone peak");

    // Verify Part B: resuming `mid_ckpt` (where `best.epoch == start_epoch == 1` but
    // `best_step != step_count`) must NOT misidentify mutated mid-epoch weights as `best.folo`!
    let dir_mid = TestDir::new("omni-mid-resume");
    let mut cfg_mid = degrading_vision_cfg(4);
    cfg_mid.val_every = 0;
    let mut res_mid = OmniTrainer::resume_vision_with_config(
        &mid_ckpt,
        cfg_mid,
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(dir_mid.path().to_path_buf()),
    )
    .unwrap();
    assert!(!res_mid.has_best_weights());
    assert!(
        !dir_mid.path().join("weights/best.folo").exists(),
        "mid-epoch run_steps checkpoint must NOT be misidentified as the epoch-1 peak best.folo"
    );
    let _ = res_mid.train_epoch(1, None).unwrap().expect("epoch 2");
    let final_ema = res_mid.ema_model().unwrap().clone_weights().unwrap();
    let fallback = res_mid.into_best_model().unwrap();
    assert_models_bit_identical(&fallback, &final_ema, "mid-epoch standalone fallback");

    // Part C: a hashless checkpoint (e.g. saved from a `run_dir = None` trainer) must NEVER adopt
    // an uncommitted `best.staging.folo` sitting in the same directory!
    let hashless_dir = TestDir::new("omni-hashless-staging");
    let hashless_ckpt = hashless_dir.path().join("last.folo");
    let model_h = FoloOmniModel::new(mcfg, &mut Rng::seed(912)).unwrap();
    let mut mem_trainer = OmniTrainer::new_vision(
        model_h,
        train_ds.clone(),
        Some(val_ds.clone()),
        degrading_vision_cfg(3),
        None,
    )
    .unwrap();
    assert!(mem_trainer.train_epoch(0, None).unwrap().unwrap().is_best);
    assert!(!mem_trainer.train_epoch(1, None).unwrap().unwrap().is_best);
    mem_trainer.save_checkpoint(&hashless_ckpt, 2).unwrap();
    drop(mem_trainer);
    // Drop an unrelated valid weights file at `best.staging.folo` AND `best.folo`: neither has a
    // matching `best_hash` (checkpoint has `best_step = Some`, `best_hash = None`), so both must
    // be rejected rather than silently adopted!
    std::fs::copy(run1.path().join("weights/best.folo"), hashless_dir.path().join("best.staging.folo"))
        .unwrap();
    std::fs::copy(run1.path().join("weights/best.folo"), hashless_dir.path().join("best.folo")).unwrap();
    let mut cfg_h = degrading_vision_cfg(3);
    cfg_h.val_every = 0;
    let res_h = OmniTrainer::resume_vision_with_config(
        &hashless_ckpt,
        cfg_h,
        train_ds,
        Some(val_ds),
        Some(hashless_dir.path().to_path_buf()),
    )
    .unwrap();
    assert!(
        !res_h.has_best_weights(),
        "hashless checkpoint with best_step must not adopt unverified sibling best.folo or best.staging.folo"
    );
}

#[test]
fn corrupt_best_folo_never_aborts_resume_and_recovers_or_falls_back_consistently() {
    let ds_dir = TestDir::new("omni-corrupt-best-ds");
    let run_dir = TestDir::new("omni-corrupt-best-run");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 921);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(922)).unwrap();

    let mut trainer = OmniTrainer::new_vision(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        degrading_vision_cfg(4),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    assert!(trainer.train_epoch(0, None).unwrap().unwrap().is_best);
    assert!(trainer.train_epoch(1, None).unwrap().unwrap().is_best);
    let ep2_expected = trainer.ema_model().unwrap().clone_weights().unwrap();
    let exact_peak_ckpt = run_dir.path().join("weights/last.folo");
    let exact_peak_bytes = std::fs::read(&exact_peak_ckpt).unwrap();

    // Also run degraded epoch 3 so `best.epoch (2) < start_epoch (3)`.
    assert!(!trainer.train_epoch(2, None).unwrap().unwrap().is_best);
    let degraded_ckpt_bytes = std::fs::read(&exact_peak_ckpt).unwrap();
    drop(trainer);

    // Case A: corrupt sibling `best.folo` alongside exact-peak `last.folo` -> both `run_dir = None`
    // and `run_dir = Some` succeed and recover exact peak from `last.folo`!
    let dir_a = TestDir::new("omni-corrupt-a");
    std::fs::write(dir_a.path().join("last.folo"), &exact_peak_bytes).unwrap();
    std::fs::write(dir_a.path().join("best.folo"), b"TRUNCATED_GARBAGE").unwrap();
    let mut cfg_no_val = degrading_vision_cfg(4);
    cfg_no_val.val_every = 0;

    let mut res_none_a = OmniTrainer::resume_vision_with_config(
        dir_a.path().join("last.folo"),
        cfg_no_val.clone(),
        train_ds.clone(),
        Some(val_ds.clone()),
        None,
    )
    .unwrap();
    let _ = res_none_a.train_epoch(2, None).unwrap();
    assert_models_bit_identical(
        &res_none_a.into_best_model().unwrap(),
        &ep2_expected,
        "corrupt sibling + exact peak (run_dir=None)",
    );

    let out_a = TestDir::new("omni-corrupt-a-out");
    let mut res_some_a = OmniTrainer::resume_vision_with_config(
        dir_a.path().join("last.folo"),
        cfg_no_val.clone(),
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(out_a.path().to_path_buf()),
    )
    .unwrap();
    let _ = res_some_a.train_epoch(2, None).unwrap();
    assert_models_bit_identical(
        &res_some_a.into_best_model().unwrap(),
        &ep2_expected,
        "corrupt sibling + exact peak (run_dir=Some)",
    );

    // Case B: corrupt sibling `best.folo` alongside degraded `last.folo` (`best.epoch < start_epoch`) ->
    // neither `run_dir = None` nor `run_dir = Some` aborts; both fall back cleanly to eval-mode EMA.
    let dir_b = TestDir::new("omni-corrupt-b");
    std::fs::write(dir_b.path().join("last.folo"), &degraded_ckpt_bytes).unwrap();
    std::fs::write(dir_b.path().join("best.folo"), b"TRUNCATED_GARBAGE").unwrap();

    let mut res_none_b = OmniTrainer::resume_vision_with_config(
        dir_b.path().join("last.folo"),
        cfg_no_val.clone(),
        train_ds.clone(),
        Some(val_ds.clone()),
        None,
    )
    .unwrap();
    let _ = res_none_b.train_epoch(3, None).unwrap();
    let ema_none_b = res_none_b.ema_model().unwrap().clone_weights().unwrap();
    assert_models_bit_identical(
        &res_none_b.into_best_model().unwrap(),
        &ema_none_b,
        "corrupt sibling + past peak fallback (run_dir=None)",
    );

    let out_b = TestDir::new("omni-corrupt-b-out");
    let mut res_some_b = OmniTrainer::resume_vision_with_config(
        dir_b.path().join("last.folo"),
        cfg_no_val,
        train_ds,
        Some(val_ds),
        Some(out_b.path().to_path_buf()),
    )
    .unwrap();
    let _ = res_some_b.train_epoch(3, None).unwrap();
    let ema_some_b = res_some_b.ema_model().unwrap().clone_weights().unwrap();
    assert_models_bit_identical(
        &res_some_b.into_best_model().unwrap(),
        &ema_some_b,
        "corrupt sibling + past peak fallback (run_dir=Some)",
    );
}

#[test]
fn joint_non_finite_rollout_does_not_hijack_is_best_or_invent_psnr_on_resume() {
    let ds_dir = TestDir::new("omni-nan-rollout-ds");
    let run_dir = TestDir::new("omni-nan-rollout-run");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 6,
        seed: 931,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, ds_dir.path()).unwrap();
    let loaded = open_world(ds_dir.path()).unwrap();
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.train);
    let val_ds: Arc<dyn WorldDataset> = Arc::new(loaded.val);

    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(932)).unwrap();
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 3,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: true,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 2,
        val_episodes: 1,
        val_horizon: 2,
        seed: 933,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        cfg.clone(),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();

    // Epoch 1: healthy, `val_every = 2` so `best_from_val = false` and `best.epoch = 1`.
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best);
    assert_eq!(rep1.val_psnr_1step, None);
    let ep1_best = trainer.ema_model().unwrap().clone_weights().unwrap();

    // Corrupt ONLY `dynamics.out_conv.weight` on the EMA shadow with `NaN` so validation rollouts
    // produce `val_psnr_1step = None`, while `encoder + neck + detect_head` stay finite and yield
    // `val_det_loss = Some(finite)`.
    {
        let _ng = no_grad();
        let ema_w = trainer
            .ema_model()
            .unwrap()
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name == "dynamics.out_conv.weight")
            .expect("dynamics.out_conv.weight")
            .tensor;
        let nan_t = Tensor::full_with(ema_w.dims(), f64::NAN, ema_w.dtype(), ema_w.device()).unwrap();
        ema_w.copy_from(&nan_t).unwrap();
    }

    // Epoch 2 runs validation (`val_every = 2`): `val_psnr_1step` is `None` while `val_det_loss` is
    // finite; `val_det_loss` must NOT hijack `from_val = true` or overwrite `best.folo`!
    let rep2 = trainer.train_epoch(1, None).unwrap().expect("epoch 2");
    assert_eq!(rep2.val_psnr_1step, None, "NaN dynamics rollout must yield val_psnr_1step = None");
    assert!(!rep2.is_best, "NaN dynamics rollout must never become is_best");
    assert!(
        rep2.val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0),
        "healthy perception head must still report finite val_det_loss, got {:?}",
        rep2.val_det_loss
    );
    let (disk_best_after_ep2, _) =
        folo_omni::load_omni_weights(run_dir.path().join("weights/best.folo")).unwrap();
    assert_models_bit_identical(
        &disk_best_after_ep2,
        &ep1_best,
        "NaN rollout on epoch 2 must not overwrite epoch 1 best.folo",
    );
    // Even if train_loss happened to decrease or not, `best_from_val` must remain false so resuming
    // never invents a negative `best_val_psnr` from `-val_det_loss`.
    drop(trainer);

    let mut resume_cfg = cfg;
    resume_cfg.val_every = 0;
    let mut resumed = OmniTrainer::resume_with_config(
        run_dir.path().join("weights/last.folo"),
        resume_cfg,
        train_ds,
        Some(val_ds),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert_eq!(
        sum.best_val_psnr, None,
        "resuming a Joint checkpoint with no finite val_psnr_1step must never synthesize a negative PSNR"
    );
    if !rep2.is_best && !sum.epoch_reports[0].is_best {
        let best = resumed.into_best_model().unwrap();
        assert_models_bit_identical(&best, &ep1_best, "NaN rollout must not overwrite epoch 1 best");
    }
}

#[test]
fn joint_val_det_loss_handles_sparse_labels_background_eps_rect_o2o_and_sidecar_errors() {
    // 1. Sparse labels (only frame 7 of 9 has a box, which evenly-spaced 8-frame sampling skips) +
    //    early all-background episode 0 followed by boxed episode 1 with `val_episodes = 1`!
    let ds_sparse = TestDir::new("omni-sparse-val-ds");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 8, // 9 frames per episode
        seed: 941,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, ds_sparse.path()).unwrap();
    let loaded_raw = open_world(ds_sparse.path()).unwrap();
    assert_eq!(loaded_raw.val.len(), 2);
    assert_eq!(loaded_raw.val.episode_len(0), 9);
    assert_eq!(loaded_raw.val.episode_len(1), 9);

    let ep0_id = loaded_raw.val.episode_id(0).to_string();
    let ep1_id = loaded_raw.val.episode_id(1).to_string();
    let mut sidecar = loaded_raw.val.load_boxes().unwrap().expect("val boxes");
    // Episode 0: completely empty (all background).
    for fb in sidecar.episodes.get_mut(&ep0_id).unwrap().iter_mut() {
        fb.clear();
    }
    // Episode 1: ONLY frame 7 (skipped by `sample_val_frame_indices(9, 8)`) has a GT box!
    let ep1_frames = sidecar.episodes.get_mut(&ep1_id).unwrap();
    for (fi, fb) in ep1_frames.iter_mut().enumerate() {
        fb.clear();
        if fi == 7 {
            fb.push(FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 });
        }
    }
    save_world_boxes(ds_sparse.path(), "val", &sidecar).unwrap();
    let loaded_sparse = open_world(ds_sparse.path()).unwrap();

    // Rectangular [64, 32] + `o2o_head = true` + `grad_checkpoint = true` (resizes 32x32 -> 64x32,
    // exercises O2O eval assignment config AND `into_best_model()` config/head_mode parity!).
    let classes: Vec<String> =
        folo_data::world::env_entity_classes("arena").unwrap().iter().map(|s| (*s).to_string()).collect();
    let rect_o2o_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [64, 32],
        classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes.clone())
    .with_o2o_head(true)
    .with_grad_checkpoint(true);

    let mut rect_model = FoloOmniModel::new(rect_o2o_cfg.clone(), &mut Rng::seed(942)).unwrap();
    assert_eq!(rect_model.detect_head.head_mode(), HeadMode::O2o);
    rect_model.detect_head.o2o_detach = false;

    let run_rect = TestDir::new("omni-rect-o2o-run");
    let train_cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 4,
        lr0: 1e-3,
        use_ema: true,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 1,
        val_episodes: 1, // Ep 0 is all-background; must fall through to sparse boxed Ep 1!
        val_horizon: 2,
        seed: 943,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_world(
        rect_model,
        Arc::new(loaded_sparse.train),
        Some(Arc::new(loaded_sparse.val)),
        train_cfg.clone(),
        Some(run_rect.path().to_path_buf()),
    )
    .unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert!(sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
    assert!(
        sum.epoch_reports[0].val_det_loss.is_some_and(|v| v.is_finite() && v > 0.0),
        "sparse frame-7 label in ep 1 after all-background ep 0 must yield finite val_det_loss, got {:?}",
        sum.epoch_reports[0].val_det_loss
    );
    let best = trainer.into_best_model().unwrap();
    assert!(!best.is_training());
    assert_eq!(best.detect_head.head_mode(), HeadMode::O2o);
    assert!(!best.detect_head.o2o_detach);
    assert!(best.config().grad_checkpoint);

    // 2. `OmniTrainer::new_world` rejects val_boxes.json with mismatched per-episode frame count.
    let ds_bad_len = TestDir::new("omni-bad-val-len");
    write_world_synth(&synth_cfg, ds_bad_len.path()).unwrap();
    let loaded_bad = open_world(ds_bad_len.path()).unwrap();
    let mut bad_sidecar: WorldBoxSidecar = loaded_bad.val.load_boxes().unwrap().unwrap();
    bad_sidecar.episodes.values_mut().next().unwrap().pop();
    save_world_boxes(ds_bad_len.path(), "val", &bad_sidecar).unwrap();
    let loaded_bad = open_world(ds_bad_len.path()).unwrap();
    let m_bad = FoloOmniModel::new(rect_o2o_cfg.clone(), &mut Rng::seed(944)).unwrap();
    let err_len = OmniTrainer::new_world(
        m_bad,
        Arc::new(loaded_bad.train),
        Some(Arc::new(loaded_bad.val)),
        train_cfg.clone(),
        None,
    )
    .err()
    .expect("mismatched val_boxes frame count must be rejected");
    assert!(err_len.to_string().contains("frames, expected"), "unexpected error: {err_len}");

    // 3. `OmniTrainer::new_world` rejects val_boxes.json with mismatched class order.
    let ds_bad_cls = TestDir::new("omni-bad-val-cls");
    write_world_synth(&synth_cfg, ds_bad_cls.path()).unwrap();
    let loaded_cls = open_world(ds_bad_cls.path()).unwrap();
    let mut bad_cls_sidecar = loaded_cls.val.load_boxes().unwrap().unwrap();
    bad_cls_sidecar.classes.reverse();
    save_world_boxes(ds_bad_cls.path(), "val", &bad_cls_sidecar).unwrap();
    let loaded_cls = open_world(ds_bad_cls.path()).unwrap();
    let m_cls = FoloOmniModel::new(rect_o2o_cfg, &mut Rng::seed(945)).unwrap();
    let err_cls = OmniTrainer::new_world(
        m_cls,
        Arc::new(loaded_cls.train),
        Some(Arc::new(loaded_cls.val)),
        train_cfg,
        None,
    )
    .err()
    .expect("mismatched val_boxes class order must be rejected");
    assert!(err_cls.to_string().contains("class"), "unexpected error: {err_cls}");
}

#[test]
fn rev2_o2o_vision_resume_with_val_disabled_clears_best_from_val_and_records_new_best() {
    use folo_nn::io::{BestState, CheckpointParts, FileKind, FileMetadata, save_checkpoint_any};
    use folo_omni::OmniWeightsMeta;
    use folo_world::OdeSolver;

    let ds_dir = TestDir::new("omni-rev2-o2o-ds");
    let run_dir = TestDir::new("omni-rev2-o2o-run");
    let (train_ds, val_ds, base_mcfg) = make_tiny_vision_ds(&ds_dir, 951);
    let mcfg = base_mcfg.with_o2o_head(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(952)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 1,
        seed: 953,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // Run epoch 1, then synthesize a rev-2 checkpoint (`folo.omni.objective_rev = "2"`,
    // `folo.omni.best_from_val = "true"`) simulating a pre-PR VisionOnly O2O run.
    let mut trainer =
        OmniTrainer::new_vision(model, train_ds.clone(), Some(val_ds), cfg.clone(), None).unwrap();
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best);

    let wdir = run_dir.path().join("weights");
    std::fs::create_dir_all(&wdir).unwrap();
    let ckpt_path = wdir.join("last.folo");
    trainer.save_checkpoint(&ckpt_path, 1).unwrap();
    // Rewrite checkpoint header with `folo.omni.objective_rev = "2"` by reading tensors/meta back
    // and saving a rev-2 checkpoint directly via `save_checkpoint_any`.
    let reopened = folo_nn::io::FoloFile::open(&ckpt_path).unwrap();
    let opt = cfg.build_optimizer(trainer.model()).unwrap();
    let sched = cfg.build_schedule(trainer.batches_per_epoch().max(1) as u64).unwrap();
    let mut opt = opt;
    let resumed_raw = reopened.resume(trainer.model(), opt.as_mut(), None).unwrap();
    let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, None).unwrap();
    let mut cm = meta.to_custom_metadata(FileKind::Checkpoint, None).unwrap();
    cm.extra.insert("folo.omni.best_from_val".into(), "true".into());
    cm.extra.insert("folo.omni.objective_rev".into(), "2".into());
    let train_json = serde_json::to_value(&cfg).unwrap();
    let rev2_parts = CheckpointParts {
        model: trainer.model(),
        ema: None,
        optimizer: opt.as_ref(),
        schedule: &resumed_raw.schedule,
        rng: &resumed_raw.rng,
        epoch: 1,
        best: BestState { epoch: 1, fitness: Some(-0.5) },
        train_config: &train_json,
    };
    let _ = sched;
    save_checkpoint_any(&ckpt_path, &FileMetadata::from(cm), &rev2_parts).unwrap();
    drop(trainer);

    // Resume with `val_every = 0` (`--no-val`): rev-3 migration must reset BOTH `best` AND
    // `best_from_val = false` so epoch 2 records `is_best = true` and publishes `best.folo`!
    let mut no_val_cfg = cfg;
    no_val_cfg.val_every = 0;
    let mut resumed = OmniTrainer::resume_vision_with_config(
        &ckpt_path,
        no_val_cfg,
        train_ds,
        None,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert!(
        sum.epoch_reports[0].is_best,
        "epoch 2 after rev-2 O2O best reset with val_every=0 must record is_best = true"
    );
    assert_eq!(sum.best_epoch, Some(2));
    assert!(resumed.materialized_best_path().is_some());
}
