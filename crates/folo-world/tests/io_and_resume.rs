//! `.folo` (`TaskKind::World`) weights/F16/from-bytes round-trips, spec-1/spec-2 legacy compat,
//! and `WorldTrainer` bit-exact checkpoint resume, stop-flag cancellation, and `WorldEvent` tests.

#[path = "common/mod.rs"]
mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use common::{
    continuous_space, flow_raw, perturb_layers, record_env_dataset, rollout_e, seq_loader, state_bits, t_f32,
    t_u32, tiny_cfg, tiny_cont_cfg, tiny_train_cfg, verify_bit_exact_resume, verify_world_io_and_f16,
};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{Action, ActionSpace, InMemoryWorldDataset};
use folo_nn::Module;
use folo_nn::io::{BestState, FoloFile, ModelFile, RngState, TaskKind};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WORLD_FORMAT_SPEC, WORLD_FORMAT_SPEC_V1,
    WORLD_FORMAT_SPEC_V2, WorldActionConfig, WorldCheckpointParts, WorldModel, WorldModelConfig,
    WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta, export_world_f16,
    inspect_world_meta, load_world_weights, load_world_weights_from_bytes, save_world_checkpoint,
    save_world_weights, write_world_weights_to_bytes,
};

fn save_legacy_ckpt(path: &Path, spec: u32, cfg: &WorldTrainConfig, ds: &Arc<InMemoryWorldDataset>) {
    let model = FlowWorldModel::new_for_spec(
        cfg.model.clone(),
        spec,
        &mut Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x1717_0001])),
    )
    .unwrap();
    let ema = folo_nn::ModelEma::with_power(
        model.clone_structure(cfg.seed.wrapping_add(1)).unwrap(),
        &model,
        cfg.ema_power,
    )
    .unwrap();
    let opt = cfg.build_optimizer(&model).unwrap();
    let loader = seq_loader(ds.clone(), cfg.batch_size, cfg.model.context_len, cfg.model.image_size);
    let sched = cfg.build_schedule(loader.batches_per_epoch() as u64).unwrap();
    let meta = WorldWeightsMeta::new_with_spec(
        cfg.model.clone(),
        spec,
        cfg.sample.solver,
        cfg.sample.num_steps,
        Some(ds.action_space.clone()),
    )
    .unwrap();
    let rng = RngState {
        seed: cfg.seed,
        streams: BTreeMap::from([("flow".into(), Rng::seed(folo_data::mix_seed(&[cfg.seed, 0xF100_0001])))]),
    };
    let tjson = serde_json::to_value(cfg).unwrap();
    save_world_checkpoint(
        path,
        &WorldCheckpointParts {
            model: &model,
            meta: &meta,
            ema: Some(&ema),
            optimizer: opt.as_ref(),
            schedule: &sched,
            scaler: None,
            rng: &rng,
            epoch: 1,
            best: BestState::default(),
            best_from_val: false,
            train_config: &tjson,
            metrics: None,
        },
    )
    .unwrap();
}

#[test]
fn folo_world_weights_from_bytes_and_f16_export() {
    let dir = TestDir::new("world-io");
    let mut rng = Rng::seed(11);
    let cfg = tiny_cfg(32, 2, 9).with_reward_done(true);
    let src = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    perturb_layers(&src, 11, 0.1, &["out_conv."]);
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Midpoint, 2, None).unwrap();
    let _g = no_grad();
    let (x, ctx) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 1.0, &mut rng),
    );
    verify_world_io_and_f16(
        dir.path(),
        "world",
        &src,
        &meta,
        &x,
        &ctx,
        &t_f32(&[0.5], [1]),
        &t_f32(&[0.0], [1]),
        &t_u32(&[2], [1]),
        None,
        5e-2,
    );
    let f32_path = dir.join("world.folo");
    assert!(
        ModelFile::open(&f32_path).is_err() && FoloFile::open(&f32_path).unwrap().task() == TaskKind::World
    );
}

#[test]
fn trainer_checkpoint_bit_exact_resume_and_events() {
    let dir = TestDir::new("world-resume");
    let ds = record_env_dataset("arena", 32, 2, 8, 17, Split::Train);

    for opt in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let base_cfg = WorldTrainConfig {
            flow: FlowObjectiveConfig { context_noise_prob: 0.5, cfg_drop_prob: 0.1, ..Default::default() },
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            optimizer: opt,
            lr0: 1e-3,
            warmup_iters: 2,
            seed: 55,
            ..tiny_train_cfg(32, 2, 9, 2)
        };
        verify_bit_exact_resume(&dir.join(format!("run-{opt:?}")), base_cfg, ds.clone(), None);
    }
}

#[test]
fn a_damaged_checkpoint_is_refused() {
    let dir = TestDir::new("world-damaged");
    let ds = record_env_dataset("arena", 32, 1, 8, 29, Split::Train);
    let cfg = |epochs| WorldTrainConfig { batch_size: 2, ..tiny_train_cfg(32, 2, 9, epochs) };
    let first = WorldTrainConfig { save_dir: Some(dir.join("run")), ..cfg(1) };
    WorldTrainer::new(first, ds.clone(), None).unwrap().train().unwrap();
    let good = std::fs::read(dir.join("run/weights/last.folo")).unwrap();
    let (mut zeros, mut one_bit) = (good.clone(), good.clone());
    zeros[good.len() / 2..].fill(0);
    *one_bit.last_mut().unwrap() ^= 1;
    // As a file of an older FOLO, which has no checksum.
    let mut unmarked = zeros.clone();
    let key = b"data_crc32";
    let at = unmarked.windows(key.len()).position(|w| w == key).unwrap();
    unmarked[at..at + key.len()].copy_from_slice(b"other_name");

    let path = dir.join("last.folo");
    for (bytes, refused) in [(&good, false), (&zeros, true), (&one_bit, true), (&unmarked, false)] {
        std::fs::write(&path, bytes).unwrap();
        let message = WorldTrainer::resume(&path, cfg(2), ds.clone(), None).err().map(|e| e.to_string());
        assert_eq!(message.is_some(), refused, "{message:?}");
        if let Some(message) = message {
            let says = format!("{} does not match its checksum", folo_api::json::path(&path));
            assert!(message.contains(&says) && message.ends_with("Otherwise start a new run"), "{message}");
        }
    }
}

#[test]
fn accumulation_beyond_an_epoch_takes_one_step_per_epoch() {
    let ds = record_env_dataset("arena", 32, 1, 8, 23, Split::Train);
    let run = |grad_accum_steps| {
        let cfg = WorldTrainConfig { grad_accum_steps, batch_size: 2, ..tiny_train_cfg(32, 2, 9, 2) };
        let mut trainer = WorldTrainer::new(cfg, ds.clone(), None).unwrap();
        let summary = trainer.train().unwrap();
        (summary.steps_completed, summary.final_train_loss, state_bits(trainer.model()))
    };
    let longest = run(usize::MAX);
    assert_eq!(longest.0, 2);
    assert!(longest == run(1000));
}

#[test]
fn resize_resume_validation_f32_nan_and_metadata_regressions() {
    let dir = TestDir::new("world-r1-reg");
    let cfg32 = tiny_cfg(32, 2, 9);
    let model32 = flow_raw(cfg32.clone(), 302);
    let wrong_meta = WorldWeightsMeta::new(tiny_cfg(64, 2, 9), OdeSolver::Euler, 1, None).unwrap();
    assert!(
        write_world_weights_to_bytes(&model32, &wrong_meta, None).is_err()
            && save_world_weights(dir.join("bad.folo"), &model32, &wrong_meta, None).is_err()
            && export_world_f16(dir.join("bad-f16.folo"), &model32, &wrong_meta, None).is_err()
            && WorldWeightsMeta::new(cfg32.clone(), OdeSolver::Euler, 1, Some(continuous_space(2))).is_err()
    );

    // 64x64 dataset without rewards/dones resized cleanly to 32x32 + absent-label loss skipping.
    let mut ds64 = (*record_env_dataset("arena", 64, 1, 8, 19, Split::Train)).clone();
    ds64.has_rewards = false;
    ds64.has_dones = false;
    ds64.episodes[0].transitions.rewards = None;
    ds64.episodes[0].transitions.dones = None;
    let ds64 = Arc::new(ds64);

    let train_cfg = WorldTrainConfig {
        grad_accum_steps: 2,
        lr0: 1e-3,
        seed: 77,
        eval_every: 1,
        eval_episodes: 1,
        eval_horizon: 2,
        save_dir: Some(dir.join("resize-run")),
        ..tiny_train_cfg(32, 2, 9, 1)
    };
    let sum =
        WorldTrainer::new(train_cfg.clone(), ds64.clone(), Some(ds64.clone())).unwrap().train().unwrap();
    assert!(
        sum.epochs_completed == 1
            && sum.final_train_loss.reward == 0.0
            && sum.final_train_loss.done == 0.0
            && sum.best_val_psnr.is_some()
    );

    // Resume rejects mismatched seed/batch_size/amp; accepts grad_checkpoint/sample/extended epochs/new save_dir.
    let ckpt = dir.join("resize-run/weights/last.folo");
    for bad in [
        WorldTrainConfig { seed: 999, ..train_cfg.clone() },
        WorldTrainConfig { batch_size: 2, ..train_cfg.clone() },
        WorldTrainConfig { amp: true, ..train_cfg.clone() },
    ] {
        assert!(WorldTrainer::resume(&ckpt, bad, ds64.clone(), None).is_err());
    }

    let mut ext_cfg = WorldTrainConfig {
        sample: SampleConfig::new(OdeSolver::Midpoint, 2),
        epochs: 2,
        eval_every: 0,
        save_dir: Some(dir.join("resize-resumed")),
        ..train_cfg.clone()
    };
    ext_cfg.model.grad_checkpoint = true;
    let rsum = WorldTrainer::resume(&ckpt, ext_cfg.clone(), ds64.clone(), None).unwrap().train().unwrap();
    assert_eq!((rsum.epochs_completed, rsum.best_val_psnr), (2, sum.best_val_psnr));
    let (rlast, rbest) =
        (dir.join("resize-resumed/weights/last.folo"), dir.join("resize-resumed/weights/best.folo"));
    assert!(rlast.is_file() && rbest.is_file());
    let rmeta = inspect_world_meta(&rlast).unwrap();
    assert!(
        rmeta.model.grad_checkpoint
            && rmeta.default_solver == OdeSolver::Midpoint
            && rmeta.default_denoise_steps == 2
    );
    let _ = load_world_weights(&rlast).unwrap();
    let _ = inspect_world_meta(&rbest).unwrap();
    let _ =
        WorldTrainer::resume(&rlast, WorldTrainConfig { epochs: 3, ..ext_cfg.clone() }, ds64.clone(), None)
            .unwrap();
    assert!(
        WorldTrainer::resume(&rlast, WorldTrainConfig { epochs: 1, ..ext_cfg }, ds64.clone(), None).is_err()
    );

    // Eager val_ds & resume action-space mismatch rejection (wrong kind & reordered discrete names).
    let bad_val = Arc::new(InMemoryWorldDataset {
        split: Split::Val,
        action_space: continuous_space(2),
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: false,
        has_dones: false,
        episodes: Vec::new(),
    });
    assert!(WorldTrainer::new(train_cfg.clone(), ds64.clone(), Some(bad_val)).is_err());
    let mut names = match &ds64.action_space {
        ActionSpace::Discrete { names } => names.clone(),
        _ => unreachable!(),
    };
    names.swap(0, 1);
    let reordered =
        Arc::new(InMemoryWorldDataset { action_space: ActionSpace::Discrete { names }, ..(*ds64).clone() });
    assert!(WorldTrainer::new(train_cfg.clone(), ds64.clone(), Some(reordered.clone())).is_err());
    assert!(WorldTrainer::resume(&ckpt, train_cfg, reordered, None).is_err());

    // Non-finite F32 batch must not step optimizer or corrupt live/EMA weights.
    let ds32 = record_env_dataset("arena", 32, 1, 6, 23, Split::Train);
    let mut nan_tr = WorldTrainer::new(
        WorldTrainConfig { model: cfg32, batch_size: 2, lr0: 1e-3, seed: 88, ..tiny_train_cfg(32, 2, 9, 1) },
        ds32.clone(),
        None,
    )
    .unwrap();
    let (b_live, b_ema, b_steps) =
        (state_bits(nan_tr.model()), state_bits(nan_tr.ema_model().unwrap()), nan_tr.step_count());
    let mut batch = seq_loader(ds32, 2, 2, [32, 32]).epoch(0).next().unwrap().unwrap();
    batch.frames[0] = f32::NAN;
    assert!(!nan_tr.step_batch(&batch).unwrap().total.is_finite());
    assert_eq!(
        (nan_tr.step_count(), state_bits(nan_tr.model()), state_bits(nan_tr.ema_model().unwrap())),
        (b_steps, b_live, b_ema)
    );
}

#[test]
fn spec1_and_spec2_legacy_weights_serde_and_checkpoint_resume() {
    let dir = TestDir::new("world-spec-compat");
    let nano_cfg =
        WorldModelConfig::new(WorldScale::Nano, [32, 32], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);

    // Spec-1 & spec-2 Nano shape invariants, bytes round-trip, and RolloutEngine step.
    for (spec, want_in, has_proj, want_fc1) in [
        (WORLD_FORMAT_SPEC_V1, [32, 15, 3, 3], false, [128, 256 + 128]),
        (WORLD_FORMAT_SPEC_V2, [64, 15, 3, 3], true, [128, 2 * 192 + 128]),
    ] {
        let m =
            FlowWorldModel::new_for_spec(nano_cfg.clone(), spec, &mut Rng::seed(7 + spec as u64)).unwrap();
        assert_eq!((m.format_spec(), m.supports_action_history()), (spec, has_proj));
        let shapes: HashMap<_, _> =
            m.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor.dims().to_vec())).collect();
        assert_eq!(shapes.get("in_conv.weight").map(Vec::as_slice), Some(&want_in[..]));
        assert_eq!(shapes.contains_key("cond_embed.action.proj.weight"), has_proj);
        assert_eq!(shapes.get("reward_done_head.fc1.weight").map(Vec::as_slice), Some(&want_fc1[..]));

        let meta =
            WorldWeightsMeta::new_with_spec(nano_cfg.clone(), spec, OdeSolver::Euler, 2, None).unwrap();
        let cur_meta = WorldWeightsMeta::new(nano_cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
        assert_eq!(cur_meta.spec, WORLD_FORMAT_SPEC);
        if spec != WORLD_FORMAT_SPEC {
            assert!(write_world_weights_to_bytes(&m, &cur_meta, None).is_err());
        }
        let (loaded, lmeta) =
            load_world_weights_from_bytes(write_world_weights_to_bytes(&m, &meta, None).unwrap()).unwrap();
        assert_eq!((lmeta.spec, loaded.format_spec(), state_bits(&loaded)), (spec, spec, state_bits(&m)));
        let mut eng = rollout_e(loaded, SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5), 11);
        let (f0, f1) =
            (folo_data::Image::new(32, 32, [30, 60, 90]), folo_data::Image::new(32, 32, [40, 70, 100]));
        if has_proj {
            eng.reset_frames_with_actions(&[f0, f1], &[Action::Discrete(1)], Some(11)).unwrap();
        } else {
            eng.reset_frames(&[f0], Some(11)).unwrap();
        }
        let s = eng.step(&Action::Discrete(2)).unwrap();
        assert!(s.frame_image().is_ok() && s.reward().unwrap().is_some() && s.done().unwrap().is_some());
    }

    // Spec-1 continuous disk round-trip & unsupported future spec rejection.
    let cont_cfg = tiny_cont_cfg(16, 2, 2);
    let v1c =
        FlowWorldModel::new_for_spec(cont_cfg.clone(), WORLD_FORMAT_SPEC_V1, &mut Rng::seed(9)).unwrap();
    let cp = dir.join("v1-cont.folo");
    save_world_weights(
        &cp,
        &v1c,
        &WorldWeightsMeta::new_with_spec(cont_cfg, WORLD_FORMAT_SPEC_V1, OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    let (lc, lcm) = load_world_weights(&cp).unwrap();
    assert_eq!(lcm.spec, WORLD_FORMAT_SPEC_V1);
    let mut ce = rollout_e(lc, SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5), 3);
    ce.reset_frames(&[folo_data::Image::new(16, 16, [10, 20, 30])], Some(3)).unwrap();
    assert!(ce.step(&Action::Continuous(vec![0.25, -0.5])).is_ok());
    assert!(WorldWeightsMeta::new_with_spec(nano_cfg, 99, OdeSolver::Euler, 1, None).is_err());

    // Legacy vs v2 FlowObjectiveConfig & WorldTrainConfig serde defaults.
    let partial: FlowObjectiveConfig = serde_json::from_str(r#"{"cfg_drop_prob":0.0}"#).unwrap();
    assert_eq!(
        (
            partial.t_zero_prob,
            partial.x1_loss_weighting,
            partial.l1_loss_weight,
            partial.edge_loss_weight,
            partial.done_pos_weight,
            partial.aux_low_t_weighting
        ),
        (0.0, false, 0.0, 0.0, 1.0, false)
    );
    let leg_tr: WorldTrainConfig = serde_json::from_str(r#"{"epochs":5}"#).unwrap();
    assert_eq!((leg_tr.terminal_oversample, leg_tr.self_forcing_prob), (1, 0.0));
    let fresh = FlowObjectiveConfig::default();
    assert_eq!(
        (
            fresh.t_zero_prob,
            fresh.x1_loss_weighting,
            fresh.l1_loss_weight,
            fresh.edge_loss_weight,
            fresh.aux_low_t_weighting
        ),
        (0.20, true, 0.10, 0.20, true)
    );
    let ft = WorldTrainConfig::default();
    assert_eq!((ft.terminal_oversample, ft.self_forcing_prob), (4, 0.20));
    assert!(WorldTrainConfig { terminal_oversample: 0, ..ft.clone() }.validate().is_err());
    assert!(WorldTrainConfig { self_forcing_prob: 1.5, ..ft }.validate().is_err());

    // End-to-end WorldTrainer::resume on BOTH spec-1 and spec-2 checkpoints + mismatch guards.
    let ds = record_env_dataset("arena", 32, 2, 6, 71, Split::Train);
    let v1_cfg = WorldTrainConfig {
        flow: partial,
        batch_size: 2,
        lr0: 1e-3,
        seed: 71,
        terminal_oversample: 1,
        self_forcing_prob: 0.0,
        ..tiny_train_cfg(32, 2, 9, 2)
    };
    for spec in [WORLD_FORMAT_SPEC_V1, WORLD_FORMAT_SPEC_V2] {
        let p = dir.join(format!("v{spec}-ckpt.folo"));
        save_legacy_ckpt(&p, spec, &v1_cfg, &ds);
        if spec == WORLD_FORMAT_SPEC_V2 {
            for bad in [
                WorldTrainConfig { terminal_oversample: 4, ..v1_cfg.clone() },
                WorldTrainConfig { self_forcing_prob: 0.2, ..v1_cfg.clone() },
            ] {
                assert!(WorldTrainer::resume(&p, bad, ds.clone(), None).is_err());
            }
        }
        let mut r = WorldTrainer::resume(&p, v1_cfg.clone(), ds.clone(), None).unwrap();
        assert_eq!(r.model().format_spec(), spec);
        let s = r.train().unwrap();
        assert!(s.epochs_completed == 2 && s.final_train_loss.total.is_finite());
    }
}
