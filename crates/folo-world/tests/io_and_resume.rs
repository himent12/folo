//! `.folo` (`TaskKind::World`) weights/F16/from-bytes round-trips and `WorldTrainer` bit-exact
//! checkpoint resume, stop-flag cancellation, and `WorldEvent` streaming tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelFile, TaskKind};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WORLD_FORMAT_SPEC,
    WORLD_FORMAT_SPEC_V1, WORLD_FORMAT_SPEC_V2, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta, export_world_f16,
    load_world_weights, load_world_weights_from_bytes, save_world_weights, write_world_weights_to_bytes,
};

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn synth_arena_dataset(episodes: usize, steps: usize, seed: u64) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let mut eps = Vec::with_capacity(episodes);
    let mut action_space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let space = env.action_space();
        action_space = Some(space.clone());
        let mut rng = folo_data::Rng::derive(&[seed, ep as u64]);
        let mut pol = ScriptedPolicy::new(PolicyKind::default());
        pol.reset();

        let init = env.reset(seed + ep as u64);
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);
        frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..steps {
            let a = pol.act("arena", &space, &info, &mut rng);
            let out = env.step(&a);
            actions.push(a.as_discrete().unwrap());
            rewards.push(out.reward);
            dones.push(out.done);
            frames.push(out.frame);
            info = out.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("ep_{ep:03}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: action_space.unwrap(),
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    })
}

#[test]
fn folo_world_weights_from_bytes_and_f16_export() {
    let dir = TestDir::new("world-io");
    let mut rng = Rng::seed(11);
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(true);
    let src = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    {
        let _g = no_grad();
        for (name, p) in src.named_parameters() {
            if name.starts_with("out_conv.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.1, &mut rng)).unwrap();
            }
        }
    }

    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Midpoint, 2, None).unwrap();
    let f32_path = dir.join("world-f32.folo");
    save_world_weights(&f32_path, &src, &meta, Some(serde_json::json!({ "psnr_1step": 28.4 }))).unwrap();

    // Detection ModelFile must refuse world weights.
    assert!(ModelFile::open(&f32_path).is_err());

    // FoloFile inspects TaskKind::World.
    let ff = FoloFile::open(&f32_path).unwrap();
    assert_eq!(ff.task(), TaskKind::World);
    drop(ff);

    // Load from disk -> bit-exact weights and identical output.
    let (loaded, loaded_meta) = load_world_weights(&f32_path).unwrap();
    assert_eq!(loaded_meta, meta);
    assert_eq!(state_bits(&loaded), state_bits(&src));

    // In-memory wasm32-safe write/load round-trip.
    let bytes = write_world_weights_to_bytes(&src, &meta, None).unwrap();
    let (from_bytes, fb_meta) = load_world_weights_from_bytes(bytes).unwrap();
    assert_eq!(fb_meta, meta);
    assert_eq!(state_bits(&from_bytes), state_bits(&src));

    // F16 export (`fuse = false`, `folo.fused` stays unset).
    let f16_path = dir.join("world-f16.folo");
    export_world_f16(&f16_path, &src, &meta, None).unwrap();
    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert!(!f16_file.file_metadata().fused());
    drop(f16_file);

    let (loaded_f16, _) = load_world_weights(&f16_path).unwrap();
    let _g = no_grad();
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 1.0, &mut rng);
    let t = Tensor::from_slice(&[0.5f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[2u32], [1]).unwrap();
    let y_ref = src.predict_velocity(&x, &ctx, &t, &tau, &act).unwrap().velocity.to_vec::<f32>().unwrap();
    let y_f16 =
        loaded_f16.predict_velocity(&x, &ctx, &t, &tau, &act).unwrap().velocity.to_vec::<f32>().unwrap();
    let max_diff = y_ref.iter().zip(&y_f16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 5e-2, "F16 export drift too large: {max_diff}");
}

#[test]
fn trainer_checkpoint_bit_exact_resume_and_events() {
    let dir = TestDir::new("world-resume");
    let ds = synth_arena_dataset(2, 8, 17);

    for opt in [WorldOptimizerChoice::AdamW, WorldOptimizerChoice::MuSgd] {
        let model_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_reward_done(true);

        let base_cfg = WorldTrainConfig {
            model: model_cfg,
            flow: FlowObjectiveConfig { context_noise_prob: 0.5, cfg_drop_prob: 0.1, ..Default::default() },
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            optimizer: opt,
            epochs: 2,
            batch_size: 4,
            lr0: 1e-3,
            lrf: 0.1,
            warmup_iters: 2,
            use_ema: true,
            seed: 55,
            device: Device::Cpu,
            eval_every: 0,
            loader_workers: 0,
            ..WorldTrainConfig::default()
        };

        // Uninterrupted 2-epoch reference run.
        let mut ref_trainer = WorldTrainer::new(base_cfg.clone(), ds.clone(), None).unwrap();
        let ref_sum = ref_trainer.train().unwrap();
        assert_eq!(ref_sum.epochs_completed, 2);
        let want_live = state_bits(ref_trainer.model());
        let want_ema = state_bits(ref_trainer.ema_model().unwrap());

        // Split run: train epoch 1 -> save checkpoint -> resume -> train epoch 2.
        let ckpt_dir = dir.join(format!("run-{opt:?}"));
        let mut split_cfg = base_cfg.clone();
        split_cfg.epochs = 1;
        split_cfg.save_dir = Some(ckpt_dir.clone());
        // Schedule total steps must match the 2-epoch run so the resumed schedule matches bit-for-bit!
        // Train 1 epoch of a 2-epoch run by stopping after epoch 1 via checkpoint save.
        let mut part1_cfg = base_cfg.clone();
        part1_cfg.save_dir = Some(ckpt_dir.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let stop_cb = stop.clone();
        let step_events = Arc::new(AtomicUsize::new(0));
        let epoch_events = Arc::new(AtomicUsize::new(0));
        let step_cb = step_events.clone();
        let epoch_cb = epoch_events.clone();
        let mut t1 = WorldTrainer::new(part1_cfg, ds.clone(), None)
            .unwrap()
            .with_stop_flag(stop)
            .with_event_callback(move |ev| match ev {
                WorldEvent::Step(_) => {
                    step_cb.fetch_add(1, Ordering::Relaxed);
                }
                WorldEvent::Epoch(ep) => {
                    epoch_cb.fetch_add(1, Ordering::Relaxed);
                    if ep.epoch == 1 {
                        stop_cb.store(true, Ordering::Release);
                    }
                }
                _ => {}
            });
        let s1 = t1.train().unwrap();
        assert_eq!(s1.epochs_completed, 1);
        assert!(s1.stopped);
        assert!(step_events.load(Ordering::Relaxed) >= 1);
        assert_eq!(epoch_events.load(Ordering::Relaxed), 1);

        let ckpt_path = ckpt_dir.join("weights").join("last.folo");
        assert!(ckpt_path.is_file());
        assert!(ckpt_dir.join("weights").join("best.folo").is_file());

        let mut t2 = WorldTrainer::resume(&ckpt_path, base_cfg, ds.clone(), None).unwrap();
        let s2 = t2.train().unwrap();
        assert_eq!(s2.epochs_completed, 2);
        assert_eq!(s2.steps_completed, ref_sum.steps_completed);
        assert_eq!(state_bits(t2.model()), want_live, "{opt:?}: resumed live model must be bit-exact");
        assert_eq!(
            state_bits(t2.ema_model().unwrap()),
            want_ema,
            "{opt:?}: resumed EMA model must be bit-exact"
        );
    }
}

#[test]
fn round1_review_regressions_resize_resume_validation_f32_nan_missing_labels_and_meta() {
    let dir = TestDir::new("world-r1-reg");

    // 1. Metadata cross-validation: mismatched model config or action_space must fail cleanly.
    let mut rng = Rng::seed(302);
    let cfg32 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let cfg64 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 64],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let model32 = FlowWorldModel::new(cfg32.clone(), &mut rng).unwrap();
    let wrong_meta = WorldWeightsMeta::new(cfg64, OdeSolver::Euler, 1, None).unwrap();
    assert!(write_world_weights_to_bytes(&model32, &wrong_meta, None).is_err());
    assert!(save_world_weights(dir.join("bad.folo"), &model32, &wrong_meta, None).is_err());
    assert!(export_world_f16(dir.join("bad-f16.folo"), &model32, &wrong_meta, None).is_err());
    assert!(
        WorldWeightsMeta::new(
            cfg32.clone(),
            OdeSolver::Euler,
            1,
            Some(folo_data::world::ActionSpace::Continuous {
                dim: 2,
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
                names: vec!["x".into(), "y".into()],
            }),
        )
        .is_err()
    );

    // 2. Evaluator resizes 64x64 validation episodes cleanly when training a 32x32 model!
    let env_cfg64 = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let mut env64 = create_env("arena", env_cfg64).unwrap();
    let space = env64.action_space();
    let mut drng = folo_data::Rng::new(19);
    let mut pol = ScriptedPolicy::new(PolicyKind::default());
    let init = env64.reset(19);
    let mut frames64 = vec![init.frame];
    let mut acts = Vec::new();
    let mut info = init.info;
    for _ in 0..8 {
        let a = pol.act("arena", &space, &info, &mut drng);
        let out = env64.step(&a);
        acts.push(a.as_discrete().unwrap());
        frames64.push(out.frame);
        info = out.info;
    }
    // Dataset without rewards or dones (`has_rewards = false, has_dones = false`) tests both resize AND
    // missing-label supervision skipping.
    let ds64_no_rd = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: space.clone(),
        fps: 15.0,
        resolution: [64, 64],
        has_rewards: false,
        has_dones: false,
        episodes: vec![InMemoryEpisode {
            id: "ep_64".into(),
            frames: frames64,
            transitions: EpisodeTransitions {
                actions_discrete: acts,
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            },
            meta_json: None,
        }],
    });
    let train_cfg = WorldTrainConfig {
        model: cfg32.clone().with_reward_done(true),
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        epochs: 1,
        batch_size: 4,
        grad_accum_steps: 2,
        lr0: 1e-3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 1,
        eval_episodes: 1,
        eval_horizon: 2,
        save_dir: Some(dir.join("resize-run")),
        ..WorldTrainConfig::default()
    };
    let mut trainer =
        WorldTrainer::new(train_cfg.clone(), ds64_no_rd.clone(), Some(ds64_no_rd.clone())).unwrap();
    let summary = trainer.train().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    assert_eq!(summary.final_train_loss.reward, 0.0, "absent rewards must not fabricate reward loss");
    assert_eq!(summary.final_train_loss.done, 0.0, "absent dones must not fabricate done loss");
    assert!(summary.best_val_psnr.is_some(), "resized validation must succeed and report PSNR");

    // 3. Resume must reject mismatched trajectory-defining settings (`seed`, `batch_size`, `amp`).
    let ckpt = dir.join("resize-run").join("weights").join("last.folo");
    let mut bad_seed = train_cfg.clone();
    bad_seed.seed = 999;
    assert!(WorldTrainer::resume(&ckpt, bad_seed, ds64_no_rd.clone(), None).is_err());

    let mut bad_bs = train_cfg.clone();
    bad_bs.batch_size = 2;
    assert!(WorldTrainer::resume(&ckpt, bad_bs, ds64_no_rd.clone(), None).is_err());

    let mut bad_amp = train_cfg.clone();
    bad_amp.amp = true;
    assert!(WorldTrainer::resume(&ckpt, bad_amp, ds64_no_rd.clone(), None).is_err());

    // 3b. Resuming with `model.grad_checkpoint` toggled, `epochs` extended, `sample` overridden,
    //     a new `save_dir`, and `val_ds = None` / `eval_every = 0` must:
    //     - extend the LR schedule cleanly so the saved `last.folo` reopens & resumes without error,
    //     - refresh `grad_checkpoint`, `default_solver`, and `default_denoise_steps` in metadata,
    //     - preserve `best_val_psnr` provenance AND carry over `best.folo` into the new directory.
    let mut toggled_ckpt_cfg = train_cfg.clone();
    toggled_ckpt_cfg.model.grad_checkpoint = true;
    toggled_ckpt_cfg.sample = SampleConfig::new(OdeSolver::Midpoint, 2);
    toggled_ckpt_cfg.epochs = 2;
    toggled_ckpt_cfg.eval_every = 0;
    toggled_ckpt_cfg.save_dir = Some(dir.join("resize-run-resumed"));
    let mut t_resumed =
        WorldTrainer::resume(&ckpt, toggled_ckpt_cfg.clone(), ds64_no_rd.clone(), None).unwrap();
    let res_sum = t_resumed.train().unwrap();
    assert_eq!(res_sum.epochs_completed, 2);
    assert_eq!(
        res_sum.best_val_psnr, summary.best_val_psnr,
        "resuming without val_ds must preserve saved validation PSNR provenance"
    );
    let resumed_last = dir.join("resize-run-resumed").join("weights").join("last.folo");
    let resumed_best = dir.join("resize-run-resumed").join("weights").join("best.folo");
    assert!(resumed_last.is_file());
    assert!(resumed_best.is_file(), "resuming into a new save_dir must carry over best.folo");

    // Reopen and validate the extended-epoch `last.folo` (verifies `SchedContract` step <= total)
    // and confirm refreshed metadata fields.
    let reopened_meta = folo_world::inspect_world_meta(&resumed_last).unwrap();
    assert!(reopened_meta.model.grad_checkpoint);
    assert_eq!(reopened_meta.default_solver, OdeSolver::Midpoint);
    assert_eq!(reopened_meta.default_denoise_steps, 2);
    let _ = load_world_weights(&resumed_last).unwrap();
    let _ = folo_world::inspect_world_meta(&resumed_best).unwrap();
    // Second resume from the extended checkpoint must also succeed.
    let mut third_cfg = toggled_ckpt_cfg.clone();
    third_cfg.epochs = 3;
    let _ = WorldTrainer::resume(&resumed_last, third_cfg, ds64_no_rd.clone(), None).unwrap();
    // Shrinking `epochs` below checkpoint schedule must be rejected.
    let mut shrunk_cfg = toggled_ckpt_cfg.clone();
    shrunk_cfg.epochs = 1;
    assert!(WorldTrainer::resume(&resumed_last, shrunk_cfg, ds64_no_rd.clone(), None).is_err());

    // 3c. Eager `val_ds` action-space validation in `WorldTrainer::new` (both kind mismatch and
    //     reordered discrete action names) AND checkpoint resume action-mapping mismatch.
    let bad_val_ds = Arc::new(InMemoryWorldDataset {
        split: Split::Val,
        action_space: folo_data::world::ActionSpace::Continuous {
            dim: 2,
            low: vec![-1.0, -1.0],
            high: vec![1.0, 1.0],
            names: vec!["x".into(), "y".into()],
        },
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: false,
        has_dones: false,
        episodes: Vec::new(),
    });
    assert!(WorldTrainer::new(train_cfg.clone(), ds64_no_rd.clone(), Some(bad_val_ds)).is_err());

    let mut reordered_names = match ds64_no_rd.action_space.clone() {
        folo_data::world::ActionSpace::Discrete { names } => names,
        _ => unreachable!(),
    };
    reordered_names.swap(0, 1);
    let reordered_ds = Arc::new(InMemoryWorldDataset {
        action_space: folo_data::world::ActionSpace::Discrete { names: reordered_names },
        ..(*ds64_no_rd).clone()
    });
    assert!(
        WorldTrainer::new(train_cfg.clone(), ds64_no_rd.clone(), Some(reordered_ds.clone())).is_err(),
        "val_ds with reordered discrete action names must be rejected"
    );
    assert!(
        WorldTrainer::resume(&ckpt, train_cfg, reordered_ds, None).is_err(),
        "resume with reordered discrete action names must be rejected"
    );

    // 4. Non-finite F32 batch must NOT corrupt live weights, EMA, or advance optimizer step count.
    let ds32 = synth_arena_dataset(1, 6, 23);
    let f32_cfg = WorldTrainConfig {
        model: cfg32,
        epochs: 1,
        batch_size: 2,
        lr0: 1e-3,
        use_ema: true,
        amp: false,
        seed: 88,
        device: Device::Cpu,
        eval_every: 0,
        ..WorldTrainConfig::default()
    };
    let mut nan_trainer = WorldTrainer::new(f32_cfg, ds32.clone(), None).unwrap();
    let before_live = state_bits(nan_trainer.model());
    let before_ema = state_bits(nan_trainer.ema_model().unwrap());
    let before_steps = nan_trainer.step_count();
    let loader = folo_data::world::SequenceLoader::new(
        ds32,
        folo_data::world::SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            u8_frames: false,
            normalize: folo_data::world::FrameNormalize::NegOneToOne,
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut nan_batch = loader.epoch(0).next().unwrap().unwrap();
    nan_batch.frames[0] = f32::NAN;
    let loss = nan_trainer.step_batch(&nan_batch).unwrap();
    assert!(!loss.total.is_finite());
    assert_eq!(nan_trainer.step_count(), before_steps, "NaN F32 batch must not step optimizer");
    assert_eq!(state_bits(nan_trainer.model()), before_live, "NaN F32 batch must not corrupt live weights");
    assert_eq!(
        state_bits(nan_trainer.ema_model().unwrap()),
        before_ema,
        "NaN F32 batch must not corrupt EMA"
    );
}

#[test]
fn spec1_legacy_weights_load_and_legacy_flow_objective_serde() {
    let dir = TestDir::new("world-spec1-compat");

    // 1. Pre-v2 `spec = 1` Nano discrete model (old `[32, 64, 128, 256]` channels, no `proj`, GAP-only head).
    let nano_cfg =
        WorldModelConfig::new(WorldScale::Nano, [32, 32], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);
    let v1_nano =
        FlowWorldModel::new_for_spec(nano_cfg.clone(), WORLD_FORMAT_SPEC_V1, &mut Rng::seed(7)).unwrap();
    assert_eq!(v1_nano.format_spec(), WORLD_FORMAT_SPEC_V1);
    assert!(!v1_nano.supports_action_history());
    let tensor_shapes: std::collections::HashMap<String, Vec<usize>> =
        v1_nano.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor.dims().to_vec())).collect();
    assert_eq!(tensor_shapes.get("in_conv.weight").map(Vec::as_slice), Some(&[32, 15, 3, 3][..]));
    assert!(!tensor_shapes.contains_key("cond_embed.action.proj.weight"));
    assert_eq!(
        tensor_shapes.get("reward_done_head.fc1.weight").map(Vec::as_slice),
        Some(&[128, 256 + 128][..])
    );

    let v1_meta =
        WorldWeightsMeta::new_with_spec(nano_cfg.clone(), WORLD_FORMAT_SPEC_V1, OdeSolver::Euler, 2, None)
            .unwrap();
    // Spec mismatch between model and meta must be rejected cleanly on save.
    let v2_meta = WorldWeightsMeta::new(nano_cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
    assert_eq!(v2_meta.spec, WORLD_FORMAT_SPEC);
    assert!(write_world_weights_to_bytes(&v1_nano, &v2_meta, None).is_err());

    let bytes = write_world_weights_to_bytes(&v1_nano, &v1_meta, None).unwrap();
    let (loaded, loaded_meta) = load_world_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded_meta.spec, WORLD_FORMAT_SPEC_V1);
    assert_eq!(loaded.format_spec(), WORLD_FORMAT_SPEC_V1);
    assert!(!loaded.supports_action_history());
    assert_eq!(state_bits(&loaded), state_bits(&v1_nano));

    // Step the loaded spec-1 Nano model through RolloutEngine with CFG enabled.
    let mut engine =
        RolloutEngine::new(loaded, SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5), 11).unwrap();
    let frame = folo_data::Image::new(32, 32, [64, 96, 128]);
    engine.reset_frames(&[frame], Some(11)).unwrap();
    let step = engine.step(&Action::Discrete(3)).unwrap();
    assert!(step.frame_image().is_ok());
    assert!(step.reward().unwrap().is_some());
    assert!(step.done().unwrap().is_some());

    // 2. Pre-v2 `spec = 1` continuous TinyTest model round-trips from disk too.
    let cont_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 2, WorldActionConfig::Continuous { dim: 2 });
    let v1_cont =
        FlowWorldModel::new_for_spec(cont_cfg.clone(), WORLD_FORMAT_SPEC_V1, &mut Rng::seed(9)).unwrap();
    let v1_cont_meta =
        WorldWeightsMeta::new_with_spec(cont_cfg, WORLD_FORMAT_SPEC_V1, OdeSolver::Euler, 1, None).unwrap();
    let path = dir.join("legacy-v1-cont.folo");
    save_world_weights(&path, &v1_cont, &v1_cont_meta, None).unwrap();
    let (loaded_cont, loaded_cont_meta) = load_world_weights(&path).unwrap();
    assert_eq!(loaded_cont_meta.spec, WORLD_FORMAT_SPEC_V1);
    let mut c_eng =
        RolloutEngine::new(loaded_cont, SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5), 3)
            .unwrap();
    c_eng.reset_frames(&[folo_data::Image::new(16, 16, [10, 20, 30])], Some(3)).unwrap();
    assert!(c_eng.step(&Action::Continuous(vec![0.25, -0.5])).is_ok());

    // 3. Unsupported future spec is rejected cleanly.
    let bad_spec = WorldWeightsMeta::new_with_spec(nano_cfg, 99, OdeSolver::Euler, 1, None);
    assert!(bad_spec.is_err());

    // 4. Legacy FlowObjectiveConfig JSON (both full pre-PR JSON and partial legacy JSON) decodes to
    //    coherent pure v1 defaults without mixing v1/v2 fields, whereas Default::default() uses v2 defaults.
    let legacy_json = r#"{
        "logit_normal_mean": 0.0,
        "logit_normal_std": 1.0,
        "context_noise_prob": 0.5,
        "max_context_noise": 0.7,
        "cfg_drop_prob": 0.1,
        "reward_loss_weight": 0.1,
        "done_loss_weight": 0.1
    }"#;
    let decoded: FlowObjectiveConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(decoded.t_zero_prob, 0.0);
    assert!(!decoded.x1_loss_weighting);
    assert_eq!(decoded.l1_loss_weight, 0.0);
    assert_eq!(decoded.edge_loss_weight, 0.0);
    assert_eq!(decoded.done_pos_weight, 1.0);
    assert!(!decoded.aux_low_t_weighting);
    assert_eq!(decoded.logit_normal_mean, 0.0);
    assert_eq!(decoded.context_noise_prob, 0.5);

    let partial_legacy: FlowObjectiveConfig = serde_json::from_str(r#"{"cfg_drop_prob": 0.0}"#).unwrap();
    assert_eq!(partial_legacy.cfg_drop_prob, 0.0);
    assert_eq!(partial_legacy.logit_normal_mean, 0.0);
    assert_eq!(partial_legacy.t_zero_prob, 0.0);
    assert!(!partial_legacy.x1_loss_weighting);
    assert_eq!(partial_legacy.l1_loss_weight, 0.0);
    assert_eq!(partial_legacy.edge_loss_weight, 0.0);
    assert_eq!(partial_legacy.context_noise_prob, 0.5);
    assert_eq!(partial_legacy.max_context_noise, 0.7);
    assert_eq!(partial_legacy.reward_loss_weight, 0.5);
    assert_eq!(partial_legacy.done_loss_weight, 0.5);
    assert_eq!(partial_legacy.done_pos_weight, 1.0);
    assert!(!partial_legacy.aux_low_t_weighting);

    // Legacy WorldTrainConfig JSON omitting `terminal_oversample` & `self_forcing_prob` decodes to (1, 0.0).
    let legacy_train: WorldTrainConfig = serde_json::from_str(r#"{"epochs": 5}"#).unwrap();
    assert_eq!(legacy_train.terminal_oversample, 1);
    assert_eq!(legacy_train.self_forcing_prob, 0.0);

    let fresh = FlowObjectiveConfig::default();
    assert_eq!(fresh.t_zero_prob, 0.20);
    assert!(fresh.x1_loss_weighting);
    assert_eq!(fresh.l1_loss_weight, 0.10);
    assert_eq!(fresh.edge_loss_weight, 0.20);
    assert_eq!(fresh.done_pos_weight, 1.0);
    assert!(fresh.aux_low_t_weighting);

    let fresh_train = WorldTrainConfig::default();
    assert_eq!(fresh_train.terminal_oversample, 4);
    assert_eq!(fresh_train.self_forcing_prob, 0.20);
    assert!(WorldTrainConfig { terminal_oversample: 0, ..fresh_train.clone() }.validate().is_err());
    assert!(WorldTrainConfig { self_forcing_prob: 1.5, ..fresh_train }.validate().is_err());

    // 5. End-to-end WorldTrainer::resume on BOTH spec-1 and spec-2 legacy checkpoints.
    let ds = synth_arena_dataset(2, 6, 71);
    let v1_train_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_reward_done(true),
        flow: partial_legacy,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        use_ema: true,
        amp: false,
        seed: 71,
        device: Device::Cpu,
        eval_every: 0,
        terminal_oversample: 1,
        self_forcing_prob: 0.0,
        ..WorldTrainConfig::default()
    };
    let v1_ckpt_path = dir.join("v1-ckpt.folo");
    {
        let mut init_rng = Rng::seed(folo_data::mix_seed(&[v1_train_cfg.seed, 0x1717_0001]));
        let v1_model =
            FlowWorldModel::new_for_spec(v1_train_cfg.model.clone(), WORLD_FORMAT_SPEC_V1, &mut init_rng)
                .unwrap();
        let ema_shadow = v1_model.clone_structure(v1_train_cfg.seed.wrapping_add(1)).unwrap();
        let ema = folo_nn::ModelEma::with_power(ema_shadow, &v1_model, v1_train_cfg.ema_power).unwrap();
        let opt = v1_train_cfg.build_optimizer(&v1_model).unwrap();
        let loader = folo_data::world::SequenceLoader::new(
            ds.clone(),
            folo_data::world::SequenceLoaderConfig {
                batch_size: v1_train_cfg.batch_size,
                context_len: v1_train_cfg.model.context_len,
                rollout_len: 1,
                size: v1_train_cfg.model.image_size,
                u8_frames: false,
                normalize: folo_data::world::FrameNormalize::NegOneToOne,
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let sched = v1_train_cfg.build_schedule(loader.batches_per_epoch() as u64).unwrap();
        let meta = WorldWeightsMeta::new_with_spec(
            v1_train_cfg.model.clone(),
            WORLD_FORMAT_SPEC_V1,
            v1_train_cfg.sample.solver,
            v1_train_cfg.sample.num_steps,
            Some(ds.action_space.clone()),
        )
        .unwrap();
        let rng_state = folo_nn::io::RngState {
            seed: v1_train_cfg.seed,
            streams: std::collections::BTreeMap::from([(
                "flow".to_string(),
                Rng::seed(folo_data::mix_seed(&[v1_train_cfg.seed, 0xF100_0001])),
            )]),
        };
        let train_json = serde_json::to_value(&v1_train_cfg).unwrap();
        folo_world::save_world_checkpoint(
            &v1_ckpt_path,
            &folo_world::WorldCheckpointParts {
                model: &v1_model,
                meta: &meta,
                ema: Some(&ema),
                optimizer: opt.as_ref(),
                schedule: &sched,
                scaler: None,
                rng: &rng_state,
                epoch: 1,
                best: folo_nn::io::BestState::default(),
                best_from_val: false,
                train_config: &train_json,
                metrics: None,
            },
        )
        .unwrap();
    }
    let mut resumed_v1 = WorldTrainer::resume(&v1_ckpt_path, v1_train_cfg.clone(), ds.clone(), None).unwrap();
    assert_eq!(resumed_v1.model().format_spec(), WORLD_FORMAT_SPEC_V1);
    let summary = resumed_v1.train().unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(summary.final_train_loss.total.is_finite());

    // 6. Spec-2 legacy model (action history + bottleneck-only GAP+GMP RewardDoneHead):
    //    verify exact shapes, weights round-trip, RolloutEngine with action history, and WorldTrainer::resume.
    let v2_nano_cfg =
        WorldModelConfig::new(WorldScale::Nano, [32, 32], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);
    let v2_nano =
        FlowWorldModel::new_for_spec(v2_nano_cfg.clone(), WORLD_FORMAT_SPEC_V2, &mut Rng::seed(21)).unwrap();
    assert_eq!(v2_nano.format_spec(), WORLD_FORMAT_SPEC_V2);
    assert!(v2_nano.supports_action_history(), "spec-2 models must keep action-history support");
    let v2_shapes: std::collections::HashMap<String, Vec<usize>> =
        v2_nano.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor.dims().to_vec())).collect();
    assert_eq!(v2_shapes.get("in_conv.weight").map(Vec::as_slice), Some(&[64, 15, 3, 3][..]));
    assert!(v2_shapes.contains_key("cond_embed.action.proj.weight"));
    assert_eq!(
        v2_shapes.get("reward_done_head.fc1.weight").map(Vec::as_slice),
        Some(&[128, 2 * 192 + 128][..]),
        "spec-2 RewardDoneHead must keep bottleneck-only GAP+GMP shape [cond_dim, 2*c3 + cond_dim]"
    );

    let v2_meta =
        WorldWeightsMeta::new_with_spec(v2_nano_cfg, WORLD_FORMAT_SPEC_V2, OdeSolver::Euler, 2, None)
            .unwrap();
    let v2_bytes = write_world_weights_to_bytes(&v2_nano, &v2_meta, None).unwrap();
    let (v2_loaded, v2_loaded_meta) = load_world_weights_from_bytes(v2_bytes).unwrap();
    assert_eq!(v2_loaded_meta.spec, WORLD_FORMAT_SPEC_V2);
    assert_eq!(v2_loaded.format_spec(), WORLD_FORMAT_SPEC_V2);
    assert!(v2_loaded.supports_action_history());
    assert_eq!(state_bits(&v2_loaded), state_bits(&v2_nano));
    let mut v2_eng = RolloutEngine::new(v2_loaded, SampleConfig::new(OdeSolver::Euler, 1), 17).unwrap();
    let f0 = folo_data::Image::new(32, 32, [30, 60, 90]);
    let f1 = folo_data::Image::new(32, 32, [40, 70, 100]);
    v2_eng.reset_frames_with_actions(&[f0, f1], &[Action::Discrete(1)], Some(17)).unwrap();
    let v2_step = v2_eng.step(&Action::Discrete(2)).unwrap();
    assert!(v2_step.frame_image().is_ok());
    assert!(v2_step.reward().unwrap().is_some());
    assert!(v2_step.done().unwrap().is_some());

    // Spec-2 checkpoint resume (and rejection when terminal_oversample or self_forcing_prob mismatches).
    let v2_ckpt_path = dir.join("v2-ckpt.folo");
    {
        let mut init_rng = Rng::seed(folo_data::mix_seed(&[v1_train_cfg.seed, 0x1717_0001]));
        let v2_model =
            FlowWorldModel::new_for_spec(v1_train_cfg.model.clone(), WORLD_FORMAT_SPEC_V2, &mut init_rng)
                .unwrap();
        let ema_shadow = v2_model.clone_structure(v1_train_cfg.seed.wrapping_add(1)).unwrap();
        let ema = folo_nn::ModelEma::with_power(ema_shadow, &v2_model, v1_train_cfg.ema_power).unwrap();
        let opt = v1_train_cfg.build_optimizer(&v2_model).unwrap();
        let loader = folo_data::world::SequenceLoader::new(
            ds.clone(),
            folo_data::world::SequenceLoaderConfig {
                batch_size: v1_train_cfg.batch_size,
                context_len: v1_train_cfg.model.context_len,
                rollout_len: 1,
                size: v1_train_cfg.model.image_size,
                u8_frames: false,
                normalize: folo_data::world::FrameNormalize::NegOneToOne,
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let sched = v1_train_cfg.build_schedule(loader.batches_per_epoch() as u64).unwrap();
        let meta = WorldWeightsMeta::new_with_spec(
            v1_train_cfg.model.clone(),
            WORLD_FORMAT_SPEC_V2,
            v1_train_cfg.sample.solver,
            v1_train_cfg.sample.num_steps,
            Some(ds.action_space.clone()),
        )
        .unwrap();
        let rng_state = folo_nn::io::RngState {
            seed: v1_train_cfg.seed,
            streams: std::collections::BTreeMap::from([(
                "flow".to_string(),
                Rng::seed(folo_data::mix_seed(&[v1_train_cfg.seed, 0xF100_0001])),
            )]),
        };
        let train_json = serde_json::to_value(&v1_train_cfg).unwrap();
        folo_world::save_world_checkpoint(
            &v2_ckpt_path,
            &folo_world::WorldCheckpointParts {
                model: &v2_model,
                meta: &meta,
                ema: Some(&ema),
                optimizer: opt.as_ref(),
                schedule: &sched,
                scaler: None,
                rng: &rng_state,
                epoch: 1,
                best: folo_nn::io::BestState::default(),
                best_from_val: false,
                train_config: &train_json,
                metrics: None,
            },
        )
        .unwrap();
    }
    let mut bad_os = v1_train_cfg.clone();
    bad_os.terminal_oversample = 4;
    assert!(WorldTrainer::resume(&v2_ckpt_path, bad_os, ds.clone(), None).is_err());
    let mut bad_sf = v1_train_cfg.clone();
    bad_sf.self_forcing_prob = 0.2;
    assert!(WorldTrainer::resume(&v2_ckpt_path, bad_sf, ds.clone(), None).is_err());

    let mut resumed_v2 = WorldTrainer::resume(&v2_ckpt_path, v1_train_cfg, ds, None).unwrap();
    assert_eq!(resumed_v2.model().format_spec(), WORLD_FORMAT_SPEC_V2);
    let summary_v2 = resumed_v2.train().unwrap();
    assert_eq!(summary_v2.epochs_completed, 2);
    assert!(summary_v2.final_train_loss.total.is_finite());
}
