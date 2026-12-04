//! `.folo` (`TaskKind::World`) weights/F16/from-bytes round-trips and `WorldTrainer` bit-exact
//! checkpoint resume, stop-flag cancellation, and `WorldEvent` streaming tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy,
    create_env,
};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelFile, TaskKind};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldWeightsMeta,
    export_world_f16, load_world_weights, load_world_weights_from_bytes, save_world_weights,
    write_world_weights_to_bytes,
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
