//! Fast deterministic CPU CI convergence gate (< 5 s):
//! Trains `TinyTest` on synthetic `arena` 32x32 episodes, verifies substantial flow loss drop,
//! wraps `RolloutEngine<FlowWorldModel>` in `folo_bench::world::WorldEntry`, runs
//! `folo_bench::world::evaluate_world_entry("arena", ...)`, and asserts:
//! 1. Positive `mean_copy_last_delta_psnr > 0.0` (beats copy-last baseline).
//! 2. `acs_accuracy >= Some(0.5)` AND `acs_divergence > 0.0` (action-conditioned physics).

use std::sync::Arc;
use std::time::Instant;

use folo_bench::world::{
    WorldBenchConfig, WorldBenchError, WorldEntry, WorldRolloutContext, WorldStepPrediction,
    evaluate_world_entry,
};
use folo_core::Device;
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig,
    WorldEvalConfig, WorldEvaluator, WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig,
    WorldTrainer,
};

struct FlowWorldBenchEntry {
    name: String,
    engine: RolloutEngine<FlowWorldModel>,
    seed: u64,
}

impl WorldEntry for FlowWorldBenchEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
        self.engine
            .reset_frames_with_actions(
                &ctx.context_frames,
                &ctx.context_actions,
                Some(self.seed ^ ctx.episode_seed),
            )
            .map_err(|e| WorldBenchError::Entry(e.to_string()))
    }

    fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
        let out = self.engine.step(action).map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let frame = out.frame_image().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let reward = out.reward().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let done = out.done().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        Ok(WorldStepPrediction { frame, reward, done })
    }
}

fn build_arena_episodes(episodes: usize, steps: usize, seed: u64) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let mut eps = Vec::with_capacity(episodes);
    let mut space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let sp = env.action_space();
        space = Some(sp.clone());
        let mut rng = folo_data::Rng::derive(&[seed, 0xA2E4, ep as u64]);
        // Mix random and expert actions so every directional action is well-represented in training.
        let mut pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
        pol.reset();

        let init = env.reset(seed + ep as u64);
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);
        frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..steps {
            let a = pol.act("arena", &sp, &info, &mut rng);
            let out = env.step(&a);
            actions.push(a.as_discrete().unwrap());
            rewards.push(out.reward);
            dones.push(out.done);
            frames.push(out.frame);
            info = out.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("arena_{ep:03}"),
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
        action_space: space.unwrap(),
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    })
}

#[test]
fn cpu_arena_32_convergence_gate() {
    let t0 = Instant::now();
    // Deterministic 32x32 arena episodes with varied directional actions.
    let train_ds = build_arena_episodes(6, 12, 100);

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(false);

    let eval_sample = SampleConfig::new(OdeSolver::Euler, 2);
    let train_cfg = WorldTrainConfig {
        model: model_cfg,
        flow: FlowObjectiveConfig {
            logit_normal_mean: -0.6,
            logit_normal_std: 0.7,
            context_noise_prob: 0.0,
            max_context_noise: 0.0,
            cfg_drop_prob: 0.0,
            ..FlowObjectiveConfig::default()
        },
        sample: eval_sample,
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 14,
        batch_size: 8,
        lr0: 1.5e-3,
        lrf: 0.05,
        weight_decay: 0.0,
        warmup_iters: 8,
        use_ema: false,
        seed: 7,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        self_forcing_prob: 0.0,
        ..WorldTrainConfig::default()
    };

    let first_epoch_loss = Arc::new(std::sync::Mutex::new(None::<f32>));
    let first_epoch_cb = first_epoch_loss.clone();
    let mut trainer = WorldTrainer::new(train_cfg, train_ds, None).unwrap().with_event_callback(move |ev| {
        if let folo_api::WorldEvent::Epoch(ep) = ev {
            if ep.epoch == 1 || ep.epoch % 4 == 0 {
                eprintln!("  epoch {:2}: flow_loss={:.4}", ep.epoch, ep.train_loss.flow);
            }
            let mut guard = first_epoch_cb.lock().unwrap();
            if guard.is_none() {
                *guard = Some(ep.train_loss.flow);
            }
        }
    });

    let sum = trainer.train().unwrap();
    let initial_loss = first_epoch_loss.lock().unwrap().expect("recorded epoch 1 loss");
    let final_loss = sum.final_train_loss.flow;

    let trained_model = trainer.into_best_model();
    let mut trained_engine = RolloutEngine::new(trained_model, eval_sample, 42).unwrap();

    // Quick WorldEvaluator check on built-in arena.
    let ev_cfg = WorldEvalConfig {
        sample: eval_sample,
        horizon: 2,
        max_episodes: 1,
        counterfactual_pairs: 2,
        counterfactual_horizon: 2,
        entity_color_tol: 36,
        seed: 42,
        ..WorldEvalConfig::default()
    };
    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 32, continuous: Some(false) };
    let eval_res = WorldEvaluator::evaluate_env(&mut trained_engine, "arena", env_cfg, &ev_cfg).unwrap();
    assert!(eval_res.report.psnr_1step.is_some());

    // Official 4-axis `folo_bench::world::evaluate_world_entry` gate on `arena`.
    let bench_cfg = WorldBenchConfig {
        envs: vec!["arena".into()],
        resolution: [32, 32],
        context_len: 2,
        horizon: 2,
        episodes_per_env: 2,
        counterfactual_pairs: 4,
        counterfactual_horizon: 2,
        seed: 42,
        policy: PolicyKind::Random { sticky_prob: 0.25 },
        entity_color_tol: 36,
        continuous: Some(false),
    };
    let mut trained_entry =
        FlowWorldBenchEntry { name: "folo-world-tiny".into(), engine: trained_engine, seed: 42 };

    let report = evaluate_world_entry("arena", &bench_cfg, &mut trained_entry).unwrap();

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "CPU arena 32x32 convergence gate ({elapsed:.2}s): epoch1_flow_loss={initial_loss:.4} -> \
         final_flow_loss={final_loss:.4}, psnr={:.2} dB (copy_last {:.2} dB, delta {:+.2} dB), \
         acs_acc={:?}, acs_div={:.4}",
        report.horizon.mean_psnr,
        report.horizon.mean_copy_last_psnr,
        report.horizon.mean_copy_last_delta_psnr,
        report.counterfactual.acs_accuracy,
        report.counterfactual.acs_divergence,
    );

    assert!(
        final_loss < initial_loss * 0.65,
        "flow loss did not drop substantially: initial={initial_loss}, final={final_loss}"
    );
    assert!(
        report.horizon.mean_copy_last_delta_psnr > 0.0,
        "expected positive copy_last_delta_psnr > 0.0, got {:.3}",
        report.horizon.mean_copy_last_delta_psnr
    );
    assert!(
        report.counterfactual.acs_accuracy.is_some_and(|a| a >= 0.5),
        "expected acs_accuracy >= Some(0.5), got {:?}",
        report.counterfactual.acs_accuracy
    );
    assert!(
        report.counterfactual.acs_divergence > 0.0,
        "expected acs_divergence > 0.0, got {}",
        report.counterfactual.acs_divergence
    );
}
