//! Fast deterministic CPU CI convergence gate (< 5 s):
//! Trains `TinyTest` on synthetic `arena` 32x32 episodes, verifies substantial flow loss drop,
//! wraps `RolloutEngine<FlowWorldModel>` in `folo_bench::world::WorldEntry`, runs
//! `folo_bench::world::evaluate_world_entry("arena", ...)`, and asserts:
//! 1. Positive `mean_copy_last_delta_psnr > 0.0` (beats copy-last baseline).
//! 2. `acs_accuracy >= Some(0.5)` AND `acs_divergence > 0.0` (action-conditioned physics).

#[path = "common/mod.rs"]
mod common;

use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{test_eval_cfg, tiny_cfg, tiny_train_cfg};
use folo_bench::world::{
    WorldBenchConfig, WorldBenchError, WorldEntry, WorldRolloutContext, WorldStepPrediction,
    evaluate_world_entry,
};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind,
    ScriptedPolicy, create_env,
};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldEvaluator,
    WorldTrainConfig, WorldTrainer,
};

struct FlowWorldBenchEntry {
    name: String,
    engine: RolloutEngine<FlowWorldModel>,
    seed: u64,
}

fn bench_err(e: impl std::fmt::Display) -> WorldBenchError {
    WorldBenchError::Entry(e.to_string())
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
            .map_err(bench_err)
    }
    fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
        let out = self.engine.step(action).map_err(bench_err)?;
        Ok(WorldStepPrediction {
            frame: out.frame_image().map_err(bench_err)?,
            reward: out.reward().map_err(bench_err)?,
            done: out.done().map_err(bench_err)?,
        })
    }
}

fn build_arena_episodes(episodes: usize, steps: usize, seed: u64) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let (mut eps, mut space) = (Vec::with_capacity(episodes), None);
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let sp = env.action_space();
        space = Some(sp.clone());
        let mut rng = folo_data::Rng::derive(&[seed, 0xA2E4, ep as u64]);
        let mut pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
        pol.reset();
        let init = env.reset(seed + ep as u64);
        let (mut frames, mut actions, mut rewards, mut dones) = (
            vec![init.frame],
            Vec::with_capacity(steps),
            Vec::with_capacity(steps),
            Vec::with_capacity(steps),
        );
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
    let train_ds = build_arena_episodes(6, 12, 100);
    let eval_sample = SampleConfig::new(OdeSolver::Euler, 2);
    let train_cfg = WorldTrainConfig {
        model: tiny_cfg(32, 2, 9),
        flow: FlowObjectiveConfig {
            logit_normal_mean: -0.6,
            logit_normal_std: 0.7,
            context_noise_prob: 0.0,
            max_context_noise: 0.0,
            cfg_drop_prob: 0.0,
            ..Default::default()
        },
        sample: eval_sample,
        batch_size: 8,
        lr0: 1.5e-3,
        lrf: 0.05,
        weight_decay: 0.0,
        warmup_iters: 8,
        use_ema: false,
        seed: 7,
        ..tiny_train_cfg(32, 2, 9, 14)
    };

    let first_epoch_loss = Arc::new(Mutex::new(None::<f32>));
    let first_epoch_cb = first_epoch_loss.clone();
    let mut trainer = WorldTrainer::new(train_cfg, train_ds, None).unwrap().with_event_callback(move |ev| {
        if let folo_api::WorldEvent::Epoch(ep) = ev {
            let mut guard = first_epoch_cb.lock().unwrap();
            if guard.is_none() {
                *guard = Some(ep.train_loss.flow);
            }
        }
    });
    let sum = trainer.train().unwrap();
    let (initial_loss, final_loss) = (first_epoch_loss.lock().unwrap().unwrap(), sum.final_train_loss.flow);
    let mut trained_engine = RolloutEngine::new(trainer.into_best_model(), eval_sample, 42).unwrap();

    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 32, continuous: Some(false) };
    let eval_res = WorldEvaluator::evaluate_env(
        &mut trained_engine,
        "arena",
        env_cfg,
        &test_eval_cfg(eval_sample, 2, 1, 2, 2, 42),
    )
    .unwrap();
    assert!(eval_res.report.psnr_1step.is_some());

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
    eprintln!(
        "CPU arena 32x32 convergence gate ({:.2}s): flow {initial_loss:.4} -> {final_loss:.4}, delta_psnr={:+.2} dB, acs={:?}/{:.4}",
        t0.elapsed().as_secs_f64(),
        report.horizon.mean_copy_last_delta_psnr,
        report.counterfactual.acs_accuracy,
        report.counterfactual.acs_divergence
    );
    assert!(final_loss < initial_loss * 0.65);
    assert!(report.horizon.mean_copy_last_delta_psnr > 0.0);
    assert!(
        report.counterfactual.acs_accuracy.is_some_and(|a| a >= 0.5)
            && report.counterfactual.acs_divergence > 0.0
    );
}
