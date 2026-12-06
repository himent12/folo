//! End-to-end `folo-world` walkthrough on the built-in deterministic `arena` environment:
//! 1. Synthesises train and validation episodes in memory via `folo_data::world::create_env("arena")`.
//! 2. Trains a [`FlowWorldModel`] with [`WorldTrainer`] (Rectified Flow + WSD schedule).
//! 3. Moves the trained model into a [`RolloutEngine`] and evaluates 1-step & multi-step rollout quality,
//!    copy-last delta PSNR, and counterfactual ACS using [`WorldEvaluator`] and
//!    [`folo_bench::world::evaluate_world_entry`].
//!
//! Run from the repository root:
//! ```sh
//! cargo run --release -p folo-world --example world-arena
//! cargo run --release -p folo-world --example world-arena -- --gpu --scale folo-world-n --size 64 --epochs 20
//! ```

use std::sync::Arc;
use std::time::Instant;

use folo_api::WorldEvent;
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
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig,
    WorldEvalConfig, WorldEvaluator, WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig,
    WorldTrainer,
};

struct BenchAdapter {
    name: String,
    engine: RolloutEngine<FlowWorldModel>,
    seed: u64,
}

impl WorldEntry for BenchAdapter {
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
        Ok(WorldStepPrediction {
            frame: out.frame_image().map_err(|e| WorldBenchError::Entry(e.to_string()))?,
            reward: out.reward().map_err(|e| WorldBenchError::Entry(e.to_string()))?,
            done: out.done().map_err(|e| WorldBenchError::Entry(e.to_string()))?,
        })
    }
}

fn synth_arena(
    split: Split,
    size: u32,
    episodes: usize,
    steps: usize,
    seed: u64,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg = EnvConfig {
        resolution: [size, size],
        fps: 15.0,
        max_steps: steps as u32 + 4,
        continuous: Some(false),
    };
    let mut eps = Vec::with_capacity(episodes);
    let mut space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).expect("create arena");
        let sp = env.action_space();
        space = Some(sp.clone());
        let mut rng = folo_data::Rng::derive(&[seed, 0xA2E4, ep as u64]);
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
            actions.push(a.as_discrete().expect("discrete arena action"));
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
        split,
        action_space: space.expect("at least one episode"),
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut use_gpu = false;
    let mut scale = WorldScale::TinyTest;
    let mut size = 32u32;
    let mut epochs = 14u32;
    let mut episodes = 8usize;
    let mut steps = 16usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" => use_gpu = true,
            "--cpu" => use_gpu = false,
            "--scale" if i + 1 < args.len() => {
                i += 1;
                scale = WorldScale::parse(&args[i]).expect("valid scale");
            }
            "--size" if i + 1 < args.len() => {
                i += 1;
                size = args[i].parse().expect("valid image size");
            }
            "--epochs" if i + 1 < args.len() => {
                i += 1;
                epochs = args[i].parse().expect("valid epochs");
            }
            "--episodes" if i + 1 < args.len() => {
                i += 1;
                episodes = args[i].parse().expect("valid episodes");
            }
            "--steps" if i + 1 < args.len() => {
                i += 1;
                steps = args[i].parse().expect("valid steps");
            }
            other => {
                eprintln!("unknown argument: {other}");
                eprintln!(
                    "usage: world-arena [--cpu|--gpu] [--scale folo-world-tiny|folo-world-n|folo-world-s|folo-world-m] [--size 32|64] [--epochs N] [--episodes N] [--steps N]"
                );
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let device = if use_gpu { folo_gpu::init().expect("initialise GPU backend") } else { Device::Cpu };

    let t0 = Instant::now();
    println!("1. Synthesising arena {size}x{size} episodes ({episodes} train, 2 val, {steps} steps/ep)...");
    let train_ds = synth_arena(Split::Train, size, episodes, steps, 100);
    let val_ds = synth_arena(Split::Val, size, 2, steps, 200);

    let model_cfg =
        WorldModelConfig::new(scale, [size, size], 2, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);
    let eval_sample = SampleConfig::new(OdeSolver::Euler, 2);

    let train_cfg = WorldTrainConfig {
        model: model_cfg,
        flow: FlowObjectiveConfig {
            logit_normal_mean: -0.6,
            logit_normal_std: 0.7,
            context_noise_prob: 0.1,
            max_context_noise: 0.1,
            cfg_drop_prob: 0.0,
            ..FlowObjectiveConfig::default()
        },
        sample: eval_sample,
        optimizer: WorldOptimizerChoice::AdamW,
        epochs,
        batch_size: 8,
        lr0: 1.5e-3,
        lrf: 0.05,
        weight_decay: 1e-4,
        warmup_iters: 8,
        use_ema: false,
        seed: 7,
        device,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };

    println!("2. Training {scale} on {device:?} for {epochs} epochs...");
    let mut trainer = WorldTrainer::new(train_cfg, train_ds, Some(val_ds))
        .expect("create trainer")
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && (ep.epoch == 1 || ep.epoch.is_multiple_of(5) || ep.epoch == epochs)
            {
                println!(
                    "   epoch {:3}: flow={:.4} reward={:.4} done={:.4} ({:.2}s)",
                    ep.epoch, ep.train_loss.flow, ep.train_loss.reward, ep.train_loss.done, ep.duration_s
                );
            }
        });
    println!("   parameters: {}", trainer.model().num_parameters());
    let summary = trainer.train().expect("training succeeded");
    println!(
        "   done in {:.2}s ({} steps, final flow loss {:.4})",
        t0.elapsed().as_secs_f64(),
        summary.steps_completed,
        summary.final_train_loss.flow
    );

    println!("3. Running RolloutEngine + WorldEvaluator + folo_bench 4-axis evaluation...");
    let model = trainer.into_best_model();
    let mut engine = RolloutEngine::new(model, eval_sample, 42).expect("create rollout engine");

    let env_cfg = EnvConfig { resolution: [size, size], fps: 15.0, max_steps: 48, continuous: Some(false) };
    let eval_res = WorldEvaluator::evaluate_env(
        &mut engine,
        "arena",
        env_cfg,
        &WorldEvalConfig {
            sample: eval_sample,
            horizon: 4,
            max_episodes: 2,
            counterfactual_pairs: 4,
            counterfactual_horizon: 2,
            entity_color_tol: 36,
            seed: 42,
            ..WorldEvalConfig::default()
        },
    )
    .expect("evaluate_env");
    println!(
        "   WorldEvaluator: psnr_1step={:?} dB, ssim_1step={:.3}, copy_last_delta={:?} dB, \
         acs_acc={:.2}, acs_div={:.4}, step_ms={:.2} ms ({:.1} FPS)",
        eval_res.report.psnr_1step,
        eval_res.report.ssim_1step,
        eval_res.report.copy_last_delta_psnr,
        eval_res.report.acs_acc,
        eval_res.report.acs_div,
        eval_res.report.step_ms,
        eval_res.report.fps,
    );

    let bench_cfg = WorldBenchConfig {
        envs: vec!["arena".into()],
        resolution: [size, size],
        context_len: 2,
        horizon: 4,
        episodes_per_env: 2,
        counterfactual_pairs: 4,
        counterfactual_horizon: 2,
        seed: 42,
        policy: PolicyKind::Random { sticky_prob: 0.25 },
        entity_color_tol: 36,
        continuous: Some(false),
    };
    let mut adapter = BenchAdapter { name: scale.as_str().into(), engine, seed: 42 };
    let report = evaluate_world_entry("arena", &bench_cfg, &mut adapter).expect("evaluate_world_entry");
    println!(
        "   folo-bench (arena): mean_psnr={:.2} dB (copy_last {:.2} dB, delta {:+.2} dB), \
         acs_acc={:?}, acs_div={:.4}, presence_accuracy={:.3}",
        report.horizon.mean_psnr,
        report.horizon.mean_copy_last_psnr,
        report.horizon.mean_copy_last_delta_psnr,
        report.counterfactual.acs_accuracy,
        report.counterfactual.acs_divergence,
        report.entity_tracking.presence_accuracy,
    );
}
