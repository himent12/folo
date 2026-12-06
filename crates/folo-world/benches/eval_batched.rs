//! GPU benchmark measuring end-to-end wall-clock speedup of [`WorldEvaluator::evaluate_env`] and
//! [`WorldEvaluator::evaluate_dataset`] across `eval_batch_size = 1` vs `4` vs `8`:
//!
//! 1. `folo-world-n` @ 64x64 pixel-space (F32 & F16, 3-step Euler, 8 episodes, horizon 8, 4 CF pairs)
//! 2. `LatentFlowWorldModel` (`folo-world-n` + `WorldVae d8c8`) @ 256x256 (`32x32x8` latent, F32 & F16,
//!    3-step Euler, 8 episodes, horizon 8, 4 CF pairs, including late-terminating terminal-aligned probes)

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig,
    WorldEvalConfig, WorldEvaluator, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn synth_dataset(size: u32, num_episodes: usize, frames_per_ep: usize) -> InMemoryWorldDataset {
    let n_trans = frames_per_ep - 1;
    let mut episodes = Vec::with_capacity(num_episodes);
    for ep in 0..num_episodes {
        let frames: Vec<Image> = (0..frames_per_ep)
            .map(|k| Image::new(size, size, [((ep * 29 + k * 7) % 256) as u8, 64, 128]))
            .collect();
        let actions_discrete: Vec<u32> = (0..n_trans).map(|t| ((ep + t) % 9) as u32).collect();
        let rewards = vec![0.25f32; n_trans];
        let mut dones = vec![DoneFlag::Running; n_trans];
        // Half the episodes terminate late to exercise batched latent-only terminal-aligned probes.
        if ep % 2 == 0 {
            dones[n_trans - 1] = DoneFlag::Terminated;
        }
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    }
}

fn bench_pixel_eval(dtype: DType, dev: Device) {
    let dtype_name = if dtype == DType::F16 { "F16" } else { "F32" };
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);
    let sample = SampleConfig::new(OdeSolver::Euler, 3);
    let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();
    let mut engine = RolloutEngine::new(model, sample, 7).unwrap();

    let env_cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 32, continuous: Some(false) };
    let ds = synth_dataset(64, 8, 20);
    let base_eval = WorldEvalConfig {
        sample,
        horizon: 8,
        max_episodes: 8,
        counterfactual_pairs: 4,
        counterfactual_horizon: 4,
        entity_color_tol: 36,
        seed: 42,
        eval_batch_size: 1,
    };

    // Warmup GPU shaders/allocator once.
    let _ = WorldEvaluator::evaluate_env(
        &mut engine,
        "arena",
        env_cfg.clone(),
        &WorldEvalConfig { max_episodes: 1, counterfactual_pairs: 0, horizon: 1, ..base_eval.clone() },
    )
    .unwrap();
    sync(dev);

    let mut base_env_ms = 0.0;
    for b in [1usize, 4, 8] {
        let ev = base_eval.clone().with_eval_batch_size(b);
        // Warm up Vulkan pipelines once per batch size (matching `benches/batched_rollout.rs`).
        let warm = WorldEvalConfig { horizon: 1, counterfactual_pairs: 0, ..ev.clone() };
        let _ = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg.clone(), &warm).unwrap();
        sync(dev);
        let t0 = Instant::now();
        let res = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg.clone(), &ev).unwrap();
        sync(dev);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if b == 1 {
            base_env_ms = wall_ms;
        }
        println!(
            "{dtype_name} 64x64 evaluate_env     | B={b} | wall: {wall_ms:7.1} ms | speedup: {:5.2}x | step_ms: {:5.2} ms ({:6.1} FPS)",
            base_env_ms / wall_ms,
            res.report.step_ms,
            res.report.fps,
        );
    }

    let mut base_ds_ms = 0.0;
    for b in [1usize, 4, 8] {
        let ev = base_eval.clone().with_eval_batch_size(b);
        let warm = WorldEvalConfig { horizon: 1, counterfactual_pairs: 0, ..ev.clone() };
        let _ = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &warm).unwrap();
        sync(dev);
        let t0 = Instant::now();
        let res = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev).unwrap();
        sync(dev);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if b == 1 {
            base_ds_ms = wall_ms;
        }
        println!(
            "{dtype_name} 64x64 evaluate_dataset | B={b} | wall: {wall_ms:7.1} ms | speedup: {:5.2}x | step_ms: {:5.2} ms ({:6.1} FPS)",
            base_ds_ms / wall_ms,
            res.report.step_ms,
            res.report.fps,
        );
    }
}

fn bench_latent_eval(dtype: DType, dev: Device) {
    let dtype_name = if dtype == DType::F16 { "F16" } else { "F32" };
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8);
    let fcfg = WorldModelConfig::new(
        WorldScale::Nano,
        [256, 256],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(8)
    .with_reward_done(true);
    let sample = SampleConfig::new(OdeSolver::Euler, 3);
    let mut model = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg, &mut Rng::seed(42)).unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(11)).unwrap(),
    )
    .unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();
    let mut engine = RolloutEngine::new(model, sample, 7).unwrap();

    let ds = synth_dataset(256, 8, 20);
    let base_eval = WorldEvalConfig {
        sample,
        horizon: 8,
        max_episodes: 8,
        counterfactual_pairs: 4,
        counterfactual_horizon: 4,
        entity_color_tol: 36,
        seed: 42,
        eval_batch_size: 1,
    };

    // Warmup.
    let _ = WorldEvaluator::evaluate_dataset(
        &mut engine,
        &ds,
        &WorldEvalConfig { max_episodes: 1, counterfactual_pairs: 0, horizon: 1, ..base_eval.clone() },
    )
    .unwrap();
    sync(dev);

    let mut base_ds_ms = 0.0;
    for b in [1usize, 4, 8] {
        let ev = base_eval.clone().with_eval_batch_size(b);
        let warm = WorldEvalConfig { horizon: 1, counterfactual_pairs: 0, ..ev.clone() };
        let _ = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &warm).unwrap();
        sync(dev);
        let t0 = Instant::now();
        let res = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev).unwrap();
        sync(dev);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if b == 1 {
            base_ds_ms = wall_ms;
        }
        println!(
            "{dtype_name} 256x256 latent dataset | B={b} | wall: {wall_ms:7.1} ms | speedup: {:5.2}x | step_ms: {:5.2} ms ({:6.1} FPS)",
            base_ds_ms / wall_ms,
            res.report.step_ms,
            res.report.fps,
        );
    }
}

fn main() {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU adapter available: {e}");
            return;
        }
    };
    let dev = folo_gpu::init().expect("init folo-gpu");
    let sum = ctx.summary();
    println!("=== WorldEvaluator Batched GPU Benchmark (eval_batch_size = 1 vs 4 vs 8) ===");
    println!("Adapter: {} ({}, shader_f16={})", sum.name, sum.backend, ctx.caps().shader_f16);
    println!("{:-<108}", "");

    bench_pixel_eval(DType::F32, dev);
    if ctx.caps().shader_f16 {
        println!("{:-<108}", "");
        bench_pixel_eval(DType::F16, dev);
    }
    println!("{:-<108}", "");
    bench_latent_eval(DType::F32, dev);
    if ctx.caps().shader_f16 {
        println!("{:-<108}", "");
        bench_latent_eval(DType::F16, dev);
    }
}
