//! GPU benchmark comparing `BatchedRolloutEngine` (`B = 16` parallel trajectories) against `16x`
//! sequential `B = 1` `RolloutEngine` rollouts for MPC / counterfactual planning:
//!
//! 1. `folo-world-n` @ 64x64 pixel-space (with reward/done heads, F32 & F16, 1-step & 3-step Euler)
//! 2. `LatentFlowWorldModel` (`folo-world-n` + `WorldVae d8c8`) @ 256x256 (`32x32x8` latent, with
//!    reward/done heads, F32 & F16, 1-step Euler): sequential `B = 1`, batched `B = 16` decoded, and
//!    batched `B = 16` latents-only (`step_batch_latents`, skipping VAE decode during MPC lookahead).

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn bench_pixel_pair(
    label: &str,
    dtype: DType,
    solver: OdeSolver,
    steps: usize,
    batch: usize,
    dev: Device,
    iters: usize,
) {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true);

    // 1. Sequential B=1 baseline (measuring batch * 1 step).
    let mut seq_model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(42)).unwrap();
    if dtype != DType::F32 {
        seq_model.to_dtype(dtype).unwrap();
    }
    seq_model.to_device(dev).unwrap();
    seq_model.eval();
    let mut seq_eng = RolloutEngine::new(seq_model, SampleConfig::new(solver, steps), 123).unwrap();
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    seq_eng.reset_tensor(init_ctx.clone(), Some(123)).unwrap();
    for i in 0..4 {
        let _ = seq_eng.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    let seq_replays_before = seq_eng.plan_replays();
    let t0 = Instant::now();
    for step_idx in 0..iters {
        for b in 0..batch {
            let _ = seq_eng.step(&Action::Discrete(((step_idx + b) % 9) as u32)).unwrap();
        }
    }
    sync(dev);
    let seq_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let seq_replays = seq_eng.plan_replays() - seq_replays_before;

    // 2. Batched B=batch engine.
    let mut bat_model = FlowWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
    if dtype != DType::F32 {
        bat_model.to_dtype(dtype).unwrap();
    }
    bat_model.to_device(dev).unwrap();
    bat_model.eval();
    let mut bat_eng =
        BatchedRolloutEngine::new(bat_model, SampleConfig::new(solver, steps), batch, 123).unwrap();
    bat_eng.reset_tensor_broadcast(init_ctx, Some(123)).unwrap();
    let actions: Vec<Action> = (0..batch).map(|b| Action::Discrete((b % 9) as u32)).collect();
    for _ in 0..4 {
        let _ = bat_eng.step_batch(&actions).unwrap();
    }
    sync(dev);

    let bat_replays_before = bat_eng.plan_replays();
    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = bat_eng.step_batch(&actions).unwrap();
    }
    sync(dev);
    let bat_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let bat_replays = bat_eng.plan_replays() - bat_replays_before;
    let branch_fps = (batch as f64) * 1000.0 / bat_ms;
    let speedup = seq_ms / bat_ms;

    println!(
        "{label:<28} | seq {batch}xB=1: {seq_ms:6.2} ms (rep {seq_replays}/{}) | bat B={batch}: {bat_ms:6.2} ms ({branch_fps:7.0} br/s, rep {bat_replays}/{iters}) | {speedup:5.2}x{}",
        iters * batch,
        bat_eng.plan_refusal().map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
}

fn bench_latent_256(dtype: DType, batch: usize, dev: Device, iters: usize) {
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8);
    let fcfg = WorldModelConfig::new(
        WorldScale::Nano,
        [256, 256],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(8)
    .with_reward_done(true);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let init_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    let actions: Vec<Action> = (0..batch).map(|b| Action::Discrete((b % 9) as u32)).collect();

    // 1. Sequential B=1 decoded.
    let mut seq_model = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg.clone(), &mut Rng::seed(42)).unwrap(),
        WorldVae::new(vcfg.clone(), &mut Rng::seed(11)).unwrap(),
    )
    .unwrap();
    if dtype != DType::F32 {
        seq_model.to_dtype(dtype).unwrap();
    }
    seq_model.to_device(dev).unwrap();
    seq_model.eval();
    let mut seq_eng = RolloutEngine::new(seq_model, sample_cfg, 123).unwrap();
    seq_eng.reset_tensor(init_ctx.clone(), Some(123)).unwrap();
    for i in 0..4 {
        let _ = seq_eng.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let t0 = Instant::now();
    for step_idx in 0..iters {
        for b in 0..batch {
            let _ = seq_eng.step(&Action::Discrete(((step_idx + b) % 9) as u32)).unwrap();
        }
    }
    sync(dev);
    let seq_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    // 2. Batched B=batch (latents-only AND decoded).
    let mut bat_model = LatentFlowWorldModel::new(
        FlowWorldModel::new(fcfg, &mut Rng::seed(42)).unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(11)).unwrap(),
    )
    .unwrap();
    if dtype != DType::F32 {
        bat_model.to_dtype(dtype).unwrap();
    }
    bat_model.to_device(dev).unwrap();
    bat_model.eval();
    let mut bat_eng = BatchedRolloutEngine::new(bat_model, sample_cfg, batch, 123).unwrap();
    bat_eng.reset_tensor_broadcast(init_ctx, Some(123)).unwrap();

    // Decoded batched steps.
    for _ in 0..4 {
        let _ = bat_eng.step_batch(&actions).unwrap();
    }
    sync(dev);
    let rep_dec_0 = bat_eng.plan_replays();
    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = bat_eng.step_batch(&actions).unwrap();
    }
    sync(dev);
    let dec_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let rep_dec = bat_eng.plan_replays() - rep_dec_0;
    let dec_refusal = bat_eng.plan_refusal();

    // Latents-only batched steps (skipping 256x256 VAE decode).
    for _ in 0..4 {
        let _ = bat_eng.step_batch_latents(&actions).unwrap();
    }
    sync(dev);
    let rep_lat_0 = bat_eng.plan_replays();
    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = bat_eng.step_batch_latents(&actions).unwrap();
    }
    sync(dev);
    let lat_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let rep_lat = bat_eng.plan_replays() - rep_lat_0;
    let lat_refusal = bat_eng.plan_refusal();

    let dtype_name = if dtype == DType::F16 { "F16" } else { "F32" };
    println!(
        "{dtype_name} 256x256 latent decoded  | seq {batch}xB=1: {seq_ms:6.2} ms | bat B={batch}: {dec_ms:6.2} ms ({:7.0} br/s, rep {rep_dec}/{iters}) | {:5.2}x{}",
        (batch as f64) * 1000.0 / dec_ms,
        seq_ms / dec_ms,
        dec_refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
    println!(
        "{dtype_name} 256x256 latents-only    | seq {batch}xB=1: {seq_ms:6.2} ms | bat B={batch}: {lat_ms:6.2} ms ({:7.0} br/s, rep {rep_lat}/{iters}) | {:5.2}x{}",
        (batch as f64) * 1000.0 / lat_ms,
        seq_ms / lat_ms,
        lat_refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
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
    let batch = 16usize;
    let iters = 15usize;

    println!("=== BatchedRolloutEngine (B={batch}) vs {batch}x sequential RolloutEngine (B=1) ===");
    println!("Adapter: {} ({}, shader_f16={})", sum.name, sum.backend, ctx.caps().shader_f16);
    println!("{:-<118}", "");

    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        bench_pixel_pair(
            &format!("{dtype_name} 64x64 1-step Euler"),
            dtype,
            OdeSolver::Euler,
            1,
            batch,
            dev,
            iters,
        );
        bench_pixel_pair(
            &format!("{dtype_name} 64x64 3-step Euler"),
            dtype,
            OdeSolver::Euler,
            3,
            batch,
            dev,
            iters,
        );
    }

    println!("{:-<118}", "");
    bench_latent_256(DType::F32, batch, dev, iters);
    if ctx.caps().shader_f16 {
        bench_latent_256(DType::F16, batch, dev, iters);
    }
}
