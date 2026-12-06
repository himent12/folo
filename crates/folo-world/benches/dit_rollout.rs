//! GPU interactive and batched MPC rollout benchmark for native [`DiTWorldModel`] and
//! [`LatentDiTWorldModel`] (`DiTScale::Nano` & `DiTScale::Small`, F32 & F16):
//!
//! 1. Single-stream 64×64 pixel-space rollout (`patch_size = 4`, `16×16 = 256` tokens,
//!    1-step & 3-step Euler, eager vs `ForwardPlans::run_many`).
//! 2. Single-stream 256×256 → 32×32×8 latent-space rollout (`LatentDiTWorldModel` + `WorldVae d8c8`,
//!    `patch_size = 2`, `16×16 = 256` tokens, 1-step & 3-step Euler).
//! 3. Batched parallel MPC rollout (`BatchedRolloutEngine`, `B = 16`, `predict_reward_done = true`,
//!    1-step Euler) for 64×64 pixel-space and 256×256 latent-space (`step_batch_latents`, skipping
//!    VAE pixel decoding during lookahead).

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, LatentDiTWorldModel, OdeSolver,
    RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldVae, WorldVaeConfig,
};

const WARMUP_STEPS: usize = 4;
const SINGLE_ITERS: usize = 30;
const BATCH_ITERS: usize = 15;
const TIMED_ROUNDS: usize = 3;

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) }
}

fn make_pixel_dit(scale: DiTScale, patch_size: usize, reward_done: bool) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(scale, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
        .with_patch_size(patch_size)
        .with_reward_done(reward_done)
}

fn make_latent_dit(scale: DiTScale, patch_size: usize, reward_done: bool) -> DiTWorldConfig {
    DiTWorldConfig::from_scale(scale, [256, 256], 4, WorldActionConfig::Discrete { num_actions: 9 })
        .with_patch_size(patch_size)
        .with_latent_channels(8)
        .with_reward_done(reward_done)
}

fn bench_single<W: WorldModel>(
    label: &str,
    model: W,
    init_ctx: Tensor,
    solver: OdeSolver,
    steps: usize,
    use_plans: bool,
    dev: Device,
) {
    let mut engine = RolloutEngine::new(model, SampleConfig::new(solver, steps), 123).unwrap();
    engine.set_plans_enabled(use_plans);
    engine.reset_tensor(init_ctx, Some(123)).unwrap();

    for i in 0..WARMUP_STEPS {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    let replays_before = engine.plan_replays();
    let mut round_ms = Vec::with_capacity(TIMED_ROUNDS);
    for r in 0..TIMED_ROUNDS {
        let t0 = Instant::now();
        for i in 0..SINGLE_ITERS {
            let _ = engine.step(&Action::Discrete(((r * SINGLE_ITERS + i) % 9) as u32)).unwrap();
        }
        sync(dev);
        round_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / (SINGLE_ITERS as f64));
    }
    let ms_per_step = median_f64(round_ms);
    let fps = 1000.0 / ms_per_step;
    let total_steps = TIMED_ROUNDS * SINGLE_ITERS;
    let replays = engine.plan_replays() - replays_before;
    let refusal = engine.plan_refusal();

    println!(
        "{label:<52} | {ms_per_step:7.3} ms/step | {fps:7.1} FPS | replays={replays}/{total_steps}{}",
        refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
}

fn bench_batched<W: WorldModel>(
    label: &str,
    model: W,
    init_ctx: Tensor,
    batch: usize,
    latents_only: bool,
    dev: Device,
) {
    let mut engine =
        BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), batch, 123).unwrap();
    engine.reset_tensor_broadcast(init_ctx, Some(123)).unwrap();
    let actions: Vec<Action> = (0..batch).map(|b| Action::Discrete((b % 9) as u32)).collect();

    for _ in 0..WARMUP_STEPS {
        if latents_only {
            let _ = engine.step_batch_latents(&actions).unwrap();
        } else {
            let _ = engine.step_batch(&actions).unwrap();
        }
    }
    sync(dev);

    let replays_before = engine.plan_replays();
    let mut round_ms = Vec::with_capacity(TIMED_ROUNDS);
    for _ in 0..TIMED_ROUNDS {
        let t0 = Instant::now();
        for _ in 0..BATCH_ITERS {
            if latents_only {
                let _ = engine.step_batch_latents(&actions).unwrap();
            } else {
                let _ = engine.step_batch(&actions).unwrap();
            }
        }
        sync(dev);
        round_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / (BATCH_ITERS as f64));
    }
    let ms_per_batch = median_f64(round_ms);
    let branch_fps = (batch as f64) * 1000.0 / ms_per_batch;
    let total_batches = TIMED_ROUNDS * BATCH_ITERS;
    let replays = engine.plan_replays() - replays_before;
    let refusal = engine.plan_refusal();

    println!(
        "{label:<52} | {ms_per_batch:7.3} ms/b{batch:<2} | {branch_fps:7.0} br/s | replays={replays}/{total_batches}{}",
        refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
    );
}

fn build_pixel_model(
    scale: DiTScale,
    patch_size: usize,
    reward_done: bool,
    dtype: DType,
    dev: Device,
) -> DiTWorldModel {
    let cfg = make_pixel_dit(scale, patch_size, reward_done);
    let mut model = DiTWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();
    model
}

fn build_latent_model(
    scale: DiTScale,
    patch_size: usize,
    reward_done: bool,
    dtype: DType,
    dev: Device,
) -> LatentDiTWorldModel {
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8);
    let dcfg = make_latent_dit(scale, patch_size, reward_done);
    let mut model = LatentDiTWorldModel::new(
        DiTWorldModel::new(dcfg, &mut Rng::seed(42)).unwrap(),
        WorldVae::new(vcfg, &mut Rng::seed(11)).unwrap(),
    )
    .unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();
    model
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
    let f16_ok = ctx.caps().shader_f16;

    println!("=== DiTWorldModel parameter counts (context=4, discrete=9, no reward/done) ===");
    for scale in [DiTScale::TinyTest, DiTScale::Nano, DiTScale::Small, DiTScale::Medium] {
        let p_pix =
            DiTWorldModel::new(make_pixel_dit(scale, 4, false), &mut Rng::seed(0)).unwrap().num_parameters();
        let p_lat =
            DiTWorldModel::new(make_latent_dit(scale, 2, false), &mut Rng::seed(0)).unwrap().num_parameters();
        println!(
            "  {:<14} (D={:<3} L={:<2} H={}) : {:>10} params (64x64 p=4) | {:>10} params (32x32x8 p=2)",
            scale.as_str(),
            scale.embed_dim(),
            scale.depth(),
            scale.num_heads(),
            p_pix,
            p_lat,
        );
    }

    println!("\nAdapter: {} ({}, shader_f16={f16_ok})", sum.name, sum.backend);
    println!(
        "Protocol: median of {TIMED_ROUNDS} rounds ({SINGLE_ITERS} single / {BATCH_ITERS} batch steps each, {WARMUP_STEPS} warmup)"
    );

    let dtypes: &[(&str, DType)] =
        if f16_ok { &[("F32", DType::F32), ("F16", DType::F16)] } else { &[("F32", DType::F32)] };

    // 1. Pixel-space 64x64 (patch_size = 4 -> 16x16 = 256 tokens), single-stream B=1.
    println!("\n=== 1. Pixel-space DiTWorldModel @ 64x64 (patch=4, 256 tokens, B=1) ===");
    println!("{:-<104}", "");
    let pixel_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in dtypes {
            bench_single(
                &format!("{} {dt_name} 1-step Euler (eager)", scale.as_str()),
                build_pixel_model(scale, 4, false, dtype, dev),
                pixel_ctx.clone(),
                OdeSolver::Euler,
                1,
                false,
                dev,
            );
            bench_single(
                &format!("{} {dt_name} 1-step Euler (ForwardPlans)", scale.as_str()),
                build_pixel_model(scale, 4, false, dtype, dev),
                pixel_ctx.clone(),
                OdeSolver::Euler,
                1,
                true,
                dev,
            );
            bench_single(
                &format!("{} {dt_name} 3-step Euler (ForwardPlans)", scale.as_str()),
                build_pixel_model(scale, 4, false, dtype, dev),
                pixel_ctx.clone(),
                OdeSolver::Euler,
                3,
                true,
                dev,
            );
        }
    }

    // 2. Latent-space 256x256 -> 32x32x8 (patch_size = 2 -> 16x16 = 256 tokens, decoded), B=1.
    println!(
        "\n=== 2. LatentDiTWorldModel + WorldVae(d8c8) @ 256x256 -> 32x32x8 (patch=2, 256 tokens, B=1) ==="
    );
    println!("{:-<104}", "");
    let latent_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in dtypes {
            bench_single(
                &format!("{} latent {dt_name} 1-step Euler (eager)", scale.as_str()),
                build_latent_model(scale, 2, false, dtype, dev),
                latent_ctx.clone(),
                OdeSolver::Euler,
                1,
                false,
                dev,
            );
            bench_single(
                &format!("{} latent {dt_name} 1-step Euler (ForwardPlans)", scale.as_str()),
                build_latent_model(scale, 2, false, dtype, dev),
                latent_ctx.clone(),
                OdeSolver::Euler,
                1,
                true,
                dev,
            );
            bench_single(
                &format!("{} latent {dt_name} 3-step Euler (ForwardPlans)", scale.as_str()),
                build_latent_model(scale, 2, false, dtype, dev),
                latent_ctx.clone(),
                OdeSolver::Euler,
                3,
                true,
                dev,
            );
        }
    }

    // 3. Batched parallel MPC rollout (BatchedRolloutEngine, B=16, reward/done heads, 1-step Euler).
    let batch = 16usize;
    println!("\n=== 3. BatchedRolloutEngine (B={batch}, reward/done, 1-step Euler) ===");
    println!("{:-<104}", "");
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in dtypes {
            bench_batched(
                &format!("{} 64x64 pixel p=4 {dt_name} (B={batch})", scale.as_str()),
                build_pixel_model(scale, 4, true, dtype, dev),
                pixel_ctx.clone(),
                batch,
                false,
                dev,
            );
            bench_batched(
                &format!("{} 32x32x8 latents-only p=2 {dt_name} (B={batch})", scale.as_str()),
                build_latent_model(scale, 2, true, dtype, dev),
                latent_ctx.clone(),
                batch,
                true,
                dev,
            );
        }
    }
}
