//! GPU interactive and batched MPC rollout benchmark for native [`DiTWorldModel`] and
//! [`LatentDiTWorldModel`] (`DiTScale::Nano` & `DiTScale::Small`, F32 & F16).

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use common::{GpuBenchEnv, d8c8_vae_cfg, fmt_refusal, prep_eval, sync};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldConfig, DiTWorldModel, LatentDiTWorldModel, OdeSolver,
    RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldVae,
};

const WARMUP_STEPS: usize = 4;
const SINGLE_ITERS: usize = 30;
const BATCH_ITERS: usize = 15;
const TIMED_ROUNDS: usize = 3;

fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) }
}

fn make_dit_cfg(
    scale: DiTScale,
    size: [u32; 2],
    patch: usize,
    latent_ch: Option<usize>,
    rd: bool,
) -> DiTWorldConfig {
    let c = DiTWorldConfig::from_scale(scale, size, 4, WorldActionConfig::Discrete { num_actions: 9 })
        .with_patch_size(patch)
        .with_reward_done(rd);
    if let Some(ch) = latent_ch { c.with_latent_channels(ch) } else { c }
}

fn build_pixel_dit(scale: DiTScale, rd: bool, dtype: DType, dev: Device) -> DiTWorldModel {
    prep_eval(
        DiTWorldModel::new(make_dit_cfg(scale, [64, 64], 4, None, rd), &mut Rng::seed(42)).unwrap(),
        dtype,
        dev,
    )
}

fn build_latent_dit(scale: DiTScale, rd: bool, dtype: DType, dev: Device) -> LatentDiTWorldModel {
    let dit =
        DiTWorldModel::new(make_dit_cfg(scale, [256, 256], 2, Some(8), rd), &mut Rng::seed(42)).unwrap();
    let vae = WorldVae::new(d8c8_vae_cfg(VaeUpsample::Nearest), &mut Rng::seed(11)).unwrap();
    prep_eval(LatentDiTWorldModel::new(dit, vae).unwrap(), dtype, dev)
}

fn bench_single<W: WorldModel>(
    label: &str,
    model: W,
    init_ctx: Tensor,
    steps: usize,
    use_plans: bool,
    dev: Device,
) {
    let mut engine = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, steps), 123).unwrap();
    engine.set_plans_enabled(use_plans);
    engine.reset_tensor(init_ctx, Some(123)).unwrap();
    for i in 0..WARMUP_STEPS {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let rep0 = engine.plan_replays();
    let round_ms: Vec<f64> = (0..TIMED_ROUNDS)
        .map(|r| {
            let t0 = Instant::now();
            for i in 0..SINGLE_ITERS {
                let _ = engine.step(&Action::Discrete(((r * SINGLE_ITERS + i) % 9) as u32)).unwrap();
            }
            sync(dev);
            t0.elapsed().as_secs_f64() * 1000.0 / (SINGLE_ITERS as f64)
        })
        .collect();
    let ms = median_f64(round_ms);
    println!(
        "{label:<52} | {ms:7.3} ms/step | {:7.1} FPS | replays={}/{}{}",
        1000.0 / ms,
        engine.plan_replays() - rep0,
        TIMED_ROUNDS * SINGLE_ITERS,
        fmt_refusal(engine.plan_refusal())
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
    let step = |e: &mut BatchedRolloutEngine<W>| {
        if latents_only {
            let _ = e.step_batch_latents(&actions).unwrap();
        } else {
            let _ = e.step_batch(&actions).unwrap();
        }
    };
    for _ in 0..WARMUP_STEPS {
        step(&mut engine);
    }
    sync(dev);
    let rep0 = engine.plan_replays();
    let round_ms: Vec<f64> = (0..TIMED_ROUNDS)
        .map(|_| {
            let t0 = Instant::now();
            for _ in 0..BATCH_ITERS {
                step(&mut engine);
            }
            sync(dev);
            t0.elapsed().as_secs_f64() * 1000.0 / (BATCH_ITERS as f64)
        })
        .collect();
    let ms = median_f64(round_ms);
    println!(
        "{label:<52} | {ms:7.3} ms/b{batch:<2} | {:7.0} br/s | replays={}/{}{}",
        (batch as f64) * 1000.0 / ms,
        engine.plan_replays() - rep0,
        TIMED_ROUNDS * BATCH_ITERS,
        fmt_refusal(engine.plan_refusal())
    );
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    println!("=== DiTWorldModel parameter counts (context=4, discrete=9, no reward/done) ===");
    for scale in [DiTScale::TinyTest, DiTScale::Nano, DiTScale::Small, DiTScale::Medium] {
        let p_pix = DiTWorldModel::new(make_dit_cfg(scale, [64, 64], 4, None, false), &mut Rng::seed(0))
            .unwrap()
            .num_parameters();
        let p_lat = DiTWorldModel::new(make_dit_cfg(scale, [256, 256], 2, Some(8), false), &mut Rng::seed(0))
            .unwrap()
            .num_parameters();
        println!(
            "  {:<14} (D={:<3} L={:<2} H={}) : {:>10} params (64x64 p=4) | {:>10} params (32x32x8 p=2)",
            scale.as_str(),
            scale.embed_dim(),
            scale.depth(),
            scale.num_heads(),
            p_pix,
            p_lat
        );
    }
    env.print_adapter();
    println!(
        "Protocol: median of {TIMED_ROUNDS} rounds ({SINGLE_ITERS} single / {BATCH_ITERS} batch steps each, {WARMUP_STEPS} warmup)"
    );

    let dtypes = env.dtypes();
    let pixel_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    let latent_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    let single_modes = [
        (1, false, "1-step Euler (eager)"),
        (1, true, "1-step Euler (ForwardPlans)"),
        (3, true, "3-step Euler (ForwardPlans)"),
    ];

    println!("\n=== 1. Pixel-space DiTWorldModel @ 64x64 (patch=4, 256 tokens, B=1) ===\n{:-<104}", "");
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in &dtypes {
            for (steps, plans, tag) in single_modes {
                bench_single(
                    &format!("{} {dt_name} {tag}", scale.as_str()),
                    build_pixel_dit(scale, false, dtype, env.dev),
                    pixel_ctx.clone(),
                    steps,
                    plans,
                    env.dev,
                );
            }
        }
    }

    println!(
        "\n=== 2. LatentDiTWorldModel + WorldVae(d8c8) @ 256x256 -> 32x32x8 (patch=2, 256 tokens, B=1) ===\n{:-<104}",
        ""
    );
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in &dtypes {
            for (steps, plans, tag) in single_modes {
                bench_single(
                    &format!("{} latent {dt_name} {tag}", scale.as_str()),
                    build_latent_dit(scale, false, dtype, env.dev),
                    latent_ctx.clone(),
                    steps,
                    plans,
                    env.dev,
                );
            }
        }
    }

    let batch = 16usize;
    println!("\n=== 3. BatchedRolloutEngine (B={batch}, reward/done, 1-step Euler) ===\n{:-<104}", "");
    for scale in [DiTScale::Nano, DiTScale::Small] {
        for &(dt_name, dtype) in &dtypes {
            bench_batched(
                &format!("{} 64x64 pixel p=4 {dt_name} (B={batch})", scale.as_str()),
                build_pixel_dit(scale, true, dtype, env.dev),
                pixel_ctx.clone(),
                batch,
                false,
                env.dev,
            );
            bench_batched(
                &format!("{} 32x32x8 latents-only p=2 {dt_name} (B={batch})", scale.as_str()),
                build_latent_dit(scale, true, dtype, env.dev),
                latent_ctx.clone(),
                batch,
                true,
                env.dev,
            );
        }
    }
}
