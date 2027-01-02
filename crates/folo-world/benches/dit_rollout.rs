//! GPU interactive and batched MPC rollout benchmark for native [`DiTWorldModel`] and
//! [`LatentDiTWorldModel`] (`DiTScale::Nano` & `DiTScale::Small`, F32 & F16).

#[path = "common/mod.rs"]
mod common;

use common::{
    GpuBenchEnv, bench_single_rounds, d8c8_vae_cfg, discrete_actions, dit_cfg, fmt_refusal, init_ctx,
    prep_eval, time_batched_rounds,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::Module;
use folo_world::vae::VaeUpsample;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldModel, LatentDiTWorldModel, OdeSolver, SampleConfig, WorldModel,
    WorldVae,
};

const SINGLE_ITERS: usize = 30;
const BATCH_ITERS: usize = 15;
const TIMED_ROUNDS: usize = 3;

fn build_pixel_dit(scale: DiTScale, rd: bool, dtype: DType, dev: Device) -> DiTWorldModel {
    prep_eval(
        DiTWorldModel::new(dit_cfg(scale, [64, 64], 4, None, rd), &mut Rng::seed(42)).unwrap(),
        dtype,
        dev,
    )
}

fn build_latent_dit(scale: DiTScale, rd: bool, dtype: DType, dev: Device) -> LatentDiTWorldModel {
    let dit = DiTWorldModel::new(dit_cfg(scale, [256, 256], 2, Some(8), rd), &mut Rng::seed(42)).unwrap();
    let vae = WorldVae::new(d8c8_vae_cfg(VaeUpsample::Nearest), &mut Rng::seed(11)).unwrap();
    prep_eval(LatentDiTWorldModel::new(dit, vae).unwrap(), dtype, dev)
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
    let actions = discrete_actions(batch, 9);
    let (ms, replays, refusal) =
        time_batched_rounds(&mut engine, &actions, latents_only, dev, TIMED_ROUNDS, BATCH_ITERS);
    println!(
        "{label:<52} | {ms:7.3} ms/b{batch:<2} | {:7.0} br/s | replays={replays}/{}{}",
        (batch as f64) * 1000.0 / ms,
        TIMED_ROUNDS * BATCH_ITERS,
        fmt_refusal(refusal)
    );
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    println!("=== DiTWorldModel parameter counts (context=4, discrete=9, no reward/done) ===");
    for scale in [DiTScale::TinyTest, DiTScale::Nano, DiTScale::Small, DiTScale::Medium] {
        let p_pix = DiTWorldModel::new(dit_cfg(scale, [64, 64], 4, None, false), &mut Rng::seed(0))
            .unwrap()
            .num_parameters();
        let p_lat = DiTWorldModel::new(dit_cfg(scale, [256, 256], 2, Some(8), false), &mut Rng::seed(0))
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
        "Protocol: median of {TIMED_ROUNDS} rounds ({SINGLE_ITERS} single / {BATCH_ITERS} batch steps each, 4 warmup)"
    );

    let (dtypes, pixel_ctx, latent_ctx) = (env.dtypes(), init_ctx(12, 64, 64), init_ctx(32, 32, 32));
    let single_modes = [
        (1, false, "1-step Euler (eager)"),
        (1, true, "1-step Euler (ForwardPlans)"),
        (3, true, "3-step Euler (ForwardPlans)"),
    ];
    let run_single_suite = |title: &str, latent: bool| {
        println!("\n=== {title} ===\n{:-<104}", "");
        for scale in [DiTScale::Nano, DiTScale::Small] {
            for &(dt_name, dtype) in &dtypes {
                for (steps, plans, tag) in single_modes {
                    let sc = SampleConfig::new(OdeSolver::Euler, steps);
                    if latent {
                        bench_single_rounds(
                            &format!("{} latent {dt_name} {tag}", scale.as_str()),
                            52,
                            build_latent_dit(scale, false, dtype, env.dev),
                            latent_ctx.clone(),
                            sc,
                            plans,
                            env.dev,
                            TIMED_ROUNDS,
                            SINGLE_ITERS,
                        );
                    } else {
                        bench_single_rounds(
                            &format!("{} {dt_name} {tag}", scale.as_str()),
                            52,
                            build_pixel_dit(scale, false, dtype, env.dev),
                            pixel_ctx.clone(),
                            sc,
                            plans,
                            env.dev,
                            TIMED_ROUNDS,
                            SINGLE_ITERS,
                        );
                    }
                }
            }
        }
    };
    run_single_suite("1. Pixel-space DiTWorldModel @ 64x64 (patch=4, 256 tokens, B=1)", false);
    run_single_suite(
        "2. LatentDiTWorldModel + WorldVae(d8c8) @ 256x256 -> 32x32x8 (patch=2, 256 tokens, B=1)",
        true,
    );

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
