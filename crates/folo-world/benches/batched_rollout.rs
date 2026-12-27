//! GPU benchmark comparing `BatchedRolloutEngine` (`B = 16` parallel trajectories) against `16x`
//! sequential `B = 1` `RolloutEngine` rollouts for MPC / counterfactual planning.

#[path = "common/mod.rs"]
mod common;

use common::{
    GpuBenchEnv, build_latent_flow, build_pixel_flow, discrete_actions, fmt_refusal, time_batched_steps,
    time_seq_batch,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_world::vae::VaeUpsample;
use folo_world::{BatchedRolloutEngine, OdeSolver, SampleConfig};

fn bench_pixel_pair(label: &str, dtype: DType, steps: usize, batch: usize, dev: Device, iters: usize) {
    let (sample, init_ctx) = (
        SampleConfig::new(OdeSolver::Euler, steps),
        Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7)),
    );
    let (seq_ms, seq_rep) =
        time_seq_batch(build_pixel_flow(9, true, 0, dtype, dev), init_ctx.clone(), sample, batch, dev, iters);
    let mut bat_eng =
        BatchedRolloutEngine::new(build_pixel_flow(9, true, 0, dtype, dev), sample, batch, 123).unwrap();
    bat_eng.reset_tensor_broadcast(init_ctx, Some(123)).unwrap();
    let (bat_ms, bat_rep, refusal) =
        time_batched_steps(&mut bat_eng, &discrete_actions(batch, 9), false, dev, iters);
    println!(
        "{label:<28} | seq {batch}xB=1: {seq_ms:6.2} ms (rep {seq_rep}/{}) | bat B={batch}: {bat_ms:6.2} ms ({:7.0} br/s, rep {bat_rep}/{iters}) | {:5.2}x{}",
        iters * batch,
        (batch as f64) * 1000.0 / bat_ms,
        seq_ms / bat_ms,
        fmt_refusal(refusal)
    );
}

fn bench_latent_256(dt_name: &str, dtype: DType, batch: usize, dev: Device, iters: usize) {
    let (sample, init_ctx, actions) = (
        SampleConfig::new(OdeSolver::Euler, 1),
        Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7)),
        discrete_actions(batch, 9),
    );
    let (seq_ms, _) = time_seq_batch(
        build_latent_flow(9, true, VaeUpsample::Nearest, dtype, dev),
        init_ctx.clone(),
        sample,
        batch,
        dev,
        iters,
    );
    let mut bat_eng = BatchedRolloutEngine::new(
        build_latent_flow(9, true, VaeUpsample::Nearest, dtype, dev),
        sample,
        batch,
        123,
    )
    .unwrap();
    bat_eng.reset_tensor_broadcast(init_ctx, Some(123)).unwrap();
    for (tag, latents_only) in [("decoded     ", false), ("latents-only", true)] {
        let (ms, rep, refusal) = time_batched_steps(&mut bat_eng, &actions, latents_only, dev, iters);
        println!(
            "{dt_name} 256x256 latent {tag} | seq {batch}xB=1: {seq_ms:6.2} ms | bat B={batch}: {ms:6.2} ms ({:7.0} br/s, rep {rep}/{iters}) | {:5.2}x{}",
            (batch as f64) * 1000.0 / ms,
            seq_ms / ms,
            fmt_refusal(refusal)
        );
    }
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    let (batch, iters) = (16usize, 15usize);
    println!("=== BatchedRolloutEngine (B={batch}) vs {batch}x sequential RolloutEngine (B=1) ===");
    env.print_adapter();
    println!("{:-<118}", "");
    for (dt_name, dtype) in env.dtypes() {
        for steps in [1usize, 3] {
            bench_pixel_pair(
                &format!("{dt_name} 64x64 {steps}-step Euler"),
                dtype,
                steps,
                batch,
                env.dev,
                iters,
            );
        }
    }
    println!("{:-<118}", "");
    for (dt_name, dtype) in env.dtypes() {
        bench_latent_256(dt_name, dtype, batch, env.dev, iters);
    }
}
