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
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldModel, FlowWorldModel, OdeSolver, SampleConfig, WorldModel,
};

// FOLO_BENCH_CONDITIONING=1 measures complete recurrent steps with distinct
// action histories. Run the same harness on each revision to compare hashes.
fn bench_conditioning(name: &str, model: impl WorldModel, dtype: DType, dev: Device) {
    use common::{median_f64, perturb_named, prep_eval, sync, to_cpu_f32, trace_ops};
    const ROUNDS: usize = 7;
    const STEPS: usize = 8;
    perturb_named(
        &model,
        &["out_conv.", "film.proj.", "final_proj.", "adaln.proj.", "fuse_out."],
        0.01,
        &mut Rng::seed(19),
    );
    let context = Tensor::randn([1, 12, 64, 64], 0., 0.3, &mut Rng::seed(17));
    let batch = 4;
    let mut engine =
        BatchedRolloutEngine::new(prep_eval(model, dtype, dev), SampleConfig::default(), batch, 32).unwrap();
    engine.reset_tensor_broadcast(context, None).unwrap();
    let initial = engine.fork_state();
    let actions = discrete_actions(batch + STEPS, 9);
    for cfg in [
        SampleConfig::new(OdeSolver::Euler, 4),
        SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.8).with_context_noise_level(0.12),
    ] {
        engine.set_sample_config(cfg).unwrap();
        engine.restore_state(initial.clone()).unwrap();
        let (_, ops) = trace_ops(dev, || engine.step_batch(&actions[..batch]).unwrap());
        engine.restore_state(initial.clone()).unwrap();
        let mut hash = 0xcbf29ce484222325u64;
        for a in actions.windows(batch).take(STEPS) {
            let out = engine.step_batch(a).unwrap();
            for t in [
                &out.raw_latents,
                out.frames.as_ref().unwrap(),
                out.reward_tensor.as_ref().unwrap(),
                out.done_logits.as_ref().unwrap(),
                engine.state().memory.as_ref().unwrap(),
            ] {
                for x in to_cpu_f32(t) {
                    assert!(x.is_finite());
                    hash = (hash ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3);
                }
            }
        }
        let before = engine.plan_replays();
        let mut ms = [0.; ROUNDS];
        for elapsed in &mut ms {
            engine.restore_state(initial.clone()).unwrap();
            sync(dev);
            let start = std::time::Instant::now();
            for a in actions.windows(batch).take(STEPS) {
                engine.step_batch(a).unwrap();
            }
            sync(dev);
            *elapsed = start.elapsed().as_secs_f64() * 1000. / STEPS as f64;
        }
        let replays = engine.plan_replays() - before;
        assert_eq!(replays, (ROUNDS * STEPS) as u64, "{:?}", engine.plan_refusal());
        println!(
            "{name} {dtype:?} B={batch} {:?} x{} CFG={} {:.3} ms/step ops={ops} hash={hash:016x} replays={replays}",
            cfg.solver,
            cfg.num_steps,
            cfg.cfg_scale,
            median_f64(&mut ms),
        );
    }
}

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
    if common::env_flag("FOLO_BENCH_CONDITIONING") {
        env.print_adapter();
        for (_, dtype) in env.dtypes() {
            let cfg = common::nano_pixel_cfg(9, true, 24);
            let unet = FlowWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
            bench_conditioning("UNet", unet, dtype, env.dev);
            let cfg = common::dit_cfg(DiTScale::Nano, [64, 64], 4, None, true).with_memory_channels(24);
            let dit = DiTWorldModel::new(cfg, &mut Rng::seed(43)).unwrap();
            bench_conditioning("DiT", dit, dtype, env.dev);
        }
        return;
    }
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
