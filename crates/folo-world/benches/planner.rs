//! GPU MPC planner latency benchmark (`BeamSearch`, `CEM`, `MPPI`) over `folo-world-n`.

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use common::{GpuBenchEnv, build_latent_flow, build_pixel_flow, fmt_refusal};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::world::ActionSpace;
use folo_world::vae::VaeUpsample;
use folo_world::{BatchedRolloutEngine, OdeSolver, PlannerConfig, SampleConfig, WorldModel, WorldPlanner};

fn bench_planner_suite<W: WorldModel>(
    suite_label: &str,
    mut make_model: impl FnMut() -> W,
    init_ctx: &Tensor,
    action_space: &ActionSpace,
    dev: Device,
    decisions: usize,
) {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let gpu = folo_gpu::context_for(dev).unwrap();
    let configs = [
        ("BeamSearch (H=4, W=4, A=4 -> B=16)", PlannerConfig::beam_search(4, 4).with_seed(42), 16usize),
        ("CEM (H=4, N=16, E=4, it=2)", PlannerConfig::cem(4, 16, 4, 2).with_seed(42), 16usize),
        ("MPPI (H=4, N=16, it=1)", PlannerConfig::mppi(4, 16, 1.0).with_seed(42), 16usize),
        ("Exhaustive (H=4, A=4 -> 256, B=16)", PlannerConfig::exhaustive(4).with_seed(42), 16usize),
        // The batch size `WorldPlanner::new` picks for this search.
        ("Exhaustive (H=4, A=4 -> 256, B=64)", PlannerConfig::exhaustive(4).with_seed(42), 64usize),
    ];

    println!("\n--- {suite_label} ---");
    for (label, cfg, batch_size) in configs {
        let mut engine = BatchedRolloutEngine::new(make_model(), sample_cfg, batch_size, 42).unwrap();
        engine.reset_tensor_broadcast(init_ctx.clone(), Some(42)).unwrap();
        let root_state = engine.state().branch_state(0).unwrap();
        let mut planner = WorldPlanner::from_engine(engine, action_space.clone(), cfg).unwrap();
        for _ in 0..2 {
            let _ = planner.plan_from_state(&root_state).unwrap();
        }
        // Both heads are enabled. Each decision waits for its scores, including
        // the final one. Keep the warmup fence out of the work counters.
        gpu.sync().unwrap();
        let before = gpu.work_stats();
        let rep0 = planner.engine().plan_replays();
        let mut last = None;
        let start = Instant::now();
        for _ in 0..decisions {
            last = Some(planner.plan_from_state(&root_state).unwrap());
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / decisions as f64;
        let after = gpu.work_stats();
        let waits = (after.spin_waits - before.spin_waits) + (after.blocked_waits - before.blocked_waits);
        let res = last.unwrap();
        println!(
            "{label:<36} | {ms:7.2} ms/dec ({:6.1} Hz) | br={:<3} steps={:<4} ret={:.9} | waits={waits} submits={} replays={}{}",
            1000.0 / ms,
            res.branches_evaluated,
            res.imagined_steps,
            res.expected_return,
            after.submissions - before.submissions,
            planner.engine().plan_replays() - rep0,
            fmt_refusal(planner.engine().plan_refusal())
        );
    }
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    let decisions = 10usize;
    let action_space = ActionSpace::Discrete { names: (0..4).map(|i| format!("a{i}")).collect() };
    println!("=== WorldPlanner GPU MPC Benchmark (folo-world-n, 1-step Euler, {decisions} decisions) ===");
    env.print_adapter();
    println!("{:-<108}", "");

    let pixel_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    for (dt_name, dtype) in env.dtypes() {
        bench_planner_suite(
            &format!("{dt_name} Pixel 64x64 (folo-world-n)"),
            || build_pixel_flow(4, true, 0, dtype, env.dev),
            &pixel_ctx,
            &action_space,
            env.dev,
            decisions,
        );
    }
    let latent_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    for (dt_name, dtype) in env.dtypes() {
        bench_planner_suite(
            &format!("{dt_name} Latent 256x256 -> 32x32x8 (folo-world-n + WorldVae d8c8, latents-only)"),
            || build_latent_flow(4, true, VaeUpsample::Nearest, dtype, env.dev),
            &latent_ctx,
            &action_space,
            env.dev,
            decisions,
        );
    }
}
