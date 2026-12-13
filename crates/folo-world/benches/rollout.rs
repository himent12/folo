//! GPU interactive rollout benchmark for `folo-world-n` @ 64x64:
//! 1-step Euler, 3-step Euler, and 2-step Midpoint, eager vs `ForwardPlans::run_many` (F32 & F16).

#[path = "common/mod.rs"]
mod common;

use common::{GpuBenchEnv, bench_single_rollout, build_pixel_flow, nano_pixel_cfg};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::Module;
use folo_world::{FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig, WorldModelConfig, WorldScale};

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    println!("=== Scale parameter counts (64x64, context=4, discrete=9, no reward/done) ===");
    for scale in [WorldScale::TinyTest, WorldScale::Nano, WorldScale::Small, WorldScale::Medium] {
        let scfg = WorldModelConfig::new(scale, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
        println!(
            "  {:<18}: {:>10} params",
            scale.as_str(),
            FlowWorldModel::new(scfg, &mut Rng::seed(0)).unwrap().num_parameters()
        );
    }
    let params =
        FlowWorldModel::new(nano_pixel_cfg(9, false, 0), &mut Rng::seed(0)).unwrap().num_parameters();
    println!("=== folo-world-n @ 64x64 (context=4, {params} params) ===");
    env.print_adapter();
    println!("{:-<92}", "");

    let (iters, init_ctx) = (30usize, Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7)));
    let modes = [
        ("1-step Euler", OdeSolver::Euler, 1),
        ("3-step Euler", OdeSolver::Euler, 3),
        ("2-step Midpoint", OdeSolver::Midpoint, 2),
    ];
    for (dt_name, dtype) in env.dtypes() {
        for (sname, solver, steps) in modes {
            for (tag, plans) in [("eager", false), ("ForwardPlans", true)] {
                bench_single_rollout(
                    &format!("{dt_name} {sname} ({tag})"),
                    build_pixel_flow(9, false, 0, dtype, env.dev),
                    init_ctx.clone(),
                    SampleConfig::new(solver, steps),
                    plans,
                    env.dev,
                    iters,
                );
            }
        }
    }

    let mem_params =
        FlowWorldModel::new(nano_pixel_cfg(9, false, 64), &mut Rng::seed(0)).unwrap().num_parameters();
    println!(
        "\n=== folo-world-n + SpatialMemoryCell(64ch) @ 64x64 (context=4, {mem_params} params, +{} params) ===",
        mem_params - params
    );
    println!("{:-<92}", "");
    for (dt_name, dtype) in env.dtypes() {
        for (sname, solver, steps) in
            [("1-step Euler", OdeSolver::Euler, 1), ("3-step Euler", OdeSolver::Euler, 3)]
        {
            bench_single_rollout(
                &format!("{dt_name} {sname} mem=64 (ForwardPlans)"),
                build_pixel_flow(9, false, 64, dtype, env.dev),
                init_ctx.clone(),
                SampleConfig::new(solver, steps),
                true,
                env.dev,
                iters,
            );
        }
    }
}
