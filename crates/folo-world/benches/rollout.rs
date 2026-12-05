//! GPU interactive rollout benchmark for `folo-world-n` @ 64x64:
//! 1-step Euler, 3-step Euler, and 2-step Midpoint, eager vs `ForwardPlans::run_many` (F32 & F16).

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModelConfig, WorldScale,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_mode(
    label: &str,
    dtype: DType,
    solver: OdeSolver,
    steps: usize,
    memory_channels: usize,
    use_plans: bool,
    dev: Device,
    iters: usize,
) {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_memory_channels(memory_channels);
    let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
    if dtype != DType::F32 {
        model.to_dtype(dtype).unwrap();
    }
    model.to_device(dev).unwrap();
    model.eval();

    let mut engine = RolloutEngine::new(model, SampleConfig::new(solver, steps), 123).unwrap();
    engine.set_plans_enabled(use_plans);

    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    engine.reset_tensor(init_ctx, Some(123)).unwrap();

    // Warmup: 4 steps so ForwardPlans records on sighting 2 and replays on sightings 3 & 4.
    let warmup = 4usize;
    for i in 0..warmup {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);

    let replays_before = engine.plan_replays();
    let t0 = Instant::now();
    for i in 0..iters {
        let _ = engine.step(&Action::Discrete((i % 9) as u32)).unwrap();
    }
    sync(dev);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = elapsed_ms / (iters as f64);
    let fps = 1000.0 / ms_per_step;
    let replays = engine.plan_replays() - replays_before;
    let refusal = engine.plan_refusal();

    println!(
        "{label:<44} | {ms_per_step:7.3} ms/step | {fps:7.1} FPS | replays={replays}/{iters}{}",
        refusal.map_or_else(String::new, |r| format!(" | refusal={r}"))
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
    println!("=== Scale parameter counts (64x64, context=4, discrete=9, no reward/done) ===");
    for scale in [WorldScale::TinyTest, WorldScale::Nano, WorldScale::Small, WorldScale::Medium] {
        let scfg = WorldModelConfig::new(scale, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
        let p = FlowWorldModel::new(scfg, &mut Rng::seed(0)).unwrap().num_parameters();
        println!("  {:<18}: {:>10} params", scale.as_str(), p);
    }
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 });
    let params = FlowWorldModel::new(cfg, &mut Rng::seed(0)).unwrap().num_parameters();

    println!("=== folo-world-n @ 64x64 (context=4, {params} params) ===");
    println!("Adapter: {} ({}, shader_f16={})", sum.name, sum.backend, ctx.caps().shader_f16);
    println!("{:-<92}", "");

    let iters = 30usize;
    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        for (solver_name, solver, steps) in [
            ("1-step Euler", OdeSolver::Euler, 1),
            ("3-step Euler", OdeSolver::Euler, 3),
            ("2-step Midpoint", OdeSolver::Midpoint, 2),
        ] {
            bench_mode(
                &format!("{dtype_name} {solver_name} (eager)"),
                dtype,
                solver,
                steps,
                0,
                false,
                dev,
                iters,
            );
            bench_mode(
                &format!("{dtype_name} {solver_name} (ForwardPlans)"),
                dtype,
                solver,
                steps,
                0,
                true,
                dev,
                iters,
            );
        }
    }

    let mem_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_memory_channels(64);
    let mem_params = FlowWorldModel::new(mem_cfg, &mut Rng::seed(0)).unwrap().num_parameters();
    println!(
        "\n=== folo-world-n + SpatialMemoryCell(64ch) @ 64x64 (context=4, {mem_params} params, +{} params) ===",
        mem_params - params
    );
    println!("{:-<92}", "");
    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        for (solver_name, solver, steps) in
            [("1-step Euler", OdeSolver::Euler, 1), ("3-step Euler", OdeSolver::Euler, 3)]
        {
            bench_mode(
                &format!("{dtype_name} {solver_name} mem=64 (ForwardPlans)"),
                dtype,
                solver,
                steps,
                64,
                true,
                dev,
                iters,
            );
        }
    }
}
