//! GPU MPC planner latency benchmark (`BeamSearch`, `CEM`, `MPPI`) over `folo-world-n`:
//!
//! 1. Pixel-space 64×64 (`folo-world-n`, `context_len = 4`, `predict_reward_done = true`, 1-step Euler)
//! 2. Latent-space 256×256 (`LatentFlowWorldModel` = `folo-world-n` + `WorldVae d8c8`, `32×32×8`
//!    latent, `context_len = 4`, `predict_reward_done = true`, 1-step Euler — skipping 256×256 VAE
//!    pixel decoding during planning lookahead via `step_batch_latents`).
//!
//! Reports real-time decision latency (`ms/decision`), planning control frequency (`Hz`), evaluated
//! branches, imagined rollout steps, and `ForwardPlans::run_many` GPU command-list replays.

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_world::{
    BatchedRolloutEngine, FlowWorldModel, LatentFlowWorldModel, OdeSolver, PlannerConfig, SampleConfig,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().unwrap();
    }
}

fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

fn bench_planner_suite<W: WorldModel>(
    suite_label: &str,
    mut make_model: impl FnMut() -> W,
    init_ctx: &Tensor,
    action_space: &ActionSpace,
    dev: Device,
    decisions: usize,
) {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let configs = [
        ("BeamSearch (H=4, W=4, A=4 -> B=16)", PlannerConfig::beam_search(4, 4).with_seed(42), 16usize),
        ("CEM (H=4, N=16, E=4, it=2)", PlannerConfig::cem(4, 16, 4, 2).with_seed(42), 16usize),
        ("MPPI (H=4, N=16, it=1)", PlannerConfig::mppi(4, 16, 1.0).with_seed(42), 16usize),
    ];

    println!("\n--- {suite_label} ---");
    for (label, cfg, batch_size) in configs {
        let model = make_model();
        let mut engine = BatchedRolloutEngine::new(model, sample_cfg, batch_size, 42).unwrap();
        engine.reset_tensor_broadcast(init_ctx.clone(), Some(42)).unwrap();
        let root_state = engine.state().branch_state(0).unwrap();
        let mut planner = WorldPlanner::from_engine(engine, action_space.clone(), cfg).unwrap();

        // Warmup (compile & cache ForwardPlans).
        for _ in 0..2 {
            let _ = planner.plan_from_state(&root_state).unwrap();
        }
        sync(dev);

        let replays_before = planner.engine().plan_replays();
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..decisions {
            last = Some(planner.plan_from_state(&root_state).unwrap());
        }
        sync(dev);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_decision = elapsed_ms / (decisions as f64);
        let hz = 1000.0 / ms_per_decision;
        let replays = planner.engine().plan_replays() - replays_before;
        let res = last.unwrap();

        println!(
            "{label:<36} | {ms_per_decision:7.2} ms/dec ({hz:6.1} Hz) | br={:<3} steps={:<3} | replays={replays}{}",
            res.branches_evaluated,
            res.imagined_steps,
            planner.engine().plan_refusal().map_or_else(String::new, |r| format!(" | refusal={r}"))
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
    let decisions = 10usize;
    let action_space = discrete_space(4);

    println!("=== WorldPlanner GPU MPC Benchmark (folo-world-n, 1-step Euler, {decisions} decisions) ===");
    println!("Adapter: {} ({}, shader_f16={})", sum.name, sum.backend, ctx.caps().shader_f16);
    println!("{:-<108}", "");

    // 1. Pixel-space 64x64 (F32 & F16).
    let pixel_cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 4 })
            .with_reward_done(true);
    let pixel_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        bench_planner_suite(
            &format!("{dtype_name} Pixel 64x64 (folo-world-n)"),
            || {
                let mut m = FlowWorldModel::new(pixel_cfg.clone(), &mut Rng::seed(42)).unwrap();
                if dtype != DType::F32 {
                    m.to_dtype(dtype).unwrap();
                }
                m.to_device(dev).unwrap();
                m.eval();
                m
            },
            &pixel_ctx,
            &action_space,
            dev,
            decisions,
        );
    }

    // 2. Latent-space 256x256 (32x32x8 latent via WorldVae d8c8, skipping VAE decode during planning).
    let vcfg = WorldVaeConfig::new(8, 8).with_base_channels(32).with_groups(8);
    let latent_cfg = WorldModelConfig::new(
        WorldScale::Nano,
        [256, 256],
        4,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent_channels(8)
    .with_reward_done(true);
    let latent_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    for (dtype_name, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            continue;
        }
        bench_planner_suite(
            &format!("{dtype_name} Latent 256x256 -> 32x32x8 (folo-world-n + WorldVae d8c8, latents-only)"),
            || {
                let mut m = LatentFlowWorldModel::new(
                    FlowWorldModel::new(latent_cfg.clone(), &mut Rng::seed(42)).unwrap(),
                    WorldVae::new(vcfg.clone(), &mut Rng::seed(11)).unwrap(),
                )
                .unwrap();
                if dtype != DType::F32 {
                    m.to_dtype(dtype).unwrap();
                }
                m.to_device(dev).unwrap();
                m.eval();
                m
            },
            &latent_ctx,
            &action_space,
            dev,
            decisions,
        );
    }
}
