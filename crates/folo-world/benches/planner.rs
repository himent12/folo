//! GPU MPC planner latency benchmark (`BeamSearch`, `CEM`, `MPPI`, `Exhaustive`) over `folo-world-n`.
//!
//! `actions` hashes the action sequences of all timed decisions, and `fp` their returns, survival
//! probabilities and the final rollout state, to compare two builds. `warmup` is the time of the first two
//! decisions, which record most GPU plans, and `max` that of the slowest decision after them.
//! `FOLO_BENCH_CPU=1` runs a latent model on the CPU and needs no GPU. `FOLO_BENCH_WIDTHS=1` instead times
//! one latent step per batch width and compares its lanes with the same lanes of the widest batch.

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use common::{
    GpuBenchEnv, build_latent_flow, build_pixel_flow, discrete_actions, dit_cfg, env_flag, fmt_refusal,
    median_f64, nano_pixel_cfg, perturb_named, prep_eval, time_ms, to_cpu_f32,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace};
use folo_world::vae::VaeUpsample;
use folo_world::{
    BatchedRolloutEngine, DiTScale, DiTWorldModel, FlowWorldModel, OdeSolver, PlanResult, PlannerConfig,
    PlannerKind, SampleConfig, WorldActionConfig, WorldModel, WorldPlanner,
};

fn hash_bits(hash: &mut u64, bits: impl IntoIterator<Item = u32>) {
    for b in bits {
        *hash = (*hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
}

fn hash_actions(hash: &mut u64, plan: &PlanResult) {
    for action in &plan.action_sequence {
        match action {
            Action::Discrete(a) => hash_bits(hash, [*a]),
            Action::Continuous(values) => hash_bits(hash, values.iter().map(|v| v.to_bits())),
        }
    }
}

fn bench_planner_suite<W: WorldModel>(
    suite_label: &str,
    mut make_model: impl FnMut() -> W,
    init_ctx: &Tensor,
    action_space: &ActionSpace,
    decisions: usize,
) {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let configs = [
        ("BeamSearch (H=4, W=4, A=4 -> B=16)", PlannerConfig::beam_search(4, 4).with_seed(42), 16usize),
        ("CEM (H=4, N=16, E=4, it=2)", PlannerConfig::cem(4, 16, 4, 2).with_seed(42), 16usize),
        ("MPPI (H=4, N=16, it=1)", PlannerConfig::mppi(4, 16, 1.0).with_seed(42), 16usize),
        (
            "CEM cold (H=4, N=16, E=4, it=2)",
            PlannerConfig::cem(4, 16, 4, 2).with_seed(42).with_warm_start(false),
            16usize,
        ),
        ("BeamSearch (H=6, W=8, A=4 -> B=32)", PlannerConfig::beam_search(6, 8).with_seed(42), 32usize),
        ("CEM (H=6, N=32, E=8, it=3)", PlannerConfig::cem(6, 32, 8, 3).with_seed(42), 32usize),
        ("Exhaustive (H=4, A=4 -> 256, B=16)", PlannerConfig::exhaustive(4).with_seed(42), 16usize),
        // The batch size `WorldPlanner::new` picks for this search.
        ("Exhaustive (H=4, A=4 -> 256, B=64)", PlannerConfig::exhaustive(4).with_seed(42), 64usize),
    ];
    let configs = configs.into_iter().filter(|(_, cfg, _)| {
        matches!(action_space, ActionSpace::Discrete { .. }) || cfg.kind != PlannerKind::Exhaustive
    });

    println!("\n--- {suite_label} ---");
    for (label, cfg, batch_size) in configs {
        let mut engine = BatchedRolloutEngine::new(make_model(), sample_cfg, batch_size, 42).unwrap();
        engine.reset_tensor_broadcast(init_ctx.clone(), Some(42)).unwrap();
        let root_state = engine.state().branch_state(0).unwrap();
        let mut planner = WorldPlanner::from_engine(engine, action_space.clone(), cfg).unwrap();
        // `None` for models on the CPU, whose counters stay at zero.
        let gpu = folo_gpu::context_for(root_state.context.device());
        let work_stats = || gpu.as_ref().map(|gpu| gpu.work_stats()).unwrap_or_default();
        if let Some(gpu) = &gpu {
            gpu.reset_peak_memory();
        }
        let start = Instant::now();
        for _ in 0..2 {
            let _ = planner.plan_from_state(&root_state).unwrap();
        }
        let warmup = start.elapsed().as_secs_f64() * 1000.0;
        // Both heads are enabled. Each decision waits for its scores, including
        // the final one. Keep the warmup fence out of the work counters.
        if let Some(gpu) = &gpu {
            gpu.sync().unwrap();
        }
        let before = work_stats();
        let rep0 = planner.engine().plan_replays();
        let (mut last, mut actions, mut hash) = (None, 0xcbf29ce484222325u64, 0xcbf29ce484222325u64);
        let mut times = Vec::with_capacity(decisions);
        for _ in 0..decisions {
            let start = Instant::now();
            let plan = planner.plan_from_state(&root_state).unwrap();
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            hash_actions(&mut actions, &plan);
            hash_bits(&mut hash, [plan.expected_return.to_bits(), plan.survival_prob.to_bits()]);
            last = Some(plan);
        }
        let ms = median_f64(&mut times);
        let max = times.iter().copied().fold(0.0, f64::max);
        let after = work_stats();
        let waits = (after.spin_waits - before.spin_waits) + (after.blocked_waits - before.blocked_waits);
        let res = last.unwrap();
        let state = planner.engine().state();
        assert_eq!(state.batch_size, batch_size);
        hash_bits(&mut hash, to_cpu_f32(&state.context).into_iter().map(f32::to_bits));
        let (plans, plan_bytes) = gpu.as_ref().map_or((0, 0), |gpu| gpu.plan_stats());
        let peak_bytes = gpu.as_ref().map_or(0, |gpu| gpu.pool_stats().peak_live_bytes);
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        println!(
            "{label:<36} | {ms:7.2} ms/dec ({:6.1} Hz) | max={max:.1} ms | warmup={warmup:.0} ms | br={:<3} steps={:<4} ret={:.9} | waits={waits} submits={} replays={} plans={plans} ({:.0} MiB) peak={:.0} MiB | actions={actions:016x} fp={hash:016x}{}",
            1000.0 / ms,
            res.branches_evaluated,
            res.imagined_steps,
            res.expected_return,
            after.submissions - before.submissions,
            planner.engine().plan_replays() - rep0,
            mib(plan_bytes),
            mib(peak_bytes),
            fmt_refusal(planner.engine().plan_refusal())
        );
    }
}

/// One latent step per batch width. All widths start from one root and share the noise, so lane `i` should
/// not depend on how many lanes run beside it.
fn bench_widths<W: WorldModel>(
    label: &str,
    mut make_model: impl FnMut() -> W,
    init_ctx: &Tensor,
    dev: Device,
) {
    const WIDEST: usize = 64;
    println!("\n--- {label} ---");
    let mut widest: Vec<Vec<f32>> = Vec::new();
    for width in [WIDEST, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1] {
        let sample = SampleConfig::new(OdeSolver::Euler, 1);
        let mut engine = BatchedRolloutEngine::new(make_model(), sample, width, 42).unwrap();
        engine.reset_tensor_broadcast(init_ctx.clone(), Some(42)).unwrap();
        let actions = discrete_actions(width, 4);
        let (mut worst, mut lane0, mut uneven) = (0f32, 0xcbf29ce484222325u64, 0usize);
        // The first two steps run eagerly, the third replays.
        for step in 0..4 {
            let out = engine.step_batch_latents(&actions).unwrap();
            let lanes = [Some(out.raw_latents), out.reward_tensor, out.done_logits];
            for (kind, t) in lanes.iter().flatten().enumerate() {
                let vals = to_cpu_f32(t);
                let lane = vals.len() / width;
                hash_bits(&mut lane0, vals[..lane].iter().map(|x| x.to_bits()));
                // Lanes `i` and `i + 4` take the same actions.
                uneven += (4 * lane..vals.len())
                    .filter(|&i| vals[i].to_bits() != vals[i - 4 * lane].to_bits())
                    .count();
                if width == WIDEST {
                    widest.push(vals);
                    continue;
                }
                let diffs = vals.iter().zip(&widest[step * lanes.len() + kind]).map(|(a, b)| (a - b).abs());
                worst = diffs.fold(worst, f32::max);
            }
        }
        let mut rounds: Vec<f64> = (0..5)
            .map(|_| time_ms(dev, 0, 6, |_| drop(engine.step_batch_latents(&actions).unwrap())))
            .collect();
        let ms = median_f64(&mut rounds);
        println!(
            "B={width:<3} | {ms:7.3} ms/step ({:6.3} ms/lane) | lane 0 {lane0:016x}, max diff to B={WIDEST} {worst:.2e}, {uneven} uneven{}",
            ms / width as f64,
            fmt_refusal(engine.plan_refusal())
        );
    }
}

fn main() {
    let latent_ctx = Tensor::randn([1, 32, 32, 32], 0.0, 0.5, &mut Rng::seed(7));
    let action_space = ActionSpace::Discrete { names: (0..4).map(|i| format!("a{i}")).collect() };
    if env_flag("FOLO_BENCH_CPU") {
        let make = || build_latent_flow(4, true, VaeUpsample::Nearest, DType::F32, Device::Cpu);
        bench_planner_suite("F32 Latent 32x32x8 on the CPU", make, &latent_ctx, &action_space, 3);
        return;
    }
    let Some(env) = GpuBenchEnv::init() else { return };
    let pixel_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    if env_flag("FOLO_BENCH_WIDTHS") {
        env.print_adapter();
        let noisy = |m: &dyn folo_nn::Module| {
            perturb_named(m, &["out_conv.", "film.proj.", "adaln.proj.", "final_"], 0.01, &mut Rng::seed(19))
        };
        for (name, dtype) in env.dtypes() {
            let make = || {
                let m = build_pixel_flow(4, true, 0, DType::F32, Device::Cpu);
                noisy(&m);
                prep_eval(m, dtype, env.dev)
            };
            bench_widths(&format!("{name} UNet 64x64"), make, &pixel_ctx, env.dev);
            let make = || {
                let m = build_latent_flow(4, true, VaeUpsample::Nearest, DType::F32, Device::Cpu);
                noisy(&m);
                prep_eval(m, dtype, env.dev)
            };
            bench_widths(&format!("{name} UNet latent 32x32x8"), make, &latent_ctx, env.dev);
            let make = || {
                let cfg = dit_cfg(DiTScale::Nano, [64, 64], 4, None, true);
                let m = DiTWorldModel::new(cfg, &mut Rng::seed(42)).unwrap();
                noisy(&m);
                prep_eval(m, dtype, env.dev)
            };
            bench_widths(&format!("{name} DiT 64x64 p4"), make, &pixel_ctx, env.dev);
        }
        return;
    }
    let decisions = 10;
    println!("=== WorldPlanner GPU MPC Benchmark (folo-world-n, 1-step Euler, {decisions} decisions) ===");
    env.print_adapter();
    println!("{:-<108}", "");

    for (dt_name, dtype) in env.dtypes() {
        bench_planner_suite(
            &format!("{dt_name} Pixel 64x64 (folo-world-n)"),
            || build_pixel_flow(4, true, 0, dtype, env.dev),
            &pixel_ctx,
            &action_space,
            decisions,
        );
    }
    let continuous = ActionSpace::Continuous {
        dim: 2,
        names: vec!["x".into(), "y".into()],
        low: vec![-1.0; 2],
        high: vec![1.0; 2],
    };
    for (dt_name, dtype) in env.dtypes() {
        let make = || {
            let mut cfg = nano_pixel_cfg(4, true, 0);
            cfg.action = WorldActionConfig::Continuous { dim: 2 };
            prep_eval(FlowWorldModel::new(cfg, &mut Rng::seed(42)).unwrap(), dtype, env.dev)
        };
        let label = format!("{dt_name} Pixel 64x64, 2 continuous actions");
        bench_planner_suite(&label, make, &pixel_ctx, &continuous, decisions);
    }
    for (dt_name, dtype) in env.dtypes() {
        bench_planner_suite(
            &format!("{dt_name} Latent 256x256 -> 32x32x8 (folo-world-n + WorldVae d8c8, latents-only)"),
            || build_latent_flow(4, true, VaeUpsample::Nearest, dtype, env.dev),
            &latent_ctx,
            &action_space,
            decisions,
        );
    }
}
