//! Native integration tests for `folo-wasm`'s MPC planner API (`WorldRuntime::plan`,
//! `WorldRuntime::plan_and_step`, `WorldRuntime::reset_planner`) across CPU & WebGPU, pixel-space &
//! VAE latent-space models, discrete & continuous action spaces, and all four strategies
//! (`Exhaustive`, `Beam`, `Cem`, `Mppi`).

use std::sync::OnceLock;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_wasm::{
    Backend, BackendChoice, WorldActionValue, WorldLoadOptions, WorldPlanOptions, WorldPlanStrategy,
    WorldPrecisionChoice, WorldRuntime, WorldStepOptions,
};
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, PlannerConfig, PlannerKind, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta,
    WorldWeightsMeta, load_world_vae_from_bytes, load_world_weights_from_bytes, write_world_vae_to_bytes,
    write_world_weights_to_bytes,
};

fn build_world_bytes(
    cfg: WorldModelConfig,
    solver: OdeSolver,
    steps: usize,
    space: Option<ActionSpace>,
    seed: u64,
) -> Vec<u8> {
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    let mut rng = Rng::seed(seed.wrapping_add(101));
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.")
                || name.contains("film.proj.")
                || name.contains("reward_done_head.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }
    let meta = WorldWeightsMeta::new(cfg, solver, steps, space).unwrap();
    write_world_weights_to_bytes(&model, &meta, None).unwrap()
}

fn discrete_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let env = create_env(
                "breakout",
                EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
            )
            .unwrap();
            let space = env.action_space();
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: space.size() },
            )
            .with_reward_done(true);
            build_world_bytes(cfg, OdeSolver::Euler, 1, Some(space), 17)
        })
        .clone()
}

fn continuous_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let env = create_env(
                "drive",
                EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() },
            )
            .unwrap();
            let space = env.action_space();
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Continuous { dim: space.size() },
            )
            .with_reward_done(true);
            build_world_bytes(cfg, OdeSolver::Euler, 1, Some(space), 29)
        })
        .clone()
}

fn latent_pair_bytes() -> (Vec<u8>, Vec<u8>) {
    static PAIR: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
    PAIR.get_or_init(|| {
        let env = create_env(
            "breakout",
            EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
        )
        .unwrap();
        let space = env.action_space();
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8);
        let vae = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(41)).unwrap();
        let vae_bytes = write_world_vae_to_bytes(&vae, &WorldVaeMeta::new(vae_cfg).unwrap(), None).unwrap();
        let model_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: space.size() },
        )
        .with_latent_channels(4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let model_bytes = build_world_bytes(model_cfg, OdeSolver::Euler, 1, Some(space), 43);
        (model_bytes, vae_bytes)
    })
    .clone()
}

fn has_gpu() -> bool {
    match folo_gpu::GpuContext::shared() {
        Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok() => {
            true
        }
        Ok(ctx) => {
            eprintln!("note: skipping GPU planner test on software adapter {}", ctx.summary().name);
            false
        }
        Err(e) => {
            eprintln!("note: skipping GPU planner test, no adapter: {e}");
            false
        }
    }
}

#[test]
fn cpu_discrete_and_continuous_plan_and_step_match_native_world_planner() {
    let bytes = discrete_bytes();
    let rt = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::Auto,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(9),
        },
    ))
    .unwrap();
    rt.reset_env("breakout", 42).unwrap();

    // Build native reference RolloutEngine + WorldPlanner from the exact same breakout initial frame.
    let (native_m1, meta) = load_world_weights_from_bytes(bytes.clone()).unwrap();
    let (native_m2, _) = load_world_weights_from_bytes(bytes).unwrap();
    let space = meta.action_space.unwrap();
    let mut env = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap();
    let init = env.reset(42);
    let mut native_engine =
        RolloutEngine::new(native_m1, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    native_engine.reset_frames(std::slice::from_ref(&init.frame), Some(42)).unwrap();

    for (strategy, kind, horizon, branches, beam_width, iterations, elites) in [
        (WorldPlanStrategy::Exhaustive, PlannerKind::Exhaustive, 2, 16, 8, 1, 1),
        (WorldPlanStrategy::Beam, PlannerKind::BeamSearch, 2, 8, 2, 1, 1),
        (WorldPlanStrategy::Cem, PlannerKind::Cem, 2, 6, 8, 2, 2),
        (WorldPlanStrategy::Mppi, PlannerKind::Mppi, 2, 6, 8, 2, 2),
    ] {
        let mut p_cfg = PlannerConfig {
            kind,
            horizon,
            discount: 0.95,
            warm_start: false,
            seed: 77,
            max_branches: if kind == PlannerKind::Exhaustive { branches } else { 1024 },
            beam_width,
            num_samples: branches,
            num_elites: elites,
            iterations,
            ..PlannerConfig::default()
        };
        if kind == PlannerKind::Mppi {
            p_cfg.temperature = 0.8;
        }
        let mut native_planner = WorldPlanner::new(
            native_m2.clone_for_test_via_bytes(&discrete_bytes()),
            SampleConfig::new(OdeSolver::Euler, 1),
            space.clone(),
            p_cfg,
        )
        .unwrap();
        let ref_res = native_planner.plan_from_state(native_engine.state()).unwrap();

        let wasm_res = pollster::block_on(rt.plan(WorldPlanOptions {
            strategy: Some(strategy),
            horizon: Some(horizon),
            branches: Some(branches),
            beam_width: Some(beam_width),
            iterations: Some(iterations),
            elites: Some(elites),
            temperature: (strategy == WorldPlanStrategy::Mppi).then_some(0.8),
            discount: Some(0.95),
            warm_start: Some(false),
            seed: Some(77),
            ..Default::default()
        }))
        .unwrap();

        assert_eq!(wasm_res.strategy, strategy);
        assert_eq!(wasm_res.best_action(), ref_res.best_action);
        assert_eq!(
            wasm_res.action_index,
            match ref_res.best_action {
                folo_data::world::Action::Discrete(i) => Some(i),
                _ => None,
            }
        );
        assert!(wasm_res.action_name.is_some());
        assert_eq!(wasm_res.action_sequence.len(), horizon);
        assert_eq!(wasm_res.branches_evaluated, ref_res.branches_evaluated);
        assert_eq!(wasm_res.imagined_steps, ref_res.imagined_steps);
        assert!((wasm_res.expected_return - ref_res.expected_return).abs() <= 1e-6);
        assert!(wasm_res.planning_ms >= 0.0);

        // Verify JSON camelCase contract.
        let j = serde_json::to_value(&wasm_res).unwrap();
        assert_eq!(j["strategy"], strategy.as_str());
        assert!(j["action"].is_u64());
        assert!(j["actionIndex"].is_u64());
        assert!(j["actionName"].is_string());
        assert_eq!(j["actionSequence"].as_array().unwrap().len(), horizon);
        assert!(j["expectedReturn"].is_f64());
        assert!(j["survivalProb"].is_f64());
        assert!(j["branchesEvaluated"].is_u64());
        assert!(j["imaginedSteps"].is_u64());
        assert!(j["planningMs"].is_f64());
    }

    // End-to-end `plan_and_step` advances both the model and shadow env cleanly.
    let ps = pollster::block_on(rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            seed: Some(11),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!(ps.step.step, 1);
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
    assert!(ps.step.real_rgba.is_some());
    assert!(ps.step.real_reward.is_some());

    // Continuous action space (`drive`) with default strategy (CEM) and MPPI.
    let cont_rt = pollster::block_on(WorldRuntime::load(
        continuous_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    ))
    .unwrap();
    cont_rt.reset_env("drive", 5).unwrap();
    let cont_res = pollster::block_on(cont_rt.plan(WorldPlanOptions {
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(2),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(cont_res.strategy, WorldPlanStrategy::Cem);
    assert_eq!(cont_res.action_index, None);
    assert_eq!(cont_res.action_name, None);
    match &cont_res.action {
        WorldActionValue::Continuous(v) => assert_eq!(v.len(), 2),
        other => panic!("expected continuous action, got {other:?}"),
    }
    let cont_ps = pollster::block_on(cont_rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Mppi),
            horizon: Some(2),
            branches: Some(4),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!(cont_ps.step.step, 1);
    cont_rt.reset_planner();
}

#[test]
fn cpu_latent_vae_with_memory_plans_and_steps() {
    let (model_bytes, vae_bytes) = latent_pair_bytes();
    let rt = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("breakout", 12).unwrap();

    // Native latent WorldPlanner reference.
    let (flow1, meta) = load_world_weights_from_bytes(model_bytes.clone()).unwrap();
    let (vae1, _) = load_world_vae_from_bytes(vae_bytes.clone()).unwrap();
    let (flow2, _) = load_world_weights_from_bytes(model_bytes).unwrap();
    let (vae2, _) = load_world_vae_from_bytes(vae_bytes).unwrap();
    let space = meta.action_space.unwrap();
    let latent1 = LatentFlowWorldModel::new(flow1, vae1).unwrap();
    let latent2 = LatentFlowWorldModel::new(flow2, vae2).unwrap();
    let mut env = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap();
    let init = env.reset(12);
    let mut native_engine = RolloutEngine::new(latent1, SampleConfig::new(OdeSolver::Euler, 1), 12).unwrap();
    native_engine.reset_frames(std::slice::from_ref(&init.frame), Some(12)).unwrap();
    let mut native_planner = WorldPlanner::new(
        latent2,
        SampleConfig::new(OdeSolver::Euler, 1),
        space,
        PlannerConfig::beam_search(2, 2).with_seed(9),
    )
    .unwrap();
    let ref_plan = native_planner.plan_from_state(native_engine.state()).unwrap();

    let ps = pollster::block_on(rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            seed: Some(9),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!(ps.plan.strategy, WorldPlanStrategy::Beam);
    assert_eq!(ps.plan.best_action(), ref_plan.best_action);
    assert_eq!(ps.plan.action_sequence.len(), 2);
    assert!((ps.plan.expected_return - ref_plan.expected_return).abs() <= 1e-6);
    assert_eq!(ps.step.step, 1);
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
}

#[test]
fn gpu_async_world_planner_runs_all_strategies_and_matches_cpu() {
    if !has_gpu() {
        return;
    }
    let bytes = discrete_bytes();
    let gpu_rt = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(3),
        },
    ))
    .unwrap();
    assert_eq!(gpu_rt.backend(), Backend::Webgpu);
    gpu_rt.reset_env("breakout", 42).unwrap();

    let cpu_rt = pollster::block_on(WorldRuntime::load(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(3),
        },
    ))
    .unwrap();
    cpu_rt.reset_env("breakout", 42).unwrap();

    for opts in [
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Exhaustive),
            horizon: Some(2),
            branches: Some(16),
            warm_start: Some(false),
            seed: Some(19),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            warm_start: Some(false),
            seed: Some(19),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            horizon: Some(2),
            branches: Some(6),
            elites: Some(2),
            iterations: Some(2),
            warm_start: Some(false),
            seed: Some(19),
            ..Default::default()
        },
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Mppi),
            horizon: Some(2),
            branches: Some(6),
            iterations: Some(2),
            temperature: Some(0.8),
            warm_start: Some(false),
            seed: Some(19),
            ..Default::default()
        },
    ] {
        let g = pollster::block_on(gpu_rt.plan(opts.clone())).unwrap();
        let c = pollster::block_on(cpu_rt.plan(opts.clone())).unwrap();
        assert_eq!(g.strategy, c.strategy);
        assert_eq!(g.branches_evaluated, c.branches_evaluated);
        assert_eq!(g.imagined_steps, c.imagined_steps);
        assert!(
            (g.expected_return - c.expected_return).abs() <= 1e-2,
            "GPU vs CPU return mismatch for {:?}: gpu={} cpu={}",
            opts.strategy,
            g.expected_return,
            c.expected_return
        );
    }

    let ps = pollster::block_on(gpu_rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!(ps.step.step, 1);
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
}

trait FlowModelTestExt {
    fn clone_for_test_via_bytes(&self, bytes: &[u8]) -> FlowWorldModel;
}

impl FlowModelTestExt for FlowWorldModel {
    fn clone_for_test_via_bytes(&self, bytes: &[u8]) -> FlowWorldModel {
        load_world_weights_from_bytes(bytes.to_vec()).unwrap().0
    }
}
