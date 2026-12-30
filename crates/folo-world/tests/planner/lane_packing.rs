//! Planners run one lane per distinct state for models that accept any batch size.

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace};
use folo_world::{
    BatchedNoiseMode, MemoryKind, OdeSolver, PlanResult, PlannerConfig, Result, SampleConfig, VelocityOutput,
    WorldError, WorldModel, WorldModelConfig, WorldPlanner,
};

use super::common::*;
use super::edge_cases::Immediate;

/// Records the batch size of every call and fails call `fail_at`. Its scores depend on noise, context and action.
struct Recorder {
    cfg: WorldModelConfig,
    packs: bool,
    fail_at: Option<usize>,
    calls: Arc<Mutex<Vec<usize>>>,
}

impl folo_nn::Module for Recorder {}

impl WorldModel for Recorder {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn supports_variable_batch(&self) -> bool {
        self.packs
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        context: &Tensor,
        _: &Tensor,
        _: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        let b = x.dims()[0];
        let call = {
            let mut calls = self.calls.lock().unwrap();
            calls.push(b);
            calls.len()
        };
        if self.fail_at == Some(call) {
            return Err(WorldError::Invalid("model failed".into()));
        }
        let (xs, cs) = (f32s(x), f32s(context));
        let acts: Vec<f32> = match action.dtype() {
            DType::U32 => action.to_vec::<u32>()?.into_iter().map(|a| a as f32 - 1.0).collect(),
            _ => f32s(action),
        };
        let (sx, sc) = (xs.len() / b, cs.len() / b);
        let (mut velocity, mut rewards, mut done) = (xs.clone(), Vec::new(), Vec::new());
        for i in 0..b {
            let state = cs[i * sc..(i + 1) * sc].iter().sum::<f32>() / sc as f32;
            velocity[i * sx..(i + 1) * sx].iter_mut().for_each(|v| *v += 0.3 * acts[i] - 0.5 * state);
            rewards.push((state + 0.2) * acts[i] + 0.1 * xs[i * sx]);
            done.extend([0.0, -3.0 + state]);
        }
        Ok(VelocityOutput {
            velocity: Tensor::from_vec(velocity, x.dims())?,
            reward: Some(Tensor::from_vec(rewards, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done, [b, 2])?),
            memory_out: None,
        })
    }
}

type State = (Vec<u32>, Vec<u32>, usize, u64);

fn engine_state<W: WorldModel>(planner: &WorldPlanner<W>) -> State {
    let s = planner.engine().state();
    (bits(&s.context), bits(&s.action_history), s.batch_size, s.rng_counter)
}

fn root_of<W: WorldModel>(model: W, context: Tensor) -> folo_world::RolloutState {
    let mut engine = rollout_e(model, SampleConfig::new(OdeSolver::Euler, 1), 3);
    engine.reset_tensor(context, Some(3)).unwrap();
    engine.fork_state()
}

#[test]
fn planners_run_each_distinct_state_once_and_return_to_the_full_batch() {
    let run = |cfg: &WorldModelConfig, space: &ActionSpace, plan: &PlannerConfig, batch, packs, fail_at| {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let make = |fail_at| Recorder { cfg: cfg.clone(), packs, fail_at, calls: calls.clone() };
        let root = root_of(make(None), Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut Rng::seed(4)));
        let engine = batched_e(make(fail_at), SampleConfig::new(OdeSolver::Euler, 1), batch, 0);
        let mut planner = WorldPlanner::from_engine(engine, space.clone(), plan.clone()).unwrap();
        let before = engine_state(&planner);
        calls.lock().unwrap().clear();
        let result = planner.plan_from_state(&root);
        let after = engine_state(&planner);
        assert_eq!(after.2, batch);
        if result.is_err() {
            assert_eq!(after, before);
        }
        let lanes = calls.lock().unwrap().clone();
        (result, after, lanes)
    };
    let (discrete, continuous) =
        (tiny_cfg(8, 1, 3).with_reward_done(true), tiny_cont_cfg(8, 1, 1).with_reward_done(true));
    let (three, line) = (discrete_space(3), continuous_space(1));
    let independent = PlannerConfig::beam_search(2, 2).with_noise_mode(BatchedNoiseMode::Independent);
    // Batch sizes of the calls. `None` marks steps whose number of distinct states depends on the samples.
    let cases: [(_, _, _, usize, &[Option<usize>]); 9] = [
        (&discrete, &three, PlannerConfig::beam_search(3, 2), 6, &[Some(3), Some(6), Some(6)]),
        // Chunks of 3 and 2 candidates per beam.
        (&discrete, &three, PlannerConfig::beam_search(2, 2), 2, &[2, 1, 2, 1, 2, 1].map(Some)),
        (
            &discrete,
            &three,
            PlannerConfig::beam_search(2, 2).with_action_repeat(2),
            8,
            &[3, 3, 6, 6].map(Some),
        ),
        (&discrete, &three, PlannerConfig::exhaustive(3), 27, &[3, 9, 27].map(Some)),
        (&discrete, &three, PlannerConfig::exhaustive(2), 4, &[3, 4, 4, 1].map(Some)),
        // MPPI also rolls out a nominal sequence that it has not sampled.
        (&discrete, &three, PlannerConfig::cem(2, 24, 4, 2), 24, &[Some(3), None, None, None]),
        (&discrete, &three, PlannerConfig::mppi(2, 24, 1.0), 24, &[Some(3), None]),
        (&continuous, &line, PlannerConfig::mppi(2, 6, 1.0), 8, &[6, 6, 1, 1].map(Some)),
        (&discrete, &three, independent, 6, &[6, 6].map(Some)),
    ];
    for (cfg, space, plan, batch, want) in cases {
        let label = format!("{:?} batch {batch}", plan.kind);
        let (full, full_state, full_lanes) = run(cfg, space, &plan, batch, false, None);
        let (packed, packed_state, lanes) = run(cfg, space, &plan, batch, true, None);
        assert_eq!(packed.unwrap(), full.unwrap(), "{label}");
        assert_eq!(packed_state, full_state, "{label}");
        assert!(full_lanes.iter().all(|&b| b == batch), "{label}: {full_lanes:?}");
        assert_eq!(lanes.len(), want.len(), "{label}: {lanes:?}");
        for (&got, want) in lanes.iter().zip(want) {
            assert!(want.map_or(got <= 9, |want| got == want), "{label}: {lanes:?}");
        }
        assert!(run(cfg, space, &plan, batch, true, Some(want.len())).0.is_err(), "{label}");
    }
}

#[test]
fn failed_plans_return_to_the_full_batch_when_the_previous_state_is_invalid() {
    let cfg = tiny_cfg(8, 1, 3).with_reward_done(true);
    let make = |fail_at| Recorder { cfg: cfg.clone(), packs: true, fail_at, calls: Arc::default() };
    let root = root_of(make(None), Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut Rng::seed(4)));
    let engine = batched_e(make(Some(1)), SampleConfig::new(OdeSolver::Euler, 1), 6, 0);
    let mut planner =
        WorldPlanner::from_engine(engine, discrete_space(3), PlannerConfig::beam_search(3, 2)).unwrap();
    // A fork shares its tensors with the engine, so `restore_state` would now refuse the engine's own state.
    planner.engine().fork_state().context.to_dtype_(DType::F16).unwrap();
    let before = engine_state(&planner);
    assert!(planner.plan_from_state(&root).is_err());
    assert_eq!(planner.engine().state().batch_size, 6);
    assert_eq!(engine_state(&planner), before);
    assert_eq!(planner.engine().state().context.dtype(), DType::F16);
    // The next plan resets the engine and succeeds.
    planner.plan_from_state(&root).unwrap();
    assert_eq!(planner.engine().state().batch_size, 6);
}

/// `Immediate` scores need every lane, so its plans run the full batch.
fn assert_packing_keeps_plans<W: WorldModel>(
    label: &str,
    make: impl Fn() -> W,
    space: &ActionSpace,
    sample: SampleConfig,
    tolerance: f64,
) {
    let config = make().config().clone();
    let channels = config.latent_channels * config.context_len;
    let root = root_of(make(), Tensor::randn([1, channels, 8, 8], 0.0, 0.5, &mut Rng::seed(4)));
    for (plan, batch) in [
        (PlannerConfig::beam_search(3, 2), None),
        (PlannerConfig::beam_search(2, 2), Some(2)),
        (PlannerConfig::exhaustive(2), None),
        (PlannerConfig::cem(2, 7, 3, 2), None),
        (PlannerConfig::mppi(2, 7, 1.0), Some(5)),
    ] {
        if matches!((space, plan.kind), (ActionSpace::Continuous { .. }, folo_world::PlannerKind::Exhaustive))
        {
            continue;
        }
        let batch = batch.unwrap_or_else(|| plan.recommended_batch_size(space).unwrap());
        let mut planners = [(); 2].map(|()| {
            WorldPlanner::from_engine(batched_e(make(), sample, batch, 0), space.clone(), plan.clone())
                .unwrap()
        });
        let packed: PlanResult = planners[0].plan_from_state(&root).unwrap();
        let full = planners[1].plan_from_state_with_scorer(&root, &mut Immediate).unwrap();
        let label = format!("{label} {:?} batch {batch}", plan.kind);
        let near = |a: f64, b: f64| (a - b).abs() <= tolerance * b.abs().max(1.0);
        assert_eq!(packed.imagined_steps, full.imagined_steps, "{label}");
        assert!(near(packed.expected_return.into(), full.expected_return.into()), "{label}");
        assert!(near(packed.survival_prob.into(), full.survival_prob.into()), "{label}");
        for (a, b) in packed.action_sequence.iter().zip(&full.action_sequence) {
            match (a, b) {
                (Action::Continuous(a), Action::Continuous(b)) => {
                    assert!(a.iter().zip(b).all(|(&a, &b)| near(a.into(), b.into())), "{label}: {a:?} {b:?}")
                }
                _ => assert_eq!(a, b, "{label}"),
            }
        }
        let [a, b] = planners.each_ref().map(|p| p.engine().state());
        assert_eq!((a.batch_size, a.step, a.rng_counter), (batch, b.step, b.rng_counter), "{label}");
        let pairs = [(Some(&a.context), Some(&b.context)), (a.memory.as_ref(), b.memory.as_ref())];
        for (a, b) in pairs.into_iter().filter_map(|(a, b)| a.zip(b)) {
            assert!(f64::from(max_abs_diff(a, b)) <= tolerance, "{label}");
        }
    }
}

fn check_models(dev: Device, dtype: DType, tolerance: f64) {
    let euler = SampleConfig::new(OdeSolver::Euler, 2);
    let space = discrete_space(3);
    let cfg = tiny_cfg(8, 2, 3).with_reward_done(true);
    let flow = |cfg: &WorldModelConfig| {
        let model = flow_raw(cfg.clone(), 42);
        randomize_zero_init_layers(&model, 7, 0.05);
        // Keep rewards far enough apart that rounding cannot change the best sequence.
        perturb_layers(&model, 8, 0.5, &["reward_out"]);
        prep(model, dev, dtype)
    };
    assert_packing_keeps_plans("unet cfg", || flow(&cfg), &space, euler.with_cfg_scale(1.5), tolerance);
    // One recurrent cell is enough for the GPU kernels.
    let kinds = [MemoryKind::ConvGru, MemoryKind::DeltaNet];
    for &kind in &kinds[..if dev.is_gpu() { 1 } else { 2 }] {
        let cfg = cfg.clone().with_memory_channels(8).with_memory_kind(kind);
        assert_packing_keeps_plans(&format!("{kind:?}"), || flow(&cfg), &space, euler, tolerance);
    }
    let cont = tiny_cont_cfg(8, 2, 2).with_reward_done(true);
    assert_packing_keeps_plans("continuous", || flow(&cont), &continuous_space(2), euler, tolerance);
    let dit = || {
        let model = dit_raw(tiny_dit_cfg(8, 2, 3).with_reward_done(true), 42);
        randomize_zero_init_layers(&model, 7, 0.05);
        // Keep rewards far enough apart that rounding cannot change the best sequence.
        perturb_layers(&model, 8, 0.5, &["reward_out"]);
        prep(model, dev, dtype)
    };
    // On the GPU a single lane pairs its guided or opposite evaluations, which wider batches do not.
    for (label, sample) in [
        ("dit", euler),
        ("dit cfg", euler.with_cfg_scale(1.5)),
        ("dit antithetic", euler.with_antithetic_mean(true)),
    ] {
        assert_packing_keeps_plans(label, dit, &space, sample, tolerance);
    }
}

fn prep<M: folo_nn::Module>(model: M, dev: Device, dtype: DType) -> M {
    if dev.is_gpu() {
        return prep_gpu(model, dev, dtype, true);
    }
    model.eval();
    model
}

#[test]
fn packed_plans_match_full_batches_on_cpu() {
    let latent = tiny_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true);
    assert!(make_latent(latent, 1, Device::Cpu).supports_variable_batch());
    check_models(Device::Cpu, DType::F32, 1e-5);
}

#[test]
fn packed_plans_match_full_batches_on_gpu() {
    let Some(dev) = gpu() else { return };
    for &dtype in gpu_dtypes(dev) {
        // GPU kernels may round differently at another batch size.
        check_models(dev, dtype, if dtype == DType::F16 { 2e-2 } else { 3e-5 });
    }
}
