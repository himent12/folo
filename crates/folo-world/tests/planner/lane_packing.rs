//! Planners run one lane per distinct state for models that accept any batch size.

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace};
use folo_world::{
    BatchedNoiseMode, MemoryKind, PlanResult, PlannerConfig, SampleConfig, VelocityOutput, WorldError,
    WorldModel, WorldModelConfig, WorldPlanner,
};

use super::common::*;
use super::edge_cases::Immediate;
use super::from_batched;

fn recorder(
    cfg: &WorldModelConfig,
    packs: bool,
    fail_at: Option<usize>,
    calls: Arc<Mutex<Vec<usize>>>,
) -> impl WorldModel {
    FnMemWorldModel::new(cfg.clone(), move |x, context, _, _, action, _| {
        let b = x.dims()[0];
        let call = {
            let mut c = calls.lock().unwrap();
            c.push(b);
            c.len()
        };
        if fail_at == Some(call) {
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
    })
    .with_variable_batch(packs)
}

fn engine_state<W: WorldModel>(planner: &WorldPlanner<W>) -> (Vec<u32>, Vec<u32>, usize, u64) {
    let s = planner.engine().state();
    (bits(&s.context), bits(&s.action_history), s.batch_size, s.rng_counter)
}

fn root_of<W: WorldModel>(model: W, context: Tensor) -> folo_world::RolloutState {
    let mut engine = rollout_e(model, euler(1), 3);
    engine.reset_tensor(context, Some(3)).unwrap();
    engine.fork_state()
}

#[test]
fn planners_run_each_distinct_state_once_and_return_to_the_full_batch() {
    let run = |cfg: &WorldModelConfig, space: &ActionSpace, plan: &PlannerConfig, batch, packs, fail_at| {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let make = |f| recorder(cfg, packs, f, calls.clone());
        let root = root_of(make(None), Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut Rng::seed(4)));
        let mut planner = from_batched(make(fail_at), batch, 0, space, plan.clone());
        let before = engine_state(&planner);
        calls.lock().unwrap().clear();
        let result = planner.plan_from_state(&root);
        let after = engine_state(&planner);
        assert!(after.2 == batch && (result.is_ok() || after == before));
        (result, after, calls.lock().unwrap().clone())
    };
    let (discrete, continuous) =
        (tiny_cfg(8, 1, 3).with_reward_done(true), tiny_cont_cfg(8, 1, 1).with_reward_done(true));
    let (three, line) = (discrete_space(3), continuous_space(1));
    let cases: [(_, _, _, usize, &[Option<usize>]); 6] = [
        (
            &discrete,
            &three,
            PlannerConfig::beam_search(2, 2).with_action_repeat(2),
            8,
            &[3, 3, 6, 6].map(Some),
        ),
        (&discrete, &three, PlannerConfig::exhaustive(2), 4, &[3, 4, 4, 1].map(Some)),
        (&discrete, &three, PlannerConfig::cem(2, 24, 4, 2), 24, &[Some(3), None, None, None]),
        (&discrete, &three, PlannerConfig::mppi(2, 24, 1.0), 24, &[Some(3), None]),
        (&continuous, &line, PlannerConfig::mppi(2, 6, 1.0), 8, &[6, 6, 1, 1].map(Some)),
        (
            &discrete,
            &three,
            PlannerConfig::beam_search(2, 2).with_noise_mode(BatchedNoiseMode::Independent),
            6,
            &[6, 6].map(Some),
        ),
    ];
    for (cfg, space, plan, batch, want) in cases {
        let (full, full_st, full_lanes) = run(cfg, space, &plan, batch, false, None);
        let (packed, packed_st, lanes) = run(cfg, space, &plan, batch, true, None);
        assert!(
            packed.unwrap() == full.unwrap()
                && packed_st == full_st
                && full_lanes.iter().all(|&b| b == batch)
                && lanes.len() == want.len()
        );
        assert!(lanes.iter().zip(want).all(|(&got, w)| w.map_or(got <= 9, |w| got == w)));
        assert!(run(cfg, space, &plan, batch, true, Some(want.len())).0.is_err());
    }

    // Invalid previous state restores full batch cleanly.
    let make = |f| recorder(&discrete, true, f, Arc::default());
    let root = root_of(make(None), Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut Rng::seed(4)));
    let mut planner = from_batched(make(Some(1)), 6, 0, &three, PlannerConfig::beam_search(3, 2));
    planner.engine().fork_state().context.to_dtype_(DType::F16).unwrap();
    let before = engine_state(&planner);
    assert!(planner.plan_from_state(&root).is_err() && engine_state(&planner) == before);
    planner.plan_from_state(&root).unwrap();
    assert_eq!(planner.engine().state().batch_size, 6);
}

fn assert_packing_keeps_plans<W: WorldModel>(
    label: &str,
    make: impl Fn() -> W,
    space: &ActionSpace,
    sample: SampleConfig,
    tolerance: f64,
) {
    let config = make().config().clone();
    let root = root_of(
        make(),
        Tensor::randn([1, config.latent_channels * config.context_len, 8, 8], 0.0, 0.5, &mut Rng::seed(4)),
    );
    for (plan, batch) in [
        (PlannerConfig::beam_search(3, 2), None),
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
        let (packed, full): (PlanResult, _) = (
            planners[0].plan_from_state(&root).unwrap(),
            planners[1].plan_from_state_with_scorer(&root, &mut Immediate).unwrap(),
        );
        let near = |a: f64, b: f64| (a - b).abs() <= tolerance * b.abs().max(1.0);
        assert!(
            packed.imagined_steps == full.imagined_steps
                && near(packed.expected_return.into(), full.expected_return.into())
                && near(packed.survival_prob.into(), full.survival_prob.into()),
            "{label}"
        );
        for (a, b) in packed.action_sequence.iter().zip(&full.action_sequence) {
            match (a, b) {
                (Action::Continuous(a), Action::Continuous(b)) => {
                    assert!(a.iter().zip(b).all(|(&a, &b)| near(a.into(), b.into())))
                }
                _ => assert_eq!(a, b, "{label}"),
            }
        }
        let [a, b] = planners.each_ref().map(|p| p.engine().state());
        assert_eq!((a.batch_size, a.step, a.rng_counter), (batch, b.step, b.rng_counter));
        for (a, b) in [(Some(&a.context), Some(&b.context)), (a.memory.as_ref(), b.memory.as_ref())]
            .into_iter()
            .filter_map(|(a, b)| a.zip(b))
        {
            assert!(f64::from(max_abs_diff(a, b)) <= tolerance, "{label}");
        }
    }
}

fn prep_perturbed<M: folo_nn::Module>(model: M, dev: Device, dtype: DType) -> M {
    randomize_zero_init_layers(&model, 7, 0.05);
    perturb_layers(&model, 8, 0.5, &["reward_out"]);
    prep_gpu(model, dev, dtype, true)
}

fn check_models(dev: Device, dtype: DType, tolerance: f64) {
    let (sc, space) = (euler(2), discrete_space(3));
    let cfg = tiny_cfg(8, 2, 3).with_reward_done(true);
    let flow = |c: &WorldModelConfig| prep_perturbed(flow_raw(c.clone(), 42), dev, dtype);
    assert_packing_keeps_plans("unet cfg", || flow(&cfg), &space, sc.with_cfg_scale(1.5), tolerance);
    let kinds = [MemoryKind::ConvGru, MemoryKind::DeltaNet];
    for &kind in &kinds[..if dev.is_gpu() { 1 } else { 2 }] {
        let mc = cfg.clone().with_memory_channels(8).with_memory_kind(kind);
        assert_packing_keeps_plans(&format!("{kind:?}"), || flow(&mc), &space, sc, tolerance);
    }
    let cont = tiny_cont_cfg(8, 2, 2).with_reward_done(true);
    assert_packing_keeps_plans("continuous", || flow(&cont), &continuous_space(2), sc, tolerance);
    let dit = || prep_perturbed(dit_raw(tiny_dit_cfg(8, 2, 3).with_reward_done(true), 42), dev, dtype);
    for (label, sample) in
        [("dit cfg", sc.with_cfg_scale(1.5)), ("dit antithetic", sc.with_antithetic_mean(true))]
    {
        assert_packing_keeps_plans(label, dit, &space, sample, tolerance);
    }
}

#[test]
fn packed_plans_match_full_batches_on_cpu_and_gpu() {
    let latent = tiny_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true);
    assert!(make_latent(latent, 1, Device::Cpu).supports_variable_batch());
    check_models(Device::Cpu, DType::F32, 1e-5);
    let Some(dev) = gpu() else { return };
    for &dtype in gpu_dtypes(dev) {
        check_models(dev, dtype, if dtype == DType::F16 { 2e-2 } else { 3e-5 });
    }
}
