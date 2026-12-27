//! Async WebGPU CEM and MPPI planning. Only trajectory evaluation requires the async driver.

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_gpu::GpuContext;
use folo_world::planner::SamplingSearch;
use folo_world::{BatchedRolloutState, PlanResult, PlannerConfig, PlannerKind};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{AsyncWarmStart, build_plan_result, evaluate_trajectories_async};

pub(super) async fn plan_sampling_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&AsyncWarmStart>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Option<AsyncWarmStart>), String> {
    let prior = match (config.kind, warm_start) {
        (PlannerKind::Cem, Some(AsyncWarmStart::Cem(p)))
        | (PlannerKind::Mppi, Some(AsyncWarmStart::Mppi(p))) => Some(p),
        _ => None,
    };
    let mut search = SamplingSearch::new(action_space, config, prior);
    for iter in 0..config.iterations {
        let sequences = search.sample(iter, rng);
        let eval =
            evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu).await?;
        if let Some(candidate) =
            search.record(iter, &sequences, &eval.returns, &eval.survivals, eval.imagined_steps)
        {
            let verify = evaluate_trajectories_async(
                engine,
                root_state,
                std::slice::from_ref(&candidate),
                config,
                config.iterations as u64,
                gpu,
            )
            .await?;
            search.verify(candidate, verify.returns[0], verify.survivals[0], verify.imagined_steps);
        }
    }
    let (best, prior) = search.finish();
    let result =
        build_plan_result(best.seq, best.ret, best.surv, best.branches_evaluated, best.imagined_steps)?;
    let next = if config.kind == PlannerKind::Mppi {
        AsyncWarmStart::Mppi(prior)
    } else {
        AsyncWarmStart::Cem(prior)
    };
    Ok((result, Some(next)))
}
