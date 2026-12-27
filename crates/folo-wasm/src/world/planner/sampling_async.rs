//! Async WebGPU CEM and MPPI planning. Only trajectory evaluation requires the async driver.

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_gpu::GpuContext;
use folo_world::planner::{DistWarmStart, SamplingSearch, finalize_plan_result};
use folo_world::{BatchedRolloutState, PlanResult, PlannerConfig};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::evaluate_trajectories_async;
use crate::detector::err;

pub(super) async fn plan_sampling_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    prior: Option<&DistWarmStart>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, DistWarmStart), String> {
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
    let result = finalize_plan_result(
        best.seq,
        best.ret,
        best.surv,
        best.branches_evaluated,
        best.imagined_steps,
        "plan",
    )
    .map_err(err)?;
    Ok((result, prior))
}
