//! Async WebGPU-safe Beam Search planner over [`BatchedWorldEngine`] with on-device branch pruning
//! (`select_branches`) and chunked fallback.

use folo_core::rng::Rng;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::planner::{
    Beam, branch_factor, expand_for_beam, finalize_plan_result, insert_chunked_beam, pad_actions_to_batch,
    prepare_in_place_step, prune_in_place_beams,
};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutState, PlanResult, PlannerConfig, RolloutState, TrajectoryAccumulator,
};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{download_and_accumulate_steps, prepare_step_score_tensors};
use crate::detector::err;

struct BeamCtx<'a> {
    action_space: &'a ActionSpace,
    config: &'a PlannerConfig,
    k: usize,
    warm_start: Option<&'a [Action]>,
    gpu: Option<&'a GpuContext>,
}

impl BeamCtx<'_> {
    #[allow(clippy::too_many_arguments)]
    async fn eval_repeat(
        &self,
        engine: &mut BatchedWorldEngine,
        step_actions: &mut Vec<Action>,
        active: usize,
        h: usize,
        init_returns: Vec<f64>,
        init_survivals: Vec<f64>,
        imagined_steps: &mut usize,
    ) -> Result<TrajectoryAccumulator, String> {
        pad_actions_to_batch(step_actions, engine.batch_size());
        let repeat = self.config.action_repeat;
        let (mut specs, mut tensors) = (Vec::with_capacity(repeat), Vec::with_capacity(repeat * 2));
        for r in 0..repeat {
            let step = engine.step_batch_latents(step_actions).map_err(err)?;
            *imagined_steps = imagined_steps.saturating_add(active);
            specs.push(prepare_step_score_tensors(&step, active, h * repeat + r, &mut tensors)?);
        }
        let mut acc = TrajectoryAccumulator::from_initial(
            init_returns,
            init_survivals,
            self.config.discount,
            self.config.terminal_penalty,
            self.config.survival_weighting,
        )
        .map_err(err)?;
        download_and_accumulate_steps(&mut acc, &specs, tensors, self.gpu).await?;
        Ok(acc)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn plan_beam_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Vec<Action>), String> {
    let k = branch_factor(action_space, config);
    let ctx = BeamCtx { action_space, config, k, warm_start, gpu };
    if engine.batch_size() >= config.beam_width.saturating_mul(k) {
        plan_beam_in_place_async(engine, root_state, &ctx, rng).await
    } else {
        plan_beam_chunked_async(engine, root_state, &ctx, rng).await
    }
}

fn finish_beam<S>(
    best: &Beam<S>,
    branches_evaluated: usize,
    imagined_steps: usize,
) -> Result<(PlanResult, Vec<Action>), String> {
    let res = finalize_plan_result(
        best.actions.clone(),
        best.ret,
        best.surv,
        branches_evaluated,
        imagined_steps,
        "plan",
    )
    .map_err(err)?;
    Ok((res, best.actions.clone()))
}

async fn plan_beam_in_place_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    ctx: &BeamCtx<'_>,
    rng: &mut Rng,
) -> Result<(PlanResult, Vec<Action>), String> {
    let (batch_size, horizon, k) = (engine.batch_size(), ctx.config.horizon, ctx.k);
    engine.restore_state(root_state.clone()).map_err(err)?;

    let mut beams = vec![Beam { extra: 0usize, actions: Vec::with_capacity(horizon), ret: 0.0, surv: 1.0 }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let (mut gather_indices, mut step_actions) =
        (Vec::with_capacity(batch_size), Vec::with_capacity(batch_size));

    for h in 0..horizon {
        let num_candidates = beams.len() * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);
        let (cand_returns, cand_survivals, cand_actions) = prepare_in_place_step(
            &beams,
            h,
            batch_size,
            ctx.action_space,
            k,
            ctx.config.init_std,
            ctx.warm_start,
            rng,
            &mut gather_indices,
            &mut step_actions,
        );
        if h > 0 {
            engine.select_branches(&gather_indices).map_err(err)?;
        }
        let acc = ctx
            .eval_repeat(
                engine,
                &mut step_actions,
                num_candidates,
                h,
                cand_returns,
                cand_survivals,
                &mut imagined_steps,
            )
            .await?;
        beams = prune_in_place_beams(
            &beams,
            &cand_actions,
            acc.returns_f64(),
            acc.survivals_f64(),
            k,
            ctx.config.beam_width,
        );
    }

    finish_beam(&beams[0], branches_evaluated, imagined_steps)
}

async fn plan_beam_chunked_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    ctx: &BeamCtx<'_>,
    rng: &mut Rng,
) -> Result<(PlanResult, Vec<Action>), String> {
    let (batch_size, horizon) = (engine.batch_size(), ctx.config.horizon);
    let mut beams = vec![Beam::<RolloutState> {
        extra: root_state.branch_state(0).map_err(err)?,
        actions: Vec::with_capacity(horizon),
        ret: 0.0,
        surv: 1.0,
    }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let mut step_actions = Vec::with_capacity(batch_size);

    for h in 0..horizon {
        let mut top_beams: Vec<(usize, Beam<RolloutState>)> = Vec::with_capacity(ctx.config.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < horizon;

        for (p_idx, beam) in beams.iter().enumerate() {
            let children = expand_for_beam(
                p_idx,
                &beam.actions,
                h,
                ctx.action_space,
                ctx.k,
                ctx.config.init_std,
                ctx.warm_start,
                rng,
            );
            branches_evaluated = branches_evaluated.saturating_add(children.len());

            for (chunk_idx, act_chunk) in children.chunks(batch_size).enumerate() {
                let chunk_len = act_chunk.len();
                let mut parent_state = beam.extra.clone();
                if matches!(engine.noise_mode(), BatchedNoiseMode::Independent)
                    && (p_idx > 0 || chunk_idx > 0)
                {
                    parent_state.seed =
                        mix_seed(&[beam.extra.seed, h as u64, p_idx as u64, chunk_idx as u64, 0x4245_414D]);
                }
                engine.reset_from_rollout_state(&parent_state).map_err(err)?;

                step_actions.clear();
                step_actions.extend(act_chunk.iter().cloned());
                let acc = ctx
                    .eval_repeat(
                        engine,
                        &mut step_actions,
                        chunk_len,
                        h,
                        vec![beam.ret; chunk_len],
                        vec![beam.surv; chunk_len],
                        &mut imagined_steps,
                    )
                    .await?;
                let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());

                for (slot, act) in act_chunk.iter().enumerate() {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    insert_chunked_beam(
                        &mut top_beams,
                        ctx.config.beam_width,
                        order_idx,
                        rets[slot],
                        survs[slot],
                        &beam.actions,
                        act,
                        || {
                            if need_child_states {
                                engine.state().branch_state(slot).map_err(err)
                            } else {
                                Ok(beam.extra.clone())
                            }
                        },
                    )?;
                }
            }
        }
        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }

    finish_beam(&beams[0], branches_evaluated, imagined_steps)
}
