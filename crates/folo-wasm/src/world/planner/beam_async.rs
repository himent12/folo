//! Async WebGPU-safe Beam Search planner over [`BatchedWorldEngine`] with on-device branch pruning
//! (`select_branches`) and chunked fallback.

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{BatchedNoiseMode, BatchedRolloutState, PlanResult, PlannerConfig, RolloutState};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{
    AsyncTrajectoryAccumulator, build_plan_result, cmp_desc_f64, download_and_accumulate_steps, midpoint_vec,
    pad_actions, prepare_step_score_tensors, sorted_indices,
};
use crate::detector::err;

#[derive(Clone)]
struct Beam<S> {
    extra: S,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
}

struct BeamCtx<'a> {
    action_space: &'a ActionSpace,
    config: &'a PlannerConfig,
    k: usize,
    warm_start: Option<&'a [Action]>,
    gpu: Option<&'a GpuContext>,
}

impl BeamCtx<'_> {
    fn expand(&self, p_idx: usize, h: usize, parent_last: Option<&Action>, rng: &mut Rng) -> Vec<Action> {
        let hint = (p_idx == 0).then(|| self.warm_start.and_then(|ws| ws.get(h))).flatten();
        expand_actions(self.action_space, self.k, self.config.init_std, hint, parent_last, rng)
    }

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
    ) -> Result<AsyncTrajectoryAccumulator, String> {
        pad_actions(step_actions, engine.batch_size());
        let repeat = self.config.action_repeat;
        let (mut specs, mut tensors) = (Vec::with_capacity(repeat), Vec::with_capacity(repeat * 2));
        for r in 0..repeat {
            let step = engine.step_batch_latents(step_actions).map_err(err)?;
            *imagined_steps = imagined_steps.saturating_add(active);
            specs.push(prepare_step_score_tensors(&step, active, h * repeat + r, &mut tensors)?);
        }
        let mut acc = AsyncTrajectoryAccumulator::from_initial(
            init_returns,
            init_survivals,
            self.config.discount,
            self.config.terminal_penalty,
            self.config.survival_weighting,
        )?;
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
    let k = match action_space {
        ActionSpace::Discrete { names } => names.len(),
        ActionSpace::Continuous { .. } => config.continuous_branch_factor,
    };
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
    let res =
        build_plan_result(best.actions.clone(), best.ret, best.surv, branches_evaluated, imagined_steps)?;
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

        if h > 0 {
            gather_indices.clear();
            for beam in &beams {
                gather_indices.extend(std::iter::repeat_n(beam.extra, k));
            }
            gather_indices.resize(batch_size, beams[0].extra);
            engine.select_branches(&gather_indices).map_err(err)?;
        }

        let (mut cand_returns, mut cand_survivals, mut cand_actions) = (
            Vec::with_capacity(num_candidates),
            Vec::with_capacity(num_candidates),
            Vec::with_capacity(num_candidates),
        );
        step_actions.clear();
        for (p_idx, beam) in beams.iter().enumerate() {
            for act in ctx.expand(p_idx, h, beam.actions.last(), rng) {
                cand_returns.push(beam.ret);
                cand_survivals.push(beam.surv);
                cand_actions.push(act.clone());
                step_actions.push(act);
            }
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
        let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());
        let order = sorted_indices(rets);
        beams = order[..num_candidates.min(ctx.config.beam_width)]
            .iter()
            .map(|&cand_idx| {
                let mut seq = beams[cand_idx / k].actions.clone();
                seq.push(cand_actions[cand_idx].clone());
                Beam { extra: cand_idx, actions: seq, ret: rets[cand_idx], surv: survs[cand_idx] }
            })
            .collect();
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
            let children = ctx.expand(p_idx, h, beam.actions.last(), rng);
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
                    let ret = rets[slot];
                    let better = |(b_idx, b_beam): &(usize, Beam<RolloutState>)| {
                        cmp_desc_f64(ret, b_beam.ret).then_with(|| order_idx.cmp(b_idx)) == Ordering::Less
                    };
                    if top_beams.len() < ctx.config.beam_width || top_beams.last().is_some_and(better) {
                        let extra = if need_child_states {
                            engine.state().branch_state(slot).map_err(err)?
                        } else {
                            beam.extra.clone()
                        };
                        let mut seq = beam.actions.clone();
                        seq.push(act.clone());
                        let pos = top_beams.iter().position(better).unwrap_or(top_beams.len());
                        top_beams
                            .insert(pos, (order_idx, Beam { extra, actions: seq, ret, surv: survs[slot] }));
                        if top_beams.len() > ctx.config.beam_width {
                            top_beams.pop();
                        }
                    }
                }
            }
        }
        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }

    finish_beam(&beams[0], branches_evaluated, imagined_steps)
}

fn expand_actions(
    action_space: &ActionSpace,
    k: usize,
    init_std: f32,
    nominal_hint: Option<&Action>,
    parent_last: Option<&Action>,
    rng: &mut Rng,
) -> Vec<Action> {
    match action_space {
        ActionSpace::Discrete { names } => (0..names.len()).map(|a| Action::Discrete(a as u32)).collect(),
        ActionSpace::Continuous { dim, low, high, .. } => {
            let midpoint = midpoint_vec(*dim, low, high);
            let center: Vec<f32> = match nominal_hint.or(parent_last) {
                Some(Action::Continuous(vals)) if vals.len() == *dim => {
                    vals.iter().enumerate().map(|(d, &v)| v.clamp(low[d], high[d])).collect()
                }
                _ => midpoint.clone(),
            };
            let mut out = Vec::with_capacity(k);
            out.push(Action::Continuous(center.clone()));
            for idx in 1..k {
                let anchor = if nominal_hint.is_none() && parent_last.is_some() && idx % 2 == 0 {
                    &midpoint
                } else {
                    &center
                };
                out.push(Action::Continuous(
                    (0..anchor.len())
                        .map(|d| (anchor[d] + init_std * rng.normal()).clamp(low[d], high[d]))
                        .collect(),
                ));
            }
            out
        }
    }
}
