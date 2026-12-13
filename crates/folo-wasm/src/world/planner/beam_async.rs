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
    AsyncTrajectoryAccumulator, build_plan_result, cmp_desc_f64, download_and_accumulate_steps, midpoint_f32,
    prepare_step_score_tensors,
};
use crate::detector::err;

#[derive(Clone)]
struct FastBeam {
    slot: usize,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
}

#[derive(Clone)]
struct ChunkedBeam {
    state: RolloutState,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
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
    if engine.batch_size() >= config.beam_width.saturating_mul(k) {
        plan_beam_in_place_async(engine, root_state, action_space, config, k, rng, warm_start, gpu).await
    } else {
        plan_beam_chunked_async(engine, root_state, action_space, config, k, rng, warm_start, gpu).await
    }
}

#[allow(clippy::too_many_arguments)]
async fn eval_beam_repeat_async(
    engine: &mut BatchedWorldEngine,
    step_actions: &mut Vec<Action>,
    active: usize,
    h: usize,
    init_returns: Vec<f64>,
    init_survivals: Vec<f64>,
    config: &PlannerConfig,
    gpu: Option<&GpuContext>,
    imagined_steps: &mut usize,
) -> Result<AsyncTrajectoryAccumulator, String> {
    let batch_size = engine.batch_size();
    let pad = step_actions[0].clone();
    while step_actions.len() < batch_size {
        step_actions.push(pad.clone());
    }
    let repeat = config.action_repeat;
    let mut specs = Vec::with_capacity(repeat);
    let mut tensors = Vec::with_capacity(repeat * 2);
    for r in 0..repeat {
        let step = engine.step_batch_latents(step_actions).map_err(err)?;
        *imagined_steps = imagined_steps.saturating_add(active);
        specs.push(prepare_step_score_tensors(&step, active, h * repeat + r, &mut tensors)?);
    }
    let mut acc = AsyncTrajectoryAccumulator::from_initial(
        init_returns,
        init_survivals,
        config.discount,
        config.terminal_penalty,
        config.survival_weighting,
    )?;
    download_and_accumulate_steps(&mut acc, &specs, tensors, gpu).await?;
    Ok(acc)
}

#[allow(clippy::too_many_arguments)]
async fn plan_beam_in_place_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Vec<Action>), String> {
    let (batch_size, horizon) = (engine.batch_size(), config.horizon);
    engine.restore_state(root_state.clone()).map_err(err)?;

    let mut beams = vec![FastBeam { slot: 0, actions: Vec::with_capacity(horizon), ret: 0.0, surv: 1.0 }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let (mut gather_indices, mut step_actions) =
        (Vec::with_capacity(batch_size), Vec::with_capacity(batch_size));

    for h in 0..horizon {
        let num_candidates = beams.len() * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);

        if h > 0 {
            gather_indices.clear();
            for beam in &beams {
                gather_indices.extend(std::iter::repeat_n(beam.slot, k));
            }
            gather_indices.resize(batch_size, beams[0].slot);
            engine.select_branches(&gather_indices).map_err(err)?;
        }

        let (mut cand_returns, mut cand_survivals, mut cand_actions) = (
            Vec::with_capacity(num_candidates),
            Vec::with_capacity(num_candidates),
            Vec::with_capacity(num_candidates),
        );
        step_actions.clear();
        for (p_idx, beam) in beams.iter().enumerate() {
            let hint = (p_idx == 0).then(|| warm_start.and_then(|ws| ws.get(h))).flatten();
            for act in expand_actions(action_space, k, config.init_std, hint, beam.actions.last(), rng) {
                cand_returns.push(beam.ret);
                cand_survivals.push(beam.surv);
                cand_actions.push(act.clone());
                step_actions.push(act);
            }
        }

        let acc = eval_beam_repeat_async(
            engine,
            &mut step_actions,
            num_candidates,
            h,
            cand_returns,
            cand_survivals,
            config,
            gpu,
            &mut imagined_steps,
        )
        .await?;
        let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());
        let mut order: Vec<usize> = (0..num_candidates).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(rets[a], rets[b]).then_with(|| a.cmp(&b)));

        let keep = num_candidates.min(config.beam_width);
        beams = order[..keep]
            .iter()
            .map(|&cand_idx| {
                let mut seq = beams[cand_idx / k].actions.clone();
                seq.push(cand_actions[cand_idx].clone());
                FastBeam { slot: cand_idx, actions: seq, ret: rets[cand_idx], surv: survs[cand_idx] }
            })
            .collect();
    }

    let best = &beams[0];
    let res =
        build_plan_result(best.actions.clone(), best.ret, best.surv, branches_evaluated, imagined_steps)?;
    Ok((res, best.actions.clone()))
}

#[allow(clippy::too_many_arguments)]
async fn plan_beam_chunked_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Vec<Action>), String> {
    let (batch_size, horizon) = (engine.batch_size(), config.horizon);
    let mut beams = vec![ChunkedBeam {
        state: root_state.branch_state(0).map_err(err)?,
        actions: Vec::with_capacity(horizon),
        ret: 0.0,
        surv: 1.0,
    }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let mut step_actions = Vec::with_capacity(batch_size);

    for h in 0..horizon {
        let mut top_beams: Vec<(usize, ChunkedBeam)> = Vec::with_capacity(config.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < horizon;

        for (p_idx, beam) in beams.iter().enumerate() {
            let hint = (p_idx == 0).then(|| warm_start.and_then(|ws| ws.get(h))).flatten();
            let children = expand_actions(action_space, k, config.init_std, hint, beam.actions.last(), rng);
            branches_evaluated = branches_evaluated.saturating_add(children.len());

            for (chunk_idx, act_chunk) in children.chunks(batch_size).enumerate() {
                let chunk_len = act_chunk.len();
                let mut parent_state = beam.state.clone();
                if matches!(engine.noise_mode(), BatchedNoiseMode::Independent)
                    && (p_idx > 0 || chunk_idx > 0)
                {
                    parent_state.seed =
                        mix_seed(&[beam.state.seed, h as u64, p_idx as u64, chunk_idx as u64, 0x4245_414D]);
                }
                engine.reset_from_rollout_state(&parent_state).map_err(err)?;

                step_actions.clear();
                step_actions.extend(act_chunk.iter().cloned());
                let acc = eval_beam_repeat_async(
                    engine,
                    &mut step_actions,
                    chunk_len,
                    h,
                    vec![beam.ret; chunk_len],
                    vec![beam.surv; chunk_len],
                    config,
                    gpu,
                    &mut imagined_steps,
                )
                .await?;
                let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());

                for (slot, act) in act_chunk.iter().enumerate() {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    let ret = rets[slot];
                    let better = |(b_idx, b_beam): &(usize, ChunkedBeam)| {
                        cmp_desc_f64(ret, b_beam.ret).then_with(|| order_idx.cmp(b_idx)) == Ordering::Less
                    };
                    if top_beams.len() < config.beam_width || top_beams.last().is_some_and(better) {
                        let state = if need_child_states {
                            engine.state().branch_state(slot).map_err(err)?
                        } else {
                            beam.state.clone()
                        };
                        let mut seq = beam.actions.clone();
                        seq.push(act.clone());
                        let pos = top_beams.iter().position(better).unwrap_or(top_beams.len());
                        top_beams.insert(
                            pos,
                            (order_idx, ChunkedBeam { state, actions: seq, ret, surv: survs[slot] }),
                        );
                        if top_beams.len() > config.beam_width {
                            top_beams.pop();
                        }
                    }
                }
            }
        }
        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }

    let best = &beams[0];
    let res =
        build_plan_result(best.actions.clone(), best.ret, best.surv, branches_evaluated, imagined_steps)?;
    Ok((res, best.actions.clone()))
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
            let midpoint: Vec<f32> = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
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
