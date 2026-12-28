//! Non-blocking WebGPU-safe async MPC planner driver over [`BatchedWorldEngine`] using
//! [`folo_gpu::download_many_async`] and [`folo_world::TrajectoryAccumulator`].
//!
//! Dispatches `Exhaustive` locally and delegates `BeamSearch` to [`super::beam_async`] and
//! `Cem`/`Mppi` to [`super::sampling_async`], mirroring [`folo_world::WorldPlanner`] bit-for-bit across
//! all four strategies without ever issuing a blocking GPU→CPU readback on `wasm32`.

use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::planner::{
    BeamWarmStart, WarmStartState, WarmStartTracker, best_branch, chunk_root_state, decode_done_logits_f64,
    decode_symlog_rewards, exhaustive_sequences, finalize_plan_result, pad_actions_to_batch,
};
use folo_world::{
    BatchedRolloutState, BatchedRolloutStep, PlanResult, PlannerConfig, PlannerKind, RolloutState,
    SampleConfig, TrajectoryAccumulator,
};

use super::super::engine::BatchedWorldEngine;
use super::beam_async::plan_beam_async;
use super::sampling_async::plan_sampling_async;
use crate::detector::err;
use crate::runtime::ensure_f32;

/// Snapshot of [`GpuAsyncPlanner`]'s warm-start state for transactional rollback in `plan_and_step`.
pub(crate) type GpuWarmSnapshot = WarmStartTracker;

/// Async WebGPU-safe counterpart of [`folo_world::WorldPlanner`] backed by [`BatchedWorldEngine`].
pub(crate) struct GpuAsyncPlanner {
    engine: BatchedWorldEngine,
    action_space: ActionSpace,
    config: PlannerConfig,
    ws: WarmStartTracker,
}

impl GpuAsyncPlanner {
    pub(crate) fn new(
        mut engine: BatchedWorldEngine,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> Self {
        engine.set_noise_mode(config.noise_mode);
        Self { engine, action_space, config, ws: WarmStartTracker::default() }
    }

    pub(crate) fn batch_size(&self) -> usize {
        self.engine.batch_size()
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<(), String> {
        self.engine.set_sample_config(cfg).map_err(err)
    }

    pub(crate) fn set_config(&mut self, config: PlannerConfig) -> Result<(), String> {
        config.validate(&self.action_space).map_err(err)?;
        let reset_ws = WarmStartTracker::should_reset(&self.config, &config, true);
        self.engine.set_noise_mode(config.noise_mode);
        self.config = config;
        if reset_ws {
            self.ws.reset();
        }
        Ok(())
    }

    pub(crate) fn reset_warm_start(&mut self) {
        self.ws.reset();
    }

    pub(crate) fn snapshot_warm_start(&self) -> GpuWarmSnapshot {
        self.ws.clone()
    }

    pub(crate) fn restore_warm_start(&mut self, snap: GpuWarmSnapshot) {
        self.ws = snap;
    }

    /// Execute one transactional async MPC planning call from `state`.
    pub(crate) async fn plan_from_state(
        &mut self,
        state: &RolloutState,
        gpu: Option<&GpuContext>,
    ) -> Result<PlanResult, String> {
        let prev_engine = self.engine.fork_state();
        let res = self.plan_from_state_inner(state, gpu).await;
        if res.is_err() {
            let _ = self.engine.restore_state(prev_engine);
        }
        res
    }

    async fn plan_from_state_inner(
        &mut self,
        state: &RolloutState,
        gpu: Option<&GpuContext>,
    ) -> Result<PlanResult, String> {
        self.engine.reset_from_rollout_state(state).map_err(err)?;
        let root_state = self.engine.fork_state();
        let (effective_step, shifted_ws, mut rng) = self.ws.prepare(&self.config, &self.action_space);

        let (result, next_ws) = match self.config.kind {
            PlannerKind::Exhaustive => (
                plan_exhaustive_async(&mut self.engine, &root_state, &self.action_space, &self.config, gpu)
                    .await?,
                None,
            ),
            PlannerKind::BeamSearch => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Beam(b)) => Some(b.nominal.as_slice()),
                    _ => None,
                };
                let (r, nom) = plan_beam_async(
                    &mut self.engine,
                    &root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    gpu,
                )
                .await?;
                (r, Some(WarmStartState::Beam(BeamWarmStart { nominal: nom })))
            }
            PlannerKind::Cem | PlannerKind::Mppi => {
                let ws = match &shifted_ws {
                    Some(WarmStartState::Dist(d)) => Some(d),
                    _ => None,
                };
                let (r, next) = plan_sampling_async(
                    &mut self.engine,
                    &root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    ws,
                    gpu,
                )
                .await?;
                (r, Some(WarmStartState::Dist(next)))
            }
        };

        self.ws.commit(&self.config, effective_step, next_ws);
        Ok(result)
    }
}

// ---- Batched async score readback & trajectory evaluation -------------------------------------------------------

pub(super) struct StepScoreDownloadSpec {
    rollout_step: usize,
    active_branches: usize,
    reward_idx: Option<usize>,
    done_idx: Option<usize>,
}

fn ensure_f32_active(t: &Tensor, active: usize, batch: usize) -> Result<Tensor, String> {
    let _ng = no_grad();
    let sliced = if active == batch { t.clone() } else { t.narrow(0, 0, active).map_err(err)? };
    ensure_f32(&sliced)
}

fn push_checked_score_tensor(
    t: Option<&Tensor>,
    active: usize,
    batch: usize,
    valid_dims: impl Fn(&[usize]) -> bool,
    err_msg: impl FnOnce(&[usize]) -> String,
    tensors: &mut Vec<Tensor>,
) -> Result<Option<usize>, String> {
    let Some(t) = t else { return Ok(None) };
    if !valid_dims(t.dims()) {
        return Err(err_msg(t.dims()));
    }
    let idx = tensors.len();
    tensors.push(ensure_f32_active(t, active, batch)?);
    Ok(Some(idx))
}

pub(super) fn prepare_step_score_tensors(
    step: &BatchedRolloutStep,
    active: usize,
    rollout_step: usize,
    tensors: &mut Vec<Tensor>,
) -> Result<StepScoreDownloadSpec, String> {
    let b = step.batch_size();
    if active > b {
        return Err(format!("plan: active_branches ({active}) exceeds step batch_size ({b})"));
    }
    let reward_idx = push_checked_score_tensor(
        step.reward_tensor.as_ref(),
        active,
        b,
        |d| d == [b, 1] || d == [b],
        |d| format!("plan: expected reward_tensor shape [{b}, 1] or [{b}], got {d:?}"),
        tensors,
    )?;
    let done_idx = push_checked_score_tensor(
        step.done_logits.as_ref(),
        active,
        b,
        |d| d == [b, 2],
        |d| format!("plan: expected done_logits shape [{b}, 2], got {d:?}"),
        tensors,
    )?;
    Ok(StepScoreDownloadSpec { rollout_step, active_branches: active, reward_idx, done_idx })
}

pub(super) async fn download_and_accumulate_steps(
    acc: &mut TrajectoryAccumulator,
    specs: &[StepScoreDownloadSpec],
    tensors: Vec<Tensor>,
    gpu: Option<&GpuContext>,
) -> Result<(), String> {
    let downloaded: Vec<Tensor> = if tensors.is_empty() {
        Vec::new()
    } else if let Some(ctx) = gpu {
        let refs: Vec<&Tensor> = tensors.iter().collect();
        folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?
    } else {
        tensors
    };

    for spec in specs {
        let n = spec.active_branches;
        let rewards = match spec.reward_idx {
            Some(idx) => {
                decode_symlog_rewards(&downloaded[idx].to_vec::<f32>().map_err(err)?, "plan").map_err(err)?
            }
            None => vec![0.0; n],
        };
        let (done_probs_f64, alive_probs_f64) = match spec.done_idx {
            Some(idx) => {
                decode_done_logits_f64(&downloaded[idx].to_vec::<f32>().map_err(err)?, "plan").map_err(err)?
            }
            None => (vec![0.0; n], vec![1.0; n]),
        };
        acc.accumulate_f64_probs(spec.rollout_step, &rewards, &done_probs_f64, &alive_probs_f64)
            .map_err(err)?;
    }
    Ok(())
}

pub(super) struct AsyncEvalOut {
    pub(super) returns: Vec<f64>,
    pub(super) survivals: Vec<f64>,
    pub(super) imagined_steps: usize,
}

pub(super) async fn evaluate_trajectories_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    sequences: &[Vec<Action>],
    config: &PlannerConfig,
    iter_tag: u64,
    gpu: Option<&GpuContext>,
) -> Result<AsyncEvalOut, String> {
    let total = sequences.len();
    let (batch_size, horizon, repeat) = (engine.batch_size(), config.horizon, config.action_repeat);
    let (mut returns, mut survivals) = (Vec::with_capacity(total), Vec::with_capacity(total));
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let chunk_len = chunk.len();
        engine
            .restore_state(chunk_root_state(root_state, engine.noise_mode(), iter_tag, chunk_idx))
            .map_err(err)?;

        const SCORE_FLUSH_SUBSTEPS: usize = 16;
        let flush_cap = (horizon * repeat).min(SCORE_FLUSH_SUBSTEPS);
        let (mut specs, mut tensors) = (Vec::with_capacity(flush_cap), Vec::with_capacity(flush_cap * 2));
        let mut acc = TrajectoryAccumulator::new(
            chunk_len,
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        );

        for h in 0..horizon {
            step_actions.clear();
            step_actions.extend(chunk.iter().map(|seq| seq[h].clone()));
            pad_actions_to_batch(&mut step_actions, batch_size);
            for r in 0..repeat {
                let step = engine.step_batch_latents(&step_actions).map_err(err)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
                specs.push(prepare_step_score_tensors(&step, chunk_len, h * repeat + r, &mut tensors)?);
                if specs.len() >= SCORE_FLUSH_SUBSTEPS {
                    let batch_tensors = std::mem::take(&mut tensors);
                    download_and_accumulate_steps(&mut acc, &specs, batch_tensors, gpu).await?;
                    specs.clear();
                }
            }
        }

        if !specs.is_empty() {
            download_and_accumulate_steps(&mut acc, &specs, tensors, gpu).await?;
        }
        returns.extend_from_slice(acc.returns_f64());
        survivals.extend_from_slice(acc.survivals_f64());
    }

    Ok(AsyncEvalOut { returns, survivals, imagined_steps })
}

async fn plan_exhaustive_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    gpu: Option<&GpuContext>,
) -> Result<PlanResult, String> {
    let ActionSpace::Discrete { names } = action_space else {
        return Err("Exhaustive planner requires ActionSpace::Discrete".into());
    };
    let sequences = exhaustive_sequences(names.len(), config.horizon, config.max_branches)?;
    let eval = evaluate_trajectories_async(engine, root_state, &sequences, config, 0, gpu).await?;
    let best_idx = best_branch(&eval.returns);
    finalize_plan_result(
        sequences[best_idx].clone(),
        eval.returns[best_idx],
        eval.survivals[best_idx],
        sequences.len(),
        eval.imagined_steps,
        "plan",
    )
    .map_err(err)
}

#[test]
fn survival_weighted_return_keeps_first_branch_on_native_tie() {
    let mut acc = TrajectoryAccumulator::from_initial(vec![0.0; 2], vec![0.2, 0.3], 0.99, 1.0, true).unwrap();
    acc.accumulate_f64_probs(1, &[1.0; 2], &[0.4, 0.6], &[0.6, 0.4]).unwrap();
    let scores = acc.returns_f64();
    assert_eq!(scores[0].to_bits(), scores[1].to_bits());
    assert_eq!(folo_world::planner::sorted_indices_desc(scores), [0, 1]);
}
