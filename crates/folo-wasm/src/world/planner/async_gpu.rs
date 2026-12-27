//! Non-blocking WebGPU-safe async MPC planner driver over [`BatchedWorldEngine`] using
//! [`folo_gpu::download_many_async`] and full-precision `f64` survival-weighted trajectory accumulation.
//!
//! Dispatches `Exhaustive` locally and delegates `BeamSearch` to [`super::beam_async`] and
//! `Cem`/`Mppi` to [`super::sampling_async`], mirroring [`folo_world::WorldPlanner`] bit-for-bit across
//! all four strategies without ever issuing a blocking GPU→CPU readback on `wasm32`.

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutState, BatchedRolloutStep, PlanResult, PlannerConfig, PlannerKind,
    RolloutState, SampleConfig, symexp_f32,
};

use super::super::engine::BatchedWorldEngine;
use super::beam_async::plan_beam_async;
use super::sampling_async::plan_sampling_async;
use crate::detector::err;
use crate::runtime::ensure_f32;

#[derive(Debug, Clone)]
pub(super) enum AsyncWarmStart {
    Beam { nominal: Vec<Action> },
    CemDiscrete { probs: Vec<Vec<f32>> },
    CemContinuous { means: Vec<Vec<f32>> },
    MppiDiscrete { probs: Vec<Vec<f32>> },
    MppiContinuous { nominal: Vec<Vec<f32>> },
}

fn shift_tail<T>(seq: &mut [T], tail: impl FnOnce() -> T) {
    if let Some((last, _)) = seq.split_last_mut() {
        let _ = last;
        seq.rotate_left(1);
        *seq.last_mut().expect("non-empty") = tail();
    }
}

impl AsyncWarmStart {
    fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Beam { nominal }, _) => shift_tail(nominal, || midpoint_action(action_space)),
            (Self::CemDiscrete { probs } | Self::MppiDiscrete { probs }, ActionSpace::Discrete { names }) => {
                shift_tail(probs, || vec![1.0 / names.len() as f32; names.len()]);
            }
            (
                Self::CemContinuous { means: seq } | Self::MppiContinuous { nominal: seq },
                ActionSpace::Continuous { dim, low, high, .. },
            ) => shift_tail(seq, || midpoint_vec(*dim, low, high)),
            _ => {}
        }
    }
}

/// Full-precision `f64` survival-weighted trajectory accumulator matching
/// `folo_world::planner::scoring::TrajectoryAccumulator::accumulate_f64_probs` bit-for-bit,
/// preserving exact small survival probabilities (e.g. logits `[0, 20]` -> `p_alive ≈ 2.06e-9`)
/// without `f32` cancellation.
pub(crate) struct AsyncTrajectoryAccumulator {
    returns: Vec<f64>,
    survivals: Vec<f64>,
    discount: f64,
    terminal_penalty: f64,
    survival_weighting: bool,
}

impl AsyncTrajectoryAccumulator {
    pub(crate) fn new(count: usize, discount: f32, terminal_penalty: f32, survival_weighting: bool) -> Self {
        Self::from_initial(vec![0.0; count], vec![1.0; count], discount, terminal_penalty, survival_weighting)
            .expect("matching lengths")
    }

    pub(crate) fn from_initial(
        returns: Vec<f64>,
        survivals: Vec<f64>,
        discount: f32,
        terminal_penalty: f32,
        survival_weighting: bool,
    ) -> Result<Self, String> {
        if returns.len() != survivals.len() {
            return Err(format!(
                "AsyncTrajectoryAccumulator::from_initial: returns len {} != survivals len {}",
                returns.len(),
                survivals.len()
            ));
        }
        Ok(Self {
            returns,
            survivals,
            discount: f64::from(discount),
            terminal_penalty: f64::from(terminal_penalty),
            survival_weighting,
        })
    }

    pub(crate) fn accumulate_f64_probs(
        &mut self,
        rollout_step: usize,
        rewards: &[f32],
        done_probs: &[f64],
        alive_probs: &[f64],
    ) -> Result<(), String> {
        let n = self.returns.len();
        if rewards.len() != n || done_probs.len() != n || alive_probs.len() != n {
            return Err(format!(
                "plan: expected {n} rewards/done_probs/alive_probs, got {}, {}, {}",
                rewards.len(),
                done_probs.len(),
                alive_probs.len()
            ));
        }
        let gamma_t = self.discount.powf(rollout_step as f64);
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);
        for b in 0..n {
            let (r, d_raw, a_raw) = (rewards[b], done_probs[b], alive_probs[b]);
            if !r.is_finite() || !d_raw.is_finite() || !a_raw.is_finite() {
                return Err(format!(
                    "plan: branch {b} step {rollout_step} produced non-finite reward ({r}) or done_prob ({d_raw})"
                ));
            }
            let (d, a, s) = (d_raw.clamp(0.0, 1.0), a_raw.clamp(0.0, 1.0), self.survivals[b]);
            // Match the native planner's grouping so a tied candidate stays tied.
            let step_val = if self.survival_weighting {
                s * f64::from(r) - self.terminal_penalty * s * d
            } else {
                f64::from(r) - self.terminal_penalty * d
            };
            let next_ret = self.returns[b] + gamma_t * step_val;
            if !next_ret.is_finite() {
                return Err(format!("plan: branch {b} step {rollout_step} return overflowed to non-finite"));
            }
            next_returns.push(next_ret);
            next_survivals.push((s * a).clamp(0.0, 1.0));
        }
        self.returns = next_returns;
        self.survivals = next_survivals;
        Ok(())
    }

    pub(crate) fn returns_f64(&self) -> &[f64] {
        &self.returns
    }

    pub(crate) fn survivals_f64(&self) -> &[f64] {
        &self.survivals
    }
}

/// Decode 2-class `[running, done]` logits directly to full-precision `f64` `(P(done), P(alive))`.
#[inline]
pub(crate) fn decode_done_alive_probs_f64(l0: f32, l1: f32) -> Result<(f64, f64), String> {
    if !l0.is_finite() || !l1.is_finite() {
        return Err(format!("plan: produced non-finite done logits ({l0}, {l1})"));
    }
    let diff = f64::from(l0) - f64::from(l1);
    let (e, pos) = if diff >= 0.0 { ((-diff).exp(), true) } else { (diff.exp(), false) };
    let (small, big) = (e / (1.0 + e), 1.0 / (1.0 + e));
    let (p_done, p_alive) = if pos { (small, big) } else { (big, small) };
    Ok((p_done.clamp(0.0, 1.0), p_alive.clamp(0.0, 1.0)))
}

/// Snapshot of [`GpuAsyncPlanner`]'s warm-start state for transactional rollback in `plan_and_step`.
#[derive(Debug, Clone)]
pub(crate) struct GpuWarmSnapshot {
    warm_start: Option<AsyncWarmStart>,
    warm_start_pending_shift: bool,
    plan_step: u64,
}

/// Async WebGPU-safe counterpart of [`folo_world::WorldPlanner`] backed by [`BatchedWorldEngine`].
pub(crate) struct GpuAsyncPlanner {
    engine: BatchedWorldEngine,
    action_space: ActionSpace,
    config: PlannerConfig,
    warm_start: Option<AsyncWarmStart>,
    warm_start_pending_shift: bool,
    plan_step: u64,
}

impl GpuAsyncPlanner {
    pub(crate) fn new(
        mut engine: BatchedWorldEngine,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> Self {
        engine.set_noise_mode(config.noise_mode);
        Self { engine, action_space, config, warm_start: None, warm_start_pending_shift: false, plan_step: 0 }
    }

    pub(crate) fn batch_size(&self) -> usize {
        self.engine.batch_size()
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<(), String> {
        self.engine.set_sample_config(cfg).map_err(err)
    }

    pub(crate) fn set_config(&mut self, config: PlannerConfig) -> Result<(), String> {
        config.validate(&self.action_space).map_err(err)?;
        let reset_ws = config.kind != self.config.kind
            || config.horizon != self.config.horizon
            || config.action_repeat != self.config.action_repeat
            || config.seed != self.config.seed
            || !config.warm_start;
        self.engine.set_noise_mode(config.noise_mode);
        self.config = config;
        if reset_ws {
            self.reset_warm_start();
        }
        Ok(())
    }

    pub(crate) fn reset_warm_start(&mut self) {
        self.warm_start = None;
        self.warm_start_pending_shift = false;
        self.plan_step = 0;
    }

    pub(crate) fn snapshot_warm_start(&self) -> GpuWarmSnapshot {
        GpuWarmSnapshot {
            warm_start: self.warm_start.clone(),
            warm_start_pending_shift: self.warm_start_pending_shift,
            plan_step: self.plan_step,
        }
    }

    pub(crate) fn restore_warm_start(&mut self, snap: GpuWarmSnapshot) {
        self.warm_start = snap.warm_start;
        self.warm_start_pending_shift = snap.warm_start_pending_shift;
        self.plan_step = snap.plan_step;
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

        let will_shift = self.config.warm_start && self.warm_start_pending_shift;
        let effective_step = if will_shift { self.plan_step.wrapping_add(1) } else { self.plan_step };
        let shifted_ws = if self.config.warm_start {
            self.warm_start.clone().map(|mut ws| {
                if will_shift {
                    ws.shift(&self.action_space);
                }
                ws
            })
        } else {
            None
        };
        let mut rng = Rng::seed(mix_seed(&[self.config.seed, effective_step, 0x4D50_4352]));

        let (result, next_ws) = match self.config.kind {
            PlannerKind::Exhaustive => (
                plan_exhaustive_async(&mut self.engine, &root_state, &self.action_space, &self.config, gpu)
                    .await?,
                None,
            ),
            PlannerKind::BeamSearch => {
                let ws = match &shifted_ws {
                    Some(AsyncWarmStart::Beam { nominal }) => Some(nominal.as_slice()),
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
                (r, Some(AsyncWarmStart::Beam { nominal: nom }))
            }
            PlannerKind::Cem | PlannerKind::Mppi => {
                plan_sampling_async(
                    self.config.kind == PlannerKind::Mppi,
                    &mut self.engine,
                    &root_state,
                    &self.action_space,
                    &self.config,
                    &mut rng,
                    shifted_ws.as_ref(),
                    gpu,
                )
                .await?
            }
        };

        self.plan_step = effective_step;
        if self.config.warm_start {
            self.warm_start = next_ws;
            self.warm_start_pending_shift = self.warm_start.is_some();
        } else {
            self.warm_start = None;
            self.warm_start_pending_shift = false;
        }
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
    acc: &mut AsyncTrajectoryAccumulator,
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
            Some(idx) => downloaded[idx]
                .to_vec::<f32>()
                .map_err(err)?
                .into_iter()
                .enumerate()
                .map(|(branch, raw)| {
                    if !raw.is_finite() {
                        return Err(format!(
                            "plan: branch {branch} produced non-finite symlog reward ({raw})"
                        ));
                    }
                    let dec = symexp_f32(raw);
                    dec.is_finite()
                        .then_some(dec)
                        .ok_or_else(|| format!("plan: branch {branch} symexp({raw}) overflowed f32"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![0.0; n],
        };
        let (done_probs_f64, alive_probs_f64) = match spec.done_idx {
            Some(idx) => {
                let vals = downloaded[idx].to_vec::<f32>().map_err(err)?;
                let (mut dones, mut alives) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for (branch, &[l0, l1]) in vals.as_chunks::<2>().0.iter().enumerate() {
                    let (p_done, p_alive) = decode_done_alive_probs_f64(l0, l1).map_err(|_| {
                        format!("plan: branch {branch} produced non-finite done logits ({l0}, {l1})")
                    })?;
                    dones.push(p_done);
                    alives.push(p_alive);
                }
                (dones, alives)
            }
            None => (vec![0.0; n], vec![1.0; n]),
        };
        acc.accumulate_f64_probs(spec.rollout_step, &rewards, &done_probs_f64, &alive_probs_f64)?;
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
    let batch_size = engine.batch_size();
    let horizon = config.horizon;
    let repeat = config.action_repeat;
    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let chunk_len = chunk.len();
        let mut chunk_root = root_state.clone();
        if matches!(engine.noise_mode(), BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
            chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
        }
        engine.restore_state(chunk_root).map_err(err)?;

        const SCORE_FLUSH_SUBSTEPS: usize = 16;
        let flush_cap = (horizon * repeat).min(SCORE_FLUSH_SUBSTEPS);
        let mut specs = Vec::with_capacity(flush_cap);
        let mut tensors = Vec::with_capacity(flush_cap * 2);
        let mut acc = AsyncTrajectoryAccumulator::new(
            chunk_len,
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        );

        for h in 0..horizon {
            step_actions.clear();
            for seq in chunk {
                step_actions.push(seq[h].clone());
            }
            pad_actions(&mut step_actions, batch_size);
            for r in 0..repeat {
                let rollout_step = h * repeat + r;
                let step = engine.step_batch_latents(&step_actions).map_err(err)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
                specs.push(prepare_step_score_tensors(&step, chunk_len, rollout_step, &mut tensors)?);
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
    let num_actions = names.len();
    let horizon = config.horizon;
    let total_branches = checked_pow_usize(num_actions, horizon)
        .ok_or_else(|| format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))?;
    let mut sequences = Vec::with_capacity(total_branches);
    for idx in 0..total_branches {
        let mut seq = vec![Action::Discrete(0); horizon];
        let mut rem = idx;
        for step in (0..horizon).rev() {
            seq[step] = Action::Discrete((rem % num_actions) as u32);
            rem /= num_actions;
        }
        sequences.push(seq);
    }

    let eval = evaluate_trajectories_async(engine, root_state, &sequences, config, 0, gpu).await?;
    let (best_idx, &best_ret) = eval
        .returns
        .iter()
        .enumerate()
        .fold((0, &eval.returns[0]), |(bi, br), (i, r)| if r > br { (i, r) } else { (bi, br) });
    build_plan_result(
        sequences[best_idx].clone(),
        best_ret,
        eval.survivals[best_idx],
        total_branches,
        eval.imagined_steps,
    )
}

pub(super) fn build_plan_result(
    action_sequence: Vec<Action>,
    expected_return_f64: f64,
    survival_prob_f64: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
) -> Result<PlanResult, String> {
    let expected_return = expected_return_f64 as f32;
    if !expected_return.is_finite() {
        return Err(format!("plan: expected_return ({expected_return_f64}) is non-finite in f32"));
    }
    let survival_prob = survival_prob_f64.clamp(0.0, 1.0) as f32;
    if !survival_prob.is_finite() {
        return Err(format!("plan: survival_prob ({survival_prob_f64}) is non-finite in f32"));
    }
    Ok(PlanResult {
        best_action: action_sequence[0].clone(),
        action_sequence,
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    })
}

fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    (0..exp).try_fold(1usize, |acc, _| acc.checked_mul(base))
}

#[inline]
pub(super) fn midpoint_f32(lo: f32, hi: f32) -> f32 {
    (((f64::from(lo) + f64::from(hi)) * 0.5) as f32).clamp(lo, hi)
}

pub(super) fn midpoint_vec(dim: usize, low: &[f32], high: &[f32]) -> Vec<f32> {
    (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()
}

fn midpoint_action(action_space: &ActionSpace) -> Action {
    match action_space {
        ActionSpace::Discrete { .. } => Action::Discrete(0),
        ActionSpace::Continuous { dim, low, high, .. } => Action::Continuous(midpoint_vec(*dim, low, high)),
    }
}

pub(super) fn pad_actions(step_actions: &mut Vec<Action>, batch_size: usize) {
    if step_actions.len() < batch_size {
        let pad = step_actions[0].clone();
        step_actions.resize(batch_size, pad);
    }
}

pub(super) fn sorted_indices(returns: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..returns.len()).collect();
    order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
    order
}

#[inline]
pub(super) fn cmp_desc_f64(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

#[test]
fn survival_weighted_return_keeps_first_branch_on_native_tie() {
    let mut acc =
        AsyncTrajectoryAccumulator::from_initial(vec![0.0; 2], vec![0.2, 0.3], 0.99, 1.0, true).unwrap();
    acc.accumulate_f64_probs(1, &[1.0; 2], &[0.4, 0.6], &[0.6, 0.4]).unwrap();
    let scores = acc.returns_f64();
    assert_eq!(scores[0].to_bits(), scores[1].to_bits());
    assert_eq!(sorted_indices(scores), [0, 1]);
}
