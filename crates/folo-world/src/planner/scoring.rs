//! Discounted survival-weighted trajectory scoring, extensible [`BranchScorer`] hook, and shared
//! chunked batched trajectory evaluation over [`BatchedRolloutEngine`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`. Note that [`TrajectoryAccumulator::accumulate_step`]
//! performs synchronous readbacks of `step.reward_tensor` and `step.done_logits` (matching
//! [`BatchedRolloutStep::rewards`] / [`BatchedRolloutStep::done_probs`]), which work on native
//! CPU/GPU and `wasm32` CPU tensors; browser WebGPU callers should transfer those tensors
//! asynchronously via `folo_gpu::download_many_async` and pass the decoded slices to
//! [`TrajectoryAccumulator::accumulate_values`].

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::mix_seed;
use folo_data::world::Action;

use crate::batched_rollout::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep,
};
use crate::codec::tensor_to_cpu_f32;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::softmax_done_pair_f64;
use crate::symexp_f32;

use super::PlannerConfig;
use super::lanes::{can_pack, pack_step, unpack_lanes};

/// Per-step evaluation context passed to a custom [`BranchScorer`].
pub struct BranchScoreContext<'a> {
    /// Batched rollout output (`raw_latents`, optional `reward_tensor`, optional `done_logits`).
    pub step: &'a BatchedRolloutStep,
    /// Number of active candidate branches occupying slots `0..active_branches` (remaining slots in
    /// the engine's fixed batch are padding).
    pub active_branches: usize,
    /// 0-based macro-horizon index (`0..config.horizon`).
    pub horizon_step: usize,
    /// 0-based action-repeat sub-step (`0..config.action_repeat`).
    pub repeat_step: usize,
    /// 0-based global rollout transition index (`horizon_step * action_repeat + repeat_step`).
    pub rollout_step: usize,
    /// Actions applied to the active branches on this transition (`actions.len() == active_branches`).
    pub actions: &'a [Action],
    /// Model-predicted rewards for `0..active_branches` (`0.0` when the model has no reward head).
    pub model_rewards: &'a [f32],
    /// Model-predicted termination probabilities in `[0.0, 1.0]` for `0..active_branches` (`0.0`
    /// when the model has no done head).
    pub model_done_probs: &'a [f32],
}

/// Full-precision per-step scoring output returned by [`BranchScorer::score_step_f64`].
#[derive(Debug, Clone)]
pub struct StepScore {
    /// Per-branch immediate step rewards in `f64` (`len == active_branches`).
    pub rewards: Vec<f64>,
    /// Per-branch termination probabilities in `[0.0, 1.0]` (`len == active_branches`).
    pub done_probs: Vec<f64>,
    /// Per-branch continuation probabilities `1 - done_prob` in `[0.0, 1.0]` (`len == active_branches`).
    pub alive_probs: Vec<f64>,
    /// Optional per-branch terminal contribution (`discount * value_weight * V(s_H)`) in `f64`,
    /// accumulated at `gamma^rollout_step * S_{rollout_step + 1}`.
    pub terminal_bonus_survival_weighted: Option<Vec<f64>>,
    /// Optional per-branch unweighted terminal contribution (`discount * value_weight * V(s_H)`) in
    /// `f64`, accumulated at `gamma^rollout_step`.
    pub terminal_bonus_unweighted: Option<Vec<f64>>,
}

/// Optional custom per-step scoring hook for [`super::WorldPlanner`].
///
/// Enables heuristic rewards, latent goal-distance shaping, or custom terminal detection even on
/// world models trained without auxiliary reward/done heads. Any closure with matching signature
/// implements this trait automatically.
pub trait BranchScorer {
    /// Compute `(rewards, done_probs)` for the `ctx.active_branches` active trajectories.
    ///
    /// Both returned vectors must have length `ctx.active_branches` and contain only finite values
    /// (`done_probs` are clamped to `[0.0, 1.0]` by the accumulator).
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)>;

    /// Optional pre-flight check invoked by [`super::WorldPlanner`] before starting a rollout
    /// search so channel, device, horizon, or discount mismatches fail fast without wasting ODE
    /// steps.
    fn validate_for_rollout(
        &self,
        _latent_channels: usize,
        _context_len: usize,
        _device: Device,
        _config: &PlannerConfig,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional full-precision `f64` scoring hook used by [`TrajectoryAccumulator::accumulate_step`].
    ///
    /// Receives the model's full-precision `f64` `(done_probs, alive_probs)` and optional post-step
    /// rollout `context` (`[B, C_z * L, H_z, W_z]`, already clamped when pixel `clamp_output` is
    /// enabled). Default implementation delegates to [`Self::score_step`].
    fn score_step_f64(
        &mut self,
        ctx: &BranchScoreContext<'_>,
        _model_done_probs_f64: &[f64],
        _model_alive_probs_f64: &[f64],
        _post_context: Option<&Tensor>,
    ) -> Result<StepScore> {
        let active = ctx.active_branches;
        let (custom_rewards, custom_dones) = self.score_step(ctx)?;
        invalid_if!(
            custom_rewards.len() != active || custom_dones.len() != active,
            "BranchScorer::score_step returned ({}, {}) entries, expected ({active}, {active})",
            custom_rewards.len(),
            custom_dones.len()
        );
        let rewards = slice_f32_to_f64(&custom_rewards);
        let done_probs = slice_f32_to_f64(&custom_dones);
        let alive_probs = dones_to_alive_f64(&done_probs);
        Ok(StepScore {
            rewards,
            done_probs,
            alive_probs,
            terminal_bonus_survival_weighted: None,
            terminal_bonus_unweighted: None,
        })
    }
}

impl<F> BranchScorer for F
where
    F: FnMut(&BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)>,
{
    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        self(ctx)
    }
}

#[inline]
pub(crate) fn slice_f32_to_f64(vals: &[f32]) -> Vec<f64> {
    vals.iter().map(|&v| f64::from(v)).collect()
}

#[inline]
pub(crate) fn dones_to_alive_f64(dones: &[f64]) -> Vec<f64> {
    dones.iter().map(|&d| (1.0 - d.clamp(0.0, 1.0)).clamp(0.0, 1.0)).collect()
}

#[inline]
pub(crate) fn narrow_batch(t: &Tensor, batch: usize, active: usize) -> Result<Tensor> {
    Ok(if active == batch { t.clone() } else { t.narrow(0, 0, active)? })
}

/// Narrow a finite `f64` scalar to `f32`, returning [`WorldError::Invalid`] if the narrowed value
/// overflows to `±inf` or is `NaN`.
#[inline]
pub(crate) fn checked_f64_to_f32(val: f64, label: impl std::fmt::Display) -> Result<f32> {
    let f = val as f32;
    invalid_if!(!f.is_finite(), "{label} ({val}) is non-finite in f32");
    Ok(f)
}

/// Accumulates discounted, optionally survival-weighted returns across parallel candidate branches.
///
/// For each rollout transition `t` (`discount_pow = gamma^t`), each active branch `b` updates:
/// - When `survival_weighting == true`:
///   `return_b += gamma^t * (surv_b * reward_{b,t} - terminal_penalty * surv_b * done_prob_{b,t})`
/// - When `survival_weighting == false`:
///   `return_b += gamma^t * (reward_{b,t} - terminal_penalty * done_prob_{b,t})`
/// - Always: `surv_b *= 1.0 - done_prob_{b,t}.clamp(0.0, 1.0)`
#[derive(Debug, Clone)]
pub struct TrajectoryAccumulator {
    returns: Vec<f64>,
    survivals: Vec<f64>,
    discount: f64,
    terminal_penalty: f64,
    survival_weighting: bool,
}

impl TrajectoryAccumulator {
    /// Create an accumulator for `count` branches starting at `return = 0.0` and `survival = 1.0`.
    pub fn new(count: usize, discount: f32, terminal_penalty: f32, survival_weighting: bool) -> Self {
        Self {
            returns: vec![0.0; count],
            survivals: vec![1.0; count],
            discount: f64::from(discount),
            terminal_penalty: f64::from(terminal_penalty),
            survival_weighting,
        }
    }

    /// Create an accumulator initialised from existing `(returns, survivals)` (e.g. expanded beam
    /// children inheriting their parent beam's cumulative return and survival probability).
    pub fn from_initial(
        returns: Vec<f64>,
        survivals: Vec<f64>,
        discount: f32,
        terminal_penalty: f32,
        survival_weighting: bool,
    ) -> Result<Self> {
        invalid_if!(
            returns.len() != survivals.len(),
            "TrajectoryAccumulator::from_initial: returns len {} != survivals len {}",
            returns.len(),
            survivals.len()
        );
        Ok(Self {
            returns,
            survivals,
            discount: f64::from(discount),
            terminal_penalty: f64::from(terminal_penalty),
            survival_weighting,
        })
    }

    /// Accumulate one rollout step at 0-based `rollout_step` using per-branch `rewards` and
    /// `done_probs` (each of length `self.returns.len()`).
    ///
    /// Updates are atomic: if any branch has a non-finite input or overflows `f64`, no branch state
    /// is mutated.
    pub fn accumulate_values(
        &mut self,
        rollout_step: usize,
        rewards: &[f32],
        done_probs: &[f32],
    ) -> Result<()> {
        let n = self.returns.len();
        invalid_if!(
            rewards.len() != n || done_probs.len() != n,
            "TrajectoryAccumulator: expected {n} rewards and done_probs, got {} and {}",
            rewards.len(),
            done_probs.len()
        );
        let rew_f64 = slice_f32_to_f64(rewards);
        let done_f64 = slice_f32_to_f64(done_probs);
        let alive_f64 = dones_to_alive_f64(&done_f64);
        self.accumulate_f64_full(rollout_step, &rew_f64, &done_f64, &alive_f64, None, None)
    }

    /// Accumulate one rollout step from `f32` rewards and full-precision `f64` `(done_probs, alive_probs)`.
    #[doc(hidden)]
    pub fn accumulate_f64_probs(
        &mut self,
        rollout_step: usize,
        rewards: &[f32],
        done_probs: &[f64],
        alive_probs: &[f64],
    ) -> Result<()> {
        let rew_f64 = slice_f32_to_f64(rewards);
        self.accumulate_f64_full(rollout_step, &rew_f64, done_probs, alive_probs, None, None)
    }

    fn accumulate_f64_full(
        &mut self,
        rollout_step: usize,
        rewards: &[f64],
        done_probs: &[f64],
        alive_probs: &[f64],
        terminal_bonus_survival_weighted: Option<&[f64]>,
        terminal_bonus_unweighted: Option<&[f64]>,
    ) -> Result<()> {
        let n = self.returns.len();
        invalid_if!(
            rewards.len() != n || done_probs.len() != n || alive_probs.len() != n,
            "TrajectoryAccumulator: expected {n} rewards, done_probs, and alive_probs, got {}, {}, and {}",
            rewards.len(),
            done_probs.len(),
            alive_probs.len()
        );
        let bonuses = [
            (terminal_bonus_survival_weighted, true, "survival-weighted"),
            (terminal_bonus_unweighted, false, "unweighted"),
        ];
        for &(tb, _, kind) in &bonuses {
            if let Some(tb) = tb
                && tb.len() != n
            {
                return Err(WorldError::Invalid(format!(
                    "TrajectoryAccumulator: expected {n} {kind} terminal_bonus entries, got {}",
                    tb.len()
                )));
            }
        }
        let gamma_t = self.discount.powf(rollout_step as f64);
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);
        for b in 0..n {
            let (r, d_raw, a_raw) = (rewards[b], done_probs[b], alive_probs[b]);
            invalid_if!(
                !r.is_finite() || !d_raw.is_finite() || !a_raw.is_finite(),
                "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite reward ({r}) or done_prob ({d_raw})"
            );
            let d = d_raw.clamp(0.0, 1.0);
            let a = a_raw.clamp(0.0, 1.0);
            let s = self.survivals[b];
            let next_surv = (s * a).clamp(0.0, 1.0);
            let step_val = if self.survival_weighting {
                s * r - self.terminal_penalty * s * d
            } else {
                r - self.terminal_penalty * d
            };
            let mut term_val = 0.0f64;
            for &(tb, surv_weighted, kind) in &bonuses {
                if let Some(tb) = tb {
                    let bonus = tb[b];
                    invalid_if!(
                        !bonus.is_finite(),
                        "TrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite {kind} terminal bonus ({bonus})"
                    );
                    term_val += if surv_weighted { next_surv * bonus } else { bonus };
                }
            }
            let next_ret = self.returns[b] + gamma_t * step_val + gamma_t * term_val;
            invalid_if!(
                !next_ret.is_finite(),
                "TrajectoryAccumulator: branch {b} step {rollout_step} return overflowed to non-finite"
            );
            next_returns.push(next_ret);
            next_survivals.push(next_surv);
        }
        self.returns = next_returns;
        self.survivals = next_survivals;
        Ok(())
    }

    /// Extract rewards & done probabilities for slots `0..active_branches` from `step` (ignoring
    /// inactive padding lanes and falling back to `0.0` when heads are absent), invoke the optional
    /// [`BranchScorer`], and accumulate into `self`.
    ///
    /// Performs synchronous readbacks of `step.reward_tensor` and `step.done_logits` when present
    /// (native CPU/GPU and `wasm32` CPU; browser WebGPU callers should read those tensors
    /// asynchronously and call [`Self::accumulate_values`]).
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_step<'a>(
        &mut self,
        step: &BatchedRolloutStep,
        active_branches: usize,
        horizon_step: usize,
        repeat_step: usize,
        rollout_step: usize,
        actions: &[Action],
        scorer: Option<&mut (dyn BranchScorer + 'a)>,
    ) -> Result<()> {
        self.accumulate_step_with_context(
            step,
            None,
            active_branches,
            horizon_step,
            repeat_step,
            rollout_step,
            actions,
            scorer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_step_with_context<'a>(
        &mut self,
        step: &BatchedRolloutStep,
        post_context: Option<&Tensor>,
        active_branches: usize,
        horizon_step: usize,
        repeat_step: usize,
        rollout_step: usize,
        actions: &[Action],
        scorer: Option<&mut (dyn BranchScorer + 'a)>,
    ) -> Result<()> {
        invalid_if!(
            active_branches != self.returns.len(),
            "TrajectoryAccumulator::accumulate_step: active_branches ({active_branches}) != accumulator len ({})",
            self.returns.len()
        );
        invalid_if!(
            actions.len() < active_branches,
            "TrajectoryAccumulator::accumulate_step: actions len ({}) < active_branches ({active_branches})",
            actions.len()
        );
        let lanes: Vec<usize> = (0..active_branches).collect();
        let scores = extract_step_scores(step, &lanes)?;
        if let Some(scorer) = scorer {
            let model_dones_f32: Vec<f32> =
                scores.done_probs_f64.iter().map(|&p| (p as f32).clamp(0.0, 1.0)).collect();
            let ctx = BranchScoreContext {
                step,
                active_branches,
                horizon_step,
                repeat_step,
                rollout_step,
                actions: &actions[..active_branches],
                model_rewards: &scores.rewards,
                model_done_probs: &model_dones_f32,
            };
            let scored =
                scorer.score_step_f64(&ctx, &scores.done_probs_f64, &scores.alive_probs_f64, post_context)?;
            self.accumulate_f64_full(
                rollout_step,
                &scored.rewards,
                &scored.done_probs,
                &scored.alive_probs,
                scored.terminal_bonus_survival_weighted.as_deref(),
                scored.terminal_bonus_unweighted.as_deref(),
            )
        } else {
            let rew_f64 = slice_f32_to_f64(&scores.rewards);
            self.accumulate_f64_full(
                rollout_step,
                &rew_f64,
                &scores.done_probs_f64,
                &scores.alive_probs_f64,
                None,
                None,
            )
        }
    }

    /// Current cumulative returns in `f64`.
    pub fn returns_f64(&self) -> &[f64] {
        &self.returns
    }

    /// Current cumulative survival probabilities in `f64`.
    pub fn survivals_f64(&self) -> &[f64] {
        &self.survivals
    }

    /// Consume this accumulator and return full-precision `(returns, survivals)` in `f64`,
    /// validating that every entry is finite.
    pub(crate) fn finish_f64(self) -> Result<(Vec<f64>, Vec<f64>)> {
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            invalid_if!(
                !r.is_finite() || !s.is_finite(),
                "TrajectoryAccumulator::finish_f64: branch {b} return ({r}) or survival ({s}) is non-finite"
            );
        }
        Ok((self.returns, self.survivals))
    }

    /// Convert accumulated `(returns, survivals)` to `f32`, validating finiteness.
    pub fn finish(self) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut out_r = Vec::with_capacity(self.returns.len());
        let mut out_s = Vec::with_capacity(self.survivals.len());
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            let rf = checked_f64_to_f32(r, format_args!("TrajectoryAccumulator::finish branch {b} return"))?;
            let sf = checked_f64_to_f32(
                s.clamp(0.0, 1.0),
                format_args!("TrajectoryAccumulator::finish branch {b} survival"),
            )?;
            out_r.push(rf);
            out_s.push(sf);
        }
        Ok((out_r, out_s))
    }
}

pub(crate) struct ExtractedStepScores {
    pub rewards: Vec<f32>,
    pub done_probs_f64: Vec<f64>,
    pub alive_probs_f64: Vec<f64>,
}

/// Decode raw symlog reward predictions into finite `f32` rewards.
#[doc(hidden)]
pub fn decode_symlog_rewards(vals: &[f32], op: &str) -> Result<Vec<f32>> {
    vals.iter()
        .enumerate()
        .map(|(branch, &raw)| {
            invalid_if!(!raw.is_finite(), "{op}: branch {branch} produced non-finite symlog reward ({raw})");
            let dec = symexp_f32(raw);
            invalid_if!(!dec.is_finite(), "{op}: branch {branch} symexp({raw}) overflowed f32");
            Ok(dec)
        })
        .collect()
}

/// Decode `[N, 2]` done logits into full-precision `f64` `(P(done), P(alive))` vectors.
#[doc(hidden)]
pub fn decode_done_logits_f64(vals: &[f32], op: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = vals.len() / 2;
    let (mut dones, mut alives) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (branch, &[l0, l1]) in vals.as_chunks::<2>().0.iter().enumerate() {
        BatchedRolloutStep::check_done_pair(op, branch, l0, l1)?;
        let (p_done, p_alive) = softmax_done_pair_f64(l0, l1)?;
        dones.push(p_done);
        alives.push(p_alive);
    }
    Ok((dones, alives))
}

/// Derive a per-chunk root state with deterministic independent-noise seed mixing.
#[doc(hidden)]
pub fn chunk_root_state(
    root_state: &BatchedRolloutState,
    noise_mode: BatchedNoiseMode,
    iter_tag: u64,
    chunk_idx: usize,
) -> BatchedRolloutState {
    let mut chunk_root = root_state.clone();
    if matches!(noise_mode, BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
        chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
    }
    chunk_root
}

/// Number of leading lanes that hold a trajectory.
fn used_lanes(lanes: &[usize]) -> usize {
    lanes.iter().max().map_or(0, |last| last + 1)
}

/// Repeat the `N` values of each lane for every trajectory in it.
fn per_trajectory<const N: usize>(vals: &[f32], lanes: &[usize]) -> Vec<f32> {
    let vals = vals.as_chunks::<N>().0;
    lanes.iter().flat_map(|&lane| vals[lane]).collect()
}

/// Extract per-branch model rewards and full-precision `f64` `(P(done), P(running))` probabilities
/// for trajectories in `lanes`, slicing head tensors to the used lanes **before** decoding and
/// validating so inactive padding lanes cannot abort a valid search and small survival probabilities
/// (e.g. logits `[0, 20]`) are never cancelled to zero by `1.0 - (p_done as f32)`.
pub(crate) fn extract_step_scores(step: &BatchedRolloutStep, lanes: &[usize]) -> Result<ExtractedStepScores> {
    let (b, active_branches) = (step.batch_size(), used_lanes(lanes));
    invalid_if!(
        active_branches > b,
        "extract_step_scores: active_branches ({active_branches}) exceeds step batch_size ({b})"
    );
    if active_branches == 0 {
        return Ok(ExtractedStepScores {
            rewards: Vec::new(),
            done_probs_f64: Vec::new(),
            alive_probs_f64: Vec::new(),
        });
    }
    let rewards = match step.checked_reward_tensor("rewards")? {
        Some(t) => {
            let vals = tensor_to_cpu_f32(&narrow_batch(t, b, active_branches)?)?;
            decode_symlog_rewards(&per_trajectory::<1>(&vals, lanes), "rewards")?
        }
        None => vec![0.0; lanes.len()],
    };
    let (done_probs_f64, alive_probs_f64) = match step.checked_done_logits("done_probs")? {
        Some(t) => {
            let vals = tensor_to_cpu_f32(&narrow_batch(t, b, active_branches)?)?;
            decode_done_logits_f64(&per_trajectory::<2>(&vals, lanes), "done_probs")?
        }
        None => (vec![0.0; lanes.len()], vec![1.0; lanes.len()]),
    };
    Ok(ExtractedStepScores { rewards, done_probs_f64, alive_probs_f64 })
}

/// Full-precision `f64` scored trajectory evaluation outputs.
pub(crate) struct BatchEvalOutput {
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub imagined_steps: usize,
}

/// Bound retained GPU outputs independently of horizon and action repeat. Each entry
/// holds only two heads (at most 3 * batch_size floats), never frames or memory.
const SCORE_BATCH: usize = 16;

/// Scores up to the next planning decision (one candidate chunk or one beam expansion).
pub(super) struct RolloutScores<'a, 's> {
    acc: TrajectoryAccumulator,
    scorer: Option<&'a mut (dyn BranchScorer + 's)>,
    gpu: Option<folo_gpu::GpuContext>,
    pending: Vec<[Tensor; 2]>,
    /// Lanes of the trajectories in each pending step.
    lanes: Vec<Vec<usize>>,
    first_step: usize,
}

impl<'a, 's> RolloutScores<'a, 's> {
    pub(super) fn new<W: WorldModel>(
        engine: &BatchedRolloutEngine<W>,
        acc: TrajectoryAccumulator,
        scorer: Option<&'a mut (dyn BranchScorer + 's)>,
    ) -> Self {
        let device = engine.state().context.device();
        let gpu = if !cfg!(target_arch = "wasm32")
            && scorer.is_none()
            && device.is_gpu()
            && engine.model().supports_deferred_scoring()
            && engine.model().config().predict_reward_done
        {
            folo_gpu::context_for(device)
        } else {
            None
        };
        Self { acc, scorer, gpu, pending: Vec::new(), lanes: Vec::new(), first_step: 0 }
    }

    fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let gpu = self.gpu.as_ref().expect("queued GPU scores");
        let refs: Vec<_> = self.pending.as_flattened().iter().collect();
        let host = folo_gpu::download_many(gpu, &refs)?;
        self.pending.clear();
        let lanes = std::mem::take(&mut self.lanes);
        self.accumulate_pairs(host.as_chunks::<2>().0, &lanes)
    }

    fn accumulate_pairs(&mut self, host: &[[Tensor; 2]], lanes: &[Vec<usize>]) -> Result<()> {
        for (i, ([reward, done], lanes)) in host.iter().zip(lanes).enumerate() {
            let rewards = reward
                .with_f32_slice(|v| decode_symlog_rewards(&per_trajectory::<1>(v, lanes), "rewards"))??;
            let (dones, alive) = done
                .with_f32_slice(|v| decode_done_logits_f64(&per_trajectory::<2>(v, lanes), "done_probs"))??;
            self.acc.accumulate_f64_probs(self.first_step + i, &rewards, &dones, &alive)?;
        }
        Ok(())
    }

    /// Stage only standard head pairs. An unexpected schema takes the ordinary
    /// validation path, including its reward-before-logits error order.
    fn queue(&mut self, step: &BatchedRolloutStep, lanes: &[usize], rollout_step: usize) -> Result<bool> {
        let (Ok(Some(reward)), Ok(Some(done))) =
            (step.checked_reward_tensor("rewards"), step.checked_done_logits("done_probs"))
        else {
            return Ok(false);
        };
        let _ng = no_grad();
        let cast = |t: &Tensor| -> Result<Tensor> {
            Ok(narrow_batch(t, step.batch_size(), used_lanes(lanes))?.to_dtype(DType::F32)?)
        };
        if self.pending.is_empty() {
            self.first_step = rollout_step;
        }
        self.pending.push([cast(reward)?, cast(done)?]);
        self.lanes.push(lanes.to_vec());
        Ok(true)
    }

    /// Repeat one action per engine lane. `lanes[i]` is the lane of trajectory `i`.
    pub(super) fn rollout_repeat_steps<W: WorldModel>(
        &mut self,
        engine: &mut BatchedRolloutEngine<W>,
        step_actions: &[Action],
        lanes: &[usize],
        horizon_step: usize,
        repeat: usize,
        imagined_steps: &mut usize,
    ) -> Result<()> {
        let active = self.acc.returns.len();
        for r in 0..repeat {
            let rollout_step = horizon_step * repeat + r;
            let step = engine.step_batch_latents(step_actions);
            // Drain earlier predictions before propagating a later rollout or cast error.
            let queued = match &step {
                Ok(s) if self.gpu.is_some() => self.queue(s, lanes, rollout_step),
                _ => Ok(false),
            };
            if !matches!(queued, Ok(true))
                || self.pending.len() == SCORE_BATCH
                // Do not speculate across a caller-supplied counter's overflow boundary.
                || engine.state().step == u64::MAX
                || engine.state().rng_counter == u64::MAX
            {
                self.flush()?;
            }
            let step = step?;
            *imagined_steps = imagined_steps.saturating_add(active);
            if queued? {
                continue;
            }
            if self.scorer.is_none() {
                let s = extract_step_scores(&step, lanes)?;
                self.acc.accumulate_f64_probs(
                    rollout_step,
                    &s.rewards,
                    &s.done_probs_f64,
                    &s.alive_probs_f64,
                )?;
            } else {
                self.acc.accumulate_step_with_context(
                    &step,
                    Some(&engine.state().context),
                    active,
                    horizon_step,
                    r,
                    rollout_step,
                    step_actions,
                    self.scorer.as_deref_mut(),
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<(Vec<f64>, Vec<f64>)> {
        self.flush()?;
        self.acc.finish_f64()
    }
}

/// Repeat the first action to fill unused slots in a nonempty partial batch.
#[doc(hidden)]
#[inline]
pub fn pad_actions_to_batch(step_actions: &mut Vec<Action>, batch_size: usize) {
    if !step_actions.is_empty() && step_actions.len() < batch_size {
        step_actions.resize(batch_size, step_actions[0].clone());
    }
}

/// Evaluate `sequences` (each of length `config.horizon`) in chunks of `engine.batch_size()`
/// starting from `root_state`, using `step_batch_latents` (zero pixel/VAE decoding).
///
/// Under [`BatchedNoiseMode::Shared`] (CRN), every chunk restores the exact same `root_state`
/// `(seed, rng_counter)` so evaluation is mathematically invariant to `engine.batch_size()`.
/// Under [`BatchedNoiseMode::Independent`], each chunk receives a distinct deterministically mixed
/// seed so chunks do not duplicate independent noise realizations.
///
/// Trajectories that agree so far run in [one lane](super::lanes) if the model allows it.
pub(crate) fn evaluate_trajectories<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    sequences: &[Vec<Action>],
    config: &PlannerConfig,
    iter_tag: u64,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<BatchEvalOutput> {
    let total = sequences.len();
    let batch_size = engine.batch_size();
    let horizon = config.horizon;
    let repeat = config.action_repeat;
    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);
    let pack = can_pack(engine, scorer.is_some());
    let mut lanes = Vec::new();

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let chunk_len = chunk.len();
        engine.restore_state(chunk_root_state(root_state, engine.noise_mode(), iter_tag, chunk_idx))?;

        let acc = TrajectoryAccumulator::new(
            chunk_len,
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        );

        let mut scores = RolloutScores::new(engine, acc, scorer.as_deref_mut());
        lanes = (0..chunk_len).collect();
        for h in 0..horizon {
            step_actions.clear();
            if pack {
                pack_step(engine, chunk, h, &mut lanes, &mut step_actions)?;
            } else {
                step_actions.extend(chunk.iter().map(|seq| seq[h].clone()));
            }
            pad_actions_to_batch(&mut step_actions, engine.state().batch_size);
            scores.rollout_repeat_steps(engine, &step_actions, &lanes, h, repeat, &mut imagined_steps)?;
        }

        let (chunk_r, chunk_s) = scores.finish()?;
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
    }
    if pack && !lanes.is_empty() {
        unpack_lanes(engine, lanes)?;
    }

    Ok(BatchEvalOutput { returns, survivals, imagined_steps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FlowWorldModel, NativeSampler, OdeSolver, SampleConfig, VelocityOutput, WorldActionConfig,
        WorldModelConfig, WorldScale,
    };
    use folo_core::rng::Rng;
    use folo_nn::Module;

    crate::define_shared_world_model!(Shared);

    // Delegating the ODE sampler says nothing about storage in a single Euler forward.
    struct ReusedReward {
        inner: FlowWorldModel,
        scratch: Tensor,
    }

    impl Module for ReusedReward {
        fn visit_children(&self, visit: &mut dyn FnMut(&str, &dyn Module)) {
            visit("inner", &self.inner);
        }
    }

    impl WorldModel for ReusedReward {
        fn config(&self) -> &WorldModelConfig {
            self.inner.config()
        }

        fn native_sampler(&self) -> Option<NativeSampler<'_>> {
            self.inner.native_sampler()
        }

        fn predict_velocity(
            &self,
            x: &Tensor,
            context: &Tensor,
            t: &Tensor,
            tau: &Tensor,
            action: &Tensor,
        ) -> Result<VelocityOutput> {
            let mut out = self.inner.predict_velocity(x, context, t, tau, action)?;
            self.scratch.copy_from(out.reward.as_ref().unwrap())?;
            out.reward = Some(self.scratch.clone());
            Ok(out)
        }
    }

    #[test]
    fn shared_models_preserve_score_storage_contract() -> Result<()> {
        fn run(model: impl WorldModel, deferred: bool) -> Result<(Vec<f64>, Vec<f64>)> {
            assert!(model.native_sampler().is_some());
            assert_eq!(model.supports_deferred_scoring(), deferred);
            assert_eq!(model.supports_variable_batch(), deferred);
            let gpu = model.device().is_gpu();
            let mut engine = BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 2, 42)?;
            // Exercise the actual wrapper on every forward, even after plan warmup.
            engine.set_plans_enabled(false);
            let acc = TrajectoryAccumulator::new(2, 0.9, 0.25, true);
            let mut scores = RolloutScores::new(&engine, acc, None);
            let mut imagined = 0;
            for h in 0..=SCORE_BATCH {
                let actions = [Action::Discrete((h % 2) as u32), Action::Discrete(1)];
                scores.rollout_repeat_steps(&mut engine, &actions, &[0, 1], h, 1, &mut imagined)?;
                let expected = if deferred && gpu { (h + 1) % SCORE_BATCH } else { 0 };
                assert_eq!(scores.pending.len(), expected);
            }
            scores.finish()
        }

        let dev = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok())
            .unwrap_or(Device::Cpu);
        let make = || -> Result<FlowWorldModel> {
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [8, 8],
                1,
                WorldActionConfig::Discrete { num_actions: 2 },
            )
            .with_reward_done(true);
            let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(9))?;
            model.to_device(dev)?;
            Ok(model)
        };
        let buffered = ReusedReward { inner: make()?, scratch: Tensor::zeros_with([2, 1], DType::F32, dev)? };
        assert_eq!(run(Shared::new(make()?), true)?, run(Shared::new(buffered), false)?);
        Ok(())
    }

    // Exercise the same narrowing, conversion and ordered decode on CPU-only CI.
    #[test]
    fn queued_scores_ignore_padding_and_preserve_tails_and_first_error() -> Result<()> {
        let step = |reward: f32, logit: f32| -> Result<BatchedRolloutStep> {
            Ok(BatchedRolloutStep {
                frames: None,
                raw_latents: Tensor::zeros([3, 1, 1, 1]),
                reward_tensor: Some(
                    Tensor::from_vec(vec![reward, -0.5, f32::NAN], [3])?.to_dtype(DType::F16)?,
                ),
                done_logits: Some(Tensor::from_vec(vec![0., logit, 20., 0., f32::INFINITY, 0.], [3, 2])?),
                step: 1,
            })
        };
        let mut direct = TrajectoryAccumulator::new(2, 0.8, 0.25, true);
        let mut scores = RolloutScores {
            acc: direct.clone(),
            scorer: None,
            gpu: None,
            pending: Vec::new(),
            lanes: Vec::new(),
            first_step: 0,
        };
        for (i, s) in [step(0.25, 40.)?, step(-1., -20.)?].iter().enumerate() {
            assert!(scores.queue(s, &[0, 1], 7 + i)?);
            direct.accumulate_step(
                s,
                2,
                7 + i,
                0,
                7 + i,
                &[Action::Discrete(0), Action::Discrete(1)],
                None,
            )?;
        }
        assert!(scores.queue(&step(100., 0.)?, &[0, 1], 9)?);
        assert!(scores.queue(&step(0., f32::NAN)?, &[0, 1], 10)?);
        let pairs = std::mem::take(&mut scores.pending);
        let lanes = std::mem::take(&mut scores.lanes);
        let err = scores.accumulate_pairs(&pairs, &lanes).unwrap_err();
        assert!(err.to_string().contains("symexp(100)"), "{err}");
        assert_eq!(scores.acc.returns, direct.returns);
        assert_eq!(scores.acc.survivals, direct.survivals);
        assert!(scores.acc.survivals[0] > 0. && scores.acc.survivals[0] < f64::EPSILON);
        let err = scores.accumulate_pairs(&pairs[3..], &lanes[3..]).unwrap_err();
        assert!(err.to_string().contains("non-finite logits"), "{err}");
        Ok(())
    }
}
