//! Cross-Entropy Method (CEM) trajectory optimization planner ([`super::PlannerKind::Cem`]) plus
//! shared discrete/continuous distribution warm-start and sampling helpers reused by MPPI.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;

use super::beam::cmp_desc_f64;
use super::scoring::{BranchScorer, checked_f64_to_f32, evaluate_trajectories};
use super::{PlanResult, PlannerConfig, midpoint_f32, sample_categorical};

/// Warm-start distribution state persisted between consecutive CEM or MPPI planning calls.
#[derive(Debug, Clone)]
pub(crate) enum DistWarmStart {
    /// Per-step categorical probabilities `[horizon][num_actions]`.
    Discrete { probs: Vec<Vec<f32>> },
    /// Per-step continuous nominal / mean action vectors `[horizon][dim]`.
    Continuous { means: Vec<Vec<f32>> },
}

impl DistWarmStart {
    /// Shift horizon distribution forward by one macro-step (`step t <- step t+1`) and reset the
    /// newly exposed tail step `H - 1` to the uninformed prior.
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Discrete { probs }, ActionSpace::Discrete { names }) if !probs.is_empty() => {
                probs.rotate_left(1);
                let uniform = 1.0 / names.len() as f32;
                if let Some(last) = probs.last_mut() {
                    *last = vec![uniform; names.len()];
                }
            }
            (Self::Continuous { means }, ActionSpace::Continuous { dim, low, high, .. })
                if !means.is_empty() =>
            {
                means.rotate_left(1);
                if let Some(last) = means.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    /// Extract the greedy mode / nominal action sequence from the stored distribution.
    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { means } => means.iter().map(|m| Action::Continuous(m.clone())).collect(),
        }
    }
}

pub(crate) fn init_discrete_probs(
    horizon: usize,
    num_actions: usize,
    warm_start: Option<&DistWarmStart>,
) -> Vec<Vec<f32>> {
    let uniform = 1.0 / num_actions as f32;
    match warm_start {
        Some(DistWarmStart::Discrete { probs: prev })
            if prev.len() == horizon && prev.iter().all(|p| p.len() == num_actions) =>
        {
            const EXPLORE_MIX: f32 = 0.15;
            prev.iter()
                .map(|p| {
                    let mut mixed: Vec<f32> =
                        p.iter().map(|&v| (1.0 - EXPLORE_MIX) * v + EXPLORE_MIX * uniform).collect();
                    normalize_probs(&mut mixed);
                    mixed
                })
                .collect()
        }
        _ => vec![vec![uniform; num_actions]; horizon],
    }
}

pub(crate) fn init_continuous_means(
    horizon: usize,
    dim: usize,
    low: &[f32],
    high: &[f32],
    warm_start: Option<&DistWarmStart>,
) -> Vec<Vec<f32>> {
    match warm_start {
        Some(DistWarmStart::Continuous { means: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    }
}

pub(crate) fn sample_discrete_sequences(
    probs: &[Vec<f32>],
    num_samples: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let mut sequences = Vec::with_capacity(num_samples);
    // Sample 0 deterministically evaluates the current distribution mode (elitist safeguard).
    sequences.push(probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect());
    for _ in 1..num_samples {
        sequences.push(probs.iter().map(|p| Action::Discrete(sample_categorical(p, rng) as u32)).collect());
    }
    sequences
}

pub(crate) fn sample_continuous_sequences(
    means: &[Vec<f32>],
    stds: &[Vec<f32>],
    low: &[f32],
    high: &[f32],
    num_samples: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let dim = low.len();
    let mut sequences = Vec::with_capacity(num_samples);
    // Sample 0 deterministically evaluates the current nominal/mean trajectory.
    sequences.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
    for _ in 1..num_samples {
        let mut seq = Vec::with_capacity(means.len());
        for (m_t, s_t) in means.iter().zip(stds) {
            let mut vals = Vec::with_capacity(dim);
            for d in 0..dim {
                let v = f64::from(m_t[d]) + f64::from(s_t[d]) * f64::from(rng.normal());
                vals.push((v as f32).clamp(low[d], high[d]));
            }
            seq.push(Action::Continuous(vals));
        }
        sequences.push(seq);
    }
    sequences
}

pub(crate) fn finalize_plan_result(
    action_sequence: Vec<Action>,
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
    label: &str,
) -> Result<PlanResult> {
    let expected_return = checked_f64_to_f32(ret, &format!("{label} expected_return"))?;
    let survival_prob = checked_f64_to_f32(surv.clamp(0.0, 1.0), &format!("{label} survival_prob"))?;
    Ok(PlanResult {
        best_action: action_sequence[0].clone(),
        action_sequence,
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    })
}

/// Shared discrete/continuous optimization distribution state for CEM and MPPI.
pub(crate) enum DistState {
    Discrete { probs: Vec<Vec<f32>>, num_actions: usize, uniform: f32 },
    Continuous { means: Vec<Vec<f32>>, stds: Vec<Vec<f32>>, dim: usize },
}

impl DistState {
    pub(crate) fn new(
        action_space: &ActionSpace,
        horizon: usize,
        init_std: f32,
        warm_start: Option<&DistWarmStart>,
    ) -> Self {
        match action_space {
            ActionSpace::Discrete { names } => Self::Discrete {
                probs: init_discrete_probs(horizon, names.len(), warm_start),
                num_actions: names.len(),
                uniform: 1.0 / names.len() as f32,
            },
            ActionSpace::Continuous { dim, low, high, .. } => Self::Continuous {
                means: init_continuous_means(horizon, *dim, low, high, warm_start),
                stds: vec![vec![init_std; *dim]; horizon],
                dim: *dim,
            },
        }
    }

    pub(crate) fn sample(
        &self,
        action_space: &ActionSpace,
        num_samples: usize,
        sigma_override: Option<f32>,
        rng: &mut Rng,
    ) -> Vec<Vec<Action>> {
        match (self, action_space) {
            (Self::Discrete { probs, .. }, _) => sample_discrete_sequences(probs, num_samples, rng),
            (Self::Continuous { means, stds, dim }, ActionSpace::Continuous { low, high, .. }) => {
                if let Some(sigma) = sigma_override {
                    let s = vec![vec![sigma; *dim]; means.len()];
                    sample_continuous_sequences(means, &s, low, high, num_samples, rng)
                } else {
                    sample_continuous_sequences(means, stds, low, high, num_samples, rng)
                }
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs, .. } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { means, .. } => means.iter().map(|m| Action::Continuous(m.clone())).collect(),
        }
    }

    pub(crate) fn into_warm_start(self) -> DistWarmStart {
        match self {
            Self::Discrete { probs, .. } => DistWarmStart::Discrete { probs },
            Self::Continuous { means, .. } => DistWarmStart::Continuous { means },
        }
    }

    /// Update discrete categorical probabilities or continuous Gaussian parameters from weighted
    /// trajectory indices `(seq_idx, weight)` (`sum(weights) == 1.0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_weighted(
        &mut self,
        action_space: &ActionSpace,
        sequences: &[Vec<Action>],
        weighted: &[(usize, f64)],
        momentum: f32,
        min_std: f32,
        floor_scale: f32,
        update_std: bool,
    ) {
        match (self, action_space) {
            (Self::Discrete { probs, num_actions, uniform }, _) => {
                let mom = f64::from(momentum);
                let alpha = 1.0 - mom;
                let floor = floor_scale * *uniform;
                for (t, p_t) in probs.iter_mut().enumerate() {
                    let mut counts = vec![0.0f64; *num_actions];
                    for &(idx, w) in weighted {
                        if let Action::Discrete(a) = sequences[idx][t] {
                            counts[a as usize] += w;
                        }
                    }
                    for a in 0..*num_actions {
                        let blended = if momentum == 0.0 {
                            counts[a] as f32
                        } else {
                            (mom * f64::from(p_t[a]) + alpha * counts[a]) as f32
                        };
                        p_t[a] = blended.max(floor);
                    }
                    normalize_probs(p_t);
                }
            }
            (Self::Continuous { means, stds, dim }, ActionSpace::Continuous { low, high, .. }) => {
                let mom = f64::from(momentum);
                let alpha = 1.0 - mom;
                for t in 0..means.len() {
                    let mut e_mean = vec![0.0f64; *dim];
                    for &(idx, w) in weighted {
                        if let Action::Continuous(ref vals) = sequences[idx][t] {
                            for d in 0..*dim {
                                e_mean[d] += w * f64::from(vals[d]);
                            }
                        }
                    }
                    if update_std {
                        let mut e_var = vec![0.0f64; *dim];
                        for &(idx, w) in weighted {
                            if let Action::Continuous(ref vals) = sequences[idx][t] {
                                for d in 0..*dim {
                                    let diff = f64::from(vals[d]) - e_mean[d];
                                    e_var[d] += w * diff * diff;
                                }
                            }
                        }
                        for d in 0..*dim {
                            let updated_std = mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt();
                            stds[t][d] = updated_std.clamp(f64::from(min_std), f64::from(f32::MAX)) as f32;
                        }
                    }
                    for d in 0..*dim {
                        let updated_mean = if momentum == 0.0 {
                            e_mean[d]
                        } else {
                            mom * f64::from(means[t][d]) + alpha * e_mean[d]
                        };
                        means[t][d] = (updated_mean as f32).clamp(low[d], high[d]);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

pub(crate) struct BestTracker {
    pub ret: f64,
    pub surv: f64,
    pub seq: Vec<Action>,
    pub imagined_steps: usize,
    pub branches_evaluated: usize,
}

impl BestTracker {
    pub(crate) fn new() -> Self {
        Self { ret: f64::NEG_INFINITY, surv: 1.0, seq: Vec::new(), imagined_steps: 0, branches_evaluated: 0 }
    }

    pub(crate) fn consider(&mut self, ret: f64, surv: f64, seq: &[Action]) {
        if self.seq.is_empty() || ret > self.ret {
            self.ret = ret;
            self.surv = surv;
            self.seq = seq.to_vec();
        }
    }
}

pub(crate) struct DistRunOutput {
    pub state: DistState,
    pub best: BestTracker,
    pub last_sequences: Vec<Vec<Action>>,
    pub last_returns: Vec<f64>,
    pub last_survivals: Vec<f64>,
}

/// Shared iterative distribution-optimization driver for CEM and MPPI.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dist_iterations<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&DistWarmStart>,
    scorer: &mut Option<&mut (dyn BranchScorer + 'a)>,
    mut on_iter: impl FnMut(usize, &[f64], &mut DistState, &[Vec<Action>]),
    use_sigma_decay: bool,
) -> Result<DistRunOutput> {
    let num_samples = config.num_samples;
    let mut state = DistState::new(action_space, config.horizon, config.init_std, warm_start);
    let mut best = BestTracker::new();
    let (mut last_sequences, mut last_returns, mut last_survivals) = (Vec::new(), Vec::new(), Vec::new());

    for iter in 0..config.iterations {
        let sigma =
            use_sigma_decay.then(|| (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std));
        let sequences = state.sample(action_space, num_samples, sigma, rng);
        let eval = evaluate_trajectories(
            engine,
            root_state,
            &sequences,
            config,
            iter as u64,
            scorer.as_deref_mut(),
        )?;
        best.imagined_steps = best.imagined_steps.saturating_add(eval.imagined_steps);
        best.branches_evaluated = best.branches_evaluated.saturating_add(num_samples);
        for (idx, &ret) in eval.returns.iter().enumerate() {
            best.consider(ret, eval.survivals[idx], &sequences[idx]);
        }
        on_iter(iter, &eval.returns, &mut state, &sequences);
        if iter + 1 == config.iterations {
            last_sequences = sequences;
            last_returns = eval.returns;
            last_survivals = eval.survivals;
        }
    }
    Ok(DistRunOutput { state, best, last_sequences, last_returns, last_survivals })
}

/// Run Cross-Entropy Method trajectory optimization over `config.iterations` rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cem<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&DistWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, DistWarmStart)> {
    let DistRunOutput { state, best, .. } = run_dist_iterations(
        engine,
        root_state,
        action_space,
        config,
        rng,
        warm_start,
        &mut scorer,
        |iter, returns, state, sequences| {
            let mut order: Vec<usize> = (0..config.num_samples).collect();
            order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
            let inv = 1.0 / config.num_elites as f64;
            let weighted: Vec<(usize, f64)> = order[..config.num_elites].iter().map(|&i| (i, inv)).collect();
            let floor = if iter + 1 < config.iterations { 0.15 } else { 1e-4 };
            state.update_weighted(
                action_space,
                sequences,
                &weighted,
                config.momentum,
                config.min_std,
                floor,
                true,
            );
        },
        false,
    )?;
    let result = finalize_plan_result(
        best.seq,
        best.ret,
        best.surv,
        best.branches_evaluated,
        best.imagined_steps,
        "Cem",
    )?;
    Ok((result, state.into_warm_start()))
}

pub(crate) fn argmax_prob(probs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_v {
            best_v = p;
            best = i;
        }
    }
    best
}

pub(crate) fn normalize_probs(probs: &mut [f32]) {
    let sum: f64 = probs.iter().map(|&p| f64::from(p.max(0.0))).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p = (f64::from(p.max(0.0)) / sum) as f32;
        }
    } else if !probs.is_empty() {
        let u = 1.0 / probs.len() as f32;
        probs.fill(u);
    }
}
