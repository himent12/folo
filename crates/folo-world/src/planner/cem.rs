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
use super::{PlanResult, PlannerConfig, PlannerKind, midpoint_f32, sample_categorical};

/// Warm-start distribution state persisted between consecutive CEM or MPPI planning calls.
#[derive(Debug, Clone)]
pub enum DistWarmStart {
    /// Per-step categorical probabilities `[horizon][num_actions]`.
    Discrete { probs: Vec<Vec<f32>> },
    /// Per-step continuous nominal / mean action vectors `[horizon][dim]`.
    Continuous { means: Vec<Vec<f32>> },
}

impl DistWarmStart {
    /// Shift horizon distribution forward by one macro-step (`step t <- step t+1`) and reset the
    /// newly exposed tail step `H - 1` to the uninformed prior.
    pub fn shift(&mut self, action_space: &ActionSpace) {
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
    pub fn nominal_sequence(&self) -> Vec<Action> {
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
    std_at: impl Fn(usize, usize) -> f32,
    low: &[f32],
    high: &[f32],
    num_samples: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let mut sequences = Vec::with_capacity(num_samples);
    // Sample 0 deterministically evaluates the current nominal/mean trajectory.
    sequences.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
    for _ in 1..num_samples {
        sequences.push(
            means
                .iter()
                .enumerate()
                .map(|(t, m_t)| {
                    Action::Continuous(
                        (0..low.len())
                            .map(|d| {
                                (f64::from(m_t[d]) + f64::from(std_at(t, d)) * f64::from(rng.normal())) as f32
                            })
                            .enumerate()
                            .map(|(d, v)| v.clamp(low[d], high[d]))
                            .collect(),
                    )
                })
                .collect(),
        );
    }
    sequences
}

/// Assemble a [`PlanResult`] from the winning action sequence and rollout summary.
#[doc(hidden)]
pub fn finalize_plan_result(
    action_sequence: Vec<Action>,
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
    label: &str,
) -> Result<PlanResult> {
    let expected_return = checked_f64_to_f32(ret, format_args!("{label} expected_return"))?;
    let survival_prob = checked_f64_to_f32(surv.clamp(0.0, 1.0), format_args!("{label} survival_prob"))?;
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
pub enum DistState {
    /// One categorical proposal distribution per horizon step.
    Discrete { probs: Vec<Vec<f32>>, num_actions: usize, uniform: f32 },
    /// Per-step means and CEM deviations. MPPI uses one noise scale for the entire round.
    Continuous { means: Vec<Vec<f32>>, stds: Vec<Vec<f32>>, dim: usize },
}

impl DistState {
    /// Initialize a distribution for an already validated CEM or MPPI configuration.
    pub fn from_prior(space: &ActionSpace, cfg: &PlannerConfig, prior: Option<&DistWarmStart>) -> Self {
        let init = (cfg.kind == PlannerKind::Cem).then_some(cfg.init_std);
        Self::new(space, cfg.horizon, init, prior)
    }

    /// Refit using complete trajectories and finite scores in evaluation order.
    /// Return the first highest-scoring sample so auxiliary scores use the same branch.
    pub fn refit(
        &mut self,
        space: &ActionSpace,
        cfg: &PlannerConfig,
        iter: usize,
        sequences: &[Vec<Action>],
        returns: &[f64],
    ) -> usize {
        let last = iter + 1 == cfg.iterations;
        if cfg.kind == PlannerKind::Mppi {
            self.update_mppi(space, sequences, returns, cfg.temperature, last)
        } else {
            let mut order: Vec<usize> = (0..sequences.len()).collect();
            order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
            let floor = if last { 1e-4 } else { 0.15 };
            self.update_elites(space, sequences, &order[..cfg.num_elites], cfg, floor);
            order[0]
        }
    }

    fn new(
        action_space: &ActionSpace,
        horizon: usize,
        init_std: Option<f32>,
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
                // MPPI has one noise scale for the whole round.
                stds: init_std.map_or_else(Vec::new, |s| vec![vec![s; *dim]; horizon]),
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
            (Self::Continuous { means, stds, .. }, ActionSpace::Continuous { low, high, .. }) => {
                sample_continuous_sequences(
                    means,
                    |t, d| sigma_override.unwrap_or_else(|| stds[t][d]),
                    low,
                    high,
                    num_samples,
                    rng,
                )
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

    /// Keep the fitted prior between planning calls, discarding scratch storage.
    pub fn into_warm_start(self) -> DistWarmStart {
        match self {
            Self::Discrete { probs, .. } => DistWarmStart::Discrete { probs },
            Self::Continuous { means, .. } => DistWarmStart::Continuous { means },
        }
    }

    // CEM accumulates a rounded f32 increment per elite. MPPI weights use f64.
    fn update_elites(
        &mut self,
        space: &ActionSpace,
        sequences: &[Vec<Action>],
        elites: &[usize],
        cfg: &PlannerConfig,
        floor_scale: f32,
    ) {
        let Self::Discrete { probs, num_actions, uniform } = self else {
            let inv = 1.0 / elites.len() as f64;
            return self.update_weighted(
                space,
                sequences,
                elites.iter().map(|&i| (i, inv)),
                floor_scale,
                Some(cfg),
            );
        };
        let inv = 1.0 / elites.len() as f32;
        let floor = floor_scale * *uniform;
        let mut counts = vec![0.0f32; *num_actions];
        for (t, row) in probs.iter_mut().enumerate() {
            counts.fill(0.0);
            for &i in elites {
                if let Action::Discrete(a) = sequences[i][t] {
                    counts[a as usize] += inv;
                }
            }
            for (p, &count) in row.iter_mut().zip(&counts) {
                *p = (cfg.momentum * *p + (1.0 - cfg.momentum) * count).max(floor);
            }
            normalize_probs(row);
        }
    }

    /// Fit MPPI's action distribution or CEM's continuous moments from borrowed weights.
    pub(super) fn update_weighted(
        &mut self,
        space: &ActionSpace,
        sequences: &[Vec<Action>],
        weighted: impl Iterator<Item = (usize, f64)> + Clone,
        floor_scale: f32,
        cem: Option<&PlannerConfig>,
    ) {
        match (self, space) {
            (Self::Discrete { probs, num_actions, uniform }, _) => {
                debug_assert!(cem.is_none());
                let floor = floor_scale * *uniform;
                let mut counts = vec![0.0f64; *num_actions];
                for (t, row) in probs.iter_mut().enumerate() {
                    counts.fill(0.0);
                    for (i, w) in weighted.clone() {
                        if let Action::Discrete(a) = sequences[i][t] {
                            counts[a as usize] += w;
                        }
                    }
                    for (p, &count) in row.iter_mut().zip(&counts) {
                        *p = (count as f32).max(floor);
                    }
                    normalize_probs(row);
                }
            }
            (Self::Continuous { means, stds, dim }, ActionSpace::Continuous { low, high, .. }) => {
                let mut mean = vec![0.0f64; *dim];
                let mut var = if cem.is_some() { vec![0.0f64; *dim] } else { Vec::new() };
                for (t, row) in means.iter_mut().enumerate() {
                    mean.fill(0.0);
                    for (i, w) in weighted.clone() {
                        if let Action::Continuous(ref vals) = sequences[i][t] {
                            for d in 0..*dim {
                                mean[d] += f64::from(vals[d]) * w;
                            }
                        }
                    }
                    if let Some(cfg) = cem {
                        var.fill(0.0);
                        for (i, w) in weighted.clone() {
                            if let Action::Continuous(ref vals) = sequences[i][t] {
                                for d in 0..*dim {
                                    let diff = f64::from(vals[d]) - mean[d];
                                    var[d] += diff * diff * w;
                                }
                            }
                        }
                        let mom = f64::from(cfg.momentum);
                        let alpha = 1.0 - mom;
                        for d in 0..*dim {
                            mean[d] = mom * f64::from(row[d]) + alpha * mean[d];
                            let std = mom * f64::from(stds[t][d]) + alpha * var[d].sqrt();
                            stds[t][d] = std.clamp(f64::from(cfg.min_std), f64::from(f32::MAX)) as f32;
                        }
                    }
                    for d in 0..*dim {
                        row[d] = (mean[d] as f32).clamp(low[d], high[d]);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

folo_data::data_structs! {
    /// Best verified trajectory and total work, before each runtime applies its result checks.
    @bare SamplingResult {
        pub seq: Vec<Action> => "Winning action sequence, with the first sample winning ties between samples.",
        pub ret: f64 => "Discounted return of this exact sequence.",
        pub surv: f64 => "Survival probability for the winning trajectory.",
        pub branches_evaluated: usize => "Number of evaluated trajectories, including any extra verification.",
        pub imagined_steps: usize => "Total imagined transitions.",
    }
}

/// Shared CEM and MPPI optimization state. The driver owns the engine and any readbacks.
pub struct SamplingSearch<'a> {
    space: &'a ActionSpace,
    cfg: &'a PlannerConfig,
    state: DistState,
    best: SamplingResult,
}

impl<'a> SamplingSearch<'a> {
    /// Start a search with a validated CEM or MPPI configuration and optional shifted prior.
    pub fn new(space: &'a ActionSpace, cfg: &'a PlannerConfig, prior: Option<&DistWarmStart>) -> Self {
        Self {
            space,
            cfg,
            state: DistState::from_prior(space, cfg, prior),
            best: SamplingResult {
                ret: f64::NEG_INFINITY,
                surv: 1.0,
                seq: Vec::new(),
                imagined_steps: 0,
                branches_evaluated: 0,
            },
        }
    }

    /// Sample the current distribution, always evaluating the mode first.
    pub fn sample(&self, iter: usize, rng: &mut Rng) -> Vec<Vec<Action>> {
        let cfg = self.cfg;
        let sigma = (cfg.kind == PlannerKind::Mppi)
            .then(|| (cfg.init_std * 0.7_f32.powi(iter as i32)).max(cfg.min_std));
        self.state.sample(self.space, cfg.num_samples, sigma, rng)
    }

    /// Fit one evaluated batch. On the last MPPI round, return the nominal sequence
    /// for separate verification only if it was absent from this batch.
    #[must_use = "an unsampled MPPI candidate needs verification before finishing"]
    pub fn record(
        &mut self,
        iter: usize,
        sequences: &[Vec<Action>],
        returns: &[f64],
        survivals: &[f64],
        imagined_steps: usize,
    ) -> Option<Vec<Action>> {
        let cfg = self.cfg;
        let idx = self.state.refit(self.space, cfg, iter, sequences, returns);
        let best = &mut self.best;
        best.imagined_steps = best.imagined_steps.saturating_add(imagined_steps);
        best.branches_evaluated = best.branches_evaluated.saturating_add(sequences.len());
        if best.seq.is_empty() || returns[idx] > best.ret {
            best.ret = returns[idx];
            best.surv = survivals[idx];
            best.seq = sequences[idx].clone();
        }
        if cfg.kind != PlannerKind::Mppi || iter + 1 != cfg.iterations {
            return None;
        }
        let candidate = self.state.nominal_sequence();
        let Some(i) = sequences.iter().position(|s| *s == candidate) else {
            return Some(candidate);
        };
        self.state.select_nominal(best, candidate, returns[i], survivals[i]);
        None
    }

    /// Score the extra trajectory requested by the last call to `record`.
    pub fn verify(&mut self, seq: Vec<Action>, ret: f64, surv: f64, imagined_steps: usize) {
        self.best.imagined_steps = self.best.imagined_steps.saturating_add(imagined_steps);
        self.best.branches_evaluated = self.best.branches_evaluated.saturating_add(1);
        self.state.select_nominal(&mut self.best, seq, ret, surv);
    }

    /// Return the winner and the fitted prior for the next search.
    pub fn finish(self) -> (SamplingResult, DistWarmStart) {
        (self.best, self.state.into_warm_start())
    }
}

/// Run synchronous CEM or MPPI, preserving the scorer across all iterations and verification.
pub(super) fn plan_sampling<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&DistWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, DistWarmStart)> {
    let mut search = SamplingSearch::new(action_space, config, warm_start);
    for iter in 0..config.iterations {
        let sequences = search.sample(iter, rng);
        let eval = evaluate_trajectories(
            engine,
            root_state,
            &sequences,
            config,
            iter as u64,
            scorer.as_deref_mut(),
        )?;
        if let Some(candidate) =
            search.record(iter, &sequences, &eval.returns, &eval.survivals, eval.imagined_steps)
        {
            let verify = evaluate_trajectories(
                engine,
                root_state,
                std::slice::from_ref(&candidate),
                config,
                config.iterations as u64,
                scorer.as_deref_mut(),
            )?;
            search.verify(candidate, verify.returns[0], verify.survivals[0], verify.imagined_steps);
        }
    }
    let (best, prior) = search.finish();
    let label = if config.kind == PlannerKind::Cem { "Cem" } else { "Mppi" };
    let result = finalize_plan_result(
        best.seq,
        best.ret,
        best.surv,
        best.branches_evaluated,
        best.imagined_steps,
        label,
    )?;
    Ok((result, prior))
}

pub(crate) fn argmax_prob(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &p)| if p > bv { (i, p) } else { (bi, bv) })
        .0
}

pub(crate) fn normalize_probs(probs: &mut [f32]) {
    let sum: f64 = probs.iter().map(|&p| f64::from(p.max(0.0))).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p = (f64::from(p.max(0.0)) / sum) as f32;
        }
    } else if !probs.is_empty() {
        probs.fill(1.0 / probs.len() as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mppi_verifies_new_means_and_warm_starts_from_the_winner() {
        let space =
            ActionSpace::Continuous { dim: 1, names: vec!["turn".into()], low: vec![-1.0], high: vec![1.0] };
        let cfg = PlannerConfig::mppi(1, 2, 1.0);
        let seq = |x| vec![Action::Continuous(vec![x])];
        for (score, winner, survival) in [(0.5, -1.0, 0.75), (1.0, 0.0, 0.25)] {
            let mut search = SamplingSearch::new(&space, &cfg, None);
            let candidate = search.record(0, &[seq(-1.0), seq(1.0)], &[1.0; 2], &[0.75, 0.5], 2).unwrap();
            assert_eq!(candidate, seq(0.0));
            search.verify(candidate, score, 0.25, 1);
            let (best, prior) = search.finish();
            assert_eq!(
                (best.ret, best.surv, best.branches_evaluated, best.imagined_steps),
                (1.0, survival, 3, 3)
            );
            assert_eq!(best.seq, seq(winner));
            assert_eq!(prior.nominal_sequence(), best.seq);
        }
        let mut search = SamplingSearch::new(&space, &cfg, None);
        assert!(search.record(0, &[seq(0.5), seq(0.5)], &[1.0; 2], &[0.5, 0.25], 2).is_none());
        let (best, _) = search.finish();
        assert_eq!((best.seq, best.surv, best.branches_evaluated), (seq(0.5), 0.5, 2));
    }

    #[test]
    fn cem_preserves_f32_elite_probabilities_and_floor_across_rounds() {
        let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] };
        let mut state = DistState::new(&space, 2, Some(0.5), None);
        let cfg = PlannerConfig { momentum: 0.1, ..PlannerConfig::cem(2, 10, 10, 2) };
        let sequences: Vec<_> = [0, 0, 0, 0, 0, 0, 0, 1, 1, 2]
            .into_iter()
            .map(|a| vec![Action::Discrete(a), Action::Discrete(2)])
            .collect();
        let elites: Vec<_> = (0..10).collect();
        // Bit patterns from the original CEM loop for a 7/2/1 split and a floored 0/0/10 split.
        let initial = [[0x3f29d037, 0x3e5a740c, 0x3dfc962f], [0x3d46318c, 0x3d46318c, 0x3f6739cf]];
        let final_round = [[0x3f3242e7, 0x3e4e2a52, 0x3dd19422], [0x3b9e8e09, 0x3b9e8e09, 0x3f7d85c8]];
        for (floor, expected) in [(0.15, initial), (1e-4, final_round)] {
            state.update_elites(&space, &sequences, &elites, &cfg, floor);
            let DistState::Discrete { probs, .. } = &state else { unreachable!() };
            assert_eq!(probs.len(), expected.len());
            for (row, want) in probs.iter().zip(expected) {
                assert!(row.iter().map(|p| p.to_bits()).eq(want));
            }
        }
    }
}
