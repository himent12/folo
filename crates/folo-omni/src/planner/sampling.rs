//! Sampling-based MPC optimization strategies (`Cem` and `Mppi`) with TD-MPC2 Policy-Guided
//! proposal trajectories and warm-start state shifting over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_world::{PlanResult, WorldValueHead};

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel};
use crate::error::Result;
use crate::rl::OmniActorCritic;

use super::OmniPlannerConfig;
use super::mixed::{RootPolicyCache, evaluate_mixed_omni_trajectories};
use super::objectives::ObjectAwareBranchScorer;
use super::scoring::{PolicyRolloutOutput, checked_f64_to_f32, evaluate_omni_trajectories};

#[derive(Debug, Clone)]
pub(crate) enum OmniWarmStart {
    Beam { nominal: Vec<Action> },
    CemDiscrete { probs: Vec<Vec<f32>> },
    CemContinuous { means: Vec<Vec<f32>> },
    MppiDiscrete { probs: Vec<Vec<f32>> },
    MppiContinuous { nominal: Vec<Vec<f32>> },
}

impl OmniWarmStart {
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Beam { nominal }, _) if !nominal.is_empty() => {
                nominal.rotate_left(1);
                if let Some(last) = nominal.last_mut() {
                    *last = match action_space {
                        ActionSpace::Discrete { .. } => Action::Discrete(0),
                        ActionSpace::Continuous { dim, low, high, .. } => {
                            Action::Continuous((0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect())
                        }
                    };
                }
            }
            (Self::CemDiscrete { probs } | Self::MppiDiscrete { probs }, ActionSpace::Discrete { names })
                if !probs.is_empty() =>
            {
                probs.rotate_left(1);
                if let Some(last) = probs.last_mut() {
                    *last = vec![1.0 / names.len() as f32; names.len()];
                }
            }
            (
                Self::CemContinuous { means: vecs } | Self::MppiContinuous { nominal: vecs },
                ActionSpace::Continuous { dim, low, high, .. },
            ) if !vecs.is_empty() => {
                vecs.rotate_left(1);
                if let Some(last) = vecs.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Beam { nominal } => nominal.clone(),
            Self::CemDiscrete { probs } | Self::MppiDiscrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::CemContinuous { means: vecs } | Self::MppiContinuous { nominal: vecs } => {
                vecs.iter().map(|m| Action::Continuous(m.clone())).collect()
            }
        }
    }
}

#[inline]
pub(crate) fn midpoint_f32(lo: f32, hi: f32) -> f32 {
    (0.5 * (f64::from(lo) + f64::from(hi))) as f32
}

#[inline]
pub(crate) fn cmp_desc_f64(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let u = rng.uniform(0.0, 1.0) as f64;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        cdf += f64::from(p.max(0.0));
        if u < cdf {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn argmax_prob(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &p)| if p > bv { (i, p) } else { (bi, bv) })
        .0
}

fn normalize_probs(probs: &mut [f32]) {
    let sum: f64 = probs.iter().map(|&p| f64::from(p.max(0.0))).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p = (f64::from(p.max(0.0)) / sum) as f32;
        }
    } else if !probs.is_empty() {
        probs.fill(1.0 / probs.len() as f32);
    }
}

fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let max_r = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let temp = f64::from(temperature);
    let mut weights: Vec<f64> = returns.iter().map(|&r| ((r - max_r) / temp).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        weights.fill(1.0 / returns.len() as f64);
    }
    weights
}

fn policy_proposal_count(num_samples: usize, fraction: f32, iter: usize, has_policy: bool) -> usize {
    if !has_policy || fraction <= 0.0 || num_samples == 0 {
        return 0;
    }
    if fraction >= 1.0 {
        return num_samples;
    }
    if num_samples == 1 {
        return usize::from(iter == 0);
    }
    if iter == 0 {
        ((num_samples as f32 * fraction).round() as usize).clamp(1, num_samples - 1)
    } else if num_samples <= 2 {
        0
    } else {
        ((num_samples as f32 * fraction * 0.5).round() as usize).clamp(1, num_samples - 2)
    }
}

fn init_discrete_probs(prev: Option<&[Vec<f32>]>, horizon: usize, num_actions: usize) -> Vec<Vec<f32>> {
    let uniform = 1.0 / num_actions as f32;
    match prev {
        Some(p) if p.len() == horizon && p.iter().all(|row| row.len() == num_actions) => {
            const EXPLORE_MIX: f32 = 0.15;
            p.iter()
                .map(|row| {
                    let mut m: Vec<f32> =
                        row.iter().map(|&v| (1.0 - EXPLORE_MIX) * v + EXPLORE_MIX * uniform).collect();
                    normalize_probs(&mut m);
                    m
                })
                .collect()
        }
        _ => vec![vec![uniform; num_actions]; horizon],
    }
}

fn init_continuous_means(
    prev: Option<&[Vec<f32>]>,
    horizon: usize,
    dim: usize,
    low: &[f32],
    high: &[f32],
) -> Vec<Vec<f32>> {
    match prev {
        Some(p) if p.len() == horizon && p.iter().all(|m| m.len() == dim) => {
            p.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    }
}

fn sample_discrete_exp(probs: &[Vec<f32>], n_exp: usize, rng: &mut Rng) -> Vec<Vec<Action>> {
    let mut seqs = Vec::with_capacity(n_exp);
    if n_exp > 0 {
        seqs.push(probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect());
        for _ in 1..n_exp {
            seqs.push(probs.iter().map(|p| Action::Discrete(sample_categorical(p, rng) as u32)).collect());
        }
    }
    seqs
}

fn sample_continuous_exp(
    means: &[Vec<f32>],
    std_at: impl Fn(usize, usize) -> f32,
    low: &[f32],
    high: &[f32],
    n_exp: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let dim = low.len();
    let mut seqs = Vec::with_capacity(n_exp);
    if n_exp > 0 {
        seqs.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
        for _ in 1..n_exp {
            seqs.push(
                means
                    .iter()
                    .enumerate()
                    .map(|(t, m)| {
                        Action::Continuous(
                            (0..dim)
                                .map(|d| {
                                    let v =
                                        f64::from(m[d]) + f64::from(std_at(t, d)) * f64::from(rng.normal());
                                    (v as f32).clamp(low[d], high[d])
                                })
                                .collect(),
                        )
                    })
                    .collect(),
            );
        }
    }
    seqs
}

struct SamplingRun {
    best_seq: Vec<Action>,
    best_return: f64,
    best_survival: f64,
    last_sequences: Vec<Vec<Action>>,
    last_returns: Vec<f64>,
    last_survivals: Vec<f64>,
    imagined_steps: usize,
    branches_evaluated: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_sampling_loop<M: OmniModel, S>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    keep_last: bool,
    state: &mut S,
    mut sample_exp: impl FnMut(&S, usize, usize, &mut Rng) -> Vec<Vec<Action>>,
    mut update_dist: impl FnMut(&mut S, usize, &[Vec<Action>], &[f64]),
) -> Result<SamplingRun> {
    let pcfg = &config.planner;
    let root_cache = if let Some(ac) = actor_critic
        && config.policy_prior_fraction > 0.0
        && root_state.broadcast_root
    {
        Some(RootPolicyCache::build(engine, root_state, action_space, ac)?)
    } else {
        None
    };

    let mut run = SamplingRun {
        best_seq: Vec::new(),
        best_return: f64::NEG_INFINITY,
        best_survival: 1.0,
        last_sequences: Vec::new(),
        last_returns: Vec::new(),
        last_survivals: Vec::new(),
        imagined_steps: 0,
        branches_evaluated: 0,
    };

    for iter in 0..pcfg.iterations {
        let n_pol = policy_proposal_count(
            pcfg.num_samples,
            config.policy_prior_fraction,
            iter,
            actor_critic.is_some(),
        );
        let n_exp = pcfg.num_samples.saturating_sub(n_pol);
        let exp_sequences = sample_exp(state, iter, n_exp, rng);

        let PolicyRolloutOutput { sequences, returns, survivals, imagined_steps: steps } =
            evaluate_mixed_omni_trajectories(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                root_cache.as_ref(),
                n_pol,
                exp_sequences,
                rng,
                iter as u64,
            )?;
        run.imagined_steps = run.imagined_steps.saturating_add(steps);
        run.branches_evaluated = run.branches_evaluated.saturating_add(sequences.len());

        let mut best_iter_idx: Option<usize> = None;
        for (idx, &ret) in returns.iter().enumerate() {
            let best_so_far = match best_iter_idx {
                Some(i) => returns[i],
                None => run.best_return,
            };
            if (run.best_seq.is_empty() && best_iter_idx.is_none()) || ret > best_so_far {
                best_iter_idx = Some(idx);
            }
        }
        if let Some(idx) = best_iter_idx {
            run.best_return = returns[idx];
            run.best_survival = survivals[idx];
            run.best_seq = sequences[idx].clone();
        }
        update_dist(state, iter, &sequences, &returns);
        if keep_last && iter + 1 == pcfg.iterations {
            run.last_sequences = sequences;
            run.last_returns = returns;
            run.last_survivals = survivals;
        }
    }
    Ok(run)
}

fn finalize_plan(
    label: &str,
    action_sequence: Vec<Action>,
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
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

/// Cross-Entropy Method (CEM) for discrete categorical or bounded continuous action spaces,
/// supporting TD-MPC2 policy-guided candidate proposals when `actor_critic` is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cem<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let (horizon, num_elites) = (pcfg.horizon, pcfg.num_elites);

    match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let prev = match warm_start {
                Some(OmniWarmStart::CemDiscrete { probs }) => Some(probs.as_slice()),
                _ => None,
            };
            let mut probs = init_discrete_probs(prev, horizon, num_actions);
            let run = run_sampling_loop(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                rng,
                false,
                &mut probs,
                |probs, _, n_exp, rng| sample_discrete_exp(probs, n_exp, rng),
                |probs, iter, sequences, returns| {
                    let mut order: Vec<usize> = (0..sequences.len()).collect();
                    order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
                    let alpha = 1.0 - pcfg.momentum;
                    let inv_elites = 1.0 / num_elites as f32;
                    let floor = if iter + 1 < pcfg.iterations { 0.15 * uniform } else { 1e-4 * uniform };
                    for t in 0..horizon {
                        let mut counts = vec![0.0f32; num_actions];
                        for &idx in &order[..num_elites] {
                            if let Action::Discrete(a) = sequences[idx][t] {
                                counts[a as usize] += inv_elites;
                            }
                        }
                        for a in 0..num_actions {
                            probs[t][a] = (pcfg.momentum * probs[t][a] + alpha * counts[a]).max(floor);
                        }
                        normalize_probs(&mut probs[t]);
                    }
                },
            )?;
            let res = finalize_plan(
                "Cem",
                run.best_seq,
                run.best_return,
                run.best_survival,
                run.branches_evaluated,
                run.imagined_steps,
            )?;
            Ok((res, OmniWarmStart::CemDiscrete { probs }))
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let prev = match warm_start {
                Some(OmniWarmStart::CemContinuous { means }) => Some(means.as_slice()),
                _ => None,
            };
            let mut state = (
                init_continuous_means(prev, horizon, dim, low, high),
                vec![vec![pcfg.init_std; dim]; horizon],
            );
            let run = run_sampling_loop(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                rng,
                false,
                &mut state,
                |(means, stds), _, n_exp, rng| {
                    sample_continuous_exp(means, |t, d| stds[t][d], low, high, n_exp, rng)
                },
                |(means, stds), _, sequences, returns| {
                    let mut order: Vec<usize> = (0..sequences.len()).collect();
                    order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
                    let (mom, alpha, inv_elites) =
                        (f64::from(pcfg.momentum), 1.0 - f64::from(pcfg.momentum), 1.0 / num_elites as f64);
                    for t in 0..horizon {
                        let mut e_mean = vec![0.0f64; dim];
                        for &idx in &order[..num_elites] {
                            if let Action::Continuous(ref vals) = sequences[idx][t] {
                                for d in 0..dim {
                                    e_mean[d] += f64::from(vals[d]) * inv_elites;
                                }
                            }
                        }
                        let mut e_var = vec![0.0f64; dim];
                        for &idx in &order[..num_elites] {
                            if let Action::Continuous(ref vals) = sequences[idx][t] {
                                for d in 0..dim {
                                    let diff = f64::from(vals[d]) - e_mean[d];
                                    e_var[d] += diff * diff * inv_elites;
                                }
                            }
                        }
                        for d in 0..dim {
                            means[t][d] = ((mom * f64::from(means[t][d]) + alpha * e_mean[d]) as f32)
                                .clamp(low[d], high[d]);
                            stds[t][d] = (mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt())
                                .clamp(f64::from(pcfg.min_std), f64::from(f32::MAX))
                                as f32;
                        }
                    }
                },
            )?;
            let res = finalize_plan(
                "Cem",
                run.best_seq,
                run.best_return,
                run.best_survival,
                run.branches_evaluated,
                run.imagined_steps,
            )?;
            Ok((res, OmniWarmStart::CemContinuous { means: state.0 }))
        }
    }
}

/// Model Predictive Path Integral (MPPI) with numerically stable `f64` softmax importance weighting
/// and optional TD-MPC2 policy-guided proposals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_mppi<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let horizon = pcfg.horizon;

    let (mut run, cand_seq, mut ws) = match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let prev = match warm_start {
                Some(OmniWarmStart::MppiDiscrete { probs }) => Some(probs.as_slice()),
                _ => None,
            };
            let mut probs = init_discrete_probs(prev, horizon, num_actions);
            let run = run_sampling_loop(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                rng,
                true,
                &mut probs,
                |probs, _, n_exp, rng| sample_discrete_exp(probs, n_exp, rng),
                |probs, iter, sequences, returns| {
                    let weights = softmax_importance_weights(returns, pcfg.temperature);
                    let floor = if iter + 1 < pcfg.iterations { 0.15 * uniform } else { 0.0 };
                    for t in 0..horizon {
                        let mut next_p = vec![0.0f64; num_actions];
                        for (b, seq) in sequences.iter().enumerate() {
                            if let Action::Discrete(a) = seq[t] {
                                next_p[a as usize] += weights[b];
                            }
                        }
                        for a in 0..num_actions {
                            probs[t][a] = (next_p[a] as f32).max(floor);
                        }
                        normalize_probs(&mut probs[t]);
                    }
                },
            )?;
            let mode_seq = probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect();
            (run, mode_seq, OmniWarmStart::MppiDiscrete { probs })
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let prev = match warm_start {
                Some(OmniWarmStart::MppiContinuous { nominal }) => Some(nominal.as_slice()),
                _ => None,
            };
            let mut nominal = init_continuous_means(prev, horizon, dim, low, high);
            let run = run_sampling_loop(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                rng,
                true,
                &mut nominal,
                |nominal, iter, n_exp, rng| {
                    let sigma = (pcfg.init_std * 0.7_f32.powi(iter as i32)).max(pcfg.min_std);
                    sample_continuous_exp(nominal, |_, _| sigma, low, high, n_exp, rng)
                },
                |nominal, _, sequences, returns| {
                    let weights = softmax_importance_weights(returns, pcfg.temperature);
                    for t in 0..horizon {
                        let mut next_u = vec![0.0f64; dim];
                        for (b, seq) in sequences.iter().enumerate() {
                            if let Action::Continuous(ref vals) = seq[t] {
                                for d in 0..dim {
                                    next_u[d] += weights[b] * f64::from(vals[d]);
                                }
                            }
                        }
                        for d in 0..dim {
                            nominal[t][d] = (next_u[d] as f32).clamp(low[d], high[d]);
                        }
                    }
                },
            )?;
            let synth_seq = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
            (run, synth_seq, OmniWarmStart::MppiContinuous { nominal })
        }
    };

    let (cand_ret, cand_surv) = if let Some(pos) = run.last_sequences.iter().position(|s| *s == cand_seq) {
        (run.last_returns[pos], run.last_survivals[pos])
    } else {
        let verify = evaluate_omni_trajectories(
            engine,
            root_state,
            std::slice::from_ref(&cand_seq),
            config,
            scorer,
            value_head,
            actor_critic,
            pcfg.iterations as u64,
        )?;
        run.imagined_steps = run.imagined_steps.saturating_add(verify.imagined_steps);
        run.branches_evaluated = run.branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };

    let (action_sequence, final_ret, final_surv) = if cand_ret >= run.best_return {
        (cand_seq, cand_ret, cand_surv)
    } else {
        if let OmniWarmStart::MppiContinuous { nominal } = &mut ws {
            let dim = nominal.first().map_or(0, Vec::len);
            *nominal = run
                .best_seq
                .iter()
                .map(|a| match a {
                    Action::Continuous(v) => v.clone(),
                    Action::Discrete(_) => vec![0.0; dim],
                })
                .collect();
        }
        (run.best_seq, run.best_return, run.best_survival)
    };
    let res = finalize_plan(
        "Mppi",
        action_sequence,
        final_ret,
        final_surv,
        run.branches_evaluated,
        run.imagined_steps,
    )?;
    Ok((res, ws))
}
