//! Async WebGPU-safe CEM and MPPI trajectory optimization planners over [`BatchedWorldEngine`].

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{BatchedRolloutState, PlanResult, PlannerConfig};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{
    AsyncEvalOut, AsyncWarmStart, build_plan_result, cmp_desc_f64, evaluate_trajectories_async, midpoint_f32,
};

struct BestTracker {
    ret: f64,
    surv: f64,
    seq: Vec<Action>,
    imagined_steps: usize,
    branches_evaluated: usize,
}

impl BestTracker {
    fn new() -> Self {
        Self { ret: f64::NEG_INFINITY, surv: 1.0, seq: Vec::new(), imagined_steps: 0, branches_evaluated: 0 }
    }

    fn record_eval(&mut self, sequences: &[Vec<Action>], eval: &AsyncEvalOut) {
        self.imagined_steps = self.imagined_steps.saturating_add(eval.imagined_steps);
        self.branches_evaluated = self.branches_evaluated.saturating_add(sequences.len());
        for (idx, &ret) in eval.returns.iter().enumerate() {
            if self.seq.is_empty() || cmp_desc_f64(ret, self.ret) == std::cmp::Ordering::Less {
                self.ret = ret;
                self.surv = eval.survivals[idx];
                self.seq = sequences[idx].clone();
            }
        }
    }
}

fn init_discrete_probs(prev: Option<&[Vec<f32>]>, horizon: usize, num_actions: usize) -> Vec<Vec<f32>> {
    let uniform = 1.0 / num_actions as f32;
    match prev {
        Some(p) if p.len() == horizon && p.iter().all(|row| row.len() == num_actions) => p
            .iter()
            .map(|row| {
                let mut mixed: Vec<f32> = row.iter().map(|&v| 0.85 * v + 0.15 * uniform).collect();
                normalize_probs(&mut mixed);
                mixed
            })
            .collect(),
        _ => vec![vec![uniform; num_actions]; horizon],
    }
}

fn init_continuous_seq(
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

fn sample_discrete_sequences(probs: &[Vec<f32>], num_samples: usize, rng: &mut Rng) -> Vec<Vec<Action>> {
    let mut sequences = Vec::with_capacity(num_samples);
    sequences.push(probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect());
    for _ in 1..num_samples {
        sequences.push(probs.iter().map(|p| Action::Discrete(sample_categorical(p, rng) as u32)).collect());
    }
    sequences
}

fn sample_continuous_sequences(
    center: &[Vec<f32>],
    std_at: impl Fn(usize, usize) -> f32,
    num_samples: usize,
    dim: usize,
    low: &[f32],
    high: &[f32],
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let mut sequences = Vec::with_capacity(num_samples);
    sequences.push(center.iter().map(|m| Action::Continuous(m.clone())).collect());
    for _ in 1..num_samples {
        let mut seq = Vec::with_capacity(center.len());
        for (t, mean_t) in center.iter().enumerate() {
            let vals = (0..dim)
                .map(|d| {
                    let v = f64::from(mean_t[d]) + f64::from(std_at(t, d)) * f64::from(rng.normal());
                    (v as f32).clamp(low[d], high[d])
                })
                .collect();
            seq.push(Action::Continuous(vals));
        }
        sequences.push(seq);
    }
    sequences
}

#[allow(clippy::too_many_arguments)]
async fn verify_mppi_candidate(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    candidate: &[Action],
    last_sequences: &[Vec<Action>],
    last_returns: &[f64],
    last_survivals: &[f64],
    config: &PlannerConfig,
    gpu: Option<&GpuContext>,
    tracker: &mut BestTracker,
) -> Result<(f64, f64), String> {
    if let Some(pos) = last_sequences.iter().position(|s| s.as_slice() == candidate) {
        return Ok((last_returns[pos], last_survivals[pos]));
    }
    let seq_owned = candidate.to_vec();
    let verify = evaluate_trajectories_async(
        engine,
        root_state,
        std::slice::from_ref(&seq_owned),
        config,
        config.iterations as u64,
        gpu,
    )
    .await?;
    tracker.imagined_steps = tracker.imagined_steps.saturating_add(verify.imagined_steps);
    tracker.branches_evaluated = tracker.branches_evaluated.saturating_add(1);
    Ok((verify.returns[0], verify.survivals[0]))
}

fn sorted_indices(returns: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..returns.len()).collect();
    order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));
    order
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn plan_cem_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&AsyncWarmStart>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Option<AsyncWarmStart>), String> {
    let (horizon, num_samples, num_elites) = (config.horizon, config.num_samples, config.num_elites);
    let mut tracker = BestTracker::new();

    match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let prev = match warm_start {
                Some(AsyncWarmStart::CemDiscrete { probs }) => Some(probs.as_slice()),
                _ => None,
            };
            let mut probs = init_discrete_probs(prev, horizon, num_actions);

            for iter in 0..config.iterations {
                let sequences = sample_discrete_sequences(&probs, num_samples, rng);
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                tracker.record_eval(&sequences, &eval);
                let order = sorted_indices(&eval.returns);

                let (alpha, inv_elites) = (1.0 - config.momentum, 1.0 / num_elites as f32);
                let floor = if iter + 1 < config.iterations { 0.15 * uniform } else { 1e-4 * uniform };
                for t in 0..horizon {
                    let mut counts = vec![0.0f32; num_actions];
                    for &idx in &order[..num_elites] {
                        if let Action::Discrete(a) = sequences[idx][t] {
                            counts[a as usize] += inv_elites;
                        }
                    }
                    for a in 0..num_actions {
                        probs[t][a] = (config.momentum * probs[t][a] + alpha * counts[a]).max(floor);
                    }
                    normalize_probs(&mut probs[t]);
                }
            }
            let res = build_plan_result(
                tracker.seq,
                tracker.ret,
                tracker.surv,
                tracker.branches_evaluated,
                tracker.imagined_steps,
            )?;
            Ok((res, Some(AsyncWarmStart::CemDiscrete { probs })))
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let prev = match warm_start {
                Some(AsyncWarmStart::CemContinuous { means }) => Some(means.as_slice()),
                _ => None,
            };
            let mut means = init_continuous_seq(prev, horizon, dim, low, high);
            let mut stds = vec![vec![config.init_std; dim]; horizon];

            for iter in 0..config.iterations {
                let sequences =
                    sample_continuous_sequences(&means, |t, d| stds[t][d], num_samples, dim, low, high, rng);
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                tracker.record_eval(&sequences, &eval);
                let order = sorted_indices(&eval.returns);

                let (mom, inv_elites) = (f64::from(config.momentum), 1.0 / num_elites as f64);
                let alpha = 1.0 - mom;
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
                            .clamp(f64::from(config.min_std), f64::from(f32::MAX))
                            as f32;
                    }
                }
            }
            let res = build_plan_result(
                tracker.seq,
                tracker.ret,
                tracker.surv,
                tracker.branches_evaluated,
                tracker.imagined_steps,
            )?;
            Ok((res, Some(AsyncWarmStart::CemContinuous { means })))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn plan_mppi_async(
    engine: &mut BatchedWorldEngine,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&AsyncWarmStart>,
    gpu: Option<&GpuContext>,
) -> Result<(PlanResult, Option<AsyncWarmStart>), String> {
    let (horizon, num_samples) = (config.horizon, config.num_samples);
    let mut tracker = BestTracker::new();
    let (mut last_sequences, mut last_returns, mut last_survivals) = (Vec::new(), Vec::new(), Vec::new());

    match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let prev = match warm_start {
                Some(AsyncWarmStart::MppiDiscrete { probs }) => Some(probs.as_slice()),
                _ => None,
            };
            let mut probs = init_discrete_probs(prev, horizon, num_actions);

            for iter in 0..config.iterations {
                let sequences = sample_discrete_sequences(&probs, num_samples, rng);
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                tracker.record_eval(&sequences, &eval);
                let weights = softmax_importance_weights(&eval.returns, config.temperature);
                let keep_floor = if iter + 1 < config.iterations { 0.15 * uniform } else { 0.0 };
                for t in 0..horizon {
                    let mut next_p = vec![0.0f64; num_actions];
                    for (b, seq) in sequences.iter().enumerate() {
                        if let Action::Discrete(a) = seq[t] {
                            next_p[a as usize] += weights[b];
                        }
                    }
                    for a in 0..num_actions {
                        probs[t][a] = (next_p[a] as f32).max(keep_floor);
                    }
                    normalize_probs(&mut probs[t]);
                }
                if iter + 1 == config.iterations {
                    (last_sequences, last_returns, last_survivals) =
                        (sequences, eval.returns, eval.survivals);
                }
            }

            let mode_seq: Vec<Action> =
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect();
            let (mode_ret, mode_surv) = verify_mppi_candidate(
                engine,
                root_state,
                &mode_seq,
                &last_sequences,
                &last_returns,
                &last_survivals,
                config,
                gpu,
                &mut tracker,
            )
            .await?;
            let (action_seq, final_ret, final_surv) = if mode_ret >= tracker.ret {
                (mode_seq, mode_ret, mode_surv)
            } else {
                (tracker.seq, tracker.ret, tracker.surv)
            };
            let res = build_plan_result(
                action_seq,
                final_ret,
                final_surv,
                tracker.branches_evaluated,
                tracker.imagined_steps,
            )?;
            Ok((res, Some(AsyncWarmStart::MppiDiscrete { probs })))
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let prev = match warm_start {
                Some(AsyncWarmStart::MppiContinuous { nominal }) => Some(nominal.as_slice()),
                _ => None,
            };
            let mut nominal = init_continuous_seq(prev, horizon, dim, low, high);

            for iter in 0..config.iterations {
                let sigma = (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std);
                let sequences =
                    sample_continuous_sequences(&nominal, |_, _| sigma, num_samples, dim, low, high, rng);
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                tracker.record_eval(&sequences, &eval);
                let weights = softmax_importance_weights(&eval.returns, config.temperature);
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
                if iter + 1 == config.iterations {
                    (last_sequences, last_returns, last_survivals) =
                        (sequences, eval.returns, eval.survivals);
                }
            }

            let synth_seq: Vec<Action> = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
            let (synth_ret, synth_surv) = verify_mppi_candidate(
                engine,
                root_state,
                &synth_seq,
                &last_sequences,
                &last_returns,
                &last_survivals,
                config,
                gpu,
                &mut tracker,
            )
            .await?;
            let (action_seq, final_ret, final_surv) = if synth_ret >= tracker.ret {
                (synth_seq, synth_ret, synth_surv)
            } else {
                nominal = tracker
                    .seq
                    .iter()
                    .map(|a| match a {
                        Action::Continuous(v) => v.clone(),
                        Action::Discrete(_) => vec![0.0; dim],
                    })
                    .collect();
                (tracker.seq, tracker.ret, tracker.surv)
            };
            let res = build_plan_result(
                action_seq,
                final_ret,
                final_surv,
                tracker.branches_evaluated,
                tracker.imagined_steps,
            )?;
            Ok((res, Some(AsyncWarmStart::MppiContinuous { nominal })))
        }
    }
}

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let mut total = 0.0f64;
    let mut last_positive = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            total += v;
            last_positive = i;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return probs.len().saturating_sub(1);
    }
    let target = rng.next_f64() * total;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            cdf += v;
            if target < cdf {
                return i;
            }
        }
    }
    last_positive
}

fn argmax_prob(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |(best, best_v), (i, &p)| if p > best_v { (i, p) } else { (best, best_v) },
        )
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
