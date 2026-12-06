//! Async WebGPU-safe CEM and MPPI trajectory optimization planners over [`BatchedWorldEngine`].

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{BatchedRolloutState, PlanResult, PlannerConfig};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{
    AsyncWarmStart, build_plan_result, cmp_desc_f64, evaluate_trajectories_async, midpoint_f32,
};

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
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let num_elites = config.num_elites;
    let mut best_ret = f64::NEG_INFINITY;
    let mut best_surv = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let mut probs: Vec<Vec<f32>> = match warm_start {
                Some(AsyncWarmStart::CemDiscrete { probs: prev })
                    if prev.len() == horizon && prev.iter().all(|p| p.len() == num_actions) =>
                {
                    prev.iter()
                        .map(|p| {
                            let mut mixed: Vec<f32> = p.iter().map(|&v| 0.85 * v + 0.15 * uniform).collect();
                            normalize_probs(&mut mixed);
                            mixed
                        })
                        .collect()
                }
                _ => vec![vec![uniform; num_actions]; horizon],
            };

            for iter in 0..config.iterations {
                let mut sequences = Vec::with_capacity(num_samples);
                sequences
                    .push((0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect());
                for _ in 1..num_samples {
                    sequences.push(
                        probs
                            .iter()
                            .map(|p_t| Action::Discrete(sample_categorical(p_t, rng) as u32))
                            .collect(),
                    );
                }

                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                imagined_steps = imagined_steps.saturating_add(eval.imagined_steps);
                branches_evaluated = branches_evaluated.saturating_add(num_samples);

                let mut order: Vec<usize> = (0..num_samples).collect();
                order
                    .sort_by(|&a, &b| cmp_desc_f64(eval.returns[a], eval.returns[b]).then_with(|| a.cmp(&b)));
                let iter_best = order[0];
                if best_seq.is_empty() || eval.returns[iter_best] > best_ret {
                    best_ret = eval.returns[iter_best];
                    best_surv = eval.survivals[iter_best];
                    best_seq = sequences[iter_best].clone();
                }

                let alpha = 1.0 - config.momentum;
                let inv_elites = 1.0 / num_elites as f32;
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

            let res = build_plan_result(best_seq, best_ret, best_surv, branches_evaluated, imagined_steps)?;
            Ok((res, Some(AsyncWarmStart::CemDiscrete { probs })))
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let mut means: Vec<Vec<f32>> = match warm_start {
                Some(AsyncWarmStart::CemContinuous { means: prev })
                    if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
                {
                    prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
                }
                _ => {
                    (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect()
                }
            };
            let mut stds: Vec<Vec<f32>> = vec![vec![config.init_std; dim]; horizon];

            for iter in 0..config.iterations {
                let mut sequences = Vec::with_capacity(num_samples);
                sequences.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
                for _ in 1..num_samples {
                    let mut seq = Vec::with_capacity(horizon);
                    for t in 0..horizon {
                        let vals = (0..dim)
                            .map(|d| {
                                let v =
                                    f64::from(means[t][d]) + f64::from(stds[t][d]) * f64::from(rng.normal());
                                (v as f32).clamp(low[d], high[d])
                            })
                            .collect();
                        seq.push(Action::Continuous(vals));
                    }
                    sequences.push(seq);
                }

                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                imagined_steps = imagined_steps.saturating_add(eval.imagined_steps);
                branches_evaluated = branches_evaluated.saturating_add(num_samples);

                let mut order: Vec<usize> = (0..num_samples).collect();
                order
                    .sort_by(|&a, &b| cmp_desc_f64(eval.returns[a], eval.returns[b]).then_with(|| a.cmp(&b)));
                let iter_best = order[0];
                if best_seq.is_empty() || eval.returns[iter_best] > best_ret {
                    best_ret = eval.returns[iter_best];
                    best_surv = eval.survivals[iter_best];
                    best_seq = sequences[iter_best].clone();
                }

                let mom = f64::from(config.momentum);
                let alpha = 1.0 - mom;
                let inv_elites = 1.0 / num_elites as f64;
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
                        let um = mom * f64::from(means[t][d]) + alpha * e_mean[d];
                        let us = mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt();
                        means[t][d] = (um as f32).clamp(low[d], high[d]);
                        stds[t][d] = us.clamp(f64::from(config.min_std), f64::from(f32::MAX)) as f32;
                    }
                }
            }

            let res = build_plan_result(best_seq, best_ret, best_surv, branches_evaluated, imagined_steps)?;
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
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let mut best_ret = f64::NEG_INFINITY;
    let mut best_surv = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut last_sequences: Vec<Vec<Action>> = Vec::new();
    let mut last_returns: Vec<f64> = Vec::new();
    let mut last_survivals: Vec<f64> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    match action_space {
        ActionSpace::Discrete { names } => {
            let num_actions = names.len();
            let uniform = 1.0 / num_actions as f32;
            let mut probs: Vec<Vec<f32>> = match warm_start {
                Some(AsyncWarmStart::MppiDiscrete { probs: prev })
                    if prev.len() == horizon && prev.iter().all(|p| p.len() == num_actions) =>
                {
                    prev.iter()
                        .map(|p| {
                            let mut mixed: Vec<f32> = p.iter().map(|&v| 0.85 * v + 0.15 * uniform).collect();
                            normalize_probs(&mut mixed);
                            mixed
                        })
                        .collect()
                }
                _ => vec![vec![uniform; num_actions]; horizon],
            };

            for iter in 0..config.iterations {
                let mut sequences = Vec::with_capacity(num_samples);
                sequences
                    .push((0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect());
                for _ in 1..num_samples {
                    sequences.push(
                        probs
                            .iter()
                            .map(|p_t| Action::Discrete(sample_categorical(p_t, rng) as u32))
                            .collect(),
                    );
                }
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                imagined_steps = imagined_steps.saturating_add(eval.imagined_steps);
                branches_evaluated = branches_evaluated.saturating_add(num_samples);
                for (idx, &ret) in eval.returns.iter().enumerate() {
                    if best_seq.is_empty() || ret > best_ret {
                        best_ret = ret;
                        best_surv = eval.survivals[idx];
                        best_seq = sequences[idx].clone();
                    }
                }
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
                    last_sequences = sequences;
                    last_returns = eval.returns;
                    last_survivals = eval.survivals;
                }
            }

            let mode_seq: Vec<Action> =
                (0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect();
            let (mode_ret, mode_surv) = if let Some(pos) = last_sequences.iter().position(|s| *s == mode_seq)
            {
                (last_returns[pos], last_survivals[pos])
            } else {
                let verify = evaluate_trajectories_async(
                    engine,
                    root_state,
                    std::slice::from_ref(&mode_seq),
                    config,
                    config.iterations as u64,
                    gpu,
                )
                .await?;
                imagined_steps = imagined_steps.saturating_add(verify.imagined_steps);
                branches_evaluated = branches_evaluated.saturating_add(1);
                (verify.returns[0], verify.survivals[0])
            };
            let (action_seq, final_ret, final_surv) = if mode_ret >= best_ret {
                (mode_seq, mode_ret, mode_surv)
            } else {
                (best_seq, best_ret, best_surv)
            };
            let res =
                build_plan_result(action_seq, final_ret, final_surv, branches_evaluated, imagined_steps)?;
            Ok((res, Some(AsyncWarmStart::MppiDiscrete { probs })))
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let dim = *dim;
            let mut nominal: Vec<Vec<f32>> = match warm_start {
                Some(AsyncWarmStart::MppiContinuous { nominal: prev })
                    if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
                {
                    prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
                }
                _ => {
                    (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect()
                }
            };

            for iter in 0..config.iterations {
                let sigma = (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std);
                let mut sequences = Vec::with_capacity(num_samples);
                sequences.push(nominal.iter().map(|m| Action::Continuous(m.clone())).collect());
                for _ in 1..num_samples {
                    let mut seq = Vec::with_capacity(horizon);
                    for nom_t in &nominal {
                        let vals = (0..dim)
                            .map(|d| {
                                let v = f64::from(nom_t[d]) + f64::from(sigma) * f64::from(rng.normal());
                                (v as f32).clamp(low[d], high[d])
                            })
                            .collect();
                        seq.push(Action::Continuous(vals));
                    }
                    sequences.push(seq);
                }
                let eval =
                    evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu)
                        .await?;
                imagined_steps = imagined_steps.saturating_add(eval.imagined_steps);
                branches_evaluated = branches_evaluated.saturating_add(num_samples);
                for (idx, &ret) in eval.returns.iter().enumerate() {
                    if best_seq.is_empty() || ret > best_ret {
                        best_ret = ret;
                        best_surv = eval.survivals[idx];
                        best_seq = sequences[idx].clone();
                    }
                }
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
                    last_sequences = sequences;
                    last_returns = eval.returns;
                    last_survivals = eval.survivals;
                }
            }

            let synth_seq: Vec<Action> = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
            let (synth_ret, synth_surv) =
                if let Some(pos) = last_sequences.iter().position(|s| *s == synth_seq) {
                    (last_returns[pos], last_survivals[pos])
                } else {
                    let verify = evaluate_trajectories_async(
                        engine,
                        root_state,
                        std::slice::from_ref(&synth_seq),
                        config,
                        config.iterations as u64,
                        gpu,
                    )
                    .await?;
                    imagined_steps = imagined_steps.saturating_add(verify.imagined_steps);
                    branches_evaluated = branches_evaluated.saturating_add(1);
                    (verify.returns[0], verify.survivals[0])
                };
            let (action_seq, final_ret, final_surv) = if synth_ret >= best_ret {
                (synth_seq, synth_ret, synth_surv)
            } else {
                nominal = best_seq
                    .iter()
                    .map(|a| match a {
                        Action::Continuous(v) => v.clone(),
                        Action::Discrete(_) => vec![0.0; dim],
                    })
                    .collect();
                (best_seq, best_ret, best_surv)
            };
            let res =
                build_plan_result(action_seq, final_ret, final_surv, branches_evaluated, imagined_steps)?;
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

fn normalize_probs(probs: &mut [f32]) {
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

fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let max_r = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let temp = f64::from(temperature);
    let mut weights = Vec::with_capacity(returns.len());
    let mut sum = 0.0f64;
    for &r in returns {
        let w = ((r - max_r) / temp).exp();
        weights.push(w);
        sum += w;
    }
    if sum > 0.0 && sum.is_finite() {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        let u = 1.0 / returns.len() as f64;
        weights.fill(u);
    }
    weights
}
