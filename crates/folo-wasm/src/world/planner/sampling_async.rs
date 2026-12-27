//! Async WebGPU-safe CEM and MPPI trajectory optimization planners over [`BatchedWorldEngine`].

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{BatchedRolloutState, PlanResult, PlannerConfig};

use super::super::engine::BatchedWorldEngine;
use super::async_gpu::{
    AsyncEvalOut, AsyncWarmStart, build_plan_result, cmp_desc_f64, evaluate_trajectories_async, midpoint_vec,
    sorted_indices,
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

    fn finish(self) -> Result<PlanResult, String> {
        build_plan_result(self.seq, self.ret, self.surv, self.branches_evaluated, self.imagined_steps)
    }

    fn finish_with(self, seq: Vec<Action>, ret: f64, surv: f64) -> Result<PlanResult, String> {
        build_plan_result(seq, ret, surv, self.branches_evaluated, self.imagined_steps)
    }
}

struct LastEval {
    sequences: Vec<Vec<Action>>,
    returns: Vec<f64>,
    survivals: Vec<f64>,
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
        _ => (0..horizon).map(|_| midpoint_vec(dim, low, high)).collect(),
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
    candidate: Vec<Action>,
    last: Option<&LastEval>,
    config: &PlannerConfig,
    gpu: Option<&GpuContext>,
    mut tracker: BestTracker,
) -> Result<(PlanResult, Option<Vec<Action>>), String> {
    let (cand_ret, cand_surv) = if let Some(pos) =
        last.and_then(|l| l.sequences.iter().position(|s| s.as_slice() == candidate.as_slice()))
    {
        let l = last.expect("last eval present");
        (l.returns[pos], l.survivals[pos])
    } else {
        let verify = evaluate_trajectories_async(
            engine,
            root_state,
            std::slice::from_ref(&candidate),
            config,
            config.iterations as u64,
            gpu,
        )
        .await?;
        tracker.imagined_steps = tracker.imagined_steps.saturating_add(verify.imagined_steps);
        tracker.branches_evaluated = tracker.branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };
    if cand_ret >= tracker.ret {
        Ok((tracker.finish_with(candidate, cand_ret, cand_surv)?, None))
    } else {
        let fallback_seq = tracker.seq.clone();
        Ok((tracker.finish()?, Some(fallback_seq)))
    }
}

/// Unified async CEM (`is_mppi == false`) and MPPI (`is_mppi == true`) planner driver across
/// discrete categorical and bounded continuous diagonal Gaussian trajectory spaces.
#[allow(clippy::too_many_arguments)]
pub(super) async fn plan_sampling_async(
    is_mppi: bool,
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
    let mut last_eval: Option<LastEval> = None;

    enum State {
        Discrete { na: usize, uniform: f32, probs: Vec<Vec<f32>> },
        Continuous { dim: usize, low: Vec<f32>, high: Vec<f32>, center: Vec<Vec<f32>>, stds: Vec<Vec<f32>> },
    }
    let mut state = match action_space {
        ActionSpace::Discrete { names } => {
            let (na, uniform) = (names.len(), 1.0 / names.len() as f32);
            let prev = match (is_mppi, warm_start) {
                (false, Some(AsyncWarmStart::CemDiscrete { probs }))
                | (true, Some(AsyncWarmStart::MppiDiscrete { probs })) => Some(probs.as_slice()),
                _ => None,
            };
            State::Discrete { na, uniform, probs: init_discrete_probs(prev, horizon, na) }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let prev = match (is_mppi, warm_start) {
                (false, Some(AsyncWarmStart::CemContinuous { means: s }))
                | (true, Some(AsyncWarmStart::MppiContinuous { nominal: s })) => Some(s.as_slice()),
                _ => None,
            };
            State::Continuous {
                dim: *dim,
                low: low.clone(),
                high: high.clone(),
                center: init_continuous_seq(prev, horizon, *dim, low, high),
                stds: if is_mppi { Vec::new() } else { vec![vec![config.init_std; *dim]; horizon] },
            }
        }
    };

    for iter in 0..config.iterations {
        let sequences = match &state {
            State::Discrete { probs, .. } => sample_discrete_sequences(probs, num_samples, rng),
            State::Continuous { dim, low, high, center, stds } => {
                let sigma = (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std);
                sample_continuous_sequences(
                    center,
                    |t, d| if is_mppi { sigma } else { stds[t][d] },
                    num_samples,
                    *dim,
                    low,
                    high,
                    rng,
                )
            }
        };
        let eval =
            evaluate_trajectories_async(engine, root_state, &sequences, config, iter as u64, gpu).await?;
        tracker.record_eval(&sequences, &eval);
        let is_last = iter + 1 == config.iterations;
        let weights = is_mppi.then(|| softmax_importance_weights(&eval.returns, config.temperature));
        let order = (!is_mppi).then(|| sorted_indices(&eval.returns));

        match &mut state {
            State::Discrete { na, uniform, probs } => {
                let floor = if !is_last {
                    0.15 * *uniform
                } else if is_mppi {
                    0.0
                } else {
                    1e-4 * *uniform
                };
                let (alpha, inv_e) = (1.0 - config.momentum, 1.0 / num_elites as f32);
                for (t, row) in probs.iter_mut().enumerate() {
                    if let Some(w) = &weights {
                        let mut acc = vec![0.0f64; *na];
                        for (b, seq) in sequences.iter().enumerate() {
                            if let Action::Discrete(a) = seq[t] {
                                acc[a as usize] += w[b];
                            }
                        }
                        for (r, &a) in row.iter_mut().zip(&acc) {
                            *r = (a as f32).max(floor);
                        }
                    } else {
                        let mut counts = vec![0.0f32; *na];
                        for &idx in &order.as_ref().unwrap()[..num_elites] {
                            if let Action::Discrete(a) = sequences[idx][t] {
                                counts[a as usize] += inv_e;
                            }
                        }
                        for (r, &c) in row.iter_mut().zip(&counts) {
                            *r = (config.momentum * *r + alpha * c).max(floor);
                        }
                    }
                    normalize_probs(row);
                }
            }
            State::Continuous { dim, low, high, center, stds } => {
                let (mom, inv_e) = (f64::from(config.momentum), 1.0 / num_elites as f64);
                let alpha = 1.0 - mom;
                for (t, mean_t) in center.iter_mut().enumerate() {
                    if let Some(w) = &weights {
                        let mut acc = vec![0.0f64; *dim];
                        for (b, seq) in sequences.iter().enumerate() {
                            if let Action::Continuous(ref vals) = seq[t] {
                                for d in 0..*dim {
                                    acc[d] += w[b] * f64::from(vals[d]);
                                }
                            }
                        }
                        for d in 0..*dim {
                            mean_t[d] = (acc[d] as f32).clamp(low[d], high[d]);
                        }
                    } else {
                        let slices: Vec<&[f32]> = order.as_ref().unwrap()[..num_elites]
                            .iter()
                            .filter_map(|&idx| match &sequences[idx][t] {
                                Action::Continuous(vals) => Some(vals.as_slice()),
                                _ => None,
                            })
                            .collect();
                        let (mut e_mean, mut e_var) = (vec![0.0f64; *dim], vec![0.0f64; *dim]);
                        for vals in &slices {
                            for d in 0..*dim {
                                e_mean[d] += f64::from(vals[d]) * inv_e;
                            }
                        }
                        for vals in &slices {
                            for d in 0..*dim {
                                let diff = f64::from(vals[d]) - e_mean[d];
                                e_var[d] += diff * diff * inv_e;
                            }
                        }
                        for d in 0..*dim {
                            mean_t[d] = ((mom * f64::from(mean_t[d]) + alpha * e_mean[d]) as f32)
                                .clamp(low[d], high[d]);
                            stds[t][d] = (mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt())
                                .clamp(f64::from(config.min_std), f64::from(f32::MAX))
                                as f32;
                        }
                    }
                }
            }
        }
        if is_mppi && is_last {
            last_eval = Some(LastEval { sequences, returns: eval.returns, survivals: eval.survivals });
        }
    }

    match state {
        State::Discrete { probs, .. } if is_mppi => {
            let mode = probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect();
            let (res, _) =
                verify_mppi_candidate(engine, root_state, mode, last_eval.as_ref(), config, gpu, tracker)
                    .await?;
            Ok((res, Some(AsyncWarmStart::MppiDiscrete { probs })))
        }
        State::Discrete { probs, .. } => Ok((tracker.finish()?, Some(AsyncWarmStart::CemDiscrete { probs }))),
        State::Continuous { dim, mut center, .. } if is_mppi => {
            let synth = center.iter().map(|m| Action::Continuous(m.clone())).collect();
            let (res, fb) =
                verify_mppi_candidate(engine, root_state, synth, last_eval.as_ref(), config, gpu, tracker)
                    .await?;
            if let Some(fb) = fb {
                center = fb
                    .iter()
                    .map(|a| match a {
                        Action::Continuous(v) => v.clone(),
                        Action::Discrete(_) => vec![0.0; dim],
                    })
                    .collect();
            }
            Ok((res, Some(AsyncWarmStart::MppiContinuous { nominal: center })))
        }
        State::Continuous { center, .. } => {
            Ok((tracker.finish()?, Some(AsyncWarmStart::CemContinuous { means: center })))
        }
    }
}

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let (mut total, mut last_pos) = (0.0f64, 0usize);
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            total += v;
            last_pos = i;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return probs.len().saturating_sub(1);
    }
    let (target, mut cdf) = (rng.next_f64() * total, 0.0f64);
    for (i, &p) in probs.iter().enumerate() {
        let v = f64::from(p.max(0.0));
        if v > 0.0 {
            cdf += v;
            if target < cdf {
                return i;
            }
        }
    }
    last_pos
}

fn argmax_prob(probs: &[f32]) -> usize {
    let (mut best, mut best_v) = (0, f32::NEG_INFINITY);
    for (i, &p) in probs.iter().enumerate() {
        if p > best_v {
            (best, best_v) = (i, p);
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
        probs.fill(1.0 / probs.len() as f32);
    }
}

fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let (max_r, temp) = (returns.iter().copied().fold(f64::NEG_INFINITY, f64::max), f64::from(temperature));
    let mut weights: Vec<f64> = returns.iter().map(|&r| ((r - max_r) / temp).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        weights.iter_mut().for_each(|w| *w /= sum);
    } else {
        weights.fill(1.0 / returns.len() as f64);
    }
    weights
}
