//! Sampling-based MPC optimization strategies (`Cem` and `Mppi`) with TD-MPC2 Policy-Guided
//! proposal trajectories and warm-start state shifting over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_world::planner::{DistState, DistWarmStart};
use folo_world::{PlanResult, PlannerKind};

use crate::engine::OmniModel;
use crate::error::Result;

use super::mixed::{RootPolicyCache, evaluate_mixed_omni_trajectories};
use super::scoring::{
    PolicyRolloutOutput, checked_f64_to_f32, compute_mean_horizon_reliability, compute_plan_reliable,
    evaluate_omni_trajectories,
};
use super::{OmniPlanReport, OmniPlannerConfig, PlanCtx};

#[derive(Debug, Clone)]
pub(crate) enum OmniWarmStart {
    Beam { nominal: Vec<Action> },
    Cem(DistWarmStart),
    Mppi(DistWarmStart),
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
                            Action::Continuous(midpoint_vec(*dim, low, high))
                        }
                    };
                }
            }
            (Self::Cem(prior) | Self::Mppi(prior), _) => prior.shift(action_space),
            _ => {}
        }
    }

    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Beam { nominal } => nominal.clone(),
            Self::Cem(prior) | Self::Mppi(prior) => prior.nominal_sequence(),
        }
    }
}

#[inline]
pub(crate) fn midpoint_f32(lo: f32, hi: f32) -> f32 {
    (0.5 * (f64::from(lo) + f64::from(hi))) as f32
}

pub(crate) fn midpoint_vec(dim: usize, low: &[f32], high: &[f32]) -> Vec<f32> {
    (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()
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

/// First 64 prime bases for low-discrepancy Halton radical-inverse sampling.
const FIRST_PRIMES: [u32; 64] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
    107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
];

fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3u32;
    while d.saturating_mul(d) <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn halton_primes(count: usize) -> Vec<u32> {
    let mut primes = Vec::with_capacity(count);
    let pre = count.min(FIRST_PRIMES.len());
    primes.extend_from_slice(&FIRST_PRIMES[..pre]);
    let mut cand = FIRST_PRIMES[FIRST_PRIMES.len() - 1] + 2;
    while primes.len() < count {
        if is_prime_u32(cand) {
            primes.push(cand);
        }
        cand += 2;
    }
    primes
}

/// Van der Corput radical inverse `phi_base(index)` in `[0, 1)` for 1-based `index` and prime `base`.
#[inline]
pub(crate) fn radical_inverse(mut index: usize, base: u32) -> f64 {
    let b = base as usize;
    let inv_b = 1.0 / (b as f64);
    let mut factor = inv_b;
    let mut result = 0.0f64;
    while index > 0 {
        result += (index % b) as f64 * factor;
        index /= b;
        factor *= inv_b;
    }
    result
}

/// Peter J. Acklam's rational minimax approximation to the inverse standard normal CDF `Phi^{-1}(p)`
/// (max relative error `< 1.15e-9` across `(0, 1)`, strictly monotone, exact odd symmetry, zero `libm`).
pub(crate) fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let pc = p.clamp(1e-15, 1.0 - 1e-15);
    if (P_LOW..=P_HIGH).contains(&pc) {
        let q = pc - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let (tail, sign) = if pc < P_LOW { (pc, 1.0) } else { (1.0 - pc, -1.0) };
        let q = (-2.0 * tail.ln()).sqrt();
        sign * (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn sample_continuous_exp(
    means: &[Vec<f32>],
    std_at: impl Fn(usize, usize) -> f32,
    low: &[f32],
    high: &[f32],
    n_exp: usize,
    qmc_sampling: bool,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let dim = low.len();
    let mut seqs = Vec::with_capacity(n_exp);
    if n_exp == 0 {
        return seqs;
    }
    seqs.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
    let num_perturbed = n_exp - 1;
    if num_perturbed == 0 {
        return seqs;
    }
    let qmc_state = qmc_sampling.then(|| {
        let total_dim = means.len().saturating_mul(dim);
        let primes = halton_primes(total_dim);
        let shifts: Vec<f64> = (0..total_dim).map(|_| f64::from(rng.uniform(0.0, 1.0))).collect();
        (primes, shifts)
    });
    for k in 0..num_perturbed {
        let halton_idx = k + 1;
        seqs.push(
            means
                .iter()
                .enumerate()
                .map(|(t, m)| {
                    Action::Continuous(
                        (0..dim)
                            .map(|d| {
                                let z = match &qmc_state {
                                    Some((primes, shifts)) => {
                                        let j = t * dim + d;
                                        let raw = radical_inverse(halton_idx, primes[j]) + shifts[j];
                                        inv_norm_cdf((raw - raw.floor()).clamp(1e-12, 1.0 - 1e-12))
                                    }
                                    None => f64::from(rng.normal()),
                                };
                                ((f64::from(m[d]) + f64::from(std_at(t, d)) * z) as f32)
                                    .clamp(low[d], high[d])
                            })
                            .collect(),
                    )
                })
                .collect(),
        );
    }
    seqs
}

struct SamplingRun {
    best_seq: Vec<Action>,
    best_return: f64,
    best_survival: f64,
    best_critic_std: Option<f64>,
    best_flow_return_std: Option<f64>,
    last_sequences: Vec<Vec<Action>>,
    last_returns: Vec<f64>,
    last_survivals: Vec<f64>,
    last_critic_stds: Option<Vec<f64>>,
    last_flow_return_stds: Option<Vec<f64>>,
    imagined_steps: usize,
    branches_evaluated: usize,
}

impl SamplingRun {
    fn into_report(self, label: &str, config: &OmniPlannerConfig) -> Result<OmniPlanReport> {
        finalize_plan_report(
            label,
            self.best_seq,
            self.best_return,
            self.best_survival,
            self.best_critic_std,
            self.best_flow_return_std,
            self.branches_evaluated,
            self.imagined_steps,
            config,
        )
    }
}

fn sample_trajectories<M: OmniModel>(
    plan: &mut PlanCtx<'_, M>,
    rng: &mut Rng,
    state: &mut DistState,
) -> Result<SamplingRun> {
    let pcfg = &plan.config.planner;
    let root_cache = if let Some(ac) = plan.actor_critic
        && plan.config.policy_prior_fraction > 0.0
        && plan.root_state.broadcast_root
    {
        Some(RootPolicyCache::build(plan.engine, plan.root_state, plan.action_space, ac)?)
    } else {
        None
    };

    let mut run = SamplingRun {
        best_seq: Vec::new(),
        best_return: f64::NEG_INFINITY,
        best_survival: 1.0,
        best_critic_std: None,
        best_flow_return_std: None,
        last_sequences: Vec::new(),
        last_returns: Vec::new(),
        last_survivals: Vec::new(),
        last_critic_stds: None,
        last_flow_return_stds: None,
        imagined_steps: 0,
        branches_evaluated: 0,
    };

    for iter in 0..pcfg.iterations {
        let n_pol = policy_proposal_count(
            pcfg.num_samples,
            plan.config.policy_prior_fraction,
            iter,
            plan.actor_critic.is_some(),
        );
        let n_exp = pcfg.num_samples.saturating_sub(n_pol);
        let exp_sequences = match (&*state, plan.action_space) {
            (DistState::Discrete { probs, .. }, _) => sample_discrete_exp(probs, n_exp, rng),
            (DistState::Continuous { means, stds, .. }, ActionSpace::Continuous { low, high, .. }) => {
                let sigma = (pcfg.kind == PlannerKind::Mppi)
                    .then(|| (pcfg.init_std * 0.7_f32.powi(iter as i32)).max(pcfg.min_std));
                sample_continuous_exp(
                    means,
                    |t, d| sigma.unwrap_or_else(|| stds[t][d]),
                    low,
                    high,
                    n_exp,
                    plan.config.qmc_sampling,
                    rng,
                )
            }
            _ => unreachable!(),
        };

        let PolicyRolloutOutput {
            sequences,
            returns,
            survivals,
            critic_stds,
            flow_return_stds,
            imagined_steps: steps,
        } = evaluate_mixed_omni_trajectories(
            plan,
            root_cache.as_ref(),
            n_pol,
            exp_sequences,
            rng,
            iter as u64,
        )?;
        run.imagined_steps = run.imagined_steps.saturating_add(steps);
        run.branches_evaluated = run.branches_evaluated.saturating_add(sequences.len());

        let idx = state.refit(plan.action_space, pcfg, iter, &sequences, &returns);
        if run.best_seq.is_empty() || returns[idx] > run.best_return {
            run.best_return = returns[idx];
            run.best_survival = survivals[idx];
            run.best_critic_std = critic_stds.as_ref().map(|v| v[idx]);
            run.best_flow_return_std = flow_return_stds.as_ref().map(|v| v[idx]);
            run.best_seq = sequences[idx].clone();
        }
        if pcfg.kind == PlannerKind::Mppi && iter + 1 == pcfg.iterations {
            run.last_sequences = sequences;
            run.last_returns = returns;
            run.last_survivals = survivals;
            run.last_critic_stds = critic_stds;
            run.last_flow_return_stds = flow_return_stds;
        }
    }
    Ok(run)
}

pub(crate) fn finalize_plan(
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_plan_report(
    label: &str,
    action_sequence: Vec<Action>,
    ret: f64,
    surv: f64,
    critic_std: Option<f64>,
    flow_return_std: Option<f64>,
    branches_evaluated: usize,
    imagined_steps: usize,
    config: &OmniPlannerConfig,
) -> Result<OmniPlanReport> {
    let plan = finalize_plan(label, action_sequence, ret, surv, branches_evaluated, imagined_steps)?;
    let critic_std =
        critic_std.map(|v| checked_f64_to_f32(v.max(0.0), &format!("{label} critic_std"))).transpose()?;
    let flow_return_std = flow_return_std
        .map(|v| checked_f64_to_f32(v.max(0.0), &format!("{label} flow_return_std")))
        .transpose()?;
    let mean_horizon_reliability = compute_mean_horizon_reliability(config);
    let reliable = compute_plan_reliable(config, critic_std, flow_return_std);
    Ok(OmniPlanReport { plan, critic_std, flow_return_std, mean_horizon_reliability, reliable })
}

/// Plan with a mixture of policy-guided proposals and CEM or MPPI exploration.
/// Omni retains uncertainty for the exact sample that won, including a verified MPPI mean.
pub(super) fn plan_sampling<M: OmniModel>(
    plan: &mut PlanCtx<'_, M>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(OmniPlanReport, OmniWarmStart)> {
    let config = plan.config;
    let pcfg = &config.planner;
    let previous = match (pcfg.kind, warm_start) {
        (PlannerKind::Cem, Some(OmniWarmStart::Cem(prior)))
        | (PlannerKind::Mppi, Some(OmniWarmStart::Mppi(prior))) => Some(prior),
        _ => None,
    };
    let mut state = DistState::from_prior(plan.action_space, pcfg, previous);
    let mut run = sample_trajectories(plan, rng, &mut state)?;
    let mut prior = state.into_warm_start();
    if pcfg.kind == PlannerKind::Cem {
        return Ok((run.into_report("Cem", config)?, OmniWarmStart::Cem(prior)));
    }
    let cand_seq = prior.nominal_sequence();
    let pick = |rets: &[f64], survs: &[f64], cs: Option<&[f64]>, fs: Option<&[f64]>, i: usize| {
        (rets[i], survs[i], cs.map(|v| v[i]), fs.map(|v| v[i]))
    };
    let (cand_ret, cand_surv, cand_critic_std, cand_flow_std) = if let Some(pos) =
        run.last_sequences.iter().position(|s| *s == cand_seq)
    {
        pick(
            &run.last_returns,
            &run.last_survivals,
            run.last_critic_stds.as_deref(),
            run.last_flow_return_stds.as_deref(),
            pos,
        )
    } else {
        let v = evaluate_omni_trajectories(plan, std::slice::from_ref(&cand_seq), pcfg.iterations as u64)?;
        run.imagined_steps = run.imagined_steps.saturating_add(v.imagined_steps);
        run.branches_evaluated = run.branches_evaluated.saturating_add(1);
        pick(&v.returns, &v.survivals, v.critic_stds.as_deref(), v.flow_return_stds.as_deref(), 0)
    };

    if cand_ret >= run.best_return {
        run.best_seq = cand_seq;
        (run.best_return, run.best_survival, run.best_critic_std, run.best_flow_return_std) =
            (cand_ret, cand_surv, cand_critic_std, cand_flow_std);
    } else if let DistWarmStart::Continuous { means } = &mut prior {
        for (row, action) in means.iter_mut().zip(&run.best_seq) {
            match action {
                Action::Continuous(values) => row.clone_from(values),
                Action::Discrete(_) => row.fill(0.0),
            }
        }
    }
    Ok((run.into_report("Mppi", config)?, OmniWarmStart::Mppi(prior)))
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::world::Action;

    use super::{halton_primes, inv_norm_cdf, radical_inverse, sample_continuous_exp};

    #[test]
    fn halton_radical_inverse_and_acklam_inv_norm_cdf_accuracy() {
        let primes = halton_primes(70);
        assert_eq!((&primes[..6], primes[64], primes[69]), (&[2, 3, 5, 7, 11, 13][..], 313, 349));
        for (k, w) in (1..=7).zip([0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]) {
            assert!((radical_inverse(k, 2) - w).abs() < 1e-15);
        }
        for (k, w) in (1..=5).zip([1. / 3., 2. / 3., 1. / 9., 4. / 9., 7. / 9.]) {
            assert!((radical_inverse(k, 3) - w).abs() < 1e-15);
        }
        assert_eq!(inv_norm_cdf(0.5), 0.0);
        for &(p, want) in &[
            (0.001, -3.090_232_306_167_813),
            (0.022_750_131_948_179_21, -2.0),
            (0.02425, -1.972_961_051_311_884_5),
            (0.158_655_253_931_457_07, -1.0),
            (0.841_344_746_068_542_9, 1.0),
            (0.977_249_868_051_820_8, 2.0),
            (0.998_650_101_968_369_9, 3.0),
            (0.999, 3.090_232_306_167_813),
        ] {
            let got = inv_norm_cdf(p);
            assert!((got - want).abs() < 1e-8 && (got + inv_norm_cdf(1.0 - p)).abs() < 1e-8);
        }
    }

    #[test]
    fn qmc_halton_cuts_monte_carlo_variance_at_same_budget() {
        let (means, low, high, target) =
            (vec![vec![0.0f32, 0.0]; 2], [-4.0f32, -4.0], [4.0f32, 4.0], [0.6f64, -0.4, -0.3, 0.5]);
        let eval_seq = |seq: &[Action]| -> f64 {
            let cost: f64 = seq
                .iter()
                .enumerate()
                .map(|(t, act)| match act {
                    Action::Continuous(v) => {
                        (0..2).map(|d| (f64::from(v[d]) - target[t * 2 + d]).powi(2)).sum()
                    }
                    _ => 0.0,
                })
                .sum();
            (-0.5 * cost).exp()
        };
        let run_trials = |qmc: bool| -> (f64, f64) {
            let xs: Vec<f64> = (0..128usize)
                .map(|s| {
                    let seqs = sample_continuous_exp(
                        &means,
                        |_, _| 0.8,
                        &low,
                        &high,
                        65,
                        qmc,
                        &mut Rng::seed(10_000 + s as u64),
                    );
                    seqs[1..].iter().map(|seq| eval_seq(seq)).sum::<f64>() / 64.0
                })
                .collect();
            let mu = xs.iter().sum::<f64>() / xs.len() as f64;
            (mu, xs.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / xs.len() as f64)
        };
        let ((mu_mc, var_mc), (mu_qmc, var_qmc)) = (run_trials(false), run_trials(true));
        assert!((mu_mc - mu_qmc).abs() < 0.02 && var_qmc < var_mc * 0.4);
    }
}
