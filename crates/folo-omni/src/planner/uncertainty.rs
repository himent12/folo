//! Epistemic uncertainty helpers and multi-replica flow LCB aggregation for [`super::OmniPlanner`].

use folo_data::mix_seed;
use folo_data::world::Action;

use crate::error::{Result, ensure_omni};

use super::OmniPlannerConfig;

crate::short_fns! {
    #[inline] pub(crate) fn step_reliability(decay: f32, rollout_step: usize) -> f64 => { if decay == 0.0 { 1.0 } else { (-f64::from(decay) * ((rollout_step + 1) as f64)).exp() } } => "Per-step horizon reliability factor `exp(-decay * (rollout_step + 1))` in `(0.0, 1.0]`\n(`1.0` when `decay == 0.0`).";
    pub(crate) fn compute_mean_horizon_reliability(config: &OmniPlannerConfig) -> f32 => { let total_steps = config.planner.horizon.saturating_mul(config.planner.action_repeat); if total_steps == 0 || config.horizon_reliability_decay == 0.0 { return 1.0; } let sum: f64 = (0..total_steps).map(|s| step_reliability(config.horizon_reliability_decay, s)).sum(); (sum / total_steps as f64) as f32 } => "Mean horizon reliability across all `horizon * action_repeat` imagined steps.";
    pub(crate) fn compute_plan_reliable( config: &OmniPlannerConfig, critic_std: Option<f32>, flow_return_std: Option<f32>, ) -> bool => { let Some(limit) = config.max_plan_uncertainty else { return true; }; critic_std.is_none_or(|s| s <= limit) && flow_return_std.is_none_or(|s| s <= limit) } => "Check whether observed plan uncertainties stay within `config.max_plan_uncertainty`.";
    #[inline] pub(crate) fn replica_seed(base_seed: u64, replica: usize) -> u64 => { if replica == 0 { base_seed } else { mix_seed(&[base_seed, replica as u64, 0x464C_4F57]) } } => "Deterministic flow-replica seed (`replica == 0` preserves `base_seed` for exact `replicas = 1`\nparity; independent of `iter_tag` so `BatchedNoiseMode::Shared` preserves cross-iteration CRN).";
    #[inline] pub(crate) fn checked_f64_to_f32(val: f64, label: &str) -> Result<f32> => { let f = val as f32; ensure_omni!(f.is_finite(), "{label} ({val}) is non-finite in f32"); Ok(f) } => "Narrow a finite `f64` to `f32`, failing if non-finite.";
}

crate::pub_structs! {
    pub(crate) struct BatchEvalOutput {
        pub returns: Vec<f64>, pub survivals: Vec<f64>, pub critic_stds: Option<Vec<f64>>, pub flow_return_stds: Option<Vec<f64>>,
        pub imagined_steps: usize,
    }
    pub(crate) struct PolicyRolloutOutput {
        pub sequences: Vec<Vec<Action>>, pub returns: Vec<f64>, pub survivals: Vec<f64>, pub critic_stds: Option<Vec<f64>>,
        pub flow_return_stds: Option<Vec<f64>>, pub imagined_steps: usize,
    }
}

/// Combine `R >= 2` independent flow-noise replica evaluations into LCB returns
/// (`mu_R - flow_beta * sigma_R`), mean survivals, mean critic stds, and per-candidate `sigma_R`
/// (population std `1/R`, shifted around replica 0 so identical constant returns yield exact `0.0`).
pub(crate) fn aggregate_replica_outputs(replicas: &[BatchEvalOutput], flow_beta: f32) -> BatchEvalOutput {
    let r = replicas.len();
    let n = replicas.first().map_or(0, |o| o.returns.len());
    let inv_r = 1.0 / (r.max(1) as f64);
    let beta = f64::from(flow_beta);
    let has_critic = !replicas.is_empty() && replicas.iter().all(|o| o.critic_stds.is_some());

    let mut returns = Vec::with_capacity(n);
    let mut survivals = Vec::with_capacity(n);
    let mut flow_stds = Vec::with_capacity(n);
    let mut critic_stds = has_critic.then(|| Vec::with_capacity(n));

    for i in 0..n {
        let x0 = replicas[0].returns[i];
        let delta_mean = replicas.iter().map(|o| o.returns[i] - x0).sum::<f64>() * inv_r;
        let mean_r = x0 + delta_mean;
        let var_r = replicas
            .iter()
            .map(|o| {
                let d = (o.returns[i] - x0) - delta_mean;
                d * d
            })
            .sum::<f64>()
            * inv_r;
        let std_r = var_r.max(0.0).sqrt();
        returns.push(mean_r - beta * std_r);
        flow_stds.push(std_r);
        let s0 = replicas[0].survivals[i];
        survivals.push(s0 + replicas.iter().map(|o| o.survivals[i] - s0).sum::<f64>() * inv_r);
        if let Some(ref mut cs) = critic_stds {
            let c0 = replicas[0].critic_stds.as_ref().expect("checked")[i];
            let mean_cs = c0
                + replicas.iter().map(|o| o.critic_stds.as_ref().expect("checked")[i] - c0).sum::<f64>()
                    * inv_r;
            cs.push(mean_cs);
        }
    }
    let imagined_steps = replicas.iter().fold(0usize, |acc, o| acc.saturating_add(o.imagined_steps));
    BatchEvalOutput { returns, survivals, critic_stds, flow_return_stds: Some(flow_stds), imagined_steps }
}
