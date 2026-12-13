//! Axis 2 counterfactual action-sensitivity case generation, rollout, and scoring.

use folo_data::world::{
    Action, ActionSpace, EnvConfig, Environment, Policy, PolicyKind, ScriptedPolicy, create_env, l1,
};
use folo_data::{DataError, Image, Rng, mix_seed};
use rayon::prelude::*;

use super::{env_err, validate_prediction};
use crate::world::config::WorldBenchConfig;
use crate::world::report::{CounterfactualMetrics, clean_f64};
use crate::world::{Result, WorldEntry, WorldRolloutContext};

struct CounterfactualCase {
    ctx: WorldRolloutContext,
    action_1: Action,
    action_2: Action,
    gt_1: Vec<Image>,
    gt_2: Vec<Image>,
}

pub(crate) struct PairEval {
    pub(crate) eligible: bool,
    pub(crate) matched: bool,
    pub(crate) acs_div: f64,
    pub(crate) gt_div: f64,
}

pub(super) fn evaluate_counterfactuals<E: WorldEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<CounterfactualMetrics> {
    if cfg.counterfactual_pairs == 0 {
        return Ok(CounterfactualMetrics {
            pairs: 0,
            eligible_pairs: 0,
            horizon: cfg.counterfactual_horizon,
            acs_accuracy: None,
            acs_divergence: 0.0,
            gt_divergence: 0.0,
            divergence_ratio: 0.0,
        });
    }

    // Generate all ground-truth counterfactual branch pairs in parallel via `Environment::clone_box()`.
    let cases: Vec<CounterfactualCase> = (0..cfg.counterfactual_pairs)
        .into_par_iter()
        .map(|pair_idx| generate_counterfactual_case(env_name, env_tag, pair_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    // Run and score each pair sequentially (using `fork()` when supported, else resetting from context),
    // immediately releasing each pair's predictions so peak memory stays within `MAX_BENCH_FRAME_BYTES`.
    let cf_horizon = cfg.counterfactual_horizon as usize;
    let mut eligible_count = 0u64;
    let mut matched_count = 0u64;
    let mut acs_div_sum = 0.0f64;
    let mut gt_div_sum = 0.0f64;
    for case in &cases {
        entry.reset(&case.ctx)?;
        let (pred_1, pred_2) = if let Some(mut forked) = entry.fork() {
            let p1 = rollout_entry_frames(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            let p2 = rollout_entry_frames(forked.as_mut(), &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        } else {
            let p1 = rollout_entry_frames(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            entry.reset(&case.ctx)?;
            let p2 = rollout_entry_frames(entry, &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        };
        let p1_refs: Vec<&Image> = pred_1.iter().collect();
        let p2_refs: Vec<&Image> = pred_2.iter().collect();
        let ev = score_pixel_cf_frames(&p1_refs, &p2_refs, &case.gt_1, &case.gt_2).map_err(env_err)?;
        if ev.eligible {
            eligible_count += 1;
            if ev.matched {
                matched_count += 1;
            }
        }
        acs_div_sum += ev.acs_div;
        gt_div_sum += ev.gt_div;
    }

    let n = cfg.counterfactual_pairs as f64;
    let acs_accuracy = (eligible_count > 0).then(|| clean_f64(matched_count as f64 / eligible_count as f64));
    let acs_divergence = clean_f64(acs_div_sum / n);
    let gt_divergence = clean_f64(gt_div_sum / n);
    let divergence_ratio = if gt_divergence > 0.0 { clean_f64(acs_divergence / gt_divergence) } else { 0.0 };

    Ok(CounterfactualMetrics {
        pairs: cfg.counterfactual_pairs,
        eligible_pairs: eligible_count as u32,
        horizon: cfg.counterfactual_horizon,
        acs_accuracy,
        acs_divergence,
        gt_divergence,
        divergence_ratio,
    })
}

pub(crate) struct CfPrefix {
    pub(crate) ctx: WorldRolloutContext,
    pub(crate) env: Box<dyn Environment>,
    pub(crate) action_1: Action,
    pub(crate) action_2: Action,
}

pub(crate) struct CfPrefixSpec<'a> {
    pub(crate) env_name: &'a str,
    pub(crate) env_tag: u64,
    pub(crate) pair_idx: usize,
    pub(crate) context_len: usize,
    pub(crate) cf_horizon: usize,
    pub(crate) resolution: [u32; 2],
    pub(crate) seed: u64,
    pub(crate) policy: &'a PolicyKind,
    pub(crate) continuous: Option<bool>,
}

pub(crate) fn build_cf_prefix(spec: &CfPrefixSpec<'_>) -> std::result::Result<CfPrefix, DataError> {
    let min_warmup = spec.context_len - 1;
    let extra_warmup = (spec.pair_idx % 4) * 2;
    let env_cfg = EnvConfig {
        resolution: spec.resolution,
        fps: 15.0,
        max_steps: (min_warmup + extra_warmup + spec.cf_horizon + 32) as u32,
        continuous: spec.continuous,
    };
    let mut env = create_env(spec.env_name, env_cfg.clone())?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[spec.seed, spec.env_tag, 0xCF01_0001, spec.pair_idx as u64]);
    let mut policy_rng = Rng::derive(&[spec.seed, spec.env_tag, 0xCF02_0001, spec.pair_idx as u64]);
    let mut policy = ScriptedPolicy::new(spec.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut all_frames = Vec::with_capacity(min_warmup + extra_warmup + 1);
    let mut prefix_actions = Vec::with_capacity(min_warmup + extra_warmup);
    all_frames.push(init.frame);
    let mut cur_info = init.info;
    let mut cur_done = init.done;

    for step in 0..(min_warmup + extra_warmup) {
        if step >= min_warmup && cur_done.is_done() {
            break;
        }
        let action = policy.act(spec.env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        prefix_actions.push(action);
        all_frames.push(out.frame);
        cur_info = out.info;
        cur_done = out.done;
    }

    let frame_start = all_frames.len().saturating_sub(spec.context_len);
    let act_start = prefix_actions.len().saturating_sub(spec.context_len - 1);
    let (action_1, action_2) = contrasting_action_pair(spec.env_name, &action_space, spec.pair_idx);
    let ctx = WorldRolloutContext {
        env_name: spec.env_name.to_string(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        context_frames: all_frames[frame_start..].to_vec(),
        context_actions: prefix_actions[act_start..].to_vec(),
        prefix_actions,
    };
    Ok(CfPrefix { ctx, env, action_1, action_2 })
}

fn generate_counterfactual_case(
    env_name: &str,
    env_tag: u64,
    pair_idx: u32,
    cfg: &WorldBenchConfig,
) -> Result<CounterfactualCase> {
    let cf_horizon = cfg.counterfactual_horizon as usize;
    let CfPrefix { ctx, env, action_1, action_2 } = build_cf_prefix(&CfPrefixSpec {
        env_name,
        env_tag,
        pair_idx: pair_idx as usize,
        context_len: cfg.context_len as usize,
        cf_horizon,
        resolution: cfg.resolution,
        seed: cfg.seed,
        policy: &cfg.policy,
        continuous: cfg.continuous,
    })
    .map_err(env_err)?;
    let (mut gt_env_1, mut gt_env_2) = (env.clone_box(), env);
    let (mut gt_1, mut gt_2) = (Vec::with_capacity(cf_horizon), Vec::with_capacity(cf_horizon));
    for _ in 0..cf_horizon {
        gt_1.push(gt_env_1.step(&action_1).frame);
        gt_2.push(gt_env_2.step(&action_2).frame);
    }
    Ok(CounterfactualCase { ctx, action_1, action_2, gt_1, gt_2 })
}

fn rollout_entry_frames<E: WorldEntry + ?Sized>(
    entry: &mut E,
    action: &Action,
    steps: usize,
    resolution: [u32; 2],
) -> Result<Vec<Image>> {
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let pred = entry.step(action)?;
        validate_prediction(&pred, resolution)?;
        out.push(pred.frame);
    }
    Ok(out)
}

pub(crate) fn score_pixel_cf_frames(
    pred_1: &[&Image],
    pred_2: &[&Image],
    gt_1: &[Image],
    gt_2: &[Image],
) -> std::result::Result<PairEval, DataError> {
    let n = gt_1.len().max(1) as f64;
    let per_step: Vec<[f64; 6]> = (0..gt_1.len())
        .into_par_iter()
        .map(|t| {
            Ok([
                l1(pred_1[t], &gt_1[t])?,
                l1(pred_2[t], &gt_2[t])?,
                l1(pred_1[t], &gt_2[t])?,
                l1(pred_2[t], &gt_1[t])?,
                l1(pred_1[t], pred_2[t])?,
                l1(&gt_1[t], &gt_2[t])?,
            ])
        })
        .collect::<std::result::Result<Vec<_>, DataError>>()?;
    let mut sums = [0.0f64; 6];
    for s in per_step {
        for (acc, v) in sums.iter_mut().zip(s) {
            *acc += v;
        }
    }
    let gt_div_mean = sums[5] / n;
    let eligible = gt_div_mean > 0.0;
    Ok(PairEval {
        eligible,
        matched: eligible && (sums[0] + sums[1]) < (sums[2] + sums[3]),
        acs_div: sums[4] / n,
        gt_div: gt_div_mean,
    })
}

/// Selects deterministic contrasting action pairs `(a_1, a_2)` guaranteed to produce diverging trajectories.
fn contrasting_action_pair(env_name: &str, space: &ActionSpace, idx: usize) -> (Action, Action) {
    match (env_name, space) {
        ("arena", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 4] = [(1, 2), (3, 4), (5, 8), (6, 7)];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        ("arena", ActionSpace::Continuous { .. }) => {
            const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([1.0, 0.0], [-1.0, 0.0]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([D, D], [-D, -D]),
                ([D, -D], [-D, D]),
            ];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("breakout", ActionSpace::Discrete { .. }) => {
            if idx.is_multiple_of(2) {
                (Action::Discrete(1), Action::Discrete(2))
            } else {
                (Action::Discrete(2), Action::Discrete(1))
            }
        }
        ("breakout", ActionSpace::Continuous { .. }) => {
            if idx.is_multiple_of(2) {
                (Action::Continuous(vec![-1.0]), Action::Continuous(vec![1.0]))
            } else {
                (Action::Continuous(vec![1.0]), Action::Continuous(vec![-1.0]))
            }
        }
        ("drive", ActionSpace::Continuous { .. }) => {
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([-1.0, 0.9], [1.0, 0.9]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([-0.85, 0.75], [0.85, -0.4]),
                ([0.85, 0.75], [-0.85, -0.4]),
            ];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("drive", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 2] = [(3, 4), (1, 2)];
            let (a, b) = PAIRS[idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        (_, ActionSpace::Discrete { names }) => {
            if names.len() >= 3 {
                let a = 1 + (idx % (names.len() - 1));
                let b = 1 + ((idx + 1) % (names.len() - 1));
                (Action::Discrete(a as u32), Action::Discrete(b as u32))
            } else if names.len() == 2 {
                (Action::Discrete(0), Action::Discrete(1))
            } else {
                (Action::Discrete(0), Action::Discrete(0))
            }
        }
        (_, ActionSpace::Continuous { dim, low, high, .. }) => {
            let mut a = vec![0.0f32; *dim];
            let mut b = vec![0.0f32; *dim];
            let d = idx % (*dim).max(1);
            a[d] = low[d];
            b[d] = high[d];
            (Action::Continuous(a), Action::Continuous(b))
        }
    }
}
