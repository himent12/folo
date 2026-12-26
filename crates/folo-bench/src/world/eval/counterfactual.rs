//! Axis 2 counterfactual action-sensitivity case generation, rollout, and scoring.

use super::EpisodeSpec;
use folo_data::world::{Action, ActionSpace, FrameBox, l1};
use folo_data::{DataError, Image};
use rayon::prelude::*;

use super::{env_err, validate_prediction};
use crate::world::config::WorldBenchConfig;
use crate::world::report::{CounterfactualMetrics, clean_f64};
use crate::world::{Result, WorldEntry, WorldRolloutContext};

pub(crate) struct CounterfactualCase {
    pub(crate) ctx: WorldRolloutContext,
    pub(crate) action_1: Action,
    pub(crate) action_2: Action,
    pub(crate) gt_1_frames: Vec<Image>,
    pub(crate) gt_2_frames: Vec<Image>,
    pub(crate) gt_1_boxes: Vec<Vec<FrameBox>>,
    pub(crate) gt_2_boxes: Vec<Vec<FrameBox>>,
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
    let spec = cfg.episode_spec(env_name, env_tag);
    let cf_horizon = cfg.counterfactual_horizon as usize;
    let cases: Vec<CounterfactualCase> = (0..cfg.counterfactual_pairs)
        .into_par_iter()
        .map(|i| spec.counterfactual(i as usize, cf_horizon, false).map_err(env_err))
        .collect::<Result<Vec<_>>>()?;

    // Run and score each pair sequentially (using `fork()` when supported, else resetting from context),
    // immediately releasing each pair's predictions so peak memory stays within `MAX_BENCH_FRAME_BYTES`.
    let mut eligible_count = 0u64;
    let mut matched_count = 0u64;
    let mut acs_div_sum = 0.0f64;
    let mut gt_div_sum = 0.0f64;
    for case in &cases {
        let (pred_1, pred_2) = run_cf_pair(
            entry,
            &case.ctx,
            |e, ctx| e.reset(ctx),
            |e| e.fork(),
            |e| rollout_entry_frames(e, &case.action_1, cf_horizon, cfg.resolution),
            |e| rollout_entry_frames(e, &case.action_2, cf_horizon, cfg.resolution),
            |e| rollout_entry_frames(e, &case.action_2, cf_horizon, cfg.resolution),
        )?;
        let p1_refs: Vec<&Image> = pred_1.iter().collect();
        let p2_refs: Vec<&Image> = pred_2.iter().collect();
        let ev = score_pixel_cf_frames(&p1_refs, &p2_refs, &case.gt_1_frames, &case.gt_2_frames)
            .map_err(env_err)?;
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

impl EpisodeSpec<'_> {
    /// Fork a single warmed simulator. World scoring needs only pixels, Omni also scores boxes.
    pub(crate) fn counterfactual(
        &self,
        pair_idx: usize,
        horizon: usize,
        boxes: bool,
    ) -> std::result::Result<CounterfactualCase, DataError> {
        let prefix =
            self.warmup(pair_idx, [0xCF01_0001, 0xCF02_0001], (pair_idx % 4) * 2, horizon + 32, false)?;
        let ctx = prefix.ctx;
        let (action_1, action_2) = contrasting_action_pair(self.env_name, &ctx.action_space, pair_idx);
        let (mut first, mut second) = (prefix.env.clone_box(), prefix.env);
        let (mut gt_1_frames, mut gt_2_frames) = (Vec::with_capacity(horizon), Vec::with_capacity(horizon));
        let n = if boxes { horizon } else { 0 };
        let (mut gt_1_boxes, mut gt_2_boxes) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..horizon {
            gt_1_frames.push(first.step(&action_1).frame);
            if boxes {
                gt_1_boxes.push(first.render_boxes());
            }
            gt_2_frames.push(second.step(&action_2).frame);
            if boxes {
                gt_2_boxes.push(second.render_boxes());
            }
        }
        Ok(CounterfactualCase { ctx, action_1, action_2, gt_1_frames, gt_2_frames, gt_1_boxes, gt_2_boxes })
    }
}

/// Runs paired counterfactual rollouts from `ctx`, using `fork` when available and falling back
/// to a second `reset(ctx)` otherwise.
pub(crate) fn run_cf_pair<E: ?Sized, F: ?Sized, T, Err>(
    entry: &mut E,
    ctx: &WorldRolloutContext,
    mut reset: impl FnMut(&mut E, &WorldRolloutContext) -> std::result::Result<(), Err>,
    mut fork: impl FnMut(&E) -> Option<Box<F>>,
    mut branch1: impl FnMut(&mut E) -> std::result::Result<T, Err>,
    mut branch2_same: impl FnMut(&mut E) -> std::result::Result<T, Err>,
    mut branch2_fork: impl FnMut(&mut F) -> std::result::Result<T, Err>,
) -> std::result::Result<(T, T), Err> {
    reset(entry, ctx)?;
    if let Some(mut forked) = fork(entry) {
        let p1 = branch1(entry)?;
        let p2 = branch2_fork(forked.as_mut())?;
        Ok((p1, p2))
    } else {
        let p1 = branch1(entry)?;
        reset(entry, ctx)?;
        let p2 = branch2_same(entry)?;
        Ok((p1, p2))
    }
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
