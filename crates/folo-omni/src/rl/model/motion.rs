//! Fit a reactive actor from logged rewards and the effects of actions on object positions.
//! The only input from the world model is its frozen perception stack.

use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, WorldDataset};
use folo_nn::Module;

use crate::engine::OmniModel;
use crate::error::{Result, ensure_omni};
use crate::planner::ObjectAwareBranchScorer;
use crate::rl::config::{MAX_GEOSPATIAL_PAIRWISE_CLASSES, OmniActorCriticConfig, OmniRlTrainConfig};
use crate::rl::episodes::{CachedRlEpisode, build_cached_episode, map_encoded_episodes};

use super::{OmniActorCritic, validate_action_space_compat};

mod detector;
mod jumps;
mod progress;
mod response;

pub use detector::DetectorMotionPolicy;
pub(super) use response::{BASIS, Reversal};

/// The common part of an Omni replay and a stream of detector outputs.
/// Positions lead each row, and pairwise offsets and distances end it.
#[derive(Clone, Copy)]
struct MotionTrace<'a> {
    features: &'a [f32],
    feature_dim: usize,
    discrete: &'a [u32],
    continuous: &'a [f32],
    rewards: &'a [f32],
    dones: &'a [folo_data::world::DoneFlag],
}

impl<'a> From<&'a CachedRlEpisode> for MotionTrace<'a> {
    fn from(ep: &'a CachedRlEpisode) -> Self {
        Self {
            features: &ep.features,
            feature_dim: ep.feature_dim,
            discrete: &ep.episode.actions_discrete,
            continuous: &ep.episode.actions_continuous,
            rewards: ep.episode.rewards.as_deref().expect("validated rewards"),
            dones: &ep.episode.dones,
        }
    }
}

impl MotionTrace<'_> {
    fn row(&self, t: usize) -> &[f32] {
        &self.features[t * self.feature_dim..(t + 1) * self.feature_dim]
    }
}

impl OmniActorCritic {
    /// Fit a greedy actor using only the logged rewards, actions and detected objects
    /// in a replay dataset. Use a world in evaluation mode. The returned policy lives
    /// on the world's device and can be saved and loaded as an ordinary actor-critic.
    ///
    /// This fits the actor only. The value critic stays at its zero initialization.
    /// Use greedy action selection. The score scale and continuous exploration
    /// variance have not been fitted for sampling.
    ///
    /// Use for tasks where actions move visible objects in consistent directions and
    /// relative positions predict the return. Replay must cover the actions, include
    /// at least two episodes with rewards and show changes in object locations.
    /// For discrete actions, the fit can also detect one pair for which a move
    /// toward the other object reliably produces the opposite displacement.
    /// When signed rewards closely track distance changes and the replay identifies
    /// four directions of control, the actor uses those directions and the one
    /// strongest pair instead of estimating a preference for every pair.
    /// With sparse positive rewards, the fit can identify a target by a
    /// sudden change in its position when the reward arrives.
    /// With one dominant axis of control and a distinct object moving across it,
    /// the fit can track their separation along the controlled axis alone.
    /// Control variation is measured across the replay. Randomizing one fixed action
    /// per episode is valid, but systematic differences in drift across such episodes
    /// or strongly correlated controls can confound the fit.
    pub fn fit_from_motion<M: OmniModel>(model: &M, dataset: &dyn WorldDataset) -> Result<Self> {
        let world = model.omni_model();
        let cfg = world.config();
        let actions = dataset.action_space();
        actions.validate()?;
        validate_action_space_compat(&cfg.action, actions, "fit_from_motion")?;
        let k = cfg.num_classes.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
        let p = OmniActorCriticConfig::geospatial_pairwise_count(k);
        ensure_omni!(p > 0, "fitting motion needs at least two object classes");
        ensure_omni!(dataset.len() >= 2, "fitting motion needs at least two replay episodes");
        let actor = OmniActorCriticConfig::ranked_for_model(cfg)
            .with_q_critic(false)
            .with_num_layers(1)
            .with_num_critics(1)
            .with_hidden_dim(4 * p);
        actor.validate()?;
        let device = model.device();
        // Build the same feature rows used for imagination starts. Read the actual
        // rewards below, so no neural reward head or object scoring is required.
        let opts = OmniRlTrainConfig { device, offline_critic_weight: 0., ..Default::default() };
        let scorer = ObjectAwareBranchScorer::new(Vec::new(), &cfg.class_names, cfg.num_classes)?;
        let mut motion = Motion::new(k, actions);
        let moments = map_encoded_episodes(dataset, model, device, |ep| {
            ep.validate_action_bounds(actions)?;
            ensure_omni!(ep.rewards.is_some(), "fitting motion needs logged rewards for every episode");
            let cached =
                build_cached_episode(world, ep, actor.feature_dim, actor.feature_mode, &scorer, &opts, 1.)?;
            let trace = MotionTrace::from(&cached);
            motion.observe(trace, cfg.num_classes, actions);
            Ok(EpisodeMoments::new(trace, 3 * p))
        })?;
        let (weights, reversal) = motion.scores(&moments, k, actions)?;
        let actor = if reversal.is_some() { actor.with_hidden_dim(4 * p + 2 * BASIS) } else { actor };
        let mut ac = Self::new(actor, &mut Rng::seed(0))?;
        ac.actor.set_motion_scores(&weights, p, reversal.as_ref())?;
        ac.to_device(device)?;
        ac.eval();
        Ok(ac)
    }
}

/// One summary per episode, independent of the number and resolution of its frames.
struct EpisodeMoments {
    n: f64,
    mean_return: f64,
    return_squares: f64,
    // Mean x, centered sum of squares, centered sum of xG per absolute separation.
    sums: Vec<[f64; 3]>,
}

impl EpisodeMoments {
    fn new(ep: MotionTrace<'_>, dim: usize) -> Self {
        let rewards = ep.rewards;
        let mut sums = vec![[0.; 3]; dim];
        let (mut n, mut g, mut mean_return, mut return_squares) = (0., 0., 0., 0.);
        for t in (0..rewards.len()).rev() {
            if ep.dones[t].is_done() {
                g = 0.;
            }
            g = f64::from(rewards[t]) + 0.84 * g;
            // Welford's updates keep the centered products exactly zero on a
            // constant signal. Even a tiny residual could become a full-scale logit.
            n += 1.;
            let inv = 1. / n;
            let dg = g - mean_return;
            mean_return += dg * inv;
            return_squares += dg * (g - mean_return);
            // Reward t follows action t. Measure the relation *before* that action.
            let row = &ep.row(t)[ep.feature_dim - dim..];
            for ([mean, squares, cross], &v) in sums.iter_mut().zip(row) {
                let x = f64::from(v.abs());
                let dx = x - *mean;
                *mean += dx * inv;
                *squares += dx * (x - *mean);
                *cross += dx * (g - mean_return);
            }
        }
        Self { n, mean_return, return_squares, sums }
    }

    // Subtract a common origin before averaging to preserve constant inputs.
    fn mean(episodes: &[Self], n: f64, value: impl Fn(&Self) -> f64) -> f64 {
        let first = value(&episodes[0]);
        first + episodes.iter().map(|ep| (value(ep) - first) * ep.n).sum::<f64>() / n
    }

    fn slopes(episodes: &[Self]) -> (Vec<f64>, Vec<bool>) {
        let n: f64 = episodes.iter().map(|e| e.n).sum();
        let g = Self::mean(episodes, n, |ep| ep.mean_return);
        let vg =
            episodes.iter().map(|ep| ep.return_squares + ep.n * (ep.mean_return - g).powi(2)).sum::<f64>()
                / n;
        (0..episodes[0].sums.len())
            .map(|i| {
                let mean = Self::mean(episodes, n, |ep| ep.sums[i][0]);
                let mut xx = 0.;
                let mut cov = 0.;
                let mut within = 0.;
                for ep in episodes {
                    let [x, squares, xy] = ep.sums[i];
                    // Shift centered moments from the episode means to the global means.
                    xx += squares + ep.n * (x - mean).powi(2);
                    let c = (xy + ep.n * (x - mean) * (ep.mean_return - g)) / n;
                    cov += c;
                    within += c * c;
                }
                let variance = xx / n;
                // Removing each episode's self-product leaves only agreement across
                // different episodes. Ignore roundoff relative to the two variances.
                let agreement = cov * cov - within;
                if agreement <= f64::EPSILON * variance * vg {
                    return (0., false);
                }
                let evidence = agreement / (variance + 0.001);
                let slope = evidence * cov / (variance + 0.15 * (variance + 0.01));
                // Focusing on a single coordinate discards the other slopes.
                // Require more than two effective episodes for that decision.
                (slope, cov * cov > 2. * within)
            })
            .unzip()
    }
}

// Return the deviation from the old mean. Pair it with a deviation from the
// new mean of a second signal to update their centered product.
fn observe_sample([mean, squares]: &mut [f64; 2], x: f64, inv: f64) -> f64 {
    let dx = x - *mean;
    *mean += dx * inv;
    *squares += dx * (x - *mean);
    dx
}

struct Motion {
    n: f64,
    // Discrete counts, or continuous control means and centered sums of squares.
    actions: Vec<[f64; 2]>,
    shifts: Vec<[f64; 2]>,
    // Conditional means for discrete actions, centered cross-products for controls.
    cross: Vec<f64>,
    responses: response::Responses,
    progress: Option<progress::Progress>,
    jumps: Option<jumps::Jumps>,
}

impl Motion {
    fn new(k: usize, actions: &ActionSpace) -> Self {
        Self {
            n: 0.,
            actions: vec![[0.; 2]; actions.size()],
            shifts: vec![[0.; 2]; 2 * k],
            cross: vec![0.; 2 * k * actions.size()],
            responses: response::Responses::new(),
            progress: progress::Progress::new(k, actions),
            jumps: jumps::Jumps::new(k, actions),
        }
    }

    fn observe(&mut self, ep: MotionTrace<'_>, nc: usize, actions: &ActionSpace) {
        let dim = self.actions.len();
        let k = self.shifts.len() / 2;
        let mut controls = vec![0.; dim];
        let mut previous = [None; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        let mut last = [0.; 2 * MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        for (t, done) in ep.dones.iter().enumerate() {
            // A reset or an episode boundary is not evidence of an action's motion.
            if done.is_done() {
                previous.fill(None);
                last.fill(0.);
                continue;
            }
            self.n += 1.;
            let inv = 1. / self.n;
            let (before, after) = (ep.row(t), ep.row(t + 1));
            let action = match actions {
                ActionSpace::Discrete { .. } => {
                    let a = ep.discrete[t] as usize;
                    self.actions[a][0] += 1.;
                    Some(a)
                }
                ActionSpace::Continuous { low, high, .. } => {
                    for (a, u) in controls.iter_mut().enumerate() {
                        let x = f64::from(ep.continuous[t * dim + a]);
                        let (lo, hi) = (f64::from(low[a]), f64::from(high[a]));
                        let control = 2. * (x - lo) / (hi - lo) - 1.;
                        *u = observe_sample(&mut self.actions[a], control, inv);
                    }
                    None
                }
            };
            let mut change = [[0.0f32; 2]; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
            for (i, (stats, row)) in self.shifts.iter_mut().zip(self.cross.chunks_exact_mut(dim)).enumerate()
            {
                let j = if i < k { i } else { nc + i - k };
                // Clip jumps caused by respawns or sudden changes in detection confidence.
                let v = (f64::from(after[j]) - f64::from(before[j])).clamp(-0.16, 0.16);
                observe_sample(stats, v, inv);
                change[i % k][i / k] = v as f32;
                if let Some(a) = action {
                    let count = self.actions[a][0];
                    row[a] += (v - row[a]) / count;
                    if let Some(jumps) = &mut self.jumps {
                        jumps.carry(i * dim + a, last[i], count, v - row[a]);
                        last[i] = v;
                    }
                } else {
                    for (c, u) in row.iter_mut().zip(&controls) {
                        *c += (v - stats[0]) * u;
                    }
                }
            }
            if self.jumps.is_some() {
                self.observe_jumps(ep, t, &change[..k]);
            }
            if let Some(a) = action {
                let p = k * (k - 1) / 2;
                let relations = &before[before.len() - 3 * p..];
                self.responses.observe(self.n as u64, a, change, relations);
                if let Some(progress) = &mut self.progress {
                    progress.observe(a, &change[..k], relations, ep.rewards[t], &mut previous[..k]);
                }
            }
        }
    }

    // A controller constrained to one axis can track an object moving
    // across it. Exclude radial distance, which mixes the controllable gap
    // with the other object's approach and retreat on the perpendicular axis.
    fn focus_axis(&mut self, coordinate: usize, slopes: &mut [f64], supported: &[bool]) -> bool {
        let k = self.shifts.len() / 2;
        let source = coordinate % k;
        let axis = coordinate / k;
        let transverse = &self.shifts[(1 - axis) * k..(2 - axis) * k];
        let (target, &[_, peak]) = transverse
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a[1].total_cmp(&b[1]))
            .expect("at least two classes");
        let rest = transverse.iter().map(|v| v[1]).sum::<f64>() - peak;
        if target == source || peak <= 2. * (rest + 1e-5 * self.n) {
            return false;
        }

        let (i, j) = (source.min(target), source.max(target));
        let pair = i * (2 * k - i - 1) / 2 + (j - i - 1);
        let idx = axis * (slopes.len() / 3) + pair;
        if !supported[idx] || slopes[idx] == 0. {
            return false;
        }
        let slope = slopes[idx].signum();
        slopes.fill(0.);
        slopes[idx] = slope;
        // Retain only the controlled object's motion. The ordinary pair
        // difference below handles either class order.
        let dim = self.actions.len();
        let start = (axis * k + target) * dim;
        self.cross[start..start + dim].fill(0.);
        true
    }

    fn scores(
        mut self,
        moments: &[EpisodeMoments],
        k: usize,
        space: &ActionSpace,
    ) -> Result<(Vec<f64>, Option<Reversal>)> {
        ensure_omni!(self.n > 0., "no motion within episodes");
        let dim = self.actions.len();
        // Estimate displacement per action (or per unit control). Suppress axes on
        // which most movement cannot be explained by the logged action.
        let (mut total, mut peak, mut fraction, mut winner) = (0., 0., 0., 0);
        for (coord, (&[mean, squares], row)) in
            self.shifts.iter().zip(self.cross.chunks_exact_mut(dim)).enumerate()
        {
            let mut explained = 0.;
            for (effect, &[x, xx]) in row.iter_mut().zip(&self.actions) {
                let divisor = match space {
                    ActionSpace::Discrete { .. } => x,
                    ActionSpace::Continuous { .. } => xx,
                };
                ensure_omni!(
                    divisor > 1e-8,
                    "replay needs variation in every control or coverage of every action"
                );
                match space {
                    ActionSpace::Discrete { .. } => *effect -= mean,
                    ActionSpace::Continuous { .. } => *effect /= divisor,
                }
                explained += divisor * *effect * *effect;
            }
            // Ignore cancellation noise in the action effects before normalizing.
            if explained <= f64::EPSILON * (squares + self.n * mean * mean) {
                row.fill(0.);
                continue;
            }
            let variance = squares / self.n;
            let r2 = (explained / self.n / (variance + 1e-5)).clamp(0., 1.);
            let reliability = r2.sqrt();
            let power = explained * r2;
            if let Some(jumps) = &mut self.jumps {
                jumps.control(k, coord, power, reliability);
            }
            total += power;
            if power > peak {
                peak = power;
                fraction = r2;
                winner = coord;
            }
            for m in row {
                *m *= reliability;
            }
        }
        let (mut slopes, supported) = EpisodeMoments::slopes(moments);
        let directional = self
            .progress
            .as_ref()
            .and_then(|progress| progress.apply(&self.actions, &mut slopes, &mut self.cross));
        let reversal = self.reversal(k, directional);
        if directional.is_none() && reversal.is_none() {
            let tracking = (space.is_discrete() || dim == 1)
                && self.n >= (4 * dim).max(32) as f64
                && peak > 0.9 * total
                && fraction > 1. / 3.
                && self.focus_axis(winner, &mut slopes, &supported);
            if !tracking {
                self.focus_jump(&mut slopes);
            }
        }
        let p = slopes.len() / 3;
        let mut w = vec![0.; 2 * p * dim];
        let mut pair = 0;
        for i in 0..k {
            for j in i + 1..k {
                for axis in 0..2 {
                    let ix = axis * p + pair;
                    let slope = slopes[ix] + slopes[2 * p + pair];
                    for a in 0..dim {
                        let at = axis * k * dim + a;
                        let delta = self.cross[at + j * dim] - self.cross[at + i * dim];
                        w[ix * dim + a] = slope * delta;
                    }
                }
                pair += 1;
            }
        }
        ensure_omni!(w.iter().all(|x| x.is_finite()), "non-finite motion scores");
        Ok((w, reversal))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{OmniRlEpisode, OmniRlFeatureMode};
    use folo_core::Tensor;
    use folo_data::world::{Action, DoneFlag};
    use folo_world::WorldActionConfig;

    #[test]
    fn single_axis_tracking_uses_the_gap_in_either_class_order() {
        let space = ActionSpace::Discrete { names: vec!["minus".into(), "plus".into()] };
        for (controlled, axis) in [(0, 0), (1, 1)] {
            let mut motion = Motion::new(2, &space);
            let mut episodes = Vec::new();
            let order: f32 = if controlled == 0 { 1. } else { -1. };
            for gap in [0.25, 0.75, 0.25, 0.75] {
                // High return means a small controllable gap but a large
                // radius. Adding the radial slope would reverse the preference.
                let mut features = [[0.0f32; 7]; 17];
                for (t, row) in features.iter_mut().enumerate() {
                    let x = if t % 2 == 0 { 0.1 } else { 0. };
                    let y = if gap < 0.5 { 0.9 } else { 0.05 } + 0.08 * ((t / 2) % 2) as f32;
                    row[2 * axis + controlled] = x;
                    row[2 * axis + 1 - controlled] = gap;
                    row[2 * (1 - axis) + 1 - controlled] = y;
                    row[4 + axis] = order * (gap - x);
                    row[5 - axis] = order * y;
                    row[6] = (gap - x).hypot(y);
                }
                let trace = MotionTrace {
                    features: features.as_flattened(),
                    feature_dim: 7,
                    discrete: &[0, 1].repeat(8),
                    continuous: &[],
                    rewards: &[1. - gap; 16],
                    dones: &[DoneFlag::Running; 16],
                };
                motion.observe(trace, 2, &space);
                episodes.push(EpisodeMoments::new(trace, 3));
            }
            let (w, rev) = motion.scores(&episodes, 2, &space).unwrap();
            assert!(rev.is_none());
            assert!(w[2 * axis] * f64::from(order) < 0. && w[2 * axis + 1] * f64::from(order) > 0.);
            assert_eq!(&w[2 * (1 - axis)..2 * (1 - axis) + 2], &[0., 0.]);
        }
    }

    #[test]
    fn reward_for_proximity_favors_motion_towards_either_side() {
        let space = ActionSpace::Discrete { names: vec!["left".into(), "right".into()] };
        let config = OmniActorCriticConfig {
            action: WorldActionConfig::Discrete { num_actions: 2 },
            feature_dim: 19,
            feature_mode: OmniRlFeatureMode::ObjectRelations,
            hidden_dim: 4,
            num_layers: 1,
            ..Default::default()
        };
        let make = |delta: f32| {
            let mut features = vec![0.; 19];
            features[16] = delta;
            features[18] = delta.abs();
            features
        };
        let mut motion = Motion::new(2, &space);
        let mut moments = Vec::new();
        // Equal coverage of both actions at both distances, so cloning is uninformative.
        for d in [0.125, 0.875] {
            for (a, shift) in [(0, -0.1), (1, 0.1)] {
                let mut row = make(d);
                let mut next = make(d - shift);
                next[0] = shift;
                row.extend(next);
                let ep = OmniRlEpisode {
                    num_frames: 2,
                    frame_shape: [1, 1, 1],
                    frames: vec![0., 0.],
                    actions_discrete: vec![a],
                    actions_continuous: vec![],
                    rewards: Some(vec![1. - d]),
                    dones: vec![DoneFlag::Running],
                };
                let cached = CachedRlEpisode::new(ep, row, 19, config.feature_mode, None, 1.);
                motion.observe((&cached).into(), 2, &space);
                moments.push(EpisodeMoments::new((&cached).into(), 3));
            }
        }
        let (weights, reversal) = motion.scores(&moments, 2, &space).unwrap();
        assert!(reversal.is_none());
        let ac = OmniActorCritic::new(config, &mut Rng::seed(1)).unwrap();
        ac.actor.set_motion_scores(&weights, 1, None).unwrap();
        let input = Tensor::from_vec([make(-0.4), make(0.4)].concat(), [2, 19]).unwrap();
        assert_eq!(
            ac.forward_actor(&input).unwrap().greedy_actions(&space).unwrap(),
            [Action::Discrete(0), Action::Discrete(1)]
        );
        assert!(ac.actor.set_motion_scores(&[0.; 4], 1, None).is_err());
    }

    #[test]
    fn reversed_motion_can_override_an_attractive_pair() {
        let space = ActionSpace::Discrete { names: vec!["left".into(), "right".into()] };
        let mut motion = Motion::new(2, &space);
        // Class one normally moves left under action zero and right under action one.
        motion.cross[2] = -0.1;
        motion.cross[3] = 0.1;
        let mut change = [[0.; 2]; MAX_GEOSPATIAL_PAIRWISE_CLASSES];
        change[1][0] = 0.1;
        // It is to the right of class zero. Asking it to move left moves it farther right.
        for n in 1..=16 {
            motion.responses.observe(n, 0, change, &[0.5, 0., 0.5]);
            if n == 1 {
                assert!(motion.reversal(2, None).is_none());
            }
        }
        // A slower rightward command can have a negative centered response.
        // Repeated rightward motion alone must not activate a reversal.
        for n in 17..=32 {
            motion.responses.observe(n, 0, change, &[-0.5, 0., 0.5]);
        }
        assert!(motion.reversal(2, None).is_none());
        change[1][0] = 0.15;
        for n in 33..=96 {
            motion.responses.observe(n, 1, change, &[0.5, 0., 0.5]);
        }
        // Only the other action has shown movement in its usual direction.
        assert!(motion.reversal(2, None).is_none());
        change[1][0] = -0.1;
        for n in 97..=160 {
            motion.responses.observe(n, 0, change, &[-0.5, 0., 0.5]);
        }
        for n in 161..=176 {
            motion.responses.observe(n, 1, change, &[-0.5, 0., 0.5]);
        }
        let reversal = motion.reversal(2, None).unwrap();
        let config = OmniActorCriticConfig {
            action: WorldActionConfig::Discrete { num_actions: 2 },
            feature_dim: 19,
            feature_mode: OmniRlFeatureMode::ObjectRelations,
            hidden_dim: 14,
            num_layers: 1,
            ..Default::default()
        };
        let ac = OmniActorCritic::new(config, &mut Rng::seed(1)).unwrap();
        // Without a penalty, positive dx favors left and negative dx favors right.
        ac.actor.set_motion_scores(&[1., -1., 0., 0.], 1, Some(&reversal)).unwrap();
        let mut rows = vec![0.; 38];
        rows[16..19].copy_from_slice(&[0.5, 0., 0.5]);
        rows[35..38].copy_from_slice(&[-0.5, 0., 0.5]);
        let x = Tensor::from_vec(rows, [2, 19]).unwrap();
        assert_eq!(
            ac.forward_actor(&x).unwrap().greedy_actions(&space).unwrap(),
            [Action::Discrete(1), Action::Discrete(0)]
        );
    }

    #[test]
    fn constant_returns_cannot_be_normalized_into_a_preference() {
        let episodes: Vec<_> = [0., 0., 0., 0., 0.25, 0.25]
            .into_iter()
            .map(|x| {
                let episode = OmniRlEpisode {
                    num_frames: 2,
                    frame_shape: [1, 1, 1],
                    frames: vec![0., 0.],
                    actions_discrete: vec![0],
                    actions_continuous: vec![],
                    rewards: Some(vec![5.]),
                    dones: vec![DoneFlag::Running],
                };
                let cached = CachedRlEpisode::new(
                    episode,
                    vec![x, 0.],
                    1,
                    OmniRlFeatureMode::ObjectRelations,
                    None,
                    1.,
                );
                EpisodeMoments::new((&cached).into(), 1)
            })
            .collect();
        assert_eq!(EpisodeMoments::slopes(&episodes), (vec![0.], vec![false]));
    }

    #[test]
    fn continuous_fit_separates_fixed_drift_from_controlled_motion() {
        let space =
            ActionSpace::Continuous { dim: 1, names: vec!["control".into()], low: vec![-1.], high: vec![1.] };
        let mut motion = Motion::new(2, &space);
        // A rare change of control affects only the vertical displacement. The
        // fixed horizontal drift is a difference of two representable f32 values.
        for (count, delta) in [(1, 1. / 8192.), (4095, 0.)] {
            let episode = OmniRlEpisode {
                num_frames: 2,
                frame_shape: [1, 1, 1],
                frames: vec![0., 0.],
                actions_discrete: vec![],
                actions_continuous: vec![0.75 + delta],
                rewards: Some(vec![1.]),
                dones: vec![DoneFlag::Running],
            };
            let features = vec![2_f32.powi(-44), 0., 0., 0., 0.125, 0., delta, 0.];
            let cached =
                CachedRlEpisode::new(episode, features, 4, OmniRlFeatureMode::ObjectRelations, None, 1.);
            for _ in 0..count {
                motion.observe((&cached).into(), 2, &space);
            }
        }
        assert_eq!(motion.cross[0], 0.);
        assert!(motion.actions[0][1] > 1e-8);
        assert!((motion.cross[2] / motion.actions[0][1] - 1.).abs() < 1e-8);
    }
}
