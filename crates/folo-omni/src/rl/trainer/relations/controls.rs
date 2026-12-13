//! Columns of the motion regression. A discrete row is one-hot. For a continuous
//! command, subtract its empirical mean after mapping its bounds to [-1, 1].
use folo_data::world::ActionSpace;

use super::{CachedRlEpisode, Moments};

#[derive(Default)]
pub(super) struct Input {
    low: f64,
    span: f64,
    stats: Moments,
    signs: [usize; 2],
}

impl Input {
    fn unit(&self, x: f32) -> f64 {
        if self.span > 0.0 { 2.0 * (f64::from(x) - self.low) / self.span - 1.0 } else { 0.0 }
    }
}

pub(super) enum Controls {
    Discrete(Vec<usize>),
    Continuous { axes: Vec<Input>, moves: usize },
}

impl Controls {
    pub(super) fn new(space: &ActionSpace) -> Self {
        match space {
            ActionSpace::Discrete { names } => Self::Discrete(vec![0; names.len()]),
            ActionSpace::Continuous { low, high, .. } => {
                let axes = low
                    .iter()
                    .zip(high)
                    .map(|(&l, &h)| Input {
                        low: f64::from(l),
                        span: f64::from(h) - f64::from(l),
                        ..Default::default()
                    })
                    .collect();
                Self::Continuous { axes, moves: 0 }
            }
        }
    }

    pub(super) fn observe(&mut self, ep: &CachedRlEpisode, t: usize) {
        match self {
            Self::Discrete(counts) => counts[ep.episode.actions_discrete[t] as usize] += 1,
            Self::Continuous { axes, moves } => {
                *moves += 1;
                let row = &ep.episode.actions_continuous[t * axes.len()..];
                for (axis, &value) in axes.iter_mut().zip(row) {
                    let x = axis.unit(value);
                    axis.stats.add(x, *moves as f64);
                    if x != 0.0 {
                        axis.signs[usize::from(x > 0.0)] += 1;
                    }
                }
            }
        }
    }

    pub(super) fn supported(&self) -> Vec<usize> {
        match self {
            Self::Discrete(counts) => (0..counts.len()).filter(|&a| counts[a] >= 2).collect(),
            Self::Continuous { axes, moves } => (0..axes.len())
                .filter(|&j| axes[j].signs.iter().all(|&n| n >= 2) && axes[j].stats.ss > *moves as f64 * 1e-6)
                .collect(),
        }
    }

    // The caller reuses the same storage for every transition.
    pub(super) fn row(
        &self,
        ep: &CachedRlEpisode,
        t: usize,
        supported: &[usize],
        out: &mut Vec<(usize, f64)>,
    ) {
        match self {
            Self::Discrete(counts) => {
                let a = ep.episode.actions_discrete[t] as usize;
                if counts[a] >= 2 {
                    out.push((a, 1.0));
                }
            }
            Self::Continuous { axes, .. } => {
                let cmd = &ep.episode.actions_continuous[t * axes.len()..];
                out.extend(supported.iter().map(|&a| (a, axes[a].unit(cmd[a]) - axes[a].stats.mean)));
            }
        }
    }

    // Return the estimated action effect and the weight for its explained energy.
    pub(super) fn effect(&self, a: usize, sum: f64, mean: f64) -> (f64, f64) {
        match self {
            Self::Discrete(counts) => (sum / counts[a] as f64 - mean, counts[a] as f64),
            Self::Continuous { axes, .. } => (sum / axes[a].stats.ss, axes[a].stats.ss),
        }
    }
}

// A directional guide should steer confidently in *both* directions on
// the observations in replay. Compare twice the weaker sign's energy with
// the observed variance, capped at the variance of uniform exploration.
// This rejects small and one-sided recommendations after row normalization.
pub(super) fn retain_balanced(
    episodes: &[CachedRlEpisode],
    axes: &[Input],
    start: usize,
    moves: usize,
    supported: &mut Vec<usize>,
    weights: &mut Vec<f64>,
) {
    let width = weights.len() / supported.len();
    let mut power = vec![[0.0_f64; 2]; supported.len()];
    for ep in episodes {
        if ep.scored_rewards.is_none() {
            continue;
        }
        for (t, done) in ep.episode.dones.iter().enumerate() {
            if done.is_done() {
                continue;
            }
            let local = &ep.feature_slice(t)[start..][..width];
            for (bins, row) in power.iter_mut().zip(weights.chunks_exact(width)) {
                let v = row.iter().zip(local).map(|(w, &x)| w * f64::from(x)).sum::<f64>().tanh();
                bins[usize::from(v > 0.0)] += v * v;
            }
        }
    }
    let mut keep = 0;
    for (i, [negative, positive]) in power.into_iter().enumerate() {
        let a = supported[i];
        if 2.0 * positive.min(negative) >= axes[a].stats.ss.min(moves as f64 / 3.0) {
            weights.copy_within(i * width..(i + 1) * width, keep * width);
            supported[keep] = a;
            keep += 1;
        }
    }
    supported.truncate(keep);
    weights.truncate(keep * width);
}
