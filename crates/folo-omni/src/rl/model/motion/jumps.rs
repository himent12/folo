//! Learn the target of a sparse reward from a change in its position at contact.

use folo_data::world::ActionSpace;

use super::{MAX_GEOSPATIAL_PAIRWISE_CLASSES, Motion, MotionTrace};

#[derive(Clone, Copy, Default)]
struct Axis {
    total: f64,
    peak: f64,
    source: usize,
    reliability: f64,
}

// Previous displacement conditioned on a discrete action. The current
// displacement's mean is already maintained in Motion::cross.
#[derive(Clone, Default)]
struct Lag {
    mean: f64,
    squares: f64,
    cross: f64,
}

pub(super) struct Jumps {
    hits: f64,
    motion: [[f64; 2]; MAX_GEOSPATIAL_PAIRWISE_CLASSES],
    separation: Vec<f64>,
    axes: [Axis; 2],
    lag: Vec<Lag>,
}

impl Jumps {
    pub(super) fn new(k: usize, space: &ActionSpace) -> Option<Self> {
        let dim = space.size();
        let lag = match space {
            ActionSpace::Discrete { .. } if dim >= 4 => vec![Lag::default(); 2 * k * dim],
            ActionSpace::Continuous { .. } if dim == 2 => Vec::new(),
            _ => return None,
        };
        Some(Self {
            hits: 0.,
            motion: [[0.; 2]; MAX_GEOSPATIAL_PAIRWISE_CLASSES],
            separation: vec![0.; k * (k - 1) / 2],
            axes: [Axis::default(); 2],
            lag,
        })
    }

    // Welford co-moment within this command. Pair the old residual
    // of the previous displacement with the updated residual of the new one.
    pub(super) fn carry(&mut self, index: usize, last: f64, count: f64, residual: f64) {
        let lag = &mut self.lag[index];
        let d = last - lag.mean;
        lag.mean += d / count;
        lag.squares += d * (last - lag.mean);
        lag.cross += d * residual;
    }

    pub(super) fn control(&mut self, k: usize, coord: usize, power: f64, reliability: f64) {
        let axis = &mut self.axes[coord / k];
        axis.total += power;
        if power > axis.peak {
            axis.peak = power;
            axis.source = coord % k;
            axis.reliability = reliability;
        }
    }

    // Estimate momentum after removing each command's conditional mean
    // from both displacements. A repeated command otherwise looks like
    // passive motion and a turn inherits the previous command's heading.
    fn impulses(&self, motion: &Motion, source: usize) -> Option<Vec<[f64; 2]>> {
        let k = motion.shifts.len() / 2;
        let dim = motion.actions.len();
        let mut out = vec![[0.; 2]; dim];
        for (a, axis) in self.axes.iter().enumerate() {
            let start = (a * k + source) * dim;
            let effects = &motion.cross[start..start + dim];
            if self.lag.is_empty() {
                for (row, &effect) in out.iter_mut().zip(effects) {
                    row[a] = effect;
                }
                continue;
            }
            let lags = &self.lag[start..start + dim];
            let mut prior = 0.;
            let mut squares = 0.;
            let mut cross = 0.;
            for (lag, &[count, _]) in lags.iter().zip(&motion.actions) {
                prior += count * lag.mean;
                squares += lag.squares;
                cross += lag.cross;
            }
            let keep = (cross / (squares + 1e-5 * motion.n)).clamp(0., 1.);
            for ((row, &effect), lag) in out.iter_mut().zip(effects).zip(lags) {
                row[a] = effect / axis.reliability - keep * (lag.mean - prior / motion.n);
            }
        }
        // Equalize strong directions without turning a small residual
        // from a neutral command into a full-strength direction.
        let norm = |v: &[f64; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
        let peak = out.iter().map(norm).fold(0., f64::max);
        if peak < 1e-6 {
            return None;
        }
        for v in &mut out {
            let d = norm(v).max(0.7 * peak);
            v[0] /= d;
            v[1] /= d;
        }
        Some(out)
    }
}

impl Motion {
    pub(super) fn observe_jumps(&mut self, ep: MotionTrace<'_>, t: usize, shift: &[[f32; 2]]) {
        if ep.rewards[t] < 0. {
            self.jumps = None;
            return;
        }
        let Some(j) = &mut self.jumps else { return };
        let hit = ep.rewards[t] > 0.;
        if hit {
            j.hits += 1.;
            let offset = ep.feature_dim - j.separation.len();
            let (before, after) = (ep.row(t), ep.row(t + 1));
            for (p, sum) in j.separation.iter_mut().enumerate() {
                *sum += f64::from(after[offset + p] - before[offset + p]);
            }
        }
        for (i, &[x, y]) in shift.iter().enumerate() {
            let length = (f64::from(x).powi(2) + f64::from(y).powi(2)).sqrt();
            j.motion[i][usize::from(hit)] += length / (length + 0.04);
        }
    }

    pub(super) fn focus_jump(&mut self, slopes: &mut [f64]) {
        let Some(j) = &self.jumps else { return };
        if j.hits < 2. || 10. * j.hits > self.n || self.n < 32. {
            return;
        }
        let source = j.axes[0].source;
        if !j
            .axes
            .iter()
            .all(|a| a.source == source && a.peak * 3. > 2. * a.total && a.reliability * a.reliability > 0.1)
        {
            return;
        }
        // The target should jump at collection and be relatively still at
        // other times. Ambiguous changes (such as a camera cut) are weak evidence.
        let k = self.shifts.len() / 2;
        let (mut target, mut peak, mut next) = (0, 0., 0.);
        for (i, &[other, hit]) in j.motion[..k].iter().enumerate() {
            let d = hit / j.hits - other / (self.n - j.hits);
            if d > peak {
                next = peak;
                peak = d;
                target = i;
            } else if d > next {
                next = d;
            }
        }
        if source == target || peak < 1. / 3. || peak <= 1.5 * next {
            return;
        }
        let (i, m) = (source.min(target), source.max(target));
        let pair = i * (2 * k - i - 1) / 2 + (m - i - 1);
        if j.separation[pair] <= 0. {
            return;
        }
        let Some(effects) = j.impulses(self, source) else { return };
        slopes.fill(0.);
        slopes[2 * j.separation.len() + pair] = -1.;
        self.cross.fill(0.);
        for (a, [dx, dy]) in effects.into_iter().enumerate() {
            self.cross[source * self.actions.len() + a] = dx;
            self.cross[(source + k) * self.actions.len() + a] = dy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::model::motion::EpisodeMoments;
    use folo_data::world::DoneFlag;

    #[test]
    fn a_dominant_axis_without_a_tracking_target_still_allows_reward_jumps() {
        let space = ActionSpace::Discrete { names: (0..4).map(|i| i.to_string()).collect() };
        let mut fit = Motion::new(2, &space);
        let mut rows = [[0_f32; 7]; 33];
        for (t, row) in rows.iter_mut().enumerate() {
            // Horizontal control dominates, but the same object also owns
            // the smaller vertical motion. There is no transverse target.
            let x = if t % 4 == 1 { 0.125 } else { 0. };
            let y = if t % 4 == 3 { 0.015625 } else { 0. };
            let goal = match t {
                31 => 0.5,
                32 => 0.875,
                _ => 0.25,
            };
            let gap: f32 = goal - x;
            *row = [x, goal, y, 0., gap, -y, gap.hypot(y)];
        }
        let mut rewards = [0.; 32];
        rewards[31] = 1.;
        let trace = MotionTrace {
            features: rows.as_flattened(),
            feature_dim: 7,
            discrete: &[0, 1, 2, 3].repeat(8),
            continuous: &[],
            rewards: &rewards,
            dones: &[DoneFlag::Running; 32],
        };
        let episodes = [(); 2].map(|()| {
            fit.observe(trace, 2, &space);
            EpisodeMoments::new(trace, 3)
        });
        let (w, _) = fit.scores(&episodes, 2, &space).unwrap();
        assert!(w[0] > 0. && w[1] < 0., "move toward the target to the right: {w:?}");
    }

    #[test]
    fn reward_jump_identifies_the_target_and_removes_carried_motion() {
        let space = ActionSpace::Discrete { names: (0..4).map(|i| i.to_string()).collect() };
        let mut fit = Motion::new(2, &space);
        // The second object coasts through turns. Actions are held for
        // two steps, so the previous velocity is correlated with the action.
        let commands = [0, 0, 2, 2, 1, 1, 3, 3].repeat(8);
        let mut rows = [[0_f32; 7]; 65];
        let mut rewards = [0.; 64];
        let (mut x, mut y, mut vx, mut vy) = (0., 0., 0., 0.);
        for (t, row) in rows.iter_mut().enumerate() {
            let goal = if t % 32 == 8 { 0.8 } else { 0. };
            let dx: f32 = x - goal;
            *row = [goal, x, 0., y, dx, y, dx.hypot(y)];
            if t == commands.len() {
                break;
            }
            let [u, v] = [[-1., 0.], [1., 0.], [0., -1.], [0., 1.]][commands[t] as usize];
            vx = 0.75 * vx + 0.03 * u;
            vy = 0.75 * vy + 0.03 * v;
            x += vx;
            y += vy;
            if t % 32 == 7 {
                rewards[t] = 1.;
            }
        }
        let trace = MotionTrace {
            features: rows.as_flattened(),
            feature_dim: 7,
            discrete: &commands,
            continuous: &[],
            rewards: &rewards,
            dones: &[DoneFlag::Running; 64],
        };
        fit.observe(trace, 2, &space);
        let (w, _) = fit.scores(&[EpisodeMoments::new(trace, 3)], 2, &space).unwrap();
        assert!(w[0] > 0.9 && w[1] < -0.9 && w[6] > 0.9 && w[7] < -0.9);
        for i in [2, 3, 4, 5] {
            assert!(w[i].abs() < 0.1, "orthogonal weight {i} = {}", w[i]);
        }
    }
}
