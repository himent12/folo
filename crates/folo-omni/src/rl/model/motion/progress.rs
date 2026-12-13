//! Detect dense feedback on motion along four independently controlled directions.

use folo_data::world::ActionSpace;

// The sign of a zero distance or a zero reward should contribute nothing.
fn sign(x: f32) -> f64 {
    if x == 0. { 0. } else { f64::from(x.signum()) }
}

pub(super) struct Progress {
    k: usize,
    // Counts by action and object for left, right, up and down.
    directions: Vec<[usize; 4]>,
    // Sum of distance changes, their squares, and their products with signed reward.
    moments: Vec<[f64; 3]>,
    rewards: [f64; 2],
}

impl Progress {
    pub(super) fn new(k: usize, actions: &ActionSpace) -> Option<Self> {
        let ActionSpace::Discrete { names } = actions else { return None };
        (names.len() >= 4).then(|| Self {
            k,
            directions: vec![[0; 4]; k * names.len()],
            moments: vec![[0.; 3]; k * (k - 1) / 2],
            rewards: [0.; 2],
        })
    }

    pub(super) fn observe(&mut self, action: usize, delta: &[[f32; 2]], z: &[f32], reward: f32) {
        let r = sign(reward);
        self.rewards[0] += r;
        self.rewards[1] += r * r;
        let pairs = self.moments.len();
        let mut pair = 0;
        for (i, &[x, y]) in delta.iter().enumerate() {
            let (offset, d) = if x.abs() >= y.abs() { (0, x) } else { (2, y) };
            if d.abs() > 0.01 {
                self.directions[action * self.k + i][offset + usize::from(d > 0.)] += 1;
            }
            for &[next_x, next_y] in &delta[i + 1..] {
                let (dx, dy) = (f64::from(next_x - x), f64::from(next_y - y));
                // First-order change in Manhattan distance per unit of relative motion.
                let step = (sign(z[pair]) * dx + sign(z[pair + pairs]) * dy) / (dx.hypot(dy) + 0.01);
                let m = &mut self.moments[pair];
                m[0] += step;
                m[1] += step * step;
                m[2] += step * r;
                pair += 1;
            }
        }
    }

    // A negative correlation rewards approach. A positive one rewards separation.
    fn strongest(&self, n: f64) -> Option<(usize, usize, usize, f64)> {
        let mean = self.rewards[0] / n;
        let var = self.rewards[1] / n - mean * mean;
        if var <= 0. {
            return None;
        }
        let mut best = 0.5;
        let mut matched = None;
        let mut pair = 0;
        for i in 0..self.k {
            for j in i + 1..self.k {
                let [x, xx, xr] = self.moments[pair];
                let v = (xx / n - (x / n).powi(2)).max(0.);
                let corr = (xr / n - mean * x / n) / (var * (v + 1e-5)).sqrt();
                if corr.abs() > best {
                    best = corr.abs();
                    matched = Some((i, j, pair, corr));
                }
                pair += 1;
            }
        }
        matched
    }

    // Find the action most likely to produce each direction. Require four distinct
    // winners. The one-in-four reference is a heuristic after selecting the actions.
    fn controls(&self, counts: &[[f64; 2]], object: usize) -> Option<[usize; 4]> {
        let mut actions = [0; 4];
        let mut seen = 0.;
        let mut hits = 0.;
        for (direction, chosen) in actions.iter_mut().enumerate() {
            let mut top = 0.;
            for (a, &[count, _]) in counts.iter().enumerate() {
                let n = self.directions[a * self.k + object][direction] as f64;
                let p = n / count;
                if p > top {
                    top = p;
                    *chosen = a;
                }
            }
            let n = counts[*chosen][0];
            if n < 3. || top == 0. {
                return None;
            }
            seen += n;
            hits += top * n;
        }
        if (1..4).any(|i| actions[..i].contains(&actions[i]))
            || hits <= 0.25 * seen + 3. * (0.1875 * seen).sqrt()
        {
            return None;
        }
        Some(actions)
    }

    /// Replace the noisy average motion only for a clear direction signal from
    /// exactly one of the objects. Otherwise keep all existing scores unchanged.
    pub(super) fn apply(&self, counts: &[[f64; 2]], slopes: &mut [f64], effects: &mut [f64]) {
        let n = counts.iter().map(|row| row[0]).sum();
        let Some((i, j, pair, corr)) = self.strongest(n) else { return };
        let (object, winners) = match (self.controls(counts, i), self.controls(counts, j)) {
            (Some(w), None) => (i, w),
            (None, Some(w)) => (j, w),
            _ => return,
        };
        slopes.fill(0.);
        slopes[2 * self.moments.len() + pair] = corr;
        effects.fill(0.);
        for (direction, &a) in winners.iter().enumerate() {
            let c = object + (direction / 2) * self.k;
            effects[c * counts.len() + a] = if direction % 2 == 0 { -1. } else { 1. };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_follows_reward_sign_even_when_the_second_object_moves() {
        let actions = ActionSpace::Discrete { names: (0..4).map(|i| format!("a{i}")).collect() };
        // Move object 1 down, left, up, right. It starts below and to the right.
        let shifts = [[0., 0.1], [-0.1, 0.], [0., -0.1], [0.1, 0.]];
        for sign in [-1., 0., 1.] {
            let mut progress = Progress::new(2, &actions).unwrap();
            for _ in 0..4 {
                for (a, [x, y]) in shifts.into_iter().enumerate() {
                    progress.observe(a, &[[0., 0.], [x, y]], &[0.4, 0.3, 0.5], sign * (x + y));
                }
            }
            let mut slopes = [1., 0., 0.];
            let mut effects = [0.; 16];
            progress.apply(&[[4., 0.]; 4], &mut slopes, &mut effects);
            if sign == 0. {
                assert_eq!(slopes, [1., 0., 0.]);
                assert_eq!(effects, [0.; 16]);
            } else {
                assert_eq!(&slopes[..2], &[0., 0.]);
                assert!(slopes[2] * f64::from(sign) > 0.99);
                assert_eq!(&effects[4..8], &[0., -1., 0., 1.]);
                assert_eq!(&effects[12..], &[1., 0., -1., 0.]);
            }
        }
    }
}
