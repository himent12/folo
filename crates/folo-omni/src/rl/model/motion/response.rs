//! Identify a relation that reverses an action's usual direction of travel.
//! Use a uniform sample because the usual direction is known only after the fit.

use folo_core::rng::Rng;

use super::{MAX_GEOSPATIAL_PAIRWISE_CLASSES as K, Motion};

const PAIRS: usize = K * (K - 1) / 2;
const CAP: usize = 4096;
// Four signed axes and one shared radius for actions with no clear direction.
pub(in crate::rl::model) const BASIS: usize = 5;

// Signed axes are ±1 for horizontal and ±2 for vertical. A zero denotes no clear direction.
crate::short_fns!(fn direction(x: f64, y: f64) -> i8 => { if x.abs() >= y.abs() { if x < 0. { -1 } else { 1 } } else if y < 0. { -2 } else { 2 } };);

crate::pub_structs! {
    struct Sample { action: usize, change: [[f32; 2]; K], bearings: [i8; PAIRS], }
    /// The pair index and the projection of each action onto that pair's axes.
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub(in crate::rl::model) struct Reversal { pub pair: usize, pub factors: Vec<[f32; BASIS]>, }
    pub(super) struct Responses { rng: Rng, sample: Vec<Sample>, }
}

impl Responses {
    crate::short_fns!(pub(super) fn new() -> Self => { Self { rng: Rng::seed(0), sample: Vec::new() } };);

    pub(super) fn observe(&mut self, seen: u64, action: usize, change: [[f32; 2]; K], relations: &[f32]) {
        let slot = if seen <= CAP as u64 { seen - 1 } else { self.rng.below(seen) };
        if slot >= CAP as u64 {
            return;
        }
        let mut bearings = [0; PAIRS];
        let p = relations.len() / 3;
        for i in 0..p {
            if relations[i + 2 * p] > 0.05 {
                bearings[i] = direction(relations[i].into(), relations[i + p].into());
            }
        }
        let row = Sample { action, change, bearings };
        if self.sample.len() < CAP {
            self.sample.push(row);
        } else {
            self.sample[slot as usize] = row;
        }
    }
}

// Mean-centering can label a slower rightward action as leftward. Check
// raw motion under the same command when the neighbor is elsewhere.
crate::pub_structs! {
    #[derive(Default, Clone, Copy)]
    struct Evidence { n: usize, sum: f64, squares: f64, other: f64, other_squares: f64, opposed: bool, }
}

impl Evidence {
    crate::short_fns!(fn supported(&self) -> bool => self.other > 3. * self.other_squares.sqrt(););

    // Four ordinary responses (one per learned direction) need more than
    // four effective moves each. Require net opposition in three directions
    // before borrowing strength. The pooled reversal test still applies.
    crate::short_fns!(fn share(evidence: &[Self]) -> bool => evidence.iter().filter(|e| e.other > 2. * e.other_squares.sqrt()).count() == 4 && evidence.iter().filter(|e| e.sum < 0.).count() >= 3;);

    fn reverses(&self, shared: bool, n: usize, sum: f64) -> bool {
        if !shared {
            return self.supported() && self.sum < 0.;
        }
        if self.sum < 0. {
            return true;
        }
        // Smooth an ambiguous direction with two observations at the mean
        // of the other directions. Never invent a reversal from a slowdown
        // or override more than two effective moves in the usual direction.
        if !self.opposed || self.sum * self.sum > 2. * self.squares {
            return false;
        }
        self.sum + 2. * (sum - self.sum) / ((n - self.n) as f64) < 0.
    }
}

impl Motion {
    pub(super) fn reversal(&self, k: usize, directional: Option<usize>) -> Option<Reversal> {
        if self.responses.sample.is_empty() {
            return None;
        }
        let dim = self.actions.len();
        let (xs, ys) = self.cross.split_at(k * dim);
        let max_sq = xs.iter().zip(ys).map(|(x, y)| x * x + y * y).fold(0., f64::max);
        let axes: Vec<_> = xs
            .iter()
            .zip(ys)
            .map(|(&x, &y)| if x * x + y * y > 0.04 * max_sq { direction(x, y) } else { 0 })
            .collect();
        let mut evidence = vec![Evidence::default(); dim];
        let mut supported = vec![false; dim];
        let mut best = 0.;
        let mut found = None;
        let mut pair = 0;
        for i in 0..k {
            for j in i + 1..k {
                // Both directions, including cases where the controlled class is second.
                for (anchor, sign) in [(i, 1), (j, -1)] {
                    let controls = &axes[anchor * dim..(anchor + 1) * dim];
                    evidence.fill(Evidence::default());
                    for row in &self.responses.sample {
                        let axis = controls[row.action];
                        let bearing = sign * row.bearings[pair];
                        if axis == 0 || bearing == 0 {
                            continue;
                        }
                        let dx = row.change[anchor][axis.unsigned_abs() as usize - 1];
                        let toward = f64::from(dx) * f64::from(axis.signum());
                        let e = &mut evidence[row.action];
                        if axis == bearing {
                            e.n += 1;
                            e.opposed |= toward < 0.;
                            e.sum += toward;
                            e.squares += toward * toward;
                        } else {
                            e.other += toward;
                            e.other_squares += toward * toward;
                        }
                    }
                    let shared = directional == Some(anchor) && Evidence::share(&evidence);
                    let (mut n, mut sum, mut squares) = (0, 0., 0.);
                    for e in evidence.iter().filter(|e| shared || e.supported()) {
                        n += e.n;
                        sum += e.sum;
                        squares += e.squares;
                    }
                    // A single reversal is insufficient. Subtract three times
                    // the root sum of squares. This needs >9 observations even
                    // when every shift has the same magnitude and sign.
                    let margin = (-sum - 3. * squares.sqrt()) / n.max(1) as f64;
                    if margin > best {
                        best = margin;
                        found = Some((pair, sign, anchor));
                        for (active, e) in supported.iter_mut().zip(&evidence) {
                            *active = e.reverses(shared, n, sum);
                        }
                    }
                }
                pair += 1;
            }
        }
        found.map(|(pair, sign, anchor)| {
            let offset = anchor * dim;
            let factors = (offset..offset + dim)
                .map(|j| {
                    if axes[j] == 0 {
                        return [0., 0., 0., 0., 1.];
                    }
                    if !supported[j - offset] {
                        return [0.; BASIS];
                    }
                    // Project the unit control onto the four signed axes. Diagonal
                    // movements share the penalty across the two positive projections.
                    let scale = f64::from(sign) / xs[j].hypot(ys[j]);
                    let (x, y) = ((xs[j] * scale) as f32, (ys[j] * scale) as f32);
                    [(-x).max(0.), x.max(0.), (-y).max(0.), y.max(0.), 0.]
                })
                .collect();
            Reversal { pair, factors }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrow_only_for_an_ambiguous_command_that_has_moved_both_ways() {
        let usual =
            Evidence { n: 10, sum: -1., squares: 0.1, other: 1.6, other_squares: 0.16, opposed: true };
        let mut rows = [usual; 4];
        // Six ordinary moves and two conflicting attempts toward the neighbor.
        rows[3] =
            Evidence { n: 2, sum: 0.08, squares: 0.0104, other: 0.6, other_squares: 0.06, opposed: true };
        assert!(!rows[3].supported());
        assert!(Evidence::share(&rows));
        assert!(rows[3].reverses(true, 32, -2.92));
        assert!(!rows[3].reverses(false, 32, -2.92));

        // Even a very slow command is not a reversal if it only moved forward.
        rows[3].opposed = false;
        assert!(!rows[3].reverses(true, 32, -2.92));
        // A second ambiguous direction rules out pooling.
        rows[2].sum = 0.;
        assert!(!Evidence::share(&rows));
    }
}
