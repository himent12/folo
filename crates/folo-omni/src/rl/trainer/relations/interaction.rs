//! Learn whether a command's effect changes with an observed relative position.
//! Subtract the effect of position shared by all commands before trusting a cue.

use super::{CachedRlEpisode, Device, Result, Tensor};

type XY = [f64; 2];
type Slopes = [XY; 2]; // [cue axis][motion axis]

#[derive(Default, Clone)]
struct Fit {
    mean: XY,
    xx: [f64; 3], // symmetric input scatter matrix
    xy: Slopes,
}

impl Fit {
    // y is already centered within this action. Centering x later leaves xy unchanged.
    fn add(&mut self, x: XY, y: XY) {
        self.xx[0] += x[0] * x[0];
        self.xx[1] += x[0] * x[1];
        self.xx[2] += x[1] * x[1];
        for (j, value) in x.into_iter().enumerate() {
            self.mean[j] += value;
            for (sum, outcome) in self.xy[j].iter_mut().zip(y) {
                *sum += value * outcome;
            }
        }
    }

    fn center_into(&mut self, count: f64, total: &mut Self) {
        self.mean = self.mean.map(|v| v / count);
        let [x, y] = self.mean;
        for ((v, t), c) in self.xx.iter_mut().zip(&mut total.xx).zip([x * x, x * y, y * y]) {
            *v -= count * c;
            *t += *v;
        }
        for (t, v) in total.xy.as_flattened_mut().iter_mut().zip(self.xy.as_flattened()) {
            *t += v;
        }
    }

    // A zero-variance axis has no slope. For two varying axes, check
    // 1 - corr² so the decision is independent of their units. Skip an
    // ill-conditioned fit instead of projecting out only part of the drift.
    fn slopes(&self, ridge: XY, count: f64) -> Option<Slopes> {
        let [xx, xy, yy] = self.xx;
        let a = xx.max(0.) + ridge[0] * count;
        let b = yy.max(0.) + ridge[1] * count;
        let [u, v] = self.xy;
        if a == 0. {
            return (b > 0.).then(|| [[0.; 2], v.map(|x| x / b)]);
        }
        if b == 0. {
            return Some([u.map(|x| x / a), [0.; 2]]);
        }
        let det = a * b - xy * xy;
        if det <= f64::EPSILON.sqrt() * a * b {
            return None;
        }
        Some([
            std::array::from_fn(|i| (b * u[i] - xy * v[i]) / det),
            std::array::from_fn(|i| (a * v[i] - xy * u[i]) / det),
        ])
    }

    // Xᵀ(Y - X B) = XᵀY - XᵀX B. Reuse the centered statistics so both
    // candidate selection and the final target use the same residuals.
    fn remove_drift(&mut self, common: Slopes) {
        let ([xx, xy, yy], [c0, c1], [xy0_row, xy1_row]) = (self.xx, common, &mut self.xy);
        for ((xy0, xy1), (&b0, &b1)) in xy0_row.iter_mut().zip(xy1_row).zip(c0.iter().zip(&c1)) {
            *xy0 -= xx * b0 + xy * b1;
            *xy1 -= xy * b0 + yy * b1;
        }
    }
}

pub(super) struct ConditionalMotion {
    pub(super) goal: usize,
    pub(super) cue: usize,
    pub(super) coeff: Tensor,
}

/// Sufficient statistics from the unconditional motion fit.
pub(super) struct Evidence<'a> {
    pub episodes: &'a [CachedRlEpisode],
    pub coords: &'a [(usize, usize)],
    pub classes: usize,
    pub counts: &'a [usize],
    pub supported: &'a [usize],
    pub sums: &'a [f64],
    pub gain: &'a [f64],
}

impl Evidence<'_> {
    fn count(&self, row: usize) -> f64 {
        self.counts[self.supported[row]] as f64
    }

    // One pass through real transitions. Fit only the strongest reward-weighted
    // pair as an outcome, so the cost is linear in the number of candidate cues.
    fn collect(&self, axes: [usize; 2], gain: XY) -> (Vec<Fit>, f64) {
        let width = self.coords.len();
        let pairs = width / 2;
        let mut rows = vec![usize::MAX; self.counts.len()];
        for (i, &a) in self.supported.iter().enumerate() {
            rows[a] = i;
        }
        let mut groups = vec![Fit::default(); self.supported.len() * pairs];
        let mut residual = 0.0;
        for ep in self.episodes {
            if ep.scored_rewards.is_none() {
                continue;
            }
            for (t, done) in ep.episode.dones.iter().enumerate() {
                let action = ep.episode.actions_discrete[t] as usize;
                let row = rows[action];
                if done.is_done() || row == usize::MAX {
                    continue;
                }
                let (now, next) = (ep.feature_slice(t), ep.feature_slice(t + 1));
                let y = axes.map(|p| {
                    let (i, j) = self.coords[p];
                    let gap = |s: &[f32]| f64::from(s[j]) - f64::from(s[i]);
                    gap(now) - gap(next) - self.sums[action * width + p] / self.count(row)
                });
                residual += (gain[0] * y[0]).powi(2) + (gain[1] * y[1]).powi(2);
                let local = &now[8 * self.classes..];
                for (p, stats) in groups[row * pairs..][..pairs].iter_mut().enumerate() {
                    stats.add([f64::from(local[p]), f64::from(local[p + pairs])], y);
                }
            }
        }
        (groups, residual)
    }

    // Remove the unpenalized common slope first. Independently shrinking
    // the full slopes would give unequal effects for the same drift when
    // actions span different ranges of a cue.
    fn select(&self, fits: &mut [Fit], moves: f64, gain: XY, mut best: f64) -> Option<(usize, XY)> {
        let pairs = self.coords.len() / 2;
        let mut winner = None;
        for cue in 0..pairs {
            let mut pooled = Fit::default();
            for (i, row) in fits.chunks_exact_mut(pairs).enumerate() {
                row[cue].center_into(self.count(i), &mut pooled);
            }
            let ridge = [pooled.xx[0], pooled.xx[2]].map(|s| 0.1 * (s / moves).max(1e-6));
            let Some(common) = pooled.slopes([0.; 2], moves) else { continue };
            let mut score = 0.;
            for (i, row) in fits.chunks_exact_mut(pairs).enumerate() {
                let r = &mut row[cue];
                r.remove_drift(common);
                let b = r.slopes(ridge, self.count(i)).unwrap_or_default();
                // Penalized reduction in residual energy at the ridge optimum.
                for (slope, cross) in b.iter().zip(r.xy) {
                    for (k, g) in gain.into_iter().enumerate() {
                        score += slope[k] * cross[k] * g * g;
                    }
                }
            }
            if score > best {
                best = score;
                winner = Some((cue, ridge));
            }
        }
        winner
    }
}

impl ConditionalMotion {
    pub(super) fn fit(
        f: Evidence<'_>,
        weights: &mut [f64],
        scale: &[f64],
        device: Device,
    ) -> Result<Option<Self>> {
        let width = f.coords.len();
        let pairs = width / 2;
        let n = f.supported.len();
        let moves = f.supported.iter().map(|&a| f.counts[a]).sum::<usize>() as f64;
        let power = |p: usize| {
            weights.chunks_exact(width).map(|row| row[p].powi(2) + row[p + pairs].powi(2)).sum::<f64>()
        };
        let goal = (0..pairs).max_by(|&i, &j| power(i).total_cmp(&power(j))).expect("nonzero prior");
        let axes = [goal, goal + pairs];
        let gain = axes.map(|p| f.gain[p]);
        let base = weights
            .chunks_exact(width)
            .enumerate()
            .map(|(i, row)| f.count(i) * axes.iter().map(|&p| row[p].powi(2)).sum::<f64>())
            .sum::<f64>();
        let (mut groups, residual) = f.collect(axes, gain);

        // Two extra slopes per additional action on each output axis.
        // Require a material gain over the fitted action effect even for large logs.
        let penalty = 2. * (n - 1) as f64 * moves.ln() / moves;
        let threshold = (0.25 * base).max(penalty * residual);
        let Some((cue, ridge)) = f.select(&mut groups, moves, gain, threshold) else {
            return Ok(None);
        };

        // Each affine correction is zero at its own action's mean cue. Remove
        // shared drift before applying the original per-action normalization.
        let mut slopes = vec![[[0.; 3]; 2]; n];
        let mut avg = [[0.; 3]; 2];
        for (i, slopes) in slopes.iter_mut().enumerate() {
            let r = &groups[i * pairs + cue];
            let b = r.slopes(ridge, f.count(i)).unwrap_or_default();
            for (k, mean) in avg.iter_mut().enumerate() {
                let (u, v) = (b[0][k], b[1][k]);
                slopes[k] = [-u * r.mean[0] - v * r.mean[1], u, v];
                for (m, value) in mean.iter_mut().zip(slopes[k]) {
                    *m += value * f.count(i) / moves;
                }
            }
        }
        let mut coeff = Vec::with_capacity(4 * n);
        for (i, row) in weights.chunks_exact_mut(width).enumerate() {
            for (k, &p) in axes.iter().enumerate() {
                let lift = |j: usize| (slopes[i][k][j] - avg[k][j]) * gain[k];
                row[p] += lift(0);
                coeff.extend([(lift(1) * scale[i]) as f32, (lift(2) * scale[i]) as f32]);
            }
        }
        let coeff = Tensor::from_vec(coeff, [n, 4])?.to_device(device)?;
        Ok(Some(Self { goal, cue, coeff }))
    }

    // The four products are ordered xx, xy, yx, yy (goal axis first).
    pub(super) fn scores(&self, local: &Tensor) -> Result<Tensor> {
        let (batch, width) = local.dims2()?;
        let pair = |p: usize| Tensor::cat(&[local.narrow(1, p, 1)?, local.narrow(1, p + width / 2, 1)?], 1);
        let x = pair(self.goal)?.unsqueeze(2)?;
        let y = pair(self.cue)?.unsqueeze(1)?;
        let terms = x.mul(&y)?.reshape([batch, 4])?;
        Ok(terms.matmul(&self.coeff.transpose(0, 1)?)?)
    }
}
