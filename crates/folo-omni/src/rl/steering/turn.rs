//! Fit a rotation rate from opposite controls, then track heading under changing controls.

use serde::{Deserialize, Serialize};

use super::search::Probe;

pub(super) type Point = [f32; 2];

crate::short_fns! {
    fn add([x, y]: Point, [u, v]: Point) -> Point => [x + u, y + v];
    fn sub([x, y]: Point, [u, v]: Point) -> Point => [x - u, y - v];
    fn scale([x, y]: Point, k: f32) -> Point => [x * k, y * k];
    fn dot([x, y]: Point, [u, v]: Point) -> f32 => x * u + y * v;
    fn cross([x, y]: Point, [u, v]: Point) -> f32 => x * v - y * u;
    fn rotate([x, y]: Point, [c, s]: Point) -> Point => [x * c - y * s, x * s + y * c];
}

crate::pub_structs! {
    #[doc = "Per-episode memory for an [`OmniSteeringPolicy`](super::OmniSteeringPolicy).\nUse a fresh default state after every reset and for each independent stream."]
    #[derive(Debug, Clone, Default)]
    pub struct OmniSteeringState { mean: Option<Point>, span: Point, covariance: Point, variance: f32, turn: f32, }
}

impl OmniSteeringState {
    // Regress the measured positions on a path of unit steps. Before each
    // move the commanded rotation changes the direction of the next step.
    // Work in the latest step's frame so neither absolute phase nor an
    // unbounded position history needs to be stored.
    fn heading(&mut self, p: Point) -> Point {
        const KEEP: f32 = 0.95;
        let Some(mean) = self.mean else {
            self.mean = Some(p);
            return [0.; 2];
        };
        let d = sub(p, mean);
        self.mean = Some(add(mean, scale(d, 1. - KEEP)));
        let (s, c) = self.turn.sin_cos();
        self.span = add([1., 0.], scale(rotate(self.span, [c, -s]), KEEP));
        let [x, y] = self.span;
        // Exponentially weighted, centered complex least squares. The common
        // factor in the covariance and variance updates cancels in their ratio.
        self.covariance = add(scale(rotate(self.covariance, [c, s]), KEEP), rotate(d, [x, -y]));
        self.variance = KEEP * self.variance + dot(self.span, self.span);
        scale(self.covariance, self.variance.recip())
    }
}

crate::pub_structs! {
    #[derive(Debug, Clone, Copy, Serialize, Deserialize)]
    pub(super) struct Steering { pub axis: usize, pub source: usize, pub target: usize, pub rate: f32, pub gain: f32, }
}

impl Steering {
    pub fn adjust(&self, state: &mut OmniSteeringState, row: &[f32], nc: usize, command: &mut [f32]) {
        let v = state.heading([row[self.source], row[nc + self.source]]);
        // Local offsets are stored once, from the lower to the higher class.
        let k = nc.min(super::MAX_CLASSES);
        let i = self.source.min(self.target);
        let j = self.target.max(self.source);
        let pair = i * (2 * k - i - 1) / 2 + j - i - 1;
        let at = 8 * nc + pair;
        let g = [row[at], row[at + k * (k - 1) / 2]];
        let direction = if self.source == i { 1. } else { -1. };
        // Dampen steering when motion is nearly stopped or the goal is indistinct.
        let sine = direction * cross(v, g)
            / ((dot(v, v) + 0.02_f32.powi(2)) * (dot(g, g) + 0.01_f32.powi(2))).sqrt();
        let u = &mut command[self.axis];
        *u = (*u + self.gain * sine).clamp(-0.999, 0.999);
        state.turn = self.rate * *u;
    }
}

// Compare the explained variance of rotations exp(+i wt) and exp(-i wt)
// after fitting an arbitrary translation. The difference of their squared
// projection lengths has numerator 4 det(sum p cos wt, sum p sin wt).
fn response(path: &[Point], k: usize, source: usize, step: f32, expected: usize) -> f32 {
    let n = (path.len() / k) as f32;
    if n < 5. {
        return 0.;
    }
    let (mut pos, mut wave, mut power) = ([0.; 2], [0.; 2], 0.);
    let (mut cos, mut sin) = ([0.; 2], [0.; 2]);
    for (t, row) in path.chunks_exact(k).enumerate() {
        let p = row[source];
        let (s, c) = (t as f32 * step).sin_cos();
        pos = add(pos, p);
        wave = add(wave, [c, s]);
        power += dot(p, p);
        cos = add(cos, scale(p, c));
        sin = add(sin, scale(p, s));
    }
    let area = cross(sub(cos, scale(pos, wave[0] / n)), sub(sin, scale(pos, wave[1] / n)));
    let energy = (power - dot(pos, pos) / n).max(0.) + 0.05_f32.powi(2) * n;
    let basis = (n - dot(wave, wave) / n).max(1e-5);
    // A short trajectory or part of a revolution gives weaker evidence.
    let coverage = (step.abs() * (n - 1.) / std::f32::consts::TAU).min(1.) * n / expected as f32;
    4. * area * coverage / (energy * basis)
}

// A candidate must explain at least a sixth more of the motion in the
// predicted direction on BOTH signs of the control. All other axes stay
// at the winning steady command. Only the 1D and 2D grids have those pairs.
pub(super) fn fit_turn(
    probes: &[Probe],
    steady: &[f32],
    k: usize,
    expected: usize,
) -> Option<(usize, usize, f32)> {
    let mut best = None;
    let mut evidence = 1. / 6.;
    for axis in 0..steady.len() {
        let matched: Vec<_> = probes
            .iter()
            .filter(|p| {
                p.command[axis] != 0. && (0..steady.len()).all(|a| a == axis || p.command[a] == steady[a])
            })
            .collect();
        for source in 0..k {
            for bin in 4..expected {
                let rate = 2. * bin as f32 / (3. * (expected - 1) as f32);
                let mut sums = [0.; 2];
                let mut counts = [0; 2];
                for probe in &matched {
                    let u = probe.command[axis];
                    let sign = usize::from(u > 0.);
                    for path in &probe.paths {
                        sums[sign] += response(path, k, source, rate * 3. * u, expected);
                        counts[sign] += 1;
                    }
                }
                if counts[0] < 2 || counts[1] < 2 {
                    continue;
                }
                let a = sums[0] / counts[0] as f32;
                let b = sums[1] / counts[1] as f32;
                let strength = a.min(b).max((-a).min(-b));
                if strength > evidence {
                    evidence = strength;
                    best = Some((axis, source, rate * a.signum()));
                }
            }
        }
    }
    best
}
