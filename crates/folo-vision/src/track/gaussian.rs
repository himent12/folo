//! ProbIoU of rotated boxes for the trackers ([`Gaussian`]).

/// A rotated box `[cx, cy, w, h, angle]` with what ProbIoU needs to compare it with many others.
///
/// This is [`crate::obb::probiou`] without the constant that keeps its gradient finite. So the result does not depend
/// on the unit of length, and equal boxes have 1. `probiou` is up to 0.0004 lower, or far off for boxes smaller than a
/// pixel. All terms are sums of products that are not negative, so very long and thin boxes lose no digits either.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gaussian {
    pub(super) at: [f64; 5],
    /// Sine and cosine of the angle.
    turn: [f64; 2],
    /// Variance along `w` and `h`, those of a uniform rectangle.
    var: [f64; 2],
}

impl Gaussian {
    /// The sides must be positive.
    #[inline]
    pub(super) fn new(at: [f64; 5]) -> Self {
        let (s, c) = at[4].sin_cos();
        Gaussian { at, turn: [s, c], var: [at[2] * at[2] / 12.0, at[3] * at[3] / 12.0] }
    }

    /// The limit for [`Gaussian::probiou_within`] that no pair with a ProbIoU of `least`, from 0 to 1, exceeds.
    pub(super) fn reach(least: f64) -> f64 {
        // From `probiou >= least` to the distance, of which the centers' share is a quarter of this limit. The share of
        // the shapes is never negative. The margin covers rounding.
        -4.0 * (least * (2.0 - least)).ln() + 1e-3
    }

    /// ProbIoU, or none if the squared distance of the centers, in units of the summed covariance, is over `reach`.
    #[inline]
    pub(super) fn probiou_within(&self, o: &Self, reach: f64) -> Option<f64> {
        let (dx, dy) = (self.at[0] - o.at[0], self.at[1] - o.at[1]);
        let ([a, b], [p, q]) = (self.var, o.var);
        // No direction has a larger variance than this. Most pairs end here.
        if dx * dx + dy * dy > reach * (a.max(b) + p.max(q)) {
            return None;
        }
        let ([s, c], [t, d]) = (self.turn, o.turn);
        let (sin, cos) = (s * d - c * t, c * d + s * t);
        // `det` is the determinant of the summed covariance, and `least` is `4 √(det₁ det₂)`, the least that can be.
        let det = a * b + p * q + (a * q + b * p) * (cos * cos) + (a * p + b * q) * (sin * sin);
        let least = self.at[2] * self.at[3] * o.at[2] * o.at[3] / 36.0;
        // `δᵀ adj(sum) δ`, from the offset along and across each box.
        let (along, across) = (dx * c + dy * s, dy * c - dx * s);
        let (along_o, across_o) = (dx * d + dy * t, dy * d - dx * t);
        let quad = b * along * along + a * across * across + q * along_o * along_o + p * across_o * across_o;
        if quad > reach * det {
            return None;
        }
        let distance = 0.25 * quad / det + 0.5 * (det / least).max(1.0).ln();
        Some(1.0 - (1.0 - (-distance).exp()).sqrt())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use crate::obb::{ObbBox, probiou};

    const THRESHOLDS: [f64; 5] = [0.0, 0.1, 0.2, 0.5, 1.0];

    /// Seeded values from 0 to 1.
    pub(in crate::track) fn random() -> impl FnMut() -> f64 {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// Checks that the limit drops nothing that reaches a threshold. Returns ProbIoU and how many thresholds drop it.
    fn check(a: &Gaussian, b: &Gaussian) -> (f64, [usize; 5]) {
        let exact = a.probiou_within(b, f64::INFINITY).unwrap();
        assert!((0.0..=1.0).contains(&exact), "{exact}");
        let dropped = THRESHOLDS.map(|least| match a.probiou_within(b, Gaussian::reach(least)) {
            Some(got) => {
                assert_eq!(got, exact);
                0
            }
            None => {
                assert!((exact as f32) < least as f32, "{exact} dropped at {least}: {a:?} {b:?}");
                1
            }
        });
        (exact, dropped)
    }

    #[test]
    fn it_is_probiou_and_the_limit_only_drops_pairs_below_the_threshold() {
        let mut next = random();
        let mut dropped = [0; 5];
        for _ in 0..20_000 {
            let mut one = || {
                let long = 1.0 + 90.0 * next();
                [60.0 * next(), 60.0 * next(), long, 1.0 + 30.0 * next(), 7.0 * next() - 3.5]
            };
            let (a, b) = (one(), one());
            let (got, drops) = check(&Gaussian::new(a), &Gaussian::new(b));
            let public = |v: [f64; 5]| {
                let [cx, cy, w, h, angle] = v.map(|v| v as f32);
                ObbBox::new(cx, cy, w, h, angle)
            };
            let public = probiou(&public(a), &public(b));
            assert!((got - 2e-4 - public as f64).abs() < 3e-4, "{got} {public}");
            dropped = std::array::from_fn(|i| dropped[i] + drops[i]);
        }
        // Zero keeps every pair, and higher thresholds save more work.
        assert!(dropped[0] == 0 && dropped.is_sorted() && dropped[2] > 5_000, "{dropped:?}");
    }

    #[test]
    fn boxes_of_any_size_and_shape_compare_alike() {
        let mut next = random();
        let mut kept = 0;
        for i in 0..40_000 {
            // Sides from 0.001 to 1 pixel, or to 100,000 pixels.
            let mut side = || 10f64.powf(if i % 2 == 0 { 3.0 } else { 8.0 } * next() - 3.0);
            let [w, h] = [side(), side()];
            let a = [0.0, 0.0, w, h, 7.0 * next()];
            let (far, way) = (2.0 * next() * if i % 3 == 0 { w } else { w.min(h) }, 7.0 * next());
            let [bw, bh] = [w * (0.8 + 0.4 * next()), h * (0.8 + 0.4 * next())];
            let b = [far * way.cos(), far * way.sin(), bw, bh, a[4] + 0.2 * next()];
            let (exact, _) = check(&Gaussian::new(a), &Gaussian::new(b));
            kept += (exact >= 0.2) as usize;
            // Neither the unit of length nor the description matters.
            let large = |[cx, cy, w, h, angle]: [f64; 5]| {
                Gaussian::new([1024.0 * cx, 1024.0 * cy, 1024.0 * w, 1024.0 * h, angle])
            };
            assert_eq!(check(&large(a), &large(b)).0, exact);
            let quarter = Gaussian::new([b[0], b[1], bh, bw, b[4] + FRAC_PI_2]);
            assert!((check(&Gaussian::new(a), &quarter).0 - exact).abs() < 1e-6);
            let other = Gaussian::new([0.0, 0.0, h, w, a[4] - FRAC_PI_2]);
            for same in [Gaussian::new(a), other] {
                assert_eq!(check(&Gaussian::new(a), &same).0 as f32, 1.0, "{a:?}");
            }
        }
        assert!(kept > 5_000, "{kept}");
    }
}
