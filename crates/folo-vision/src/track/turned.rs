//! Rotated boxes for the trackers: ProbIoU as the overlap ([`Gaussian`] as a [`Shape`]), and [`Turning`], which adds an
//! angle to the filter of an upright box.
//!
//! One rectangle has many descriptions: half a turn changes nothing, and a quarter turn swaps the sides. ProbIoU does
//! not see the difference, but a filter does. So each observation is first described as the track is, with the sides
//! in the same order and the nearest angle. A track's own angle has no limits, so it can keep turning in one direction.

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, PI};

use crate::boxes::Xyxy;
use crate::obb::{Gaussian, ObbBox, ObbDetection};

use super::frame::Pixels;
use super::gmc::AffineWarp;
use super::kalman::{
    BoxFilter, Kalman1D, STD_WEIGHT_POS, STD_WEIGHT_VEL, Warp, center_size, from_center_size,
};
use super::reid::describe_turned_into;
use super::shape::{Candidate, Shape};

/// `angle` plus the half turns that bring it nearest to `near`.
fn nearest(angle: f64, near: f64) -> f64 {
    near + (angle - near + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2
}

impl Shape for Gaussian {
    type Public = ObbBox;
    /// The largest squared distance of the centers, in standard deviations of both boxes together.
    type Gate = f64;

    fn gate(least: f32) -> f64 {
        Gaussian::reach(least as f64)
    }

    #[inline]
    fn overlap(&self, other: &Self, reach: f64) -> Option<f32> {
        self.probiou_within(other, reach).map(|v| v as f32)
    }

    fn is_usable(&self) -> bool {
        self.at.iter().all(|v| v.is_finite()) && self.at[2] > 0.0 && self.at[3] > 0.0
    }

    fn is_in_range(&self) -> bool {
        self.at[..4].iter().all(|v| v.abs() < 1e9)
    }

    fn order(&self, other: &Self) -> Ordering {
        let pairs = self.at.iter().zip(&other.at);
        pairs.map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
    }

    fn center(&self) -> (f64, f64) {
        (self.at[0], self.at[1])
    }

    fn angle(&self) -> f64 {
        self.at[4]
    }

    fn bounds(&self) -> Xyxy {
        Xyxy::from_array(self.public().aabb())
    }

    fn warp(&self, warp: &AffineWarp) -> Self {
        let [cx, cy, w, h, angle] = self.at;
        let ((x, y), (sw, sh)) = (warp.apply(cx, cy), warp.scale_along(angle));
        Gaussian::new([x, y, w * sw, h * sh, warp.turn(angle)])
    }

    fn described_like(&self, track: &Self) -> Self {
        let ([cx, cy, w, h, angle], [_, _, tw, th, ta]) = (self.at, track.at);
        let (kept, swapped) = (nearest(angle, ta), nearest(angle + FRAC_PI_2, ta));
        // A long box shows by its sides which description is right, however fast it turns. A square one does not, and
        // there the angle decides.
        let misfit = |w: f64, h: f64, angle: f64| ((w * th) / (h * tw)).ln().abs() + (angle - ta).abs();
        Gaussian::new(if misfit(w, h, kept) <= misfit(h, w, swapped) {
            [cx, cy, w, h, kept]
        } else {
            [cx, cy, h, w, swapped]
        })
    }

    fn between(&self, to: &Self, part: f32) -> Self {
        let part = part as f64;
        Gaussian::new(std::array::from_fn(|k| self.at[k] + part * (to.at[k] - self.at[k])))
    }

    fn describe(&self, frame: Pixels<'_>, out: &mut [f32]) -> bool {
        describe_turned_into(frame, self.at, out)
    }

    /// With the angle in `[-π/2, π/2)`.
    fn public(&self) -> ObbBox {
        let [cx, cy, w, h, angle] = self.at;
        let angle = nearest(angle, 0.0) as f32;
        // Rounding to `f32` can land on the open end of the range.
        let end = std::f32::consts::FRAC_PI_2;
        ObbBox::new(cx as f32, cy as f32, w as f32, h as f32, if angle >= end { -end } else { angle })
    }
}

impl Candidate<Gaussian> {
    /// Described by its long side first, so that a new track does not depend on the detector's choice.
    pub(super) fn turned((source, d): (usize, &ObbDetection)) -> Self {
        let bbox = Gaussian::new(d.bbox.long_edge().to_array().map(f64::from));
        Candidate { bbox, score: d.score, class: d.class, source }
    }
}

/// The filter `F` for the center and the sides of a rotated box, and a constant-velocity filter for its angle. The
/// noise of the angle, in radians, is that of the center of a box with a side of 1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Turning<F> {
    upright: F,
    angle: Kalman1D,
}

/// The box as `F` sees it, turned to stand on its short side like a person. ByteTrack's filter takes the width from the
/// height and a nearly constant ratio, so with the short side as height an error there would grow by the ratio.
fn standing(b: &Gaussian) -> Xyxy {
    let [cx, cy, w, h, _] = b.at;
    from_center_size([cx, cy], h, w)
}

impl<F: BoxFilter<Shape = Xyxy>> BoxFilter for Turning<F> {
    type Shape = Gaussian;

    fn from_bbox(b: Gaussian) -> Self {
        let angle = Kalman1D::new(b.at[4], 2.0 * STD_WEIGHT_POS, 10.0 * STD_WEIGHT_VEL);
        Turning { upright: F::from_bbox(standing(&b)), angle }
    }

    fn predict(&mut self, coasting: bool) {
        self.upright.predict(coasting);
        self.angle.predict(STD_WEIGHT_POS, STD_WEIGHT_VEL);
    }

    fn update(&mut self, b: Gaussian) {
        let b = b.described_like(&self.bbox());
        self.upright.update(standing(&b));
        self.angle.update(b.at[4], STD_WEIGHT_POS);
    }

    fn bbox(&self) -> Gaussian {
        let ([cx, cy], [h, w]) = center_size(self.upright.bbox());
        Gaussian::new([cx, cy, w, h, self.angle.pos])
    }

    fn velocity(&self) -> (f32, f32) {
        self.upright.velocity()
    }
}

impl<F: Warp> Warp for Turning<F> {
    fn warp(&mut self, warp: &AffineWarp, along: f64) {
        self.upright.warp(warp, along + FRAC_PI_2);
        self.angle.pos = warp.turn(self.angle.pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obb::{probiou, rotated_iou};
    use crate::track::kalman::{KalmanBox, KalmanSort, KalmanXywh};

    /// Seeded values from 0 to 1.
    fn random() -> impl FnMut() -> f64 {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    #[test]
    fn the_distance_limit_only_drops_pairs_below_the_threshold() {
        let mut next = random();
        let mut dropped = [0; 5];
        for _ in 0..20_000 {
            let mut one = || {
                let long = 1.0 + 90.0 * next();
                [60.0 * next(), 60.0 * next(), long, 1.0 + 30.0 * next(), 7.0 * next() - 3.5]
            };
            let (a, b) = (Gaussian::new(one()), Gaussian::new(one()));
            let exact = probiou(&a.public(), &b.public());
            for (i, least) in [0.0, 0.1, 0.2, 0.5, 1.0].into_iter().enumerate() {
                match a.overlap(&b, Gaussian::gate(least)) {
                    Some(got) => assert!((got - exact).abs() < 1e-4, "{got} {exact}"),
                    None => {
                        assert!(exact < least, "{exact} dropped at {least}: {a:?} {b:?}");
                        dropped[i] += 1;
                    }
                }
            }
        }
        // Zero keeps every pair, and higher thresholds save more work.
        assert!(dropped[0] == 0 && dropped.is_sorted() && dropped[2] > 5_000, "{dropped:?}");
        let same = Gaussian::new([5.0, 5.0, 40.0, 10.0, 1.0]);
        assert!(same.overlap(&same, Gaussian::gate(1.0)).unwrap() > 0.999);
    }

    #[test]
    fn any_description_of_a_box_becomes_the_one_of_its_track() {
        let mut next = random();
        for i in 0..4000 {
            // Long boxes turn by up to 80° per frame, and nearly square ones by up to 40°.
            let long = i % 2 == 0;
            let (w, h) = if long { (30.0 + 60.0 * next(), 12.0) } else { (20.0 + 2.0 * next(), 21.0) };
            let angle = 40.0 * next() - 20.0;
            let turn = (2.0 * next() - 1.0) * if long { 1.39 } else { 0.7 };
            let track = Gaussian::new([50.0, 40.0, w, h, angle]);
            let quarters = (next() * 12.0) as i32 - 6;
            let (dw, dh) = if quarters % 2 == 0 { (w, h) } else { (h, w) };
            let other = angle + turn + quarters as f64 * FRAC_PI_2;
            let got = Gaussian::new([52.0, 41.0, dw, dh, other]).described_like(&track).at;
            let want = [52.0, 41.0, w, h, angle + turn];
            assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9), "{got:?} {want:?}");
        }
        for (angle, want) in [(FRAC_PI_2, -FRAC_PI_2), (-FRAC_PI_2, -FRAC_PI_2), (3.0 * PI + 0.25, 0.25)] {
            let got = Gaussian::new([0.0, 0.0, 9.0, 4.0, angle]).public().angle as f64;
            assert!((got - want).abs() < 1e-6 && got < FRAC_PI_2, "{got} {want}");
        }
    }

    /// While a box stands on its short side, the filters of rotated boxes are those of upright boxes.
    #[test]
    fn a_standing_box_is_filtered_as_an_upright_one() {
        fn check<F: BoxFilter<Shape = Xyxy>>(warp: impl Fn(&mut Turning<F>, &mut F)) {
            let at = |t: usize| {
                let (x, y) = (40.0 + 7.0 * t as f64, 90.0 - (t * t) as f64 * 0.3);
                Gaussian::new([x, y, 60.0 + (t % 3) as f64, 20.0 + (t % 2) as f64, -FRAC_PI_2])
            };
            let (mut turning, mut plain) = (Turning::<F>::from_bbox(at(0)), F::from_bbox(standing(&at(0))));
            for t in 1..12 {
                turning.predict(t == 7);
                plain.predict(t == 7);
                if t % 5 == 0 {
                    warp(&mut turning, &mut plain);
                }
                if t != 6 {
                    turning.update(at(t));
                    plain.update(standing(&at(t)));
                }
                assert_eq!((turning.upright.bbox(), turning.velocity()), (plain.bbox(), plain.velocity()));
                assert!((turning.bbox().angle() + FRAC_PI_2).abs() < 1e-12);
            }
        }
        const ZOOM: AffineWarp = AffineWarp { a: 1.1, b: 0.0, tx: 4.0, c: 0.0, d: 0.9, ty: -3.0 };
        fn zoom<F: BoxFilter<Shape = Xyxy> + Warp>(turning: &mut Turning<F>, plain: &mut F) {
            turning.warp(&ZOOM, turning.bbox().angle());
            plain.warp(&ZOOM, 0.0);
        }
        check::<KalmanBox>(|_, _| {});
        check::<KalmanXywh>(zoom);
        check::<KalmanSort>(zoom);
    }

    #[test]
    fn a_warp_moves_a_filter_and_a_box_alike() {
        let (s, c) = 2.5f64.sin_cos();
        let roll = AffineWarp { a: 1.2 * c, b: -1.2 * s, tx: 300.0, c: 1.2 * s, d: 1.2 * c, ty: 80.0 };
        let b = Gaussian::new([70.0, 50.0, 80.0, 20.0, 1.0]);
        let corners = b.public().corners_f64().map(|[x, y]| <[f64; 2]>::from(roll.apply(x, y)));
        let want = ObbBox::from_corners_f64(&corners).unwrap();
        let mut filter = Turning::<KalmanXywh>::from_bbox(b);
        filter.warp(&roll, b.angle());
        for got in [b.warp(&roll), filter.bbox()] {
            assert!(rotated_iou(&got.public(), &want) > 0.9999, "{got:?} {want:?}");
            // The sides keep their order, and the angle goes the way of the camera.
            assert!((got.at[2] - 96.0).abs() < 1e-3 && (got.at[4] - 3.5).abs() < 1e-9, "{got:?}");
        }
        // A squeeze stretches each side by its own direction.
        let squeeze = AffineWarp { a: 2.0, ..AffineWarp::IDENTITY };
        let b = Gaussian::new([10.0, 10.0, 40.0, 10.0, FRAC_PI_2]);
        let mut filter = Turning::<KalmanXywh>::from_bbox(b);
        filter.warp(&squeeze, b.angle());
        for got in [b.warp(&squeeze).at, filter.bbox().at] {
            assert!(got.iter().zip([20.0, 10.0, 40.0, 20.0, FRAC_PI_2]).all(|(g, w)| (g - w).abs() < 1e-3));
        }
    }
}
