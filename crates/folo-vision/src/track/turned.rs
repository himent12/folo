//! Rotated boxes for the trackers: ProbIoU as the overlap ([`Gaussian`] as a [`Shape`]), and [`Turning`], which adds an
//! angle to the filter of an upright box.
//!
//! One rectangle has many descriptions: half a turn changes nothing, and a quarter turn swaps the sides. ProbIoU does
//! not see the difference, but a filter does. So each observation is first described as the track is, with the sides
//! in the same order and the nearest angle. A track's own angle has no limits, so it can keep turning in one direction.

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, PI};

use crate::boxes::Xyxy;
use crate::obb::{ObbBox, ObbDetection};

use super::frame::Pixels;
use super::gaussian::Gaussian;
use super::gmc::AffineWarp;
use super::kalman::{BoxFilter, Kalman1D, STD_WEIGHT_POS, STD_WEIGHT_VEL, SidesFilter, Warp};
use super::reid::describe_turned_into;
use super::shape::{Candidate, Shape};

/// `angle` plus the multiple of `turn` that brings it nearest to `near`. An angle that is near enough stays exactly the
/// same, since the direction of a very long box shows every digit.
fn nearest(angle: f64, near: f64, turn: f64) -> f64 {
    let (off, half) = (angle - near, 0.5 * turn);
    if (-half..half).contains(&off) { angle } else { near + (off + half).rem_euclid(turn) - half }
}

/// The angle in `[-turn/2, turn/2)` as callers see it. In `f32`, the ends of that range are not quite where they are in
/// `f64`, so they are compared in `f32`. An angle that is in range stays exactly the same.
fn public_angle(angle: f64, turn: f64) -> f32 {
    let (rounded, end) = (angle as f32, (0.5 * turn) as f32);
    if (-end..end).contains(&rounded) {
        return rounded;
    }
    // Rounding can land on the open end.
    let angle = nearest(angle, 0.0, turn) as f32;
    if angle >= end { -end } else { angle }
}

/// Below this size, `f32` values are at most 2^-12 apart, so the nearest one to a quarter turn is within 2^-13 of it.
/// Far above, every value is the nearest one to some quarter turn, whatever its direction.
const FINE_ANGLE: f64 = 4096.0;

/// The angle of a detection, brought to at most half a turn either way. `f32` holds no quarter turn exactly, so below
/// [`FINE_ANGLE`] the value nearest to one stands for it. It becomes exactly 0 or -π/2, since half a turn changes
/// nothing about a rectangle. Otherwise the descriptions of one long box along an axis would not be the same box.
fn exact_angle(angle: f32) -> f64 {
    let wide = angle as f64;
    let quarters = (wide / FRAC_PI_2).round();
    if wide.abs() < FINE_ANGLE && (quarters * FRAC_PI_2) as f32 == angle {
        if quarters % 2.0 == 0.0 { 0.0 } else { -FRAC_PI_2 }
    } else if wide.abs() <= PI {
        wide
    } else {
        // Right for huge angles too. A remainder would not be, since π is rounded. An infinite angle becomes NaN.
        let (sin, cos) = wide.sin_cos();
        sin.atan2(cos)
    }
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

    /// Finite, with sides that the filters can hold.
    fn is_usable(&self) -> bool {
        self.at.iter().all(|v| v.is_finite()) && self.at[2] >= 1e-3 && self.at[3] >= 1e-3
    }

    fn is_in_range(&self) -> bool {
        self.at[..4].iter().all(|v| v.abs() < 1e9) && self.at[4].is_finite()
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
        let (kept, swapped) = (nearest(angle, ta, PI), nearest(angle + FRAC_PI_2, ta, PI));
        // A long box shows by its sides which description is right, however fast it turns. A square one does not, and
        // there the angle decides. A turn of less than 45° never swaps sides that have kept their lengths.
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
        ObbBox::new(cx as f32, cy as f32, w as f32, h as f32, public_angle(angle, PI))
    }
}

impl Candidate<Gaussian> {
    /// Described by its long side first, so that a new track does not depend on the detector's choice, and with the
    /// angle that callers see, so that a tracker recognizes the boxes it has returned.
    pub(super) fn turned((source, d): (usize, &ObbDetection)) -> Self {
        let [cx, cy, w, h, _] = d.bbox.to_array().map(f64::from);
        let angle = exact_angle(d.bbox.angle);
        let (w, h, angle) = if w > h {
            (w, h, public_angle(angle, PI))
        } else if w < h {
            (h, w, public_angle(angle + FRAC_PI_2, PI))
        } else {
            // A square looks the same after a quarter turn too.
            (w, h, public_angle(angle, FRAC_PI_2))
        };
        let bbox = Gaussian::new([cx, cy, w, h, angle as f64]);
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
fn standing(b: &Gaussian) -> [f64; 4] {
    let [cx, cy, w, h, _] = b.at;
    [cx, cy, h.max(1e-3), w.max(1e-3)]
}

impl<F: SidesFilter> BoxFilter for Turning<F> {
    type Shape = Gaussian;

    fn from_bbox(b: Gaussian) -> Self {
        let angle = Kalman1D::new(b.at[4], 2.0 * STD_WEIGHT_POS, 10.0 * STD_WEIGHT_VEL);
        Turning { upright: F::start(standing(&b)), angle }
    }

    fn predict(&mut self, coasting: bool) {
        self.upright.step(coasting);
        self.angle.predict(STD_WEIGHT_POS, STD_WEIGHT_VEL);
    }

    fn update(&mut self, b: Gaussian) {
        let b = b.described_like(&self.bbox());
        self.upright.correct(standing(&b));
        self.angle.update(b.at[4], STD_WEIGHT_POS);
    }

    fn bbox(&self) -> Gaussian {
        let [cx, cy, h, w] = self.upright.sides();
        Gaussian::new([cx, cy, w, h, self.angle.pos])
    }

    fn velocity(&self) -> (f32, f32) {
        self.upright.drift()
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
    use crate::obb::rotated_iou;
    use crate::track::gaussian::tests::random;
    use crate::track::kalman::{KalmanBox, KalmanSort, KalmanXywh};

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

    fn turned(w: f32, h: f32, angle: f32) -> Gaussian {
        let d = ObbDetection { bbox: ObbBox::new(5.0, 5.0, w, h, angle), score: 1.0, class: 0 };
        Candidate::turned((0, &d)).bbox
    }

    /// Every quarter turn below 4096 is exact, while its neighbors in `f32`, and those from there on, are not changed.
    #[test]
    fn only_the_nearest_values_to_quarter_turns_become_exact() {
        for k in -2610i32..=2610 {
            let quarter = k as f64 * FRAC_PI_2;
            let nearest = quarter as f32;
            // Described so that the long side lies along the x axis.
            let (w, h) = if k % 2 == 0 { (9.0, 4.0) } else { (4.0, 9.0) };
            assert_eq!(nearest.abs() < 4096.0, k.abs() <= 2607);
            for angle in [nearest.next_down(), nearest, nearest.next_up()] {
                let exact = angle == nearest && k.abs() <= 2607;
                let want = if exact { 0.0 } else { angle as f64 - quarter };
                let got = turned(w, h, angle).at[4];
                assert!((got - want).abs() < 1e-10 && (got == 0.0) == exact, "{k} {angle}: {got} {want}");
            }
        }
    }

    /// The expected directions were computed with 80 digits.
    #[test]
    fn angles_of_any_size_keep_their_direction() {
        for (angle, want) in [
            (1e4, 0.310583623688),
            (1e7, -0.434049017268),
            (16_777_216.0, -0.893968866680),
            (2e7, -0.868098034535),
            (1e20, 0.716271089441),
            (f32::MAX, -0.549049329957),
        ] {
            for (angle, want) in [(angle, want), (-angle, -want)] {
                let across = want - FRAC_PI_2.copysign(want);
                for (got, want) in [(turned(9.0, 4.0, angle), want), (turned(4.0, 9.0, angle), across)] {
                    assert!((got.at[4] - want).abs() < 1e-7 && got.at[2] == 9.0, "{angle}: {got:?} {want}");
                }
            }
        }
        for angle in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!turned(9.0, 4.0, angle).is_usable() && !turned(4.0, 9.0, angle).is_usable());
        }
    }

    /// While a box stands on its short side, the filters of rotated boxes are those of upright boxes.
    #[test]
    fn a_standing_box_is_filtered_as_an_upright_one() {
        fn check<F: SidesFilter>(warp: impl Fn(&mut Turning<F>, &mut F)) {
            let at = |t: usize| {
                let (x, y) = (40.0 + 7.0 * t as f64, 90.0 - (t * t) as f64 * 0.3);
                Gaussian::new([x, y, 60.0 + (t % 3) as f64, 20.0 + (t % 2) as f64, -FRAC_PI_2])
            };
            let (mut turning, mut plain) = (Turning::<F>::from_bbox(at(0)), F::start(standing(&at(0))));
            for t in 1..12 {
                turning.predict(t == 7);
                plain.step(t == 7);
                if t % 5 == 0 {
                    warp(&mut turning, &mut plain);
                }
                if t != 6 {
                    turning.update(at(t));
                    plain.correct(standing(&at(t)));
                }
                assert_eq!((turning.upright.sides(), turning.velocity()), (plain.sides(), plain.drift()));
                assert!((turning.bbox().angle() + FRAC_PI_2).abs() < 1e-12);
            }
        }
        const ZOOM: AffineWarp = AffineWarp { a: 1.1, b: 0.0, tx: 4.0, c: 0.0, d: 0.9, ty: -3.0 };
        fn zoom<F: SidesFilter + Warp>(turning: &mut Turning<F>, plain: &mut F) {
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
            assert!((got.at[2] - 96.0).abs() < 1e-9 && (got.at[4] - 3.5).abs() < 1e-9, "{got:?}");
        }
        // A squeeze stretches each side by its own direction.
        let squeeze = AffineWarp { a: 2.0, ..AffineWarp::IDENTITY };
        let b = Gaussian::new([10.0, 10.0, 40.0, 10.0, FRAC_PI_2]);
        let mut filter = Turning::<KalmanXywh>::from_bbox(b);
        filter.warp(&squeeze, b.angle());
        for got in [b.warp(&squeeze).at, filter.bbox().at] {
            assert!(got.iter().zip([20.0, 10.0, 40.0, 20.0, FRAC_PI_2]).all(|(g, w)| (g - w).abs() < 1e-9));
        }
    }
}
