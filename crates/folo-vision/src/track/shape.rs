//! What the trackers need from a box ([`Shape`]), and a detection as they see it ([`Candidate`]). Upright boxes are
//! [`Xyxy`], and rotated ones are in `turned.rs`.

use std::cmp::Ordering;
use std::fmt::Debug;

use crate::boxes::{IouKind, Xyxy, iou as box_iou};
use crate::nms::Detection;

use super::assign::disjoint;
use super::frame::Pixels;
use super::gmc::AffineWarp;
use super::reid::describe_into;

/// A box that can be tracked.
pub(crate) trait Shape: Copy + Debug {
    /// The box as callers see it.
    type Public;
    /// What [`Shape::overlap`] needs to know about a threshold.
    type Gate: Copy;

    /// For pairs that count only from an overlap of `least`.
    fn gate(least: f32) -> Self::Gate;

    /// Overlap from 0 to 1, or none if it is certain to be below the threshold of `gate`.
    fn overlap(&self, other: &Self, gate: Self::Gate) -> Option<f32>;

    /// Finite and not empty.
    fn is_usable(&self) -> bool;

    /// Whether the box is near enough to the picture for `f32` to hold its next positions.
    fn is_in_range(&self) -> bool;

    /// Any total order, to break ties between detections.
    fn order(&self, other: &Self) -> Ordering;

    fn center(&self) -> (f64, f64);

    /// The direction of the sides, 0 for an upright box.
    fn angle(&self) -> f64;

    /// The upright box around this one.
    fn bounds(&self) -> Xyxy;

    /// The box after a camera motion.
    fn warp(&self, warp: &AffineWarp) -> Self;

    /// The same box, described as `track` is. Only rotated boxes have more than one description.
    fn described_like(&self, track: &Self) -> Self;

    /// The box at `part` of the way from this one to `to`.
    fn between(&self, to: &Self, part: f32) -> Self;

    /// Writes the box's appearance to zeros in `out`. False if there is none.
    fn describe(&self, frame: Pixels<'_>, out: &mut [f32]) -> bool;

    fn public(&self) -> Self::Public;
}

impl Shape for Xyxy {
    type Public = Xyxy;
    /// Whether boxes must share some area.
    type Gate = bool;

    #[inline]
    fn gate(least: f32) -> bool {
        // Zero is a valid, inclusive threshold, even for touching or disjoint boxes.
        least > 0.0
    }

    #[inline]
    fn overlap(&self, other: &Self, must_share: bool) -> Option<f32> {
        if must_share && disjoint(self, other) { None } else { Some(box_iou(self, other, IouKind::Iou)) }
    }

    fn is_usable(&self) -> bool {
        self.is_finite() && self.x2 > self.x1 && self.y2 > self.y1
    }

    fn is_in_range(&self) -> bool {
        self.to_array().iter().all(|v| v.abs() < 1e9)
    }

    fn order(&self, other: &Self) -> Ordering {
        let (a, b) = (self.to_array(), other.to_array());
        a.iter().zip(&b).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
    }

    fn center(&self) -> (f64, f64) {
        let (x, y) = Xyxy::center(self);
        (x as f64, y as f64)
    }

    fn angle(&self) -> f64 {
        0.0
    }

    fn bounds(&self) -> Xyxy {
        *self
    }

    fn warp(&self, warp: &AffineWarp) -> Self {
        warp.apply_box(self)
    }

    fn described_like(&self, _track: &Self) -> Self {
        *self
    }

    fn between(&self, to: &Self, part: f32) -> Self {
        let (from, to) = (self.to_array(), to.to_array());
        Xyxy::from_array(std::array::from_fn(|k| from[k] + part * (to[k] - from[k])))
    }

    fn describe(&self, frame: Pixels<'_>, out: &mut [f32]) -> bool {
        describe_into(frame, self, out)
    }

    fn public(&self) -> Xyxy {
        *self
    }
}

/// A detection on its way through a tracker.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate<B> {
    pub(super) bbox: B,
    pub(super) score: f32,
    pub(super) class: u32,
    /// Its index in the caller's slice.
    pub(super) source: usize,
}

impl Candidate<Xyxy> {
    pub(super) fn new((source, d): (usize, &Detection)) -> Self {
        Candidate { bbox: d.bbox, score: d.score, class: d.class, source }
    }
}

/// Usable detections with a score of at least `low_thresh`, best first. Ties go by class, then box, then input order.
pub(super) fn canonical<B: Shape>(
    detections: impl Iterator<Item = Candidate<B>>,
    low_thresh: f32,
) -> Vec<Candidate<B>> {
    let mut valid: Vec<Candidate<B>> =
        detections.filter(|d| d.score.is_finite() && d.score >= low_thresh && d.bbox.is_usable()).collect();
    valid.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.bbox.order(&b.bbox))
            .then_with(|| a.source.cmp(&b.source))
    });
    valid
}
