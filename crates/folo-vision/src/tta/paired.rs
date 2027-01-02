//! Match a square view with a second, mirrored square view in original pixels.
//! See docs/notes/paired-views.md for the geometry and ablations.

use folo_core::Tensor;

use crate::boxes::{Xyxy, box_iou};
use crate::error::Result;
use crate::nms::{Detection, NmsConfig, NmsKind, diou_nms_sorted, nms_sorted};

pub(crate) const LIMIT: usize = u128::BITS as usize;

#[derive(Clone, Copy)]
pub(crate) struct ViewPair {
    base: u32,
    pub(crate) mirrored: u32,
    pivot: f32,
    separation: f32,
}

#[derive(Clone, Copy)]
enum Policy {
    Fuse,
    Refine,
    AdaptivePyramid,
    AdaptivePair,
}

/// Ordered square passes, with a horizontal reflection in the second
/// and fourth positions. Only the first pass supplies validation truth.
#[derive(Clone, Copy)]
pub(crate) struct ViewSet {
    first: ViewPair,
    second: Option<ViewPair>,
    policy: Policy,
}

impl ViewSet {
    short_fns! {
        pub(crate) fn paired(base: u32, mirrored: u32) -> Result<Self> => Ok(Self { first: ViewPair::new(base, mirrored)?, second: None, policy: Policy::Fuse }) => "Builds a 2-view paired schedule.";
        pub(crate) fn pyramid([a, b, c, d]: [u32; 4]) -> Result<Self> => Ok(Self { first: ViewPair::new(a, b)?, second: Some(ViewPair::new(c, d)?), policy: Policy::Fuse }) => "Builds a 4-view fused pyramid schedule.";
        pub(crate) fn refined_pyramid(sides: [u32; 4]) -> Result<Self> => Ok(Self { policy: Policy::Refine, ..Self::pyramid(sides)? }) => "Builds a 4-view refined pyramid schedule.";
        pub(crate) fn fixed_count(self) -> usize => match self.policy { Policy::AdaptivePyramid => 3, Policy::AdaptivePair => 1, _ => self.count() } => "Prefix evaluated on every image. At most one more view runs per image.";
        pub(crate) fn decide_after(self) -> Option<usize> => match self.policy { Policy::AdaptivePyramid => Some(2), Policy::AdaptivePair => Some(1), _ => None } => "Only these leading passes contribute to a decision. Validation can run a remaining fixed pass concurrently with the decision.";
        pub(crate) fn count(self) -> usize => if self.second.is_some() { 4 } else { 2 } => "Total number of views in this schedule.";
        pub(crate) fn iter(self) -> impl Iterator<Item = (u32, Option<ViewPair>)> => std::iter::once(self.first).chain(self.second).flat_map(|p| [(p.base, None), (p.mirrored, Some(p))]) => "Iterates over each scheduled view side and optional pair metadata.";
    }

    /// Measure demand for a higher-resolution observation from the first
    /// two views. The fourth view must be the most detailed one.
    pub(crate) fn adaptive_pyramid(sides: [u32; 4]) -> Result<Self> {
        let views = Self::refined_pyramid(sides)?;
        config_error_if!(
            sides[..3].iter().any(|&s| s >= sides[3]),
            "adaptive pyramid needs the fourth size to be the largest"
        );
        Ok(Self { policy: Policy::AdaptivePyramid, ..views })
    }

    pub(crate) fn adaptive_pair(sides: [u32; 4]) -> Result<Self> {
        let views = Self::pyramid(sides)?;
        config_error_if!(
            !sides.windows(2).all(|s| s[0] < s[1]),
            "adaptive pair needs four strictly increasing sizes"
        );
        Ok(Self { policy: Policy::AdaptivePair, ..views })
    }

    /// Zero-based slot of the optional final pass in the supplied schedule.
    pub(crate) fn select(self, candidates: impl Iterator<Item = Detection>, size: [u32; 2]) -> Option<usize> {
        match self.policy {
            Policy::AdaptivePair => {
                let evidence = detail_mass(candidates, size, 2.);
                Some(if evidence > 2. {
                    3
                } else if evidence > 0.25 {
                    2
                } else {
                    1
                })
            }
            Policy::AdaptivePyramid => needs_detail(candidates, size).then_some(3),
            _ => None,
        }
    }

    /// Missing views have no weight. A view which ran and found nothing
    /// is a real negative observation and keeps its original weight.
    pub(crate) fn merge<'a>(
        self,
        first: &'a [Detection],
        other: impl Fn(usize) -> Option<&'a [Detection]>,
        size: [u32; 2],
        nms: &NmsConfig,
    ) -> Vec<Detection> {
        let Some(b) = self.second else {
            return self.first.merge(first, other(1).expect("paired view"), size, nms);
        };
        let a = self.first;
        let sides = [a.base, a.mirrored, b.base, b.mirrored];
        let mut active = sides;
        let mut observations = [first, &[], &[], &[]];
        for i in 1..4 {
            if let Some(dets) = other(i) {
                observations[i] = dets;
            } else {
                debug_assert!(i >= self.fixed_count());
                active[i] = 0;
            }
        }
        let out = match self.policy {
            Policy::Fuse => super::pyramid::fuse(observations, sides, size),
            _ => super::pyramid::refine_active(observations, sides, size, active),
        };
        finish(out, nms)
    }

    /// Symmetrically merge a `2 × K` view set by running `self.merge` in both mirror orientations and combining them.
    pub(crate) fn merge_hflip<'a>(
        self,
        pick: impl Fn(usize, bool) -> Option<&'a [Detection]>,
        size: [u32; 2],
        view_nms: &NmsConfig,
        final_nms: &NmsConfig,
    ) -> Vec<Detection> {
        let dets_a = self.merge(pick(0, false).expect("first view"), |k| pick(k, false), size, view_nms);
        let dets_b = self.merge(pick(0, true).expect("first view"), |k| pick(k, true), size, view_nms);
        merge_hflip(&dets_a, &dets_b, size, final_nms)
    }
}

short_fns! {
    pub(crate) fn needs_detail(detections: impl Iterator<Item = Detection>, size: [u32; 2]) -> bool => detail_mass(detections, size, 1.25) > 1.25 => "Whether `detections` show enough small-object evidence to justify a high-resolution view.";
    #[inline] pub(crate) fn reflect_box_h(b: Xyxy, canvas_w: f32) -> Xyxy => Xyxy::new(canvas_w - b.x2, b.y1, canvas_w - b.x1, b.y2) => "Invert horizontal reflection on a box in a `canvas_w`-wide coordinate frame.";
}

/// Each view contributes at most 128 sorted proposals in original pixels.
/// Ignore any proposal clipped away with the padding. Weak or empty
/// observations keep the full search. At a side of 640 px,
/// objects with geometric-mean side 32 px contribute half their peak weight.
fn detail_mass(detections: impl Iterator<Item = Detection>, size: [u32; 2], stop: f64) -> f64 {
    let unit = 20. / size[0].max(size[1]).max(1) as f64;
    let mut mass = 0.;
    let mut confident = false;
    for d in detections {
        if d.score > 0.10 {
            let area = d.bbox.area();
            if area == 0. {
                continue;
            }
            let r = (area as f64).sqrt() * unit;
            mass += (d.score as f64).sqrt() / (1. + r * r * r);
            confident |= d.score >= 0.25;
            if mass > stop {
                return mass;
            }
        }
    }
    if confident && mass.is_finite() { mass } else { f64::INFINITY }
}

/// Flip a `[B, C, H, W]` canvas tensor horizontally along `dim = 3` (width).
/// CPU `F32` reverses whole rows in place; GPU and other dtypes stay on device.
pub(crate) fn reflect_tensor_h(x: Tensor) -> Result<Tensor> {
    let width = x.dims()[3];
    if x.device().is_cpu() && x.dtype() == folo_core::DType::F32 && x.is_contiguous() {
        x.update_f32(|v| v.chunks_exact_mut(width).for_each(<[_]>::reverse))?;
        return Ok(x);
    }
    let idx = Tensor::from_vec((0..width as u32).rev().collect::<Vec<_>>(), [width])?;
    Ok(x.index_select(3, &idx.to_device(x.device())?)?)
}

/// Invert horizontal reflection on every batch image's canvas-space detections using each
/// image's actual letterbox canvas width (`lb.out[0]`).
pub(crate) fn reflect_detections_h(dets: &mut [Vec<Detection>], letterboxes: &[folo_data::Letterbox]) {
    for (ds, lb) in dets.iter_mut().zip(letterboxes) {
        let w = lb.out[0] as f32;
        for d in ds {
            d.bbox = reflect_box_h(d.bbox, w);
        }
    }
}

/// Symmetrically merge original-view and unflipped horizontal-mirror detections in original
/// pixels using equal-scale reciprocal matching (neutral preference: score-weighted box average,
/// geometric miss-probability score combination, 0.5x singleton penalty) and final `nms` rules.
///
/// Unlike [`ViewPair::merge`] (which caps matching at 128 detections per view), matches every
/// retained detection so crowded images (e.g. `max_det = 300`) never lose or duplicate objects.
fn merge_with_links(
    scale: Scale,
    a: &[Detection],
    b: &[Detection],
    left: &[Link],
    right: &[Link],
    nms: &NmsConfig,
) -> Vec<Detection> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for (i, d) in a.iter().enumerate() {
        out.push(match reciprocal(left, right, i) {
            Some(j) => scale.combine(d, &b[j]),
            None => scale.single(d, -1.),
        });
    }
    for (i, d) in b.iter().enumerate() {
        if reciprocal(right, left, i).is_none() {
            out.push(scale.single(d, 1.));
        }
    }
    finish(out, nms)
}

pub(crate) fn merge_hflip(
    orig: &[Detection],
    unflipped: &[Detection],
    size: [u32; 2],
    nms: &NmsConfig,
) -> Vec<Detection> {
    // Equal resolutions set `separation = 0`, reducing `ViewPair::merge` to an exact neutral vote.
    let neutral = ViewPair { base: 640, mirrored: 640, pivot: 112. / 640., separation: 0. };
    if orig.len() <= LIMIT && unflipped.len() <= LIMIT {
        return neutral.merge(orig, unflipped, size, nms);
    }
    let scale = Scale { pivot: neutral.pivot * size[0].max(size[1]) as f32, separation: 0. };
    let (left, right) = links_all(orig, unflipped);
    merge_with_links(scale, orig, unflipped, &left, &right, nms)
}

/// Unbounded reciprocal matching helper matching [`links`] semantics across all retained detections.
fn links_all(a: &[Detection], b: &[Detection]) -> (Vec<Link>, Vec<Link>) {
    let (mut left, mut right) = (vec![Link::default(); a.len()], vec![Link::default(); b.len()]);
    let mut by_class: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    let mut roots = Vec::with_capacity(b.len());
    for (j, d) in b.iter().enumerate() {
        by_class.entry(d.class).or_default().push(j);
        roots.push(d.score.sqrt());
    }
    for (i, x) in a.iter().enumerate() {
        let Some(indices) = by_class.get(&x.class) else {
            continue;
        };
        let root = x.score.sqrt();
        for &j in indices {
            let iou = box_iou(&x.bbox, &b[j].bbox);
            if iou >= 0.375 {
                let square = iou * iou;
                let k = square * square;
                left[i].offer(j, k * roots[j]);
                right[j].offer(i, k * root);
            }
        }
    }
    (left, right)
}

impl ViewPair {
    pub(crate) fn new(base: u32, mirrored: u32) -> Result<Self> {
        for side in [base, mirrored] {
            config_error_if!(
                !(super::MIN_IMGSZ..=super::MAX_IMGSZ).contains(&side) || !side.is_multiple_of(32),
                "image views need sizes that are multiples of 32 in 32..=8192, got {side}"
            );
        }
        let (a, b) = (base as f32, mirrored as f32);
        Ok(Self {
            base,
            mirrored,
            pivot: 112. / (a * b).sqrt(),
            separation: (6. * (b - a) / (b + a)).clamp(-1., 1.),
        })
    }

    /// Reserve the matching window even with a small final limit. Let a
    /// lower-scoring second view support an otherwise confident prediction.
    pub(crate) fn view_nms(nms: &NmsConfig) -> NmsConfig {
        let mut view = nms.clone();
        if !view.multi_label {
            view.conf = view.conf.min(0.10);
            if let Some(map) = &mut view.per_class_conf {
                for cutoff in map.values_mut() {
                    *cutoff = cutoff.min(0.10);
                }
            }
        }
        view.max_det = nms.max_det.max(LIMIT);
        view
    }

    /// Flip *after* letterboxing. With an odd padding difference, flipping the
    /// original RGB and unflipping the canvas would introduce a one-pixel shift.
    /// The input is the fresh, private canvas of this view. CPU F32 can
    /// reverse whole rows in place. GPU and other dtypes stay on device.
    pub(crate) fn reflect_input(self, x: Tensor) -> Result<Tensor> {
        debug_assert_eq!(x.dims()[3], self.mirrored as usize);
        reflect_tensor_h(x)
    }

    /// The two input lists have already undergone per-view NMS and score
    /// calibration. They are sorted by decreasing score and clipped to the image.
    pub(crate) fn merge(
        self,
        a: &[Detection],
        b: &[Detection],
        [width, height]: [u32; 2],
        nms: &NmsConfig,
    ) -> Vec<Detection> {
        let scale = Scale { pivot: self.pivot * width.max(height) as f32, separation: self.separation };
        let (left, right) = links(a, b);
        merge_with_links(scale, a, b, &left, &right, nms)
    }
}

fn finish(mut out: Vec<Detection>, nms: &NmsConfig) -> Vec<Detection> {
    // Multi-label validation retains the full calibrated ranking, as it
    // does for a single view. Prediction applies its cut after the merge.
    if !nms.multi_label || nms.conf_inclusive {
        out.retain(|d| nms.score_passes(d.score, nms.conf_for_class(d.class)));
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    if nms.agnostic && !nms.nms_kind.is_soft() {
        out = suppress_across_classes(out, nms);
    }
    out.truncate(nms.max_det);
    out
}

/// Views match boxes per class, so two of them can each keep another class for one object.
/// Each view alone already went through class-agnostic NMS. Repeat its rule on the merged list.
fn suppress_across_classes(sorted: Vec<Detection>, nms: &NmsConfig) -> Vec<Detection> {
    let boxes: Vec<_> = sorted.iter().map(|d| d.bbox).collect();
    let keep = if nms.nms_kind == NmsKind::Diou {
        diou_nms_sorted(&boxes, nms.iou, nms.max_det)
    } else {
        nms_sorted(&boxes, nms.iou, nms.max_det)
    };
    keep.into_iter().map(|i| sorted[i]).collect()
}

pub(super) fn for_each_pair(a: &[Detection], b: &[Detection], mut visit: impl FnMut(usize, usize)) {
    let (left, right) = links(a, b);
    for i in 0..a.len().min(LIMIT) {
        if let Some(j) = reciprocal(&left, &right, i) {
            visit(i, j);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Link {
    index: usize,
    strength: f32,
}

impl Link {
    // Strict comparison gives equal affinities to the earlier candidate.
    fn offer(&mut self, index: usize, strength: f32) {
        if strength > self.strength {
            *self = Self { index, strength };
        }
    }
}

fn reciprocal(a: &[Link], b: &[Link], i: usize) -> Option<usize> {
    let link = a.get(i)?;
    (link.strength > 0. && b[link.index].strength > 0. && b[link.index].index == i).then_some(link.index)
}

// One preferred partner in each direction. Candidates below the first
// 128 still contribute as singles. Hash collisions only add class checks.
fn links(a: &[Detection], b: &[Detection]) -> ([Link; LIMIT], [Link; LIMIT]) {
    let (mut left, mut right) = ([Link::default(); LIMIT], [Link::default(); LIMIT]);
    let mut bins = [0u128; LIMIT];
    let mut roots = [0.; LIMIT];
    for (j, d) in b.iter().take(LIMIT).enumerate() {
        bins[d.class as usize % LIMIT] |= 1 << j;
        roots[j] = d.score.sqrt();
    }
    for (i, x) in a.iter().take(LIMIT).enumerate() {
        let mut candidates = bins[x.class as usize % LIMIT];
        let root = x.score.sqrt();
        while candidates != 0 {
            let j = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            if x.class != b[j].class {
                continue;
            }
            let iou = box_iou(&x.bbox, &b[j].bbox);
            if iou >= 0.375 {
                let square = iou * iou;
                let k = square * square;
                left[i].offer(j, k * roots[j]);
                right[j].offer(i, k * root);
            }
        }
    }
    (left, right)
}

struct Scale {
    pivot: f32,
    separation: f32,
}

impl Scale {
    // Positive favors the mirrored view. Swapping resolutions reverses
    // the preference. Equal resolutions reduce to a neutral vote.
    fn preference(&self, length: f32) -> f32 {
        self.separation * (self.pivot - length) / (self.pivot + length)
    }

    fn single(&self, d: &Detection, side: f32) -> Detection {
        let share = 0.5 * (1. + side * self.preference(d.bbox.area().sqrt()));
        Detection { score: share * d.score, ..*d }
    }

    fn combine(&self, a: &Detection, b: &Detection) -> Detection {
        let (x, y) = (&a.bbox, &b.bbox);
        let (s, t) = (a.score, b.score);
        // The same convex combination for the two ends of each axis keeps
        // the corners ordered, even on a long, thin object.
        let weight = |u: f32, v: f32| {
            let bias = (1.5 * self.preference(0.5 * (u + v))).clamp(-0.9375, 0.9375);
            let w = t * (1. + bias);
            let denom = w + s * (1. - bias);
            if denom > 0. { w / denom } else { 0.5 }
        };
        let wx = weight(x.width(), y.width());
        let wy = weight(x.height(), y.height());
        let bbox = Xyxy::new(
            x.x1 + (y.x1 - x.x1) * wx,
            x.y1 + (y.y1 - x.y1) * wy,
            x.x2 + (y.x2 - x.x2) * wx,
            x.y2 + (y.y2 - x.y2) * wy,
        );
        let z = self.preference(0.5 * (x.area().sqrt() + y.area().sqrt()));
        // Rationalize 1 - sqrt((1-s)(1-t)) to avoid cancellation near zero.
        let neutral = (s + t - s * t) / (1. + ((1. - s) * (1. - t)).max(0.).sqrt());
        let favored = if z > 0. { t } else { s };
        let score = (neutral + z.abs() * (favored - neutral)).clamp(s.min(t), s.max(t));
        Detection { bbox, score, class: a.class }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x, 0., x + 8., 4.), class, score }
    }

    #[test]
    fn ties_class_hash_collisions_and_the_last_mask_bit_preserve_reciprocity() {
        let (mut a, mut b) = (vec![d(0., 0.9, 1); 130], vec![d(0., 0.9, 129); 130]);
        for (i, (x, y)) in a.iter_mut().zip(&mut b).enumerate().skip(2) {
            (*x, *y) = (d(i as f32 * 16., 0.5, 1), d(i as f32 * 16. + 1., 0.5, 1));
        }
        b[1].class = 1;
        let (l, r) = links(&a, &b);
        assert_eq!(
            (reciprocal(&l, &r, 0), reciprocal(&l, &r, 1), reciprocal(&r, &l, 0), reciprocal(&l, &r, 128)),
            (Some(1), None, None, None)
        );
        assert!((2..128).all(|i| reciprocal(&l, &r, i) == Some(i)));
        let nms = NmsConfig { max_det: 1000, conf: 0., ..NmsConfig::default() };
        let out = ViewPair::new(64, 64).unwrap().merge(&a, &b, [2100, 8], &nms);
        assert_eq!((out.len(), out.iter().filter(|p| p.score == 0.25).count()), (260 - 127, 4));
    }

    #[test]
    fn gate_is_inclusive_and_affinity_favors_a_stronger_near_tie() {
        let (x, mut y) = (d(0., 0.6, 2), d(0., 0.4, 2));
        for (x2, want) in [(3., Some(0)), (2.99, None)] {
            y.bbox.x2 = x2;
            let (l, r) = links(&[x], &[y]);
            assert_eq!(reciprocal(&l, &r, 0), want);
        }
        let (l, r) = links(&[x], &[d(0.25, 0.8, 2), d(0., 0.1, 2)]);
        assert_eq!(reciprocal(&l, &r, 0), Some(0));
    }

    #[test]
    fn scale_votes_per_axis_and_reverses_when_views_swap() {
        let a = Detection { bbox: Xyxy::new(0., 0., 20., 400.), ..d(0., 0.6, 1) };
        let b = Detection { bbox: Xyxy::new(2., 8., 22., 408.), ..a };
        let nms = NmsConfig::default();
        let ab = ViewPair::new(640, 960).unwrap().merge(&[a], &[b], [640, 480], &nms);
        let ba = ViewPair::new(960, 640).unwrap().merge(&[b], &[a], [640, 480], &nms);
        assert!(ab.len() == 1 && ba.len() == 1 && ab[0].bbox.x1 > 1. && ab[0].bbox.y1 < 4.);
        assert!(
            ab[0].bbox.to_array().into_iter().zip(ba[0].bbox.to_array()).all(|(x, y)| (x - y).abs() < 1e-5)
        );
        assert_eq!((ab[0].score, ba[0].score), (a.score, b.score));
        assert!(
            [0, 45, 8192 + 32]
                .into_iter()
                .all(|s| ViewPair::new(s, 640).is_err() && ViewPair::new(640, s).is_err())
        );
    }

    #[test]
    fn per_class_threshold_and_limit_apply_after_the_vote() {
        let (pair, a, b) = (
            ViewPair::new(64, 64).unwrap(),
            [d(0., 0.9, 5), d(10., 0.8, 2), d(22., 0.7, 7)],
            [d(10., 0.8, 2)],
        );
        let mut nms = NmsConfig {
            max_det: 2,
            conf: 0.45,
            per_class_conf: Some([(7, 0.35)].into()),
            ..Default::default()
        };
        assert_eq!(pair.merge(&a, &b, [32, 32], &nms), vec![a[1]]);
        nms.conf_inclusive = true;
        assert_eq!(pair.merge(&a, &b, [32, 32], &nms), vec![a[1], d(0., 0.45, 5)]);
        nms.max_det = 3;
        assert_eq!(pair.merge(&a, &b, [32, 32], &nms)[2].score, 0.35);
        let view = ViewPair::view_nms(&nms);
        assert_eq!((view.max_det, view.conf_for_class(7), nms.conf_for_class(7)), (LIMIT, 0.10, 0.35));
    }

    #[test]
    fn agnostic_merge_suppresses_classes_that_only_different_views_kept() {
        let pair = ViewPair::new(64, 64).unwrap();
        // The views disagree about the class of the object at 0. The one at 20 has no rival.
        let (a, b) = ([d(0., 0.9, 1), d(20., 0.6, 3)], [d(0.5, 0.8, 2)]);
        let mut nms = NmsConfig { conf: 0., ..NmsConfig::default() };
        let classes =
            |nms: &NmsConfig| pair.merge(&a, &b, [32, 32], nms).iter().map(|p| p.class).collect::<Vec<_>>();
        assert_eq!(classes(&nms), [1, 2, 3]);
        nms.agnostic = true;
        assert_eq!(classes(&nms), [1, 3]);
        nms.nms_kind = NmsKind::Diou;
        assert_eq!(classes(&nms), [1, 3]);
        // Above their IoU of 0.88 both stay, and score-decaying rules never remove a box by overlap.
        nms.iou = 0.95;
        assert_eq!(classes(&nms), [1, 2, 3]);
        (nms.iou, nms.nms_kind) = (0.7, NmsKind::SoftLinear);
        assert_eq!(classes(&nms), [1, 2, 3]);
        // The same step runs after the horizontal-flip vote.
        nms.nms_kind = NmsKind::Standard;
        assert_eq!(merge_hflip(&a, &b, [32, 32], &nms).len(), 2);
        nms.agnostic = false;
        assert_eq!(merge_hflip(&a, &b, [32, 32], &nms).len(), 3);
    }

    #[test]
    fn hflip_reflection_geometry_and_symmetric_merge() {
        use folo_data::{BBox, Letterbox, LetterboxOptions};

        let check_xyxy = |got: [f32; 4], want: [f32; 4], tol: f32| {
            assert!(
                got.into_iter().zip(want).all(|(g, w)| (g - w).abs() <= tol),
                "got {got:?} want {want:?}"
            );
        };
        for ([w, h], canvas) in [([128u32, 96], 64u32), ([64, 64], 64), ([37, 81], 64), ([53, 96], 96)] {
            let lb = Letterbox::compute(w, h, canvas, canvas, &LetterboxOptions::default());
            let gt = BBox::new(1, 0.28, 0.42, 0.24, 0.30);
            let orig = gt.pixel_xyxy(w, h);
            let flipped = BBox::new(1, 1.0 - gt.cx, gt.cy, gt.w, gt.h).pixel_xyxy(w, h);
            check_xyxy(crate::tta::unflip_xyxy_h(Xyxy::from_array(flipped), w).to_array(), orig, 1e-4);
            let canvas_box = Xyxy::new(
                lb.pad[0] + orig[0] * lb.ratio[0],
                lb.pad[1] + orig[1] * lb.ratio[1],
                lb.pad[0] + orig[2] * lb.ratio[0],
                lb.pad[1] + orig[3] * lb.ratio[1],
            );
            let roundtrip = reflect_box_h(reflect_box_h(canvas_box, lb.out[0] as f32), lb.out[0] as f32);
            check_xyxy(lb.unmap_xyxy(roundtrip.to_array()), orig, 1e-4);
        }

        // Neutral merge is symmetric in (a, b), halves unmatched singletons, and handles zero scores safely.
        let (a, b) = ([d(10., 0.80, 0), d(40., 0.60, 1)], [d(11., 0.70, 0), d(80., 0.50, 2)]);
        let nms = NmsConfig { conf: 0.0, conf_inclusive: true, ..NmsConfig::default() };
        let (ab, ba) = (merge_hflip(&a, &b, [120, 40], &nms), merge_hflip(&b, &a, [120, 40], &nms));
        assert_eq!((ab.len(), ba.len()), (3, 3));
        for (x, y) in ab.iter().zip(&ba) {
            assert!(x.class == y.class && (x.score - y.score).abs() <= 1e-6);
            check_xyxy(x.bbox.to_array(), y.bbox.to_array(), 1e-5);
        }
        assert!((ab[1].score - 0.30).abs() <= 1e-6 && (ab[2].score - 0.25).abs() <= 1e-6);

        let z = [d(10., 0.0, 0)];
        let merged_zero = merge_hflip(&z, &z, [64, 64], &nms);
        assert!(merged_zero.len() == 2 && merged_zero.iter().all(|det| det.bbox.is_finite()));

        // Crowded images (> 128 detections per view) match every object without halving scores past index 127.
        let crowded: Vec<Detection> = (0..150)
            .map(|i| Detection {
                bbox: Xyxy::new((i as f32) * 30.0, 0.0, (i as f32) * 30.0 + 10.0, 10.0),
                score: 0.80,
                class: (i % 5) as u32,
            })
            .collect();
        let merged_crowded = merge_hflip(
            &crowded,
            &crowded,
            [5000, 100],
            &NmsConfig { conf: 0.50, max_det: 300, ..Default::default() },
        );
        assert!(
            merged_crowded.len() == 150 && merged_crowded.iter().all(|det| (det.score - 0.80).abs() <= 1e-6)
        );
    }
}
