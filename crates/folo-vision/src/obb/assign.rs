//! Task-aligned assignment for rotated boxes.

use folo_data::dataset::obb::ObbTarget;

use super::ObbBox;
use super::head::HostBranch;
use super::probiou::probiou_f64;
use crate::assign::{
    GridLevel, Pick, PowOp, ResolvedPositive, TalConfig, keep_topk, level_candidate_rect, resolve_flat_picks,
};
use crate::boxes::Xyxy;
use crate::decode::{Anchors, sigmoid};

/// An anchor-inside-box test in the box's own frame.
struct Inside {
    center: [f64; 2],
    dir: [f64; 2],
    half: [f64; 2],
}

impl Inside {
    /// `b` with every side widened to at least `min_side`, so small objects still contain anchors.
    fn new(b: &ObbBox, min_side: f32) -> (Self, Xyxy) {
        let wide = ObbBox { w: b.w.max(min_side), h: b.h.max(min_side), ..*b };
        let (s, c) = (b.angle as f64).sin_cos();
        let half = [0.5 * wide.w as f64, 0.5 * wide.h as f64];
        (Inside { center: [b.cx as f64, b.cy as f64], dir: [c, s], half }, Xyxy::from_array(wide.aabb()))
    }

    #[inline]
    fn contains(&self, [x, y]: [f32; 2], eps: f64) -> bool {
        let (dx, dy) = (x as f64 - self.center[0], y as f64 - self.center[1]);
        let [c, s] = self.dir;
        self.half[0] - (dx * c + dy * s).abs() > eps && self.half[1] - (dy * c - dx * s).abs() > eps
    }
}

/// The positives of image `b`: the task-aligned assigner of the detection loss (docs/MODEL.md §7.3) with an
/// inside-the-rotated-box test and ProbIoU in place of CIoU. Sorted by anchor.
pub(super) fn assign_image(
    h: &HostBranch,
    b: usize,
    anchors: &Anchors,
    grid: Option<&[GridLevel]>,
    targets: &[ObbTarget],
    reg_max: usize,
    tal: &TalConfig,
) -> Vec<ResolvedPositive> {
    let mut scratch = vec![0.0; 4 * reg_max];
    let mut decoded: Vec<Option<[f64; 5]>> = vec![None; h.n_a];
    let (alpha, beta) = (PowOp::from_exp(tal.alpha), PowOp::from_exp(tal.beta));
    let (mut cands, mut flat) = (Vec::new(), Vec::with_capacity(targets.len() * tal.topk));
    for (g, t) in targets.iter().enumerate() {
        let (inside, bounds) = Inside::new(&t.bbox, tal.min_box_size);
        let (gt, scores) = (t.bbox.to_array().map(f64::from), h.class_row(b, t.class as usize));
        cands.clear();
        let mut visit = |a: usize| {
            if !inside.contains(anchors.point_px(a), tal.eps as f64) {
                return;
            }
            let pred = *decoded[a]
                .get_or_insert_with(|| h.decode(b, a, anchors, &mut scratch).to_array().map(f64::from));
            let u = probiou_f64(pred, gt).max(0.0) as f32;
            cands.push(Pick { anchor: a as u32, m: alpha.apply(sigmoid(scores[a])) * beta.apply(u), u });
        };
        match grid {
            Some(levels) => {
                for r in levels.iter().map(|l| level_candidate_rect(&bounds, tal.eps, l)) {
                    for y in r.y0..r.y1 {
                        (r.x0..r.x1).for_each(|x| visit(r.start + y * r.width + x));
                    }
                }
            }
            None => (0..h.n_a).for_each(visit),
        }
        keep_topk(&mut cands, tal.topk);
        flat.extend(cands.iter().map(|p| (p.anchor, g as u32, p.m, p.u)));
    }
    resolve_flat_picks(targets.len(), flat, tal)
}

/// The two ways to describe `gt` with an angle in `[-π/4, 3π/4)`, the range of the angle output, and of those the one
/// whose angle is closer to `angle`.
///
/// A rectangle turned by 90° with its sides swapped is the same rectangle. Fitting distances and angle to the closer
/// description halves how far a prediction has to turn, and a square needs no particular one of its four orientations.
///
/// An object just past the end of the range has its nearest description outside it, which the output cannot reach. The
/// target is then the nearer one inside, so a prediction at that end turns back through the range, at most 90°. Aiming
/// outside instead would leave it stuck at the end, up to 45° off.
pub(super) fn nearest_description(gt: &ObbBox, angle: f64) -> [f64; 5] {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let [cx, cy, w, h, t] = gt.to_array().map(f64::from);
    let first = (t + FRAC_PI_4).rem_euclid(PI) - FRAC_PI_4;
    let second = if first >= FRAC_PI_4 { first - FRAC_PI_2 } else { first + FRAC_PI_2 };
    if (first - angle).abs() <= (second - angle).abs() {
        [cx, cy, w, h, first]
    } else {
        [cx, cy, h, w, second]
    }
}
