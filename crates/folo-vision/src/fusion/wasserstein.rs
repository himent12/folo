//! Exact closed-form 2-Wasserstein (Bures–Wasserstein) Gaussian box barycenter fusion.
//!
//! Models each axis-aligned detection box `[x1, y1, x2, y2]` as the moment-matched 2D axis-aligned
//! Gaussian of the uniform distribution over its interior:
//!
//! ```text
//! μ = (cx, cy) = ((x1 + x2)/2, (y1 + y2)/2),    Σ = diag(w² / 12, h² / 12)
//! σ = (σ_x, σ_y) = (w / √12, h / √12)
//! ```
//!
//! Because diagonal covariance matrices commute, the exact 2-Wasserstein distance between two boxes
//! `A, B` has the closed form:
//!
//! ```text
//! W₂²(P_A, P_B) = (cx_A − cx_B)² + (cy_A − cy_B)² + (σ_{x,A} − σ_{x,B})² + (σ_{y,A} − σ_{y,B})²
//! ```
//!
//! and the unique exact 2-Wasserstein barycenter minimizing `Σ_i α_i W₂²(P_i, P)` over all
//! non-negative normalized weights `Σ_i α_i = 1` is linear in centers and **standard deviations**:
//!
//! ```text
//! μ* = Σ_i α_i μ_i,    σ* = Σ_i α_i σ_i    ⇒    w* = √12 · σ_x*,  h* = √12 · σ_y*
//! ```
//!
//! Optional per-edge DFL precisions `[p_l, p_t, p_r, p_b]` weight the horizontal and vertical
//! Gaussian marginals by their harmonic axis precision (`2 p_l p_r / (p_l + p_r)` and
//! `2 p_t p_b / (p_t + p_b)`), yielding an anisotropic product-measure W2 barycenter that is
//! guaranteed non-degenerate (`x2 >= x1`, `y2 >= y1`).

use crate::boxes::Xyxy;

use super::prefilter::Members;
use super::{overlap, resolve_owners};

/// `√12 = 2√3`, converting Gaussian standard deviations `(σ_x, σ_y)` back to box width/height `(w, h)`.
const SQRT_12: f64 = 3.464_101_615_137_754_4;

/// `1 / √12`, converting box width/height `(w, h)` to uniform-rectangle standard deviations `(σ_x, σ_y)`.
const INV_SQRT_12: f64 = 1.0 / SQRT_12;

/// Moment-matched 2D axis-aligned Gaussian `N((cx, cy), diag(sigma_x², sigma_y²))` of a bounding box.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GaussianBox {
    /// Center x-coordinate `μ_x`.
    pub cx: f64,
    /// Center y-coordinate `μ_y`.
    pub cy: f64,
    /// Horizontal standard deviation `σ_x = w / √12 >= 0`.
    pub sigma_x: f64,
    /// Vertical standard deviation `σ_y = h / √12 >= 0`.
    pub sigma_y: f64,
}

impl GaussianBox {
    /// Convert an [`Xyxy`] box into its moment-matched 2D Gaussian `N((cx, cy), diag(w²/12, h²/12))`.
    #[inline]
    pub fn from_xyxy(b: &Xyxy) -> Self {
        let (x1, y1, x2, y2) = (f64::from(b.x1), f64::from(b.y1), f64::from(b.x2), f64::from(b.y2));
        let cx = 0.5 * (x1 + x2);
        let cy = 0.5 * (y1 + y2);
        let w = (x2 - x1).max(0.0);
        let h = (y2 - y1).max(0.0);
        Self { cx, cy, sigma_x: w * INV_SQRT_12, sigma_y: h * INV_SQRT_12 }
    }

    /// Convert back to an [`Xyxy`] bounding box (`w = √12 · σ_x`, `h = √12 · σ_y`).
    #[inline]
    pub fn to_xyxy(self) -> Xyxy {
        let hw = 0.5 * SQRT_12 * self.sigma_x.max(0.0);
        let hh = 0.5 * SQRT_12 * self.sigma_y.max(0.0);
        Xyxy::new((self.cx - hw) as f32, (self.cy - hh) as f32, (self.cx + hw) as f32, (self.cy + hh) as f32)
    }

    /// Exact squared 2-Wasserstein distance `W₂²(self, other)` in pixels².
    #[inline]
    pub fn w2_squared(self, other: Self) -> f64 {
        let dx = self.cx - other.cx;
        let dy = self.cy - other.cy;
        let dsx = self.sigma_x - other.sigma_x;
        let dsy = self.sigma_y - other.sigma_y;
        dx * dx + dy * dy + dsx * dsx + dsy * dsy
    }
}

/// Exact squared 2-Wasserstein distance `W₂²` between two axis-aligned boxes modeled as
/// `N((cx, cy), diag(w²/12, h²/12))`.
#[inline]
pub fn w2_squared_distance(a: &Xyxy, b: &Xyxy) -> f64 {
    GaussianBox::from_xyxy(a).w2_squared(GaussianBox::from_xyxy(b))
}

/// Exact 2-Wasserstein distance `W₂(a, b) = sqrt(W₂²(a, b))` in pixels.
#[inline]
pub fn w2_distance(a: &Xyxy, b: &Xyxy) -> f64 {
    w2_squared_distance(a, b).sqrt()
}

#[inline]
fn max_valid_weight(boxes: &[Xyxy], weights: &[f64]) -> Option<f64> {
    let max_w = boxes
        .iter()
        .zip(weights)
        .filter(|(b, w)| b.is_finite() && w.is_finite() && **w > 0.0)
        .map(|(_, &w)| w)
        .fold(0.0f64, f64::max);
    (max_w > 0.0).then_some(max_w)
}

/// Exact closed-form 2-Wasserstein barycenter of candidate `boxes` with non-negative `weights`.
///
/// Minimizes `Σ_i α_i W₂²(P_i, P)` over all 2D axis-aligned Gaussians `P = N(μ, diag(σ_x², σ_y²))`.
/// Ignores non-finite boxes or non-positive/non-finite weights; returns `None` if no valid weighted
/// box remains.
pub fn w2_barycenter(boxes: &[Xyxy], weights: &[f64]) -> Option<Xyxy> {
    assert_eq!(boxes.len(), weights.len(), "w2_barycenter: boxes and weights length mismatch");
    let max_w = max_valid_weight(boxes, weights)?;
    let (mut sum_w, mut cx, mut cy, mut sx, mut sy) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for (b, &w) in boxes.iter().zip(weights) {
        if !b.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        let wn = w / max_w;
        let g = GaussianBox::from_xyxy(b);
        sum_w += wn;
        cx += wn * g.cx;
        cy += wn * g.cy;
        sx += wn * g.sigma_x;
        sy += wn * g.sigma_y;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return None;
    }
    let inv = 1.0 / sum_w;
    Some(GaussianBox { cx: cx * inv, cy: cy * inv, sigma_x: sx * inv, sigma_y: sy * inv }.to_xyxy())
}

/// Harmonic axis precision `(p_x, p_y)` from per-side DFL edge precisions `[p_l, p_t, p_r, p_b]`.
///
/// Equals the reciprocal of the mean horizontal / vertical edge variance:
/// `p_x = 2 p_l p_r / (p_l + p_r)`, `p_y = 2 p_t p_b / (p_t + p_b)`.
#[inline]
fn axis_precisions(p: [f32; 4]) -> (f64, f64) {
    let pair = |a: f32, b: f32| -> f64 {
        let (a, b) = (f64::from(a), f64::from(b));
        if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 { (2.0 * a * b) / (a + b) } else { 0.0 }
    };
    (pair(p[0], p[2]), pair(p[1], p[3]))
}

/// Precision-weighted anisotropic 2-Wasserstein Gaussian barycenter of `boxes` with base `weights`
/// and per-side DFL edge precisions `precisions` (`[p_l, p_t, p_r, p_b]`).
///
/// Applies exact 1-D W2 barycenter fusion independently to the horizontal marginal
/// `N(cx, σ_x²)` (weighted by `weights[i] * p_x(i)`) and vertical marginal `N(cy, σ_y²)`
/// (weighted by `weights[i] * p_y(i)`), guaranteeing `x2 >= x1` and `y2 >= y1`.
pub fn w2_barycenter_precision(boxes: &[Xyxy], weights: &[f64], precisions: &[[f32; 4]]) -> Option<Xyxy> {
    assert_eq!(boxes.len(), weights.len(), "w2_barycenter_precision: boxes/weights mismatch");
    assert_eq!(boxes.len(), precisions.len(), "w2_barycenter_precision: boxes/precisions mismatch");
    let max_w = max_valid_weight(boxes, weights)?;
    let (mut max_wx, mut max_wy) = (0.0f64, 0.0f64);
    for ((b, &w), &p) in boxes.iter().zip(weights).zip(precisions) {
        if !b.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        let wn = w / max_w;
        let (px, py) = axis_precisions(p);
        let (wx, wy) = (wn * px, wn * py);
        if wx.is_finite() {
            max_wx = max_wx.max(wx);
        }
        if wy.is_finite() {
            max_wy = max_wy.max(wy);
        }
    }
    if max_wx <= 0.0 || max_wy <= 0.0 {
        return w2_barycenter(boxes, weights);
    }
    let (mut wx_sum, mut wy_sum, mut cx, mut sx, mut cy, mut sy) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for ((b, &w), &p) in boxes.iter().zip(weights).zip(precisions) {
        if !b.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        let wn = w / max_w;
        let g = GaussianBox::from_xyxy(b);
        let (px, py) = axis_precisions(p);
        let (wx, wy) = ((wn * px) / max_wx, (wn * py) / max_wy);
        if wx > 0.0 && wx.is_finite() {
            wx_sum += wx;
            cx += wx * g.cx;
            sx += wx * g.sigma_x;
        }
        if wy > 0.0 && wy.is_finite() {
            wy_sum += wy;
            cy += wy * g.cy;
            sy += wy * g.sigma_y;
        }
    }
    if wx_sum <= 0.0 || wy_sum <= 0.0 || !wx_sum.is_finite() || !wy_sum.is_finite() {
        return w2_barycenter(boxes, weights);
    }
    Some(
        GaussianBox { cx: cx / wx_sum, cy: cy / wy_sum, sigma_x: sx / wx_sum, sigma_y: sy / wy_sum }
            .to_xyxy(),
    )
}

/// Cluster-level Wasserstein-2 Gaussian Box Barycenter Fusion (`BoxFusion::W2`).
///
/// For each NMS-kept box `k`, gathers its exclusive NMS-owned cluster members `j` with
/// `IoU(b_k, b_j) >= iou`, weights each member by its score times the scale-normalized
/// 2-Wasserstein affinity `exp(−W₂(b_k, b_j) / max(√area(b_k), 1.0))` (and optional per-side DFL
/// edge precisions via harmonic axis precision), and returns the exact closed-form 2-Wasserstein
/// Gaussian barycenter.
#[allow(clippy::too_many_arguments)]
pub fn fuse_boxes_w2(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    agnostic: bool,
    iou: f32,
    owner: Option<&[u32]>,
    nms_iou: f32,
    precision: Option<&dyn Fn(usize) -> [f32; 4]>,
) -> Vec<Xyxy> {
    let owners =
        resolve_owners("fuse_boxes_w2", kept, boxes, scores, classes, agnostic, owner, nms_iou, false);
    let grouped = Members::new(kept, classes, agnostic, &owners);
    let mut c_boxes = Vec::new();
    let mut c_weights = Vec::new();
    let mut c_precs = Vec::new();
    kept.iter()
        .enumerate()
        .map(|(kp, &k)| {
            let b = boxes[k];
            if !b.is_finite() {
                return b;
            }
            let ba = b.area();
            let gk = GaussianBox::from_xyxy(&b);
            let scale = f64::from(ba).sqrt().max(1.0);
            c_boxes.clear();
            c_weights.clear();
            c_precs.clear();
            for j in grouped.of(kp, k) {
                if !scores[j].is_finite() || scores[j] <= 0.0 {
                    continue;
                }
                let weight = if j == k {
                    f64::from(scores[j])
                } else if boxes[j].is_finite() {
                    let o = overlap(&b, ba, &boxes[j]);
                    let passes = o >= iou;
                    if !passes {
                        continue;
                    }
                    let w2 = gk.w2_squared(GaussianBox::from_xyxy(&boxes[j])).sqrt();
                    f64::from(scores[j]) * (-w2 / scale).exp()
                } else {
                    continue;
                };
                c_boxes.push(boxes[j]);
                c_weights.push(weight);
                if let Some(pf) = precision {
                    c_precs.push(pf(j));
                }
            }
            if c_boxes.len() <= 1 {
                return b;
            }
            let fused = if precision.is_some() {
                w2_barycenter_precision(&c_boxes, &c_weights, &c_precs)
            } else {
                w2_barycenter(&c_boxes, &c_weights)
            };
            fused.unwrap_or(b)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::{fuse_boxes, fuse_boxes_sebf};

    fn frechet_objective(candidate: &Xyxy, boxes: &[Xyxy], weights: &[f64]) -> f64 {
        let g = GaussianBox::from_xyxy(candidate);
        let wsum: f64 = weights.iter().sum();
        boxes.iter().zip(weights).map(|(b, &w)| (w / wsum) * g.w2_squared(GaussianBox::from_xyxy(b))).sum()
    }

    #[test]
    fn nan_fusion_threshold_excludes_neighbors() {
        let boxes = [Xyxy::new(0., 0., 10., 10.), Xyxy::new(1., 0., 11., 10.)];
        let fuse = |iou| fuse_boxes_w2(&[0], &boxes, &[0.9, 0.8], &[0, 0], false, iou, None, 0.7, None);
        assert_ne!(fuse(0.6)[0], boxes[0]);
        assert_eq!(fuse(f32::NAN), [boxes[0]]);
    }

    #[test]
    fn w2_barycenter_frechet_optimality_symmetry_and_invariants() {
        let boxes = [
            Xyxy::new(10.0, 20.0, 50.0, 80.0),
            Xyxy::new(14.0, 18.0, 56.0, 76.0),
            Xyxy::new(8.0, 22.0, 48.0, 84.0),
        ];
        let weights = [0.5, 0.3, 0.2];
        let bary = w2_barycenter(&boxes, &weights).unwrap();
        let f_opt = frechet_objective(&bary, &boxes, &weights);

        // Any perturbation in cx, cy, w, or h strictly increases the weighted W2² Fréchet objective.
        for (dx1, dy1, dx2, dy2) in [
            (0.2, 0.0, 0.2, 0.0),
            (-0.2, 0.0, -0.2, 0.0),
            (0.0, 0.2, 0.0, 0.2),
            (-0.15, 0.0, 0.15, 0.0),
            (0.0, -0.15, 0.0, 0.15),
        ] {
            let pert = Xyxy::new(bary.x1 + dx1, bary.y1 + dy1, bary.x2 + dx2, bary.y2 + dy2);
            let f_pert = frechet_objective(&pert, &boxes, &weights);
            assert!(f_pert > f_opt + 1e-6, "perturbation did not raise W2 objective: {f_pert} vs {f_opt}");
        }

        // Permutation symmetry
        let perm_boxes = [boxes[2], boxes[0], boxes[1]];
        let perm_weights = [weights[2], weights[0], weights[1]];
        let bary_perm = w2_barycenter(&perm_boxes, &perm_weights).unwrap();
        for (a, b) in bary.to_array().into_iter().zip(bary_perm.to_array()) {
            assert!((a - b).abs() < 1e-5, "permutation broke symmetry: {a} vs {b}");
        }

        // Idempotence on identical copies
        let dup = [boxes[0], boxes[0], boxes[0]];
        let dup_bary = w2_barycenter(&dup, &[1.0, 2.5, 0.5]).unwrap();
        for (a, b) in dup_bary.to_array().into_iter().zip(boxes[0].to_array()) {
            assert!((a - b).abs() < 1e-5);
        }

        // Translation & uniform scale equivariance
        let shifted: Vec<Xyxy> =
            boxes.iter().map(|b| Xyxy::new(b.x1 + 17.5, b.y1 - 9.25, b.x2 + 17.5, b.y2 - 9.25)).collect();
        let b_shift = w2_barycenter(&shifted, &weights).unwrap();
        assert!((b_shift.x1 - (bary.x1 + 17.5)).abs() < 1e-4);
        assert!((b_shift.y2 - (bary.y2 - 9.25)).abs() < 1e-4);

        let scaled: Vec<Xyxy> = boxes.iter().map(|b| b.scale(2.5, 2.5)).collect();
        let b_scale = w2_barycenter(&scaled, &weights).unwrap();
        for (a, b) in b_scale.to_array().into_iter().zip(bary.scale(2.5, 2.5).to_array()) {
            assert!((a - b).abs() < 1e-4);
        }

        // Exact W2 metric axioms: non-negativity, symmetry, zero iff equal
        assert_eq!(w2_squared_distance(&boxes[0], &boxes[0]), 0.0);
        assert!(w2_squared_distance(&boxes[0], &boxes[1]) > 0.0);
        assert!(
            (w2_squared_distance(&boxes[0], &boxes[1]) - w2_squared_distance(&boxes[1], &boxes[0])).abs()
                < 1e-12
        );
    }

    #[test]
    fn w2_precision_weighting_and_comparison_against_vote_and_sebf() {
        // Ground-truth box [100, 100, 200, 200]; candidate 0 is accurate & sharp, candidate 1 is noisy & blurry,
        // candidate 2 is an outlier shifted box still above cluster IoU 0.70.
        let gt = Xyxy::new(100.0, 100.0, 200.0, 200.0);
        let boxes = [
            Xyxy::new(100.5, 99.5, 200.2, 199.8),
            Xyxy::new(94.0, 106.0, 195.0, 207.0),
            Xyxy::new(112.0, 110.0, 212.0, 210.0),
        ];
        let scores = [0.88f32, 0.72, 0.68];
        let classes = [0u32, 0, 0];
        let precs = [[12.0f32, 12.0, 12.0, 12.0], [1.5, 1.5, 1.5, 1.5], [0.8, 0.8, 0.8, 0.8]];
        let prec_fn = |j: usize| precs[j];

        // Precision-weighted W2 barycenter strongly favors sharp candidate 0 over blurry candidates
        let w2_plain = w2_barycenter(&boxes, &[0.88, 0.72, 0.68]).unwrap();
        let w2_prec = w2_barycenter_precision(&boxes, &[0.88, 0.72, 0.68], &precs).unwrap();
        assert!(w2_distance(&w2_prec, &gt) < w2_distance(&w2_plain, &gt));

        // Compare cluster fusion helpers: W2 vs Vote (WBF) vs SEBF
        let kept = [0usize];
        let vote = fuse_boxes(&kept, &boxes, &scores, &classes, false, 0.65, None)[0];
        let sebf =
            fuse_boxes_sebf(&kept, &boxes, &scores, &classes, false, 0.65, None, 0.70, Some(&prec_fn))[0];
        let w2 = fuse_boxes_w2(&kept, &boxes, &scores, &classes, false, 0.65, None, 0.70, Some(&prec_fn))[0];
        let iou_gt = |b: &Xyxy| crate::boxes::iou(b, &gt, crate::boxes::IouKind::Iou);
        assert!(
            iou_gt(&w2) > iou_gt(&vote),
            "W2 ({}) should beat plain Vote ({})",
            iou_gt(&w2),
            iou_gt(&vote)
        );
        assert!(iou_gt(&w2) > 0.95 && iou_gt(&sebf) > 0.95);
        assert!(w2.x2 >= w2.x1 && w2.y2 >= w2.y1);
    }
}
