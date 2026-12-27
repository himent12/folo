//! Task-aligned assigner (TAL, `docs/MODEL.md` §7.3) and DFL target encoding (§7.4), on plain arrays.

use crate::boxes::{Xyxy, ciou_eps};
use crate::decode::Anchors;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// `G * A` above which candidate scoring runs in parallel over gts.
const PAR_WORK: usize = 1 << 17;

/// Assigner hyper-parameters. Defaults are `docs/MODEL.md` §7.3's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TalConfig {
    /// Candidates kept per gt.
    pub topk: usize,
    /// Exponent of the classification score in the alignment metric.
    pub alpha: f32,
    /// Exponent of the IoU in the alignment metric.
    pub beta: f32,
    /// Margin for the anchor-inside-gt test and the normalisation denominator.
    pub eps: f32,
    /// Candidate selection widens every gt side shorter than this (pixels) about its centre (`0` disables).
    pub min_box_size: f32,
    /// After conflict resolution each gt keeps only its `topk2` highest-metric positives (`Some(1)` for o2o).
    pub topk2: Option<usize>,
    /// Epsilon-free target normalization (`m * u_max / m_max` when `m_max > 0`). Default `false`.
    pub eps_free: bool,
    /// Scale-adaptive Plain-IoU + NWD blending weight `λ₀` in `[0, 1]` (`0.0` uses legacy CIoU).
    pub nwd_weight: f32,
    /// Small-Target-Aware Label Assignment (STAL) scale threshold in input pixels (`0.0` = disabled).
    /// Ground-truth boxes with `sqrt(w * h) < stal_min_px` receive NWD-backed similarity and guaranteed
    /// nearest-center fallback matches so tiny objects are never starved of positive gradients.
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub stal_min_px: f32,
}

impl Default for TalConfig {
    fn default() -> Self {
        Self {
            topk: 10,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 16.0,
            topk2: None,
            eps_free: false,
            nwd_weight: 0.0,
            stal_min_px: 0.0,
        }
    }
}

/// Plain IoU of two `xyxy` boxes (with `eps = 1e-7` in denominator).
#[inline]
pub fn iou_plain(a: &Xyxy, b: &Xyxy) -> f32 {
    const EPS: f32 = 1e-7;
    let inter = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0) * (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    inter / (a.area() + b.area() - inter + EPS)
}

/// Normalized Wasserstein Distance (NWD) between two `xyxy` boxes modeled as 2D Gaussians with scale `c`.
#[inline]
pub fn nwd_box(a: &Xyxy, b: &Xyxy, c: f32) -> f32 {
    let (dcx, dcy) = (0.5 * (a.x1 + a.x2 - b.x1 - b.x2), 0.5 * (a.y1 + a.y2 - b.y1 - b.y2));
    let (dw, dh) = ((a.x2 - a.x1) - (b.x2 - b.x1), (a.y2 - a.y1) - (b.y2 - b.y1));
    (-((dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6).sqrt()) / c).exp()
}

/// Scale-adaptive NWD weight `λ(s_g) = weight · exp(−(s_g / 24)²)` for a GT box in image pixels (`s_g² = w · h`).
#[inline]
pub fn nwd_lambda(gt_px: &Xyxy, weight: f32) -> f32 {
    if weight <= 0.0 { 0.0 } else { weight * (-gt_px.area() / (24.0 * 24.0)).exp() }
}

/// Whether `gt_px` qualifies for Small-Target-Aware Label Assignment (finite positive-area GT box
/// with `stal_min_px > 0` and `sqrt(w * h) < stal_min_px`).
#[inline]
pub fn is_stal_small(gt_px: &Xyxy, stal_min_px: f32) -> bool {
    if !(stal_min_px.is_finite() && stal_min_px > 0.0 && gt_px.is_finite()) {
        return false;
    }
    let (w, h) = (gt_px.x2 - gt_px.x1, gt_px.y2 - gt_px.y1);
    if !(w > 0.0 && h > 0.0) {
        return false;
    }
    let area = w * h;
    area.is_finite() && area > 0.0 && area.sqrt() < stal_min_px
}

#[inline]
fn safe_stal_score(gt: &Xyxy, pd: &Xyxy, stal_c: f32) -> f32 {
    let s = nwd_box(gt, pd, stal_c);
    if s.is_finite() { s.clamp(0.1, 1.0) } else { 0.1 }
}

/// Scale constant `C` for STAL's NWD similarity (`max(0.8 * stal_min_px, 4.0)`, giving `12.8` at `16 px`).
#[inline]
pub fn stal_nwd_scale(stal_min_px: f32) -> f32 {
    (stal_min_px * 0.8).max(4.0)
}

/// Guaranteed minimum anchor matches per STAL-eligible small target (`2` for `o2m`, `1` for `o2o`).
#[inline]
pub(crate) fn stal_min_matches(cfg: &TalConfig) -> usize {
    let cap = cfg.topk2.map_or(2, |k2| k2.min(2));
    cfg.topk.min(cap)
}

impl TalConfig {
    /// The one-to-one head's assignment (MODEL.md §6.6): `topk = 7`, `topk2 = Some(1)`.
    pub fn o2o() -> Self {
        Self::default().one_to_one()
    }

    /// These settings with the one-to-one selection (`topk = 7`, `topk2 = Some(1)`).
    pub fn one_to_one(self) -> Self {
        Self { topk: 7, topk2: Some(1), ..self }
    }
}

/// Per-anchor assignment targets. Background entries have `fg_mask = false`, `target_labels = num_classes`, `target_scores = 0`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Assignment {
    /// Whether the anchor is foreground.
    pub fg_mask: Vec<bool>,
    /// Index of the assigned gt.
    pub target_gt: Vec<usize>,
    /// Class of the assigned gt.
    pub target_labels: Vec<u32>,
    /// Box of the assigned gt (original, not enlarged), in input pixels.
    pub target_bboxes: Vec<Xyxy>,
    /// Normalised alignment score for the target class (soft classification target).
    pub target_scores: Vec<f32>,
    /// Number of foreground anchors.
    pub num_fg: usize,
}

impl Assignment {
    /// Dense classification target `[A, num_classes]`: `target_scores[a]` at `target_labels[a]`, 0 elsewhere.
    pub fn dense_scores(&self, num_classes: usize) -> Vec<f32> {
        let mut out = vec![0.0; self.fg_mask.len() * num_classes];
        for (a, &fg) in self.fg_mask.iter().enumerate() {
            if fg {
                out[a * num_classes + self.target_labels[a] as usize] = self.target_scores[a];
            }
        }
        out
    }
}

/// Candidate-selection box (§7.3 step 1): widens any side shorter than `min_size` about the box centre.
#[inline]
pub fn candidate_box(b: &Xyxy, min_size: f32) -> Xyxy {
    let widen = |lo: f32, hi: f32| {
        if hi - lo < min_size {
            let c = (lo + hi) * 0.5;
            (c - min_size * 0.5, c + min_size * 0.5)
        } else {
            (lo, hi)
        }
    };
    let ((x1, x2), (y1, y2)) = (widen(b.x1, b.x2), widen(b.y1, b.y2));
    Xyxy::new(x1, y1, x2, y2)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pick {
    pub anchor: u32,
    pub m: f32,
    pub u: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedPositive {
    pub anchor: u32,
    pub gt: usize,
    pub score: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PowOp {
    Zero,
    Half,
    One,
    Six,
    Int(u32),
    General(f32),
}

impl PowOp {
    #[inline]
    pub(crate) fn from_exp(exp: f32) -> Self {
        match exp {
            0.5 => Self::Half,
            6.0 => Self::Six,
            1.0 => Self::One,
            0.0 => Self::Zero,
            _ if (2.0..=32.0).contains(&exp) && exp.fract() == 0.0 => Self::Int(exp as u32),
            _ => Self::General(exp),
        }
    }

    #[inline]
    pub(crate) fn apply(self, x: f32) -> f32 {
        match self {
            Self::Zero => 1.0,
            Self::Half => (x + 0.0).sqrt(),
            Self::One => x,
            Self::Six => {
                let d2 = (x as f64) * (x as f64);
                (d2 * d2 * d2) as f32
            }
            Self::Int(mut n) => {
                let (mut base, mut acc) = (x as f64, 1.0f64);
                while n > 0 {
                    if n & 1 != 0 {
                        acc *= base;
                    }
                    n >>= 1;
                    if n > 0 {
                        base *= base;
                    }
                }
                acc as f32
            }
            Self::General(e) => x.powf(e),
        }
    }
}

#[inline]
pub(crate) fn candidate_metric(
    gt: &Xyxy,
    pred: &Xyxy,
    score: f32,
    lam: f32,
    nwd_weight: f32,
    alpha: PowOp,
    beta: PowOp,
) -> (f32, f32) {
    let u = if nwd_weight > 0.0 {
        (1.0 - lam) * iou_plain(gt, pred) + lam * nwd_box(gt, pred, 12.8)
    } else {
        ciou_eps(gt, pred).max(0.0)
    };
    (alpha.apply(score) * beta.apply(u), u)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn candidate_metric_stal(
    gt: &Xyxy,
    pred: &Xyxy,
    score: f32,
    lam: f32,
    nwd_weight: f32,
    stal_c: f32,
    alpha: PowOp,
    beta: PowOp,
) -> (f32, f32) {
    let (m_base, u_base) = candidate_metric(gt, pred, score, lam, nwd_weight, alpha, beta);
    if stal_c <= 0.0 {
        return (m_base, u_base);
    }
    let u = u_base.max(nwd_box(gt, pred, stal_c));
    (alpha.apply(score) * beta.apply(u), u)
}

fn top_k_ranked_anchors(mut ranked: Vec<(f32, u32)>, k: usize) -> Vec<u32> {
    let cmp = |x: &(f32, u32), y: &(f32, u32)| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1));
    if ranked.len() > k {
        ranked.select_nth_unstable_by(k - 1, cmp);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(cmp);
    ranked.into_iter().map(|(_, a)| a).collect()
}

/// Up to `k` anchor indices closest to `gt`'s center by squared Euclidean distance (ties broken by index).
pub(crate) fn nearest_anchors_to_center(gt: &Xyxy, anchor_points: &[[f32; 2]], k: usize) -> Vec<u32> {
    if k == 0 || anchor_points.is_empty() {
        return Vec::new();
    }
    let (cx, cy) = (0.5 * (gt.x1 + gt.x2), 0.5 * (gt.y1 + gt.y2));
    let ranked = anchor_points
        .iter()
        .enumerate()
        .map(|(a, p)| {
            let (dx, dy) = (p[0] - cx, p[1] - cy);
            (dx * dx + dy * dy, a as u32)
        })
        .collect();
    top_k_ranked_anchors(ranked, k)
}

/// O(1)-per-level nearest-anchor lookup on regular FPN grids matching [`nearest_anchors_to_center`].
pub(crate) fn nearest_anchors_grid(gt: &Xyxy, grid: &[GridLevel], k: usize) -> Vec<u32> {
    if k == 0 || grid.is_empty() {
        return Vec::new();
    }
    let (cx, cy) = (0.5 * (gt.x1 + gt.x2), 0.5 * (gt.y1 + gt.y2));
    let rad = k.clamp(2, 8);
    let mut ranked: Vec<(f32, u32)> = Vec::new();
    for lvl in grid {
        let gx =
            ((cx / lvl.stride - lvl.offset_x).round() as isize).clamp(0, lvl.width as isize - 1) as usize;
        let gy =
            ((cy / lvl.stride - lvl.offset_y).round() as isize).clamp(0, lvl.height as isize - 1) as usize;
        let (x0, x1) = (gx.saturating_sub(rad), (gx + rad + 1).min(lvl.width));
        let (y0, y1) = (gy.saturating_sub(rad), (gy + rad + 1).min(lvl.height));
        for y in y0..y1 {
            let py = (y as f32 + lvl.offset_y) * lvl.stride;
            let dy = py - cy;
            let row = lvl.start + y * lvl.width;
            for x in x0..x1 {
                let px = (x as f32 + lvl.offset_x) * lvl.stride;
                let dx = px - cx;
                ranked.push((dx * dx + dy * dy, (row + x) as u32));
            }
        }
    }
    top_k_ranked_anchors(ranked, k)
}

/// Post-conflict STAL guarantee: lifts zero-scored small-target positives and rescues any small GT
/// (`sqrt(w * h) < stal_min_px`) left with fewer than `stal_min_matches(cfg)` anchors via nearest-center
/// NWD fallback (preferring unassigned anchors, or stealing 1 anchor from a multi-anchor owner if starved).
pub(crate) fn apply_stal_fallback(
    resolved: &mut Vec<ResolvedPositive>,
    n_a: usize,
    gt_bboxes: &[Xyxy],
    pd_bbox_at: impl Fn(usize) -> Xyxy,
    mut nearest_for_gt: impl FnMut(usize, usize) -> Vec<u32>,
    cfg: &TalConfig,
) {
    if cfg.stal_min_px <= 0.0 || n_a == 0 || gt_bboxes.is_empty() {
        return;
    }
    let min_k = stal_min_matches(cfg);
    if min_k == 0 {
        return;
    }
    let stal_c = stal_nwd_scale(cfg.stal_min_px);
    let mut gt_counts = vec![0usize; gt_bboxes.len()];
    let mut owner_slot = vec![usize::MAX; n_a];
    for (slot, pos) in resolved.iter_mut().enumerate() {
        gt_counts[pos.gt] += 1;
        owner_slot[pos.anchor as usize] = slot;
        if is_stal_small(&gt_bboxes[pos.gt], cfg.stal_min_px) && pos.score <= 0.0 {
            pos.score = safe_stal_score(&gt_bboxes[pos.gt], &pd_bbox_at(pos.anchor as usize), stal_c);
        }
    }
    let probe_k = (min_k + 6).min(n_a);
    let mut changed = false;
    let fill_from_cands = |g: usize,
                           gt: &Xyxy,
                           cands: &[u32],
                           allow_last_resort: bool,
                           resolved: &mut Vec<ResolvedPositive>,
                           gt_counts: &mut [usize],
                           owner_slot: &mut [usize],
                           changed: &mut bool| {
        // 1. Prefer unassigned nearest anchors.
        for &a in cands {
            if gt_counts[g] >= min_k {
                return;
            }
            let ai = a as usize;
            if owner_slot[ai] == usize::MAX {
                let score = safe_stal_score(gt, &pd_bbox_at(ai), stal_c);
                owner_slot[ai] = resolved.len();
                resolved.push(ResolvedPositive { anchor: a, gt: g, score });
                gt_counts[g] += 1;
                *changed = true;
            }
        }
        // 2. Fill remaining deficit by transferring nearest anchors from donors above their minimum
        //    match count (non-small donors >= 2, small donors > min_k, then if still 0 and
        //    `allow_last_resort` any donor >= 2 so unassigned anchors outside `probe_k` are tried first).
        while gt_counts[g] < min_k {
            let pick_steal = |mode: u8| {
                cands.iter().copied().find(|&a| {
                    let slot = owner_slot[a as usize];
                    if slot == usize::MAX {
                        return false;
                    }
                    let og = resolved[slot].gt;
                    if og == g {
                        return false;
                    }
                    let og_small = is_stal_small(&gt_bboxes[og], cfg.stal_min_px);
                    match mode {
                        0 => !og_small && gt_counts[og] > 1,
                        1 => og_small && gt_counts[og] > min_k,
                        _ => allow_last_resort && gt_counts[g] == 0 && gt_counts[og] > 1,
                    }
                })
            };
            let Some(a) = pick_steal(0).or_else(|| pick_steal(1)).or_else(|| pick_steal(2)) else {
                break;
            };
            let ai = a as usize;
            let slot = owner_slot[ai];
            let og = resolved[slot].gt;
            gt_counts[og] -= 1;
            gt_counts[g] += 1;
            resolved[slot] =
                ResolvedPositive { anchor: a, gt: g, score: safe_stal_score(gt, &pd_bbox_at(ai), stal_c) };
            *changed = true;
        }
    };
    for (g, gt) in gt_bboxes.iter().enumerate() {
        if !is_stal_small(gt, cfg.stal_min_px) || gt_counts[g] >= min_k {
            continue;
        }
        let cands = nearest_for_gt(g, probe_k);
        fill_from_cands(
            g,
            gt,
            &cands,
            probe_k == n_a,
            resolved,
            &mut gt_counts,
            &mut owner_slot,
            &mut changed,
        );
        if gt_counts[g] < min_k && probe_k < n_a {
            let wide_cands = nearest_for_gt(g, n_a);
            fill_from_cands(
                g,
                gt,
                &wide_cands,
                true,
                resolved,
                &mut gt_counts,
                &mut owner_slot,
                &mut changed,
            );
        }
    }
    if changed {
        resolved.sort_unstable_by_key(|p| p.anchor);
    }
}

#[inline]
pub(crate) fn keep_topk(cands: &mut Vec<Pick>, topk: usize) {
    if topk == 0 {
        cands.clear();
    } else if cands.len() > topk {
        cands.select_nth_unstable_by(topk - 1, |x, y| y.m.total_cmp(&x.m).then(x.anchor.cmp(&y.anchor)));
        cands.truncate(topk);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GridLevel {
    pub stride: f32,
    pub height: usize,
    pub width: usize,
    pub start: usize,
    pub offset_x: f32,
    pub offset_y: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LevelRect {
    pub start: usize,
    pub width: usize,
    pub y0: usize,
    pub y1: usize,
    pub x0: usize,
    pub x1: usize,
}

impl LevelRect {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.y0 >= self.y1 || self.x0 >= self.x1
    }
}

/// Validate that `anchors.levels` describes a regular per-level grid; returns `None` for irregular tables.
pub(crate) fn validate_grid(anchors: &Anchors) -> Option<Vec<GridLevel>> {
    let n_a = anchors.len();
    if n_a == 0 || anchors.levels.is_empty() || anchors.strides.len() != n_a {
        return None;
    }
    let mut expected_start = 0usize;
    let mut levels = Vec::with_capacity(anchors.levels.len());
    for lvl in &anchors.levels {
        let count = lvl.height.checked_mul(lvl.width)?;
        if lvl.stride == 0 || lvl.start != expected_start {
            return None;
        }
        expected_start = expected_start.checked_add(count)?;
        if expected_start > n_a {
            return None;
        }
        if count == 0 {
            continue;
        }
        let stride = lvl.stride as f32;
        let [offset_x, offset_y] = anchors.points[lvl.start];
        let ends = [
            offset_x,
            offset_y,
            offset_x * stride,
            offset_y * stride,
            ((lvl.width - 1) as f32 + offset_x) * stride,
            ((lvl.height - 1) as f32 + offset_y) * stride,
        ];
        if !ends.iter().all(|v| v.is_finite()) {
            return None;
        }
        for y in 0..lvl.height {
            let (fy, row) = (y as f32 + offset_y, lvl.start + y * lvl.width);
            for x in 0..lvl.width {
                let a = row + x;
                let p = anchors.points[a];
                if anchors.strides[a] != stride || p[0] != x as f32 + offset_x || p[1] != fy {
                    return None;
                }
            }
        }
        levels.push(GridLevel {
            stride,
            height: lvl.height,
            width: lvl.width,
            start: lvl.start,
            offset_x,
            offset_y,
        });
    }
    (expected_start == n_a && !levels.is_empty()).then_some(levels)
}

/// First index `i in 0..=len` where monotone `pred(i)` holds; O(1) near `guess`, O(log len) fallback.
#[inline]
fn find_boundary(mut guess: usize, lo_min: usize, len: usize, mut pred: impl FnMut(usize) -> bool) -> usize {
    const MAX_LOCAL_STEPS: usize = 4;
    let mut steps = 0usize;
    while guess > lo_min && pred(guess - 1) && steps < MAX_LOCAL_STEPS {
        guess -= 1;
        steps += 1;
    }
    while guess < len && !pred(guess) && steps < MAX_LOCAL_STEPS {
        guess += 1;
        steps += 1;
    }
    if (guess > lo_min && pred(guess - 1)) || (guess < len && !pred(guess)) {
        let (mut lo, mut hi) = (0usize, len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }
    guess
}

#[inline]
fn axis_range(lo_edge: f32, hi_edge: f32, eps: f32, stride: f32, offset: f32, len: usize) -> (usize, usize) {
    if len == 0 {
        return (0, 0);
    }
    let (s64, o64, e64) = (stride as f64, offset as f64, eps as f64);
    let coord = |i: usize| (i as f32 + offset) * stride;
    let g0 = ((lo_edge as f64 + e64) / s64 - o64).floor().clamp(0.0, len as f64) as usize;
    let i0 = find_boundary(g0, 0, len, |i| coord(i) - lo_edge > eps);
    let g1 = ((hi_edge as f64 - e64) / s64 - o64).ceil().clamp(0.0, len as f64) as usize;
    let i1 = find_boundary(g1, i0, len, |i| hi_edge - coord(i) <= eps);
    if i0 >= i1 { (0, 0) } else { (i0, i1) }
}

/// Candidate anchor index rectangle for enlarged box `cb` on one regular FPN level.
#[inline]
pub(crate) fn level_candidate_rect(cb: &Xyxy, eps: f32, lvl: &GridLevel) -> LevelRect {
    let empty = LevelRect { start: lvl.start, width: lvl.width, y0: 0, y1: 0, x0: 0, x1: 0 };
    let (x0, x1) = axis_range(cb.x1, cb.x2, eps, lvl.stride, lvl.offset_x, lvl.width);
    if x0 >= x1 {
        return empty;
    }
    let (y0, y1) = axis_range(cb.y1, cb.y2, eps, lvl.stride, lvl.offset_y, lvl.height);
    if y0 >= y1 { empty } else { LevelRect { start: lvl.start, width: lvl.width, y0, y1, x0, x1 } }
}

/// Resolve multi-gt conflicts (step 4), optional `topk2` filtering, and normalised soft targets (step 5).
pub(crate) fn resolve_flat_picks(
    n_g: usize,
    mut flat: Vec<(u32, u32, f32, f32)>,
    cfg: &TalConfig,
) -> Vec<ResolvedPositive> {
    if flat.is_empty() {
        return Vec::new();
    }
    flat.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let (mut write, mut read) = (0usize, 0usize);
    while read < flat.len() {
        let mut best = flat[read];
        read += 1;
        while read < flat.len() && flat[read].0 == best.0 {
            if flat[read].3 > best.3 {
                best = flat[read];
            }
            read += 1;
        }
        flat[write] = best;
        write += 1;
    }
    flat.truncate(write);

    if let Some(k2) = cfg.topk2 {
        if k2 == 0 {
            return Vec::new();
        }
        let mut mine: Vec<Vec<(f32, u32, usize)>> = vec![Vec::new(); n_g];
        for (idx, &(anchor, g, m, _)) in flat.iter().enumerate() {
            mine[g as usize].push((m, anchor, idx));
        }
        let (mut keep, mut dropped) = (vec![true; flat.len()], false);
        for list in &mut mine {
            if list.len() > k2 {
                list.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                for &(_, _, idx) in &list[k2..] {
                    keep[idx] = false;
                    dropped = true;
                }
            }
        }
        if dropped {
            let mut it = keep.into_iter();
            flat.retain(|_| it.next().unwrap());
        }
    }

    let (mut m_max, mut u_max) = (vec![0.0f32; n_g], vec![0.0f32; n_g]);
    for &(_, g, m, u) in &flat {
        let gi = g as usize;
        m_max[gi] = m_max[gi].max(m);
        u_max[gi] = u_max[gi].max(u);
    }

    flat.into_iter()
        .map(|(anchor, g, m, _)| {
            let gi = g as usize;
            let score = if cfg.eps_free {
                if m_max[gi] > 0.0 { (m / m_max[gi]) * u_max[gi] } else { 0.0 }
            } else {
                m * u_max[gi] / (m_max[gi] + cfg.eps)
            };
            ResolvedPositive { anchor, gt: gi, score }
        })
        .collect()
}

/// Whether a soft-scored pseudo-box (`score`) falls below `pseudo_ignore_below` (`thresh`) and should be
/// treated as an uncertain ignore region rather than a positive target or background negative.
#[inline]
pub fn is_pseudo_ignore(score: f32, thresh: f32) -> bool {
    thresh > 0.0 && score < thresh
}

/// Per-GT supervision weight `score.clamp(0.0, 1.0)^gamma` for soft-weighted pseudo-label training.
///
/// Returns exact `1.0` when `gamma <= 0.0` or `score >= 1.0`, and exact `0.0` when `score <= 0.0` and
/// `gamma > 0.0`.
#[inline]
pub fn pseudo_gt_weight(score: f32, gamma: f32) -> f32 {
    if gamma <= 0.0 {
        return 1.0;
    }
    let s = score.clamp(0.0, 1.0);
    if s >= 1.0 {
        1.0
    } else if s <= 0.0 {
        0.0
    } else if gamma == 1.0 {
        s
    } else if gamma == 2.0 {
        s * s
    } else {
        s.powf(gamma)
    }
}

/// Run the task-aligned assigner for one image (all coordinates in input pixels).
///
/// # Panics
/// On shape mismatches or a gt label `>= num_classes`.
pub fn assign(
    pd_scores: &[f32],
    num_classes: usize,
    pd_bboxes: &[Xyxy],
    anchor_points: &[[f32; 2]],
    gt_bboxes: &[Xyxy],
    gt_labels: &[u32],
    cfg: &TalConfig,
) -> Assignment {
    assign_weighted(pd_scores, num_classes, pd_bboxes, anchor_points, gt_bboxes, gt_labels, None, 0.0, cfg)
}

/// Run the task-aligned assigner for one image with optional per-GT soft weights
/// (`w_g = score_g.clamp(0.0, 1.0)^gamma`; `gamma <= 0.0` or `gt_weights.is_none()` executes the exact
/// unweighted fast path).
///
/// # Panics
/// On shape mismatches, a gt label `>= num_classes`, or a non-finite weight.
#[allow(clippy::too_many_arguments)]
pub fn assign_weighted(
    pd_scores: &[f32],
    num_classes: usize,
    pd_bboxes: &[Xyxy],
    anchor_points: &[[f32; 2]],
    gt_bboxes: &[Xyxy],
    gt_labels: &[u32],
    gt_weights: Option<&[f32]>,
    gamma: f32,
    cfg: &TalConfig,
) -> Assignment {
    let (n_a, n_g) = (pd_bboxes.len(), gt_bboxes.len());
    assert_eq!(pd_scores.len(), n_a * num_classes, "assign: pd_scores must be [A, num_classes]");
    assert_eq!(anchor_points.len(), n_a, "assign: anchor_points must be [A, 2]");
    assert_eq!(gt_labels.len(), n_g, "assign: gt_labels must be [G]");
    if let Some(ws) = gt_weights {
        assert_eq!(ws.len(), n_g, "assign: gt_weights must be [G]");
        assert!(ws.iter().all(|w| w.is_finite()), "assign: gt_weights must be finite");
    }
    for &l in gt_labels {
        assert!((l as usize) < num_classes, "assign: gt label {l} >= num_classes {num_classes}");
    }

    let mut out = Assignment {
        fg_mask: vec![false; n_a],
        target_gt: vec![0; n_a],
        target_labels: vec![num_classes as u32; n_a],
        target_bboxes: vec![Xyxy::default(); n_a],
        target_scores: vec![0.0; n_a],
        num_fg: 0,
    };
    if n_g == 0 || n_a == 0 || cfg.topk == 0 {
        return out;
    }

    let (alpha_op, beta_op) = (PowOp::from_exp(cfg.alpha), PowOp::from_exp(cfg.beta));
    let stal_min_k = if cfg.stal_min_px > 0.0 { stal_min_matches(cfg) } else { 0 };
    let topk_for = |g: usize| -> Vec<Pick> {
        let (cb, class, lam) = (
            candidate_box(&gt_bboxes[g], cfg.min_box_size),
            gt_labels[g] as usize,
            nwd_lambda(&gt_bboxes[g], cfg.nwd_weight),
        );
        let stal_c =
            if is_stal_small(&gt_bboxes[g], cfg.stal_min_px) { stal_nwd_scale(cfg.stal_min_px) } else { 0.0 };
        let mut cands = Vec::new();
        for (a, p) in anchor_points.iter().enumerate() {
            if cb.contains_point(p[0], p[1], cfg.eps) {
                let (m, u) = candidate_metric_stal(
                    &gt_bboxes[g],
                    &pd_bboxes[a],
                    pd_scores[a * num_classes + class],
                    lam,
                    cfg.nwd_weight,
                    stal_c,
                    alpha_op,
                    beta_op,
                );
                cands.push(Pick { anchor: a as u32, m, u });
            }
        }
        if stal_c > 0.0 && cands.len() < stal_min_k {
            for a in nearest_anchors_to_center(&gt_bboxes[g], anchor_points, stal_min_k) {
                if !cands.iter().any(|p| p.anchor == a) {
                    let ai = a as usize;
                    let (m, u) = candidate_metric_stal(
                        &gt_bboxes[g],
                        &pd_bboxes[ai],
                        pd_scores[ai * num_classes + class],
                        lam,
                        cfg.nwd_weight,
                        stal_c,
                        alpha_op,
                        beta_op,
                    );
                    cands.push(Pick { anchor: a, m, u });
                }
            }
        }
        keep_topk(&mut cands, cfg.topk);
        cands
    };
    let selected: Vec<Vec<Pick>> = if n_g * n_a >= PAR_WORK {
        (0..n_g).into_par_iter().map(topk_for).collect()
    } else {
        (0..n_g).map(topk_for).collect()
    };

    let mut flat = Vec::with_capacity(selected.iter().map(Vec::len).sum());
    for (g, picks) in selected.iter().enumerate() {
        flat.extend(picks.iter().map(|&p| (p.anchor, g as u32, p.m, p.u)));
    }
    let mut resolved = resolve_flat_picks(n_g, flat, cfg);
    if cfg.stal_min_px > 0.0 {
        apply_stal_fallback(
            &mut resolved,
            n_a,
            gt_bboxes,
            |a| pd_bboxes[a],
            |g, k| nearest_anchors_to_center(&gt_bboxes[g], anchor_points, k),
            cfg,
        );
    }
    let active_ws = if gamma > 0.0 { gt_weights } else { None };
    for pos in resolved {
        let a = pos.anchor as usize;
        out.fg_mask[a] = true;
        out.target_gt[a] = pos.gt;
        out.target_labels[a] = gt_labels[pos.gt];
        out.target_bboxes[a] = gt_bboxes[pos.gt];
        out.target_scores[a] = match active_ws {
            Some(ws) => pos.score * pseudo_gt_weight(ws[pos.gt], gamma),
            None => pos.score,
        };
        out.num_fg += 1;
    }
    out
}

/// Box → `ltrb` distances from `anchor` clamped to `[0, reg_max - 1 - 0.01]` in stride units (MODEL.md §7.4).
///
/// # Panics
/// If `reg_max < 2`.
#[inline]
pub fn bbox2dist_clamped(anchor: [f32; 2], b: &Xyxy, reg_max: usize) -> [f32; 4] {
    assert!(reg_max >= 2, "bbox2dist_clamped: reg_max must be >= 2, got {reg_max}");
    let hi = reg_max as f32 - 1.0 - 0.01;
    crate::decode::bbox2dist(anchor, b).map(|d| d.clamp(0.0, hi))
}

/// DFL targets `[A, 4]` for an assignment in stride units (zeros for background).
pub fn dfl_targets(assignment: &Assignment, anchors: &Anchors, reg_max: usize) -> Vec<[f32; 4]> {
    assert_eq!(assignment.fg_mask.len(), anchors.len(), "dfl_targets: anchor count mismatch");
    (0..anchors.len())
        .map(|a| {
            if !assignment.fg_mask[a] {
                return [0.0; 4];
            }
            let inv = 1.0 / anchors.strides[a];
            bbox2dist_clamped(anchors.points[a], &assignment.target_bboxes[a].scale(inv, inv), reg_max)
        })
        .collect()
}

/// Split a clamped DFL target `t` into `(left_bin, w_left, w_right)`.
#[inline]
pub fn dfl_bins(t: f32) -> (usize, f32, f32) {
    let left = t.max(0.0).floor();
    let wl = left + 1.0 - t;
    (left as usize, wl, 1.0 - wl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ciou_and_candidate_box_behaviour() {
        let b = Xyxy::new(0.0, 0.0, 0.001, 0.001);
        let want = 1e-6 / (2.0 * 1e-3 * (1e-3 + 1e-7) - 1e-6 + 1e-7);
        assert!((ciou_eps(&b, &b) as f64 - want).abs() < 1e-4);
        let a = assign(&[0.5], 1, &[b], &[[0.0005, 0.0005]], &[b], &[0], &TalConfig::default());
        assert!((a.target_scores[0] as f64 - want).abs() < 1e-4);
        let (p, q) = (Xyxy::new(0.0, 0.0, 20.0, 10.0), Xyxy::new(5.0, 0.0, 25.0, 12.0));
        assert!((ciou_eps(&p, &q) - crate::boxes::iou(&p, &q, crate::boxes::IouKind::Ciou)).abs() < 1e-5);

        for (src, min_sz, dst) in [
            ([5., 5., 11., 11.], 16., [0., 0., 16., 16.]),
            ([0., 0., 40., 6.], 16., [0., -5., 40., 11.]),
            ([2., 1., 4., 41.], 16., [-5., 1., 11., 41.]),
            ([3., 4., 19., 50.], 16., [3., 4., 19., 50.]),
            ([5., 5., 6., 6.], 0., [5., 5., 6., 6.]),
        ] {
            assert_eq!(candidate_box(&Xyxy::from_array(src), min_sz), Xyxy::from_array(dst));
        }
    }

    #[test]
    fn dfl_encoding_and_spec_cases() {
        assert_eq!(bbox2dist_clamped([5.5, 5.5], &Xyxy::new(2., 5., 30., 6.), 16), [3.5, 0.5, 14.99, 0.5]);
        assert_eq!(bbox2dist_clamped([5.5, 5.5], &Xyxy::new(6., 6., 7., 7.), 16)[..2], [0.0, 0.0]);
        assert_eq!(dfl_bins(3.25), (3, 0.75, 0.25));
        for (t, el, ewl, ewr, tol) in [(14.99, 14, 0.01, 0.99, 1e-5), (3.3, 3, 0.7, 0.3, 1e-6)] {
            let (l, wl, wr) = dfl_bins(t);
            assert!(l == el && (wl - ewl).abs() < tol && (wr - ewr).abs() < tol);
        }
        let d = bbox2dist_clamped([0.0, 0.0], &Xyxy::new(-15.2, -1.0, 15.2, 1.0), 16);
        assert_eq!(d, [14.99, 1.0, 14.99, 1.0]);
        let (l, _, wr) = dfl_bins(d[0]);
        assert!(l + 1 == 15 && wr > 0.98 && wr < 1.0);
        assert_eq!(bbox2dist_clamped([0.0, 0.0], &Xyxy::new(-9.0, 0.0, 0.0, 0.0), 8)[0], 6.99);
    }

    #[test]
    #[should_panic(expected = "reg_max must be >= 2")]
    fn dfl_rejects_reg_max_1() {
        bbox2dist_clamped([0.0, 0.0], &Xyxy::new(0.0, 0.0, 1.0, 1.0), 1);
    }
}
