//! The detached part of the loss on the host (§7.1, §7.3): candidate-only DFL decode + sigmoid and grid-indexed
//! task-aligned assignment per image, giving the batch's foreground anchors ([`assign_batch`]).

use folo_core::cpu::fast_exp;
use folo_core::{Result, Tensor};
use rayon::prelude::*;

use super::{BatchAssignment, ImageTargets, LossConfig, check_inputs, check_targets, host_f32};
use crate::assign::{
    GridLevel, Pick, PowOp, ResolvedPositive, TalConfig, apply_stal_fallback, candidate_box,
    candidate_metric_stal, is_pseudo_ignore, is_stal_small, keep_topk, level_candidate_rect,
    nearest_anchors_grid, nearest_anchors_to_center, nwd_lambda, pseudo_gt_weight, resolve_flat_picks,
    stal_min_matches, stal_nwd_scale, validate_grid,
};
use crate::boxes::Xyxy;
use crate::decode::{Anchors, dist2bbox, sigmoid};

/// Vectorisation-friendly finiteness check over a slice (exact IEEE-754 semantics).
#[inline]
pub(crate) fn all_finite(s: &[f32]) -> bool {
    let mut acc = [0.0f32; 8];
    let (chunks, rest) = s.as_chunks::<8>();
    for ch in chunks {
        for (a, &v) in acc.iter_mut().zip(ch) {
            *a += v * 0.0;
        }
    }
    acc.iter().all(|&v| v == 0.0) && rest.iter().all(|v| v.is_finite())
}

pub(crate) fn decode_masked_channel_major(
    reg: &[f32],
    anchors: &Anchors,
    reg_max: usize,
    mask: &[u8],
    base: usize,
    out: &mut [Xyxy],
) {
    let n_a = anchors.len();
    let (mut runs, mut n_cand, mut pos) = (Vec::new(), 0usize, 0usize);
    while pos < mask.len() {
        pos += mask[pos..].iter().take_while(|&&b| b == 0).count();
        let len = mask[pos..].iter().take_while(|&&b| b != 0).count();
        if len > 0 {
            runs.push((pos, pos + len));
            n_cand += len;
            pos += len;
        }
    }
    if n_cand == 0 {
        return;
    }
    let (mut m, mut z, mut e, mut ltrb) =
        (vec![0f32; n_cand], vec![0f32; n_cand], vec![0f32; n_cand], vec![[0f32; 4]; n_cand]);
    for side in 0..4 {
        let side_base = side * reg_max * n_a;
        m.fill(f32::NEG_INFINITY);
        for bin in 0..reg_max {
            let row = &reg[side_base + bin * n_a..side_base + (bin + 1) * n_a];
            let mut off = 0;
            for &(lo, hi) in &runs {
                let k = hi - lo;
                m[off..off + k]
                    .iter_mut()
                    .zip(&row[base + lo..base + hi])
                    .for_each(|(mv, &x)| *mv = mv.max(x));
                off += k;
            }
        }
        z.fill(0.0);
        e.fill(0.0);
        for bin in 0..reg_max {
            let (fi, row, mut off) =
                (bin as f32, &reg[side_base + bin * n_a..side_base + (bin + 1) * n_a], 0);
            for &(lo, hi) in &runs {
                let k = hi - lo;
                for (((zv, ev), &mv), &x) in z[off..off + k]
                    .iter_mut()
                    .zip(&mut e[off..off + k])
                    .zip(&m[off..off + k])
                    .zip(&row[base + lo..base + hi])
                {
                    let p = fast_exp(x - mv);
                    *zv += p;
                    *ev += p * fi;
                }
                off += k;
            }
        }
        ltrb.iter_mut().zip(&z).zip(&e).for_each(|((d, &zv), &ev)| d[side] = ev / zv);
    }
    let mut off = 0;
    for &(lo, hi) in &runs {
        for (i, slot) in out[lo..hi].iter_mut().enumerate() {
            let a = base + lo + i;
            let s = anchors.strides[a];
            *slot = dist2bbox(ltrb[off], anchors.points[a]).scale(s, s);
            off += 1;
        }
    }
}

pub(crate) fn decode_single_anchor(reg: &[f32], anchors: &Anchors, reg_max: usize, a: usize) -> Xyxy {
    let n_a = anchors.len();
    let d = std::array::from_fn(|side| {
        let base = side * reg_max * n_a + a;
        let m = (0..reg_max).map(|i| reg[base + i * n_a]).fold(f32::NEG_INFINITY, f32::max);
        let (z, e) = (0..reg_max).fold((0.0f32, 0.0f32), |(z, e), i| {
            let p = fast_exp(reg[base + i * n_a] - m);
            (z + p, e + p * i as f32)
        });
        e / z
    });
    let s = anchors.strides[a];
    dist2bbox(d, anchors.points[a]).scale(s, s)
}

#[derive(Default)]
struct ImageFg {
    anchor: Vec<u32>,
    label: Vec<u32>,
    score: Vec<f32>,
    target: Vec<Xyxy>,
    ignore_cls: Vec<usize>,
}

/// Optional per-GT assignment counters and candidate lists collected for diagnostics.
#[derive(Default)]
pub(crate) struct ImageTalDiag {
    pub cand_counts: Vec<usize>,
    pub topk_counts: Vec<usize>,
    pub pre_stal_counts: Vec<usize>,
    pub per_gt_cands: Vec<Vec<u32>>,
    pub stal_nearest: Vec<Vec<u32>>,
}

/// Result of running host TAL assignment on one finite image.
pub(crate) struct ImageTalOutcome {
    pub resolved: Vec<ResolvedPositive>,
    pub pd_px: Vec<Xyxy>,
    pub mask: Vec<u8>,
    pub min_a: usize,
    pub max_a: usize,
    pub ok_grid: bool,
}

impl ImageTalOutcome {
    /// Return the predicted box for the requested anchor and regression bins.
    pub(crate) fn pd_box(&self, reg: &[f32], anchors: &Anchors, reg_max: usize, a: usize) -> Xyxy {
        if a >= self.min_a && a < self.max_a && self.mask[a] != 0 && !self.pd_px.is_empty() {
            self.pd_px[a - self.min_a]
        } else {
            decode_single_anchor(reg, anchors, reg_max, a)
        }
    }
}

/// Shared candidate-decode, per-GT scoring, top-k selection, conflict resolution, and STAL fallback.
#[allow(clippy::too_many_arguments)]
fn score_and_resolve(
    reg: &[f32],
    logits: &[f32],
    anchors: &Anchors,
    reg_max: usize,
    boxes: &[Xyxy],
    labels: &[u32],
    tal: &TalConfig,
    mask: Vec<u8>,
    min_a: usize,
    max_a: usize,
    ok_grid: bool,
    stal_nearest: Vec<Vec<u32>>,
    pts_px: Option<&[[f32; 2]]>,
    mut diag: Option<&mut ImageTalDiag>,
    mut for_gt_cands: impl FnMut(usize, &mut dyn FnMut(usize)),
) -> ImageTalOutcome {
    let (n_a, n_g) = (anchors.len(), boxes.len());
    if let Some(d) = diag.as_deref_mut() {
        d.cand_counts.resize(n_g, 0);
        d.topk_counts.resize(n_g, 0);
        d.pre_stal_counts.resize(n_g, 0);
    }
    if min_a >= max_a || n_a == 0 || tal.topk == 0 {
        if let Some(d) = diag {
            d.stal_nearest = stal_nearest;
        }
        return ImageTalOutcome { resolved: Vec::new(), pd_px: Vec::new(), mask, min_a, max_a, ok_grid };
    }
    let mut pd_px = vec![Xyxy::default(); max_a - min_a];
    decode_masked_channel_major(reg, anchors, reg_max, &mask[min_a..max_a], min_a, &mut pd_px);

    let (alpha_op, beta_op) = (PowOp::from_exp(tal.alpha), PowOp::from_exp(tal.beta));
    let stal_min_k = if tal.stal_min_px > 0.0 { stal_min_matches(tal) } else { 0 };
    let (mut cands, mut flat) = (Vec::new(), Vec::with_capacity(n_g.saturating_mul(tal.topk.min(n_a))));
    for g in 0..n_g {
        let (gt_box, c) = (&boxes[g], labels[g] as usize);
        let (cls_row, lam) = (&logits[c * n_a..(c + 1) * n_a], nwd_lambda(gt_box, tal.nwd_weight));
        let stal_c =
            if is_stal_small(gt_box, tal.stal_min_px) { stal_nwd_scale(tal.stal_min_px) } else { 0.0 };
        cands.clear();
        let make_pick = |a: usize| {
            let (m, u) = candidate_metric_stal(
                gt_box,
                &pd_px[a - min_a],
                sigmoid(cls_row[a]),
                lam,
                tal.nwd_weight,
                stal_c,
                alpha_op,
                beta_op,
            );
            Pick { anchor: a as u32, m, u }
        };
        for_gt_cands(g, &mut |a| cands.push(make_pick(a)));
        if stal_c > 0.0 && cands.len() < stal_min_k {
            for &a in stal_nearest[g].iter().take(stal_min_k) {
                if !cands.iter().any(|p| p.anchor == a) {
                    cands.push(make_pick(a as usize));
                }
            }
        }
        if let Some(d) = diag.as_deref_mut() {
            d.cand_counts[g] = cands.len();
        }
        keep_topk(&mut cands, tal.topk);
        if let Some(d) = diag.as_deref_mut() {
            d.topk_counts[g] = cands.len();
        }
        flat.extend(cands.iter().map(|p| (p.anchor, g as u32, p.m, p.u)));
    }
    let mut resolved = resolve_flat_picks(n_g, flat, tal);
    if let Some(d) = diag.as_deref_mut() {
        for p in &resolved {
            d.pre_stal_counts[p.gt] += 1;
        }
    }
    if tal.stal_min_px > 0.0 {
        let mut pts_px_cache: Option<Vec<[f32; 2]>> = None;
        apply_stal_fallback(
            &mut resolved,
            n_a,
            boxes,
            |a| {
                if a >= min_a && a < max_a && mask[a] != 0 {
                    pd_px[a - min_a]
                } else {
                    decode_single_anchor(reg, anchors, reg_max, a)
                }
            },
            |g, k| {
                if k <= stal_nearest[g].len() {
                    stal_nearest[g][..k].to_vec()
                } else {
                    let pts =
                        pts_px.unwrap_or_else(|| pts_px_cache.get_or_insert_with(|| anchors.points_px()));
                    nearest_anchors_to_center(&boxes[g], pts, k)
                }
            },
            tal,
        );
    }
    if let Some(d) = diag {
        d.stal_nearest = stal_nearest;
    }
    ImageTalOutcome { resolved, pd_px, mask, min_a, max_a, ok_grid }
}

fn mark_stal_nearest(
    boxes: &[Xyxy],
    n_a: usize,
    tal: &TalConfig,
    mask: &mut [u8],
    min_a: &mut usize,
    max_a: &mut usize,
    find_nearest: impl Fn(&Xyxy, usize) -> Vec<u32>,
) -> Vec<Vec<u32>> {
    if tal.stal_min_px <= 0.0 {
        return Vec::new();
    }
    let probe_k = (stal_min_matches(tal) + 6).min(n_a);
    let mut out = Vec::with_capacity(boxes.len());
    for b in boxes {
        if is_stal_small(b, tal.stal_min_px) {
            let near = find_nearest(b, probe_k);
            for &a in &near {
                let ai = a as usize;
                mask[ai] = 1;
                *min_a = (*min_a).min(ai);
                *max_a = (*max_a).max(ai + 1);
            }
            out.push(near);
        } else {
            out.push(Vec::new());
        }
    }
    out
}

/// Run host TAL assignment for one image (grid-indexed when regular & finite, general otherwise).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_image_tal(
    reg: &[f32],
    logits: &[f32],
    anchors: &Anchors,
    grid: Option<&[GridLevel]>,
    pts_px: Option<&[[f32; 2]]>,
    tal_fin: bool,
    reg_max: usize,
    boxes: &[Xyxy],
    labels: &[u32],
    tal: &TalConfig,
    mut diag: Option<&mut ImageTalDiag>,
) -> ImageTalOutcome {
    let (n_a, n_g) = (anchors.len(), boxes.len());
    let ok_grid = tal_fin
        && boxes.iter().all(|bx| box_is_finite(bx) && box_is_finite(&candidate_box(bx, tal.min_box_size)));
    let (mut mask, mut min_a, mut max_a) = (vec![0u8; n_a], n_a, 0usize);
    if let Some(lvls) = grid.filter(|_| ok_grid) {
        let n_l = lvls.len();
        let mut rects = Vec::with_capacity(n_g * n_l);
        if let Some(d) = diag.as_deref_mut() {
            d.per_gt_cands = Vec::with_capacity(n_g);
        }
        for b in boxes {
            let cb = candidate_box(b, tal.min_box_size);
            let mut list = diag.is_some().then(Vec::new);
            for lvl in lvls {
                let r = level_candidate_rect(&cb, tal.eps, lvl);
                if !r.is_empty() {
                    min_a = min_a.min(r.start + r.y0 * r.width + r.x0);
                    max_a = max_a.max(r.start + (r.y1 - 1) * r.width + r.x1);
                    for y in r.y0..r.y1 {
                        let row = r.start + y * r.width;
                        mask[row + r.x0..row + r.x1].fill(1);
                        if let Some(l) = list.as_mut() {
                            l.extend((r.x0..r.x1).map(|x| (row + x) as u32));
                        }
                    }
                }
                rects.push(r);
            }
            if let (Some(d), Some(l)) = (diag.as_deref_mut(), list) {
                d.per_gt_cands.push(l);
            }
        }
        let stal_nearest = mark_stal_nearest(boxes, n_a, tal, &mut mask, &mut min_a, &mut max_a, |b, k| {
            nearest_anchors_grid(b, lvls, k)
        });
        score_and_resolve(
            reg,
            logits,
            anchors,
            reg_max,
            boxes,
            labels,
            tal,
            mask,
            min_a,
            max_a,
            true,
            stal_nearest,
            pts_px,
            diag,
            |g, push| {
                for r in rects[g * n_l..(g + 1) * n_l].iter().filter(|r| !r.is_empty()) {
                    for y in r.y0..r.y1 {
                        let row = r.start + y * r.width;
                        (r.x0..r.x1).for_each(|x| push(row + x));
                    }
                }
            },
        )
    } else {
        let owned_pts;
        let pts = match pts_px {
            Some(p) => p,
            None => {
                owned_pts = anchors.points_px();
                &owned_pts
            }
        };
        let mut per_gt = Vec::with_capacity(n_g);
        for b in boxes {
            let cb = candidate_box(b, tal.min_box_size);
            let mut list = Vec::new();
            for (a, p) in pts.iter().enumerate() {
                if cb.contains_point(p[0], p[1], tal.eps) {
                    (mask[a], min_a, max_a) = (1, min_a.min(a), max_a.max(a + 1));
                    list.push(a as u32);
                }
            }
            per_gt.push(list);
        }
        let stal_nearest = mark_stal_nearest(boxes, n_a, tal, &mut mask, &mut min_a, &mut max_a, |b, k| {
            nearest_anchors_to_center(b, pts, k)
        });
        let outcome = score_and_resolve(
            reg,
            logits,
            anchors,
            reg_max,
            boxes,
            labels,
            tal,
            mask,
            min_a,
            max_a,
            false,
            stal_nearest,
            Some(pts),
            diag.as_deref_mut(),
            |g, push| {
                per_gt[g].iter().for_each(|&a| push(a as usize));
            },
        );
        if let Some(d) = diag {
            d.per_gt_cands = per_gt;
        }
        outcome
    }
}

#[inline]
pub(crate) fn box_is_finite(b: &Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

/// The detached part of the loss (§7.1, §7.3): decode candidate predictions on the host and run the task-aligned
/// assigner on every image. Errors on mismatched shapes, `targets.len() != B`, or a gt label `>= nc`.
pub fn assign_batch(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    targets: &[ImageTargets],
    cfg: &LossConfig,
) -> Result<BatchAssignment> {
    let (b, nc, n_a) = check_inputs(box_raw, cls_raw, anchors, cfg)?;
    check_targets(targets, b, nc)?;
    let (r, grid, tal_fin, box_len, cls_len) = (
        cfg.reg_max,
        validate_grid(anchors),
        cfg.tal.eps.is_finite() && cfg.tal.min_box_size.is_finite(),
        4 * cfg.reg_max * n_a,
        nc * n_a,
    );
    let has_ignore_cfg = cfg.pseudo_ignore_below > 0.0 && targets.iter().any(|t| t.weights.is_some());
    let pts_px_shared = has_ignore_cfg.then(|| anchors.points_px());
    let per_image: Vec<(bool, ImageFg)> = host_f32(box_raw, |boxes| {
        host_f32(cls_raw, |cls| {
            (0..b)
                .into_par_iter()
                .map(|i| {
                    let (reg, logits, gt) = (
                        &boxes[i * box_len..(i + 1) * box_len],
                        &cls[i * cls_len..(i + 1) * cls_len],
                        &targets[i],
                    );
                    let finite = all_finite(reg) && all_finite(logits);
                    if !finite || gt.is_empty() || n_a == 0 || cfg.tal.topk == 0 {
                        return (finite, ImageFg::default());
                    }
                    let split_ignore = has_ignore_cfg
                        && gt.weights.as_deref().is_some_and(|ws| {
                            ws.iter().any(|&w| is_pseudo_ignore(w, cfg.pseudo_ignore_below))
                        });
                    let (act_boxes_owned, act_labels_owned, act_ws_owned, ign_boxes, ign_labels);
                    let (act_boxes, act_labels, act_ws): (&[Xyxy], &[u32], Option<&[f32]>) = if split_ignore {
                        let ws = gt.weights.as_deref().expect("checked");
                        let (mut ab, mut al, mut aw, mut ib, mut il) =
                            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                        for ((&bx, &lbl), &w) in gt.boxes.iter().zip(&gt.labels).zip(ws) {
                            if is_pseudo_ignore(w, cfg.pseudo_ignore_below) {
                                ib.push(bx);
                                il.push(lbl);
                            } else {
                                ab.push(bx);
                                al.push(lbl);
                                aw.push(w);
                            }
                        }
                        (act_boxes_owned, act_labels_owned, act_ws_owned, ign_boxes, ign_labels) =
                            (ab, al, aw, ib, il);
                        (
                            act_boxes_owned.as_slice(),
                            act_labels_owned.as_slice(),
                            (cfg.pseudo_weight_gamma > 0.0).then_some(act_ws_owned.as_slice()),
                        )
                    } else {
                        ign_boxes = Vec::new();
                        ign_labels = Vec::new();
                        (
                            gt.boxes.as_slice(),
                            gt.labels.as_slice(),
                            if cfg.pseudo_weight_gamma > 0.0 { gt.weights.as_deref() } else { None },
                        )
                    };
                    let mut fg = ImageFg::default();
                    if !act_boxes.is_empty() {
                        let outcome = run_image_tal(
                            reg,
                            logits,
                            anchors,
                            grid.as_deref(),
                            pts_px_shared.as_deref(),
                            tal_fin,
                            r,
                            act_boxes,
                            act_labels,
                            &cfg.tal,
                            None,
                        );
                        let n = outcome.resolved.len();
                        fg.anchor.reserve(n);
                        fg.label.reserve(n);
                        fg.score.reserve(n);
                        fg.target.reserve(n);
                        for p in outcome.resolved {
                            fg.anchor.push(p.anchor);
                            fg.label.push(act_labels[p.gt]);
                            fg.score.push(match act_ws {
                                Some(ws) => p.score * pseudo_gt_weight(ws[p.gt], cfg.pseudo_weight_gamma),
                                None => p.score,
                            });
                            fg.target.push(act_boxes[p.gt]);
                        }
                    }
                    if !ign_boxes.is_empty() {
                        let pts = pts_px_shared.as_deref().expect("pts_px_shared");
                        let mut ign = vec![0u32; n_a];
                        for (bx, &lbl) in ign_boxes.iter().zip(&ign_labels) {
                            let cb = candidate_box(bx, cfg.tal.min_box_size);
                            let code = lbl + 1;
                            for (a, &[px, py]) in pts.iter().enumerate() {
                                if cb.contains_point(px, py, cfg.tal.eps) {
                                    let cur = ign[a];
                                    if cur == 0 {
                                        ign[a] = code;
                                    } else if cur != code {
                                        ign[a] = u32::MAX;
                                    }
                                }
                            }
                        }
                        for &a in &fg.anchor {
                            ign[a as usize] = 0;
                        }
                        let img_base = i * nc;
                        for (a, &code) in ign.iter().enumerate() {
                            if code == u32::MAX {
                                for c in 0..nc {
                                    fg.ignore_cls.push((img_base + c) * n_a + a);
                                }
                            } else if code > 0 {
                                fg.ignore_cls.push((img_base + (code - 1) as usize) * n_a + a);
                            }
                        }
                        fg.ignore_cls.sort_unstable();
                    }
                    (true, fg)
                })
                .collect()
        })
    })??;

    let mut out = BatchAssignment {
        batch: b,
        num_anchors: n_a,
        num_classes: nc,
        inputs_finite: per_image.iter().all(|(f, _)| *f),
        ..Default::default()
    };
    if out.inputs_finite {
        for (i, (_, fg)) in per_image.into_iter().enumerate() {
            out.image.extend(std::iter::repeat_n(i as u32, fg.anchor.len()));
            out.anchor.extend(fg.anchor);
            out.label.extend(fg.label);
            out.score.extend(fg.score);
            out.target.extend(fg.target);
            out.ignore_cls.extend(fg.ignore_cls);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assign::{assign, iou_plain, nwd_box};
    use crate::boxes::ciou_eps;
    use crate::decode::{AnchorLevel, make_anchors};
    use folo_core::rng::Rng;

    fn ref_decode_channel_major(reg: &[f32], anchors: &Anchors, r: usize) -> Vec<Xyxy> {
        let n_a = anchors.len();
        (0..n_a)
            .map(|a| {
                let d = std::array::from_fn(|side| {
                    let base = side * r * n_a + a;
                    let m = (0..r).map(|i| reg[base + i * n_a]).fold(f32::NEG_INFINITY, f32::max);
                    let (z, e) = (0..r).fold((0.0f32, 0.0f32), |(z, e), i| {
                        let p = fast_exp(reg[base + i * n_a] - m);
                        (z + p, e + p * i as f32)
                    });
                    e / z
                });
                dist2bbox(d, anchors.points[a]).scale(anchors.strides[a], anchors.strides[a])
            })
            .collect()
    }

    /// Independent brute-force TAL oracle using `powf` and an `O(A)` owner array (does not share `PowOp`,
    /// `candidate_metric`, `keep_topk`, `level_candidate_rect`, or `resolve_flat_picks`).
    fn ref_assign_dense(
        pd_scores: &[f32],
        num_classes: usize,
        pd_bboxes: &[Xyxy],
        anchor_points: &[[f32; 2]],
        gt_bboxes: &[Xyxy],
        gt_labels: &[u32],
        cfg: &TalConfig,
    ) -> (Vec<bool>, Vec<usize>, Vec<f32>) {
        let (n_a, n_g) = (pd_bboxes.len(), gt_bboxes.len());
        if n_g == 0 || n_a == 0 || cfg.topk == 0 {
            return (vec![false; n_a], vec![0; n_a], vec![0.0; n_a]);
        }
        let mut selected: Vec<Vec<(u32, f32, f32)>> = Vec::with_capacity(n_g);
        for g in 0..n_g {
            let cb = candidate_box(&gt_bboxes[g], cfg.min_box_size);
            let class = gt_labels[g] as usize;
            let lam = nwd_lambda(&gt_bboxes[g], cfg.nwd_weight);
            let mut cands: Vec<(u32, f32, f32)> = Vec::new();
            for (a, p) in anchor_points.iter().enumerate() {
                if cb.contains_point(p[0], p[1], cfg.eps) {
                    let u = if cfg.nwd_weight > 0.0 {
                        (1.0 - lam) * iou_plain(&gt_bboxes[g], &pd_bboxes[a])
                            + lam * nwd_box(&gt_bboxes[g], &pd_bboxes[a], 12.8)
                    } else {
                        ciou_eps(&gt_bboxes[g], &pd_bboxes[a]).max(0.0)
                    };
                    let m = pd_scores[a * num_classes + class].powf(cfg.alpha) * u.powf(cfg.beta);
                    cands.push((a as u32, m, u));
                }
            }
            if cands.len() > cfg.topk {
                cands.select_nth_unstable_by(cfg.topk - 1, |x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
                cands.truncate(cfg.topk);
            }
            selected.push(cands);
        }
        let mut owner: Vec<Option<(u32, f32, f32)>> = vec![None; n_a];
        for (g, picks) in selected.iter().enumerate() {
            for &(a, m, u) in picks {
                let slot = &mut owner[a as usize];
                if slot.is_none_or(|(_, _, qu)| u > qu) {
                    *slot = Some((g as u32, m, u));
                }
            }
        }
        if let Some(k2) = cfg.topk2 {
            let mut mine: Vec<Vec<(f32, u32)>> = vec![Vec::new(); n_g];
            for (a, o) in owner.iter().enumerate() {
                if let Some((g, m, _)) = o {
                    mine[*g as usize].push((*m, a as u32));
                }
            }
            for list in &mut mine {
                if list.len() > k2 {
                    list.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                    for &(_, a) in &list[k2..] {
                        owner[a as usize] = None;
                    }
                }
            }
        }
        let (mut m_max, mut u_max) = (vec![0.0f32; n_g], vec![0.0f32; n_g]);
        for &(g, m, u) in owner.iter().flatten() {
            m_max[g as usize] = m_max[g as usize].max(m);
            u_max[g as usize] = u_max[g as usize].max(u);
        }
        let (mut fg, mut t_gt, mut t_sc) = (vec![false; n_a], vec![0usize; n_a], vec![0.0f32; n_a]);
        for (a, o) in owner.iter().enumerate() {
            let Some((g, m, _)) = *o else { continue };
            let g = g as usize;
            fg[a] = true;
            t_gt[a] = g;
            t_sc[a] = if cfg.eps_free {
                if m_max[g] > 0.0 { (m / m_max[g]) * u_max[g] } else { 0.0 }
            } else {
                m * u_max[g] / (m_max[g] + cfg.eps)
            };
        }
        (fg, t_gt, t_sc)
    }

    fn assert_bit_exact(
        bx: &Tensor,
        cx: &Tensor,
        anc: &Anchors,
        targets: &[ImageTargets],
        cfg: &LossConfig,
        label: &str,
    ) {
        let got = assign_batch(bx, cx, anc, targets, cfg).unwrap();
        let (b, nc, n_a) = check_inputs(bx, cx, anc, cfg).unwrap();
        let (pts, boxes, cls) = (anc.points_px(), bx.to_vec::<f32>().unwrap(), cx.to_vec::<f32>().unwrap());
        let (bl, cl) = (4 * cfg.reg_max * n_a, nc * n_a);
        let mut want = BatchAssignment {
            batch: b,
            num_anchors: n_a,
            num_classes: nc,
            inputs_finite: boxes.iter().chain(&cls).all(|v| v.is_finite()),
            ..Default::default()
        };
        if want.inputs_finite {
            for (i, gt) in targets.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
                let pd = ref_decode_channel_major(&boxes[i * bl..(i + 1) * bl], anc, cfg.reg_max);
                let logits = &cls[i * cl..(i + 1) * cl];
                let scores: Vec<f32> =
                    (0..n_a * nc).map(|k| sigmoid(logits[(k % nc) * n_a + k / nc])).collect();
                let (fg, t_gt, t_sc) =
                    ref_assign_dense(&scores, nc, &pd, &pts, &gt.boxes, &gt.labels, &cfg.tal);
                for a in (0..n_a).filter(|&a| fg[a]) {
                    want.image.push(i as u32);
                    want.anchor.push(a as u32);
                    want.label.push(gt.labels[t_gt[a]]);
                    want.score.push(t_sc[a]);
                    want.target.push(gt.boxes[t_gt[a]]);
                }
            }
        }
        assert_eq!(
            (got.inputs_finite, &got.image, &got.anchor, &got.label, &got.target, got.score.len()),
            (want.inputs_finite, &want.image, &want.anchor, &want.label, &want.target, want.score.len()),
            "{label}"
        );
        got.score.iter().zip(&want.score).for_each(|(g, w)| assert_eq!(g.to_bits(), w.to_bits(), "{label}"));
    }

    #[test]
    fn bit_exact_parity_across_tal_modes_and_edge_cases() {
        let anchors = make_anchors(128, 160, &[8, 16, 32], 0.5);
        let (b, nc, r, a) = (5usize, 6usize, 16usize, anchors.len());
        let mut rng = Rng::seed(0xC0DE_1055);
        let (box_raw, cls_raw) = (
            Tensor::rand_uniform([b, 4 * r, a], -2.0, 4.0, &mut rng),
            Tensor::rand_uniform([b, nc, a], -6.0, 3.0, &mut rng),
        );
        let img = |pairs: &[([f32; 4], u32)]| ImageTargets {
            boxes: pairs.iter().map(|&(b, _)| Xyxy::new(b[0], b[1], b[2], b[3])).collect(),
            labels: pairs.iter().map(|&(_, l)| l).collect(),
            weights: None,
        };
        let targets = vec![
            ImageTargets::default(),
            img(&[
                ([-30., -20., 12., 10.], 0),
                ([148., 118., 200., 180.], 5),
                ([-80., -80., -20., -20.], 1),
                ([4., 4., 20., 20.], 2),
                ([3.9999998, 4., 20., 20.], 3),
            ]),
            img(&[([28.5, 28.5, 34.5, 34.5], 4), ([60., 60., 61., 61.], 4), ([0., 0., 160., 128.], 1)]),
            img(&[([20., 20., 80., 80.], 2), ([32., 24., 92., 84.], 2), ([20., 20., 80., 80.], 3)]),
            img(&[([10., 10., 50., 15.], 0), ([100., 4., 104., 110.], 5)]),
        ];
        let wt = |tal| LossConfig { tal, ..LossConfig::default() };
        for (name, cfg) in [
            ("default", LossConfig::default()),
            ("o2o", LossConfig::o2o()),
            ("nwd_weight", wt(TalConfig { nwd_weight: 0.5, ..TalConfig::default() })),
            ("eps_free", wt(TalConfig { eps_free: true, ..TalConfig::default() })),
            ("nwd_eps_free_o2o", wt(TalConfig { nwd_weight: 0.75, eps_free: true, ..TalConfig::o2o() })),
            ("no_min_box_size", wt(TalConfig { min_box_size: 0.0, ..TalConfig::default() })),
            ("custom_exp_int", wt(TalConfig { alpha: 1.0, beta: 4.0, ..TalConfig::default() })),
            ("custom_exp_gen", wt(TalConfig { alpha: 0.35, beta: 5.5, ..TalConfig::default() })),
            ("zero_exp", wt(TalConfig { alpha: 0.0, beta: 0.0, ..TalConfig::default() })),
            ("topk_zero", wt(TalConfig { topk: 0, ..TalConfig::default() })),
            ("topk2_zero", wt(TalConfig { topk2: Some(0), ..TalConfig::default() })),
        ] {
            assert_bit_exact(&box_raw, &cls_raw, &anchors, &targets, &cfg, name);
        }

        let (cfg, a0_anc) = (LossConfig::default(), make_anchors(96, 96, &[8, 16], 0.0));
        let a0 = a0_anc.len();
        let (b0, c0) = (
            Tensor::rand_uniform([1, 4 * r, a0], -1.0, 2.0, &mut rng),
            Tensor::rand_uniform([1, nc, a0], -4.0, 2.0, &mut rng),
        );
        let t0 = vec![img(&[([0., 0., 48., 48.], 1), ([40., 40., 96., 96.], 3)])];
        assert_bit_exact(&b0, &c0, &a0_anc, &t0, &cfg, "offset_0");
        let mut irreg = a0_anc.clone();
        irreg.levels.clear();
        assert_bit_exact(&b0, &c0, &irreg, &t0, &cfg, "irregular_fallback");

        let mut cls_mix = c0.to_vec::<f32>().unwrap();
        let mut cls_bad = cls_mix.clone();
        cls_bad[a0 - 1] = f32::NAN;
        cls_mix.extend(cls_bad);
        assert_bit_exact(
            &Tensor::cat(&[&b0, &b0], 0).unwrap(),
            &Tensor::from_vec(cls_mix, [2, nc, a0]).unwrap(),
            &a0_anc,
            &[t0[0].clone(), t0[0].clone()],
            &cfg,
            "mixed_finite_non_finite",
        );

        for (label, off, w, stride) in
            [("f32_max", f32::MAX, 1usize, 8u32), ("large_off", (1u64 << 40) as f32, 256, 1)]
        {
            let anc = Anchors {
                points: (0..w).map(|x| [x as f32 + off, 0.5]).collect(),
                strides: vec![stride as f32; w],
                levels: vec![AnchorLevel { stride, height: 1, width: w, start: 0 }],
                dfl_margin: 0,
            };
            assert_bit_exact(
                &Tensor::zeros([1, 4 * r, w]),
                &Tensor::zeros([1, 1, w]),
                &anc,
                &[img(&[([off, 0., off, 16.], 0)])],
                &cfg,
                label,
            );
        }

        let (gt, preds, scores, pts, o2o) = (
            Xyxy::new(0., 0., 100., 100.),
            [Xyxy::new(12., 12., 88., 88.), Xyxy::new(12.5, 12.5, 87.5, 87.5)],
            [f32::from_bits(0x3eba_49a0), 0.5],
            [[50.0, 50.0]; 2],
            TalConfig::o2o(),
        );
        let got = assign(&scores, 1, &preds, &pts, &[gt], &[0], &o2o);
        let u = preds.map(|p| ciou_eps(&gt, &p).max(0.0));
        let m = [
            scores[0].powf(o2o.alpha) * u[0].powf(o2o.beta),
            scores[1].powf(o2o.alpha) * u[1].powf(o2o.beta),
        ];
        let win = usize::from(m[1] > m[0]);
        let mut w_fg = [false; 2];
        let mut w_sc = [0.0f32; 2];
        w_fg[win] = true;
        w_sc[win] = m[win] * u[win] / (m[win] + o2o.eps);
        assert_eq!((got.fg_mask.as_slice(), got.target_gt.as_slice()), (w_fg.as_slice(), &[0, 0][..]));
        got.target_scores.iter().zip(&w_sc).for_each(|(g, w)| assert_eq!(g.to_bits(), w.to_bits()));
    }

    #[test]
    fn all_finite_handles_extremes_and_non_finite_lanes() {
        let base = [
            0.0f32,
            -0.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            1.0,
            -1.0,
            42.5,
            1e-30,
        ];
        assert!(all_finite(&[]) && all_finite(&base));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for pos in 0..base.len() {
                let mut v = base;
                v[pos] = bad;
                assert!(!all_finite(&v), "missed {bad} at lane {pos}");
            }
        }
    }
}
