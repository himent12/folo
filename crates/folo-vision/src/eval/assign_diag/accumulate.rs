//! Batch accumulation of assignment, IoU-target, geometry-ceiling, and pre-NMS diagnostics.

use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use super::{AssignDiagAccumulator, dfl_ceiling_iou};
use crate::assign::{
    Pick, PowOp, apply_stal_fallback, candidate_box, candidate_metric_stal, iou_plain, is_stal_small,
    keep_topk, level_candidate_rect, nearest_anchors_grid, nearest_anchors_to_center, nwd_box, nwd_lambda,
    resolve_flat_picks, stal_min_matches, stal_nwd_scale, validate_grid,
};
use crate::boxes::Xyxy;
use crate::decode::{Anchors, sigmoid};
use crate::eval::tiny::size_bucket_index;
use crate::loss::ImageTargets;
use crate::loss::assignment::{all_finite, box_is_finite, decode_masked_channel_major, decode_single_anchor};
use crate::model::v2::HeadOutputV2;
use crate::model::v2::iou::fuse_one_cls_iou;

impl AssignDiagAccumulator {
    /// Accumulate diagnostics from a [`HeadOutputV2`]'s primary `(box_raw, cls_raw, iou_raw)` tensors.
    pub fn add_batch_head(&mut self, head: &HeadOutputV2, targets: &[ImageTargets]) -> Result<()> {
        if head.num_classes != self.num_classes {
            return Err(Error::InvalidArgument {
                op: "assign_diag",
                msg: format!(
                    "head num_classes {} != accumulator num_classes {}",
                    head.num_classes, self.num_classes
                ),
            });
        }
        if head.reg_max != self.cfg.reg_max {
            return Err(Error::InvalidArgument {
                op: "assign_diag",
                msg: format!("head reg_max {} != config reg_max {}", head.reg_max, self.cfg.reg_max),
            });
        }
        self.add_batch(&head.box_raw, &head.cls_raw, head.iou_raw.as_ref(), &head.anchors, targets)
    }

    /// Accumulate diagnostics from raw head tensors (`box_raw [B, 4*reg_max, A]`, `cls_raw [B, nc, A]`,
    /// optional `iou_raw [B, 1, A]`), `anchors`, and image-space ground-truth `targets` (`len == B`).
    ///
    /// When `anchors.dfl_margin > 0`, `targets` must be in **unexpanded** image coordinates; TAL and
    /// `pos_plain_iou` automatically mirror the trainer's `dfl_margin` expansion while `dfl_ceiling_iou`
    /// and size buckets are reported in true image coordinates.
    pub fn add_batch(
        &mut self,
        box_raw: &Tensor,
        cls_raw: &Tensor,
        iou_raw: Option<&Tensor>,
        anchors: &Anchors,
        targets: &[ImageTargets],
    ) -> Result<()> {
        const OP: &str = "assign_diag";
        let inv = |msg: String| Error::InvalidArgument { op: OP, msg };

        let (b, c_box, n_a) = box_raw
            .dims3()
            .map_err(|_| inv(format!("box_raw {:?} must be [B, 4*reg_max, A]", box_raw.dims())))?;
        let (b2, nc, n_a2) =
            cls_raw.dims3().map_err(|_| inv(format!("cls_raw {:?} must be [B, nc, A]", cls_raw.dims())))?;
        if b2 != b || n_a2 != n_a {
            return Err(inv(format!(
                "cls_raw {:?} does not match box_raw {:?}",
                cls_raw.dims(),
                box_raw.dims()
            )));
        }
        if nc != self.num_classes {
            return Err(inv(format!("cls_raw has {nc} classes, accumulator expects {}", self.num_classes)));
        }
        if c_box != 4 * self.cfg.reg_max {
            return Err(inv(format!("box_raw has {c_box} channels, expected 4 * {}", self.cfg.reg_max)));
        }
        if anchors.len() != n_a || anchors.strides.len() != n_a {
            return Err(inv(format!("anchors len {} != A {n_a}", anchors.len())));
        }
        if targets.len() != b {
            return Err(inv(format!("{} target images for batch of {b}", targets.len())));
        }
        if let Some(iou_t) = iou_raw
            && iou_t.dims() != [b, 1, n_a]
        {
            return Err(inv(format!("iou_raw {:?} must be [{b}, 1, {n_a}]", iou_t.dims())));
        }
        for (i, t) in targets.iter().enumerate() {
            if t.labels.len() != t.boxes.len() {
                return Err(inv(format!("image {i}: {} boxes != {} labels", t.boxes.len(), t.labels.len())));
            }
            if let Some(&l) = t.labels.iter().find(|&&l| l as usize >= nc) {
                return Err(inv(format!("image {i}: label {l} >= num_classes {nc}")));
            }
        }

        self.num_anchors_per_image = n_a;
        self.dfl_margin = anchors.dfl_margin;
        self.strides = collect_strides(anchors);
        if iou_raw.is_some() {
            self.has_iou_head = true;
        }
        if b == 0 {
            return Ok(());
        }

        let (boxes_host, cls_host, iou_host) = {
            let _ng = no_grad();
            let to_host_f32 = |t: &Tensor| -> Result<Vec<f32>> {
                let cpu = if t.device().is_cpu() { t.clone() } else { t.to_device(Device::Cpu)? };
                let f32_t = if cpu.dtype() == DType::F32 { cpu } else { cpu.to_dtype(DType::F32)? };
                f32_t.contiguous()?.to_vec::<f32>()
            };
            (to_host_f32(box_raw)?, to_host_f32(cls_raw)?, iou_raw.map(to_host_f32).transpose()?)
        };

        let box_len = c_box * n_a;
        let cls_len = nc * n_a;
        let grid = validate_grid(anchors);
        let pts_px = anchors.points_px();
        let tal_fin = self.cfg.tal.eps.is_finite() && self.cfg.tal.min_box_size.is_finite();
        // Match `assign_batch`'s batch-level finiteness contract: if any element in the batch is
        // non-finite, `assign_batch` emits zero positives across the entire batch.
        let batch_inputs_finite = all_finite(&boxes_host) && all_finite(&cls_host);
        if !batch_inputs_finite {
            self.nonfinite_batches += 1;
        }

        for i in 0..b {
            let reg = &boxes_host[i * box_len..(i + 1) * box_len];
            let logits = &cls_host[i * cls_len..(i + 1) * cls_len];
            let iou_img = iou_host.as_ref().map(|v| &v[i * n_a..(i + 1) * n_a]);
            self.add_image_host(
                reg,
                logits,
                iou_img,
                anchors,
                grid.as_deref(),
                &pts_px,
                tal_fin,
                batch_inputs_finite,
                &targets[i],
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn add_image_host(
        &mut self,
        reg: &[f32],
        logits: &[f32],
        iou_logits: Option<&[f32]>,
        anchors: &Anchors,
        grid: Option<&[crate::assign::GridLevel]>,
        pts_px: &[[f32; 2]],
        tal_fin: bool,
        batch_inputs_finite: bool,
        gt: &ImageTargets,
    ) {
        self.num_images += 1;
        let n_a = anchors.len();
        let nc = self.num_classes;
        let conf = self.cfg.conf_thresh;
        let eff_alpha = if iou_logits.is_some() { self.cfg.iou_alpha } else { 0.0 };

        // 1. Global per-class pre-NMS score landscape across all anchors.
        for c in 0..nc {
            let cls_row = &logits[c * n_a..(c + 1) * n_a];
            let pre = &mut self.pre_nms[c];
            pre.images += 1;
            pre.anchors_total += n_a as u64;
            let (mut img_max_cls, mut img_max_fused) = (0.0f32, 0.0f32);
            for a in 0..n_a {
                let p_cls = sigmoid(cls_row[a]);
                let fused = match iou_logits {
                    Some(ir) => fuse_one_cls_iou(p_cls, ir[a], eff_alpha).0,
                    None => p_cls,
                };
                if p_cls.is_finite() {
                    if p_cls > img_max_cls {
                        img_max_cls = p_cls;
                    }
                    if p_cls >= conf {
                        pre.anchors_cls_above_conf += 1;
                    }
                }
                if fused.is_finite() {
                    if fused > img_max_fused {
                        img_max_fused = fused;
                    }
                    if fused >= conf {
                        pre.anchors_fused_above_conf += 1;
                    }
                    if fused >= 0.05 {
                        pre.anchors_fused_above_005 += 1;
                    }
                }
            }
            pre.image_max_p_cls.push(img_max_cls);
            pre.image_max_fused.push(img_max_fused);
            if img_max_cls > pre.global_max_p_cls {
                pre.global_max_p_cls = img_max_cls;
            }
            if img_max_fused > pre.global_max_fused {
                pre.global_max_fused = img_max_fused;
            }
        }

        if gt.is_empty() {
            return;
        }
        if !batch_inputs_finite {
            self.gt_skipped_nonfinite += gt.boxes.len() as u64;
            return;
        }

        // Mirror trainer's `dfl_margin` label expansion so assignment matches training identically.
        let margin = anchors.dfl_margin as f32;
        let train_boxes: Vec<Xyxy> = if margin > 0.0 {
            gt.boxes
                .iter()
                .map(|b| Xyxy::new(b.x1 - margin, b.y1 - margin, b.x2 + margin, b.y2 + margin))
                .collect()
        } else {
            gt.boxes.clone()
        };

        let n_g = gt.boxes.len();
        let tal = &self.cfg.tal;
        let inputs_finite = batch_inputs_finite;

        // Candidate mask + per-GT candidate lists matching `assign_batch` bit-for-bit.
        let mut mask = vec![0u8; n_a];
        let (mut min_a, mut max_a) = (n_a, 0usize);
        let ok_grid = tal_fin
            && train_boxes
                .iter()
                .all(|bx| box_is_finite(bx) && box_is_finite(&candidate_box(bx, tal.min_box_size)));
        let mut per_gt_cands: Vec<Vec<u32>> = Vec::with_capacity(n_g);
        if let Some(lvls) = grid.filter(|_| ok_grid) {
            for bx in &train_boxes {
                let cb = candidate_box(bx, tal.min_box_size);
                let mut list = Vec::new();
                for lvl in lvls {
                    let r = level_candidate_rect(&cb, tal.eps, lvl);
                    if !r.is_empty() {
                        min_a = min_a.min(r.start + r.y0 * r.width + r.x0);
                        max_a = max_a.max(r.start + (r.y1 - 1) * r.width + r.x1);
                        for y in r.y0..r.y1 {
                            let row = r.start + y * r.width;
                            mask[row + r.x0..row + r.x1].fill(1);
                            for x in r.x0..r.x1 {
                                list.push((row + x) as u32);
                            }
                        }
                    }
                }
                per_gt_cands.push(list);
            }
        } else {
            for bx in &train_boxes {
                let cb = candidate_box(bx, tal.min_box_size);
                let mut list = Vec::new();
                for (a, p) in pts_px.iter().enumerate() {
                    if cb.contains_point(p[0], p[1], tal.eps) {
                        mask[a] = 1;
                        min_a = min_a.min(a);
                        max_a = max_a.max(a + 1);
                        list.push(a as u32);
                    }
                }
                per_gt_cands.push(list);
            }
        }

        let stal_min_k = if tal.stal_min_px > 0.0 { stal_min_matches(tal) } else { 0 };
        let probe_k = if tal.stal_min_px > 0.0 { (stal_min_k + 6).min(n_a) } else { 0 };
        let mut stal_nearest: Vec<Vec<u32>> = Vec::with_capacity(n_g);
        if tal.stal_min_px > 0.0 {
            for bx in &train_boxes {
                if is_stal_small(bx, tal.stal_min_px) {
                    let near = match grid.filter(|_| ok_grid) {
                        Some(lvls) => nearest_anchors_grid(bx, lvls, probe_k),
                        None => nearest_anchors_to_center(bx, pts_px, probe_k),
                    };
                    for &a in &near {
                        let ai = a as usize;
                        mask[ai] = 1;
                        min_a = min_a.min(ai);
                        max_a = max_a.max(ai + 1);
                    }
                    stal_nearest.push(near);
                } else {
                    stal_nearest.push(Vec::new());
                }
            }
        }

        let pd_px = if min_a < max_a && inputs_finite {
            let mut buf = vec![Xyxy::default(); max_a - min_a];
            decode_masked_channel_major(reg, anchors, self.cfg.reg_max, &mask[min_a..max_a], min_a, &mut buf);
            buf
        } else {
            Vec::new()
        };

        let mut cand_counts = vec![0usize; n_g];
        let mut topk_counts = vec![0usize; n_g];
        let mut pre_stal_counts = vec![0usize; n_g];
        let mut resolved = Vec::new();

        if inputs_finite && n_a > 0 && tal.topk > 0 && min_a < max_a {
            let (alpha_op, beta_op) = (PowOp::from_exp(tal.alpha), PowOp::from_exp(tal.beta));
            let mut cands = Vec::new();
            let mut flat = Vec::with_capacity(n_g.saturating_mul(tal.topk.min(n_a)));
            for g in 0..n_g {
                let (gt_box, c) = (&train_boxes[g], gt.labels[g] as usize);
                let (cls_row, lam) = (&logits[c * n_a..(c + 1) * n_a], nwd_lambda(gt_box, tal.nwd_weight));
                let stal_c = if is_stal_small(gt_box, tal.stal_min_px) {
                    stal_nwd_scale(tal.stal_min_px)
                } else {
                    0.0
                };
                cands.clear();
                for &a in &per_gt_cands[g] {
                    let ai = a as usize;
                    let (m, u) = candidate_metric_stal(
                        gt_box,
                        &pd_px[ai - min_a],
                        sigmoid(cls_row[ai]),
                        lam,
                        tal.nwd_weight,
                        stal_c,
                        alpha_op,
                        beta_op,
                    );
                    cands.push(Pick { anchor: a, m, u });
                }
                if stal_c > 0.0 && cands.len() < stal_min_k {
                    for &a in stal_nearest[g].iter().take(stal_min_k) {
                        if !cands.iter().any(|p| p.anchor == a) {
                            let ai = a as usize;
                            let (m, u) = candidate_metric_stal(
                                gt_box,
                                &pd_px[ai - min_a],
                                sigmoid(cls_row[ai]),
                                lam,
                                tal.nwd_weight,
                                stal_c,
                                alpha_op,
                                beta_op,
                            );
                            cands.push(Pick { anchor: a, m, u });
                        }
                    }
                }
                cand_counts[g] = cands.len();
                keep_topk(&mut cands, tal.topk);
                topk_counts[g] = cands.len();
                flat.extend(cands.iter().map(|p| (p.anchor, g as u32, p.m, p.u)));
            }
            resolved = resolve_flat_picks(n_g, flat, tal);
            for p in &resolved {
                pre_stal_counts[p.gt] += 1;
            }
            if tal.stal_min_px > 0.0 {
                apply_stal_fallback(
                    &mut resolved,
                    n_a,
                    &train_boxes,
                    |a| {
                        if a >= min_a && a < max_a && mask[a] != 0 {
                            pd_px[a - min_a]
                        } else {
                            decode_single_anchor(reg, anchors, self.cfg.reg_max, a)
                        }
                    },
                    |g, k| {
                        if k <= stal_nearest[g].len() {
                            stal_nearest[g][..k].to_vec()
                        } else {
                            nearest_anchors_to_center(&train_boxes[g], pts_px, k)
                        }
                    },
                    tal,
                );
            }
        }

        // Gather final positives per GT and record positive-level metrics.
        let mut final_counts = vec![0usize; n_g];
        let mut gt_best_iou = vec![0.0f32; n_g];
        let mut gt_best_u = vec![0.0f32; n_g];
        let (alpha_op, beta_op) = (PowOp::from_exp(tal.alpha), PowOp::from_exp(tal.beta));
        let edges = self.cfg.size_edges_px;

        for pos in &resolved {
            let g = pos.gt;
            let a = pos.anchor as usize;
            let c = gt.labels[g] as usize;
            let bkt = size_bucket_index(&gt.boxes[g], edges);
            final_counts[g] += 1;

            let pd_box = if a >= min_a && a < max_a && mask[a] != 0 && !pd_px.is_empty() {
                pd_px[a - min_a]
            } else {
                decode_single_anchor(reg, anchors, self.cfg.reg_max, a)
            };
            let tgt_box = &train_boxes[g];
            let plain_iou = iou_plain(tgt_box, &pd_box);
            let nwd = nwd_box(tgt_box, &pd_box, 12.8);
            let p_cls = sigmoid(logits[c * n_a + a]);
            let (fused, p_iou_opt) = match iou_logits {
                Some(ir) => {
                    let (f, pi) = fuse_one_cls_iou(p_cls, ir[a], eff_alpha);
                    (f, Some(pi))
                }
                None => (p_cls, None),
            };
            let lam = nwd_lambda(tgt_box, tal.nwd_weight);
            let stal_c =
                if is_stal_small(tgt_box, tal.stal_min_px) { stal_nwd_scale(tal.stal_min_px) } else { 0.0 };
            let (_, tal_u) = candidate_metric_stal(
                tgt_box,
                &pd_box,
                p_cls,
                lam,
                tal.nwd_weight,
                stal_c,
                alpha_op,
                beta_op,
            );
            if plain_iou > gt_best_iou[g] {
                gt_best_iou[g] = plain_iou;
            }
            if tal_u > gt_best_u[g] {
                gt_best_u[g] = tal_u;
            }
            let stride_u32 = anchors.strides[a].round().max(1.0) as u32;

            for grp in [&mut self.overall, &mut self.per_class[c], &mut self.buckets[bkt]] {
                grp.total_positives += 1;
                grp.target_score_sum += pos.score as f64;
                *grp.positives_by_stride.entry(stride_u32).or_insert(0) += 1;
                grp.pos_plain_iou.push(plain_iou);
                grp.pos_nwd.push(nwd);
                grp.pos_tal_u.push(tal_u);
                grp.pos_soft_target.push(pos.score);
                grp.pos_p_cls.push(p_cls);
                if let Some(pi) = p_iou_opt {
                    grp.pos_p_iou.push(pi);
                }
                grp.pos_fused_score.push(fused);
            }
        }

        // Per-GT geometry ceiling, starvation/stealing, and GT-local pre-NMS scores.
        for g in 0..n_g {
            let orig_gt = &gt.boxes[g];
            let c = gt.labels[g] as usize;
            let bkt = size_bucket_index(orig_gt, edges);

            // Nearest anchor to GT center.
            let near_one = if n_a > 0 {
                match grid.filter(|_| ok_grid) {
                    Some(lvls) => nearest_anchors_grid(orig_gt, lvls, 1).into_iter().next(),
                    None => nearest_anchors_to_center(orig_gt, pts_px, 1).into_iter().next(),
                }
            } else {
                None
            };
            let (gcx, gcy) = orig_gt.center();
            let nearest_dist = near_one.map_or(0.0, |a| {
                let p = pts_px[a as usize];
                (p[0] - gcx).hypot(p[1] - gcy)
            });

            // Whether any anchor lies strictly inside the original (unwidened) GT box.
            let inside_orig = has_anchor_inside(orig_gt, tal.eps, grid.filter(|_| ok_grid), pts_px);

            // Best DFL geometric IoU ceiling and GT-local pre-NMS peak over candidate anchors (+ nearest).
            let mut ceiling = 0.0f32;
            let mut local_max_cls = 0.0f32;
            let mut local_best_cls_anchor = near_one;
            let mut local_max_fused = 0.0f32;
            let cls_row = &logits[c * n_a..(c + 1) * n_a];

            let mut visit_local = |a: u32| {
                let ai = a as usize;
                let ceil = dfl_ceiling_iou(
                    orig_gt,
                    anchors.points[ai],
                    anchors.strides[ai],
                    self.cfg.reg_max,
                    anchors.dfl_margin,
                );
                if ceil > ceiling {
                    ceiling = ceil;
                }
                let p_cls = sigmoid(cls_row[ai]);
                let fused = match iou_logits {
                    Some(ir) => fuse_one_cls_iou(p_cls, ir[ai], eff_alpha).0,
                    None => p_cls,
                };
                if p_cls.is_finite() && p_cls > local_max_cls {
                    local_max_cls = p_cls;
                    local_best_cls_anchor = Some(a);
                }
                if fused.is_finite() && fused > local_max_fused {
                    local_max_fused = fused;
                }
            };

            if let Some(a0) = near_one {
                visit_local(a0);
            }
            for &a in &per_gt_cands[g] {
                visit_local(a);
            }
            if let Some(sn) = stal_nearest.get(g) {
                for &a in sn.iter().take(stal_min_k) {
                    visit_local(a);
                }
            }

            let local_p_iou_at_peak = match (iou_logits, local_best_cls_anchor) {
                (Some(ir), Some(a)) => Some(sigmoid(ir[a as usize])),
                _ => None,
            };

            let stolen = tal.topk2 != Some(0) && topk_counts[g] > 0 && pre_stal_counts[g] == 0;
            let rescued = final_counts[g] > pre_stal_counts[g];
            let starved = final_counts[g] == 0;
            let zero_cands = cand_counts[g] == 0;
            let cls_pass = local_max_cls >= conf;
            let fused_pass = local_max_fused >= conf;

            for grp in [&mut self.overall, &mut self.per_class[c], &mut self.buckets[bkt]] {
                grp.gt_count += 1;
                if !inside_orig {
                    grp.gt_without_inside_anchor += 1;
                }
                if zero_cands {
                    grp.gt_zero_candidates += 1;
                }
                if stolen {
                    grp.gt_conflict_stolen += 1;
                }
                if rescued {
                    grp.gt_stal_rescued += 1;
                }
                if starved {
                    grp.gt_starved += 1;
                }
                grp.positives_per_gt.push(final_counts[g] as f32);
                grp.nearest_anchor_dist_px.push(nearest_dist);
                grp.dfl_ceiling_iou.push(ceiling);
                grp.gt_best_pos_plain_iou.push(gt_best_iou[g]);
                grp.gt_best_pos_tal_u.push(gt_best_u[g]);
                grp.gt_local_max_p_cls.push(local_max_cls);
                if let Some(pi) = local_p_iou_at_peak {
                    grp.gt_local_p_iou_at_cls_peak.push(pi);
                }
                grp.gt_local_max_fused.push(local_max_fused);
                if cls_pass {
                    grp.gt_local_cls_above_conf += 1;
                }
                if fused_pass {
                    grp.gt_local_fused_above_conf += 1;
                }
            }
        }
    }
}

fn collect_strides(anchors: &Anchors) -> Vec<u32> {
    if !anchors.levels.is_empty() {
        return anchors.levels.iter().map(|l| l.stride).collect();
    }
    let mut out: Vec<u32> = anchors.strides.iter().map(|s| s.round().max(1.0) as u32).collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn has_anchor_inside(
    gt: &Xyxy,
    eps: f32,
    grid: Option<&[crate::assign::GridLevel]>,
    pts_px: &[[f32; 2]],
) -> bool {
    if !gt.is_finite() || gt.area() <= 0.0 {
        return false;
    }
    if let Some(lvls) = grid {
        return lvls.iter().any(|lvl| !level_candidate_rect(gt, eps, lvl).is_empty());
    }
    pts_px.iter().any(|p| gt.contains_point(p[0], p[1], eps))
}
