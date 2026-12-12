//! Candidate-first prediction on a GPU for [`FoloV2Model`] (`LazyAlignHead`, docs/MODEL.md §9.5):
//! per level the class branch (`ClsBranchV2` for `o2m`, or `O2oClsLevel` with `PeakSuppress` for `o2o`) runs
//! densely, a class pass lists above-threshold sites and their `3×3` receptive fields on the device, the fused
//! `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at surviving sites via [`Tensor::conv2d_act_sites`],
//! and one decode emits the candidate record buffer (plus optional DFL stats) in a single recorded
//! [`folo_gpu::ForwardPlans`] replay when plans are enabled.

use std::hash::{Hash, Hasher};

use folo_core::{ClassSites, Tensor, no_grad};
use folo_nn::{Activation, Conv2d, ConvBnAct, Error, Forward, Result};

use super::blocks::{FoloBlock, WsQARepConv3x3};
use super::head::ClsBranchV2;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, iou_pre_conf};
use super::{FoloV2Model, HeadMode, HeadOutputV2};
use crate::model::lazy_gpu::{
    GPU_SITE_SLOTS, SitePart, dense_candidates_from_head, pack_site_records, run_gpu_candidates_plan,
    run_gpu_sites_levels,
};
use crate::model::predict::DflWants;
use crate::model::quant::cache::FnvHasher;
use crate::model::{HeadOutput, ImageCandidates};
use crate::nms::{Candidate, NmsConfig, class_allowed};

fn hash_act(h: &mut FnvHasher, a: Activation) {
    match a {
        Activation::Identity => 0u8.hash(h),
        Activation::Silu => 1u8.hash(h),
        Activation::Relu => 2u8.hash(h),
        Activation::LeakyRelu(s) => (3u8, s.to_bits()).hash(h),
        Activation::Sigmoid => 4u8.hash(h),
        Activation::Tanh => 5u8.hash(h),
        Activation::Hardswish => 6u8.hash(h),
        Activation::Gelu => 7u8.hash(h),
    }
}

fn hash_conv2d(h: &mut FnvHasher, c: &Conv2d) {
    let g = c.config();
    (g.in_channels, g.out_channels, g.kernel, g.stride, g.padding, g.dilation, g.groups, g.bias).hash(h);
}

fn hash_cba(h: &mut FnvHasher, c: &ConvBnAct) {
    hash_act(h, c.act);
    c.bn.is_some().hash(h);
    hash_conv2d(h, &c.conv);
}

fn hash_rep(h: &mut FnvHasher, r: &WsQARepConv3x3) {
    hash_act(h, r.act);
    (r.in_channels, r.out_channels, r.bn.is_some(), r.branches.is_some(), r.fused.is_some()).hash(h);
    if let Some(f) = &r.fused {
        hash_conv2d(h, f);
    }
}

fn hash_folo_block(h: &mut FnvHasher, b: &FoloBlock) {
    hash_cba(h, &b.cv1);
    (b.c_mid, b.reps.len()).hash(h);
    b.reps.iter().for_each(|r| hash_rep(h, r));
    hash_cba(h, &b.cv2);
}

fn hash_cls_branch(h: &mut FnvHasher, c: &ClsBranchV2) {
    c.align.is_some().hash(h);
    if let Some(a) = &c.align {
        hash_cba(h, a);
    }
    hash_rep(h, &c.conv0);
    hash_conv2d(h, &c.out);
}

/// Run a fused [`WsQARepConv3x3`] at `sites` on a GPU (`None` when the device has no site kernel for it).
fn rep_conv_sites(rep: &WsQARepConv3x3, x: &Tensor, sites: &Tensor, to_map: bool) -> Result<Option<Tensor>> {
    let conv = rep.fused.as_ref().ok_or_else(|| {
        Error::Invalid("FoloV2Model GPU candidate-first prediction needs a fused model".into())
    })?;
    let p = conv.config().params();
    Ok(x.conv2d_act_sites(&conv.weight, conv.bias.as_ref(), &p, rep.act.unary_op(), sites, to_map)?)
}

impl FoloV2Model {
    /// Hash of every mutable non-tensor kernel setting on this model mixed into GPU [`folo_gpu::ForwardPlans`]
    /// keys so mutating public layer fields never replays stale dispatches.
    pub(super) fn plan_signature(&self) -> u64 {
        let mut s = FnvHasher::new();
        let (b, n, h) = (&self.backbone, &self.neck, &self.head);
        b.stem.spd.hash(&mut s);
        for c in [
            &b.stem.conv,
            &b.down2,
            &b.down3,
            &b.down4,
            &b.down5,
            &b.sppf.cv1,
            &b.sppf.cv2,
            &b.hyper.av_proj,
            &b.hyper.out_proj,
            &n.p2_proj,
            &n.down3,
            &n.down4,
        ] {
            hash_cba(&mut s, c);
        }
        match &b.stage2 {
            super::Stage2V2::Folo(fb) => {
                1u8.hash(&mut s);
                hash_folo_block(&mut s, fb);
            }
            super::Stage2V2::RepList(list) => {
                (0u8, list.len()).hash(&mut s);
                list.iter().for_each(|r| hash_rep(&mut s, r));
            }
        }
        for blk in [&b.stage3, &b.stage4, &b.stage5, &n.td4, &n.out3, &n.out4, &n.out5] {
            hash_folo_block(&mut s, blk);
        }
        (
            b.sppf.k,
            b.hyper.m_edges,
            b.hyper.c_g,
            n.pad_p3.as_ref().map(|g| g.c_tgt),
            n.pad_p4.as_ref().map(|g| g.c_tgt),
        )
            .hash(&mut s);
        (h.reg_max, h.num_classes, h.has_iou_head, h.o2o_detach, h.levels.len()).hash(&mut s);
        for lv in &h.levels {
            lv.stride.hash(&mut s);
            hash_rep(&mut s, &lv.box_branch.conv0);
            hash_rep(&mut s, &lv.box_branch.conv1);
            hash_conv2d(&mut s, &lv.box_branch.out);
            lv.box_branch.iou_out.is_some().hash(&mut s);
            if let Some(iou) = &lv.box_branch.iou_out {
                hash_conv2d(&mut s, iou);
            }
            hash_cls_branch(&mut s, &lv.cls_branch);
        }
        h.o2o_cls.as_ref().map(Vec::len).hash(&mut s);
        for ol in h.o2o_cls.iter().flatten() {
            hash_cls_branch(&mut s, &ol.cls_branch);
            hash_conv2d(&mut s, &ol.suppress.gate);
            ol.suppress.num_classes.hash(&mut s);
        }
        s.finish()
    }

    /// GPU candidate-first prediction for [`FoloV2Model`]: evaluates `BoxBranchV2` (and `iou_out` when
    /// enabled) only at above-threshold class sites (recorded into [`Self::plans`] when enabled), falling
    /// back to the dense GPU head for any image that overflows [`GPU_SITE_SLOTS`] or on devices lacking site
    /// kernels.
    pub(super) fn predict_candidates_gpu(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<ImageCandidates>> {
        let _g = no_grad();
        let (h, w) = self.check_input(x)?;
        let o2o = self.head_mode == HeadMode::O2o && self.head.o2o_cls.is_some();
        let wants = self.dfl_wants(nms);
        let want_strides = self.wants_strides(nms);
        let cand_conf = nms.candidate_conf_for(self.head_mode);
        if self.head.has_iou_head
            && !HeadOutputV2::gpu_iou_candidates_apply(self.head_mode, nms, DEFAULT_IOU_FUSION_ALPHA)
        {
            // Keep the dense forward replayable for reference-only configurations.
            return dense_candidates_from_v2_iou(&self.forward(x)?, nms, DEFAULT_IOU_FUSION_ALPHA);
        }
        // Only the final floor needs to be in the plan key. The class prefilter is derived from it
        // at a fixed alpha and plan_signature() already distinguishes heads with quality logits.
        let mut images = run_gpu_candidates_plan(
            self,
            &self.plans,
            x,
            h,
            w,
            self.strides(),
            self.head.reg_max,
            o2o,
            wants,
            want_strides,
            cand_conf,
            Some(self.plan_signature()),
            |x| self.forward_features(x),
            |feats, bins| {
                if self.head.has_iou_head {
                    self.sites_on_device_iou(feats, o2o, cand_conf, wants, bins)
                } else {
                    self.sites_on_device(feats, o2o, cand_conf, wants, bins)
                }
            },
            |feats| self.dense_candidates_gpu(x, feats, nms, h, w),
        )?;
        if self.head.has_iou_head && self.head_mode == HeadMode::O2m {
            filter_quality_classes(&mut images, nms);
        }
        Ok(images)
    }

    fn sites_on_device_iou(
        &self,
        feats: &[Tensor; 3],
        o2o: bool,
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let o2o_levels = o2o.then_some(self.head.o2o_cls.as_deref()).flatten();
        let b = feats[0].dims()[0];
        let rm = self.head.reg_max;
        let mut parts: Vec<SitePart> = Vec::with_capacity(3);
        let mut ious = Vec::with_capacity(3);
        let mut classes = Vec::with_capacity(3);
        let alpha = DEFAULT_IOU_FUSION_ALPHA;
        let pre_conf = iou_pre_conf(conf, alpha);
        let mut start = 0usize;
        for (l, x) in feats.iter().enumerate() {
            let (_, _, h, w) = x.dims4()?;
            let lv = &self.head.levels[l];
            let bx = &lv.box_branch;
            let iou_conv = bx.iou_out.as_ref().ok_or_else(|| {
                Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
            })?;
            let cls = match o2o_levels {
                Some(ol) => {
                    let (logits, feat) = ol[l].cls_branch.forward_with_feat(x)?;
                    ol[l].suppress.apply(&logits, &feat)?
                }
                None => lv.cls_branch.forward(x)?,
            };
            let cap = GPU_SITE_SLOTS[l].min(h * w);
            let Some((sites, recs, field)) = cls.detect_class_sites(&ClassSites { conf: pre_conf, cap })?
            else {
                return Ok(None);
            };
            let Some(h0) = rep_conv_sites(&bx.conv0, x, &field, true)? else { return Ok(None) };
            let Some(h1) = rep_conv_sites(&bx.conv1, &h0, &sites, false)? else { return Ok(None) };
            let c = h1.dims()[1];
            let h1_4d = h1.reshape([b, c, 1, cap])?;
            let raw = bx.out.forward(&h1_4d)?.reshape([b, 4 * rm, cap])?;
            let iou = iou_conv.forward(&h1_4d)?.reshape([b, 1, cap])?;
            parts.push((raw, sites, recs, w, lv.stride as f32, start));
            ious.push(iou);
            classes.push(cls);
            start += h * w;
        }
        let refs: Vec<_> = parts.iter().map(|(r, s, c, w, st, a)| (r, s, c, *w, *st, *a)).collect();
        let ious: Vec<_> = ious.iter().collect();
        let classes: Vec<_> = classes.iter().collect();
        let Some(records) = folo_gpu::detect_decode_sites_with_iou(&refs, &ious, &classes, rm, conf, alpha)?
        else {
            return Ok(None);
        };
        pack_site_records(parts, records, rm, wants, bins)
    }

    fn dense_candidates_gpu(
        &self,
        x: &Tensor,
        feats: Option<[Tensor; 3]>,
        nms: &NmsConfig,
        h: usize,
        w: usize,
    ) -> Result<Vec<ImageCandidates>> {
        let feats = match feats {
            Some(f) => f,
            None => self.forward_features(x)?,
        };
        let feats = [&feats[0], &feats[1], &feats[2]];
        let mode = self.head_mode;
        let (box_raw, cls_raw, iou_raw) = match mode {
            HeadMode::O2o => self
                .head
                .forward_o2o(feats, None)?
                .ok_or_else(|| Error::Invalid(format!("{} has no one-to-one head branch", self.arch())))?,
            HeadMode::O2m => self.head.forward(feats)?,
        };
        if let Some(iou_raw) = iou_raw {
            let out_v2 = HeadOutputV2 {
                box_raw,
                cls_raw,
                iou_raw: Some(iou_raw),
                mode,
                o2o: None,
                anchors: self.anchors(h, w),
                reg_max: self.head.reg_max,
                num_classes: self.head.num_classes,
            };
            return dense_candidates_from_v2_iou(&out_v2, nms, DEFAULT_IOU_FUSION_ALPHA);
        }
        let out = HeadOutput {
            box_raw,
            cls_raw,
            mode,
            o2o: None,
            anchors: self.anchors(h, w),
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        };
        dense_candidates_from_head(out, x.device(), nms, true)
    }

    fn sites_on_device(
        &self,
        feats: &[Tensor; 3],
        o2o: bool,
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let o2o_levels = o2o.then_some(self.head.o2o_cls.as_deref()).flatten();
        let strides = [self.head.levels[0].stride, self.head.levels[1].stride, self.head.levels[2].stride];
        run_gpu_sites_levels(
            feats,
            strides,
            self.head.reg_max,
            conf,
            wants,
            bins,
            |l, x| {
                let lv = &self.head.levels[l];
                let cls = match o2o_levels {
                    Some(ol) => {
                        let (logits, feat) = ol[l].cls_branch.forward_with_feat(x)?;
                        ol[l].suppress.apply(&logits, &feat)?
                    }
                    None => lv.cls_branch.forward(x)?,
                };
                Ok((cls, &lv.box_branch.out))
            },
            |l, x, field, sites| {
                let bx = &self.head.levels[l].box_branch;
                let Some(h0) = rep_conv_sites(&bx.conv0, x, field, true)? else { return Ok(None) };
                rep_conv_sites(&bx.conv1, &h0, sites, false)
            },
        )
    }
}

/// The device uses one extraction floor for all classes. Preserve the public O2m
/// candidate list and its parallel evidence columns before returning to callers.
/// O2o deliberately applies class filters after top-k, without backfilling.
fn filter_quality_classes(images: &mut [ImageCandidates], nms: &NmsConfig) {
    if nms.classes.is_none() && nms.per_class_conf.is_none() {
        return;
    }
    for image in images {
        let mut kept = 0;
        for i in 0..image.cands.len() {
            let c = image.cands[i];
            if !class_allowed(nms, c.class)
                || !nms.score_passes(c.score, nms.candidate_conf_for_class(c.class))
            {
                continue;
            }
            if kept != i {
                image.cands[kept] = c;
                for v in image.precisions.iter_mut().chain(&mut image.bin_precisions) {
                    v[kept] = v[i];
                }
                for v in image.entropies.iter_mut().chain(&mut image.strides) {
                    v[kept] = v[i];
                }
            }
            kept += 1;
        }
        image.cands.truncate(kept);
        for v in image.precisions.iter_mut().chain(&mut image.bin_precisions) {
            v.truncate(kept);
        }
        for v in image.entropies.iter_mut().chain(&mut image.strides) {
            v.truncate(kept);
        }
    }
}

/// Dense fallback producing [`ImageCandidates`] with `iou_raw` score fusion (for images overflowing
/// [`GPU_SITE_SLOTS`] or devices without site kernels).
fn dense_candidates_from_v2_iou(
    out: &HeadOutputV2,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Vec<ImageCandidates>> {
    let (a, nc, mode) = (out.num_anchors(), out.num_classes, out.mode);
    let wants = DflWants::for_mode(mode, nms);
    let want_strides = DflWants::wants_strides(mode, nms);
    if a == 0 {
        return Ok(vec![ImageCandidates::empty(wants, want_strides); out.batch()]);
    }
    let head = out.clone().into_head_output();
    let iou_raw = out.iou_raw.as_ref().expect("iou_raw");
    if HeadOutputV2::gpu_iou_candidates_apply(mode, nms, iou_alpha)
        && let Some(cands) = head.candidates_on_device_with_iou(nms, Some(iou_raw), iou_alpha)?
    {
        return Ok(cands);
    }
    let dev = out.box_raw.device();
    let aux_out = head.dfl_aux_outputs(nms)?;
    let stats_t = aux_out.device_stats_tensor().filter(|s| s.device() == dev);
    let (aux, decoded) = if let Some((decoded, stats_raw)) =
        HeadOutputV2::download_decoded_with_iou(&head, iou_raw, stats_t, a, nc, iou_alpha)?
    {
        (aux_out.finish_with_stats(stats_raw)?, decoded)
    } else {
        (aux_out.download()?, out.decode_images(iou_alpha)?)
    };
    let min_conf = nms.min_conf();
    Ok(decoded
        .into_iter()
        .enumerate()
        .map(|(i, (boxes, scores))| {
            let inp = aux.inputs(i);
            let mut img_cands = ImageCandidates::with_capacity(64, wants, want_strides);
            for (anc, (bbox, row)) in boxes.into_iter().zip(scores.chunks_exact(nc)).enumerate() {
                let finite_only = mode == HeadMode::O2m && nms.nms_kind.is_soft();
                let mut valid =
                    row.iter().copied().enumerate().filter(|(_, s)| !finite_only || s.is_finite());
                let Some((mut bc, mut bs)) = valid.next() else { continue };
                for (c, s) in valid {
                    if s > bs {
                        (bc, bs) = (c, s);
                    }
                }
                let class = bc as u32;
                let passes = match mode {
                    HeadMode::O2m => {
                        class_allowed(nms, class) && nms.score_passes(bs, nms.candidate_conf_for_class(class))
                    }
                    HeadMode::O2o => nms.score_passes(bs, min_conf),
                };
                if !passes {
                    continue;
                }
                let p = inp.precision.map(|s| s[anc]);
                let bp = inp.bin_precision.map(|s| s[anc]);
                let ent = inp.entropy.map(|s| s[anc]);
                let stride = out.anchors.strides[anc];
                img_cands.push_cand(
                    Candidate { anchor: anc as u32, class, score: bs, bbox },
                    p,
                    bp,
                    ent,
                    stride,
                );
            }
            img_cands
        })
        .collect())
}
