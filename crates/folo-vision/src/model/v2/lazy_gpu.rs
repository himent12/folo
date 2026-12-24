//! Candidate-first prediction on a GPU for [`FoloV2Model`] (`LazyAlignHead`, docs/MODEL.md §9.5):
//! per level the class branch (`ClsBranchV2` for `o2m`, or `O2oClsLevel` with `PeakSuppress` for `o2o`) runs
//! densely, a class pass lists above-threshold sites and their `3×3` receptive fields on the device, the fused
//! `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at surviving sites via [`Tensor::conv2d_act_sites`],
//! and one decode emits the candidate record buffer (plus optional DFL stats) in a single recorded
//! [`folo_gpu::ForwardPlans`] replay when plans are enabled.

use std::hash::{Hash, Hasher};

use folo_core::{ClassSites, Tensor, no_grad};
use folo_nn::{Activation, Conv2d, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use super::blocks::{FoloBlock, WsQARepConv3x3};
use super::fdr::LoopedFdrHead;
use super::head::ClsBranchV2;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, iou_pre_conf};
use super::{FoloV2Model, HeadMode, HeadOutputV2};
use crate::model::ImageCandidates;
use crate::model::lazy_gpu::{
    GPU_SITE_SLOTS, SitePart, dense_candidates_from_head, finish_sites_on_device, pack_site_records,
    run_gpu_candidates_plan, run_gpu_sites_levels,
};
use crate::model::predict::DflWants;
use crate::model::quant::cache::FnvHasher;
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

/// Owned `'static` [`Module`] carrying model tensors plus inference-only cached tensors
/// (`BirkhoffNeckMix` `H`, `LoopedFdrHead` bins and folded `dw_conv + FdrStepFilm` weights) so
/// [`run_gpu_candidates_plan`] registers them with [`folo_gpu::ForwardPlans`] without touching `.folo` state.
struct PlanTensors(Vec<Tensor>);

impl Module for PlanTensors {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for t in &self.0 {
            f("", t, TensorKind::Buffer);
        }
    }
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
            b.hyper.pe.is_some(),
            b.area_attn.as_ref().map(|a| (a.channels, a.heads, a.areas)),
            b.aifi.len(),
            n.pad_p3.as_ref().map(|g| g.c_tgt),
            n.pad_p4.as_ref().map(|g| g.c_tgt),
            n.mhc_mix.as_ref().map(|m| (m.channels, m.d_ctx)),
        )
            .hash(&mut s);
        if let Some(pe) = &b.hyper.pe {
            hash_cba(&mut s, pe);
        }
        if let Some(aa) = &b.area_attn {
            (aa.channels, aa.heads, aa.areas).hash(&mut s);
            for c in [&aa.qkv, &aa.pe, &aa.proj, &aa.ffn1, &aa.ffn2] {
                hash_cba(&mut s, c);
            }
        }
        for blk in b.aifi.items() {
            (
                blk.channels,
                blk.heads,
                blk.norm1.epsilon().to_bits(),
                blk.norm2.epsilon().to_bits(),
                blk.norm1.weight.is_some(),
                blk.norm1.bias.is_some(),
                blk.norm2.weight.is_some(),
                blk.norm2.bias.is_some(),
            )
                .hash(&mut s);
        }
        (
            h.reg_max,
            h.num_classes,
            h.has_iou_head,
            h.o2o_detach,
            h.levels.len(),
            h.fdr.as_ref().map(|f| (f.c_box, f.c_cls, f.reg_max, f.loops, f.iou_delta.is_some())),
        )
            .hash(&mut s);
        if let Some(fdr) = &h.fdr {
            hash_conv2d(&mut s, &fdr.in_proj);
            if let Some(cp) = &fdr.cls_proj {
                hash_conv2d(&mut s, cp);
            }
            hash_conv2d(&mut s, &fdr.dw_conv);
            hash_conv2d(&mut s, &fdr.box_delta);
            hash_conv2d(&mut s, &fdr.cls_delta);
            if let Some(iou_d) = &fdr.iou_delta {
                hash_conv2d(&mut s, iou_d);
            }
        }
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
        let extra = self.extra_plan_tensors(x.device(), x.dtype(), h, w)?;
        let plan_tensors = (!extra.is_empty()).then(|| {
            let mut ts = Vec::with_capacity(256 + extra.len());
            crate::model::each_tensor(self, &mut |t| ts.push(t.clone()));
            ts.extend(extra);
            PlanTensors(ts)
        });
        let plan_mod: &dyn Module = match &plan_tensors {
            Some(pt) => pt,
            None => self,
        };
        let mut images = run_gpu_candidates_plan(
            plan_mod,
            &self.plans,
            x,
            h,
            w,
            self.strides(),
            self.config.dfl_margin,
            self.head.reg_max,
            o2o,
            wants,
            want_strides,
            cand_conf,
            Some(self.plan_signature()),
            |x| self.forward_features(x),
            |feats, bins| {
                if let Some(fdr) = &self.head.fdr {
                    self.sites_on_device_fdr1(fdr, feats, o2o, cand_conf, wants, bins)
                } else if self.head.has_iou_head {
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

    /// GPU candidate-first prediction when `fdr_loops == 1`: skips dense `box_delta`, `iou_out`, and
    /// `iou_delta` over the full grid and evaluates them strictly at surviving class sites via
    /// [`folo_gpu::try_conv1x1_sites_add`].
    fn sites_on_device_fdr1(
        &self,
        fdr: &LoopedFdrHead,
        feats: &[Tensor; 3],
        o2o: bool,
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let (rm, has_iou, alpha) = (self.head.reg_max, self.head.has_iou_head, DEFAULT_IOU_FUSION_ALPHA);
        let is_plain_1x1 = |c: &Conv2d, want_out: usize| {
            let g = c.config();
            g.out_channels == want_out
                && g.kernel == 1
                && g.stride == 1
                && g.padding == 0
                && g.dilation == 1
                && g.groups == 1
        };
        if !is_plain_1x1(&fdr.box_delta, 4 * rm)
            || (has_iou && fdr.iou_delta.as_ref().is_some_and(|c| !is_plain_1x1(c, 1)))
            || (has_iou
                && self
                    .head
                    .levels
                    .iter()
                    .any(|lv| lv.box_branch.iou_out.as_ref().is_some_and(|c| !is_plain_1x1(c, 1))))
        {
            return Ok(None);
        }
        let site_conf = if has_iou { iou_pre_conf(conf, alpha) } else { conf };
        let mut parts = Vec::<SitePart>::with_capacity(3);
        let mut ious = Vec::with_capacity(if has_iou { 3 } else { 0 });
        let mut classes = Vec::with_capacity(if has_iou { 3 } else { 0 });
        let mut start = 0usize;
        for (l, x) in feats.iter().enumerate() {
            let (_, _, h_dim, w_dim) = x.dims4()?;
            let lv = &self.head.levels[l];
            let bx = &lv.box_branch;
            let (bx0, feat_box) = bx.forward_box_only_with_feat(x)?;
            let want_cls_ctx = fdr.cls_proj.is_some();
            let (h, cls) = if o2o {
                let (cls, feat_cls) = if want_cls_ctx {
                    let (c, fc) = self.head.forward_cls_level_with_feat(l, x, true)?;
                    (c, Some(fc))
                } else {
                    (self.head.forward_cls_level(l, x, true)?, None)
                };
                let cls_ctx = fdr.project_cls_ctx(feat_cls.as_ref())?;
                let h = fdr.step_hidden_with_cls(0, &feat_box, &bx0, cls_ctx.as_ref())?;
                (h, cls)
            } else {
                let (cx0, feat_cls) = if want_cls_ctx {
                    let (c, fc) = lv.cls_branch.forward_with_feat(x)?;
                    (c, Some(fc))
                } else {
                    (lv.cls_branch.forward(x)?, None)
                };
                let cls_ctx = fdr.project_cls_ctx(feat_cls.as_ref())?;
                let h = fdr.step_hidden_with_cls(0, &feat_box, &bx0, cls_ctx.as_ref())?;
                let cls = LoopedFdrHead::apply_delta(&fdr.cls_delta, &h, &cx0)?;
                (h, cls)
            };
            let cap = GPU_SITE_SLOTS[l].min(h_dim * w_dim);
            let Some((sites, recs, _field)) = cls.detect_class_sites(&ClassSites { conf: site_conf, cap })?
            else {
                return Ok(None);
            };
            let Some(bx1_sites) = folo_gpu::try_conv1x1_sites_add(
                &h,
                &fdr.box_delta.weight,
                fdr.box_delta.bias.as_ref(),
                Some((&bx0, false)),
                &sites,
            )?
            else {
                return Ok(None);
            };
            if has_iou {
                let iou_conv = bx.iou_out.as_ref().ok_or_else(|| {
                    Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
                })?;
                let Some(iou0_sites) = folo_gpu::try_conv1x1_sites_add(
                    &feat_box,
                    &iou_conv.weight,
                    iou_conv.bias.as_ref(),
                    None,
                    &sites,
                )?
                else {
                    return Ok(None);
                };
                let iou1_sites = if let Some(iou_d) = &fdr.iou_delta {
                    let Some(t) = folo_gpu::try_conv1x1_sites_add(
                        &h,
                        &iou_d.weight,
                        iou_d.bias.as_ref(),
                        Some((&iou0_sites, true)),
                        &sites,
                    )?
                    else {
                        return Ok(None);
                    };
                    t
                } else {
                    iou0_sites
                };
                ious.push(iou1_sites);
                classes.push(cls);
            }
            parts.push((bx1_sites, sites, recs, w_dim, lv.stride as f32, start));
            start += h_dim * w_dim;
        }
        if has_iou {
            let refs: Vec<_> = parts.iter().map(|(r, s, c, w, st, a)| (r, s, c, *w, *st, *a)).collect();
            let (ious, classes): (Vec<_>, Vec<_>) = (ious.iter().collect(), classes.iter().collect());
            let Some(records) =
                folo_gpu::detect_decode_sites_with_iou(&refs, &ious, &classes, rm, conf, alpha)?
            else {
                return Ok(None);
            };
            pack_site_records(parts, records, rm, wants, bins)
        } else {
            finish_sites_on_device(parts, rm, wants, bins)
        }
    }

    fn sites_on_device_iou(
        &self,
        feats: &[Tensor; 3],
        o2o: bool,
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let (b, rm, alpha) = (feats[0].dims()[0], self.head.reg_max, DEFAULT_IOU_FUSION_ALPHA);
        let pre_conf = iou_pre_conf(conf, alpha);
        let (mut parts, mut ious, mut classes, mut start) =
            (Vec::<SitePart>::with_capacity(3), Vec::with_capacity(3), Vec::with_capacity(3), 0usize);
        for (l, x) in feats.iter().enumerate() {
            let (_, _, h, w) = x.dims4()?;
            let lv = &self.head.levels[l];
            let bx = &lv.box_branch;
            let iou_conv = bx.iou_out.as_ref().ok_or_else(|| {
                Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
            })?;
            let cls = self.head.forward_cls_level(l, x, o2o)?;
            let cap = GPU_SITE_SLOTS[l].min(h * w);
            let Some((sites, recs, field)) = cls.detect_class_sites(&ClassSites { conf: pre_conf, cap })?
            else {
                return Ok(None);
            };
            let Some(h0) = rep_conv_sites(&bx.conv0, x, &field, true)? else { return Ok(None) };
            let Some(h1) = rep_conv_sites(&bx.conv1, &h0, &sites, false)? else { return Ok(None) };
            let h1_4d = h1.reshape([b, h1.dims()[1], 1, cap])?;
            parts.push((
                bx.out.forward(&h1_4d)?.reshape([b, 4 * rm, cap])?,
                sites,
                recs,
                w,
                lv.stride as f32,
                start,
            ));
            ious.push(iou_conv.forward(&h1_4d)?.reshape([b, 1, cap])?);
            classes.push(cls);
            start += h * w;
        }
        let refs: Vec<_> = parts.iter().map(|(r, s, c, w, st, a)| (r, s, c, *w, *st, *a)).collect();
        let (ious, classes): (Vec<_>, Vec<_>) = (ious.iter().collect(), classes.iter().collect());
        let stats_mask = (u32::from(wants.moments()) * folo_gpu::DETECT_STATS_MOMENTS)
            | (u32::from(wants.ent) * folo_gpu::DETECT_STATS_ENTROPY);
        if stats_mask != 0
            && let Some(records) = folo_gpu::detect_decode_sites_with_iou_stats(
                &refs, &ious, &classes, rm, conf, alpha, stats_mask,
            )?
        {
            return Ok(Some(vec![records]));
        }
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
        let feats = feats.map_or_else(|| self.forward_features(x), Ok)?;
        let frefs = [&feats[0], &feats[1], &feats[2]];
        let mode = self.head_mode;
        let (box_raw, cls_raw, iou_raw) = match mode {
            HeadMode::O2o => self
                .head
                .forward_o2o(frefs, None)?
                .ok_or_else(|| Error::Invalid(format!("{} has no one-to-one head branch", self.arch())))?,
            HeadMode::O2m => self.head.forward(frefs)?,
        };
        let out_v2 = self.make_head_output(box_raw, cls_raw, iou_raw, mode, None, self.anchors(h, w));
        if out_v2.iou_raw.is_some() {
            return dense_candidates_from_v2_iou(&out_v2, nms, DEFAULT_IOU_FUSION_ALPHA);
        }
        dense_candidates_from_head(out_v2.into_head_output(), x.device(), nms, true)
    }

    fn sites_on_device(
        &self,
        feats: &[Tensor; 3],
        o2o: bool,
        conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let strides = [self.head.levels[0].stride, self.head.levels[1].stride, self.head.levels[2].stride];
        run_gpu_sites_levels(
            feats,
            strides,
            self.head.reg_max,
            conf,
            wants,
            bins,
            |l, x| Ok((self.head.forward_cls_level(l, x, o2o)?, &self.head.levels[l].box_branch.out)),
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
    let (aux, decoded) = if let Some((decoded, _, stats_raw)) =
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

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad};
    use folo_nn::Module;

    use super::super::config::FoloV2Config;
    use super::super::iou::DEFAULT_IOU_FUSION_ALPHA;
    use super::super::{FoloV2Model, HeadMode};
    use crate::nms::{Detection, NmsConfig};

    fn det_bits(d: &[Detection]) -> Vec<(u32, u32, [u32; 4])> {
        d.iter().map(|x| (x.class, x.score.to_bits(), x.bbox.to_array().map(f32::to_bits))).collect()
    }

    fn run_lazy(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
        m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
    }

    fn make_fdr1_mhc_v2(mode: HeadMode, iou_head: bool, seed: u64) -> FoloV2Model {
        let mut rng = Rng::seed(seed);
        let mut m = FoloV2Model::with_rng(
            FoloV2Config::new("n", 5)
                .unwrap()
                .with_head(mode)
                .with_iou_head(iou_head)
                .with_fdr_loops(1)
                .with_mhc_neck(true),
            &mut rng,
        )
        .unwrap();
        {
            let _g = no_grad();
            for t in m.named_tensors() {
                let n = t.tensor.numel();
                let v = if t.name.ends_with("running_mean") {
                    Some(Tensor::rand_uniform([n], -0.2, 0.2, &mut rng))
                } else if t.name.ends_with("running_var") {
                    Some(Tensor::rand_uniform([n], 0.5, 1.5, &mut rng))
                } else if (t.name.contains("head.cls.") || t.name.contains("head.o2o."))
                    && t.name.ends_with(".out.bias")
                {
                    Some(t.tensor.zeros_like().unwrap().add_scalar(-1.0).unwrap())
                } else if t.name.contains("head.fdr.")
                    && (t.name.ends_with(".weight")
                        || t.name.ends_with(".bias")
                        || t.name.ends_with(".step_gamma"))
                {
                    Some(Tensor::rand_uniform(t.tensor.shape().clone(), -0.15, 0.15, &mut rng))
                } else if t.name.contains("neck.mhc_mix.")
                    && (t.name.ends_with(".weight")
                        || t.name.ends_with(".bias")
                        || t.name.ends_with("mix_logits"))
                {
                    Some(Tensor::rand_uniform(t.tensor.shape().clone(), -0.25, 0.25, &mut rng))
                } else {
                    None
                };
                if let Some(src) = v {
                    t.tensor.copy_from(&src).unwrap();
                }
            }
        }
        m.eval();
        m.fuse().unwrap();
        m
    }

    #[test]
    fn lazy_fdr1_mhc_matches_dense_cpu_and_gpu_o2m_o2o_iou() {
        let x_cpu = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(955));
        let nms = NmsConfig { conf: 0.25, iou: 1.0, max_det: 300, ..NmsConfig::default() };
        let assert_close_dets = |a: &[Detection], b: &[Detection], tol: f32, tag: &str| {
            assert_eq!(a.len(), b.len(), "{tag}: len {} != {}", a.len(), b.len());
            for (da, db) in a.iter().zip(b) {
                assert_eq!(da.class, db.class, "{tag}: class mismatch");
                assert!((da.score - db.score).abs() < tol, "{tag}: score {} vs {}", da.score, db.score);
                for (ca, cb) in da.bbox.to_array().iter().zip(db.bbox.to_array()) {
                    assert!((ca - cb).abs() < tol * 20.0, "{tag}: box {ca} vs {cb}");
                }
            }
        };
        for mode in [HeadMode::O2m, HeadMode::O2o] {
            for iou_head in [false, true] {
                let m = make_fdr1_mhc_v2(
                    mode,
                    iou_head,
                    960 + (mode == HeadMode::O2o) as u64 * 2 + iou_head as u64,
                );
                assert!(m.candidates_first_applies(Device::Cpu, &nms));
                let _g = no_grad();
                let alpha = if iou_head { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
                let dense = m.forward(&x_cpu).unwrap().detections(&nms, alpha).unwrap();
                let lazy = run_lazy(&m, &x_cpu, &nms);
                for (bi, (d, l)) in dense.iter().zip(&lazy).enumerate() {
                    assert_close_dets(l, d, 1e-4, &format!("cpu {mode:?} iou={iou_head} img={bi}"));
                }
            }
        }
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };
        let x_gpu = x_cpu.to_device(dev).unwrap();
        for mode in [HeadMode::O2m, HeadMode::O2o] {
            for iou_head in [false, true] {
                let mut m = make_fdr1_mhc_v2(
                    mode,
                    iou_head,
                    970 + (mode == HeadMode::O2o) as u64 * 2 + iou_head as u64,
                );
                m.to_device(dev).unwrap();
                assert!(m.candidates_first_applies(dev, &nms));
                m.set_forward_plans(true);
                let _g = no_grad();
                let alpha = if iou_head { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
                let dense = m.forward(&x_gpu).unwrap().detections(&nms, alpha).unwrap();
                let before = m.plan_replays();
                let first = run_lazy(&m, &x_gpu, &nms);
                for _ in 0..3 {
                    let next = run_lazy(&m, &x_gpu, &nms);
                    assert!(first.iter().zip(&next).all(|(a, b)| det_bits(a) == det_bits(b)));
                }
                assert!(m.plan_replays() - before >= 2, "plan refused: {:?}", m.plan_refusal());
                assert!(m.plan_refusal().is_none(), "unexpected plan refusal: {:?}", m.plan_refusal());
                for (bi, (d, l)) in dense.iter().zip(&first).enumerate() {
                    assert_close_dets(l, d, 1e-4, &format!("gpu f32 {mode:?} iou={iou_head} img={bi}"));
                }
            }
        }
        if ctx.caps().shader_f16 {
            let mut m16 = make_fdr1_mhc_v2(HeadMode::O2m, true, 980);
            m16.to_device(dev).unwrap();
            m16.to_dtype(DType::F16).unwrap();
            m16.set_forward_plans(true);
            let x16 = x_gpu.to_dtype(DType::F16).unwrap();
            let _g = no_grad();
            let dense = m16.forward(&x16).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let before = m16.plan_replays();
            let first = run_lazy(&m16, &x16, &nms);
            for _ in 0..3 {
                let next = run_lazy(&m16, &x16, &nms);
                assert!(first.iter().zip(&next).all(|(a, b)| det_bits(a) == det_bits(b)));
            }
            assert!(m16.plan_replays() - before >= 2, "f16 plan refused: {:?}", m16.plan_refusal());
            for (bi, (d, l)) in dense.iter().zip(&first).enumerate() {
                assert_close_dets(l, d, 2e-3, &format!("gpu f16 o2m iou img={bi}"));
            }
        }
    }

    #[test]
    fn lazy_fdr1_stride2_iou_out_errors_and_zero_conf_iou_underflow_matches_dense() {
        let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(990));
        // 1. Stride-2 `iou_out` without `iou_delta` (both 1-channel `[B,1,H/2,W/2]` and matching-numel
        //    4-channel `[B,4,H/2,W/2]`) must return Err on CPU and GPU dense fallback, never panic/flatten.
        let nms0 =
            NmsConfig { conf: 0.0, conf_inclusive: true, iou: 1.0, max_det: 100, ..NmsConfig::default() };
        let nms_pos =
            NmsConfig { conf: 0.01, conf_inclusive: false, iou: 1.0, max_det: 100, ..NmsConfig::default() };
        let gpu_dev = folo_gpu::init().ok();
        let x_gpu = gpu_dev.map(|d| x.to_device(d).unwrap());
        for out_ch in [1usize, 4usize] {
            let mut m = make_fdr1_mhc_v2(HeadMode::O2m, true, 991 + out_ch as u64);
            let c_box = m.head.levels[0].box_branch.conv1.out_channels;
            m.head.fdr.as_mut().unwrap().iou_delta = None;
            m.head.levels[0].box_branch.iou_out = Some(folo_nn::Conv2d::new(
                folo_nn::Conv2dConfig::new(c_box, out_ch, 1).stride(2),
                &mut Rng::seed(993 + out_ch as u64),
            ));
            let _g = no_grad();
            assert!(
                m.predict_candidates(&x, &nms0).is_err()
                    && m.predict_candidates(&x, &nms_pos).is_err()
                    && m.forward(&x).is_err(),
                "cpu stride-2 out_ch={out_ch} iou_out should return Err"
            );
            if let (Some(dev), Some(xg)) = (gpu_dev, x_gpu.as_ref()) {
                m.to_device(dev).unwrap();
                assert!(
                    m.predict_candidates_gpu(xg, &nms0).is_err()
                        && m.predict_candidates_gpu(xg, &nms_pos).is_err()
                        && m.forward(xg).is_err(),
                    "gpu stride-2 out_ch={out_ch} iou_out should return Err before flattening"
                );
                if m.candidates_first_applies(dev, &nms_pos) {
                    assert!(m.predict_candidates(xg, &nms_pos).is_err());
                }
            }
        }

        // 2. O2m + has_iou + conf == 0.0 && conf_inclusive:
        //    (a) Exact zero underflow (`iou=-200`, raw winner=1, classes=[0]) -> dense ties all at 0.0 (class 0).
        //    (b) Nonzero subnormal tie (`iou=-103`, logits=[-2,-2,1,2,-2], classes=[2], per_class_conf={2:0},
        //        max_det=1) on BOTH FDR1 and non-FDR IoU CPU lazy branches -> lowest tied class 2 wins!
        let set_const_head = |m: &mut FoloV2Model, cls_b: [f32; 5], iou_b: f32| {
            let _g = no_grad();
            if let Some(fdr) = m.head.fdr.as_mut() {
                fdr.cls_delta.weight.fill_assign(0.0).unwrap();
                if let Some(b) = &fdr.cls_delta.bias {
                    b.fill_assign(0.0).unwrap();
                }
                if let Some(id) = &fdr.iou_delta {
                    id.weight.fill_assign(0.0).unwrap();
                    if let Some(b) = &id.bias {
                        b.fill_assign(0.0).unwrap();
                    }
                }
            }
            let cb = Tensor::from_vec(cls_b.to_vec(), [5]).unwrap();
            for lv in &m.head.levels {
                lv.cls_branch.out.weight.fill_assign(0.0).unwrap();
                lv.cls_branch.out.bias.as_ref().unwrap().copy_from(&cb).unwrap();
                let io = lv.box_branch.iou_out.as_ref().unwrap();
                io.weight.fill_assign(0.0).unwrap();
                io.bias.as_ref().unwrap().fill_assign(iou_b).unwrap();
            }
        };
        let mut m_zero = make_fdr1_mhc_v2(HeadMode::O2m, true, 992);
        set_const_head(&mut m_zero, [-2.0, 2.0, -2.0, -2.0, -2.0], -200.0);
        let nms_zero = NmsConfig {
            conf: 0.0,
            conf_inclusive: true,
            iou: 1.0,
            max_det: 1000,
            classes: Some(vec![0]),
            ..NmsConfig::default()
        };
        let assert_exact_cls_score_close_box = |lazy: &[Detection], dense: &[Detection], tag: &str| {
            assert_eq!(lazy.len(), dense.len(), "{tag}: len {} != {}", lazy.len(), dense.len());
            for (dl, dd) in lazy.iter().zip(dense) {
                assert_eq!((dl.class, dl.score.to_bits()), (dd.class, dd.score.to_bits()), "{tag}");
                for (ca, cb) in dl.bbox.to_array().iter().zip(dd.bbox.to_array()) {
                    assert!((ca - cb).abs() < 1e-4, "{tag}: box {ca} vs {cb}");
                }
            }
        };
        {
            let _g = no_grad();
            let dense = m_zero.forward(&x).unwrap().detections(&nms_zero, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let lazy = run_lazy(&m_zero, &x, &nms_zero);
            assert!(!dense[0].is_empty() && dense[0].iter().all(|d| d.class == 0 && d.score == 0.0));
            assert_exact_cls_score_close_box(&lazy[0], &dense[0], "zero_underflow");
        }

        let nms_sub_zero = NmsConfig {
            conf: 0.0,
            conf_inclusive: true,
            iou: 1.0,
            max_det: 1,
            classes: Some(vec![2]),
            per_class_conf: Some(std::collections::BTreeMap::from([(2u32, 0.0f32)])),
            ..NmsConfig::default()
        };
        let nms_sub_pos = NmsConfig {
            conf: 1e-24,
            conf_inclusive: false,
            iou: 1.0,
            max_det: 1,
            classes: Some(vec![2]),
            ..NmsConfig::default()
        };
        let mut m_fdr_sub = make_fdr1_mhc_v2(HeadMode::O2m, true, 996);
        set_const_head(&mut m_fdr_sub, [-2.0, -2.0, 1.0, 2.0, -2.0], -103.0);
        let mut m_plain_sub = FoloV2Model::with_rng(
            FoloV2Config::new("n", 5).unwrap().with_head(HeadMode::O2m).with_iou_head(true),
            &mut Rng::seed(997),
        )
        .unwrap();
        m_plain_sub.eval();
        m_plain_sub.fuse().unwrap();
        set_const_head(&mut m_plain_sub, [-2.0, -2.0, 1.0, 2.0, -2.0], -103.0);
        for (tag, m) in [("fdr1", &m_fdr_sub), ("plain_iou", &m_plain_sub)] {
            for (cname, cfg) in [("zero", &nms_sub_zero), ("pos_1e-24", &nms_sub_pos)] {
                let _g = no_grad();
                let dense = m.forward(&x).unwrap().detections(cfg, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                let lazy = run_lazy(m, &x, cfg);
                assert_eq!(dense[0].len(), 1, "{tag}/{cname}: expected 1 subnormal-tied class-2 det");
                assert!(
                    dense[0][0].class == 2 && dense[0][0].score > 0.0,
                    "{tag}/{cname}: {:?}",
                    dense[0][0]
                );
                assert_exact_cls_score_close_box(&lazy[0], &dense[0], &format!("{tag}/{cname}"));
            }
        }

        // (c) Normal-score fused rounding tie (`cls=[0.0, 2e-7, ...]`, `iou=0.0`, `conf=0.25`):
        //     `sigmoid(0.0) < sigmoid(2e-7)`, yet both fused scores round to exact `0.5` -> class 0 wins.
        let nms_norm_tie = NmsConfig {
            conf: 0.25,
            conf_inclusive: false,
            iou: 1.0,
            max_det: 1,
            classes: Some(vec![0]),
            ..NmsConfig::default()
        };
        set_const_head(&mut m_fdr_sub, [0.0, 2e-7, -2.0, -2.0, -2.0], 0.0);
        set_const_head(&mut m_plain_sub, [0.0, 2e-7, -2.0, -2.0, -2.0], 0.0);
        for (tag, m) in [("fdr1_norm_tie", &m_fdr_sub), ("plain_norm_tie", &m_plain_sub)] {
            let _g = no_grad();
            let dense = m.forward(&x).unwrap().detections(&nms_norm_tie, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let lazy = run_lazy(m, &x, &nms_norm_tie);
            assert_eq!(dense[0].len(), 1, "{tag}: expected 1 normal-score rounding-tied class-0 det");
            assert_eq!((dense[0][0].class, dense[0][0].score), (0, 0.5), "{tag}");
            assert_exact_cls_score_close_box(&lazy[0], &dense[0], tag);
        }
    }
}
