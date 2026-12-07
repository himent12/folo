//! Candidate-first prediction on a GPU for [`FoloV2Model`] (`LazyAlignHead`, docs/MODEL.md §9.5):
//! per level the class branch (`ClsBranchV2` for `o2m`, or `O2oClsLevel` with `PeakSuppress` for `o2o`) runs
//! densely, a class pass lists above-threshold sites and their `3×3` receptive fields on the device, the fused
//! `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at surviving sites via [`Tensor::conv2d_act_sites`],
//! and one decode emits the candidate record buffer (plus optional DFL stats) in a single recorded
//! [`folo_gpu::ForwardPlans`] replay when plans are enabled.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use folo_core::{ClassSites, DType, Tensor, no_grad};
use folo_nn::{Activation, Conv2d, ConvBnAct, Error, Forward, Result};

use super::blocks::{FoloBlock, WsQARepConv3x3};
use super::head::ClsBranchV2;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, fuse_one_cls_iou, iou_pre_conf};
use super::{FoloV2Model, HeadMode, HeadOutputV2};
use crate::model::lazy_gpu::{
    GPU_SITE_SLOTS, SitePart, dense_candidates_from_head, device_bins, run_gpu_candidates_plan,
    run_gpu_sites_levels,
};
use crate::model::predict::{
    DflWants, bin_precision_from_moments, candidates_of_records, dfl_stats_channels, dfl_stats_with,
    entropy_from_stats, precision_from_moments,
};
use crate::model::quant::cache::FnvHasher;
use crate::model::{HeadOutput, ImageCandidates, each_tensor};
use crate::nms::{Candidate, NmsConfig, class_allowed};

/// Plan tag distinguishing candidate-first GPU plans with `iou_out` from dense (`0`) and plain site (`1`) plans.
const SITES_IOU_PLAN: u64 = 2;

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
        if self.head.has_iou_head {
            return self.predict_candidates_gpu_iou(x, h, w, o2o, wants, want_strides, cand_conf, nms);
        }
        run_gpu_candidates_plan(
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
            |feats, bins| self.sites_on_device(feats, o2o, cand_conf, wants, bins),
            |feats| self.dense_candidates_gpu(x, feats, nms, h, w),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_candidates_gpu_iou(
        &self,
        x: &Tensor,
        h: usize,
        w: usize,
        o2o: bool,
        wants: DflWants,
        want_strides: bool,
        cand_conf: f32,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        let alpha = DEFAULT_IOU_FUSION_ALPHA;
        let pre_conf = iou_pre_conf(cand_conf, alpha);
        let rm = self.head.reg_max;
        let bins = wants.moments().then(|| device_bins(x.device(), rm)).transpose()?;
        let tensors = |f: &mut dyn FnMut(&Tensor)| {
            each_tensor(self, f);
            bins.iter().for_each(&mut *f);
        };
        let [s3, s4, s5] = GPU_SITE_SLOTS.map(|s| s as u64);
        let stats_bits = (wants.moments() as u64) | ((wants.ent as u64) << 1);
        let key = [
            SITES_IOU_PLAN,
            o2o as u64,
            stats_bits,
            pre_conf.to_bits() as u64,
            s3,
            s4,
            s5,
            self.plan_signature(),
        ];
        let mut unsited = None;
        let out = self.plans.run(&key, x, &tensors, |x| {
            let feats = self.forward_features(x)?;
            let out = self.sites_on_device_iou(&feats, o2o, pre_conf, wants, bins.as_ref())?;
            if out.is_none() {
                unsited = Some(feats);
            }
            Ok::<_, Error>(out.unwrap_or_default())
        })?;
        if out.is_empty() {
            return self.dense_candidates_gpu(x, unsited, nms, h, w);
        }
        let (cands, fits) =
            read_sites_with_iou(&out, self.strides(), h, w, self.head_mode, nms, alpha, wants, want_strides)?;
        if fits.iter().all(|&f| f) {
            return Ok(cands);
        }
        let dense = self.dense_candidates_gpu(x, None, nms, h, w)?;
        Ok(cands.into_iter().zip(fits).zip(dense).map(|((c, f), d)| if f { c } else { d }).collect())
    }

    fn sites_on_device_iou(
        &self,
        feats: &[Tensor; 3],
        o2o: bool,
        pre_conf: f32,
        wants: DflWants,
        bins: Option<&Tensor>,
    ) -> Result<Option<Vec<Tensor>>> {
        let o2o_levels = o2o.then_some(self.head.o2o_cls.as_deref()).flatten();
        let b = feats[0].dims()[0];
        let rm = self.head.reg_max;
        let mut parts: Vec<SitePart> = Vec::with_capacity(3);
        let mut ious: Vec<Tensor> = Vec::with_capacity(3);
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
            start += h * w;
        }
        let refs: Vec<_> = parts.iter().map(|(r, s, c, w, st, a)| (r, s, c, *w, *st, *a)).collect();
        let Some(recs_out) = Tensor::detect_decode_sites(&refs, rm)? else { return Ok(None) };
        let mut u32_parts: Vec<&Tensor> = Vec::with_capacity(1 + parts.len());
        u32_parts.push(&recs_out);
        u32_parts.extend(parts.iter().map(|p| &p.1));
        let packed_u32 = Tensor::cat(&u32_parts, 1)?;
        let iou_refs: Vec<&Tensor> = ious.iter().collect();
        let iou_all = Tensor::cat(&iou_refs, 2)?.to_dtype(DType::F32)?; // [B, 1, Σ cap]
        let aux_f32 = if wants.any_stats() {
            let raws: Vec<&Tensor> = parts.iter().map(|p| &p.0).collect();
            let stats = dfl_stats_with(&Tensor::cat(&raws, 2)?, rm, bins, wants.moments(), wants.ent)?;
            Tensor::cat(&[&iou_all, &stats], 1)? // [B, 1 + ch_stats, Σ cap]
        } else {
            iou_all
        };
        Ok(Some(vec![packed_u32, aux_f32]))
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

/// Unpack GPU candidate-first records alongside per-site `iou_out` logits (and optional DFL stats) in a
/// single batched GPU download, fusing `p_cls^(1 - alpha) * sigmoid(iou_logit)^alpha` and filtering by
/// post-fusion confidence.
#[allow(clippy::too_many_arguments)]
fn read_sites_with_iou(
    out: &[Tensor],
    strides: [u32; 3],
    h: usize,
    w: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    alpha: f32,
    wants: DflWants,
    want_strides: bool,
) -> Result<(Vec<ImageCandidates>, Vec<bool>)> {
    let mut start = 0usize;
    let layout: Vec<(usize, f32, usize)> = strides
        .iter()
        .enumerate()
        .map(|(l, &stride)| {
            let at = start;
            let st = stride as usize;
            let hw = (h / st) * (w / st);
            start += hw;
            (GPU_SITE_SLOTS[l].min(hw), stride as f32, at)
        })
        .collect();
    let cols: usize = layout.iter().map(|l| l.0).sum();
    let total_words = out[0].dims()[1];
    let site_words: usize = layout.iter().map(|l| 1 + l.0).sum();
    let rec_words = total_words - site_words;
    let (v, f32_host) = if out[0].device() == out[1].device()
        && let Some(ctx) = folo_gpu::context_for(out[0].device())
    {
        let mut host = folo_gpu::download_many(&ctx, &[&out[0], &out[1]])?;
        let aux_raw = host.pop().expect("iou_and_stats").to_vec::<f32>()?;
        let recs_raw = host.pop().expect("records").to_vec::<u32>()?;
        (recs_raw, aux_raw)
    } else {
        (out[0].to_vec::<u32>()?, out[1].to_vec::<f32>()?)
    };
    let ch_stats = if wants.any_stats() { dfl_stats_channels(wants.moments(), wants.ent) } else { 0 };
    let ch_total = 1 + ch_stats;
    let b = out[0].dims()[0];
    let min_conf = nms.min_conf();
    let mut cands = Vec::with_capacity(b);
    let mut fits = Vec::with_capacity(b);
    for (i, row) in v.chunks_exact(total_words).enumerate() {
        let rec = &row[..rec_words];
        let n = (rec[0] as usize).min((rec_words - 2) / 7);
        let fit = rec[1] == 0;
        fits.push(fit);
        if !fit {
            cands.push(ImageCandidates::empty(wants, want_strides));
            continue;
        }
        let raw_list = candidates_of_records(&rec[2..2 + 7 * n]);
        if raw_list.is_empty() {
            cands.push(ImageCandidates::empty(wants, want_strides));
            continue;
        }
        let mut at = HashMap::with_capacity(raw_list.len());
        let mut col0 = 0usize;
        let mut off = rec_words;
        for &(cap, stride, lv_start) in &layout {
            let srow = &row[off..off + 1 + cap];
            for (k, &px) in srow[1..].iter().take((srow[0] as usize).min(cap)).enumerate() {
                at.insert(lv_start as u32 + px, (col0 + k, stride));
            }
            col0 += cap;
            off += 1 + cap;
        }
        let img_f32 = &f32_host[i * ch_total * cols..(i + 1) * ch_total * cols];
        let iou_row = &img_f32[..cols];
        let stats_slice = &img_f32[cols..];
        let mut img_cands = ImageCandidates::with_capacity(raw_list.len(), wants, want_strides);
        for mut c in raw_list {
            let (col, stride) = at
                .get(&c.anchor)
                .copied()
                .ok_or_else(|| Error::Invalid(format!("candidate anchor {} is in no site list", c.anchor)))?;
            let (fused, p_iou) = fuse_one_cls_iou(c.score, iou_row[col], alpha);
            let class = if p_iou == 0.0 { 0 } else { c.class };
            let passes = match mode {
                HeadMode::O2m => {
                    class_allowed(nms, class) && nms.score_passes(fused, nms.candidate_conf_for_class(class))
                }
                HeadMode::O2o => nms.score_passes(fused, min_conf),
            };
            if !passes {
                continue;
            }
            c.score = fused;
            c.class = class;
            let p = wants.side.then(|| precision_from_moments(stats_slice, cols, col, stride));
            let bp = wants.bin.then(|| bin_precision_from_moments(stats_slice, cols, col));
            let ent = wants.ent.then(|| entropy_from_stats(stats_slice, cols, col, wants.moments()));
            img_cands.push_cand(c, p, bp, ent, stride);
        }
        cands.push(img_cands);
    }
    Ok((cands, fits))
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
                let first = row[0];
                if first.is_nan() {
                    continue;
                }
                let (mut bc, mut bs) = (0usize, first);
                for (c, &s) in row.iter().enumerate().skip(1) {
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
