//! `LazyAlignHead`: FOLO v2 decoupled detection head.
//!
//! - **DW-free dense `ClsBranchV2`**: `[Conv1×1 align] + WS-QARepConv3x3(c_cls → c_cls) + Conv1×1(nc)`.
//! - **Aligned compact `BoxBranchV2`**: `2 × WS-QARepConv3x3(c_box) + Conv1×1(4·reg_max = 64)` (`% 16 == 0`),
//!   plus an opt-in **separate `iou_out: Conv1×1(c_box → 1)`** localization-quality head (runs lazily on
//!   surviving candidates only, keeping `box.out` strictly 64-channel aligned).
//! - **`PeakSuppress` `o2o` spatial competition gate**: exact local `3×3` peak preservation with content-
//!   adaptive lateral inhibition (`Z_o2o <= Z`), sharing `BoxBranchV2` between `o2m` and `o2o`.

mod branches;

use folo_core::{Tensor, is_grad_enabled, with_no_grad};
use folo_nn::{Error, Forward, Module, Result, init};
use rayon::prelude::*;

use crate::model::blocks::{Fuse, Init};
use crate::model::head::LEVELS;
use crate::model::init::LayerInit;

use super::config::MAL_CLS_BIAS_PRIOR;
use super::fdr::LoopedFdrHead;

pub use branches::{BoxBranchV2, ClsBranchV2, CrossKdFeatures, HeadLevelV2, O2oClsLevel, PeakSuppress};

/// FOLO v2 decoupled detection head (`LazyAlignHead`).
pub struct LazyAlignHead {
    /// Per-level `o2m` box and class branches (`p3`, `p4`, `p5`).
    pub levels: Vec<HeadLevelV2>,
    /// Optional `o2o` classification branches with [`PeakSuppress`] (sharing `box_branch` with `o2m`).
    pub o2o_cls: Option<Vec<O2oClsLevel>>,
    /// Box branch hidden width (`32` on `n`/`s`).
    pub c_box: usize,
    /// Class branch hidden width (`64` on `n`/`s`).
    pub c_cls: usize,
    /// DFL bins per side (`16`).
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
    /// Whether the opt-in separate `iou_out` branch is present.
    pub has_iou_head: bool,
    /// Whether `o2o` detaches its feature inputs during training (default `true`; progressive un-detach sets `false`).
    pub o2o_detach: bool,
    /// Whether `cls.out.bias` uses the MAL prior (`-4.595`) instead of the plain-BCE prior.
    pub mal_bias_prior: bool,
    /// Optional weight-shared Looped Fine-Grained Distribution Refinement adapter (`head.fdr.*`).
    pub fdr: Option<LoopedFdrHead>,
}

/// Combined raw outputs returned by [`LazyAlignHead::forward_with_cross_features_and_aux`].
pub type CrossHeadAuxOutputs = (Tensor, Tensor, Option<Tensor>, Vec<Tensor>, CrossKdFeatures);

impl LazyAlignHead {
    /// Construct a `LazyAlignHead` for P3/P4/P5 input channels `in_channels`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: [usize; 3],
        strides: [u32; 3],
        c_box: usize,
        c_cls: usize,
        num_classes: usize,
        reg_max: usize,
        o2o: bool,
        iou_head: bool,
        mal_bias_prior: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::build(
            in_channels,
            strides,
            c_box,
            c_cls,
            num_classes,
            reg_max,
            o2o,
            iou_head,
            mal_bias_prior,
            &mut init_ctx.layers(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        in_channels: [usize; 3],
        strides: [u32; 3],
        c_box: usize,
        c_cls: usize,
        num_classes: usize,
        reg_max: usize,
        o2o: bool,
        iou_head: bool,
        mal_bias_prior: bool,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        let levels = in_channels
            .iter()
            .zip(&strides)
            .map(|(&c, &s)| HeadLevelV2::new(c, s, c_box, c_cls, num_classes, reg_max, iou_head, init_ctx))
            .collect();
        let o2o_cls = o2o.then(|| {
            in_channels.iter().map(|&c| O2oClsLevel::new(c, c_cls, num_classes, init_ctx)).collect()
        });
        let head = LazyAlignHead {
            levels,
            o2o_cls,
            c_box,
            c_cls,
            reg_max,
            num_classes,
            has_iou_head: iou_head,
            o2o_detach: true,
            mal_bias_prior,
            fdr: None,
        };
        head.reset_priors()?;
        Ok(head)
    }

    /// Attach a weight-shared [`LoopedFdrHead`] with `loops >= 1` refinement iterations (`0` is a no-op).
    pub fn with_fdr(self, loops: usize, init_ctx: &mut Init) -> Result<Self> {
        self.with_fdr_cls_ctx(loops, false, init_ctx)
    }

    /// Attach a weight-shared [`LoopedFdrHead`] with `loops >= 1` and optional classification-feature context.
    pub fn with_fdr_cls_ctx(self, loops: usize, fdr_cls_ctx: bool, init_ctx: &mut Init) -> Result<Self> {
        self.build_fdr(loops, fdr_cls_ctx, &mut init_ctx.layers())
    }

    pub(super) fn build_fdr(
        mut self,
        loops: usize,
        fdr_cls_ctx: bool,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        if loops > 0 {
            self.fdr = Some(LoopedFdrHead::build(
                self.c_box,
                self.c_cls,
                self.reg_max,
                self.num_classes,
                loops,
                self.has_iou_head,
                fdr_cls_ctx,
                init_ctx,
            )?);
        }
        Ok(self)
    }

    fn cls_prior(&self, stride: u32) -> f32 {
        if self.mal_bias_prior { MAL_CLS_BIAS_PRIOR } else { init::cls_bias_prior(self.num_classes, stride) }
    }

    /// Write output bias priors: `box.out.bias = 2.0`, `iou_out.bias = 0.0`, and either
    /// [`MAL_CLS_BIAS_PRIOR`] (when `mal_bias_prior`) or FOLO v1's per-level `cls_bias_prior`.
    pub fn reset_priors(&self) -> Result<()> {
        let set_b = |b: Option<&Tensor>, v: f32| b.map(|t| init::constant_(t, v)).transpose().map(|_| ());
        for l in &self.levels {
            set_b(l.box_branch.out.bias.as_ref(), init::BOX_BIAS_PRIOR)?;
            set_b(l.box_branch.iou_out.as_ref().and_then(|iou| iou.bias.as_ref()), 0.0)?;
            set_b(l.cls_branch.out.bias.as_ref(), self.cls_prior(l.stride))?;
        }
        if let Some(o2o) = &self.o2o_cls {
            for (ol, l) in o2o.iter().zip(&self.levels) {
                set_b(ol.cls_branch.out.bias.as_ref(), self.cls_prior(l.stride))?;
            }
        }
        Ok(())
    }

    fn flatten_4d(t: &Tensor, want: [usize; 4], name: &str) -> Result<Tensor> {
        if t.dims() != want {
            return Err(Error::Invalid(format!(
                "LazyAlignHead: {name} expected shape {want:?}, got {:?}",
                t.dims()
            )));
        }
        Ok(t.reshape([want[0], want[1], want[2] * want[3]])?)
    }

    fn run_box_level(
        &self,
        i: usize,
        x: &Tensor,
        with_iou: bool,
        feat_cls: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, _, h, w) = x.dims4()?;
        let (bx, iou) = if let Some(fdr) = &self.fdr {
            let (bx0, iou0, feat_box) = self.levels[i].box_branch.forward_box_iou_with_feat(x)?;
            let iou0 = if with_iou { iou0 } else { None };
            fdr.refine_box_only_with_cls_feat(&feat_box, feat_cls, bx0, iou0)?
        } else if with_iou {
            self.levels[i].box_branch.forward_box_iou(x)?
        } else {
            (self.levels[i].box_branch.forward_box_only(x)?, None)
        };
        Ok((
            Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?,
            iou.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?,
        ))
    }

    fn cat_box_iou(
        &self,
        box_outs: Vec<(Tensor, Option<Tensor>)>,
        with_iou: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (boxes, ious): (Vec<_>, Vec<_>) = box_outs.into_iter().unzip();
        let box_raw = Tensor::cat(&boxes, 2)?;
        let iou_raw = if with_iou && self.has_iou_head {
            let ious: Vec<Tensor> = ious.into_iter().map(|t| t.expect("iou_out")).collect();
            Some(Tensor::cat(&ious, 2)?)
        } else {
            None
        };
        Ok((box_raw, iou_raw))
    }

    pub(super) fn forward_cls_level_with_feat(
        &self,
        l: usize,
        x: &Tensor,
        o2o: bool,
    ) -> Result<(Tensor, Tensor)> {
        match o2o.then_some(self.o2o_cls.as_deref()).flatten() {
            Some(ol) => ol[l].forward_o2o_cls_with_feat(x),
            None => self.levels[l].cls_branch.forward_with_feat(x),
        }
    }

    /// Compute one classification level and optionally return its features.
    pub(super) fn forward_cls_level_opt_feat(
        &self,
        l: usize,
        x: &Tensor,
        o2o: bool,
        want_feat: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if want_feat {
            let (c, f) = self.forward_cls_level_with_feat(l, x, o2o)?;
            Ok((c, Some(f)))
        } else {
            Ok((self.forward_cls_level(l, x, o2o)?, None))
        }
    }

    pub(super) fn forward_cls_level(&self, l: usize, x: &Tensor, o2o: bool) -> Result<Tensor> {
        match o2o.then_some(self.o2o_cls.as_deref()).flatten() {
            Some(ol) => ol[l].forward_o2o_cls(x),
            None => self.levels[l].cls_branch.forward(x),
        }
    }

    fn run_levels<T: Send>(cpu_eval: bool, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
        if cpu_eval {
            (0..3).into_par_iter().map(|i| with_no_grad(|| f(i))).collect()
        } else {
            (0..3).map(f).collect()
        }
    }

    fn run_box_cls_levels<B: Send, C: Send>(
        cpu_eval: bool,
        run_box: impl Fn(usize) -> Result<B> + Sync,
        run_cls: impl Fn(usize) -> Result<C> + Sync,
    ) -> Result<(Vec<B>, Vec<C>)> {
        let (b, c) = if cpu_eval {
            let (rb, rc) = (&run_box, &run_cls);
            rayon::join(|| Self::run_levels(true, rb), || Self::run_levels(true, rc))
        } else {
            (Self::run_levels(false, run_box), Self::run_levels(false, run_cls))
        };
        Ok((b?, c?))
    }

    /// One-to-many raw outputs: `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A], iou_raw Option<[B, 1, A]>)`.
    pub fn forward(&self, feats: [&Tensor; 3]) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        if self.fdr.is_some() {
            let (bx, cx, ix, _) = self.forward_with_aux(feats, false)?;
            return Ok((bx, cx, ix));
        }
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.run_box_level(i, feats[i], true, None),
            |i| {
                let (b, _, h, w) = feats[i].dims4()?;
                Ok(self.levels[i].cls_branch.forward(feats[i])?.reshape([b, self.num_classes, h * w])?)
            },
        )?;
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        Ok((box_raw, Tensor::cat(&cls_outs, 2)?, iou_raw))
    }

    /// One-to-many raw outputs plus optional intermediate Looped-FDR box logits (`aux_box_raw`, length
    /// `fdr.loops` when `record_aux && self.fdr.is_some()`, else empty).
    pub fn forward_with_aux(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        let Some(fdr) = &self.fdr else {
            let (bx, cx, ix) = self.forward(feats)?;
            return Ok((bx, cx, ix, Vec::new()));
        };
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let want_cls_feat = fdr.cls_proj.is_some();
        let (box_res, cls_res) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.levels[i].box_branch.forward_box_iou_with_feat(feats[i]),
            |i| {
                if want_cls_feat {
                    let (cx0, fc) = self.levels[i].cls_branch.forward_with_feat(feats[i])?;
                    Ok((cx0, Some(fc)))
                } else {
                    Ok((self.levels[i].cls_branch.forward(feats[i])?, None))
                }
            },
        )?;
        let per_level = Self::run_levels(cpu_eval, |i| {
            let (b, _, h, w) = feats[i].dims4()?;
            let (bx0, iou0, feat_box) = &box_res[i];
            let (cx0, feat_cls) = &cls_res[i];
            let (bx, cx, ix, aux_lv) = fdr.refine_level_with_cls_feat(
                feat_box,
                feat_cls.as_ref(),
                bx0.clone(),
                cx0.clone(),
                iou0.clone(),
                record_aux,
            )?;
            let bx = Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?;
            let cx = Self::flatten_4d(&cx, [b, self.num_classes, h, w], "cls_logits")?;
            let ix = ix.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?;
            let aux_flat = aux_lv
                .into_iter()
                .map(|t| Self::flatten_4d(&t, [b, 4 * self.reg_max, h, w], "aux_box_logits"))
                .collect::<Result<Vec<_>>>()?;
            Ok(((bx, ix), cx, aux_flat))
        })?;
        let mut box_outs = Vec::with_capacity(3);
        let mut cls_outs = Vec::with_capacity(3);
        let mut aux_per_step: Vec<Vec<Tensor>> =
            (0..if record_aux { fdr.loops } else { 0 }).map(|_| Vec::with_capacity(3)).collect();
        for (bi, cx, aux_lv) in per_level {
            box_outs.push(bi);
            cls_outs.push(cx);
            for (k, t) in aux_lv.into_iter().enumerate() {
                aux_per_step[k].push(t);
            }
        }
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        let cls_raw = Tensor::cat(&cls_outs, 2)?;
        let aux_box_raw =
            aux_per_step.into_iter().map(|parts| Ok(Tensor::cat(&parts, 2)?)).collect::<Result<Vec<_>>>()?;
        Ok((box_raw, cls_raw, iou_raw, aux_box_raw))
    }

    /// One-to-many raw outputs plus [`CrossKdFeatures`] (`box.conv0` and `cls.align` outputs at all 3 levels)
    /// with zero redundant compute.
    pub fn forward_with_cross_features(
        &self,
        feats: [&Tensor; 3],
    ) -> Result<(Tensor, Tensor, Option<Tensor>, CrossKdFeatures)> {
        let (bx, cx, ix, _, cross) = self.forward_with_cross_features_and_aux(feats, false)?;
        Ok((bx, cx, ix, cross))
    }

    /// Like [`LazyAlignHead::forward_with_cross_features`], also returning intermediate Looped-FDR
    /// `aux_box_raw` logits when `record_aux && self.fdr.is_some()`.
    pub fn forward_with_cross_features_and_aux(
        &self,
        feats: [&Tensor; 3],
        record_aux: bool,
    ) -> Result<CrossHeadAuxOutputs> {
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_res, cls_res) = Self::run_box_cls_levels(
            cpu_eval,
            |i| self.levels[i].box_branch.forward_with_cross_and_box_feat(feats[i]),
            |i| self.levels[i].cls_branch.forward_with_cross_and_cls_feat(feats[i]),
        )?;
        let mut box_outs = Vec::with_capacity(3);
        let mut cls_outs = Vec::with_capacity(3);
        let mut box_mids = Vec::with_capacity(3);
        let mut cls_aligned = Vec::with_capacity(3);
        let n_aux = if record_aux { self.fdr.as_ref().map_or(0, |f| f.loops) } else { 0 };
        let mut aux_per_step: Vec<Vec<Tensor>> = (0..n_aux).map(|_| Vec::with_capacity(3)).collect();
        for (i, ((bx0, iou0, mid, feat_box), (cx0, aligned, feat_cls))) in
            box_res.into_iter().zip(cls_res).enumerate()
        {
            let (b, _, h, w) = feats[i].dims4()?;
            let (bx, cx, ix, aux_lv) = match &self.fdr {
                Some(fdr) => {
                    fdr.refine_level_with_cls_feat(&feat_box, Some(&feat_cls), bx0, cx0, iou0, record_aux)?
                }
                None => (bx0, cx0, iou0, Vec::new()),
            };
            box_outs.push((
                Self::flatten_4d(&bx, [b, 4 * self.reg_max, h, w], "box_logits")?,
                ix.map(|t| Self::flatten_4d(&t, [b, 1, h, w], "iou_logits")).transpose()?,
            ));
            cls_outs.push(Self::flatten_4d(&cx, [b, self.num_classes, h, w], "cls_logits")?);
            box_mids.push(mid);
            cls_aligned.push(aligned);
            for (k, t) in aux_lv.into_iter().enumerate() {
                aux_per_step[k].push(Self::flatten_4d(&t, [b, 4 * self.reg_max, h, w], "aux_box_logits")?);
            }
        }
        let (box_raw, iou_raw) = self.cat_box_iou(box_outs, true)?;
        let aux_box_raw =
            aux_per_step.into_iter().map(|parts| Ok(Tensor::cat(&parts, 2)?)).collect::<Result<Vec<_>>>()?;
        let cross = CrossKdFeatures {
            box_feats: box_mids.try_into().expect("3 box levels"),
            cls_feats: cls_aligned.try_into().expect("3 cls levels"),
        };
        Ok((box_raw, Tensor::cat(&cls_outs, 2)?, iou_raw, aux_box_raw, cross))
    }

    /// Run this head's frozen `o2m` tail (`box.conv1 -> box.out` and `cls.conv0 -> cls.out`) on a student's
    /// [`CrossKdFeatures`], returning `(box_raw [B, 4·reg_max, A], cls_raw [B, nc, A])`.
    ///
    /// Teacher weights are strictly detached (zero gradients on teacher parameters, no BN stat updates)
    /// while autograd gradients flow cleanly back into `feats.box_feats` and `feats.cls_feats`.
    pub fn forward_cross_tail(&self, feats: &CrossKdFeatures) -> Result<(Tensor, Tensor)> {
        let mut batch = None;
        for l in 0..3 {
            let bad = |msg: String| Error::Invalid(format!("LazyAlignHead::forward_cross_tail: {msg}"));
            let (bb, cb, hb, wb) = feats.box_feats[l]
                .dims4()
                .map_err(|_| bad(format!("box_feats[{l}] {:?} must be NCHW", feats.box_feats[l].dims())))?;
            let (bc, cc, hc, wc) = feats.cls_feats[l]
                .dims4()
                .map_err(|_| bad(format!("cls_feats[{l}] {:?} must be NCHW", feats.cls_feats[l].dims())))?;
            if cb != self.c_box || cc != self.c_cls {
                return Err(bad(format!(
                    "level {l} channels (box={cb}, cls={cc}) != teacher (c_box={}, c_cls={})",
                    self.c_box, self.c_cls
                )));
            }
            if (bb, hb, wb) != (bc, hc, wc) {
                return Err(bad(format!(
                    "level {l} box_feats ({bb}x{hb}x{wb}) and cls_feats ({bc}x{hc}x{wc}) spatial/batch mismatch"
                )));
            }
            if let Some(b0) = batch
                && b0 != bb
            {
                return Err(bad(format!("level {l} batch {bb} != level 0 batch {b0}")));
            }
            batch = Some(bb);
        }
        let cpu_eval =
            feats.box_feats.iter().chain(&feats.cls_feats).all(|x| x.device().is_cpu()) && !is_grad_enabled();
        let (box_outs, cls_outs) = Self::run_box_cls_levels(
            cpu_eval,
            |i| {
                let (b, _, h, w) = feats.box_feats[i].dims4()?;
                Ok(self.levels[i].box_branch.forward_tail_frozen(&feats.box_feats[i])?.reshape([
                    b,
                    4 * self.reg_max,
                    h * w,
                ])?)
            },
            |i| {
                let (b, _, h, w) = feats.cls_feats[i].dims4()?;
                Ok(self.levels[i].cls_branch.forward_tail_frozen(&feats.cls_feats[i])?.reshape([
                    b,
                    self.num_classes,
                    h * w,
                ])?)
            },
        )?;
        Ok((Tensor::cat(&box_outs, 2)?, Tensor::cat(&cls_outs, 2)?))
    }

    /// One-to-one raw outputs `(box_raw, cls_raw_o2o, iou_raw)` sharing `box_branch`.
    ///
    /// When `o2o_detach` is true and autograd is enabled, gradients stop strictly at the backbone/neck feature
    /// inputs `feats` while `box_branch` weights still receive `o2o` box+DFL gradients (running `box_branch` on
    /// the detached features). When `fdr_cls_ctx` is active, `o2o` recomputes `box_branch` + FDR with its own
    /// `o2o` class features (`head.o2o.*.cls.*`) instead of reusing `o2m`'s `shared_box`, keeping `box_branch`
    /// BN running stats updated only once per training batch. Otherwise `shared_box` is reused directly with zero
    /// redundant compute.
    pub fn forward_o2o(
        &self,
        feats: [&Tensor; 3],
        shared_box: Option<&Tensor>,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>)>> {
        let Some(o2o_levels) = &self.o2o_cls else { return Ok(None) };
        let detach_feats = self.o2o_detach && is_grad_enabled();
        let detached;
        let cls_feats = if detach_feats {
            detached = feats.map(Tensor::detach);
            [&detached[0], &detached[1], &detached[2]]
        } else {
            feats
        };
        let want_cls_ctx = self.fdr.as_ref().is_some_and(|f| f.cls_proj.is_some());
        let cpu_eval = feats.iter().all(|x| x.device().is_cpu()) && !is_grad_enabled();
        if shared_box.is_none() && cpu_eval && !want_cls_ctx {
            let run_o2o_cls = |i: usize| -> Result<Tensor> {
                let (b, _, h, w) = cls_feats[i].dims4()?;
                Ok(o2o_levels[i].forward_o2o_cls(cls_feats[i])?.reshape([b, self.num_classes, h * w])?)
            };
            let (box_outs, cls_parts) = rayon::join(
                || Self::run_levels(true, |i| self.run_box_level(i, cls_feats[i], true, None)),
                || Self::run_levels(true, run_o2o_cls),
            );
            let (box_raw, iou_raw) = self.cat_box_iou(box_outs?, true)?;
            return Ok(Some((box_raw, Tensor::cat(&cls_parts?, 2)?, iou_raw)));
        }
        let cls_res = Self::run_levels(cpu_eval, |i| -> Result<(Tensor, Option<Tensor>)> {
            let (b, _, h, w) = cls_feats[i].dims4()?;
            if want_cls_ctx {
                let (logits, feat) = o2o_levels[i].forward_o2o_cls_with_feat(cls_feats[i])?;
                Ok((logits.reshape([b, self.num_classes, h * w])?, Some(feat)))
            } else {
                Ok((
                    o2o_levels[i].forward_o2o_cls(cls_feats[i])?.reshape([b, self.num_classes, h * w])?,
                    None,
                ))
            }
        })?;
        let (cls_parts, cls_ctx_feats): (Vec<_>, Vec<_>) = cls_res.into_iter().unzip();
        let cls_raw = Tensor::cat(&cls_parts, 2)?;
        let (box_raw, iou_raw) = match (shared_box, detach_feats) {
            (Some(b), false) if !want_cls_ctx => (b.clone(), None),
            (Some(_), _) if is_grad_enabled() => {
                // Recompute `box_branch` + FDR so `o2o` box+DFL losses use `cls_feats` (detached when
                // `o2o_detach`) and `o2o`'s own `cls_ctx_feats` when `fdr_cls_ctx` is enabled, while keeping
                // training-mode `box_branch` BN running stats updated only once per batch (from the `o2m` pass)
                // and skipping `iou_out`.
                let _no_bn = folo_nn::no_bn_stats_update();
                let box_outs = Self::run_levels(false, |i| {
                    self.run_box_level(i, cls_feats[i], false, cls_ctx_feats[i].as_ref())
                })?;
                self.cat_box_iou(box_outs, false)?
            }
            _ => {
                // Either `shared_box` is `None`, or eval/no-grad with `want_cls_ctx` (cannot reuse `o2m`'s
                // `shared_box` because `o2o` injects its own `cls_ctx_feats`). Guard BN running stats if
                // `shared_box` was already computed on this batch.
                let skip_bn = shared_box.is_some();
                let box_outs = Self::run_levels(cpu_eval, |i| {
                    let _no_bn = skip_bn.then(folo_nn::no_bn_stats_update);
                    self.run_box_level(i, cls_feats[i], true, cls_ctx_feats[i].as_ref())
                })?;
                self.cat_box_iou(box_outs, true)?
            }
        };
        Ok(Some((box_raw, cls_raw, iou_raw)))
    }
}

impl Module for LazyAlignHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        let mut visit = |names: [&str; 3], pfx: &str, i: usize, m: &dyn Module| {
            if let Some(&n) = names.get(i) { f(n, m) } else { f(&format!("{pfx}.{}", LEVELS[i]), m) }
        };
        for (i, l) in self.levels.iter().enumerate() {
            visit(["box.p3", "box.p4", "box.p5"], "box", i, &l.box_branch);
            visit(["cls.p3", "cls.p4", "cls.p5"], "cls", i, &l.cls_branch);
        }
        if let Some(o2o) = &self.o2o_cls {
            for (i, ol) in o2o.iter().enumerate() {
                visit(["o2o.p3", "o2o.p4", "o2o.p5"], "o2o", i, ol);
            }
        }
        if let Some(fdr) = &self.fdr {
            f("fdr", fdr);
        }
    }
}

impl Fuse for LazyAlignHead {
    fn fuse_(&mut self) -> Result<()> {
        for l in &mut self.levels {
            l.fuse_()?;
        }
        if let Some(o2o) = &mut self.o2o_cls {
            for ol in o2o {
                ol.fuse_()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, autocast, rng::Rng};

    #[test]
    fn peak_suppress_under_autocast_keeps_f32_alpha_grad_finite() {
        let mut rng = Rng::seed(42);
        let ps = PeakSuppress::new(8, 2, &mut Init::new(&mut rng));
        let logits_f16 = Tensor::rand_uniform([2, 2, 32, 32], -2.0, 2.0, &mut rng)
            .to_dtype(DType::F16)
            .unwrap()
            .detach()
            .requires_grad_();
        let feat = Tensor::rand_uniform([2, 8, 32, 32], -1.0, 1.0, &mut rng).requires_grad_();
        let out = {
            let _amp = autocast();
            ps.apply(&logits_f16, &feat).unwrap()
        };
        assert_eq!(out.dtype(), DType::F32);
        let grads = out.sum_all().unwrap().mul_scalar(65_536.0).unwrap().backward().unwrap();
        let g = grads.get(&ps.alpha_raw).unwrap();
        let vals = g.to_vec::<f32>().unwrap();
        assert!(
            g.dtype() == DType::F32
                && vals.iter().all(|v| v.is_finite())
                && vals.iter().any(|v| v.abs() > 1e5)
        );
        assert_eq!(ps.apply(&logits_f16.detach(), &feat.detach()).unwrap().dtype(), DType::F16);
    }

    #[test]
    fn cross_kd_forward_tail_grad_check_and_frozen_teacher() {
        let to_cf = |v: &[Tensor]| CrossKdFeatures {
            box_feats: [v[0].clone(), v[1].clone(), v[2].clone()],
            cls_feats: [v[3].clone(), v[4].clone(), v[5].clone()],
        };
        let sq_sum = |a: &Tensor, b: &Tensor, mean: bool| -> Tensor {
            let reduce = |t: &Tensor| {
                let s = t.square().unwrap();
                if mean { s.mean_all().unwrap() } else { s.sum_all().unwrap() }
            };
            reduce(a).add(&reduce(b)).unwrap()
        };
        for do_fuse in [false, true] {
            let mut rng = Rng::seed(101 + u64::from(do_fuse));
            let mut head = LazyAlignHead::new(
                [8, 12, 16],
                [8, 16, 32],
                4,
                6,
                3,
                4,
                false,
                false,
                false,
                &mut Init::new(&mut rng),
            )
            .unwrap();
            head.eval();
            if do_fuse {
                head.fuse_().unwrap();
            }
            let inputs: Vec<Tensor> = [(4, 4), (4, 2), (4, 1), (6, 4), (6, 2), (6, 1)]
                .into_iter()
                .map(|(c, s)| Tensor::rand_uniform([1, c, s, s], -1.0, 1.0, &mut rng))
                .collect();
            let mut wr = Rng::seed(999 + u64::from(do_fuse));
            let (wb, wc) = (
                Tensor::randn([1, 16, 21], 0.0, 0.25, &mut wr),
                Tensor::randn([1, 3, 21], 0.0, 0.25, &mut wr),
            );
            grad_check_with(
                |v| {
                    let (bx, cx) = head.forward_cross_tail(&to_cf(v)).map_err(|e| {
                        folo_core::Error::InvalidArgument { op: "forward_cross_tail", msg: e.to_string() }
                    })?;
                    bx.mul(&wb)?.mean_all()?.add(&cx.mul(&wc)?.mean_all()?)
                },
                &inputs,
                &GradCheck { eps: 5e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 7 },
            )
            .unwrap();
            let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
            let (bx, cx) = head.forward_cross_tail(&to_cf(&leaves)).unwrap();
            let grads = sq_sum(&bx, &cx, false).backward().unwrap();
            assert!(
                leaves.iter().all(|l| {
                    grads.get(l).unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6)
                })
            );
            assert!(head.parameters().iter().all(|p| grads.get(p).is_none()));
        }
        let mut rng = Rng::seed(202);
        let mk_v2 = |s, r: &mut Rng, fused| {
            let m = FoloV2Model::with_rng(FoloV2Config::new(s, 4).unwrap(), r).unwrap();
            if fused { m.fused_eval_clone().unwrap() } else { m }
        };
        let (teacher, student) = (mk_v2("s", &mut rng, true), mk_v2("n", &mut rng, false));
        let (out, cf) = student
            .forward_with_cross_features(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng))
            .unwrap();
        let cross_out = teacher.forward_cross_tail(&cf, out.anchors.clone()).unwrap();
        assert_eq!(
            (cross_out.box_raw.dims(), cross_out.cls_raw.dims()),
            (out.box_raw.dims(), out.cls_raw.dims())
        );
        let grads = sq_sum(&cross_out.box_raw, &cross_out.cls_raw, true).backward().unwrap();
        assert!(grads.get(&student.backbone.stem.conv.conv.weight).is_some());
        assert!(
            grads.get(&student.head.levels[0].box_branch.conv0.branches.as_ref().unwrap().w3x3).is_some()
        );
        assert!(grads.get(&student.head.levels[1].cls_branch.align.as_ref().unwrap().conv.weight).is_some());
        assert!(grads.get(&student.head.levels[0].box_branch.out.weight).is_none());
        assert!(grads.get(&student.head.levels[0].cls_branch.out.weight).is_none());
        assert!(teacher.parameters().iter().all(|p| grads.get(p).is_none()));
        assert!(mk_v2("m", &mut rng, true).forward_cross_tail(&cf, out.anchors).is_err());
    }
}
