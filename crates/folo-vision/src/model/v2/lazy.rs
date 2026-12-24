//! CPU candidate-first prediction for [`FoloV2Model`] (docs/MODEL.md §9.5): the `LazyAlignHead` class branches
//! (`ClsBranchV2` or `O2oClsLevel` with `PeakSuppress`) run densely, surviving candidates are extracted straight
//! from each level's class map, and the fused `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at
//! surviving candidate sites via [`Tensor::conv2d_act_at_tiles`] / [`Tensor::conv2d_act_at`].

use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_nn::{Error, Forward, Module, Result};
use rayon::prelude::*;

use super::blocks::WsQARepConv3x3;
use super::fdr::LoopedFdrHead;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, fuse_one_cls_iou, iou_pre_conf};
use super::{FoloV2Model, HeadMode};
use crate::model::ImageCandidates;
use crate::model::attn_simd::{BorrowedF32, with_stack_or_heap};
use crate::model::lazy::{
    build_sparse_sites_and_field, extract_cls_candidates, predict_candidates_cpu_levels, run_box_branch_at,
};
use crate::model::predict::{DflWants, Found, dfl_box};
use crate::nms::{Candidate, Detection, NmsConfig, class_allowed};

#[derive(Clone, Copy)]
struct SiteEvalCfg<'a> {
    mode: HeadMode,
    nms: &'a NmsConfig,
    min_conf: f32,
    alpha: f32,
    wants: DflWants,
    want_strides: bool,
}

impl<'a> SiteEvalCfg<'a> {
    fn new(mode: HeadMode, nms: &'a NmsConfig, alpha: f32) -> Self {
        Self {
            mode,
            nms,
            min_conf: nms.min_conf(),
            alpha,
            wants: DflWants::for_mode(mode, nms),
            want_strides: DflWants::wants_strides(mode, nms),
        }
    }

    /// Fuse `(p_cls, iou_val)` and resolve any rounding/underflow tie against the fused class row
    /// (lowest class index achieving `sc`), matching dense `extract_candidates` bit-for-bit.
    #[inline]
    fn fuse_and_filter(
        self,
        cls_img: &[f32],
        hw: usize,
        j: usize,
        raw_class: u32,
        p_cls: f32,
        iou_val: f32,
    ) -> Option<(f32, u32)> {
        let (sc, _) = fuse_one_cls_iou(p_cls, iou_val, self.alpha);
        let mut cls = raw_class;
        for c in 0..raw_class as usize {
            let (sc_c, _) =
                fuse_one_cls_iou(crate::decode::sigmoid(cls_img[c * hw + j]), iou_val, self.alpha);
            if sc_c >= sc {
                cls = c as u32;
                break;
            }
        }
        let passes = match self.mode {
            HeadMode::O2m => {
                class_allowed(self.nms, cls)
                    && self.nms.score_passes(sc, self.nms.candidate_conf_for_class(cls))
            }
            HeadMode::O2o => self.nms.score_passes(sc, self.min_conf),
        };
        passes.then_some((sc, cls))
    }
}

/// Run a fused [`WsQARepConv3x3`] at output sites `at` via [`Tensor::conv2d_act_at_tiles`].
fn rep_conv_at(rep: &WsQARepConv3x3, x: &Tensor, at: &Tensor) -> Result<Tensor> {
    let conv = rep
        .fused
        .as_ref()
        .ok_or_else(|| Error::Invalid("FoloV2Model candidate-first prediction needs a fused model".into()))?;
    let p = conv.config().params();
    Ok(x.conv2d_act_at_tiles(&conv.weight, conv.bias.as_ref(), &p, rep.act.unary_op(), at)?)
}

impl FoloV2Model {
    /// Whether [`FoloV2Model::predict_candidates`] serves an input on `device` with `nms`: a fused eval-mode
    /// model with `fdr_loops <= 1`, single-label (including models with `iou_head`), on CPU (`F32`) or a GPU
    /// (`F32` / `F16`, excluding DX12 software adapters where WARP crashes in site kernels).
    pub fn candidates_first_applies(&self, device: Device, nms: &NmsConfig) -> bool {
        self.fused
            && !self.is_training()
            && self.head.fdr.as_ref().is_none_or(|f| f.loops == 1)
            && !nms.multi_label
            && !nms.wants_iou_logits()
            && !crate::model::lazy_gpu::is_dx12_software_adapter(device)
            && (!device.is_cpu() || self.dtype() == DType::F32)
    }

    /// Candidate-first prediction of `[B, in_channels, H, W]` with [`FoloV2Model::head_mode`]: matches the
    /// dense [`super::HeadOutputV2::detections`] path (with [`DEFAULT_IOU_FUSION_ALPHA`] when `iou_head` is
    /// enabled) on both CPU and GPU while skipping `BoxBranchV2` (and `iou_out`) on non-candidate anchors.
    pub fn predict_candidates(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<ImageCandidates>> {
        if !self.candidates_first_applies(x.device(), nms) {
            return Err(Error::Invalid(
                "FoloV2Model::predict_candidates needs a fused eval-mode model (CPU F32 or GPU), single-label"
                    .into(),
            ));
        }
        if !x.device().is_cpu() {
            return self.predict_candidates_gpu(x, nms);
        }
        folo_core::cpu::in_pool(|| {
            let _g = no_grad();
            let _ = self.check_input(x)?;
            let feats = self.forward_features(x)?;
            self.predict_candidates_from_features(feats, x.dims()[0], nms)
        })
    }

    /// Candidate-first prediction reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas straight into the
    /// int8 `u8` stem using an already-validated [`crate::model::quant::Int8Plan`].
    pub(crate) fn predict_candidates_rgb0_u8_with_plan(
        &self,
        plan: &crate::model::quant::Int8Plan,
        rgb0: &[u32],
        b: usize,
        h: usize,
        w: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        if !self.candidates_first_applies(Device::Cpu, nms) {
            return Err(Error::Invalid(
                "FoloV2Model::predict_candidates needs a fused CPU F32 eval-mode model, single-label".into(),
            ));
        }
        folo_core::cpu::in_pool(|| {
            let _g = no_grad();
            self.check_hw(b, h, w)?;
            let feats = crate::model::quant::exec::features_v2_rgb0_u8(self, plan, rgb0, b, h, w)?;
            self.predict_candidates_from_features(feats, b, nms)
        })
    }

    fn predict_candidates_from_features(
        &self,
        feats: [Tensor; 3],
        b: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        if let Some(fdr) = &self.head.fdr {
            return self.predict_candidates_from_features_fdr1(fdr, feats, b, nms);
        }
        if self.head.has_iou_head {
            return self.predict_candidates_from_features_iou(feats, b, nms);
        }
        let o2o = self.head_mode == HeadMode::O2o;
        predict_candidates_cpu_levels(
            &feats,
            b,
            self.head_mode,
            nms,
            self.config.dfl_margin,
            |l, x, conf| {
                let (b, _, h, w) = x.dims4()?;
                let cls = self.head.forward_cls_level(l, x, o2o)?;
                extract_cls_candidates(&cls, b, h * w, self.head.num_classes, conf)
            },
            |l, x, need, offset, wants, want_strides| {
                let lv = &self.head.levels[l];
                let bx = &lv.box_branch;
                run_box_branch_at(
                    x,
                    need,
                    self.head.reg_max,
                    lv.stride,
                    offset,
                    wants,
                    want_strides,
                    Some((bx.conv1.in_channels, bx.conv1.out_channels)),
                    || bx.forward_box_only(x),
                    |sites, field| {
                        let h0 = rep_conv_at(&bx.conv0, x, field)?;
                        let h1 = rep_conv_at(&bx.conv1, &h0, sites)?;
                        drop(h0);
                        let p = bx.out.config().params();
                        Ok(h1.conv2d_act_at(&bx.out.weight, bx.out.bias.as_ref(), &p, None, sites)?)
                    },
                )
            },
        )
    }

    /// CPU candidate-first prediction with `iou_head`: pre-filters on the conservative class bound
    /// `p_cls > conf^(1 / (1 - alpha))`, runs sparse `BoxBranchV2` + `iou_out` on surviving candidate sites
    /// only, fuses `p_cls^(1 - alpha) * sigmoid(iou_raw)^alpha`, and filters with the exact post-fusion
    /// threshold (matching dense [`super::HeadOutputV2::detections`] bit for bit).
    fn predict_candidates_from_features_iou(
        &self,
        feats: [Tensor; 3],
        b: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        let cfg = SiteEvalCfg::new(self.head_mode, nms, DEFAULT_IOU_FUSION_ALPHA);
        let pre_conf = iou_pre_conf(nms.candidate_conf_for(cfg.mode), cfg.alpha);
        let o2o = cfg.mode == HeadMode::O2o;
        let hw = [0, 1, 2].map(|l| feats[l].dims()[2] * feats[l].dims()[3]);
        let offsets = [0, hw[0], hw[0] + hw[1]];

        let found: Vec<(Tensor, Vec<Vec<Found>>)> = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    let x = &feats[l];
                    let (b, _, h, w) = x.dims4()?;
                    let cls = self.head.forward_cls_level(l, x, o2o)?;
                    // Pre-filter only by the class-agnostic minimum bound; class allowlists and
                    // per-class thresholds run post-fusion in `SiteEvalCfg::fuse_and_filter`.
                    let per_img = extract_cls_candidates(&cls, b, h * w, self.head.num_classes, pre_conf)?;
                    Ok::<_, Error>((cls, per_img))
                })
            })
            .collect::<Result<_>>()?;

        if found.iter().all(|(_, lv)| lv.iter().all(Vec::is_empty)) {
            return Ok(vec![ImageCandidates::empty(cfg.wants, cfg.want_strides); b]);
        }

        let rm = self.head.reg_max;
        let boxed: Vec<Vec<ImageCandidates>> = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    self.run_box_iou_level_cpu(l, &feats[l], &found[l].0, &found[l].1, offsets[l], rm, cfg)
                })
            })
            .collect::<Result<_>>()?;
        Ok(ImageCandidates::merge_levels(&boxed, b, cfg.wants, cfg.want_strides, self.config.dfl_margin))
    }

    /// CPU candidate-first prediction when `fdr_loops == 1`: skips dense `box_delta`, `iou_out`, and
    /// `iou_delta` over the full grid and evaluates them strictly at surviving candidate sites.
    ///
    /// - For `O2m`, runs all 6 head branches (`box` without `iou_out`, plus `cls`) in parallel, computes
    ///   `h = fdr.step_hidden(0)` and `cls_1 = cls_0 + cls_delta(h)`, extracts surviving candidates, and
    ///   evaluates `box_delta` (+ `iou_out` + `iou_delta` when `has_iou_head`) only at surviving pixels.
    /// - For `O2o`, runs `o2o_cls` first across all 3 levels in parallel, and only runs `box_branch` +
    ///   `fdr.step_hidden(0)` on levels that have at least one surviving candidate!
    fn predict_candidates_from_features_fdr1(
        &self,
        fdr: &LoopedFdrHead,
        feats: [Tensor; 3],
        b: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        let cfg = SiteEvalCfg::new(self.head_mode, nms, DEFAULT_IOU_FUSION_ALPHA);
        let has_iou = self.head.has_iou_head;
        let cand_conf = nms.candidate_conf_for(cfg.mode);
        let pre_conf = if has_iou { iou_pre_conf(cand_conf, cfg.alpha) } else { cand_conf };
        let o2o = cfg.mode == HeadMode::O2o && self.head.o2o_cls.is_some();
        let hw = [0, 1, 2].map(|l| feats[l].dims()[2] * feats[l].dims()[3]);
        let offsets = [0, hw[0], hw[0] + hw[1]];

        // When `has_iou`, `extract_cls_candidates` already applied the class-agnostic minimum bound;
        // defer class allowlists and per-class thresholds until `SiteEvalCfg::fuse_and_filter` resolves
        // any fused-score ties.
        let filter_level = |mut per_img: Vec<Vec<Found>>| -> Vec<Vec<Found>> {
            if !has_iou {
                if cfg.mode == HeadMode::O2m {
                    for v in &mut per_img {
                        v.retain(|&(_, c, p_cls)| {
                            class_allowed(nms, c) && nms.score_passes(p_cls, nms.candidate_conf_for_class(c))
                        });
                    }
                } else if cfg.mode == HeadMode::O2o {
                    for v in &mut per_img {
                        v.retain(|&(_, _, p_cls)| nms.score_passes(p_cls, cfg.min_conf));
                    }
                }
            }
            per_img
        };

        let want_cls_ctx = fdr.cls_proj.is_some();
        let boxed: Vec<Vec<ImageCandidates>> = if o2o {
            let found: Vec<(Tensor, Option<Tensor>, Vec<Vec<Found>>)> = (0..3)
                .into_par_iter()
                .map(|l| {
                    with_no_grad(|| {
                        let (cls, feat_cls) = if want_cls_ctx {
                            let (c, fc) = self.head.forward_cls_level_with_feat(l, &feats[l], true)?;
                            (c, Some(fc))
                        } else {
                            (self.head.forward_cls_level(l, &feats[l], true)?, None)
                        };
                        let per_img = filter_level(extract_cls_candidates(
                            &cls,
                            b,
                            hw[l],
                            self.head.num_classes,
                            pre_conf,
                        )?);
                        Ok::<_, Error>((cls, feat_cls, per_img))
                    })
                })
                .collect::<Result<_>>()?;
            if found.iter().all(|(_, _, lv)| lv.iter().all(Vec::is_empty)) {
                return Ok(vec![ImageCandidates::empty(cfg.wants, cfg.want_strides); b]);
            }
            (0..3)
                .into_par_iter()
                .map(|l| {
                    with_no_grad(|| {
                        if found[l].2.iter().all(Vec::is_empty) {
                            return Ok(vec![ImageCandidates::empty(cfg.wants, cfg.want_strides); b]);
                        }
                        let (bx0, feat_box) =
                            self.head.levels[l].box_branch.forward_box_only_with_feat(&feats[l])?;
                        let cls_ctx = fdr.project_cls_ctx(found[l].1.as_ref())?;
                        let h = fdr.step_hidden_with_cls(0, &feat_box, &bx0, cls_ctx.as_ref())?;
                        self.eval_fdr1_sites_level_cpu(
                            fdr,
                            l,
                            &feat_box,
                            &bx0,
                            &h,
                            &found[l].0,
                            &found[l].2,
                            offsets[l],
                            cfg,
                        )
                    })
                })
                .collect::<Result<_>>()?
        } else {
            let (box_res, cls_res) = rayon::join(
                || {
                    (0..3)
                        .into_par_iter()
                        .map(|l| {
                            with_no_grad(|| {
                                self.head.levels[l].box_branch.forward_box_only_with_feat(&feats[l])
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                },
                || {
                    (0..3)
                        .into_par_iter()
                        .map(|l| {
                            with_no_grad(|| {
                                if want_cls_ctx {
                                    let (c, fc) =
                                        self.head.levels[l].cls_branch.forward_with_feat(&feats[l])?;
                                    Ok((c, Some(fc)))
                                } else {
                                    Ok((self.head.levels[l].cls_branch.forward(&feats[l])?, None))
                                }
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                },
            );
            let (box_res, cls_res) = (box_res?, cls_res?);
            (0..3)
                .into_par_iter()
                .map(|l| {
                    with_no_grad(|| {
                        let (bx0, feat_box) = &box_res[l];
                        let (cx0, feat_cls) = &cls_res[l];
                        let cls_ctx = fdr.project_cls_ctx(feat_cls.as_ref())?;
                        let h = fdr.step_hidden_with_cls(0, feat_box, bx0, cls_ctx.as_ref())?;
                        let cx1 = LoopedFdrHead::apply_delta(&fdr.cls_delta, &h, cx0)?;
                        let need = filter_level(extract_cls_candidates(
                            &cx1,
                            b,
                            hw[l],
                            self.head.num_classes,
                            pre_conf,
                        )?);
                        if need.iter().all(Vec::is_empty) {
                            return Ok(vec![ImageCandidates::empty(cfg.wants, cfg.want_strides); b]);
                        }
                        self.eval_fdr1_sites_level_cpu(
                            fdr, l, feat_box, bx0, &h, &cx1, &need, offsets[l], cfg,
                        )
                    })
                })
                .collect::<Result<_>>()?
        };
        Ok(ImageCandidates::merge_levels(&boxed, b, cfg.wants, cfg.want_strides, self.config.dfl_margin))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_fdr1_sites_level_cpu(
        &self,
        fdr: &LoopedFdrHead,
        l: usize,
        feat_box: &Tensor,
        bx0: &Tensor,
        h: &Tensor,
        cls: &Tensor,
        need: &[Vec<Found>],
        offset: usize,
        cfg: SiteEvalCfg<'_>,
    ) -> Result<Vec<ImageCandidates>> {
        let (b, c_box, h_dim, w_dim) = feat_box.dims4()?;
        let hw = h_dim * w_dim;
        let nc = self.head.num_classes;
        let rm = self.head.reg_max;
        let ch_box = 4 * rm;
        let lv = &self.head.levels[l];
        let st = lv.stride as f32;
        let has_iou = self.head.has_iou_head;
        let iou_conv = if has_iou {
            Some(lv.box_branch.iou_out.as_ref().ok_or_else(|| {
                Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
            })?)
        } else {
            None
        };
        let is_plain_1x1 = |c: &folo_nn::Conv2d, want_in: usize, want_out: usize| {
            let g = c.config();
            g.in_channels == want_in
                && g.out_channels == want_out
                && g.kernel == 1
                && g.stride == 1
                && g.padding == 0
                && g.dilation == 1
                && g.groups == 1
        };
        let can_sparse = is_plain_1x1(&fdr.box_delta, c_box, ch_box)
            && iou_conv.is_none_or(|c| is_plain_1x1(c, c_box, 1))
            && (!has_iou || fdr.iou_delta.as_ref().is_none_or(|c| is_plain_1x1(c, c_box, 1)));
        if !can_sparse {
            let check_4d = |t: &Tensor, want: [usize; 4], name: &str| -> Result<()> {
                if t.dims() != want {
                    return Err(Error::Invalid(format!(
                        "FoloV2Model: level {l} {name} expected shape {want:?}, got {:?}",
                        t.dims()
                    )));
                }
                Ok(())
            };
            let bx1 = LoopedFdrHead::apply_delta(&fdr.box_delta, h, bx0)?;
            check_4d(&bx1, [b, ch_box, h_dim, w_dim], "box_delta")?;
            let iou1 = if let Some(ic) = iou_conv {
                let mut t = ic.forward(feat_box)?;
                if let Some(d) = &fdr.iou_delta {
                    t = LoopedFdrHead::apply_delta(d, h, &t)?;
                }
                check_4d(&t, [b, 1, h_dim, w_dim], "iou_logits")?;
                Some(t)
            } else {
                None
            };
            let (per_box, per_cls) = (ch_box * hw, nc * hw);
            return Ok(bx1.with_f32_slice(|rg| {
                cls.with_f32_slice(|cs| {
                    let decode_with_iou = |ig_opt: Option<&[f32]>| -> Vec<ImageCandidates> {
                        need.iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let rg = &rg[i * per_box..(i + 1) * per_box];
                                let cls_img = &cs[i * per_cls..(i + 1) * per_cls];
                                let ig = ig_opt.map(|s| &s[i * hw..(i + 1) * hw]);
                                with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                                    let mut ic =
                                        ImageCandidates::with_capacity(v.len(), cfg.wants, cfg.want_strides);
                                    for &(j, raw_class, p_cls) in v {
                                        let j = j as usize;
                                        let (score, class) = if let Some(ig) = ig {
                                            let Some(pair) =
                                                cfg.fuse_and_filter(cls_img, hw, j, raw_class, p_cls, ig[j])
                                            else {
                                                continue;
                                            };
                                            pair
                                        } else {
                                            (p_cls, raw_class)
                                        };
                                        let k = offset + j;
                                        let point = [(j % w_dim) as f32 + 0.5, (j / w_dim) as f32 + 0.5];
                                        let (bbox, p, bp, ent) =
                                            dfl_box(bins, |r| rg[r * hw + j], point, st, cfg.wants);
                                        ic.push_cand(
                                            Candidate { anchor: k as u32, class, score, bbox },
                                            p,
                                            bp,
                                            ent,
                                            st,
                                        );
                                    }
                                    ic
                                })
                            })
                            .collect()
                    };
                    match &iou1 {
                        Some(t) => t.with_f32_slice(|ig| decode_with_iou(Some(ig))),
                        None => Ok(decode_with_iou(None)),
                    }
                })
            })???);
        }

        let bw_box = BorrowedF32::prepare(&fdr.box_delta.weight, &[feat_box, bx0, h, cls])?;
        let bb_box = BorrowedF32::prepare_opt(
            fdr.box_delta.bias.as_ref(),
            &[feat_box, bx0, h, cls, &fdr.box_delta.weight],
        )?;
        let iou_w = iou_conv.map(|c| c.weight.to_vec::<f32>()).transpose()?;
        let iou_b = iou_conv.and_then(|c| c.bias.as_ref()).map(|t| t.to_vec::<f32>()).transpose()?;
        let iou_dw = if has_iou {
            fdr.iou_delta.as_ref().map(|c| c.weight.to_vec::<f32>()).transpose()?
        } else {
            None
        };
        let iou_db = if has_iou {
            fdr.iou_delta.as_ref().and_then(|c| c.bias.as_ref()).map(|t| t.to_vec::<f32>()).transpose()?
        } else {
            None
        };

        let dot = |w: &[f32], x: &[f32]| -> f32 {
            let mut acc = 0.0f32;
            for (&wv, &xv) in w.iter().zip(x) {
                acc = wv.mul_add(xv, acc);
            }
            acc
        };

        let per_cls = nc * hw;
        let res = feat_box.with_f32_slice(|fs| {
            bx0.with_f32_slice(|bs0| {
                h.with_f32_slice(|hs| {
                    cls.with_f32_slice(|cs| {
                        bw_box.with_slice(|wb| {
                            BorrowedF32::with_opt_slice(bb_box.as_ref(), |bb| {
                                let mut h_px = vec![0.0f32; c_box];
                                let mut f_px = if has_iou { vec![0.0f32; c_box] } else { Vec::new() };
                                let mut bx1_px = vec![0.0f32; ch_box];
                                let out: Vec<ImageCandidates> = need
                                    .iter()
                                    .enumerate()
                                    .map(|(i, v)| {
                                        let f_img = &fs[i * c_box * hw..(i + 1) * c_box * hw];
                                        let b_img = &bs0[i * ch_box * hw..(i + 1) * ch_box * hw];
                                        let h_img = &hs[i * c_box * hw..(i + 1) * c_box * hw];
                                        let cls_img = &cs[i * per_cls..(i + 1) * per_cls];
                                        with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                                            let mut ic = ImageCandidates::with_capacity(
                                                v.len(),
                                                cfg.wants,
                                                cfg.want_strides,
                                            );
                                            for &(j, raw_class, p_cls) in v {
                                                let j = j as usize;
                                                for c in 0..c_box {
                                                    h_px[c] = h_img[c * hw + j];
                                                }
                                                let (score, class) = if has_iou {
                                                    for c in 0..c_box {
                                                        f_px[c] = f_img[c * hw + j];
                                                    }
                                                    let mut iou_val = dot(iou_w.as_deref().unwrap(), &f_px)
                                                        + iou_b.as_deref().map_or(0.0, |b| b[0]);
                                                    if let Some(dw) = iou_dw.as_deref() {
                                                        iou_val += dot(dw, &h_px)
                                                            + iou_db.as_deref().map_or(0.0, |b| b[0]);
                                                    }
                                                    let Some(pair) = cfg.fuse_and_filter(
                                                        cls_img, hw, j, raw_class, p_cls, iou_val,
                                                    ) else {
                                                        continue;
                                                    };
                                                    pair
                                                } else {
                                                    (p_cls, raw_class)
                                                };
                                                for oc in 0..ch_box {
                                                    let w_row = &wb[oc * c_box..(oc + 1) * c_box];
                                                    let bv = bb.map_or(0.0, |b| b[oc]);
                                                    bx1_px[oc] = b_img[oc * hw + j] + bv + dot(w_row, &h_px);
                                                }
                                                let k = offset + j;
                                                let point =
                                                    [(j % w_dim) as f32 + 0.5, (j / w_dim) as f32 + 0.5];
                                                let (bbox, p, bp, ent) =
                                                    dfl_box(bins, |r| bx1_px[r], point, st, cfg.wants);
                                                ic.push_cand(
                                                    Candidate { anchor: k as u32, class, score, bbox },
                                                    p,
                                                    bp,
                                                    ent,
                                                    st,
                                                );
                                            }
                                            ic
                                        })
                                    })
                                    .collect();
                                Ok(out)
                            })
                        })
                    })
                })
            })
        })?????;
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_box_iou_level_cpu(
        &self,
        l: usize,
        x: &Tensor,
        cls: &Tensor,
        need: &[Vec<Found>],
        offset: usize,
        rm: usize,
        cfg: SiteEvalCfg<'_>,
    ) -> Result<Vec<ImageCandidates>> {
        let (b, _, h, w) = x.dims4()?;
        let lv = &self.head.levels[l];
        let bx = &lv.box_branch;
        let iou_conv = bx.iou_out.as_ref().ok_or_else(|| {
            Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
        })?;
        let (hw, st) = (h * w, lv.stride as f32);
        if need.iter().all(Vec::is_empty) {
            return Ok(vec![ImageCandidates::empty(cfg.wants, cfg.want_strides); b]);
        }
        let tile = if folo_core::cpu::uses_winograd4_3x3(bx.conv1.in_channels, bx.conv1.out_channels, h, w) {
            4
        } else {
            2
        };
        let (box_raw, iou_raw) = match build_sparse_sites_and_field(need, b, h, w, tile)? {
            Some((sites_t, field_t)) => {
                let h0 = rep_conv_at(&bx.conv0, x, &field_t)?;
                let h1 = rep_conv_at(&bx.conv1, &h0, &sites_t)?;
                drop(h0);
                let (p_out, p_iou) = (bx.out.config().params(), iou_conv.config().params());
                (
                    h1.conv2d_act_at(&bx.out.weight, bx.out.bias.as_ref(), &p_out, None, &sites_t)?,
                    h1.conv2d_act_at(&iou_conv.weight, iou_conv.bias.as_ref(), &p_iou, None, &sites_t)?,
                )
            }
            None => {
                let (b_t, i_t) = bx.forward_box_iou(x)?;
                (b_t, i_t.expect("iou_out"))
            }
        };
        let (per_box, per_cls) = (4 * rm * hw, self.head.num_classes * hw);
        Ok(box_raw.with_f32_slice(|rg| {
            iou_raw.with_f32_slice(|ig| {
                cls.with_f32_slice(|cs| {
                    need.iter()
                        .enumerate()
                        .map(|(i, v)| {
                            let rg = &rg[i * per_box..(i + 1) * per_box];
                            let ig = &ig[i * hw..(i + 1) * hw];
                            let cls_img = &cs[i * per_cls..(i + 1) * per_cls];
                            with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                                let mut out =
                                    ImageCandidates::with_capacity(v.len(), cfg.wants, cfg.want_strides);
                                for &(j, raw_class, p_cls) in v {
                                    let j = j as usize;
                                    let Some((score, class)) =
                                        cfg.fuse_and_filter(cls_img, hw, j, raw_class, p_cls, ig[j])
                                    else {
                                        continue;
                                    };
                                    let k = offset + j;
                                    let point = [(j % w) as f32 + 0.5, (j / w) as f32 + 0.5];
                                    let (bbox, p, bp, ent) =
                                        dfl_box(bins, |r| rg[r * hw + j], point, st, cfg.wants);
                                    out.push_cand(
                                        Candidate { anchor: k as u32, class, score, bbox },
                                        p,
                                        bp,
                                        ent,
                                        st,
                                    );
                                }
                                out
                            })
                        })
                        .collect()
                })
            })
        })???)
    }

    /// Post-process one image's candidates from [`FoloV2Model::predict_candidates`] with [`FoloV2Model::head_mode`].
    pub fn finish_candidates(&self, c: &ImageCandidates, nms: &NmsConfig) -> Vec<Detection> {
        c.finish(self.head_mode, nms)
    }

    pub(super) fn dfl_wants(&self, nms: &NmsConfig) -> DflWants {
        DflWants::for_mode(self.head_mode, nms)
    }

    pub(super) fn wants_strides(&self, nms: &NmsConfig) -> bool {
        DflWants::wants_strides(self.head_mode, nms)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad};
    use folo_nn::{Forward, Module};

    use super::super::config::FoloV2Config;
    use super::super::iou::DEFAULT_IOU_FUSION_ALPHA;
    use super::super::{FoloV2Model, HeadMode};
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::nms::{Detection, NmsConfig};

    fn make_iou_v2(mode: HeadMode, seed: u64) -> FoloV2Model {
        let mut rng = Rng::seed(seed);
        let mut m = FoloV2Model::with_rng(
            FoloV2Config::new("n", 5).unwrap().with_head(mode).with_iou_head(true),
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
                } else if t.name.contains("pad_p") && t.name.ends_with(".weight") {
                    Some(Tensor::rand_uniform(t.tensor.shape().clone(), -0.15, 0.15, &mut rng))
                } else if (t.name.contains("head.cls.") || t.name.contains("head.o2o."))
                    && t.name.ends_with(".out.bias")
                {
                    Some(t.tensor.zeros_like().unwrap().add_scalar(-1.2).unwrap())
                } else if t.name.ends_with(".iou_out.bias") {
                    Some(t.tensor.zeros_like().unwrap().add_scalar(0.8).unwrap())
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

    fn det_bits(d: &[Detection]) -> Vec<(u32, u32, [u32; 4])> {
        d.iter().map(|x| (x.class, x.score.to_bits(), x.bbox.to_array().map(f32::to_bits))).collect()
    }

    fn run_lazy(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
        m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
    }

    #[test]
    fn lazy_iou_head_matches_dense_bit_for_bit_cpu_and_gpu() {
        folo_core::cpu::poison_uninit(true);
        let x_cpu = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(808));
        let per_cls = BTreeMap::from([(0u32, 0.20f32), (2, 0.35)]);
        let configs = [
            NmsConfig { conf: 0.25, iou: 0.7, max_det: 100, ..NmsConfig::default() },
            NmsConfig { conf: 0.40, iou: 0.7, max_det: 100, conf_inclusive: true, ..NmsConfig::default() },
            NmsConfig { conf: 0.001, iou: 0.7, max_det: 300, ..NmsConfig::default() },
            NmsConfig {
                conf: 0.30,
                iou: 0.7,
                max_det: 100,
                per_class_conf: Some(per_cls),
                classes: Some(vec![0, 2]),
                ..NmsConfig::default()
            },
            NmsConfig {
                conf: 0.25,
                iou: 0.7,
                max_det: 100,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflConsensus,
                ..NmsConfig::default()
            },
        ];
        for mode in [HeadMode::O2m, HeadMode::O2o] {
            let m = make_iou_v2(mode, 810 + (mode == HeadMode::O2o) as u64);
            assert!(m.candidates_first_applies(Device::Cpu, &NmsConfig::default()));
            for (ci, nms) in configs.iter().enumerate() {
                let _g = no_grad();
                let dense = m.forward(&x_cpu).unwrap().detections(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                let lazy = run_lazy(&m, &x_cpu, nms);
                assert_eq!(dense.len(), lazy.len());
                for (bi, (d, l)) in dense.iter().zip(&lazy).enumerate() {
                    assert_eq!(det_bits(l), det_bits(d), "cpu {mode:?} cfg={ci} img={bi}");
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
            let mut m = make_iou_v2(mode, 820 + (mode == HeadMode::O2o) as u64);
            m.to_device(dev).unwrap();
            assert!(m.candidates_first_applies(dev, &NmsConfig::default()));
            m.set_forward_plans(true);
            for (ci, base_nms) in configs.iter().enumerate() {
                let nms = NmsConfig { iou: 1.0, max_det: 1000, ..base_nms.clone() };
                let _g = no_grad();
                let dense = m.forward(&x_gpu).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                let lazy = run_lazy(&m, &x_gpu, &nms);
                for (bi, (d, l)) in dense.iter().zip(&lazy).enumerate() {
                    assert_eq!(l.len(), d.len(), "gpu len {mode:?} cfg={ci} img={bi}");
                    let mut used = vec![false; d.len()];
                    for dl in l {
                        let dist = |x: &Detection| {
                            x.bbox
                                .to_array()
                                .iter()
                                .zip(dl.bbox.to_array())
                                .map(|(a, b)| (a - b).abs())
                                .sum::<f32>()
                        };
                        let (j, dd) = d
                            .iter()
                            .enumerate()
                            .filter(|(j, dd)| !used[*j] && dd.class == dl.class)
                            .min_by(|(_, a), (_, b)| dist(a).total_cmp(&dist(b)))
                            .expect("matched det");
                        used[j] = true;
                        let max_coord = dd
                            .bbox
                            .to_array()
                            .iter()
                            .zip(dl.bbox.to_array())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!((dl.score - dd.score).abs() < 1e-5 && max_coord < 1e-4);
                    }
                }
            }
            let (nms, before) = (&configs[0], m.plan_replays());
            let first = run_lazy(&m, &x_gpu, nms);
            for _ in 0..3 {
                let next = run_lazy(&m, &x_gpu, nms);
                assert!(first.iter().zip(&next).all(|(a, b)| det_bits(a) == det_bits(b)));
            }
            assert!(m.plan_replays() - before >= 2, "{:?}", m.plan_refusal());
        }
        if ctx.caps().shader_f16 {
            let mut m16 = make_iou_v2(HeadMode::O2m, 830);
            m16.to_device(dev).unwrap();
            m16.to_dtype(DType::F16).unwrap();
            let x16 = x_gpu.to_dtype(DType::F16).unwrap();
            let nms = NmsConfig { iou: 1.0, max_det: 1000, ..configs[0].clone() };
            let _g = no_grad();
            let dense = m16.forward(&x16).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let lazy = run_lazy(&m16, &x16, &nms);
            for (d, l) in dense.iter().zip(&lazy) {
                assert!(
                    l.len() == d.len()
                        && l.iter()
                            .zip(d)
                            .all(|(a, b)| a.class == b.class && (a.score - b.score).abs() < 1e-4)
                );
            }
        }
    }

    /// `FoloV2Model` candidate-first parity at P5 `20x20` (`640x640` input) under `poison_uninit(true)` when
    /// `conv1` takes Winograd F(4x4) (`96->96`, `C*O = 9216 >= 8192`), and verifying stock `folo2-s`'s `32->32`
    /// `conv1` stays on `tile = 2` (non-F(4x4)).
    #[test]
    fn lazy_v2_p5_20x20_f4_matches_dense_under_poison() {
        folo_core::cpu::poison_uninit(true);
        let mut rng = Rng::seed(909);
        let mut m = FoloV2Model::with_rng(
            FoloV2Config::new("s", 5).unwrap().with_head(HeadMode::O2m).with_iou_head(true),
            &mut rng,
        )
        .unwrap();
        let (h, w) = (20usize, 20usize);
        let stock_c1 = &m.head.levels[2].box_branch.conv1;
        assert!(
            !folo_core::cpu::uses_winograd4_3x3(stock_c1.in_channels, stock_c1.out_channels, h, w),
            "stock folo2-s 32->32 conv1 should stay on tile=2 at 20x20"
        );
        // Upgrade P5 box branch to `96->96` (`9216 >= 8192`) so `conv1` takes Winograd F(4x4) at 20x20.
        let c_in = m.head.levels[2].box_branch.conv0.in_channels;
        let mut init = crate::model::blocks::Init::new(&mut rng);
        m.head.levels[2].box_branch =
            crate::model::v2::BoxBranchV2::new(c_in, 96, m.head.reg_max, true, &mut init);
        m.eval();
        m.fuse().unwrap();
        let lv = &m.head.levels[2];
        assert!(folo_core::cpu::uses_winograd4_3x3(
            lv.box_branch.conv1.in_channels,
            lv.box_branch.conv1.out_channels,
            h,
            w,
        ));
        let feat = Tensor::rand_uniform([1, c_in, h, w], -1.0, 1.0, &mut rng);
        let pts = [(0, 0), (3, 3), (4, 4), (7, 8), (19, 19)];
        let need: Vec<Vec<crate::model::predict::Found>> =
            vec![pts.iter().map(|&(y, x)| ((y * w + x) as u32, 0, 0.9)).collect()];
        assert!(
            super::build_sparse_sites_and_field(&need, 1, h, w, 4).unwrap().is_some(),
            "expected sparse F(4x4) execution rather than dense fallback"
        );
        let nms = NmsConfig { conf: 0.01, iou: 0.7, max_det: 100, ..NmsConfig::default() };
        let _g = no_grad();
        let cls_feat = lv.cls_branch.forward(&feat).unwrap();
        let cfg = super::SiteEvalCfg::new(HeadMode::O2m, &nms, DEFAULT_IOU_FUSION_ALPHA);
        let got = m.run_box_iou_level_cpu(2, &feat, &cls_feat, &need, 0, m.head.reg_max, cfg).unwrap();
        let (dense_box, dense_iou) = lv.box_branch.forward_box_iou(&feat).unwrap();
        let dense_iou = dense_iou.unwrap();
        let mut want_cands = Vec::new();
        dense_box
            .with_f32_slice(|rg| {
                dense_iou.with_f32_slice(|ig| {
                    let mut bins = vec![0f32; m.head.reg_max];
                    for &(j, raw_class, p_cls) in &need[0] {
                        let j = j as usize;
                        let (score, _) =
                            super::super::iou::fuse_one_cls_iou(p_cls, ig[j], DEFAULT_IOU_FUSION_ALPHA);
                        if !nms.score_passes(score, nms.candidate_conf_for_class(raw_class)) {
                            continue;
                        }
                        let pt = [(j % w) as f32 + 0.5, (j / w) as f32 + 0.5];
                        let (bbox, _, _, _) = crate::model::predict::dfl_box(
                            &mut bins,
                            |r| rg[r * h * w + j],
                            pt,
                            lv.stride as f32,
                            m.dfl_wants(&nms),
                        );
                        want_cands.push((j as u32, score.to_bits(), bbox.to_array().map(f32::to_bits)));
                    }
                })
            })
            .unwrap()
            .unwrap();
        assert!(!want_cands.is_empty());
        let got_cands: Vec<_> = got[0]
            .cands
            .iter()
            .map(|c| (c.anchor, c.score.to_bits(), c.bbox.to_array().map(f32::to_bits)))
            .collect();
        assert_eq!(got_cands, want_cands);
    }
}
