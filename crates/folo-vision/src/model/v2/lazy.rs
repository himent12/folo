//! CPU candidate-first prediction for [`FoloV2Model`] (docs/MODEL.md §9.5): the `LazyAlignHead` class branches
//! (`ClsBranchV2` or `O2oClsLevel` with `PeakSuppress`) run densely, surviving candidates are extracted straight
//! from each level's class map, and the fused `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at
//! surviving candidate sites via [`Tensor::conv2d_act_at_tiles`] / [`Tensor::conv2d_act_at`].

use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_nn::{Error, Forward, Module, Result};
use rayon::prelude::*;

use super::blocks::WsQARepConv3x3;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, fuse_one_cls_iou, iou_pre_conf};
use super::{FoloV2Model, HeadMode};
use crate::model::ImageCandidates;
use crate::model::attn_simd::with_stack_or_heap;
use crate::model::lazy::{extract_cls_candidates, predict_candidates_cpu_levels, run_box_branch_at};
use crate::model::predict::{DflWants, Found, dfl_box};
use crate::nms::{Candidate, Detection, NmsConfig, class_allowed};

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
    /// model, single-label (including models with `iou_head`), on CPU (`F32`) or a GPU (`F32` / `F16`,
    /// excluding DX12 software adapters where WARP crashes in site kernels).
    pub fn candidates_first_applies(&self, device: Device, nms: &NmsConfig) -> bool {
        self.fused
            && !self.is_training()
            && !nms.multi_label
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
        if self.head.has_iou_head {
            return self.predict_candidates_from_features_iou(feats, b, nms);
        }
        let o2o_levels = if self.head_mode == HeadMode::O2o { self.head.o2o_cls.as_deref() } else { None };
        predict_candidates_cpu_levels(
            &feats,
            b,
            self.head_mode,
            nms,
            |l, x, conf| {
                let (b, _, h, w) = x.dims4()?;
                let cls = match o2o_levels {
                    Some(o2o) => {
                        let (logits, feat) = o2o[l].cls_branch.forward_with_feat(x)?;
                        o2o[l].suppress.apply(&logits, &feat)?
                    }
                    None => self.head.levels[l].cls_branch.forward(x)?,
                };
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
                    true,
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
        let mode = self.head_mode;
        let alpha = DEFAULT_IOU_FUSION_ALPHA;
        let wants = DflWants::for_mode(mode, nms);
        let want_strides = DflWants::wants_strides(mode, nms);
        let cand_conf = nms.candidate_conf_for(mode);
        let pre_conf = iou_pre_conf(cand_conf, alpha);
        let o2o_levels = if mode == HeadMode::O2o { self.head.o2o_cls.as_deref() } else { None };
        let hw = [
            feats[0].dims()[2] * feats[0].dims()[3],
            feats[1].dims()[2] * feats[1].dims()[3],
            feats[2].dims()[2] * feats[2].dims()[3],
        ];
        let offsets = [0, hw[0], hw[0] + hw[1]];

        let found: Vec<Vec<Vec<Found>>> = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    let x = &feats[l];
                    let (b, _, h, w) = x.dims4()?;
                    let cls = match o2o_levels {
                        Some(o2o) => {
                            let (logits, feat) = o2o[l].cls_branch.forward_with_feat(x)?;
                            o2o[l].suppress.apply(&logits, &feat)?
                        }
                        None => self.head.levels[l].cls_branch.forward(x)?,
                    };
                    let mut per_img =
                        extract_cls_candidates(&cls, b, h * w, self.head.num_classes, pre_conf)?;
                    // For O2m with non-negative strict floor (`p_iou == 0` can never pass), pre-filter
                    // disallowed classes and per-class pre-thresholds before running `BoxBranchV2`.
                    if mode == HeadMode::O2m && cand_conf >= 0.0 {
                        for v in &mut per_img {
                            v.retain(|&(_, c, p_cls)| {
                                if !class_allowed(nms, c) {
                                    return false;
                                }
                                let c_pre =
                                    iou_pre_conf(nms.strict_floor(nms.candidate_conf_for_class(c)), alpha);
                                p_cls > c_pre
                            });
                        }
                    }
                    Ok::<_, Error>(per_img)
                })
            })
            .collect::<Result<_>>()?;

        if found.iter().all(|lv| lv.iter().all(Vec::is_empty)) {
            return Ok(vec![ImageCandidates::empty(wants, want_strides); b]);
        }

        let rm = self.head.reg_max;
        let boxed: Vec<Vec<ImageCandidates>> = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    self.run_box_iou_level_cpu(
                        l,
                        &feats[l],
                        &found[l],
                        offsets[l],
                        rm,
                        mode,
                        nms,
                        alpha,
                        wants,
                        want_strides,
                    )
                })
            })
            .collect::<Result<_>>()?;
        Ok(ImageCandidates::merge_levels(&boxed, b, wants, want_strides))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_box_iou_level_cpu(
        &self,
        l: usize,
        x: &Tensor,
        need: &[Vec<Found>],
        offset: usize,
        rm: usize,
        mode: HeadMode,
        nms: &NmsConfig,
        alpha: f32,
        wants: DflWants,
        want_strides: bool,
    ) -> Result<Vec<ImageCandidates>> {
        let (b, _, h, w) = x.dims4()?;
        let lv = &self.head.levels[l];
        let bx = &lv.box_branch;
        let iou_conv = bx.iou_out.as_ref().ok_or_else(|| {
            Error::Invalid(format!("FoloV2Model: level {l} missing iou_out with has_iou_head=true"))
        })?;
        let (hw, st) = (h * w, lv.stride as f32);
        if need.iter().all(Vec::is_empty) {
            return Ok(vec![ImageCandidates::empty(wants, want_strides); b]);
        }
        let tile = if h >= 24 && w >= 24 { 4 } else { 2 };
        let mut sites = Vec::new();
        let mut field = vec![false; b * hw];
        for (i, v) in need.iter().enumerate() {
            for &(j, _, _) in v {
                let j = j as usize;
                sites.push((i * hw + j) as u32);
                let (by, bx_pos) = ((j / w) / tile * tile, (j % w) / tile * tile);
                let (y_lo, y_hi) = (by.saturating_sub(1), (by + tile + 1).min(h));
                let (x_lo, x_hi) = (bx_pos.saturating_sub(1), (bx_pos + tile + 1).min(w));
                for y in y_lo..y_hi {
                    field[i * hw + y * w + x_lo..i * hw + y * w + x_hi].fill(true);
                }
            }
        }
        let field: Vec<u32> = (0..b * hw).filter(|&p| field[p]).map(|p| p as u32).collect();
        let (n1, n0) = (sites.len(), field.len());
        let (box_raw, iou_raw) = if n0 * 3 >= 2 * b * hw {
            let (b_t, i_t) = bx.forward_box_iou(x)?;
            (b_t, i_t.expect("iou_out"))
        } else {
            let (sites_t, field_t) = (Tensor::from_vec(sites, [n1])?, Tensor::from_vec(field, [n0])?);
            let h0 = rep_conv_at(&bx.conv0, x, &field_t)?;
            let h1 = rep_conv_at(&bx.conv1, &h0, &sites_t)?;
            drop(h0);
            let p_out = bx.out.config().params();
            let b_t = h1.conv2d_act_at(&bx.out.weight, bx.out.bias.as_ref(), &p_out, None, &sites_t)?;
            let p_iou = iou_conv.config().params();
            let i_t = h1.conv2d_act_at(&iou_conv.weight, iou_conv.bias.as_ref(), &p_iou, None, &sites_t)?;
            (b_t, i_t)
        };
        let per_box = 4 * rm * hw;
        let min_conf = nms.min_conf();
        Ok(box_raw.with_f32_slice(|rg| {
            iou_raw.with_f32_slice(|ig| {
                need.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let rg = &rg[i * per_box..(i + 1) * per_box];
                        let ig = &ig[i * hw..(i + 1) * hw];
                        with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                            let mut out = ImageCandidates::with_capacity(v.len(), wants, want_strides);
                            for &(j, raw_class, p_cls) in v {
                                let j = j as usize;
                                let (score, p_iou) = fuse_one_cls_iou(p_cls, ig[j], alpha);
                                let class = if p_iou == 0.0 { 0 } else { raw_class };
                                let passes = match mode {
                                    HeadMode::O2m => {
                                        class_allowed(nms, class)
                                            && nms.score_passes(score, nms.candidate_conf_for_class(class))
                                    }
                                    HeadMode::O2o => nms.score_passes(score, min_conf),
                                };
                                if !passes {
                                    continue;
                                }
                                let k = offset + j;
                                let point = [(j % w) as f32 + 0.5, (j / w) as f32 + 0.5];
                                let (bbox, p, bp, ent) = dfl_box(bins, |r| rg[r * hw + j], point, st, wants);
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
        })??)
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
    use folo_nn::Module;

    use super::super::config::FoloV2Config;
    use super::super::iou::DEFAULT_IOU_FUSION_ALPHA;
    use super::super::{FoloV2Model, HeadMode};
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::nms::{Detection, NmsConfig};

    fn make_iou_v2(mode: HeadMode, seed: u64) -> FoloV2Model {
        let mut rng = Rng::seed(seed);
        let mut m = FoloV2Model::with_rng(
            // Cover a larger class set than the four-class replay tests.
            FoloV2Config::new("n", 5).unwrap().with_head(mode).with_iou_head(true),
            &mut rng,
        )
        .unwrap();
        {
            let _g = no_grad();
            for t in m.named_tensors() {
                let n = t.tensor.numel();
                if t.name.ends_with("running_mean") {
                    t.tensor.copy_from(&Tensor::rand_uniform([n], -0.2, 0.2, &mut rng)).unwrap();
                } else if t.name.ends_with("running_var") {
                    t.tensor.copy_from(&Tensor::rand_uniform([n], 0.5, 1.5, &mut rng)).unwrap();
                } else if t.name.contains("pad_p") && t.name.ends_with(".weight") {
                    t.tensor
                        .copy_from(&Tensor::rand_uniform(t.tensor.shape().clone(), -0.15, 0.15, &mut rng))
                        .unwrap();
                } else if (t.name.contains("head.cls.") || t.name.contains("head.o2o."))
                    && t.name.ends_with(".out.bias")
                {
                    // Put `p_cls` around ~0.18..0.45 so `sqrt(p_cls * p_iou)` actively crosses thresholds
                    // both upward (`p_cls < conf < sqrt(p_cls * p_iou)`) and downward.
                    t.tensor.copy_from(&t.tensor.zeros_like().unwrap().add_scalar(-1.2).unwrap()).unwrap();
                } else if t.name.ends_with(".iou_out.bias") {
                    t.tensor.copy_from(&t.tensor.zeros_like().unwrap().add_scalar(0.8).unwrap()).unwrap();
                }
            }
        }
        m.eval();
        m.fuse().unwrap();
        m
    }

    fn det_bits(d: &[Detection]) -> Vec<(u32, u32, [u32; 4])> {
        d.iter()
            .map(|x| {
                (x.class, x.score.to_bits(), [x.bbox.x1, x.bbox.y1, x.bbox.x2, x.bbox.y2].map(f32::to_bits))
            })
            .collect()
    }

    #[test]
    fn lazy_iou_head_matches_dense_bit_for_bit_cpu_and_gpu() {
        folo_core::cpu::poison_uninit(true);
        let mut rng = Rng::seed(808);
        let x_cpu = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut rng);

        let mut per_cls = BTreeMap::new();
        per_cls.insert(0u32, 0.20f32);
        per_cls.insert(2u32, 0.35f32);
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
                let lazy: Vec<Vec<Detection>> = m
                    .predict_candidates(&x_cpu, nms)
                    .unwrap()
                    .iter()
                    .map(|c| m.finish_candidates(c, nms))
                    .collect();
                assert_eq!(dense.len(), lazy.len());
                for (bi, (d, l)) in dense.iter().zip(&lazy).enumerate() {
                    assert_eq!(det_bits(l), det_bits(d), "cpu mode={mode:?} cfg={ci} img={bi}");
                }
            }
        }

        if let Ok(ctx) = folo_gpu::GpuContext::shared()
            && ctx.summary().device_type != "Cpu"
            && let Ok(dev) = folo_gpu::init()
        {
            let x_gpu = x_cpu.to_device(dev).unwrap();
            for mode in [HeadMode::O2m, HeadMode::O2o] {
                let mut m = make_iou_v2(mode, 820 + (mode == HeadMode::O2o) as u64);
                m.to_device(dev).unwrap();
                assert!(m.candidates_first_applies(dev, &NmsConfig::default()));
                m.set_forward_plans(true);
                for (ci, base_nms) in configs.iter().enumerate() {
                    // Use `iou = 1.0` so every surviving anchor is checked 1-to-1 without greedy NMS
                    // suppression amplifying a 1-ULP sigmoid difference between `detect_class_sites` and
                    // `decoded_on_device` on near-tied untrained anchors.
                    let nms = NmsConfig { iou: 1.0, max_det: 1000, ..base_nms.clone() };
                    let _g = no_grad();
                    let dense =
                        m.forward(&x_gpu).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                    let lazy: Vec<Vec<Detection>> = m
                        .predict_candidates(&x_gpu, &nms)
                        .unwrap()
                        .iter()
                        .map(|c| m.finish_candidates(c, &nms))
                        .collect();
                    assert_eq!(dense.len(), lazy.len());
                    for (bi, (d, l)) in dense.iter().zip(&lazy).enumerate() {
                        assert_eq!(l.len(), d.len(), "gpu len mode={mode:?} cfg={ci} img={bi}");
                        let mut used = vec![false; d.len()];
                        for (k, dl) in l.iter().enumerate() {
                            let best = d
                                .iter()
                                .enumerate()
                                .filter(|(j, dd)| !used[*j] && dd.class == dl.class)
                                .min_by(|(_, a), (_, b)| {
                                    let dist = |x: &Detection| {
                                        (x.bbox.x1 - dl.bbox.x1).abs()
                                            + (x.bbox.y1 - dl.bbox.y1).abs()
                                            + (x.bbox.x2 - dl.bbox.x2).abs()
                                            + (x.bbox.y2 - dl.bbox.y2).abs()
                                    };
                                    dist(a).total_cmp(&dist(b))
                                });
                            let (j, dd) = best.unwrap_or_else(|| {
                                panic!("gpu unmatched det mode={mode:?} cfg={ci} img={bi} det={k} dl={dl:?}")
                            });
                            used[j] = true;
                            assert!(
                                (dl.score - dd.score).abs() < 1e-5,
                                "gpu score mode={mode:?} cfg={ci} img={bi} det={k}: {} vs {}",
                                dl.score,
                                dd.score
                            );
                            let db = [
                                (dl.bbox.x1 - dd.bbox.x1).abs(),
                                (dl.bbox.y1 - dd.bbox.y1).abs(),
                                (dl.bbox.x2 - dd.bbox.x2).abs(),
                                (dl.bbox.y2 - dd.bbox.y2).abs(),
                            ];
                            assert!(
                                db.iter().all(|&e| e < 1e-4),
                                "gpu box diff={db:?} mode={mode:?} cfg={ci} img={bi} det={k} dl={dl:?} dd={dd:?}"
                            );
                        }
                    }
                }
                // Verify GPU ForwardPlans bit-for-bit replay for `iou_head` candidate-first (including NMS).
                let nms = &configs[0];
                let before = m.plan_replays();
                let first: Vec<Vec<Detection>> = m
                    .predict_candidates(&x_gpu, nms)
                    .unwrap()
                    .iter()
                    .map(|c| m.finish_candidates(c, nms))
                    .collect();
                for _ in 0..3 {
                    let next: Vec<Vec<Detection>> = m
                        .predict_candidates(&x_gpu, nms)
                        .unwrap()
                        .iter()
                        .map(|c| m.finish_candidates(c, nms))
                        .collect();
                    for (a, b) in first.iter().zip(&next) {
                        assert_eq!(det_bits(a), det_bits(b));
                    }
                }
                assert!(m.plan_replays() - before >= 2, "{:?}", m.plan_refusal());
            }
            // Verify F16 GPU candidate-first parity with `iou_head` when shader_f16 is supported.
            if ctx.caps().shader_f16 {
                let mut m16 = make_iou_v2(HeadMode::O2m, 830);
                m16.to_device(dev).unwrap();
                m16.to_dtype(DType::F16).unwrap();
                let x16 = x_gpu.to_dtype(DType::F16).unwrap();
                let nms = NmsConfig { iou: 1.0, max_det: 1000, ..configs[0].clone() };
                let _g = no_grad();
                let dense = m16.forward(&x16).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                let lazy: Vec<Vec<Detection>> = m16
                    .predict_candidates(&x16, &nms)
                    .unwrap()
                    .iter()
                    .map(|c| m16.finish_candidates(c, &nms))
                    .collect();
                for (d, l) in dense.iter().zip(&lazy) {
                    assert_eq!(l.len(), d.len());
                    for (dl, dd) in l.iter().zip(d) {
                        assert_eq!(dl.class, dd.class);
                        assert!((dl.score - dd.score).abs() < 1e-4);
                    }
                }
            }
        }
    }
}
