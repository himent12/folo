//! CPU candidate-first prediction for [`FoloV2Model`] (docs/MODEL.md §9.5): the `LazyAlignHead` class branches
//! (`ClsBranchV2` or `O2oClsLevel` with `PeakSuppress`) run densely, surviving candidates are extracted straight
//! from each level's class map, and the fused `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at
//! surviving candidate sites via [`Tensor::conv2d_act_at_tiles`] / [`Tensor::conv2d_act_at`].

use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_nn::{Error, Module, Result};
use rayon::prelude::*;

use super::blocks::WsQARepConv3x3;
use super::iou::{DEFAULT_IOU_FUSION_ALPHA, fuse_one_cls_iou, iou_pre_conf};
use super::{FoloV2Model, HeadMode};
use crate::model::ImageCandidates;
use crate::model::attn_simd::with_stack_or_heap;
use crate::model::lazy::{
    build_sparse_sites_and_field, extract_cls_candidates, predict_candidates_cpu_levels, run_box_branch_at,
};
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
            && self.head.fdr.is_none()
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
        let (mode, alpha) = (self.head_mode, DEFAULT_IOU_FUSION_ALPHA);
        let (wants, want_strides) = (DflWants::for_mode(mode, nms), DflWants::wants_strides(mode, nms));
        let cand_conf = nms.candidate_conf_for(mode);
        let pre_conf = iou_pre_conf(cand_conf, alpha);
        let o2o = mode == HeadMode::O2o;
        let hw = [0, 1, 2].map(|l| feats[l].dims()[2] * feats[l].dims()[3]);
        let offsets = [0, hw[0], hw[0] + hw[1]];

        let found: Vec<Vec<Vec<Found>>> = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    let x = &feats[l];
                    let (b, _, h, w) = x.dims4()?;
                    let cls = self.head.forward_cls_level(l, x, o2o)?;
                    let mut per_img =
                        extract_cls_candidates(&cls, b, h * w, self.head.num_classes, pre_conf)?;
                    if mode == HeadMode::O2m && cand_conf >= 0.0 {
                        for v in &mut per_img {
                            v.retain(|&(_, c, p_cls)| {
                                class_allowed(nms, c)
                                    && p_cls
                                        > iou_pre_conf(
                                            nms.strict_floor(nms.candidate_conf_for_class(c)),
                                            alpha,
                                        )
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
        Ok(ImageCandidates::merge_levels(&boxed, b, wants, want_strides, self.config.dfl_margin))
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
        let got = m
            .run_box_iou_level_cpu(
                2,
                &feat,
                &need,
                0,
                m.head.reg_max,
                HeadMode::O2m,
                &nms,
                DEFAULT_IOU_FUSION_ALPHA,
                m.dfl_wants(&nms),
                m.wants_strides(&nms),
            )
            .unwrap();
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
