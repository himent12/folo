//! CPU candidate-first prediction for [`FoloV2Model`] (docs/MODEL.md §9.5): the `LazyAlignHead` class branches
//! (`ClsBranchV2` or `O2oClsLevel` with `PeakSuppress`) run densely, surviving candidates are extracted straight
//! from each level's class map, and the fused `BoxBranchV2` (`2 × WS-QARepConv3x3` + `1×1 out`) runs only at
//! surviving candidate sites via [`Tensor::conv2d_act_at_tiles`] / [`Tensor::conv2d_act_at`].

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{Error, Forward, Module, Result};

use super::blocks::WsQARepConv3x3;
use super::{FoloV2Model, HeadMode};
use crate::model::ImageCandidates;
use crate::model::lazy::{extract_cls_candidates, predict_candidates_cpu_levels, run_box_branch_at};
use crate::model::predict::DflWants;
use crate::nms::{Detection, NmsConfig};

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
    /// model, single-label, without `iou_head` (which fuses per-anchor localization quality logits with class
    /// probabilities before thresholding), on CPU (`F32`) or a GPU (`F32` / `F16`, excluding DX12 software
    /// adapters where WARP crashes in site kernels).
    pub fn candidates_first_applies(&self, device: Device, nms: &NmsConfig) -> bool {
        self.fused
            && !self.is_training()
            && !nms.multi_label
            && !self.head.has_iou_head
            && !crate::model::lazy_gpu::is_dx12_software_adapter(device)
            && (!device.is_cpu() || self.dtype() == DType::F32)
    }

    /// Candidate-first prediction of `[B, in_channels, H, W]` with [`FoloV2Model::head_mode`]: bit-for-bit
    /// identical to the dense [`super::HeadOutputV2::detections`] path on both CPU and GPU while skipping
    /// `BoxBranchV2` on non-candidate anchors.
    pub fn predict_candidates(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<ImageCandidates>> {
        if !self.candidates_first_applies(x.device(), nms) {
            return Err(Error::Invalid(
                "FoloV2Model::predict_candidates needs a fused eval-mode model (CPU F32 or GPU), single-label, without iou_head"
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
                "FoloV2Model::predict_candidates needs a fused CPU F32 eval-mode model, single-label, without iou_head"
                    .into(),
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
