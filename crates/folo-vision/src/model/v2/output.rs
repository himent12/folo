//! Raw forward output [`HeadOutputV2`] of [`super::FoloV2Model`] with DFL decode, IoU quality fusion, and
//! NMS / top-k post-processing.

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{Error, Result};
use rayon::prelude::*;

use super::iou::{DEFAULT_IOU_FUSION_ALPHA, fuse_cls_iou_scores};
use crate::boxes::Xyxy;
use crate::decode::Anchors;
use crate::model::{HeadMode, HeadOutput};
use crate::nms::{Detection, NmsConfig, postprocess_with_inputs};

/// Raw forward output of [`super::FoloV2Model`].
///
/// Mirrors [`HeadOutput`] with the opt-in [`HeadOutputV2::iou_raw`] localization-quality logit tensor
/// (`[B, 1, A]`), and converts cleanly into [`HeadOutput`] via [`HeadOutputV2::into_head_output`].
#[derive(Clone)]
pub struct HeadOutputV2 {
    /// `[B, 4·reg_max, A]`: DFL logits (strictly `64` channels for `reg_max = 16`).
    pub box_raw: Tensor,
    /// `[B, nc, A]`: class logits of [`HeadOutputV2::mode`].
    pub cls_raw: Tensor,
    /// Optional `[B, 1, A]` geometric localization-quality logits (when `config.iou_head == true`).
    pub iou_raw: Option<Tensor>,
    /// Intermediate Looped-FDR box logits `[L^(0), ..., L^(K-1)]` (each `[B, 4·reg_max, A]`) emitted
    /// during training when `config.fdr_loops >= 1` for GO-LSD self-distillation; empty otherwise.
    pub aux_box_raw: Vec<Tensor>,
    /// Branch producing `box_raw` and `cls_raw`.
    pub mode: HeadMode,
    /// In training mode on an `o2o` model, the one-to-one `(box_raw, cls_raw)` outputs.
    pub o2o: Option<(Tensor, Tensor)>,
    /// Anchors for this input spatial size (8,400 at 640×640).
    pub anchors: Anchors,
    /// DFL bins per side.
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
}

type DecodedBatch = Vec<(Vec<Xyxy>, Vec<f32>)>;
pub(in crate::model) type DecodedWithIou = (DecodedBatch, Vec<f32>, Option<Vec<f32>>);

impl HeadOutputV2 {
    /// Whether compact GPU quality fusion preserves the requested selection semantics.
    ///
    /// Soft and Matrix NMS skip non-finite classes before selecting an O2m winner. A
    /// GPU can also flush a tiny sigmoid/product before the square root lifts it
    /// above a very small cutoff. Inclusive thresholds can be the exact scores
    /// returned by validation. Preserve reference arithmetic in all three cases.
    pub fn gpu_iou_candidates_apply(mode: HeadMode, nms: &NmsConfig, alpha: f32) -> bool {
        alpha == DEFAULT_IOU_FUSION_ALPHA
            && !nms.multi_label
            && !nms.conf_inclusive
            && !(mode == HeadMode::O2m && nms.nms_kind.is_soft())
            && nms.candidate_conf_for(mode) > f32::MIN_POSITIVE.sqrt()
    }

    /// Batch size `B`.
    pub fn batch(&self) -> usize {
        self.box_raw.dims()[0]
    }

    /// Anchors per image `A`.
    pub fn num_anchors(&self) -> usize {
        self.anchors.len()
    }

    /// Convert into v1's [`HeadOutput`] for compatibility with existing decode/NMS/loss utilities.
    pub fn into_head_output(self) -> HeadOutput {
        HeadOutput {
            box_raw: self.box_raw,
            cls_raw: self.cls_raw,
            mode: self.mode,
            o2o: self.o2o,
            anchors: self.anchors,
            reg_max: self.reg_max,
            num_classes: self.num_classes,
        }
    }

    /// Validate `box_raw`, `cls_raw`, `anchors`, and optional `iou_raw` shapes before decoding.
    fn check_decode_shapes(&self, check_iou: bool) -> Result<(usize, usize, usize)> {
        let (b, a, nc, rm) = (self.batch(), self.num_anchors(), self.num_classes, self.reg_max);
        if nc == 0 || rm < 2 {
            return Err(Error::Invalid(format!("HeadOutputV2: invalid num_classes={nc} or reg_max={rm}")));
        }
        if self.anchors.strides.len() != a
            || self.box_raw.dims() != [b, 4 * rm, a]
            || self.cls_raw.dims() != [b, nc, a]
        {
            return Err(Error::Invalid(format!(
                "HeadOutputV2: box_raw {:?} / cls_raw {:?} do not match {a} anchors (nc={nc}, reg_max={rm})",
                self.box_raw.dims(),
                self.cls_raw.dims()
            )));
        }
        if check_iou
            && let Some(iou_raw) = &self.iou_raw
            && iou_raw.dims() != [b, 1, a]
        {
            return Err(Error::Invalid(format!(
                "HeadOutputV2: iou_raw {:?} does not match [{b}, 1, {a}]",
                iou_raw.dims()
            )));
        }
        Ok((b, a, nc))
    }

    fn check_iou_alpha(ctx: &str, iou_alpha: f32) -> Result<()> {
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(Error::Invalid(format!("{ctx}: iou_alpha must be in 0..=1, got {iou_alpha}")));
        }
        Ok(())
    }

    fn fuse_iou_batch(
        decoded: &mut [(Vec<Xyxy>, Vec<f32>)],
        iou_vals: &[f32],
        a: usize,
        nc: usize,
        iou_alpha: f32,
    ) {
        for ((_, scores), iou_img) in decoded.iter_mut().zip(iou_vals.chunks_exact(a)) {
            fuse_cls_iou_scores(scores, iou_img, nc, iou_alpha);
        }
    }

    pub(in crate::model) fn download_decoded_with_iou(
        head: &HeadOutput,
        iou_raw: &Tensor,
        extra: Option<&Tensor>,
        a: usize,
        nc: usize,
        iou_alpha: f32,
    ) -> Result<Option<DecodedWithIou>> {
        let dev = head.box_raw.device();
        let Some(ctx) =
            (!dev.is_cpu() && iou_raw.device() == dev).then(|| folo_gpu::context_for(dev)).flatten()
        else {
            return Ok(None);
        };
        let _g = no_grad();
        let dec_t = head.decoded_on_device()?;
        let iou_f32 = iou_raw.to_dtype(DType::F32)?;
        let mut dl: Vec<&Tensor> = Vec::with_capacity(3);
        dl.push(&dec_t);
        dl.push(&iou_f32);
        if let Some(s) = extra {
            dl.push(s);
        }
        let mut host = folo_gpu::download_many(&ctx, &dl)?;
        let extra_raw = extra.map(|_| host.pop().expect("aux stats").to_vec::<f32>()).transpose()?;
        let iou_vals = host.pop().expect("iou_raw").to_vec::<f32>()?;
        let all = host.pop().expect("decoded").to_vec::<f32>()?;
        let mut decoded = HeadOutput::split_decoded(&all, a, nc);
        if iou_alpha > 0.0 {
            Self::fuse_iou_batch(&mut decoded, &iou_vals, a, nc, iou_alpha);
        }
        Ok(Some((decoded, iou_vals, extra_raw)))
    }

    /// Decode every image's `(boxes [A], scores [A, nc])` in input pixels, fusing `iou_raw` with exponent
    /// `iou_alpha` in `0..=1` (`p_cls^(1 - alpha) * sigmoid(iou_raw)^alpha`) when `iou_raw` is present and
    /// `iou_alpha > 0`.
    pub fn decode_images(&self, iou_alpha: f32) -> Result<Vec<(Vec<Xyxy>, Vec<f32>)>> {
        Self::check_iou_alpha("HeadOutputV2::decode_images", iou_alpha)?;
        let (b, a, nc) = self.check_decode_shapes(iou_alpha > 0.0)?;
        if a == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); b]);
        }
        let head = self.clone().into_head_output();
        let Some(iou_raw) = self.iou_raw.as_ref().filter(|_| iou_alpha > 0.0) else {
            return head.decode_images();
        };
        if let Some((decoded, _, _)) =
            Self::download_decoded_with_iou(&head, iou_raw, None, a, nc, iou_alpha)?
        {
            return Ok(decoded);
        }
        let _g = no_grad();
        let mut decoded = head.decode_images()?;
        let iou_host = if iou_raw.device().is_cpu() {
            iou_raw.to_dtype(DType::F32)?
        } else {
            iou_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?
        };
        Self::fuse_iou_batch(&mut decoded, &iou_host.to_vec::<f32>()?, a, nc, iou_alpha);
        Ok(decoded)
    }

    /// Decode and post-process every image into detections, fusing `iou_raw` with exponent `iou_alpha` in
    /// `0..=1` when `iou_raw` is present and `iou_alpha > 0`, and forwarding raw `iou_raw` logits into
    /// post-rescoring calibration when `nms.iou_rank_blend > 0`. When `iou_raw` is `None` or both
    /// `iou_alpha == 0.0` and `nms.iou_rank_blend == 0.0`, delegates straight to [`HeadOutput::detections`].
    pub fn detections(&self, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Vec<Detection>>> {
        Self::check_iou_alpha("HeadOutputV2::detections", iou_alpha)?;
        if !nms.iou_rank_blend.is_finite() || !(0.0..=1.0).contains(&nms.iou_rank_blend) {
            return Err(Error::Invalid(format!(
                "HeadOutputV2::detections: iou_rank_blend must be in 0..=1, got {}",
                nms.iou_rank_blend
            )));
        }
        if nms.iou_rank_blend > 0.0 && iou_alpha > 0.0 {
            return Err(Error::Invalid(format!(
                "HeadOutputV2::detections: iou_rank_blend ({}) requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}",
                nms.iou_rank_blend
            )));
        }
        if let Some(table) = &nms.rank_table {
            if nms.score != crate::fusion::ScoreRule::DflRank {
                return Err(Error::Invalid(format!(
                    "HeadOutputV2::detections: rank_table requires ScoreRule::DflRank, got {}",
                    nms.score.as_str()
                )));
            }
            if table.is_iou_aware() {
                if iou_alpha > 0.0 {
                    return Err(Error::Invalid(format!(
                        "HeadOutputV2::detections: 27-feature IoU rank_table requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
                    )));
                }
                if self.iou_raw.is_none() {
                    return Err(Error::Invalid(
                        "HeadOutputV2::detections: 27-feature IoU rank_table requires iou_raw from a model with iou_head".into(),
                    ));
                }
            }
        }
        let want_iou_logits = nms.wants_iou_logits();
        let need_iou = iou_alpha > 0.0 || want_iou_logits;
        let (b, a, nc) = self.check_decode_shapes(need_iou)?;
        if a == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let head = self.clone().into_head_output();
        let Some(iou_raw) = self.iou_raw.as_ref().filter(|_| need_iou) else {
            return head.detections(nms);
        };
        let (mode, dev) = (self.mode, self.box_raw.device());
        let _g = no_grad();
        if !dev.is_cpu()
            && !want_iou_logits
            && Self::gpu_iou_candidates_apply(mode, nms, iou_alpha)
            && let Some(imgs) = head.candidates_on_device_with_iou(nms, Some(iou_raw), iou_alpha)?
        {
            return Ok(imgs.into_par_iter().map(|c| c.finish(mode, nms)).collect());
        }
        let aux_out = head.dfl_aux_outputs(nms)?;
        let stats_t = aux_out.device_stats_tensor().filter(|s| s.device() == dev);
        let (aux, decoded, iou_vals) = if let Some((decoded, iou_vals, stats_raw)) =
            Self::download_decoded_with_iou(&head, iou_raw, stats_t, a, nc, iou_alpha)?
        {
            (aux_out.finish_with_stats(stats_raw)?, decoded, want_iou_logits.then_some(iou_vals))
        } else {
            let aux = aux_out.download()?;
            let mut decoded = head.decode_images()?;
            let iou_host = if iou_raw.device().is_cpu() {
                iou_raw.to_dtype(DType::F32)?
            } else {
                iou_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?
            };
            let iou_vals = iou_host.to_vec::<f32>()?;
            if iou_alpha > 0.0 {
                Self::fuse_iou_batch(&mut decoded, &iou_vals, a, nc, iou_alpha);
            }
            (aux, decoded, want_iou_logits.then_some(iou_vals))
        };
        Ok(decoded
            .into_par_iter()
            .enumerate()
            .map(|(i, (b, s))| {
                let mut dfl = aux.inputs(i);
                dfl.iou_logits = iou_vals.as_deref().map(|v| &v[i * a..(i + 1) * a]);
                postprocess_with_inputs(&b, &s, dfl, nc, nms, mode)
            })
            .collect())
    }
}
