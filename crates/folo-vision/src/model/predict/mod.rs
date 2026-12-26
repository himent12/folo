//! Decoding and the raw prediction path (docs/MODEL.md §6.4, §9.3): forward, decode (on the CPU with
//! [`crate::decode`], or as tensor ops on the outputs' device), then NMS on the host.
//!
//! Files: `dfl_aux.rs` (per-anchor DFL side/bin precisions and Shannon entropy, host and device),
//! `multi_label.rs` (CPU multi-label candidate extraction and decode). This file
//! holds [`HeadOutput`] decode/candidate extraction and [`FoloModel::predict_raw`] / `predict_detections`.

mod dfl_aux;
mod multi_label;

pub(crate) use multi_label::MultiLabelRows;

pub(crate) use dfl_aux::{DflAux, DflAuxOutputs, DflWants, dfl_box};
pub(super) use dfl_aux::{
    bin_precision_from_moments, dfl_stats_channels, dfl_stats_with, entropy_from_stats, moment_bins,
    precision_from_moments,
};

use folo_core::backend::{DETECT_RECORD_WORDS, View};
use folo_core::{CpuStorage, DType, DetectDecode, Device, Tensor, no_grad};
use folo_nn::{Error, Module, Result};
use rayon::prelude::*;

use super::attn_simd::with_stack_or_heap;
use super::lazy_gpu::{device_anchors_tensor, device_bins, device_decode_consts};
use super::{FoloModel, HeadMode, HeadOutput, ImageCandidates};
use crate::boxes::Xyxy;
use crate::decode::{decode_head, sigmoid};
use crate::nms::{
    Candidate, Detection, DflInputs, NmsConfig, nms_candidates_with_inputs, postprocess_with_inputs,
    topk_candidates,
};

/// Records per image in the first download of [`HeadOutput::detections`]' device path: the counts and up to
/// this many candidates of every image come back in one readback; an image with more takes a second one.
pub const CANDIDATE_READBACK: usize = 1024;

/// Anchors per task of the CPU candidate extraction ([`HeadOutput::detections`] on the CPU): 8400 anchors at
/// 640 px make nine blocks, and a block's running class maximum (4 KiB) stays in L1.
pub(super) const CPU_DECODE_BLOCK: usize = 1024;

/// An anchor that passes the single-label confidence test: `(anchor, best class, its score)`.
pub(super) type Found = (u32, u32, f32);

/// The single-label candidates among anchors `j0..j1` (at most [`CPU_DECODE_BLOCK`] of them) of one image's
/// channel-major class logits `cl` (`[nc, a]`), appended to `out` in anchor order: a running maximum of the
/// logits per anchor, then the full extraction of `non_max_suppression` (sigmoid of every class, first maximum,
/// `> conf`) only for anchors whose largest logit could pass. The sigmoid is monotonic, so a skipped anchor has no
/// score above `conf` (a NaN first score never passes either).
pub(super) fn single_label_block(
    cl: &[f32],
    a: usize,
    j0: usize,
    j1: usize,
    conf: f32,
    out: &mut Vec<Found>,
) {
    let nc = cl.len() / a;
    let mut best = [0f32; CPU_DECODE_BLOCK];
    let best = &mut best[..j1 - j0];
    best.copy_from_slice(&cl[j0..j1]);
    for row in cl.chunks_exact(a).skip(1) {
        for (m, &v) in best.iter_mut().zip(&row[j0..j1]) {
            // The first NaN suppresses this anchor, subsequent NaNs never win.
            // Use the same ordered comparison as the exact score pass.
            *m = if v > *m { v } else { *m };
        }
    }
    // Precompute a conservative logit lower bound for `0 < conf < 1` so we skip `sigmoid(m)` (`exp`) for almost
    // all 8,400 anchors while leaving out-of-range thresholds (including `conf < 0` with `-inf` logits) to the
    // exact sigmoid test below (100% bit-identical).
    let logit_bound = if conf > 0.0 && conf < 1.0 {
        let c = f64::from(conf);
        Some(((c / (1.0 - c)).ln() as f32) - 1e-3)
    } else {
        None
    };
    for (j, &m) in (j0..j1).zip(best.iter()) {
        if let Some(bound) = logit_bound
            && (m <= bound || m.is_nan())
        {
            continue;
        }
        // A margin of a few ulp, so even a libm `exp` that is not monotonic cannot skip a candidate; the exact
        // test follows.
        let may_pass = sigmoid(m) * (1.0 + 1e-6) + 1e-30 > conf;
        if !may_pass {
            continue;
        }
        // Skip `sigmoid` (`exp`) whenever `v <= bl - 1e-3` (monotonicity guarantees `sigmoid(v) <= bs`).
        let mut bl = cl[j];
        if bl.is_nan() {
            continue;
        }
        let (mut bc, mut bs) = (0usize, sigmoid(bl));
        for c in 1..nc {
            let v = cl[c * a + j];
            if v > bl - 1e-3 {
                let s = sigmoid(v);
                if s > bs {
                    (bc, bl, bs) = (c, v, s);
                }
            }
        }
        if bs > conf {
            out.push((j as u32, bc as u32, bs)); // never for NaN
        }
    }
}

/// The single-label post-process of one image's candidates (sorted by anchor) for the branch `mode`: NMS for
/// `o2m` (with optional per-candidate [`DflInputs`], parallel to `cands`), §6.6's top-k for `o2o`.
pub(super) fn finish_candidates(
    mode: HeadMode,
    cands: &[Candidate],
    dfl: DflInputs<'_>,
    nms: &NmsConfig,
) -> Vec<Detection> {
    match mode {
        HeadMode::O2m => nms_candidates_with_inputs(cands, dfl, nms),
        HeadMode::O2o => topk_candidates(cands, nms),
    }
}

/// One image's decoded output, in network-input pixels (no letterbox inverse).
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePrediction {
    /// `[A]` decoded boxes, `xyxy`.
    pub boxes: Vec<Xyxy>,
    /// `[A, nc]` row-major class scores (post-sigmoid).
    pub scores: Vec<f32>,
    /// The post-processing output (NMS, or the top-k of an `o2o` head), sorted by descending score.
    pub detections: Vec<Detection>,
}

/// What [`FoloModel::predict_raw`] returns.
#[derive(Clone)]
pub struct RawPrediction {
    /// The raw head outputs.
    pub output: HeadOutput,
    /// Per image: decoded boxes and scores, and the detections after post-processing.
    pub images: Vec<ImagePrediction>,
}

/// `[B, C, A]` → host `[B, A, C]` (anchor-major, the layout [`crate::decode`] takes).
/// The tiled snapshot makes one copy without a Rayon join under the tensor read lock.
fn anchor_major(t: &Tensor) -> Result<Vec<f32>> {
    let t = if t.device() == Device::Cpu { t.clone() } else { t.to_device(Device::Cpu)? };
    Ok(folo_core::cpu::snapshot_f32(&t.to_dtype(DType::F32)?.transpose(1, 2)?)?)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn anchor_transpose_does_not_run_a_writer_under_its_read_lock() {
    // A 320px box map exceeds the parallel gather threshold. In a FIFO
    // pool a nested join would start the older writer on the reader's worker.
    let storage = Tensor::zeros([2, 64, 2100]);
    let boxes = storage.narrow(0, 0, 1).unwrap();
    let other = storage.narrow(0, 1, 1).unwrap();
    #[allow(deprecated)]
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    pool.spawn(move || {
        let (data, ()) =
            rayon::join(|| anchor_major(&boxes).unwrap(), || other.update_f32(|v| v.fill(1.)).unwrap());
        tx.send(data).unwrap();
    });
    let data = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer");
    assert_eq!(data, vec![0.; 64 * 2100]);
}

/// Validate a finite probability or blend weight in the closed unit interval.
pub(super) fn check_unit(ctx: &str, name: &str, val: f32) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(Error::Invalid(format!("{ctx}: {name} must be in 0..=1, got {val}")));
    }
    Ok(())
}

fn check_rank_table(
    ctx: &str,
    nms: &NmsConfig,
    has_iou_raw: bool,
    iou_alpha: f32,
    required: &str,
) -> Result<()> {
    let Some(table) = &nms.rank_table else { return Ok(()) };
    if nms.score != crate::fusion::ScoreRule::DflRank {
        return Err(Error::Invalid(format!(
            "{ctx}: rank_table requires ScoreRule::DflRank, got {}",
            nms.score.as_str()
        )));
    }
    if table.is_iou_aware() {
        if iou_alpha > 0.0 {
            return Err(Error::Invalid(format!(
                "{ctx}: 27-feature IoU rank_table requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
            )));
        }
        if !has_iou_raw {
            return Err(Error::Invalid(format!("{ctx}: 27-feature IoU rank_table requires {required}")));
        }
    }
    Ok(())
}

/// Check IoU weighting, rank blending and table compatibility before decoding.
pub(super) fn check_iou_detections(
    ctx: &str,
    nms: &NmsConfig,
    has_iou_raw: bool,
    iou_alpha: f32,
) -> Result<()> {
    check_unit(ctx, "iou_alpha", iou_alpha)?;
    check_unit(ctx, "iou_rank_blend", nms.iou_rank_blend)?;
    if nms.iou_rank_blend > 0.0 && iou_alpha > 0.0 {
        return Err(Error::Invalid(format!(
            "{ctx}: iou_rank_blend ({}) requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}",
            nms.iou_rank_blend
        )));
    }
    check_rank_table(ctx, nms, has_iou_raw, iou_alpha, "iou_raw from a model with iou_head")
}

impl HeadOutput {
    fn anchor_dimension_error(&self, a: usize) -> Error {
        Error::Invalid(format!(
            "HeadOutput: box_raw {:?} / cls_raw {:?} do not match {a} anchors",
            self.box_raw.dims(),
            self.cls_raw.dims()
        ))
    }

    /// Decode every image (MODEL.md §6.4): `(boxes [A], scores [A, nc])` in input pixels. CPU outputs are
    /// decoded on the CPU; outputs on another device are decoded there ([`HeadOutput::decode_on_device`])
    /// and downloaded once.
    pub fn decode_images(&self) -> Result<Vec<(Vec<Xyxy>, Vec<f32>)>> {
        let _g = no_grad();
        if !self.box_raw.device().is_cpu() {
            return self.decode_on_device();
        }
        let (a, nc, rm) = (self.num_anchors(), self.num_classes, self.reg_max);
        let reg = anchor_major(&self.box_raw)?;
        let cls = anchor_major(&self.cls_raw)?;
        if reg.len() != self.batch() * a * 4 * rm || cls.len() != self.batch() * a * nc {
            return Err(self.anchor_dimension_error(a));
        }
        Ok(reg
            .chunks_exact(a * 4 * rm)
            .zip(cls.chunks_exact(a * nc))
            .map(|(r, c)| decode_head(r, c, &self.anchors, rm, nc))
            .collect())
    }

    /// [`HeadOutput::decode_images`] as device tensor ops: the DFL softmax expectation, `ltrb` → `xyxy`
    /// around the anchor points times the stride, and the class sigmoid, assembled anchor-major as
    /// `[B, A, 4 + nc]` on the device so that only the decoded values are downloaded (about 60% of the raw
    /// head) and the host does no transpose. Same formulas as the CPU path (max-subtracted softmax). `F16`
    /// outputs (half-precision inference) are decoded in `F32`.
    pub fn decode_on_device(&self) -> Result<Vec<(Vec<Xyxy>, Vec<f32>)>> {
        let all = self.decoded_on_device()?.to_vec::<f32>()?;
        Ok(Self::split_decoded(&all, self.num_anchors(), self.num_classes))
    }

    /// The device half of [`HeadOutput::decode_on_device`]: the decoded `[B, A, 4 + nc]` tensor (a transposed
    /// view) on the outputs' device, not read back yet. Readers that cannot block (the browser) download it
    /// asynchronously and hand the values to [`HeadOutput::split_decoded`].
    pub fn decoded_on_device(&self) -> Result<Tensor> {
        let _g = no_grad();
        let (b, a, nc, rm) = (self.batch(), self.num_anchors(), self.num_classes, self.reg_max);
        if self.box_raw.dims() != [b, 4 * rm, a] || self.cls_raw.dims() != [b, nc, a] {
            return Err(self.anchor_dimension_error(a));
        }
        let dev = self.box_raw.device();
        let (box_raw, cls_raw) = (self.box_raw.to_dtype(DType::F32)?, self.cls_raw.to_dtype(DType::F32)?);
        let consts = device_decode_consts(dev, &self.anchors, rm)?;
        let points = consts.narrow(0, 0, 2 * a)?.reshape([1, 2, a])?;
        let stride = consts.narrow(0, 2 * a, a)?.reshape([1, 1, a])?;
        let bins = consts.narrow(0, 3 * a, rm)?.reshape([1, 1, rm, 1])?;
        let dist = box_raw.reshape([b, 4, rm, a])?.softmax(2)?.mul(&bins)?.sum(2, false)?; // [B, 4, A]
        let xy1 = points.sub(&dist.narrow(1, 0, 2)?)?;
        let xy2 = points.add(&dist.narrow(1, 2, 2)?)?;
        let boxes = Tensor::cat(&[&xy1, &xy2], 1)?.mul(&stride)?;
        let boxes = if self.anchors.dfl_margin > 0 {
            let lo = boxes.narrow(1, 0, 2)?;
            let hi = boxes.narrow(1, 2, 2)?;
            let delta =
                hi.sub(&lo)?.add_scalar(-0.5)?.mul_scalar(0.5)?.clamp(0., self.anchors.dfl_margin as f32)?;
            Tensor::cat(&[&lo.add(&delta)?, &hi.sub(&delta)?], 1)?
        } else {
            boxes
        };
        let scores = cls_raw.sigmoid()?;
        Ok(Tensor::cat(&[&boxes, &scores], 1)?.transpose(1, 2)?) // [B, A, 4 + nc]
    }

    /// Per image `(boxes [A], scores [A, nc])` from the host values of [`HeadOutput::decoded_on_device`]
    /// (`[B, A, 4 + nc]`, row-major).
    pub fn split_decoded(all: &[f32], a: usize, nc: usize) -> Vec<(Vec<Xyxy>, Vec<f32>)> {
        let row = 4 + nc;
        all.par_chunks_exact(a * row)
            .map(|img| {
                let boxes = img.chunks_exact(row).map(|r| Xyxy::new(r[0], r[1], r[2], r[3])).collect();
                let mut scores = Vec::with_capacity(a * nc);
                for r in img.chunks_exact(row) {
                    scores.extend_from_slice(&r[4..]);
                }
                (boxes, scores)
            })
            .collect()
    }

    /// The detections of every image (MODEL.md §6.4 decode, then §9.3 NMS with `nms`, or for one-to-one
    /// outputs, [`HeadOutput::mode`] `o2o`, §6.6's top-k with `nms.conf` and `nms.max_det` and no NMS), in
    /// network-input pixels, highest score first.
    ///
    /// On a device with the candidate kernel (the GPU) and without `multi_label`, the decode runs there in
    /// one kernel ([`Tensor::detect_candidates`], which reads `F16` outputs as they are and decodes in `F32`)
    /// and only the anchors whose best class scores `> conf` are
    /// downloaded: one readback of the counts plus up to [`CANDIDATE_READBACK`] records per image, a second
    /// one only for an image with more. On the CPU the F32 single-label and multi-label O2m paths prefilter
    /// anchors by class logits and decode boxes with their requested DFL statistics in one pass, with the
    /// same bits as [`HeadOutput::decode_images`]. Everything else decodes every anchor and runs
    /// [`crate::nms::non_max_suppression`] (or [`crate::nms::topk_detections`]). All paths give the same
    /// detections up to the device's float rounding.
    pub fn detections(&self, nms: &NmsConfig) -> Result<Vec<Vec<Detection>>> {
        check_rank_table("HeadOutput::detections", nms, false, 0.0, "a model with an iou_head")?;
        let _g = no_grad();
        if !nms.multi_label {
            let cands = if self.box_raw.device().is_cpu() {
                self.candidates_on_cpu(nms)?
            } else {
                self.candidates_on_device(nms)?
            };
            if let Some(imgs) = cands {
                return Ok(imgs.into_par_iter().map(|c| c.finish(self.mode, nms)).collect());
            }
        } else if let Some(rows) = self.multi_label_on_cpu(nms)? {
            return Ok(rows.into_par_iter().map(|r| r.finish(self.num_classes, nms)).collect());
        }
        let (nc, mode) = (self.num_classes, self.mode);
        let aux = self.dfl_aux_for(nms)?;
        Ok(self
            .decode_images()?
            .into_par_iter()
            .enumerate()
            .map(|(i, (b, s))| postprocess_with_inputs(&b, &s, aux.inputs(i), nc, nms, mode))
            .collect())
    }

    /// Single-label CPU candidate extraction from `F32` outputs, matching [`HeadOutput::candidates_on_device`]
    /// and [`HeadOutput::decode_images`]. Borrows channel-major images and gathers only strided class blocks.
    /// Returns `None` when shapes or dtypes require the full path.
    pub(crate) fn candidates_on_cpu(&self, nms: &NmsConfig) -> Result<Option<Vec<ImageCandidates>>> {
        let (b, _, _) = self.box_raw.dims3()?;
        let (a, nc, rm) = (self.num_anchors(), self.num_classes, self.reg_max);
        if self.box_raw.dims() != [b, 4 * rm, a] || self.cls_raw.dims() != [b, nc, a] || a == 0 || nc == 0 {
            return Ok(None);
        }
        if self.box_raw.dtype() != DType::F32 || self.cls_raw.dtype() != DType::F32 {
            return Ok(None);
        }
        let anchors = &self.anchors;
        let wants = self.dfl_wants(nms);
        let want_strides = self.wants_strides(nms);
        let cand_conf = nms.candidate_conf_for(self.mode);
        let blocks = a.div_ceil(CPU_DECODE_BLOCK);
        let tasks = b * blocks;
        let heads = [&self.cls_raw, &self.box_raw];
        let block = |views: &[View<'_>], k: usize| -> Result<ImageCandidates> {
            let (i, j0) = (k / blocks, k % blocks * CPU_DECODE_BLOCK);
            let found = scan_class_view(views[0], i, j0, (j0 + CPU_DECODE_BLOCK).min(a), cand_conf)?;
            let rg = views[1].storage.as_cpu("candidates_on_cpu")?.as_f32("candidates_on_cpu")?;
            let s = views[1].layout.strides();
            let base = views[1].layout.offset() + i * s[0];
            with_stack_or_heap::<f32, 16, _>(rm, 0., |bins| {
                let mut out = ImageCandidates::with_capacity(found.len(), wants, want_strides);
                for (anchor, class, score) in found {
                    let j = anchor as usize;
                    let (point, st) = (anchors.points[j], anchors.strides[j]);
                    let column = base + j * s[2];
                    let (bbox, p, bp, ent) = dfl_box(bins, |c| rg[column + c * s[1]], point, st, wants);
                    let bbox = bbox.remove_dfl_margin(anchors.dfl_margin);
                    out.push_cand(Candidate { anchor, class, score, bbox }, p, bp, ent, st);
                }
                Ok(out)
            })
        };
        // A Rayon join can run a pending writer on this worker. Borrow both heads only inside
        // a leaf, deduplicating aliases. A write between leaves invalidates the entire batch.
        if tasks > 1 {
            let before = heads.map(Tensor::storage_write_generation);
            let parts: Vec<_> =
                (0..tasks).into_par_iter().map(|k| Tensor::try_with_views(&heads, |v| block(v, k))).collect();
            if before == heads.map(Tensor::storage_write_generation) && parts.iter().all(Option::is_some) {
                return merge_candidate_blocks(parts.into_iter().flatten(), b, blocks).map(Some);
            }
        }
        // One block or a racing writer: read a single snapshot serially. Wait for a busy
        // storage without holding the other head's lock, then retry the pair.
        loop {
            if let Some(images) = Tensor::try_with_views(&heads, |v| {
                merge_candidate_blocks((0..tasks).map(|k| block(v, k)), b, blocks)
            }) {
                return images.map(Some);
            }
            for head in heads {
                head.with_view(|_| ());
            }
        }
    }

    /// The anchors as `[3, A]` on `dev`: point x, point y (grid units), stride.
    fn anchors_tensor(&self, dev: Device) -> Result<Tensor> {
        device_anchors_tensor(dev, &self.anchors, self.reg_max)
    }

    /// Every image's candidates (best class score `> nms.candidate_conf()`) with their boxes, in anchor order,
    /// decoded on the outputs' device ([`Tensor::detect_candidates`]), plus any requested DFL precisions,
    /// entropies and anchor strides; `None` when the device has no candidate kernel.
    ///
    /// When DFL stats are requested and candidates are sparse (`total_cands <= B · A / 4`), only the candidate
    /// columns of `box_raw` are gathered on the device before computing DFL stats (cutting compute and readback
    /// by up to 200× while preserving bit-for-bit parity with the dense column kernels).
    pub(super) fn candidates_on_device(&self, nms: &NmsConfig) -> Result<Option<Vec<ImageCandidates>>> {
        self.candidates_on_device_with_iou(nms, None, 0.0)
    }

    /// Compact dense decode using the same score and DFL arithmetic as the site kernels.
    pub(super) fn candidates_on_device_with_iou(
        &self,
        nms: &NmsConfig,
        iou_raw: Option<&Tensor>,
        iou_alpha: f32,
    ) -> Result<Option<Vec<ImageCandidates>>> {
        Ok(self.device_candidates(nms, iou_raw, iou_alpha, None)?.map(|batch| batch.images))
    }

    /// `read_iou` is for post-NMS ranking only. It must never affect the kernel's class winner or cutoff.
    pub(super) fn device_candidates(
        &self,
        nms: &NmsConfig,
        iou_raw: Option<&Tensor>,
        iou_alpha: f32,
        read_iou: Option<(&folo_gpu::GpuContext, &Tensor)>,
    ) -> Result<Option<DeviceCandidates>> {
        let (b, a, nc, rm) = (self.batch(), self.num_anchors(), self.num_classes, self.reg_max);
        if self.box_raw.dims() != [b, 4 * rm, a] || self.cls_raw.dims() != [b, nc, a] || a == 0 || nc == 0 {
            return Ok(None);
        }
        let dev = self.box_raw.device();
        let p = DetectDecode { reg_max: rm, num_classes: nc, conf: nms.candidate_conf_for(self.mode) };
        let anchors = self.anchors_tensor(dev)?;
        let (box_in, cls_in);
        let (box_ref, cls_ref) = if self.box_raw.dtype() != self.cls_raw.dtype() {
            box_in = self.box_raw.to_dtype(folo_core::DType::F32)?;
            cls_in = self.cls_raw.to_dtype(folo_core::DType::F32)?;
            (&box_in, &cls_in)
        } else {
            (&self.box_raw, &self.cls_raw)
        };
        if iou_raw.is_some_and(|iou| iou.dtype() != box_ref.dtype() || iou.device() != dev) {
            return Ok(None);
        }
        let wants = self.dfl_wants(nms);
        let want_strides = self.wants_strides(nms);
        let strides = &self.anchors.strides;
        let stats_mask = (u32::from(wants.moments()) * folo_gpu::DETECT_STATS_MOMENTS)
            | (u32::from(wants.ent) * folo_gpu::DETECT_STATS_ENTROPY);
        let inline = if stats_mask != 0 {
            folo_gpu::detect_candidates_with_stats(
                box_ref, cls_ref, iou_raw, &anchors, &p, iou_alpha, stats_mask,
            )?
        } else {
            None
        };
        let (cands, w) = if let Some(cands) = inline {
            (cands, folo_gpu::detect_record_words(stats_mask))
        } else {
            // The base kernel has no storage preflight. Preserve dense decode for ranking when
            // even its seven-word records or inputs would exceed the binding limit.
            if read_iou.is_some()
                && let Some(limit) = folo_gpu::effective_storage_limit(dev)
            {
                let fits = |bytes| folo_gpu::storage_fits_limit(limit, bytes);
                let words = (a as u64 * DETECT_RECORD_WORDS as u64 + 1) * b as u64;
                if !fits(words * 4)
                    || [box_ref, cls_ref, &anchors]
                        .iter()
                        .any(|t| !fits(t.numel() as u64 * t.dtype().size_in_bytes() as u64))
                {
                    return Ok(None);
                }
            }
            let Some(cands) =
                Tensor::detect_candidates_with_iou(box_ref, cls_ref, iou_raw, &anchors, &p, iou_alpha)?
            else {
                return Ok(None);
            };
            (cands, DETECT_RECORD_WORDS)
        };
        // O2o top-k ignores all DFL inputs, including IoU logits.
        let read_iou = read_iou.filter(|_| self.mode == HeadMode::O2m);
        let (records, logits) = read_candidate_records(&cands, b, a, w, read_iou)?;
        if w != DETECT_RECORD_WORDS {
            let margin = self.anchors.dfl_margin;
            let images = records
                .into_par_iter()
                .map(|r| {
                    unpack_inline_records(&r, w, margin, wants, want_strides, |anc| strides[anc as usize])
                })
                .collect();
            return Ok(Some(DeviceCandidates { images, logits }));
        }
        let cands_per_img: Vec<Vec<Candidate>> =
            records.into_par_iter().map(|r| candidates_of_records(&r, self.anchors.dfl_margin)).collect();
        let total_cands: usize = cands_per_img.iter().map(Vec::len).sum();
        let cand_strides = |cands: &[Candidate]| {
            want_strides.then(|| cands.iter().map(|c| strides[c.anchor as usize]).collect())
        };
        if !wants.any_stats() || total_cands == 0 {
            let images = cands_per_img
                .into_iter()
                .map(|cands| ImageCandidates {
                    strides: cand_strides(&cands),
                    cands,
                    ..ImageCandidates::empty(wants, false)
                })
                .collect();
            return Ok(Some(DeviceCandidates { images, logits }));
        }
        let k = wants.moments().then(|| device_bins(dev, rm)).transpose()?;
        let ch = dfl_stats_channels(wants.moments(), wants.ent);
        let box_elem_bytes = self.box_raw.dtype().size_in_bytes();
        let bytes_per_col = (ch * 4).max(4 * rm * box_elem_bytes).max(4);
        let max_cols = match folo_gpu::effective_storage_limit(dev) {
            Some(limit) => {
                let mut mc = (limit as usize / bytes_per_col).max(1);
                while mc > 1
                    && !folo_gpu::storage_fits_limit(limit, (mc as u64).saturating_mul(bytes_per_col as u64))
                {
                    mc -= 1;
                }
                mc
            }
            None => usize::MAX,
        };
        let use_sparse = (total_cands * 4 <= b * a && a > 1) || a > max_cols;
        if use_sparse {
            // Bounded sparse gather: evaluate DFL stats over surviving candidates in chunks <= `max_cols`.
            let mut results = Vec::with_capacity(b);
            for (i, cands) in cands_per_img.into_iter().enumerate() {
                let st = cand_strides(&cands);
                if cands.is_empty() {
                    results.push(ImageCandidates {
                        cands,
                        strides: st,
                        ..ImageCandidates::empty(wants, false)
                    });
                    continue;
                }
                let img_box = self.box_raw.narrow(0, i, 1)?;
                let mut p = wants.side.then(|| Vec::with_capacity(cands.len()));
                let mut bp = wants.bin.then(|| Vec::with_capacity(cands.len()));
                let mut ent = wants.ent.then(|| Vec::with_capacity(cands.len()));
                let ent_ch = if wants.moments() { 8 } else { 0 };
                for chunk in cands.chunks(max_cols) {
                    let mut idx: Vec<u32> = chunk.iter().map(|c| c.anchor).collect();
                    // Pad a lone candidate to 2 columns so GPU softmax/reduce take the column kernels
                    // (`inner > 1`) used by the dense path, keeping bit-for-bit parity.
                    if idx.len() == 1 && max_cols >= 2 {
                        idx.push(idx[0]);
                    }
                    let cols = idx.len();
                    let idx_t = Tensor::from_vec(idx, [cols])?.to_device(dev)?;
                    let gathered = img_box.index_select(2, &idx_t)?;
                    let raw = dfl_stats_with(&gathered, rm, k.as_ref(), wants.moments(), wants.ent)?
                        .to_vec::<f32>()?;
                    for (m, c) in chunk.iter().enumerate() {
                        let stride = strides[c.anchor as usize];
                        let (ps, bs, es) = decode_dfl_stats(
                            wants,
                            stride,
                            |s| (raw[s * cols + m], raw[(4 + s) * cols + m]),
                            || raw[ent_ch * cols + m],
                        );
                        if let (Some(pv), Some(v)) = (&mut p, ps) {
                            pv.push(v);
                        }
                        if let (Some(bv), Some(v)) = (&mut bp, bs) {
                            bv.push(v);
                        }
                        if let (Some(ev), Some(v)) = (&mut ent, es) {
                            ev.push(v);
                        }
                    }
                }
                results.push(ImageCandidates {
                    cands,
                    precisions: p,
                    bin_precisions: bp,
                    entropies: ent,
                    strides: st,
                });
            }
            return Ok(Some(DeviceCandidates { images: results, logits }));
        }

        // Bounded dense fallback: chunk along `B` so each `[cb, ch, A]` stats buffer fits under the storage limit.
        let cb = super::lazy_gpu::max_batch_for_storage(dev, b, ch.saturating_mul(a).saturating_mul(4));
        let mut results = Vec::with_capacity(b);
        let mut cands_iter = cands_per_img.into_iter();
        let mut b0 = 0usize;
        while b0 < b {
            let n = cb.min(b - b0);
            let slice = if n == b { self.box_raw.clone() } else { self.box_raw.narrow(0, b0, n)? };
            let raw = dfl_stats_with(&slice, rm, k.as_ref(), wants.moments(), wants.ent)?.to_vec::<f32>()?;
            let chunk_cands: Vec<Vec<Candidate>> = cands_iter.by_ref().take(n).collect();
            let mut chunk_res: Vec<ImageCandidates> = chunk_cands
                .into_par_iter()
                .enumerate()
                .map(|(local_i, cands)| {
                    let img = &raw[local_i * ch * a..(local_i + 1) * ch * a];
                    let st = cand_strides(&cands);
                    let mut ic = ImageCandidates { cands, strides: st, ..ImageCandidates::default() };
                    ic.fill_stats_from_moments(img, a, wants, |_, c| {
                        Ok((c.anchor as usize, strides[c.anchor as usize]))
                    })
                    .expect("infallible");
                    ic
                })
                .collect();
            results.append(&mut chunk_res);
            b0 += n;
        }
        Ok(Some(DeviceCandidates { images: results, logits }))
    }

    /// The decoded output `[B, A, 4 + nc]` (MODEL.md §6.4): per anchor `x1, y1, x2, y2` in input pixels, then
    /// the `nc` class scores. A CPU tensor without gradient.
    pub fn decode(&self) -> Result<Tensor> {
        let (a, nc) = (self.num_anchors(), self.num_classes);
        let images = self.decode_images()?;
        let mut out = Vec::with_capacity(images.len() * a * (4 + nc));
        for (boxes, scores) in &images {
            for (b, s) in boxes.iter().zip(scores.chunks_exact(nc.max(1))) {
                out.extend_from_slice(&[b.x1, b.y1, b.x2, b.y2]);
                out.extend_from_slice(s);
            }
        }
        Ok(Tensor::from_vec(out, [images.len(), a, 4 + nc])?)
    }
}

// One [C, A] image can be contiguous even if the batch is a slice of a joint head.
// For other layouts gather just this block, without invoking Rayon under the read lock.
fn scan_class_view(view: View<'_>, i: usize, j0: usize, j1: usize, conf: f32) -> Result<Vec<Found>> {
    let data = view.storage.as_cpu("candidates_on_cpu")?.as_f32("candidates_on_cpu")?;
    let s = view.layout.strides();
    let base = view.layout.offset() + i * s[0];
    let (nc, a) = (view.layout.dims()[1], view.layout.dims()[2]);
    let mut found = Vec::new();
    if s[2] == 1 && (s[1] == a || nc == 1) {
        single_label_block(&data[base..base + nc * a], a, j0, j1, conf, &mut found);
    } else {
        let len = j1 - j0;
        let mut packed = Vec::with_capacity(nc * len);
        for c in 0..nc {
            let row = base + c * s[1];
            if s[2] == 1 {
                packed.extend_from_slice(&data[row + j0..row + j1]);
            } else {
                packed.extend((j0..j1).map(|j| data[row + j * s[2]]));
            }
        }
        single_label_block(&packed, len, 0, len, conf, &mut found);
        for (j, ..) in &mut found {
            *j += j0 as u32;
        }
    }
    Ok(found)
}

fn merge_candidate_blocks(
    mut parts: impl Iterator<Item = Result<ImageCandidates>>,
    batch: usize,
    blocks: usize,
) -> Result<Vec<ImageCandidates>> {
    let mut images = Vec::with_capacity(batch);
    while let Some(first) = parts.next() {
        let mut image = first?;
        for part in parts.by_ref().take(blocks - 1) {
            if image.cands.is_empty() {
                image = part?;
            } else {
                image.extend_from(part?);
            }
        }
        images.push(image);
    }
    Ok(images)
}

fn read_candidate_records(
    cands: &Tensor,
    b: usize,
    a: usize,
    w: usize,
    read_iou: Option<(&folo_gpu::GpuContext, &Tensor)>,
) -> Result<(Vec<Vec<u32>>, Option<Tensor>)> {
    let cap = CANDIDATE_READBACK.min(a);
    let view = cands.narrow(1, 0, 1 + w * cap)?;
    let (head, logits) = if let Some((ctx, iou)) = read_iou {
        let mut host = folo_gpu::download_many(ctx, &[&view, iou])?;
        (host[0].to_vec::<u32>()?, host.pop())
    } else {
        (view.to_vec::<u32>()?, None)
    };
    let mut records = Vec::with_capacity(b);
    for (i, row) in head.chunks_exact(1 + w * cap).enumerate() {
        let n = row[0] as usize;
        if n > a {
            return Err(Error::Invalid(format!("detect_candidates: {n} candidates for {a} anchors")));
        }
        records.push(if n <= cap {
            row[1..1 + w * n].to_vec()
        } else {
            cands.narrow(0, i, 1)?.narrow(1, 1, w * n)?.to_vec::<u32>()?
        });
    }
    Ok((records, logits))
}

#[inline]
fn candidate_from_words(w: &[u32], margin: u32) -> Candidate {
    Candidate {
        anchor: w[0],
        class: w[1],
        score: f32::from_bits(w[2]),
        bbox: Xyxy::new(
            f32::from_bits(w[3]),
            f32::from_bits(w[4]),
            f32::from_bits(w[5]),
            f32::from_bits(w[6]),
        )
        .remove_dfl_margin(margin),
    }
}

#[inline]
fn decode_dfl_stats(
    wants: DflWants,
    stride: f32,
    moment: impl Fn(usize) -> (f32, f32),
    entropy: impl FnOnce() -> f32,
) -> (Option<[f32; 4]>, Option<[f32; 4]>, Option<f32>) {
    let p = wants.side.then(|| {
        std::array::from_fn(|s| {
            let (mean, m2) = moment(s);
            crate::decode::side_precision(mean, (m2 - mean * mean).max(0.0), stride)
        })
    });
    let bp = wants.bin.then(|| {
        std::array::from_fn(|s| {
            let (mean, m2) = moment(s);
            crate::decode::bin_precision(mean, (m2 - mean * mean).max(0.0))
        })
    });
    let ent = wants.ent.then(|| {
        let v = entropy();
        if v.is_finite() { v.max(0.0) } else { f32::NAN }
    });
    (p, bp, ent)
}

/// Compact candidates and optional raw, anchor-major IoU logits downloaded in the same submission.
pub(super) struct DeviceCandidates {
    images: Vec<ImageCandidates>,
    logits: Option<Tensor>,
}

impl DeviceCandidates {
    pub(super) fn finish(self, mode: HeadMode, nms: &NmsConfig) -> Result<Vec<Vec<Detection>>> {
        let Some(logits) = self.logits else {
            return Ok(self.images.into_par_iter().map(|image| image.finish(mode, nms)).collect());
        };
        // download_many produces contiguous CPU tensors. Gather only survivors by their original
        // anchor after sorting, including any records from an overflow readback.
        let a = logits.dims()[2];
        logits.with_view(|view| {
            let raw = view.storage.as_cpu("iou_raw")?;
            Ok(self
                .images
                .into_par_iter()
                .enumerate()
                .map(|(i, image)| {
                    let values: Vec<f32> = image
                        .cands
                        .iter()
                        .map(|cand| {
                            let j = i * a + cand.anchor as usize;
                            match raw {
                                CpuStorage::F32(v) => v[j],
                                CpuStorage::F16(v) => v[j].to_f32(),
                                _ => unreachable!("checked floating-point logits"),
                            }
                        })
                        .collect();
                    image.finish_with_iou_logits(mode, nms, Some(&values))
                })
                .collect())
        })
    }
}

/// The candidates of a device decode's records (`DETECT_RECORD_WORDS` words each, in arrival order), in anchor
/// order (NMS tie-breaks by anchor).
pub(super) fn candidates_of_records(r: &[u32], margin: u32) -> Vec<Candidate> {
    let mut c: Vec<Candidate> =
        r.as_chunks::<DETECT_RECORD_WORDS>().0.iter().map(|w| candidate_from_words(w, margin)).collect();
    c.sort_unstable_by_key(|c| c.anchor);
    c
}

/// Unpack `rec_words`-word candidate records (7 base words + optional inline DFL moments/entropy) into
/// [`ImageCandidates`] sorted by ascending anchor index (matching NMS tie-breaking).
pub(super) fn unpack_inline_records(
    records: &[u32],
    rec_words: usize,
    margin: u32,
    wants: DflWants,
    want_strides: bool,
    stride_of_anchor: impl Fn(u32) -> f32,
) -> ImageCandidates {
    let n = records.len() / rec_words;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&k| records[k * rec_words]);
    let mut ic = ImageCandidates::with_capacity(n, wants, want_strides);
    let ent_off = if wants.moments() { 15 } else { 7 };
    for k in order {
        let r = &records[k * rec_words..(k + 1) * rec_words];
        let cand = candidate_from_words(r, margin);
        let stride = if wants.side || want_strides { stride_of_anchor(cand.anchor) } else { 0.0 };
        let (p, bp, ent) = decode_dfl_stats(
            wants,
            stride,
            |s| (f32::from_bits(r[7 + s]), f32::from_bits(r[11 + s])),
            || f32::from_bits(r[ent_off]),
        );
        ic.push_cand(cand, p, bp, ent, stride);
    }
    ic
}

impl FoloModel {
    /// The predictor's model step: an eval-mode forward under `no_grad` (of the [`FoloModel::head_mode`]
    /// branch), then decode and class-aware NMS (`nms`, MODEL.md §9.3; for an `o2o` head the top-k of §6.6) on
    /// the host, images in parallel; outputs on a GPU are decoded there and downloaded
    /// once ([`HeadOutput::decode_on_device`]). Boxes are in network-input
    /// pixels; mapping back through the letterbox is the caller's job. Fails in training mode, where the
    /// forward would update the BatchNorm statistics.
    pub fn predict_raw(&self, x: &Tensor, nms: &NmsConfig) -> Result<RawPrediction> {
        self.predict_raw_as(x, nms, self.head_mode())
    }

    fn check_eval(&self, op: &str) -> Result<()> {
        if self.is_training() {
            return Err(Error::Invalid(format!(
                "FoloModel::{op}: the model is in training mode; call eval() or fuse() first"
            )));
        }
        Ok(())
    }

    /// [`FoloModel::predict_raw`] with the `mode` branch and its post-processing ([`FoloModel::forward_head`]).
    pub fn predict_raw_as(&self, x: &Tensor, nms: &NmsConfig, mode: HeadMode) -> Result<RawPrediction> {
        self.check_eval("predict_raw")?;
        let _g = no_grad();
        let output = self.forward_head(x, mode)?;
        let (nc, mode) = (output.num_classes, output.mode);
        let aux = output.dfl_aux_for(nms)?;
        let images = output
            .decode_images()?
            .into_par_iter()
            .enumerate()
            .map(|(i, (boxes, scores))| {
                let detections = postprocess_with_inputs(&boxes, &scores, aux.inputs(i), nc, nms, mode);
                ImagePrediction { boxes, scores, detections }
            })
            .collect();
        Ok(RawPrediction { output, images })
    }

    /// The predictor's model step without the per-anchor outputs: an eval-mode forward under `no_grad`,
    /// then [`HeadOutput::detections`] (decoded on the outputs' device where it can be, so a GPU prediction
    /// downloads only the candidates). Where [`FoloModel::candidates_first_applies`] (a fused model on the CPU),
    /// [`FoloModel::predict_candidates`] then [`FoloModel::finish_candidates`] instead: the same detections, bit
    /// for bit, with the box branch run only at the candidates. Boxes are in network-input pixels. Fails in
    /// training mode.
    pub fn predict_detections(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<Vec<Detection>>> {
        self.check_eval("predict_detections")?;
        if self.candidates_first_applies(x.device(), nms) {
            let cands = self.predict_candidates(x, nms)?;
            return Ok(cands.into_par_iter().map(|c| self.finish_candidates(&c, nms)).collect());
        }
        let _g = no_grad();
        self.forward(x)?.detections(nms)
    }
}

#[cfg(test)]
mod candidate_tests {
    use super::*;
    use crate::decode::make_anchors;
    use crate::fusion::{BoxFusion, ScoreRule};

    #[test]
    fn single_label_requires_a_box_map() {
        let head = HeadOutput {
            box_raw: Tensor::scalar(0.0f32),
            cls_raw: Tensor::zeros([1, 1, 1]),
            mode: HeadMode::O2m,
            o2o: None,
            anchors: make_anchors(8, 8, &[8], 0.5),
            reg_max: 2,
            num_classes: 1,
        };
        assert!(head.detections(&NmsConfig::default()).is_err());
    }

    #[test]
    fn shared_head_views_match_packed_candidates() {
        let anchors = make_anchors(256, 256, &[8, 16], 0.5);
        let a = anchors.len();
        let mut data = vec![-30.0f32; 2 * 16 * a];
        for (i, img) in data.chunks_exact_mut(16 * a).enumerate() {
            for (k, v) in img[a..13 * a].iter_mut().enumerate() {
                *v = ((k + i) % 31) as f32 * 0.125;
            }
            let cls = &mut img[13 * a..15 * a];
            cls[2] = f32::NAN;
            cls[a + 2] = 1.0;
            cls[1023] = 20.0;
            cls[a + 1023] = 30.0; // equal rounded scores, first class owns it
            cls[a + 1024 + i] = 0.25;
        }
        let joint = Tensor::from_vec(data, [2, 16, a]).unwrap();
        let padded = Tensor::cat(&[&joint, &Tensor::ones([2, 16, 1])], 2).unwrap().narrow(2, 0, a).unwrap();
        let strided = joint.transpose(1, 2).unwrap().contiguous().unwrap().transpose(1, 2).unwrap();
        let repeated = joint.narrow(0, 0, 1).unwrap().broadcast_to([2, 16, a]).unwrap();
        let nms = NmsConfig { fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..NmsConfig::default() };
        // Offset channel slices, non-unit anchor stride, broadcast batches and overlapping views.
        for (t, start) in [(&joint, 1), (&padded, 1), (&strided, 1), (&repeated, 1), (&joint, 2)] {
            let head = HeadOutput {
                box_raw: t.narrow(1, start, 12).unwrap(),
                cls_raw: t.narrow(1, 13, 2).unwrap(),
                mode: HeadMode::O2m,
                o2o: None,
                anchors: anchors.clone(),
                reg_max: 3,
                num_classes: 2,
            };
            let packed = HeadOutput {
                box_raw: head.box_raw.contiguous().unwrap(),
                cls_raw: head.cls_raw.contiguous().unwrap(),
                ..head.clone()
            };
            let actual = head.candidates_on_cpu(&nms).unwrap().unwrap();
            assert_eq!(actual, packed.candidates_on_cpu(&nms).unwrap().unwrap());
            let owners: Vec<_> =
                actual[0].cands.iter().map(|c| (c.anchor, c.class, c.score.to_bits())).collect();
            assert_eq!(owners, [(1023, 0, 1f32.to_bits()), (1024, 1, sigmoid(0.25).to_bits())]);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fifo_writer_can_run_between_blocks_without_splitting_the_batch() {
        // A nested join on a FIFO worker runs the older writer before the second image.
        #[allow(deprecated)]
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        for disjoint in [true, false] {
            let storage = Tensor::full([3, 1, 1], -30.0);
            let head = HeadOutput {
                box_raw: Tensor::zeros([2, 8, 1]),
                cls_raw: storage.narrow(0, 0, 2).unwrap(),
                mode: HeadMode::O2m,
                o2o: None,
                anchors: make_anchors(8, 8, &[8], 0.5),
                reg_max: 2,
                num_classes: 1,
            };
            let dst = if disjoint { storage.narrow(0, 2, 1).unwrap() } else { storage };
            let (tx, rx) = std::sync::mpsc::channel();
            pool.spawn(move || {
                let (images, ()) = rayon::join(
                    || head.detections(&NmsConfig::default()).unwrap(),
                    || dst.update_f32(|v| v.fill(1.)).unwrap(),
                );
                tx.send(images).unwrap();
            });
            let images = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer");
            assert_eq!(images.len(), 2);
            assert_eq!(images[0], images[1]);
            if disjoint {
                assert!(images[0].is_empty());
            }
        }
    }
}
