//! WebGPU batched execution, inline DFL-stats candidate readback, dense async fallback, and OOM chunk-splitting
//! for [`super::Detector`].

use std::collections::VecDeque;
use std::future::Future;

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, DetectDecode, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::GpuContext;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::{bin_precision, side_precision};
use folo_vision::edges::refine_image_boxes_with_options;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{HeadOutputV2, fuse_cls_iou_scores};
use folo_vision::nms::{
    Candidate, Detection, DflInputs, NmsConfig, nms_candidates_with_inputs, postprocess_with_inputs,
    topk_candidates,
};
use folo_vision::{HeadOutput, PredictConfig, Timing};

use super::{Detector, Instant, TimingAcc, ms, picking};
use crate::runtime::TensorDownloadBatch;

/// Records per image in the first async GPU candidate download (`folo_vision`'s `CANDIDATE_READBACK`).
/// Counts plus up to this many candidates return in one readback; a second readback runs only on overflow.
const CANDIDATE_READBACK: usize = 1024;

/// Cached `[3, A]` GPU anchor tensor for one network input canvas `[H, W]`.
pub(super) struct CachedAnchors {
    pub(super) canvas: [usize; 2],
    pub(super) num_anchors: usize,
    pub(super) tensor: Tensor,
}

/// Which per-anchor DFL auxiliary statistics an `o2m` post-processing config needs.
#[derive(Clone, Copy, Debug, Default)]
struct DflWants {
    side: bool,
    bin: bool,
    ent: bool,
}

impl DflWants {
    fn for_mode(mode: HeadMode, nms: &NmsConfig) -> Self {
        if mode != HeadMode::O2m {
            return Self::default();
        }
        Self {
            side: nms.fusion.wants_side_precision(),
            bin: nms.score.wants_bin_precisions(),
            ent: nms.score.wants_dfl_entropy(),
        }
    }
    #[inline]
    fn moments(self) -> bool {
        self.side || self.bin
    }
    #[inline]
    fn any_stats(self) -> bool {
        self.side || self.bin || self.ent
    }
    #[inline]
    fn stats_mask(self) -> u32 {
        (u32::from(self.moments()) * folo_gpu::DETECT_STATS_MOMENTS)
            | (u32::from(self.ent) * folo_gpu::DETECT_STATS_ENTROPY)
    }
    #[inline]
    fn wants_strides(mode: HeadMode, nms: &NmsConfig) -> bool {
        mode == HeadMode::O2m && nms.score.wants_strides()
    }
}

/// Prepared GPU compact candidate readback metadata.
struct GpuCandidates {
    tensor: Tensor,
    iou_raw: Option<Tensor>,
    mode: HeadMode,
    b: usize,
    a: usize,
    rec_words: usize,
    wants: DflWants,
    want_strides: bool,
    strides: Vec<f32>,
    margin: u32,
}

/// Typed GPU batch error preserving whether a failure is an OOM / device-buffer-limit error eligible for
/// chunk-halving fallback.
pub(crate) enum BatchError {
    Oom(String),
    Other(String),
}

impl BatchError {
    pub(crate) fn into_string(self) -> String {
        match self {
            Self::Oom(s) | Self::Other(s) => s,
        }
    }

    pub(crate) fn from_vision(e: folo_vision::Error) -> Self {
        let is_oom = e.is_gpu_out_of_memory()
            || matches!(&e, folo_vision::Error::Core(ce) | folo_vision::Error::Nn(folo_nn::Error::Core(ce)) if is_core_gpu_oom(ce));
        if is_oom { Self::Oom(e.to_string()) } else { Self::Other(e.to_string()) }
    }

    pub(crate) fn from_core(e: folo_core::Error) -> Self {
        if is_core_gpu_oom(&e) { Self::Oom(e.to_string()) } else { Self::Other(e.to_string()) }
    }
}

impl Detector {
    /// Run tiles or TTA views (no single-pass edge refinement) with automatic half-split fallback on WebGPU OOM,
    /// preserving input order.
    pub(crate) async fn detect_gpu_batch(
        &self,
        ctx: &GpuContext,
        imgs: &[Image],
        cfg: &PredictConfig,
        nms: &NmsConfig,
    ) -> Result<(Vec<Vec<Detection>>, Timing), String> {
        run_chunks_with_oom_fallback(imgs, |chunk| self.detect_gpu_batch_once(ctx, chunk, cfg, nms, false))
            .await
    }

    /// Execute one WebGPU batch (`imgs.len() >= 1`) with device-side candidate extraction (including inline DFL
    /// moments/entropy when SEBF, DFL-Loop, or DFL-Rank is active) and compact async readback, falling back to
    /// dense async readback (with device-side DFL stats) when candidate extraction is unavailable.
    pub(super) async fn detect_gpu_batch_once(
        &self,
        ctx: &GpuContext,
        imgs: &[Image],
        cfg: &PredictConfig,
        nms: &NmsConfig,
        refine_edges: bool,
    ) -> Result<(Vec<Vec<Detection>>, Timing), BatchError> {
        let t0 = Instant::now();
        let (batch, pre, t1, det_out, canvas) = {
            let mut p = self.predictor.borrow_mut();
            p.set_config(cfg.clone()).map_err(BatchError::from_vision)?;
            let res = (|| -> Result<_, BatchError> {
                let batch = p.prepare(imgs, cfg.rect).map_err(BatchError::from_vision)?;
                let dims = batch.input.dims();
                let canvas = [dims[2], dims[3]];
                let pre = ms(t0);
                let t1 = Instant::now();
                let det_out = p.forward_detector(&batch).map_err(BatchError::from_vision)?;
                Ok((batch, pre, t1, det_out, canvas))
            })();
            // Restore default head mode before dropping the borrow so concurrent futures never observe a
            // transient per-call head override.
            let restore_cfg = PredictConfig { head: Some(self.default_head), ..self.base_cfg.clone() };
            let _ = p.set_config(restore_cfg);
            res?
        };

        let max_det = nms.max_det;
        let nms = &*picking(nms, det_out.head.mode);
        // Keep quality fusion, thresholding, DFL stats, and edge refinement on the same path as native prediction.
        let gpu_cands = self.try_gpu_candidates(
            ctx,
            &det_out.head,
            det_out.iou_raw.as_ref(),
            canvas,
            nms,
            cfg.iou_alpha,
        )?;
        let (mut raw_dets, inf, t2): (Vec<Vec<Detection>>, _, _) = match gpu_cands {
            Some(gc) => {
                drop(det_out);
                let (records, iou_vals) = download_candidate_records_batch(
                    ctx,
                    &gc.tensor,
                    gc.iou_raw.as_ref(),
                    gc.b,
                    gc.a,
                    gc.rec_words,
                )
                .await?;
                let (inf, t2) = (ms(t1), Instant::now());
                let raw_dets = records
                    .into_iter()
                    .enumerate()
                    .map(|(i, r)| {
                        let iou_img = iou_vals.as_deref().map(|v| &v[i * gc.a..(i + 1) * gc.a]);
                        finish_inline_records(&r, iou_img, &gc, nms)
                    })
                    .collect();
                (raw_dets, inf, t2)
            }
            None => {
                let (mode, nc, b, a, rm) = (
                    det_out.head.mode,
                    det_out.head.num_classes,
                    det_out.head.batch(),
                    det_out.head.num_anchors(),
                    det_out.head.reg_max,
                );
                let (wants, want_strides) =
                    (DflWants::for_mode(mode, nms), DflWants::wants_strides(mode, nms));
                let strides = if wants.side || want_strides {
                    det_out.head.anchors.strides.clone()
                } else {
                    Vec::new()
                };
                let dec = det_out.head.decoded_on_device().map_err(|e| BatchError::from_vision(e.into()))?;
                let stats_t = (wants.any_stats() && a > 0)
                    .then(|| device_dfl_stats(&det_out.head.box_raw, rm, wants))
                    .transpose()?;
                let want_iou_logits =
                    mode == HeadMode::O2m && nms.wants_iou_logits() && det_out.iou_raw.is_some();
                let iou_f32 = det_out
                    .iou_raw
                    .filter(|_| cfg.iou_alpha > 0.0 || want_iou_logits)
                    .map(|iou| -> Result<Tensor, BatchError> {
                        if iou.dims() != [b, 1, a] {
                            return Err(BatchError::Other(format!(
                                "iou_raw {:?} != [{b}, 1, {a}]",
                                iou.dims()
                            )));
                        }
                        let _g = no_grad();
                        if iou.dtype() == DType::F32 {
                            Ok(iou)
                        } else {
                            iou.to_dtype(DType::F32).map_err(BatchError::from_core)
                        }
                    })
                    .transpose()?;
                drop(det_out.head);

                let mut dl_batch = TensorDownloadBatch::with_capacity(3);
                let (di, ii, si) = (
                    dl_batch.push(&dec),
                    dl_batch.push_opt(iou_f32.as_ref()),
                    dl_batch.push_opt(stats_t.as_ref()),
                );
                let dl = dl_batch.download_core(ctx).await.map_err(BatchError::from_core)?;
                let (inf, t2) = (ms(t1), Instant::now());
                let mut decoded =
                    HeadOutput::split_decoded(&dl[di].to_vec::<f32>().map_err(BatchError::from_core)?, a, nc);
                let iou_vals = unpack_iou_vals(&dl, ii, b * a)?;
                if cfg.iou_alpha > 0.0
                    && let Some(vals) = iou_vals.as_deref()
                {
                    for ((_, scores), iou_img) in decoded.iter_mut().zip(vals.chunks_exact(a)) {
                        fuse_cls_iou_scores(scores, iou_img, nc, cfg.iou_alpha);
                    }
                }
                let stats_raw =
                    si.map(|i| dl[i].to_vec::<f32>().map_err(BatchError::from_core)).transpose()?;
                let ch = usize::from(wants.moments()) * 8 + usize::from(wants.ent);
                let raw_dets = decoded
                    .into_iter()
                    .enumerate()
                    .map(|(i, (boxes, scores))| {
                        let (prec, bprec, ent) = match stats_raw.as_deref() {
                            Some(raw) if a > 0 => {
                                unpack_dense_stats(&raw[i * ch * a..(i + 1) * ch * a], a, wants, &strides)
                            }
                            _ => (None, None, None),
                        };
                        let dfl = DflInputs {
                            precision: prec.as_deref(),
                            bin_precision: bprec.as_deref(),
                            entropy: ent.as_deref(),
                            strides: want_strides.then_some(strides.as_slice()),
                            iou_logits: want_iou_logits
                                .then(|| iou_vals.as_deref().map(|v| &v[i * a..(i + 1) * a]))
                                .flatten(),
                        };
                        postprocess_with_inputs(&boxes, &scores, dfl, nc, nms, mode)
                    })
                    .collect();
                (raw_dets, inf, t2)
            }
        };
        raw_dets.iter_mut().for_each(|dets| dets.truncate(max_det));

        if refine_edges {
            let options = folo_vision::EdgeRefineOptions {
                max_area_frac: cfg.edge_max_area_frac,
                table: cfg.edge_table.as_deref(),
            };
            for ((img, lb), ds) in imgs.iter().zip(batch.letterboxes()).zip(raw_dets.iter_mut()) {
                refine_image_boxes_with_options(img, lb, ds, options).map_err(BatchError::from_vision)?;
            }
        }
        let dets = self.predictor.borrow().finish_detections(&batch, raw_dets);
        Ok((dets, Timing::new(pre, inf, ms(t2))))
    }

    fn try_gpu_candidates(
        &self,
        ctx: &GpuContext,
        out: &HeadOutput,
        iou_raw: Option<&Tensor>,
        canvas: [usize; 2],
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Option<GpuCandidates>, BatchError> {
        let _g = no_grad();
        let (b, a, nc, rm) = (out.batch(), out.num_anchors(), out.num_classes, out.reg_max);
        let dev = out.box_raw.device();
        let iou_opt = iou_raw.filter(|_| iou_alpha > 0.0);
        let want_iou_rank = out.mode == HeadMode::O2m && iou_raw.is_some() && nms.wants_iou_logits();
        let rank_ok = !want_iou_rank
            || (iou_alpha == 0.0
                && !nms.conf_inclusive
                && nms.conf.is_finite()
                && nms.per_class_conf.as_ref().is_none_or(|m| m.values().all(|v| v.is_finite()))
                && nms.candidate_conf_for(out.mode) > f32::MIN_POSITIVE
                && ctx.caps().max_storage_buffers >= 5
                && iou_raw.is_some_and(|iou| {
                    iou.dims() == [b, 1, a]
                        && [&out.box_raw, &out.cls_raw, iou].iter().all(|t| {
                            t.device() == dev
                                && (t.dtype() == DType::F32
                                    || (t.dtype() == DType::F16 && ctx.caps().shader_f16))
                        })
                }));
        if nms.multi_label
            || !rank_ok
            || (iou_opt.is_some() && !HeadOutputV2::gpu_iou_candidates_apply(out.mode, nms, iou_alpha))
            || b == 0
            || a == 0
            || nc == 0
            || out.box_raw.dims() != [b, 4 * rm, a]
            || out.cls_raw.dims() != [b, nc, a]
        {
            return Ok(None);
        }
        let (box_in, cls_in);
        let (box_ref, cls_ref) = if out.box_raw.dtype() != out.cls_raw.dtype() {
            box_in = out.box_raw.to_dtype(DType::F32).map_err(BatchError::from_core)?;
            cls_in = out.cls_raw.to_dtype(DType::F32).map_err(BatchError::from_core)?;
            (&box_in, &cls_in)
        } else {
            (&out.box_raw, &out.cls_raw)
        };
        if iou_opt.is_some_and(|iou| iou.dtype() != box_ref.dtype() || iou.device() != box_ref.device()) {
            return Ok(None);
        }
        let anchors = self.gpu_anchors(out, canvas, box_ref.device())?;
        let params = DetectDecode { reg_max: rm, num_classes: nc, conf: nms.candidate_conf_for(out.mode) };
        let (wants, want_strides) =
            (DflWants::for_mode(out.mode, nms), DflWants::wants_strides(out.mode, nms));
        let stats_mask = wants.stats_mask();
        let Some((tensor, rec_words)) = (if stats_mask != 0 {
            folo_gpu::detect_candidates_with_stats(
                box_ref, cls_ref, iou_opt, &anchors, &params, iou_alpha, stats_mask,
            )
            .map_err(BatchError::from_core)?
            .map(|c| (c, folo_gpu::detect_record_words(stats_mask)))
        } else {
            if want_iou_rank && let Some(limit) = folo_gpu::effective_storage_limit(dev) {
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
            Tensor::detect_candidates_with_iou(box_ref, cls_ref, iou_opt, &anchors, &params, iou_alpha)
                .map_err(BatchError::from_core)?
                .map(|c| (c, DETECT_RECORD_WORDS))
        }) else {
            return Ok(None);
        };
        let iou_rank_f32 = if want_iou_rank {
            let iou = iou_raw.expect("checked above");
            Some(if iou.dtype() == DType::F32 {
                iou.clone()
            } else {
                iou.to_dtype(DType::F32).map_err(BatchError::from_core)?
            })
        } else {
            None
        };
        let strides = if wants.side || want_strides { out.anchors.strides.clone() } else { Vec::new() };
        Ok(Some(GpuCandidates {
            tensor,
            iou_raw: iou_rank_f32,
            mode: out.mode,
            b,
            a,
            rec_words,
            wants,
            want_strides,
            strides,
            margin: out.anchors.dfl_margin,
        }))
    }

    fn gpu_anchors(&self, out: &HeadOutput, canvas: [usize; 2], dev: Device) -> Result<Tensor, BatchError> {
        let a = out.num_anchors();
        if let Some(c) = self.anchors.borrow().as_ref()
            && c.canvas == canvas
            && c.num_anchors == a
            && c.tensor.device() == dev
        {
            return Ok(c.tensor.clone());
        }
        let mut v = Vec::with_capacity(3 * a);
        v.extend(out.anchors.points.iter().map(|p| p[0]));
        v.extend(out.anchors.points.iter().map(|p| p[1]));
        v.extend_from_slice(&out.anchors.strides);
        let tensor =
            Tensor::from_vec(v, [3, a]).and_then(|t| t.to_device(dev)).map_err(BatchError::from_core)?;
        *self.anchors.borrow_mut() = Some(CachedAnchors { canvas, num_anchors: a, tensor: tensor.clone() });
        Ok(tensor)
    }
}

/// Compute per-anchor DFL moments (`[B, 8, A]`), entropy (`[B, 1, A]`), or both (`[B, 9, A]`) on device.
fn device_dfl_stats(box_raw: &Tensor, rm: usize, wants: DflWants) -> Result<Tensor, BatchError> {
    let _g = no_grad();
    if let Some(fused) =
        folo_gpu::detect::dfl_stats(box_raw, rm, wants.moments(), wants.ent).map_err(BatchError::from_core)?
    {
        return Ok(fused);
    }
    let (b, a, dev) = (box_raw.dims()[0], box_raw.dims()[2], box_raw.device());
    let p = box_raw
        .to_dtype(DType::F32)
        .and_then(|t| t.reshape([b, 4, rm, a]))
        .and_then(|t| t.softmax(2))
        .map_err(BatchError::from_core)?;
    let ent = wants
        .ent
        .then(|| {
            p.clamp(1e-12, 1.0)
                .and_then(|c| c.log())
                .and_then(|l| p.mul(&l))
                .and_then(|m| m.sum([1, 2], false))
                .and_then(|s| s.mul_scalar(-0.25))
                .and_then(|s| s.unsqueeze(1))
                .map_err(BatchError::from_core)
        })
        .transpose()?;
    if !wants.moments() {
        return Ok(ent.expect("device_dfl_stats: want_ent"));
    }
    let moment = |f: fn(usize) -> f32| -> Result<Tensor, BatchError> {
        Tensor::from_vec((0..rm).map(f).collect::<Vec<_>>(), [1, 1, rm, 1])
            .and_then(|t| t.to_device(dev))
            .and_then(|b| p.mul(&b))
            .and_then(|m| m.sum(2, false))
            .map_err(BatchError::from_core)
    };
    let (mean, m2) = (moment(|i| i as f32)?, moment(|i| (i * i) as f32)?);
    let parts: Vec<&Tensor> = [Some(&mean), Some(&m2), ent.as_ref()].into_iter().flatten().collect();
    Tensor::cat(&parts, 1).map_err(BatchError::from_core)
}

#[inline]
fn moment_var(mean: f32, m2: f32) -> f32 {
    (m2 - mean * mean).max(0.0)
}

#[inline]
fn sanitize_entropy(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { f32::NAN }
}

#[inline]
fn prec_4(mut read: impl FnMut(usize) -> (f32, f32), st: Option<f32>) -> [f32; 4] {
    std::array::from_fn(|s| {
        let (mean, m2) = read(s);
        let var = moment_var(mean, m2);
        match st {
            Some(st) => side_precision(mean, var, st),
            None => bin_precision(mean, var),
        }
    })
}

#[allow(clippy::type_complexity)]
fn unpack_dense_stats(
    img: &[f32],
    a: usize,
    wants: DflWants,
    strides: &[f32],
) -> (Option<Vec<[f32; 4]>>, Option<Vec<[f32; 4]>>, Option<Vec<f32>>) {
    let at = |j| move |s| (img[s * a + j], img[(4 + s) * a + j]);
    let prec = wants.side.then(|| (0..a).map(|j| prec_4(at(j), Some(strides[j]))).collect());
    let bprec = wants.bin.then(|| (0..a).map(|j| prec_4(at(j), None)).collect());
    let ent_ch = if wants.moments() { 8 } else { 0 };
    let ent = wants.ent.then(|| (0..a).map(|j| sanitize_entropy(img[ent_ch * a + j])).collect());
    (prec, bprec, ent)
}

/// Iterative chunk-halving driver for GPU batch execution: splits a failing chunk in half on [`BatchError::Oom`]
/// while preserving exact input order and failing immediately on non-OOM or single-element errors.
pub(crate) async fn run_chunks_with_oom_fallback<'a, T, R, F, Fut>(
    items: &'a [T],
    mut run_chunk: F,
) -> Result<(Vec<R>, Timing), String>
where
    F: FnMut(&'a [T]) -> Fut,
    Fut: Future<Output = Result<(Vec<R>, Timing), BatchError>>,
{
    let mut pending: VecDeque<&'a [T]> = VecDeque::from([items]);
    let mut all = Vec::with_capacity(items.len());
    let mut timing = TimingAcc::default();
    while let Some(chunk) = pending.pop_front() {
        match run_chunk(chunk).await {
            Ok((out, t)) => {
                all.extend(out);
                timing.add(t);
            }
            Err(BatchError::Oom(_)) if chunk.len() > 1 => {
                let mid = chunk.len() / 2;
                pending.push_front(&chunk[mid..]);
                pending.push_front(&chunk[..mid]);
            }
            Err(e) => return Err(e.into_string()),
        }
    }
    Ok((all, timing.finish()))
}

pub(crate) fn is_core_gpu_oom(e: &folo_core::Error) -> bool {
    let folo_core::Error::Backend { backend: "wgpu", msg } = e else { return false };
    const PATTERNS: [&str; 4] = [
        "exceeds max_storage_buffer_binding_size",
        "exceeds max_buffer_size",
        "exceeds estimated remaining VRAM",
        "bytes exceeds the device limit",
    ];
    PATTERNS.iter().any(|p| msg.contains(p)) || {
        let lower = msg.to_ascii_lowercase();
        lower.contains("out of memory") || lower.contains("outofmemory")
    }
}

fn unpack_iou_vals(dl: &[Tensor], idx: Option<usize>, want: usize) -> Result<Option<Vec<f32>>, BatchError> {
    idx.map(|i| {
        let v = dl[i].to_vec::<f32>().map_err(BatchError::from_core)?;
        if v.len() != want {
            return Err(BatchError::Other(format!("iou_raw: expected {want}, got {}", v.len())));
        }
        Ok(v)
    })
    .transpose()
}

/// Downloads the compacted `[B, 1 + rec_words * A]` candidate buffer asynchronously: one readback of the counts
/// plus up to `CANDIDATE_READBACK` records per image, and a second readback only for any image that overflows.
async fn download_candidate_records_batch(
    ctx: &GpuContext,
    cands: &Tensor,
    iou_raw: Option<&Tensor>,
    b: usize,
    a: usize,
    rec_words: usize,
) -> Result<(Vec<Vec<u32>>, Option<Vec<f32>>), BatchError> {
    let cap = CANDIDATE_READBACK.min(a);
    let stride = 1 + rec_words * cap;
    let head_view = cands.narrow(1, 0, stride).map_err(BatchError::from_core)?;
    let mut dl_batch = TensorDownloadBatch::with_capacity(2);
    let (hi, ii) = (dl_batch.push(&head_view), dl_batch.push_opt(iou_raw));
    let dl = dl_batch.download_core(ctx).await.map_err(BatchError::from_core)?;
    let head = dl[hi].to_vec::<u32>().map_err(BatchError::from_core)?;
    let iou_vals = unpack_iou_vals(&dl, ii, b * a)?;
    if head.len() != b * stride {
        return Err(BatchError::Other(format!(
            "detect_candidates: expected {} header words, got {}",
            b * stride,
            head.len()
        )));
    }
    let mut records: Vec<Option<Vec<u32>>> = Vec::with_capacity(b);
    let (mut overflow_indices, mut overflow_views) = (Vec::new(), Vec::new());
    for (i, row) in head.chunks_exact(stride).enumerate() {
        let n = row[0] as usize;
        if n > a {
            return Err(BatchError::Other(format!("detect_candidates: {n} candidates for {a} anchors")));
        }
        if n <= cap {
            records.push(Some(row[1..1 + rec_words * n].to_vec()));
        } else {
            let full_view = cands
                .narrow(0, i, 1)
                .and_then(|t| t.narrow(1, 1, rec_words * n))
                .map_err(BatchError::from_core)?;
            overflow_indices.push(i);
            overflow_views.push(full_view);
            records.push(None);
        }
    }
    if !overflow_views.is_empty() {
        let refs: Vec<&Tensor> = overflow_views.iter().collect();
        let downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(BatchError::from_core)?;
        for (i, t) in overflow_indices.into_iter().zip(downloaded) {
            records[i] = Some(t.to_vec::<u32>().map_err(BatchError::from_core)?);
        }
    }
    Ok((records.into_iter().map(|r| r.expect("populated record row")).collect(), iou_vals))
}

/// Unpack `gc.rec_words`-word inline GPU candidate records in ascending anchor order and finish NMS / top-k.
fn finish_inline_records(
    records: &[u32],
    iou_img: Option<&[f32]>,
    gc: &GpuCandidates,
    nms: &NmsConfig,
) -> Vec<Detection> {
    let w = gc.rec_words;
    let n = records.len() / w;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&k| records[k * w]);

    let mut cands = Vec::with_capacity(n);
    let (mut prec, mut bprec, mut ent, mut strides, mut iou_logits) = (
        gc.wants.side.then(|| Vec::with_capacity(n)),
        gc.wants.bin.then(|| Vec::with_capacity(n)),
        gc.wants.ent.then(|| Vec::with_capacity(n)),
        gc.want_strides.then(|| Vec::with_capacity(n)),
        iou_img.map(|_| Vec::with_capacity(n)),
    );
    let ent_off = if gc.wants.moments() { 15 } else { 7 };
    for k in order {
        let r = &records[k * w..(k + 1) * w];
        let (anchor, fb) = (r[0], f32::from_bits);
        cands.push(Candidate {
            anchor,
            class: r[1],
            score: fb(r[2]),
            bbox: Xyxy::new(fb(r[3]), fb(r[4]), fb(r[5]), fb(r[6])).remove_dfl_margin(gc.margin),
        });
        let st = if gc.wants.side || gc.want_strides { gc.strides[anchor as usize] } else { 0.0 };
        let rec_moment = |side| (fb(r[7 + side]), fb(r[11 + side]));
        if let Some(v) = &mut prec {
            v.push(prec_4(rec_moment, Some(st)));
        }
        if let Some(v) = &mut bprec {
            v.push(prec_4(rec_moment, None));
        }
        if let Some(v) = &mut ent {
            v.push(sanitize_entropy(fb(r[ent_off])));
        }
        if let Some(v) = &mut strides {
            v.push(st);
        }
        if let (Some(v), Some(src)) = (&mut iou_logits, iou_img) {
            v.push(src[anchor as usize]);
        }
    }

    let dfl = DflInputs {
        precision: prec.as_deref(),
        bin_precision: bprec.as_deref(),
        entropy: ent.as_deref(),
        strides: strides.as_deref(),
        iou_logits: iou_logits.as_deref(),
    };
    match gc.mode {
        HeadMode::O2m => nms_candidates_with_inputs(&cands, dfl, nms),
        HeadMode::O2o => topk_candidates(&cands, nms),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oom_classifier_and_fallback_split_in_order() {
        for msg in [
            "storage buffer of 200 bytes exceeds max_storage_buffer_binding_size (128 bytes)",
            "buffer of 200 bytes exceeds max_buffer_size (128 bytes)",
            "storage buffer of 200 bytes exceeds estimated remaining VRAM (128 bytes)",
            "buffer of 200 bytes exceeds the device limit (128 bytes)",
            "wgpu Out of Memory",
        ] {
            let core_err = folo_core::Error::Backend { backend: "wgpu", msg: msg.into() };
            assert!(
                is_core_gpu_oom(&core_err) && matches!(BatchError::from_core(core_err), BatchError::Oom(_))
            );
        }
        let non_oom = folo_core::Error::Backend { backend: "wgpu", msg: "invalid tensor shape".into() };
        assert!(!is_core_gpu_oom(&non_oom) && matches!(BatchError::from_core(non_oom), BatchError::Other(_)));

        let items = [10u32, 20, 30, 40, 50, 60];
        let mut seen = Vec::new();
        let (out, timing) = pollster::block_on(run_chunks_with_oom_fallback(&items, |chunk| {
            seen.push(chunk.len());
            let v = chunk.to_vec();
            async move {
                if v.len() > 2 {
                    return Err(BatchError::from_core(folo_core::Error::Backend {
                        backend: "wgpu",
                        msg: "exceeds max_storage_buffer_binding_size".into(),
                    }));
                }
                Ok((v, Timing::new(1.0, 2.0, 0.5)))
            }
        }))
        .unwrap();
        assert_eq!((out, seen), (items.to_vec(), vec![6, 3, 1, 2, 3, 1, 2]));
        assert!(timing.total_ms > 0.0);

        let mut calls = 0usize;
        let err = pollster::block_on(run_chunks_with_oom_fallback(&items, |_| {
            calls += 1;
            async { Err::<(Vec<u32>, Timing), _>(BatchError::Other("shader validation failed".into())) }
        }))
        .unwrap_err();
        assert_eq!(calls, 1);
        assert!(err.contains("shader validation failed"));

        let err = pollster::block_on(run_chunks_with_oom_fallback(&items[..1], |_| async {
            Err::<(Vec<u32>, Timing), _>(BatchError::Oom("exceeds max_buffer_size".into()))
        }))
        .unwrap_err();
        assert!(err.contains("max_buffer_size"));
    }
}
