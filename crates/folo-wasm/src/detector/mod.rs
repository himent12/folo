//! The detector behind the JS bindings, free of `wasm-bindgen` types so the workspace's native tests run it.
//!
//! [`Detector::load`] parses a `.folo` file, builds the fused eval-mode model and places it on WebGPU or the CPU
//! (`auto` tries WebGPU and checks it with one small forward pass, falling back to the CPU).
//!
//! - [`Detector::detect`] resolves `fast` / `balanced` / `accurate` inference presets (defaulting to
//!   `balanced` unless explicit legacy post-processing overrides are passed) via
//!   [`folo_vision::preset::resolve_inference`] and runs single-pass inference (`folo_vision::Predictor` pipeline):
//!   - on WebGPU ([`gpu`]), RGBA pixels are stripped into a reusable RGB scratch buffer, uploaded, and decoded on
//!     the device (`folo_gpu::detect_candidates_with_stats` / `Tensor::detect_candidates_with_iou`) so compact
//!     candidate records (including inline DFL moments/entropy when SEBF, DFL-Loop, or DFL-Rank is active) return
//!     via an awaited [`folo_gpu::download_async`], falling back to dense async readback (with device DFL stats)
//!     when needed, followed by optional single-pass RGB edge refinement (`folo_vision::edges::refine_image_boxes`);
//!   - on the CPU, RGBA pixels are letterboxed directly into planar `f32` using reusable scratch buffers (and
//!     wasm SIMD128 when built with `+simd128`) without an intermediate RGB image copy, run through
//!     candidate-first / sparse decode, and optionally refined directly from the planar `f32` canvas via
//!     `folo_vision::edges::refine_planar_f32_boxes`.
//! - [`Detector::detect_tiled`] ([`tiled`]) runs SAHI overlapping tiled inference with optional full-image pass
//!   and deterministic IoS/IoU merging (`folo_vision::tile`).
//! - [`Detector::detect_tta`] ([`tta`]) runs multi-scale and/or horizontal-flip Test-Time Augmentation with
//!   deterministic cross-view merging (`folo_vision::tta`).
//! - [`Detector::profile`] ([`profile`]) benchmarks `fast`, `balanced`, and `accurate` presets directly on the
//!   loaded WebGPU or CPU backend and recommends the best preset for a latency budget.

mod gpu;
mod options;
mod profile;
mod tiled;
mod tta;

use std::cell::RefCell;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub(crate) use web_time::Instant;

use folo_api::{EffectiveInference, InferencePreset};
use folo_core::{Device, Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_gpu::GpuContext;
use folo_nn::io::{ModelFile, Purpose};
use folo_vision::boxes::Xyxy;
use folo_vision::edges::refine_planar_f32_boxes;
use folo_vision::model::HeadMode;
use folo_vision::model::quant;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::preset::{CheckpointProfile, ResolvedInference};
use folo_vision::{
    Detector as VisionDetector, Precision as VisionPrecision, PredictConfig, Predictor, Timing,
};

use crate::runtime::{available_threads, gpu_adapter_name};
use crate::simd::{RgbaScratch, letterbox_rgba_planar_f32_with_scratch, rgba_to_rgb};

use gpu::{BatchError, CachedAnchors};
pub use options::{
    Backend, BackendChoice, DetectOptions, DetectResult, DetectorInfo, FrameFitMode, LoadOptions, Precision,
    ProfileOptions, ProfileResult,
};
pub(crate) use options::{deserialize_fit_mode, nms_from_resolved, parse_class_id_key};
pub use tiled::{MAX_BROWSER_TILES, TileDetectOptions};
pub use tta::TtaDetectOptions;

/// `u8` pixel → network input (`folo_vision::predict::INV_255`).
const INV_255: f32 = 1.0 / 255.0;

/// A loaded model ready to detect. See the module docs.
pub struct Detector {
    // Only `set_config` needs `&mut`; no borrow is held across an await, so concurrent `detect` calls are fine.
    predictor: RefCell<Predictor>,
    base_cfg: PredictConfig,
    default_head: HeadMode,
    anchors: RefCell<Option<CachedAnchors>>,
    pub(crate) scratch: RefCell<RgbaScratch>,
    rgba_pool: RefCell<Vec<u8>>,
    backend: Backend,
    gpu: Option<GpuContext>,
    model_id: String,
    fallback: Option<String>,
    precision_fallback: Option<String>,
}

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Accumulates preprocess, inference, and postprocess milliseconds across batches/views/tiles.
#[derive(Default)]
pub(crate) struct TimingAcc {
    pub(crate) pre: f64,
    pub(crate) inf: f64,
    pub(crate) post: f64,
}

impl TimingAcc {
    pub(crate) fn add(&mut self, t: Timing) {
        self.pre += t.preprocess_ms;
        self.inf += t.inference_ms;
        self.post += t.postprocess_ms;
    }

    pub(crate) fn finish(self) -> Timing {
        Timing::new(self.pre, self.inf, self.post)
    }
}

pub(crate) fn keep_larger(slot: &mut Vec<u8>, buf: Vec<u8>) {
    if buf.capacity() > slot.capacity() {
        *slot = buf;
    }
}

/// RAII guard borrowing `Detector.scratch.rgba_work` and returning the larger buffer on drop.
pub(crate) struct PooledRgbaWork<'a> {
    detector: &'a Detector,
    pub(crate) buf: Vec<u8>,
}

impl<'a> PooledRgbaWork<'a> {
    pub(crate) fn take(detector: &'a Detector) -> Self {
        Self { detector, buf: std::mem::take(&mut detector.scratch.borrow_mut().rgba_work) }
    }
}

impl Drop for PooledRgbaWork<'_> {
    fn drop(&mut self) {
        keep_larger(&mut self.detector.scratch.borrow_mut().rgba_work, std::mem::take(&mut self.buf));
    }
}

fn cpu_model(file: &ModelFile) -> Result<VisionDetector, String> {
    let (mut model, _) = VisionDetector::from_file(file, Purpose::Inference).map_err(err)?;
    model.fuse().map_err(err)?;
    Ok(model)
}

pub(super) fn validate_imgsz(imgsz: u32) -> Result<(), String> {
    if imgsz == 0 || !imgsz.is_multiple_of(32) || imgsz > 8192 {
        return Err(format!("imgsz must be a multiple of 32 in 32..=8192, got {imgsz}"));
    }
    Ok(())
}

pub(crate) fn validate_detect_params(conf: f32, iou: f32, max_det: usize) -> Result<(), String> {
    for (name, v) in [("conf", conf), ("iou", iou)] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("{name} must be finite and in 0..=1, got {v}"));
        }
    }
    if max_det == 0 {
        return Err("max_det must be at least 1".into());
    }
    Ok(())
}

/// RAII guard returning a borrowed RGB staging buffer to `Detector`'s scratch pool on drop.
pub(crate) struct PooledRgb<'a> {
    detector: &'a Detector,
    img: Option<Image>,
}

impl<'a> PooledRgb<'a> {
    pub(crate) fn new(detector: &'a Detector, rgba: &[u8], width: u32, height: u32) -> Result<Self, String> {
        let n = validate_rgba(rgba, width, height)?;
        let mut data = std::mem::take(&mut detector.scratch.borrow_mut().rgb);
        data.resize(n * 3, 0);
        rgba_to_rgb(rgba, &mut data);
        Ok(PooledRgb { detector, img: Some(Image { width, height, data }) })
    }

    pub(crate) fn image(&self) -> &Image {
        self.img.as_ref().expect("PooledRgb image present until drop")
    }

    pub(crate) fn into_image(mut self) -> Image {
        self.img.take().expect("PooledRgb image present until taken")
    }
}

impl Drop for PooledRgb<'_> {
    fn drop(&mut self) {
        if let Some(img) = self.img.take() {
            self.detector.return_rgb_buffer(img.data);
        }
    }
}

impl Detector {
    /// Parse `bytes` (a `.folo` weights file, export or checkpoint; EMA weights when present; including quantized
    /// `folo.quant` int8 checkpoints) and place the model on the chosen backend.
    pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        let file = ModelFile::from_bytes(bytes).map_err(err)?;
        let imgsz = opts.imgsz.unwrap_or(file.metadata().imgsz);
        validate_imgsz(imgsz)?;
        let cfg = PredictConfig { imgsz, ..PredictConfig::default() };
        let model_id = opts.model_id.unwrap_or_default();
        let has_quant = file.metadata().extra.contains_key(quant::META_KEY);

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            if opts.precision == Some(Precision::Int8) && opts.backend == BackendChoice::Auto {
                // Explicit `precision: "int8"` on `backend: "auto"` targets the CPU directly without spinning
                // up WebGPU.
                fallback = Some("int8 inference runs on the CPU".into());
            } else {
                let (gpu_prec, gpu_prec_fallback) = match opts.precision {
                    Some(Precision::F16) => (VisionPrecision::F16, None),
                    Some(Precision::Int8) => (
                        VisionPrecision::F32,
                        Some("int8 inference runs on the CPU; running in f32 on WebGPU".into()),
                    ),
                    Some(Precision::F32) | None => (VisionPrecision::F32, None),
                };
                match Self::load_gpu(&file, &cfg, &model_id, gpu_prec, gpu_prec_fallback).await {
                    Ok(d) => return Ok(d),
                    Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                    Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
                }
            }
        }

        let (predictor, precision_fallback) = match opts.precision {
            Some(Precision::Int8) => {
                let model = VisionDetector::from_file_int8(&file).map_err(err)?;
                (Predictor::from_detector(model, cfg.clone()).map_err(err)?, None)
            }
            None if has_quant => match VisionDetector::from_file_int8(&file) {
                Ok(model) => (Predictor::from_detector(model, cfg.clone()).map_err(err)?, None),
                Err(e) => (
                    Predictor::from_detector_with_precision(
                        cpu_model(&file)?,
                        cfg.clone(),
                        VisionPrecision::F32,
                    )
                    .map_err(err)?,
                    Some(format!("int8 calibration unavailable ({e}); running in f32")),
                ),
            },
            p => {
                let vp = if p == Some(Precision::F16) { VisionPrecision::F16 } else { VisionPrecision::F32 };
                (
                    Predictor::from_detector_with_precision(cpu_model(&file)?, cfg.clone(), vp)
                        .map_err(err)?,
                    None,
                )
            }
        };

        Ok(Self::from_parts(predictor, cfg, Backend::Cpu, None, model_id, fallback, precision_fallback))
    }

    fn from_parts(
        predictor: Predictor,
        base_cfg: PredictConfig,
        backend: Backend,
        gpu: Option<GpuContext>,
        model_id: String,
        fallback: Option<String>,
        precision_fallback: Option<String>,
    ) -> Self {
        let default_head = predictor.detector().head_mode();
        Detector {
            predictor: RefCell::new(predictor),
            base_cfg,
            default_head,
            anchors: RefCell::new(None),
            scratch: RefCell::new(RgbaScratch::default()),
            rgba_pool: RefCell::new(Vec::new()),
            backend,
            gpu,
            model_id,
            fallback,
            precision_fallback,
        }
    }

    async fn load_gpu(
        file: &ModelFile,
        cfg: &PredictConfig,
        model_id: &str,
        precision: VisionPrecision,
        precision_fallback: Option<String>,
    ) -> Result<Self, String> {
        let device = folo_gpu::init_async().await.map_err(err)?;
        let ctx = GpuContext::shared().map_err(err)?;
        let mut model = cpu_model(file)?;
        model.to_device(device).map_err(err)?;
        let predictor =
            Predictor::from_detector_with_precision(model, cfg.clone(), precision).map_err(err)?;
        let d = Self::from_parts(
            predictor,
            cfg.clone(),
            Backend::Webgpu,
            Some(ctx),
            model_id.to_string(),
            None,
            precision_fallback,
        );
        // One fast pass on a small gray image, letterboxed to the configured size like any input, compiles the
        // kernels a real call needs (so the first `detect` is fast) and surfaces shader or device errors now,
        // so `auto` can still fall back to the CPU.
        let gray = vec![114u8; 64 * 64 * 4];
        d.detect(&gray, 64, 64, DetectOptions::default().with_preset(InferencePreset::Fast))
            .await
            .map_err(|e| format!("test pass failed: {e}"))?;
        Ok(d)
    }

    /// Static checkpoint capabilities of the loaded detector (preserving initial `default_head`).
    pub(crate) fn checkpoint_profile(&self) -> CheckpointProfile {
        let p = self.predictor.borrow();
        let mut profile = p.detector().checkpoint_profile();
        profile.default_head = self.default_head;
        profile
    }

    /// Take a reusable RGBA byte buffer of length `len` (zero heap allocation once warmed up).
    pub(crate) fn take_rgba_buffer(&self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut *self.rgba_pool.borrow_mut());
        buf.resize(len, 0);
        buf
    }

    /// Return a previously taken RGBA byte buffer to the pool, retaining the larger backing capacity.
    pub(crate) fn return_rgba_buffer(&self, buf: Vec<u8>) {
        keep_larger(&mut self.rgba_pool.borrow_mut(), buf);
    }

    /// Return a previously taken RGB staging buffer to the scratch pool, retaining the larger backing capacity.
    pub(crate) fn return_rgb_buffer(&self, buf: Vec<u8>) {
        keep_larger(&mut self.scratch.borrow_mut().rgb, buf);
    }

    /// The backend in use.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Backend, model and class details.
    pub fn info(&self) -> DetectorInfo {
        let p = self.predictor.borrow();
        let det = p.detector();
        let precision = if det.int8().is_some() {
            Precision::Int8
        } else if p.precision() == VisionPrecision::F16 {
            Precision::F16
        } else {
            Precision::F32
        };
        let precision_fallback = self.precision_fallback.clone().or_else(|| p.fallback().map(str::to_string));
        let mut profile = det.checkpoint_profile();
        profile.default_head = self.default_head;
        let tier = profile.tier_for(self.default_head);
        DetectorInfo {
            backend: self.backend,
            device: p.device().to_string(),
            adapter: gpu_adapter_name(self.gpu.as_ref()),
            fallback: self.fallback.clone(),
            precision,
            precision_fallback,
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: available_threads(),
            family: if det.is_v2() { "folo2" } else { "folo" }.to_string(),
            arch: p.arch(),
            head_mode: self.default_head.as_str().to_string(),
            has_o2o: det.has_o2o(),
            has_iou_head: p.model_v2().is_some_and(|m| m.config().iou_head),
            checkpoint_profile: tier.as_str().to_string(),
            imgsz: self.base_cfg.imgsz,
            classes: p.classes().to_vec(),
            model_id: self.model_id.clone(),
        }
    }

    /// Detect objects in an RGBA image (`width * height * 4` bytes, rows top to bottom, alpha ignored).
    /// Boxes are in image pixels, highest score first.
    pub async fn detect(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: DetectOptions,
    ) -> Result<DetectResult, String> {
        let t0 = Instant::now();
        validate_rgba(rgba, width, height)?;
        let profile = self.checkpoint_profile();
        let resolved = opts.resolve(&profile, self.base_cfg.imgsz)?;
        let nms = nms_from_resolved(&resolved, opts.per_class_conf, opts.conf_inclusive)?;
        self.detect_single_resolved(rgba, width, height, &resolved, &nms, t0).await
    }

    /// Single-pass detection at a pre-resolved [`ResolvedInference`] and [`NmsConfig`].
    pub(crate) async fn detect_single_resolved(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        resolved: &ResolvedInference,
        nms: &NmsConfig,
        t0: Instant,
    ) -> Result<DetectResult, String> {
        let cfg = resolved.predict_config();
        self.detect_single_with_cfg(
            rgba,
            width,
            height,
            &cfg,
            nms,
            resolved.refine_edges,
            resolved.to_api(),
            t0,
        )
        .await
    }

    /// Single-pass detection at an explicit validated `cfg` (used by `detect`, single-tile `detect_tiled`, and
    /// single-view `detect_tta`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn detect_single_with_cfg(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        cfg: &PredictConfig,
        nms: &NmsConfig,
        refine_edges: bool,
        effective: EffectiveInference,
        t0: Instant,
    ) -> Result<DetectResult, String> {
        let Some(ctx) = &self.gpu else {
            let head = cfg.head.unwrap_or(self.default_head);
            let (detections, timing) = self.detect_cpu_raw(
                rgba,
                width,
                height,
                cfg.imgsz,
                cfg.rect,
                head,
                cfg.iou_alpha,
                refine_edges,
                nms,
                t0,
            )?;
            return Ok(self.build_result(width, height, detections, timing, effective));
        };

        let pooled = PooledRgb::new(self, rgba, width, height)?;
        let rgb_ms = ms(t0);
        let (mut dets, timing) = self
            .detect_gpu_batch_once(ctx, std::slice::from_ref(pooled.image()), cfg, nms, refine_edges)
            .await
            .map_err(BatchError::into_string)?;
        let detections = dets.pop().expect("one image in, one out");
        let timing = Timing::new(rgb_ms + timing.preprocess_ms, timing.inference_ms, timing.postprocess_ms);
        Ok(self.build_result(width, height, detections, timing, effective))
    }

    /// Wrap detections, timing, and effective settings into a [`DetectResult`] matching docs/API.md's `/api/predict`.
    pub(crate) fn build_result(
        &self,
        width: u32,
        height: u32,
        detections: Vec<Detection>,
        timing: Timing,
        effective: EffectiveInference,
    ) -> DetectResult {
        let p = self.predictor.borrow();
        let pred = folo_vision::Prediction { width, height, detections, timing };
        DetectResult {
            response: folo_api::PredictResponse {
                model_id: self.model_id.clone(),
                image: folo_api::ImageSize { width, height },
                boxes: pred.scored_boxes(p.classes()),
                timing: pred.timing.to_api(),
                device: p.device().to_string(),
                cold: false,
                effective: Some(Box::new(effective)),
            },
            backend: self.backend,
        }
    }

    /// Direct CPU path: letterboxes RGBA straight into planar `f32` (reusing [`Detector::scratch`], zero
    /// intermediate RGB allocation), runs candidate-first / sparse CPU decode, and optionally refines edges
    /// directly from the planar `f32` canvas — matching `folo_vision::Predictor::predict[_refined_edges]` bit
    /// for bit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn detect_cpu_raw(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        imgsz: u32,
        rect: bool,
        head: HeadMode,
        iou_alpha: f32,
        refine_edges: bool,
        nms: &NmsConfig,
        t0: Instant,
    ) -> Result<(Vec<Detection>, Timing), String> {
        let opts = LetterboxOptions { stride: rect.then_some(32), ..LetterboxOptions::default() };
        let lb = Letterbox::compute(width, height, imgsz, imgsz, &opts);
        let [ow, oh] = lb.out.map(|v| v as usize);
        let mut buf = folo_core::cpu::take_buffer(3 * ow * oh);
        {
            let mut scratch = self.scratch.borrow_mut();
            letterbox_rgba_planar_f32_with_scratch(
                rgba,
                width,
                height,
                &lb,
                PAD_VALUE,
                INV_255,
                &mut buf,
                &mut scratch,
            );
        }
        let input = Tensor::from_vec(buf, [1, 3, oh, ow]).map_err(err)?;
        let pre = ms(t0);

        let p = self.predictor.borrow();
        let det = p.detector();
        let default_iou_alpha = (iou_alpha - DEFAULT_IOU_FUSION_ALPHA).abs() == 0.0;
        let same_head = head == det.head_mode();
        macro_rules! run_cands {
            ($model:expr) => {{
                let t1 = Instant::now();
                let cands = $model.predict_candidates(&input, nms).map_err(err)?;
                let inf = ms(t1);
                let t2 = Instant::now();
                ($model.finish_candidates(&cands[0], nms), inf, ms(t2))
            }};
        }
        let (mut raw_dets, inf, mut post) = if same_head
            && let Some(m) = det.as_v1()
            && m.candidates_first_applies(Device::Cpu, nms)
        {
            run_cands!(m)
        } else if same_head
            && let Some(m) = det.as_v2()
            && (!m.head.has_iou_head || (default_iou_alpha && nms.iou_rank_blend == 0.0))
            && m.candidates_first_applies(Device::Cpu, nms)
        {
            run_cands!(m)
        } else {
            let t1 = Instant::now();
            let out = {
                let _g = no_grad();
                det.forward_head(&input, head).map_err(err)?
            };
            let inf = ms(t1);
            let t2 = Instant::now();
            let dets = out.detections(nms, iou_alpha).map_err(err)?.pop().expect("one image in, one out");
            (dets, inf, ms(t2))
        };

        if refine_edges {
            let t_edge = Instant::now();
            input
                .with_f32_slice(|pixels| {
                    refine_planar_f32_boxes(pixels, oh, ow, &lb, &mut raw_dets);
                })
                .map_err(err)?;
            post += ms(t_edge);
        }

        let t_unmap = Instant::now();
        let detections: Vec<Detection> = raw_dets
            .into_iter()
            .map(|d| {
                let [x1, y1, x2, y2] = lb.unmap_xyxy([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]);
                Detection { bbox: Xyxy::new(x1, y1, x2, y2), ..d }
            })
            .collect();
        post += ms(t_unmap);
        Ok((detections, Timing::new(pre, inf, post)))
    }
}

/// Validates RGBA image dimensions and byte length, returning the pixel count `width * height`.
pub(crate) fn validate_rgba(rgba: &[u8], width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err(format!("image is empty ({width}x{height})"));
    }
    // Checked: `usize` is 32 bits on wasm32, where 65536 x 65536 x 4 would wrap to 0; also cap at `isize::MAX`.
    let n = (width as usize)
        .checked_mul(height as usize)
        .filter(|n| n.checked_mul(4).is_some_and(|b| b <= isize::MAX as usize))
        .ok_or_else(|| format!("image is too large ({width}x{height})"))?;
    if rgba.len() != n * 4 {
        return Err(format!(
            "expected {} RGBA bytes for a {width}x{height} image, got {}",
            n * 4,
            rgba.len()
        ));
    }
    Ok(n)
}

/// RGBA → folo-data's RGB [`Image`], checking the size.
pub fn rgba_to_image(rgba: &[u8], width: u32, height: u32) -> Result<Image, String> {
    let n = validate_rgba(rgba, width, height)?;
    let mut data = vec![0u8; n * 3];
    rgba_to_rgb(rgba, &mut data);
    Ok(Image { width, height, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validators_cover_edge_cases() {
        for ok in [32, 640, 8192] {
            assert!(validate_imgsz(ok).is_ok());
        }
        for bad in [0, 48, 8224] {
            assert!(validate_imgsz(bad).is_err());
        }
        assert!(validate_detect_params(0.0, 1.0, 1).is_ok());
        for (c, i, m) in [(f32::NAN, 0.5, 10), (0.5, f32::INFINITY, 10), (0.5, 0.5, 0)] {
            assert!(validate_detect_params(c, i, m).is_err());
        }
    }
}
