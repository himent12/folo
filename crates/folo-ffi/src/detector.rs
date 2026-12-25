//! Detector handle registry, `.folo` loading, single/batch prediction, and hardware preset profiling.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use folo_api::{EffectiveInference, ImageSize, InferenceProfileReport, ScoredBox};
use folo_core::Device;
use folo_data::Image;
use folo_nn::io::ModelFile;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Calibration;
use folo_vision::preset::{CheckpointProfile, ResolvedInference, profile_predictor, resolve_all_presets};
use folo_vision::{Detector, PredictConfig, Prediction, Predictor};
use serde::Serialize;

use crate::device::{adapter_name, resolve_target, tensor_core_info};
use crate::error::{FfiError, FfiResult};
use crate::options::{LoadOptions, MAX_MATRIX_NMS_CANDIDATES, PredictOptions, ProfileOptions};
use crate::types::{
    FoloBatchPrediction, FoloDetector, FoloPrediction, StagedPrediction, alloc_batch_prediction,
    alloc_prediction,
};

struct DetectorInner {
    predictor: Predictor,
    default_imgsz: u32,
    model_imgsz: u32,
    default_head: HeadMode,
    precision_fallback: Option<String>,
}

impl DetectorInner {
    fn checkpoint_profile(&self) -> CheckpointProfile {
        let mut cp = CheckpointProfile::from_detector(self.predictor.detector());
        cp.default_head = self.default_head;
        cp.imgsz = self.model_imgsz;
        cp
    }

    fn restore_default_head(&mut self) {
        if self.predictor.detector().head_mode() != self.default_head {
            let mut cfg = self.predictor.config().clone();
            cfg.head = Some(self.default_head);
            let _ = self.predictor.set_config(cfg);
        }
    }
}

/// RAII guard restoring the detector's load-time `default_head` on every exit path (normal, error, or panic).
struct HeadRestoreGuard<'a> {
    inner: &'a mut DetectorInner,
}

impl Drop for HeadRestoreGuard<'_> {
    fn drop(&mut self) {
        self.inner.restore_default_head();
    }
}

/// Thread-safe handle payload stored in the global detector table.
pub(crate) struct DetectorHandle {
    inner: Mutex<DetectorInner>,
}

const MAX_HANDLE_ID: usize = usize::MAX >> 3;
static NEXT_HANDLE_ID: AtomicUsize = AtomicUsize::new(1);

/// Allocates a unique, non-zero, 8-byte-aligned handle token that never wraps or collides.
pub(crate) fn next_handle_token() -> FfiResult<usize> {
    let mut cur = NEXT_HANDLE_ID.load(Ordering::Relaxed);
    loop {
        if cur > MAX_HANDLE_ID {
            return Err(FfiError::internal("FFI handle space exhausted"));
        }
        match NEXT_HANDLE_ID.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(id) => return Ok(id << 3),
            Err(observed) => cur = observed,
        }
    }
}

fn detectors() -> &'static RwLock<HashMap<usize, Arc<DetectorHandle>>> {
    static TABLE: OnceLock<RwLock<HashMap<usize, Arc<DetectorHandle>>>> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub(crate) fn insert_detector(handle: DetectorHandle) -> FfiResult<*mut FoloDetector> {
    let token = next_handle_token()?;
    detectors().write().unwrap_or_else(|e| e.into_inner()).insert(token, Arc::new(handle));
    Ok(std::ptr::without_provenance_mut(token))
}

pub(crate) fn lookup_detector(ptr: *const FoloDetector) -> FfiResult<Arc<DetectorHandle>> {
    if ptr.is_null() {
        return Err(FfiError::invalid_handle("detector"));
    }
    let token = ptr.addr();
    detectors()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned()
        .ok_or_else(|| FfiError::invalid_handle("detector"))
}

pub(crate) fn remove_detector(ptr: *mut FoloDetector) {
    if ptr.is_null() {
        return;
    }
    let token = ptr.addr();
    let _ = detectors().write().unwrap_or_else(|e| e.into_inner()).remove(&token);
}

fn read_model_file(path: &Path) -> FfiResult<ModelFile> {
    if path.as_os_str().is_empty() {
        return Err(FfiError::invalid_config("model_path must not be empty"));
    }
    let bytes =
        std::fs::read(path).map_err(|e| FfiError::io(format!("cannot read {}: {e}", path.display())))?;
    ModelFile::from_bytes(bytes).map_err(FfiError::from_nn)
}

fn precision_str(predictor: &Predictor) -> &'static str {
    if predictor.detector().int8().is_some() { "int8" } else { predictor.precision().as_str() }
}

/// Loads a `.folo` checkpoint (`folo-*` or `folo2-*`) according to `opts`.
pub(crate) fn load_detector(path: &Path, opts: &LoadOptions) -> FfiResult<DetectorHandle> {
    if path.as_os_str().is_empty() {
        return Err(FfiError::invalid_config("model_path must not be empty"));
    }
    let req_precision = opts.requested_precision()?;
    let target = resolve_target(opts.device_spec(), req_precision, opts.tensor_cores)?;
    let file = read_model_file(path)?;

    let model = if target.int8 {
        let cal = Calibration::from_metadata(file.metadata())
            .map_err(|e| {
                FfiError::invalid_weights(format!("{}: unreadable int8 calibration ({e})", path.display()))
            })?
            .ok_or_else(|| {
                FfiError::invalid_weights(format!(
                    "{}: no int8 calibration metadata (folo.quant); run `folo quantize` first",
                    path.display()
                ))
            })?;
        let mut det = Detector::from_file_for_inference(&file, Device::Cpu, folo_core::DType::F32)
            .map_err(FfiError::from_nn)?;
        det.set_int8(Some(cal)).map_err(|e| {
            FfiError::invalid_weights(format!("{}: cannot activate int8 calibration ({e})", path.display()))
        })?;
        det
    } else {
        let dtype = target.precision.dtype();
        folo_vision::precompile::precompile_inference(&file, target.device, dtype, "ffi", "");
        Detector::from_file_for_inference(&file, target.device, dtype).map_err(FfiError::from_nn)?
    };

    let model_imgsz = model.imgsz();
    let default_head = model.head_mode();
    let default_imgsz = opts.imgsz.unwrap_or(model_imgsz);
    let base_cfg = PredictConfig { imgsz: default_imgsz, ..PredictConfig::default() };
    let predictor = Predictor::from_detector(model, base_cfg).map_err(FfiError::from_vision)?;

    Ok(DetectorHandle {
        inner: Mutex::new(DetectorInner {
            predictor,
            default_imgsz,
            model_imgsz,
            default_head,
            precision_fallback: target.precision_fallback,
        }),
    })
}

#[derive(Serialize)]
struct DetectorInfoJson {
    arch: String,
    family: String,
    scale: String,
    task: &'static str,
    device: String,
    adapter: Option<String>,
    tensor_cores: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tensor_cores_status: Option<String>,
    precision: String,
    precision_fallback: Option<String>,
    imgsz: u32,
    model_imgsz: u32,
    in_channels: usize,
    num_classes: usize,
    classes: Vec<String>,
    head_mode: String,
    has_o2o: bool,
    has_iou_head: bool,
    coco_fit: bool,
    checkpoint_profile: String,
    is_int8: bool,
}

/// Serializes loaded detector metadata to JSON.
pub(crate) fn detector_info_json(handle: &DetectorHandle) -> FfiResult<String> {
    let guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let det = guard.predictor.detector();
    let cp = guard.checkpoint_profile();
    let tier = cp.tier_for(guard.default_head);
    let (tensor_cores, tensor_cores_status) = tensor_core_info(det.device());
    let info = DetectorInfoJson {
        arch: det.arch(),
        family: det.family().to_string(),
        scale: det.scale().to_string(),
        task: "detect",
        device: det.device().to_string(),
        adapter: adapter_name(det.device()),
        tensor_cores,
        tensor_cores_status,
        precision: precision_str(&guard.predictor).to_string(),
        precision_fallback: guard.precision_fallback.clone(),
        imgsz: guard.default_imgsz,
        model_imgsz: guard.model_imgsz,
        in_channels: det.in_channels(),
        num_classes: det.num_classes(),
        classes: det.classes().to_vec(),
        head_mode: guard.default_head.as_str().to_string(),
        has_o2o: det.has_o2o(),
        has_iou_head: det.has_iou_head(),
        coco_fit: det.coco_fit(),
        checkpoint_profile: tier.as_str().to_string(),
        is_int8: det.int8().is_some(),
    };
    serde_json::to_string(&info).map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))
}

#[derive(Serialize)]
struct PredictionJson {
    image: ImageSize,
    boxes: Vec<ScoredBox>,
    timing: folo_api::Timing,
    device: String,
    precision: String,
    effective: EffectiveInference,
    #[serde(skip_serializing_if = "Option::is_none")]
    iou_rank_blend: Option<f32>,
}

#[derive(Serialize)]
struct BatchPredictionJson {
    count: usize,
    device: String,
    precision: String,
    effective: EffectiveInference,
    #[serde(skip_serializing_if = "Option::is_none")]
    iou_rank_blend: Option<f32>,
    results: Vec<PredictionJson>,
}

fn apply_predict_settings(
    predictor: &mut Predictor,
    resolved: &ResolvedInference,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    detailed_timing: bool,
) -> FfiResult<()> {
    predictor.apply_resolved(resolved).map_err(FfiError::from_vision)?;
    predictor.set_per_class_conf(per_class_conf).map_err(FfiError::from_vision)?;
    predictor.set_conf_inclusive(conf_inclusive);
    predictor.set_detailed_timing(detailed_timing);
    let max_nms = resolved.nms_kind.is_matrix().then_some(MAX_MATRIX_NMS_CANDIDATES);
    predictor.set_max_nms(max_nms);
    Ok(())
}

fn prediction_json_object(
    pred: &Prediction,
    classes: &[String],
    device: &str,
    precision: &str,
    effective: &EffectiveInference,
    iou_rank_blend: Option<f32>,
) -> PredictionJson {
    PredictionJson {
        image: ImageSize { width: pred.width, height: pred.height },
        boxes: pred.scored_boxes(classes),
        timing: pred.timing.to_api(),
        device: device.to_string(),
        precision: precision.to_string(),
        effective: effective.clone(),
        iou_rank_blend,
    }
}

/// Runs single-image prediction on an already-decoded RGB [`Image`], adding `extra_decode_ms` to preprocess timing.
pub(crate) fn predict_image_owned(
    handle: &DetectorHandle,
    img: &Image,
    opts: &PredictOptions,
    extra_decode_ms: f64,
) -> FfiResult<*mut FoloPrediction> {
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let profile = guard.checkpoint_profile();
    let (resolved, per_class_conf) = opts.resolve(&profile, guard.default_imgsz)?;
    let restore = HeadRestoreGuard { inner: &mut guard };
    apply_predict_settings(
        &mut restore.inner.predictor,
        &resolved,
        per_class_conf,
        opts.conf_inclusive,
        opts.detailed_timing,
    )?;

    let mut pred = restore.inner.predictor.predict(img).map_err(FfiError::from_vision)?;
    if extra_decode_ms > 0.0 {
        pred.timing = folo_vision::Timing::new(
            pred.timing.preprocess_ms + extra_decode_ms,
            pred.timing.inference_ms,
            pred.timing.postprocess_ms,
        );
    }

    let device = restore.inner.predictor.device().to_string();
    let precision = precision_str(&restore.inner.predictor).to_string();
    let effective = resolved.to_api();
    let iou_rank_blend = (resolved.iou_rank_blend > 0.0).then_some(resolved.iou_rank_blend);
    let json_obj = prediction_json_object(
        &pred,
        restore.inner.predictor.classes(),
        &device,
        &precision,
        &effective,
        iou_rank_blend,
    );
    let json_str = serde_json::to_string(&json_obj)
        .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
    alloc_prediction(&pred, json_str)
}

/// Decodes an image file on disk and predicts it.
pub(crate) fn predict_file(
    handle: &DetectorHandle,
    path: &Path,
    opts: &PredictOptions,
) -> FfiResult<*mut FoloPrediction> {
    if path.as_os_str().is_empty() {
        return Err(FfiError::invalid_config("image_path must not be empty"));
    }
    // Validate options up front so bad options fail deterministically before disk I/O.
    {
        let guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
        let profile = guard.checkpoint_profile();
        let _ = opts.resolve(&profile, guard.default_imgsz)?;
    }
    let t0 = Instant::now();
    let img = folo_data::read_image(path).map_err(FfiError::from_data)?;
    let decode_ms = t0.elapsed().as_secs_f64() * 1e3;
    predict_image_owned(handle, &img, opts, decode_ms)
}

/// Runs batched prediction on a slice of owned RGB [`Image`]s.
pub(crate) fn predict_batch_owned(
    handle: &DetectorHandle,
    imgs: &[Image],
    opts: &PredictOptions,
    per_image_decode_ms: f64,
) -> FfiResult<*mut FoloBatchPrediction> {
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let profile = guard.checkpoint_profile();
    let (resolved, per_class_conf) = opts.resolve(&profile, guard.default_imgsz)?;
    let restore = HeadRestoreGuard { inner: &mut guard };

    let mut preds = if imgs.is_empty() {
        Vec::new()
    } else {
        apply_predict_settings(
            &mut restore.inner.predictor,
            &resolved,
            per_class_conf,
            opts.conf_inclusive,
            opts.detailed_timing,
        )?;
        restore.inner.predictor.predict_batch(imgs).map_err(FfiError::from_vision)?
    };
    if per_image_decode_ms > 0.0 {
        for p in &mut preds {
            p.timing = folo_vision::Timing::new(
                p.timing.preprocess_ms + per_image_decode_ms,
                p.timing.inference_ms,
                p.timing.postprocess_ms,
            );
        }
    }

    let device = restore.inner.predictor.device().to_string();
    let precision = precision_str(&restore.inner.predictor).to_string();
    let effective = resolved.to_api();
    let iou_rank_blend = (resolved.iou_rank_blend > 0.0).then_some(resolved.iou_rank_blend);
    let classes = restore.inner.predictor.classes();

    // Stage all items with safe RAII types first so no raw pointer can ever leak on error or unwind.
    let mut json_results = Vec::with_capacity(preds.len());
    let mut staged_items = Vec::with_capacity(preds.len());
    for p in &preds {
        let obj = prediction_json_object(p, classes, &device, &precision, &effective, iou_rank_blend);
        let item_json = serde_json::to_string(&obj)
            .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
        staged_items.push(StagedPrediction::new(p, item_json)?);
        json_results.push(obj);
    }

    let batch_json_obj = BatchPredictionJson {
        count: json_results.len(),
        device,
        precision,
        effective,
        iou_rank_blend,
        results: json_results,
    };
    let batch_json = serde_json::to_string(&batch_json_obj)
        .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
    alloc_batch_prediction(staged_items, batch_json)
}

/// Decodes a batch of image paths and runs batched prediction.
pub(crate) fn predict_batch_files(
    handle: &DetectorHandle,
    paths: &[&Path],
    opts: &PredictOptions,
) -> FfiResult<*mut FoloBatchPrediction> {
    for p in paths {
        if p.as_os_str().is_empty() {
            return Err(FfiError::invalid_config("image_paths entry must not be empty"));
        }
    }
    // Validate options up front before decoding.
    {
        let guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
        let profile = guard.checkpoint_profile();
        let _ = opts.resolve(&profile, guard.default_imgsz)?;
    }
    let t0 = Instant::now();
    let mut imgs = Vec::with_capacity(paths.len());
    for p in paths {
        imgs.push(folo_data::read_image(p).map_err(FfiError::from_data)?);
    }
    let per_image_decode_ms =
        if imgs.is_empty() { 0.0 } else { (t0.elapsed().as_secs_f64() * 1e3) / imgs.len() as f64 };
    predict_batch_owned(handle, &imgs, opts, per_image_decode_ms)
}

/// Validates [`ProfileOptions`] against `handle`'s checkpoint profile up front (before disk I/O).
pub(crate) fn validate_profile_options(handle: &DetectorHandle, opts: &ProfileOptions) -> FfiResult<()> {
    let guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = opts.to_profile_config(guard.default_imgsz, guard.model_imgsz)?;
    let cp = guard.checkpoint_profile();
    let _ = resolve_all_presets(&cp, cfg.task, &cfg.overrides).map_err(FfiError::from_vision)?;
    Ok(())
}

/// Runs hardware latency-budget preset profiling on the detector's live device and weights.
pub(crate) fn profile_detector_handle(
    handle: &DetectorHandle,
    probe: Option<&Image>,
    opts: &ProfileOptions,
) -> FfiResult<String> {
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    guard.restore_default_head();
    let cfg = opts.to_profile_config(guard.default_imgsz, guard.model_imgsz)?;
    let slice = probe.map(std::slice::from_ref);
    let report: InferenceProfileReport =
        profile_predictor(&mut guard.predictor, slice, &cfg).map_err(FfiError::from_vision)?;
    serde_json::to_string(&report).map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))
}
