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
use folo_vision::model::quant::Calibration;
use folo_vision::preset::{CheckpointProfile, ResolvedInference, profile_predictor};
use folo_vision::{Detector, PredictConfig, Prediction, Predictor};
use serde::Serialize;

use crate::device::{adapter_name, resolve_target};
use crate::error::{FfiError, FfiResult};
use crate::options::{LoadOptions, MAX_MATRIX_NMS_CANDIDATES, PredictOptions, ProfileOptions};
use crate::types::{
    FoloBatchPrediction, FoloDetector, FoloPrediction, alloc_batch_prediction, alloc_prediction,
    build_prediction_struct,
};

struct DetectorInner {
    predictor: Predictor,
    default_imgsz: u32,
    precision_fallback: Option<String>,
}

/// Thread-safe handle payload stored in the global detector table.
pub(crate) struct DetectorHandle {
    inner: Mutex<DetectorInner>,
}

static NEXT_HANDLE_ID: AtomicUsize = AtomicUsize::new(1);

pub(crate) fn next_handle_token() -> usize {
    let id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    // Shifted left by 3 so the opaque token is always non-zero and 8-byte aligned.
    id.checked_shl(3).expect("FFI handle space exhausted")
}

fn detectors() -> &'static RwLock<HashMap<usize, Arc<DetectorHandle>>> {
    static TABLE: OnceLock<RwLock<HashMap<usize, Arc<DetectorHandle>>>> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub(crate) fn insert_detector(handle: DetectorHandle) -> *mut FoloDetector {
    let token = next_handle_token();
    detectors().write().unwrap_or_else(|e| e.into_inner()).insert(token, Arc::new(handle));
    std::ptr::without_provenance_mut(token)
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

    let default_imgsz = opts.imgsz.unwrap_or_else(|| model.imgsz());
    let base_cfg = PredictConfig { imgsz: default_imgsz, ..PredictConfig::default() };
    let predictor = Predictor::from_detector(model, base_cfg).map_err(FfiError::from_vision)?;

    Ok(DetectorHandle {
        inner: Mutex::new(DetectorInner {
            predictor,
            default_imgsz,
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
    let cp = CheckpointProfile::from_detector(det);
    let tier = cp.tier_for(det.head_mode());
    let info = DetectorInfoJson {
        arch: det.arch(),
        family: det.family().to_string(),
        scale: det.scale().to_string(),
        task: "detect",
        device: det.device().to_string(),
        adapter: adapter_name(det.device()),
        precision: precision_str(&guard.predictor).to_string(),
        precision_fallback: guard.precision_fallback.clone(),
        imgsz: guard.default_imgsz,
        model_imgsz: det.imgsz(),
        in_channels: det.in_channels(),
        num_classes: det.num_classes(),
        classes: det.classes().to_vec(),
        head_mode: det.head_mode().as_str().to_string(),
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
}

#[derive(Serialize)]
struct BatchPredictionJson {
    count: usize,
    device: String,
    precision: String,
    effective: EffectiveInference,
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
) -> PredictionJson {
    PredictionJson {
        image: ImageSize { width: pred.width, height: pred.height },
        boxes: pred.scored_boxes(classes),
        timing: pred.timing.to_api(),
        device: device.to_string(),
        precision: precision.to_string(),
        effective: effective.clone(),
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
    let profile = CheckpointProfile::from_detector(guard.predictor.detector());
    let (resolved, per_class_conf) = opts.resolve(&profile, guard.default_imgsz)?;
    apply_predict_settings(
        &mut guard.predictor,
        &resolved,
        per_class_conf,
        opts.conf_inclusive,
        opts.detailed_timing,
    )?;

    let mut pred = guard.predictor.predict(img).map_err(FfiError::from_vision)?;
    if extra_decode_ms > 0.0 {
        pred.timing = folo_vision::Timing::new(
            pred.timing.preprocess_ms + extra_decode_ms,
            pred.timing.inference_ms,
            pred.timing.postprocess_ms,
        );
    }

    let device = guard.predictor.device().to_string();
    let precision = precision_str(&guard.predictor).to_string();
    let effective = resolved.to_api();
    let json_obj = prediction_json_object(&pred, guard.predictor.classes(), &device, &precision, &effective);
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
        let profile = CheckpointProfile::from_detector(guard.predictor.detector());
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
    let profile = CheckpointProfile::from_detector(guard.predictor.detector());
    let (resolved, per_class_conf) = opts.resolve(&profile, guard.default_imgsz)?;
    apply_predict_settings(
        &mut guard.predictor,
        &resolved,
        per_class_conf,
        opts.conf_inclusive,
        opts.detailed_timing,
    )?;

    let mut preds = if imgs.is_empty() {
        Vec::new()
    } else {
        guard.predictor.predict_batch(imgs).map_err(FfiError::from_vision)?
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

    let device = guard.predictor.device().to_string();
    let precision = precision_str(&guard.predictor).to_string();
    let effective = resolved.to_api();
    let classes = guard.predictor.classes();

    let mut json_results = Vec::with_capacity(preds.len());
    let mut items = Vec::with_capacity(preds.len());
    for p in &preds {
        let obj = prediction_json_object(p, classes, &device, &precision, &effective);
        let item_json = serde_json::to_string(&obj)
            .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
        items.push(build_prediction_struct(p, item_json)?);
        json_results.push(obj);
    }

    let batch_json_obj = BatchPredictionJson {
        count: json_results.len(),
        device,
        precision,
        effective,
        results: json_results,
    };
    let batch_json = serde_json::to_string(&batch_json_obj)
        .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
    alloc_batch_prediction(items, batch_json)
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
        let profile = CheckpointProfile::from_detector(guard.predictor.detector());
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

/// Runs hardware latency-budget preset profiling on the detector's live device and weights.
pub(crate) fn profile_detector_handle(
    handle: &DetectorHandle,
    probe: Option<&Image>,
    opts: &ProfileOptions,
) -> FfiResult<String> {
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = opts.to_profile_config(guard.default_imgsz, guard.predictor.imgsz())?;
    let slice = probe.map(std::slice::from_ref);
    let report: InferenceProfileReport =
        profile_predictor(&mut guard.predictor, slice, &cfg).map_err(FfiError::from_vision)?;
    serde_json::to_string(&report).map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))
}
