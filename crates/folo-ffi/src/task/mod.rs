//! Models with a head beside the detector's: what segmentation (`segment.rs`) and pose (`pose.rs`) share. That is
//! loading, the network input made straight from the caller's pixels, timing, and `folo_model_inspect_task`.

mod pose;
mod segment;

pub(crate) use pose::{POSE_MODELS, pose_info_json, predict_pose};
pub(crate) use segment::{SEGMENT_MODELS, predict_segment, segment_info_json};

use std::ffi::c_char;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use folo_core::{Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_nn::io::safetensors::Container;
use folo_nn::io::{FileMetadata, FoloFile};
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_vision::predict::ImageView;
use folo_vision::{Detector, Timing};
use serde::Serialize;
use serde_json::{Value, json};

use crate::device::{adapter_name, resolve_target, tensor_core_info};
use crate::error::{
    FfiError, FfiResult, alloc_owned_cstring, check_non_empty_path, lock_unpoisoned, to_json, validate_imgsz,
};
use crate::options::{LoadOptions, TaskOptions};

/// A model whose `.folo` file has a `folo.task` of its own.
pub(crate) trait TaskNet: Module + Sized {
    /// `folo.task`.
    const TASK: &'static str;
    /// What the network returns, what it finds in an image, and the settings for getting from one to the other.
    type Output;
    type Found;
    type Settings;

    fn read(file: &FoloFile) -> folo_vision::Result<Self>;
    fn fuse(&mut self) -> folo_vision::Result<()>;
    fn detector(&self) -> &Detector;
    fn forward(&self, input: &Tensor) -> folo_vision::Result<Self::Output>;
    fn finish(
        &self,
        out: &Self::Output,
        letterbox: Letterbox,
        settings: &Self::Settings,
    ) -> folo_vision::Result<Vec<Vec<Self::Found>>>;
}

/// A loaded model. Calls on one handle take turns.
pub(crate) struct TaskHandle<M> {
    model: Mutex<M>,
    /// Input size without an `imgsz` option.
    imgsz: u32,
    precision_fallback: Option<String>,
}

/// Where the pixels of a call come from.
pub(crate) enum Source<'a> {
    Pixels(ImageView<'a>),
    File(&'a Path),
}

/// What one call found, and how.
pub(crate) struct Found<T> {
    pub(crate) size: [u32; 2],
    pub(crate) objects: Vec<T>,
    pub(crate) timing: Timing,
    pub(crate) imgsz: u32,
}

/// Loads a fused model onto the device that `opts` ask for.
pub(crate) fn open<M: TaskNet>(path: &Path, opts: &LoadOptions) -> FfiResult<TaskHandle<M>> {
    check_non_empty_path(path, "model_path")?;
    let target = resolve_target(opts.device_spec(), opts.requested_precision()?, opts.tensor_cores)?;
    if target.int8 {
        let message = format!("precision `int8` is for detection, not for {} models", M::TASK);
        return Err(FfiError::new(crate::error::FoloStatus::NotSupported, message));
    }
    // Read, not mapped: another program could truncate the file while its weights are loaded.
    let bytes =
        std::fs::read(path).map_err(|e| FfiError::io(format!("cannot read {}: {e}", path.display())))?;
    let bad = |e: String| FfiError::invalid_weights(format!("{}: {e}", path.display()));
    let file = FoloFile::from_bytes(bytes).map_err(|e| bad(e.to_string()))?;
    let task = file.task();
    if task.as_str() != M::TASK {
        return Err(bad(format!("this file holds a `{task}` model, not a `{}` model", M::TASK)));
    }
    let mut model = M::read(&file).map_err(|e| bad(e.summary()))?;
    if !model.detector().is_fused() {
        model.fuse().map_err(FfiError::from_vision)?;
    }
    model.to_device(target.device).map_err(FfiError::from_nn)?;
    model.to_dtype(target.precision.dtype()).map_err(FfiError::from_nn)?;
    let imgsz = opts.imgsz.unwrap_or(model.detector().imgsz());
    validate_imgsz(imgsz, "imgsz")?;
    Ok(TaskHandle { model: Mutex::new(model), imgsz, precision_fallback: target.precision_fallback })
}

/// The network input of one frame, read from where its pixels are.
fn network_input(
    view: ImageView<'_>,
    imgsz: u32,
    det: &Detector,
) -> folo_vision::Result<(Tensor, Letterbox)> {
    let lb = Letterbox::compute(view.width(), view.height(), imgsz, imgsz, &LetterboxOptions::default());
    let side = imgsz as usize;
    let mut planes = vec![0f32; 3 * side * side];
    view.letterbox_planar(&lb, &mut planes);
    let input = Tensor::from_vec(planes, [1, 3, side, side])?;
    Ok((input.to_device(det.device())?.to_dtype(det.dtype())?, lb))
}

impl<M: TaskNet> TaskHandle<M> {
    /// Predicts one image, then gives `stage` what was found, still holding the model.
    pub(crate) fn predict<T>(
        &self,
        source: Source<'_>,
        opts: &TaskOptions,
        settings: &M::Settings,
        stage: impl FnOnce(&M, Found<M::Found>) -> FfiResult<T>,
    ) -> FfiResult<T> {
        let start = Instant::now();
        let decoded: Image;
        let view = match source {
            Source::Pixels(view) => view,
            Source::File(path) => {
                check_non_empty_path(path, "image_path")?;
                decoded = folo_data::read_image(path).map_err(FfiError::from_data)?;
                (&decoded).into()
            }
        };
        let decode_ms = start.elapsed().as_secs_f64() * 1e3;

        // Waiting for another call's turn is not part of the timing, as for detectors.
        let model = lock_unpoisoned(&self.model);
        let imgsz = opts.imgsz.unwrap_or(self.imgsz);
        let device = model.detector().device();
        let _guard = no_grad();
        let mut stage_start = Instant::now();
        let mut lap = |wait: bool| -> folo_vision::Result<f64> {
            if wait && opts.detailed_timing && !device.is_cpu() {
                folo_core::backend::synchronize(device)?;
            }
            let now = Instant::now();
            Ok((now - std::mem::replace(&mut stage_start, now)).as_secs_f64() * 1e3)
        };
        let mut run = || {
            let (input, letterbox) = network_input(view, imgsz, model.detector())?;
            let pre = lap(true)?;
            let out = model.forward(&input)?;
            let inference = lap(true)?;
            let objects = model.finish(&out, letterbox, settings)?.pop().expect("one image");
            let timing = Timing::new(decode_ms + pre, inference, lap(false)?);
            Ok(Found { size: [view.width(), view.height()], objects, timing, imgsz })
        };
        let found = run().map_err(FfiError::from_vision)?;
        stage(&model, found)
    }

    /// Model metadata, with the fields of `extra` added.
    fn info_json(&self, extra: impl FnOnce(&M) -> Value) -> FfiResult<String> {
        let model = lock_unpoisoned(&self.model);
        let det = model.detector();
        let (tensor_cores, tensor_cores_status) = tensor_core_info(det.device());
        let mut info = json!({
            "arch": format!("{}-{}", det.arch(), M::TASK), "family": format!("folo-{}", M::TASK),
            "task": M::TASK, "device": det.device().to_string(), "adapter": adapter_name(det.device()),
            "tensor_cores": tensor_cores, "precision": det.dtype().to_string(),
            "precision_fallback": self.precision_fallback, "imgsz": self.imgsz, "model_imgsz": det.imgsz(),
            "in_channels": det.in_channels(), "num_classes": det.num_classes(), "classes": det.classes(),
        });
        if let Some(status) = tensor_cores_status {
            info["tensor_cores_status"] = json!(status);
        }
        if let (Value::Object(info), Value::Object(extra)) = (&mut info, extra(&model)) {
            info.extend(extra);
        }
        to_json(&info)
    }
}

/// The settings a result reports: `device`, `precision` and `effective`.
#[derive(Serialize)]
struct Report {
    device: String,
    precision: String,
    effective: Effective,
}

#[derive(Serialize)]
struct Effective {
    imgsz: u32,
    conf: f32,
    iou: f32,
    max_det: usize,
    nms_kind: &'static str,
    multi_label: bool,
    conf_inclusive: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask_threshold: Option<f32>,
}

impl Report {
    /// The fields without the braces around them.
    fn fields(det: &Detector, imgsz: u32, nms: &NmsConfig, mask_threshold: Option<f32>) -> FfiResult<String> {
        let report = Report {
            device: det.device().to_string(),
            precision: det.dtype().to_string(),
            effective: Effective {
                imgsz,
                conf: nms.conf,
                iou: nms.iou,
                max_det: nms.max_det,
                nms_kind: if nms.nms_kind == NmsKind::Diou { "diou" } else { "standard" },
                multi_label: nms.multi_label,
                conf_inclusive: nms.conf_inclusive,
                mask_threshold,
            },
        };
        let mut json = to_json(&report)?;
        json.pop();
        json.remove(0);
        Ok(json)
    }
}

/// `folo.task` of a `.folo` file. Only the file's header is read, and nothing is mapped, as in [`open`].
pub(crate) fn inspect_task(path: &Path) -> FfiResult<*mut c_char> {
    check_non_empty_path(path, "model_path")?;
    let header = Container::read_header(path).map_err(FfiError::from_nn)?;
    let meta = FileMetadata::from_map(&header.metadata.unwrap_or_default()).map_err(FfiError::from_nn)?;
    alloc_owned_cstring(meta.task().as_str().to_owned())
}
