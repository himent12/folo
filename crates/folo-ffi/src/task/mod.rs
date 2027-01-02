//! Models of a task other than detection: segmentation (`segment.rs`), pose (`pose.rs`), classification
//! (`classify.rs`), oriented boxes (`obb.rs`), semantic segmentation (`semseg.rs`) and depth (`depth.rs`). They share
//! loading, the network input made straight from the caller's pixels, timing, the fields that all results report, and
//! `folo_model_inspect_task`.

mod classify;
mod depth;
mod obb;
mod pose;
mod segment;
mod semseg;

pub(crate) use classify::{CLASSIFY_MODELS, classify_info_json, predict_classify};
pub(crate) use depth::{DEPTH_MODELS, Depths, depth_info_json, predict_depth};
pub(crate) use obb::{OBB_MODELS, obb_info_json, predict_obb};
pub(crate) use pose::{POSE_MODELS, pose_info_json, predict_pose};
pub(crate) use segment::{SEGMENT_MODELS, predict_segment, segment_info_json};
pub(crate) use semseg::{SEMSEG_MODELS, predict_semseg, semseg_info_json};

use std::ffi::{CString, c_char};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use folo_core::cpu::take_buffer;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Image, Letterbox};
use folo_nn::Module;
use folo_nn::io::safetensors::Container;
use folo_nn::io::{FileMetadata, FoloFile};
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_vision::predict::{ImageView, InputSize};
use folo_vision::{Detector, Timing};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};

use crate::device::{adapter_name, fit_cpu_cache, resolve_target, tensor_core_info};
use crate::error::{
    FfiError, FfiResult, alloc_owned_cstring, check_non_empty_path, lock_unpoisoned, make_cstring, to_json,
    validate_imgsz,
};
use crate::ingest::Frame;
use crate::options::LoadOptions;
use crate::results::{ENVELOPE_BYTES, Json};
use crate::types::HandleTable;

/// Bytes reserved for a result's JSON around its objects.
const RESULT_BYTES: usize = 2 * ENVELOPE_BYTES;

/// What a model's file says about it.
pub(crate) struct About {
    arch: String,
    classes: Vec<String>,
    /// The input size to run it at.
    imgsz: u32,
    in_channels: usize,
}

impl About {
    /// For a detector with a further head.
    fn on_detector(det: &Detector, task: &str) -> Self {
        About {
            arch: format!("{}-{task}", det.arch()),
            classes: det.classes().to_vec(),
            imgsz: det.imgsz(),
            in_channels: det.in_channels(),
        }
    }
}

/// A model whose `.folo` file has a `folo.task` of its own.
pub(crate) trait TaskNet: Module + Sized {
    /// `folo.task`.
    const TASK: &'static str;
    /// Whether the network sees the central square of an image. The others see all of it, with padding.
    const CENTRAL_SQUARE: bool = false;
    /// What the network returns, what it finds in an image, and the settings for getting from one to the other.
    type Output;
    type Found;
    type Settings;

    fn read(file: &FoloFile) -> folo_vision::Result<Self>;
    fn about(&self) -> folo_vision::Result<About>;
    fn is_fused(&self) -> bool;
    fn fuse(&mut self) -> folo_vision::Result<()>;
    fn forward(&self, input: &Tensor) -> folo_vision::Result<Self::Output>;
    /// What was found in each image of the batch.
    fn finish(
        &self,
        out: Self::Output,
        letterbox: Letterbox,
        settings: &Self::Settings,
    ) -> folo_vision::Result<Vec<Vec<Self::Found>>>;
}

/// Starts a task result's JSON object with `{"image":{"height":..,"width":..}}` (matching `serde_json::json!`).
fn begin_json([width, height]: [u32; 2], extra_bytes: usize) -> FfiResult<Json> {
    let mut out = Json::with_capacity(RESULT_BYTES + extra_bytes);
    out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
    Ok(out)
}

macro_rules! task_net_io {
    (is_fused: |$s:ident| $fused:expr, forward: $fwd:ident) => {
        fn read(file: &folo_nn::io::FoloFile) -> folo_vision::Result<Self> {
            Self::from_file(file, folo_nn::io::Purpose::Inference).map_err(Into::into)
        }
        fn is_fused(&self) -> bool {
            let $s = self;
            $fused
        }
        fn fuse(&mut self) -> folo_vision::Result<()> {
            Self::fuse(self).map_err(Into::into)
        }
        fn forward(&self, input: &folo_core::Tensor) -> folo_vision::Result<Self::Output> {
            Self::$fwd(self, input).map_err(Into::into)
        }
    };
}
use task_net_io;

/// A loaded model. Calls on one handle take turns.
pub(crate) struct TaskHandle<M> {
    model: Mutex<M>,
    about: About,
    device: Device,
    dtype: DType,
    /// Input size without an `imgsz` option.
    imgsz: u32,
    precision_fallback: Option<String>,
}

/// Where the pixels of a call come from.
pub(crate) enum Source<'a> {
    Pixels(Frame<'a>),
    File(&'a Path),
}

/// Options that every task takes.
#[derive(Clone, Copy)]
pub(crate) struct CallOptions {
    pub(crate) imgsz: Option<u32>,
    /// Trim the padding of the input. Always off for models that see the central square.
    pub(crate) rect: bool,
    pub(crate) detailed_timing: bool,
}

/// What one call found, and how.
pub(crate) struct Found<T> {
    pub(crate) size: [u32; 2],
    pub(crate) objects: Vec<T>,
    pub(crate) timing: Timing,
    pub(crate) input: InputSize,
}

/// Loads a fused model onto the device that `opts` ask for, and registers it.
pub(crate) fn load<M: TaskNet, C>(
    table: &HandleTable<TaskHandle<M>, C>,
    path: &Path,
    opts: &LoadOptions,
) -> FfiResult<*mut C> {
    table.insert(open(path, opts)?)
}

fn open<M: TaskNet>(path: &Path, opts: &LoadOptions) -> FfiResult<TaskHandle<M>> {
    check_non_empty_path(path, "model_path")?;
    let target = resolve_target(opts.device_spec(), opts.requested_precision()?, opts.tensor_cores)?;
    if target.int8 {
        let message = format!("precision `int8` is for detection, not for {} models", M::TASK);
        return Err(FfiError::new(crate::error::FoloStatus::NotSupported, message));
    }
    fit_cpu_cache();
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
    let about = model.about().map_err(FfiError::from_vision)?;
    if !model.is_fused() {
        model.fuse().map_err(FfiError::from_vision)?;
    }
    let (device, dtype) = (target.device, target.precision.dtype());
    model.to_device(device).map_err(FfiError::from_nn)?;
    model.to_dtype(dtype).map_err(FfiError::from_nn)?;
    let imgsz = opts.imgsz.unwrap_or(about.imgsz);
    validate_imgsz(imgsz, "imgsz")?;
    let precision_fallback = target.precision_fallback;
    Ok(TaskHandle { model: Mutex::new(model), about, device, dtype, imgsz, precision_fallback })
}

/// The network input of one frame, read from where its pixels are.
fn network_input(
    view: ImageView<'_>,
    size: InputSize,
    device: Device,
    dtype: DType,
) -> folo_vision::Result<(Tensor, Letterbox)> {
    let lb = size.letterbox(view.width(), view.height());
    let [w, h] = lb.out.map(|v| v as usize);
    // The cache that takes this buffer back when the tensor is dropped. A new buffer per call would fill it up.
    let mut planes = take_buffer(3 * w * h);
    view.letterbox_planar(&lb, &mut planes);
    let input = Tensor::from_vec(planes, [1, 3, h, w])?;
    Ok((input.to_device(device)?.to_dtype(dtype)?, lb))
}

/// Whether all of `values` are finite numbers. A chunk is read to its end, which is faster than looking for the first.
fn all_finite(values: &[f32]) -> bool {
    values.par_chunks(1 << 14).all(|chunk| chunk.iter().fold(true, |ok, v| ok & v.is_finite()))
}

/// A class name for C. A file may hold any string, but a NUL would end this one early.
fn c_name(name: &str) -> FfiResult<CString> {
    make_cstring(name.replace('\0', "\u{fffd}"))
}

impl<M: TaskNet> TaskHandle<M> {
    /// Predicts one image, then gives `stage` what was found, still holding the model.
    pub(crate) fn predict<T>(
        &self,
        source: Source<'_>,
        opts: CallOptions,
        settings: &M::Settings,
        stage: impl FnOnce(&M, Found<M::Found>) -> FfiResult<T>,
    ) -> FfiResult<T> {
        let start = Instant::now();
        let decoded: Image;
        let frame = match source {
            Source::Pixels(frame) => frame,
            Source::File(path) => {
                check_non_empty_path(path, "image_path")?;
                decoded = folo_data::read_image(path).map_err(FfiError::from_data)?;
                (&decoded).into()
            }
        };
        let view = if M::CENTRAL_SQUARE { frame.central_square() } else { frame }.view()?;
        let decode_ms = start.elapsed().as_secs_f64() * 1e3;

        // Waiting for another call's turn is not part of the timing, as for detectors.
        let model = lock_unpoisoned(&self.model);
        let input = InputSize { imgsz: opts.imgsz.unwrap_or(self.imgsz), rect: opts.rect };
        let (device, dtype) = (self.device, self.dtype);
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
            let (x, letterbox) = network_input(view, input, device, dtype)?;
            let pre = lap(true)?;
            let out = model.forward(&x)?;
            let inference = lap(true)?;
            let objects = model.finish(out, letterbox, settings)?.pop().expect("one image");
            let timing = Timing::new(decode_ms + pre, inference, lap(false)?);
            Ok(Found { size: frame.size(), objects, timing, input })
        };
        let found = run().map_err(FfiError::from_vision)?;
        stage(&model, found)
    }

    /// The error of a network whose outputs, its `values`, are no answer.
    fn not_finite(&self, values: &str) -> FfiError {
        FfiError::internal(format!(
            "the {values} of the model are not finite numbers: its weights are damaged, or too large for {}",
            self.dtype
        ))
    }

    /// Model metadata, with the fields of `extra` added.
    fn info_json(&self, extra: impl FnOnce(&M) -> Value) -> FfiResult<String> {
        let About { arch, classes, imgsz, in_channels } = &self.about;
        let (tensor_cores, tensor_cores_status) = tensor_core_info(self.device);
        let mut info = json!({
            "arch": arch, "family": format!("folo-{}", M::TASK), "task": M::TASK,
            "device": self.device.to_string(), "adapter": adapter_name(self.device),
            "tensor_cores": tensor_cores, "precision": self.dtype.to_string(),
            "precision_fallback": self.precision_fallback, "imgsz": self.imgsz, "model_imgsz": imgsz,
            "in_channels": in_channels, "num_classes": classes.len(), "classes": classes,
        });
        if let Some(status) = tensor_cores_status {
            info["tensor_cores_status"] = json!(status);
        }
        if let (Value::Object(info), Value::Object(extra)) = (&mut info, extra(&lock_unpoisoned(&self.model)))
        {
            info.extend(extra);
        }
        to_json(&info)
    }

    /// Appends the fields that close every result: `timing`, `device`, `precision` and the settings in use.
    fn close(&self, mut out: Json, timing: &Timing, effective: &impl Serialize) -> FfiResult<CString> {
        out.field(",\"timing\":", &timing.to_api())?;
        out.field(",\"device\":", &self.device.to_string())?;
        out.field(",\"precision\":", &self.dtype.to_string())?;
        out.field(",\"effective\":", effective)?;
        out.text("}");
        out.finish()
    }
}

/// The settings that detectors with a further head report as `effective`.
#[derive(Serialize)]
struct BoxSettings {
    imgsz: u32,
    rect: bool,
    conf: f32,
    iou: f32,
    max_det: usize,
    nms_kind: &'static str,
    multi_label: bool,
    conf_inclusive: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask_threshold: Option<f32>,
}

impl BoxSettings {
    fn new(InputSize { imgsz, rect }: InputSize, nms: &NmsConfig, mask_threshold: Option<f32>) -> Self {
        BoxSettings {
            imgsz,
            rect,
            conf: nms.conf,
            iou: nms.iou,
            max_det: nms.max_det,
            nms_kind: if nms.nms_kind == NmsKind::Diou { "diou" } else { "standard" },
            multi_label: nms.multi_label,
            conf_inclusive: nms.conf_inclusive,
            mask_threshold,
        }
    }
}

/// `folo.task` of a `.folo` file. Only the file's header is read, and nothing is mapped, as in [`open`].
pub(crate) fn inspect_task(path: &Path) -> FfiResult<*mut c_char> {
    check_non_empty_path(path, "model_path")?;
    let header = Container::read_header(path).map_err(FfiError::from_nn)?;
    let meta = FileMetadata::from_map(&header.metadata.unwrap_or_default()).map_err(FfiError::from_nn)?;
    alloc_owned_cstring(meta.task().as_str().to_owned())
}

#[cfg(test)]
mod tests {
    use folo_core::cpu::recycle_buffer;

    use super::*;

    #[test]
    fn a_call_reuses_the_input_buffer_of_the_one_before() {
        const SIDE: usize = 160;
        let mut old = take_buffer(3 * SIDE * SIDE);
        old.fill(f32::NAN);
        let address = old.as_ptr();
        recycle_buffer(old);

        // A wide image, so that part of the input is padding.
        let img = Image::new(200, 50, [255, 0, 51]);
        let view = Frame::from(&img).view().unwrap();
        let (input, _) = network_input(view, (SIDE as u32).into(), Device::Cpu, DType::F32).unwrap();
        let values = input.to_vec::<f32>().unwrap();
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)), "old contents are left");
        drop(input);
        let back = take_buffer(3 * SIDE * SIDE);
        assert_eq!(back.as_ptr(), address);
    }

    #[test]
    fn one_value_that_is_not_finite_is_found_anywhere() {
        let mut values = vec![f32::MAX; 40_000];
        assert!(all_finite(&values) && all_finite(&[]));
        for (at, value) in [(0, f32::NAN), (20_001, f32::INFINITY), (39_999, f32::NEG_INFINITY)] {
            let old = std::mem::replace(&mut values[at], value);
            assert!(!all_finite(&values), "{value} at {at}");
            values[at] = old;
        }
    }

    #[test]
    fn a_name_with_a_nul_stays_whole() {
        assert_eq!(c_name("a\0b é").unwrap().to_str().unwrap(), "a\u{fffd}b é");
    }
}
