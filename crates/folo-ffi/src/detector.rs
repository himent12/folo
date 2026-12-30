//! Detector handle registry, `.folo` loading, single/batch prediction, and hardware preset profiling.

use std::io::{Cursor, Read};
use std::panic::RefUnwindSafe;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use folo_api::InferenceProfileReport;
use folo_core::Device;
use folo_data::{DataError, Image};
use folo_vision::model::HeadMode;
use folo_vision::model::quant::Calibration;
use folo_vision::preset::{CheckpointProfile, ResolvedInference, profile_predictor, resolve_all_presets};
use folo_vision::{Detector, PredictConfig, Prediction, Predictor};
use rayon::prelude::*;

use crate::device::{adapter_name, resolve_target, tensor_core_info};
use crate::error::{FfiError, FfiResult, check_non_empty_path, lock_unpoisoned, read_model_file, to_json};
use crate::ingest::FramePool;
use crate::options::{LoadOptions, MAX_MATRIX_NMS_CANDIDATES, PredictOptions, ProfileOptions};
use crate::results::{Metadata, MetadataJson, batch_json, prediction_json};
use crate::types::{
    FoloBatchPrediction, FoloDetector, FoloPrediction, HandleTable, StagedPrediction, alloc_batch_prediction,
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
    /// Outside `inner`, so a second caller can copy its frames while the first one predicts.
    pub(crate) frames: FramePool,
}

pub(crate) static DETECTORS: HandleTable<DetectorHandle, FoloDetector> = HandleTable::new("detector");

fn precision_str(predictor: &Predictor) -> &'static str {
    if predictor.detector().int8().is_some() { "int8" } else { predictor.precision().as_str() }
}

/// Loads a `.folo` checkpoint (`folo-*` or `folo2-*`) according to `opts`.
pub(crate) fn load_detector(path: &Path, opts: &LoadOptions) -> FfiResult<DetectorHandle> {
    check_non_empty_path(path, "model_path")?;
    let req_precision = opts.requested_precision()?;
    let target = resolve_target(opts.device_spec(), req_precision, opts.tensor_cores)?;
    let file = read_model_file(path)?;

    let model = if target.int8 {
        let bad_w = |msg: String| FfiError::invalid_weights(format!("{}: {msg}", path.display()));
        let cal = Calibration::from_metadata(file.metadata())
            .map_err(|e| bad_w(format!("unreadable int8 calibration ({e})")))?
            .ok_or_else(|| {
                bad_w("no int8 calibration metadata (folo.quant); run `folo quantize` first".into())
            })?;
        let mut det = Detector::from_file_for_inference(&file, Device::Cpu, folo_core::DType::F32)
            .map_err(FfiError::from_nn)?;
        det.set_int8(Some(cal)).map_err(|e| bad_w(format!("cannot activate int8 calibration ({e})")))?;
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
        frames: FramePool::default(),
    })
}

/// Serializes loaded detector metadata to JSON.
pub(crate) fn detector_info_json(handle: &DetectorHandle) -> FfiResult<String> {
    let guard = lock_unpoisoned(&handle.inner);
    let det = guard.predictor.detector();
    let tier = guard.checkpoint_profile().tier_for(guard.default_head);
    let (tensor_cores, tensor_cores_status) = tensor_core_info(det.device());
    let mut info = serde_json::json!({
        "arch": det.arch(), "family": det.family().to_string(), "scale": det.scale().to_string(),
        "task": "detect", "device": det.device().to_string(), "adapter": adapter_name(det.device()),
        "tensor_cores": tensor_cores, "precision": precision_str(&guard.predictor),
        "precision_fallback": guard.precision_fallback, "imgsz": guard.default_imgsz,
        "model_imgsz": guard.model_imgsz, "in_channels": det.in_channels(),
        "num_classes": det.num_classes(), "classes": det.classes(),
        "head_mode": guard.default_head.as_str(), "has_o2o": det.has_o2o(),
        "has_iou_head": det.has_iou_head(), "coco_fit": det.coco_fit(),
        "checkpoint_profile": tier.as_str(), "is_int8": det.int8().is_some(),
    });
    if let Some(status) = tensor_cores_status {
        info["tensor_cores_status"] = serde_json::json!(status);
    }
    to_json(&info)
}

fn metadata_json(predictor: &Predictor, resolved: &ResolvedInference) -> FfiResult<MetadataJson> {
    MetadataJson::new(&Metadata {
        device: predictor.device().to_string(),
        precision: precision_str(predictor),
        effective: resolved.to_api(),
        iou_rank_blend: (resolved.iou_rank_blend > 0.0).then_some(resolved.iou_rank_blend),
    })
}

/// Keep the lock and head restoration guard alive until all results have been staged.
fn with_predictor<T>(
    handle: &DetectorHandle,
    opts: &PredictOptions,
    empty_batch: bool,
    run: impl FnOnce(&Predictor, &ResolvedInference) -> FfiResult<T>,
) -> FfiResult<T> {
    let mut guard = lock_unpoisoned(&handle.inner);
    let (resolved, per_class_conf) = opts.resolve(&guard.checkpoint_profile(), guard.default_imgsz)?;
    let resolved = resolved.with_model_tables(guard.predictor.detector()).map_err(FfiError::from_vision)?;
    let restore = HeadRestoreGuard { inner: &mut guard };
    let predictor = &mut restore.inner.predictor;
    // Empty batches still validate options, but must not reconfigure the predictor.
    if !empty_batch {
        predictor.apply_resolved(&resolved).map_err(FfiError::from_vision)?;
        predictor.set_per_class_conf(per_class_conf).map_err(FfiError::from_vision)?;
        predictor.set_conf_inclusive(opts.conf_inclusive);
        predictor.set_detailed_timing(opts.detailed_timing);
        predictor.set_max_nms(resolved.nms_kind.is_matrix().then_some(MAX_MATRIX_NMS_CANDIDATES));
    }
    run(predictor, &resolved)
}

fn add_decode_time(pred: &mut Prediction, decode_ms: f64) {
    if decode_ms > 0.0 {
        pred.timing = folo_vision::Timing::new(
            pred.timing.preprocess_ms + decode_ms,
            pred.timing.inference_ms,
            pred.timing.postprocess_ms,
        );
    }
}

/// Runs single-image prediction on an already-decoded RGB [`Image`], adding `extra_decode_ms` to preprocess timing.
pub(crate) fn predict_image_owned(
    handle: &DetectorHandle,
    img: &Image,
    opts: &PredictOptions,
    extra_decode_ms: f64,
) -> FfiResult<*mut FoloPrediction> {
    with_predictor(handle, opts, false, |predictor, resolved| {
        let mut pred = predictor.predict(img).map_err(FfiError::from_vision)?;
        add_decode_time(&mut pred, extra_decode_ms);
        let metadata = metadata_json(predictor, resolved)?;
        let json = prediction_json(&pred, predictor.classes(), &metadata)?;
        Ok(alloc_prediction(&pred, json))
    })
}

fn validate_predict_opts(handle: &DetectorHandle, opts: &PredictOptions) -> FfiResult<()> {
    let guard = lock_unpoisoned(&handle.inner);
    let (resolved, _) = opts.resolve(&guard.checkpoint_profile(), guard.default_imgsz)?;
    let _ = resolved.with_model_tables(guard.predictor.detector()).map_err(FfiError::from_vision)?;
    Ok(())
}

/// Decodes an image file on disk and predicts it.
pub(crate) fn predict_file(
    handle: &DetectorHandle,
    path: &Path,
    opts: &PredictOptions,
) -> FfiResult<*mut FoloPrediction> {
    check_non_empty_path(path, "image_path")?;
    validate_predict_opts(handle, opts)?;
    let t0 = Instant::now();
    let img = folo_data::read_image(path).map_err(FfiError::from_data)?;
    predict_image_owned(handle, &img, opts, t0.elapsed().as_secs_f64() * 1e3)
}

/// Runs batched prediction on a slice of owned RGB [`Image`]s.
pub(crate) fn predict_batch_owned(
    handle: &DetectorHandle,
    imgs: &[Image],
    opts: &PredictOptions,
    per_image_decode_ms: f64,
) -> FfiResult<*mut FoloBatchPrediction> {
    with_predictor(handle, opts, imgs.is_empty(), |predictor, resolved| {
        let mut preds = if imgs.is_empty() {
            Vec::new()
        } else {
            predictor.predict_batch(imgs).map_err(FfiError::from_vision)?
        };
        for pred in &mut preds {
            add_decode_time(pred, per_image_decode_ms);
        }
        let metadata = metadata_json(predictor, resolved)?;
        let (json, items) = batch_json(&preds, predictor.classes(), &metadata)?;
        let staged = preds.iter().zip(items).map(|(pred, json)| StagedPrediction::new(pred, json)).collect();
        Ok(alloc_batch_prediction(staged, json))
    })
}

/// What one call may hold while it decodes files in groups, beyond the RGB batch the predictor needs anyway.
/// Concurrent calls each have their own limits, so their memory adds up.
struct DecodeLimits {
    /// Files read ahead.
    files: usize,
    /// Encoded bytes of the files read ahead.
    encoded: u64,
    /// Pixels decoding at once. A decoder's own buffers take at most 8 bytes per pixel (16-bit RGBA), so 268 MB.
    /// Each file decoding at the time may add [`MAX_HEADER`].
    pixels: u64,
}

const DECODE_LIMITS: DecodeLimits = DecodeLimits { files: 32, encoded: 32 << 20, pixels: 1 << 25 };
/// Largest file and longest side that decode beside others. Anything larger uses the serial reader.
const MAX_ENCODED: u64 = 8 << 20;
const MAX_SIDE: u32 = 4096;
/// Most bytes a PNG's metadata may expand to. A JPEG's header needs a copy of the file, so at most [`MAX_ENCODED`].
const MAX_HEADER: u64 = 8 << 20;
// Any one file fits the limits.
const _: () = assert!(MAX_ENCODED <= DECODE_LIMITS.encoded);
const _: () = assert!(MAX_SIDE as u64 * MAX_SIDE as u64 <= DECODE_LIMITS.pixels);

/// Files read ahead, with their encoded bytes.
type Group<'a> = Vec<(&'a Path, Vec<u8>)>;

fn decode_file_bytes(path: &Path, bytes: &[u8]) -> folo_data::Result<Image> {
    folo_data::decode(bytes).map_err(|err| match err {
        DataError::Image { message, .. } => DataError::Image { path: path.into(), message },
        other => other,
    })
}

// The pixel count of an image that can decode beside others. Probe the exact bytes we decode. Limit header
// allocations (including PNG metadata) and long, thin images as well as RGB output. Any probe failure just
// selects the ordinary serial decoder.
fn small_image(bytes: &[u8]) -> Option<u64> {
    let Ok(format @ (image::ImageFormat::Jpeg | image::ImageFormat::Png)) = image::guess_format(bytes) else {
        return None;
    };
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_HEADER);
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    reader.limits(limits);
    reader.into_dimensions().ok().map(|(w, h)| u64::from(w) * u64::from(h))
}

/// Decodes `group` onto the end of `images` and empties it, with at most `limit` pixels decoding at once.
fn decode_group(
    group: &mut Group<'_>,
    images: &mut Vec<Image>,
    limit: u64,
    decode: impl Fn(&Path, &[u8]) -> folo_data::Result<Image> + Sync + RefUnwindSafe,
) -> folo_data::Result<()> {
    let decode_beside = |(path, bytes): &(&Path, Vec<u8>)| {
        std::panic::catch_unwind(|| folo_data::par::serial(|| decode(path, bytes)))
    };
    // Results wait beside their files, so even a codec panic surfaces in input order and cannot mask an earlier
    // error. A file without one decodes when its turn comes.
    let mut results: Vec<Option<std::thread::Result<_>>> = Vec::new();
    let mut larger = Vec::new();
    if group.len() > 1 {
        // A file within an equal share of the limit decodes as soon as its size is known.
        let share = limit / group.len() as u64;
        let first: Vec<_> = group
            .par_iter()
            .map(|file| {
                let size = std::panic::catch_unwind(|| small_image(&file.1)).ok().flatten();
                (size, size.filter(|&n| n <= share).map(|_| decode_beside(file)))
            })
            .collect();
        for (i, (size, result)) in first.into_iter().enumerate() {
            larger.extend(size.filter(|_| result.is_none()).map(|size| (i, size)));
            results.push(result);
        }
    }
    results.resize_with(group.len(), || None);

    let mut done = 0;
    let mut finish = |end: usize, results: &mut [Option<std::thread::Result<_>>]| {
        for ((path, bytes), result) in group[done..end].iter().zip(&mut results[done..end]) {
            images.push(match result.take() {
                Some(result) => result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?,
                None => decode(path, bytes)?,
            });
        }
        done = end;
        Ok(())
    };
    // The larger files follow, as many at once as fit the limit. Everything before them finishes first, so an
    // early failure does not wait for, or allocate, the rest of the group.
    let mut larger = &larger[..];
    while let Some(&(start, _)) = larger.first() {
        finish(start, &mut results)?;
        let mut pixels = 0;
        let fits = |(_, size): &&(usize, u64)| {
            pixels += size;
            pixels <= limit
        };
        let (now, later) = larger.split_at(larger.iter().take_while(fits).count().max(1));
        // One alone decodes when its turn comes.
        if now.len() > 1 {
            let decoded: Vec<_> = now.par_iter().map(|&(i, _)| decode_beside(&group[i])).collect();
            now.iter().zip(decoded).for_each(|(&(i, _), result)| results[i] = Some(result));
        }
        larger = later;
    }
    finish(group.len(), &mut results)?;
    group.clear();
    Ok(())
}

// The size of a regular file that may be read ahead. Do not stat ahead of a guard.
fn candidate_len(path: &Path) -> Option<u64> {
    if folo_data::guard::installed() {
        return None;
    }
    // Windows device and UNC namespaces can address named pipes. Even metadata may open a handle.
    #[cfg(windows)]
    if let Some(std::path::Component::Prefix(prefix)) = path.components().next()
        && !matches!(prefix.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
    {
        return None;
    }
    let meta = path.symlink_metadata().ok()?;
    #[cfg(windows)]
    if is_reparse_point(&meta) {
        return None;
    }
    (meta.is_file() && (1..=MAX_ENCODED).contains(&meta.len())).then_some(meta.len())
}

// Read in caller order. Do not open a special file until earlier decodes have succeeded. `len` from
// `candidate_len` is only a hint, so bound the read even if the file grows.
fn read_candidate(path: &Path, len: u64) -> std::io::Result<Option<Vec<u8>>> {
    match read_regular(path, len) {
        // A nonblocking read can report WouldBlock. Retry in order.
        Err(err) if cfg!(unix) && err.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
        result => result,
    }
}

// Even an O_NONBLOCK read-only open can take a waiting FIFO writer. Pin the directory entry
// without opening it for I/O, then open only the pinned regular file, never the path a second time.
#[cfg(target_os = "linux")]
fn open_regular(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawFd,
    };

    let pin =
        std::fs::File::options().read(true).custom_flags(libc::O_PATH | libc::O_NOFOLLOW).open(path).ok()?;
    let pinned = pin.metadata().ok()?;
    if !pinned.is_file() || folo_data::guard::installed() {
        return None;
    }
    // The caller may have a private descriptor table. If thread-self is unavailable, retry in order.
    let fd = format!("/proc/thread-self/fd/{}", pin.as_raw_fd());
    let file = std::fs::File::options().read(true).custom_flags(libc::O_NONBLOCK).open(fd).ok()?;
    let same =
        file.metadata().is_ok_and(|m| m.is_file() && m.dev() == pinned.dev() && m.ino() == pinned.ino());
    same.then_some(file)
}

#[cfg(windows)]
fn is_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(windows)]
fn open_regular(path: &Path) -> Option<std::fs::File> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_TYPE_DISK, GetFileType,
    };

    // Do not follow a replacement link. Verify the handle before attempting a synchronous read.
    let file =
        std::fs::File::options().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(path).ok()?;
    // SAFETY: file owns this live handle throughout GetFileType.
    let kind = unsafe { GetFileType(file.as_raw_handle()) };
    let ordinary =
        kind == FILE_TYPE_DISK && file.metadata().is_ok_and(|m| m.is_file() && !is_reparse_point(&m));
    ordinary.then_some(file)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn open_regular(_path: &Path) -> Option<std::fs::File> {
    None
}

fn read_regular(path: &Path, len: u64) -> std::io::Result<Option<Vec<u8>>> {
    if folo_data::guard::installed() {
        return Ok(None);
    }
    // Special open flags can fail even when ordinary reads work. Only the ordered reader
    // should diagnose a failed open.
    let Some(mut file) = open_regular(path) else { return Ok(None) };
    // The caller bounded len. Read into a fixed slice with one extra byte to detect growth
    // without reallocating. Retry changed files in order after draining earlier decodes.
    let len = len as usize;
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(len + 1).is_err() {
        return Ok(None);
    }
    bytes.resize(len + 1, 0);
    let mut filled = 0;
    while filled < bytes.len() {
        match file.read(&mut bytes[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    bytes.truncate(filled);
    Ok((filled == len).then_some(bytes))
}

fn decode_files(paths: &[&Path]) -> folo_data::Result<Vec<Image>> {
    if !cfg!(any(target_os = "linux", windows))
        || paths.len() < 2
        || folo_data::guard::installed()
        || rayon::current_num_threads() == 1
    {
        return paths.iter().copied().map(folo_data::read_image).collect();
    }
    read_groups(paths, &DECODE_LIMITS, |group, images| {
        decode_group(group, images, DECODE_LIMITS.pixels, decode_file_bytes)
    })
}

/// Reads `paths` in order into groups within `limits`. `decode` empties each group onto the end of the images.
fn read_groups<'a>(
    paths: &[&'a Path],
    limits: &DecodeLimits,
    mut decode: impl FnMut(&mut Group<'a>, &mut Vec<Image>) -> folo_data::Result<()>,
) -> folo_data::Result<Vec<Image>> {
    let mut images = Vec::new();
    let mut group = Vec::with_capacity(limits.files.min(paths.len()));
    for &path in paths {
        let len = candidate_len(path);
        let held: u64 = group.iter().map(|(_, bytes): &(_, Vec<u8>)| bytes.len() as u64).sum();
        if len.is_some_and(|len| held + len > limits.encoded) {
            decode(&mut group, &mut images)?;
        }
        match len.map_or(Ok(None), |len| read_candidate(path, len)) {
            Ok(Some(bytes)) => group.push((path, bytes)),
            other => {
                decode(&mut group, &mut images)?;
                other.map_err(|source| DataError::Io { path: path.into(), source })?;
                images.push(folo_data::read_image(path)?);
            }
        }
        if group.len() == limits.files {
            decode(&mut group, &mut images)?;
        }
    }
    decode(&mut group, &mut images)?;
    Ok(images)
}

/// Decodes a batch of image paths and runs batched prediction.
pub(crate) fn predict_batch_files(
    handle: &DetectorHandle,
    paths: &[&Path],
    opts: &PredictOptions,
) -> FfiResult<*mut FoloBatchPrediction> {
    for p in paths {
        check_non_empty_path(p, "image_paths entry")?;
    }
    validate_predict_opts(handle, opts)?;
    let t0 = Instant::now();
    let imgs = decode_files(paths).map_err(FfiError::from_data)?;
    let per_image_decode_ms =
        if imgs.is_empty() { 0.0 } else { (t0.elapsed().as_secs_f64() * 1e3) / imgs.len() as f64 };
    predict_batch_owned(handle, &imgs, opts, per_image_decode_ms)
}

/// Validates [`ProfileOptions`] against `handle`'s checkpoint profile up front (before disk I/O).
pub(crate) fn validate_profile_options(handle: &DetectorHandle, opts: &ProfileOptions) -> FfiResult<()> {
    let guard = lock_unpoisoned(&handle.inner);
    let cfg = opts.to_profile_config(guard.default_imgsz, guard.model_imgsz)?;
    let [fast, balanced, accurate] =
        resolve_all_presets(&guard.checkpoint_profile(), cfg.task, &cfg.overrides)
            .map_err(FfiError::from_vision)?;
    let detector = guard.predictor.detector();
    for resolved in [fast, balanced, accurate] {
        let _ = resolved.with_model_tables(detector).map_err(FfiError::from_vision)?;
    }
    Ok(())
}

/// Runs hardware latency-budget preset profiling on the detector's live device and weights.
pub(crate) fn profile_detector_handle(
    handle: &DetectorHandle,
    probe: Option<&Image>,
    opts: &ProfileOptions,
) -> FfiResult<String> {
    let mut guard = lock_unpoisoned(&handle.inner);
    guard.restore_default_head();
    let cfg = opts.to_profile_config(guard.default_imgsz, guard.model_imgsz)?;
    let slice = probe.map(std::slice::from_ref);
    let report: InferenceProfileReport =
        profile_predictor(&mut guard.predictor, slice, &cfg).map_err(FfiError::from_vision)?;
    to_json(&report)
}

#[cfg(test)]
fn decode_on_two_workers(paths: &[&Path]) -> folo_data::Result<Vec<Image>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| decode_files(paths))
}

#[test]
fn decode_limits_select_serial_fallback_without_rejecting_images() {
    let dir = folo_test_support::TestDir::new("ffi-batch-limits");
    let small = dir.join("small.png");
    let wide = dir.join("wide.png");
    let padded = dir.join("padded.png");
    let png = folo_data::ImageFormat::Png;
    let tiny = Image::new(4, 4, [1; 3]);
    let long = Image::new(MAX_SIDE + 1, 2, [2; 3]);
    folo_data::write_image(&tiny, &small, png).unwrap();
    folo_data::write_image(&long, &wide, png).unwrap();
    std::fs::copy(&small, &padded).unwrap();
    std::fs::OpenOptions::new().write(true).open(&padded).unwrap().set_len(MAX_ENCODED + 1).unwrap();
    assert_eq!(candidate_len(dir.path()), None);
    assert_eq!(candidate_len(&padded), None);
    // A failed speculative open (here, a file gone after metadata) must defer to the reader.
    assert!(read_regular(&dir.join("gone"), 1).unwrap().is_none());
    #[cfg(target_os = "linux")]
    if open_regular(&small).is_some() {
        let bytes = std::fs::read(&small).unwrap();
        assert_eq!(candidate_len(&small), Some(bytes.len() as u64));
        assert_eq!(read_candidate(&small, bytes.len() as u64).unwrap(), Some(bytes));
    }
    // Force a capacity error without actually exhausting memory.
    assert!(read_regular(&small, isize::MAX as u64).unwrap().is_none());
    // Stale lengths simulate growth and truncation between metadata and read without a race.
    let len = small.metadata().unwrap().len();
    assert!(read_regular(&small, len - 1).unwrap().is_none());
    assert!(read_regular(&small, len + 1).unwrap().is_none());
    assert_eq!(small_image(&std::fs::read(&small).unwrap()), Some(16));
    assert_eq!(small_image(&std::fs::read(&wide).unwrap()), None);
    let decoded = decode_on_two_workers(&[&small, &wide, &small, &small, &padded]).unwrap();
    assert_eq!(decoded, [tiny.clone(), long, tiny.clone(), tiny.clone(), tiny]);
}

/// Writes a noisy `side` x `side` PNG, cut short if `broken`: its header still reads, but it does not decode.
#[cfg(test)]
fn write_png(path: &Path, side: u32, broken: bool) -> Image {
    let mut img = Image::new(side, side, [0; 3]);
    for (i, v) in img.data.iter_mut().enumerate() {
        *v = (i * i * 31 + i * 7 + side as usize) as u8;
    }
    let mut png = folo_data::encode(&img, folo_data::ImageFormat::Png).unwrap();
    if broken {
        png.truncate(png.len() / 2);
        assert_eq!(small_image(&png), Some(u64::from(side) * u64::from(side)));
    }
    std::fs::write(path, png).unwrap();
    img
}

/// Decodes `paths` as one group with `limit` pixels at once. Also returns the names of the files it decoded, sorted.
#[cfg(test)]
fn decode_one_group(paths: &[&Path], limit: u64) -> (folo_data::Result<Vec<Image>>, Vec<String>) {
    let mut group = paths.iter().map(|&p| (p, std::fs::read(p).unwrap())).collect();
    let (mut images, seen) = (Vec::new(), Mutex::new(Vec::new()));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let result = pool.install(|| {
        decode_group(&mut group, &mut images, limit, |path, bytes| {
            seen.lock().unwrap().push(path.file_name().unwrap().to_str().unwrap().to_owned());
            decode_file_bytes(path, bytes)
        })
    });
    let mut seen = seen.into_inner().unwrap();
    seen.sort();
    (result.map(|()| images), seen)
}

#[test]
fn an_early_failure_stops_before_the_next_larger_files_decode() {
    let dir = folo_test_support::TestDir::new("ffi-batch-early-error");
    let [junk, cut, a, b, c, d] = ["junk", "cut", "a", "b", "c", "d"].map(|name| dir.join(name));
    std::fs::write(&junk, b"?").unwrap();
    write_png(&cut, 4, true);
    let [a_img, b_img, c_img, d_img] = [&a, &b, &c, &d].map(|path| write_png(path, 8, false));
    // Two of the 8x8 images decode at once, and none of them fits an equal share.
    let limit = 128;

    let (images, seen) = decode_one_group(&[&a, &b, &c, &d], limit);
    assert_eq!(images.unwrap(), [a_img, b_img, c_img, d_img]);
    assert_eq!(seen, ["a", "b", "c", "d"]);
    // One file fails without a size to read, the other while the small files decode.
    for (bad, name) in [(&junk, "junk"), (&cut, "cut")] {
        let want = folo_data::read_image(bad).unwrap_err().to_string();
        let (err, seen) = decode_one_group(&[bad, &a, &b, &c, &d], limit);
        assert_eq!((err.unwrap_err().to_string(), seen), (want.clone(), vec![name.to_owned()]));
        // Between two windows, only the one before it has run.
        let (err, seen) = decode_one_group(&[&a, &b, bad, &c, &d], limit);
        assert_eq!((err.unwrap_err().to_string(), seen), (want, vec!["a".into(), "b".into(), name.into()]));
    }
}

#[test]
fn a_larger_file_reports_its_error_before_a_later_small_one() {
    let dir = folo_test_support::TestDir::new("ffi-batch-error-order");
    let [good, large, small] = ["good", "large", "small"].map(|name| dir.join(name));
    write_png(&good, 8, false);
    write_png(&large, 8, true);
    write_png(&small, 4, true);
    let want = folo_data::read_image(&large).unwrap_err().to_string();
    // The small file fails first, while the larger ones wait: two that decode together, or one alone.
    for (paths, limit) in [(&[&*good, &large, &small][..], 128), (&[&*large, &small], 64)] {
        let (err, seen) = decode_one_group(paths, limit);
        assert_eq!(err.unwrap_err().to_string(), want);
        assert_eq!(seen.len(), paths.len(), "both failing files must have decoded: {seen:?}");
    }
}

#[test]
fn groups_stay_within_their_limits_and_keep_input_order() {
    let dir = folo_test_support::TestDir::new("ffi-batch-groups");
    let files: Vec<_> = (0..7).map(|i| dir.join(format!("{i}.png"))).collect();
    let img = write_png(&files[0], 6, false);
    for path in &files[1..] {
        std::fs::copy(&files[0], path).unwrap();
    }
    let len = files[0].metadata().unwrap().len();
    // Too large to read ahead, but still a valid image.
    let padded = dir.join("padded.png");
    std::fs::copy(&files[0], &padded).unwrap();
    std::fs::OpenOptions::new().write(true).open(&padded).unwrap().set_len(MAX_ENCODED + 1).unwrap();
    // Platforms and paths without read-ahead never form a group.
    if candidate_len(&files[0]).is_none() || open_regular(&files[0]).is_none() {
        return;
    }

    let mut paths: Vec<_> = files.iter().map(|path| path.as_path()).collect();
    paths.insert(3, &padded);
    let groups = |files, encoded| {
        let mut sizes = Vec::new();
        let limits = DecodeLimits { files, encoded, pixels: 1 << 20 };
        let images = read_groups(&paths, &limits, |group, images| {
            let held: u64 = group.iter().map(|(_, bytes)| bytes.len() as u64).sum();
            assert!(group.len() <= files && held <= encoded, "{} files, {held} bytes", group.len());
            sizes.extend((!group.is_empty()).then_some(group.len()));
            decode_group(group, images, limits.pixels, decode_file_bytes)
        });
        assert_eq!(images.unwrap(), vec![img.clone(); paths.len()]);
        sizes
    };
    // Three files, the padded one, then four. A file that would exceed the bytes starts the next group, and what was
    // held before the padded one no longer counts after it.
    assert_eq!(groups(9, 2 * len), [2, 1, 2, 2]);
    assert_eq!(groups(9, 3 * len - 1), [2, 1, 2, 2]);
    assert_eq!(groups(9, 3 * len), [3, 3, 1]);
    assert_eq!(groups(2, 9 * len), [2, 1, 2, 2]);
    assert_eq!(groups(9, 9 * len), [3, 4]);
}

#[test]
fn mixed_sizes_across_groups_keep_input_order_and_the_first_error() {
    let dir = folo_test_support::TestDir::new("ffi-batch-mixed");
    let limits = DecodeLimits { files: 8, encoded: 1 << 20, pixels: 3000 };
    let decode = |paths: &[&Path]| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        pool.install(|| {
            read_groups(paths, &limits, |group, images| {
                decode_group(group, images, limits.pixels, decode_file_bytes)
            })
        })
    };
    // Four in a row need two windows: three fit the pixel limit, and the fourth is alone.
    let sides = [5, 6, 30, 30, 30, 30, 7, 8, 9, 10, 30, 11];
    let files: Vec<_> = sides.iter().enumerate().map(|(i, _)| dir.join(format!("{i}.png"))).collect();
    let images: Vec<_> = files.iter().zip(sides).map(|(path, side)| write_png(path, side, false)).collect();
    let paths: Vec<_> = files.iter().map(|path| path.as_path()).collect();
    assert_eq!(decode(&paths).unwrap(), images);

    // The first failing path wins, whether reading or decoding it fails and whichever group it is in.
    let (bad, gone) = (dir.join("bad.png"), dir.join("gone.png"));
    write_png(&bad, 30, true);
    for (first, second) in [(&bad, &gone), (&gone, &bad)] {
        for at in [0, 3, 7, limits.files] {
            let mut paths = paths.clone();
            paths.insert(at, first);
            paths.insert(at + 2, second);
            let err = decode(&paths).unwrap_err();
            assert_eq!(err.to_string(), folo_data::read_image(first).unwrap_err().to_string());
        }
    }
}

#[test]
fn batch_matches_serial_exif_rotation_and_bmp_fallback() {
    let dir = folo_test_support::TestDir::new("ffi-batch-formats");
    let (jpeg, bmp) = (dir.join("rotated.jpg"), dir.join("image.bmp"));
    let mut img = Image::new(320, 160, [20, 40, 60]);
    img.fill_rect(0, 0, 120, 90, [240, 50, 100]);
    let mut bytes = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(90)).unwrap();
    // APP1 with a little-endian TIFF directory containing only orientation 6 (90 degrees clockwise).
    let exif = b"\xff\xe1\0\x22Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    bytes.splice(2..2, exif.iter().copied());
    std::fs::write(&jpeg, bytes).unwrap();
    image::save_buffer(&bmp, &img.data, img.width, img.height, image::ColorType::Rgb8).unwrap();
    let rotated = folo_data::read_image(&jpeg).unwrap();
    assert_eq!((rotated.width, rotated.height), (160, 320));
    let decoded = decode_on_two_workers(&[&jpeg, &bmp, &jpeg]).unwrap();
    assert_eq!(decoded, [rotated.clone(), img, rotated]);
}

#[cfg(all(test, target_os = "linux"))]
fn check_waiting_writer(fifo: &Path, bad: &Path) {
    use std::io::Write;

    let good = fifo.with_file_name("good.png");
    let first = Image::new(3, 4, [10; 3]);
    let last = Image::new(4, 3, [20; 3]);
    folo_data::write_image(&first, &good, folo_data::ImageFormat::Png).unwrap();
    let payload = folo_data::encode(&last, folo_data::ImageFormat::Png).unwrap();
    let pipe = fifo.to_owned();
    let (tx, rx) = std::sync::mpsc::channel();
    let writer = std::thread::spawn(move || {
        let status = std::fs::canonicalize("/proc/thread-self/status").unwrap();
        tx.send(status).unwrap();
        let mut file = std::fs::File::options().write(true).open(pipe).unwrap();
        file.write_all(&payload).unwrap();
    });
    // Wait for the writer to sleep inside open, not just for its thread to start. The parent
    // bounds the whole subprocess, including this rendezvous and the final blocking read.
    let status = rx.recv().unwrap();
    while !std::fs::read_to_string(&status).unwrap().contains("State:\tS") {
        std::thread::yield_now();
    }
    // Simulate stale metadata on both paths. An early reader would release the only writer and
    // leave the serial open waiting forever, or deliver EPIPE instead of the complete PNG.
    assert!(read_regular(fifo, 1).unwrap().is_none());
    let err = decode_on_two_workers(&[bad, bad, fifo]).unwrap_err();
    assert_eq!(err.to_string(), folo_data::read_image(bad).unwrap_err().to_string());
    assert!(read_regular(fifo, 1).unwrap().is_none());
    let images = decode_on_two_workers(&[&good, &good, fifo]).unwrap();
    writer.join().unwrap();
    assert_eq!(images, [first.clone(), first, last]);
}

#[cfg(windows)]
#[test]
fn speculative_reads_reject_windows_devices_and_replacement_links() {
    use std::path::{Component, Prefix};

    assert!(read_regular(Path::new("NUL"), 1).unwrap().is_none());
    let dir = folo_test_support::TestDir::new("ffi-reparse");
    let target = dir.join("target");
    let link = dir.join("link");
    std::fs::write(&target, b"data").unwrap();
    // FOLO_TEST_TMP can be a network share. Only local disk paths qualify for read-ahead.
    if let Some(Component::Prefix(prefix)) = target.components().next()
        && !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
    {
        assert_eq!(candidate_len(&target), None);
        return;
    }
    assert_eq!(candidate_len(&target), Some(4));
    assert_eq!(read_candidate(&target, 4).unwrap().unwrap(), b"data");
    // File symlinks need Developer Mode or a privilege unavailable on some Windows runners.
    if std::os::windows::fs::symlink_file(&target, &link).is_ok() {
        assert!(read_regular(&link, 4).unwrap().is_none());
    }
}

#[test]
#[cfg(unix)]
fn swapped_fifo_cannot_block_an_earlier_error() {
    use folo_test_support::{ChildGuard, TestDir};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    const CHILD: &str = "FOLO_FFI_FIFO_DIR";
    if let Some(root) = std::env::var_os(CHILD) {
        let bad = Path::new(&root).join("bad");
        let fifo = Path::new(&root).join("changed");
        // Simulate the swap deterministically by passing the old file's length to the open step.
        assert!(read_regular(&fifo, 1).unwrap().is_none());
        let err = decode_on_two_workers(&[&bad, &bad, &fifo]).unwrap_err();
        assert_eq!(err.to_string(), folo_data::read_image(&bad).unwrap_err().to_string());
        #[cfg(target_os = "linux")]
        if Path::new("/proc/thread-self/status").is_file() {
            check_waiting_writer(&fifo, &bad);
        }
        std::fs::write(Path::new(&root).join("passed"), []).unwrap();
        return;
    }

    let dir = TestDir::new("ffi-fifo");
    std::fs::write(dir.join("bad"), b"bad image").unwrap();
    let fifo = dir.join("changed");
    let make = Command::new("mkfifo").arg(&fifo).spawn().unwrap();
    assert!(ChildGuard::new(make).wait().unwrap().success());
    // Leave the FIFO without a writer. On regression the parent kills and reaps the blocked child
    // before removing its test directory.
    let mut child = ChildGuard::new(
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "detector::swapped_fifo_cannot_block_an_earlier_error"])
            .env(CHILD, dir.path())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(std::io::copy(&mut stdout, &mut std::io::sink()));
    });
    rx.recv_timeout(Duration::from_secs(15)).expect("FIFO blocked the speculative read").unwrap();
    assert!(child.wait().unwrap().success());
    assert!(dir.join("passed").is_file(), "child did not run the expected test");
}

#[test]
fn guarded_batch_stops_at_the_first_denial() {
    use folo_test_support::{ChildGuard, TestDir};
    use std::sync::Arc;

    // A guard cannot be uninstalled. Keep the other tests on the unguarded path.
    const CHILD: &str = "FOLO_FFI_GUARD_TEST";
    let Some(root) = std::env::var_os(CHILD) else {
        let dir = TestDir::new("ffi-guard");
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "detector::guarded_batch_stops_at_the_first_denial"])
            .env(CHILD, dir.path())
            .spawn()
            .unwrap();
        assert!(ChildGuard::new(child).wait().unwrap().success());
        assert!(dir.join("passed").is_file(), "child did not run the expected test");
        return;
    };
    let dir = Path::new(&root);
    let paths = ["ok", "denied", "later"].map(|name| dir.join(name));
    for p in &paths {
        folo_data::write_image(&Image::new(4, 4, [3; 3]), p, folo_data::ImageFormat::Png).unwrap();
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let denied = paths[1].clone();
    assert!(folo_data::guard::install(move |p| {
        log.lock().unwrap().push(p.to_owned());
        p != denied
    }));
    let err = decode_on_two_workers(&paths.each_ref().map(|p| p.as_path())).unwrap_err();
    assert!(err.to_string().contains(folo_data::guard::DENIED));
    assert_eq!(*seen.lock().unwrap(), paths[..2]);
    std::fs::write(dir.join("passed"), []).unwrap();
}

#[test]
fn embedded_tables_predict_and_profile_agree_and_validate_conflicts_up_front() {
    use folo_api::EffectiveInference;
    use folo_nn::io::{Metadata, save_weights};
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
    use folo_vision::{LoadedEdgeTable, LoadedRankTable, RankTable};

    let dir = folo_test_support::TestDir::new("ffi-embedded-tables-parity");
    let emb_path = dir.join("embedded.folo");
    let mut mc = FoloV2Config::new("n", 2).unwrap();
    mc.iou_head = true;
    let mut model = FoloV2Model::new(mc).unwrap();
    model.set_imgsz(64);

    let table27 = LoadedRankTable::Iou(Box::new(RankTable {
        center: [0.0; 27],
        gain: [1.0; 27],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: [0.0; 27],
        shift: 0.0,
        input: [[0.0; 12]; 27],
    }));
    let edge = LoadedEdgeTable::builtin();
    let mut meta = model.metadata().unwrap();
    meta.extra.insert(Metadata::RANK_TABLE.into(), table27.to_json_string().unwrap());
    meta.extra.insert(Metadata::EDGE_TABLE.into(), edge.to_json_string().unwrap());
    save_weights(&emb_path, &meta, &model).unwrap();

    let load = LoadOptions::parse(Some(r#"{"device":"cpu"}"#)).unwrap();
    let handle = load_detector(&emb_path, &load).unwrap();
    let img = Image::new(64, 64, [120, 80, 40]);

    let pred_opts = PredictOptions::default();
    let pred_ptr = predict_image_owned(&handle, &img, &pred_opts, 0.0).unwrap();
    let pred_json: serde_json::Value = {
        // SAFETY: `pred_ptr` was allocated by `predict_image_owned` with a valid NUL-terminated JSON string.
        let parsed = unsafe {
            let pred_ref = &*pred_ptr;
            serde_json::from_str(std::ffi::CStr::from_ptr(pred_ref.json).to_str().unwrap()).unwrap()
        };
        // SAFETY: `pred_ptr` is owned uniquely here and freed exactly once.
        unsafe { crate::folo_prediction_free(pred_ptr) };
        parsed
    };
    let prof_opts = ProfileOptions::parse(Some(r#"{"warmup":0,"repeats":1}"#)).unwrap();
    let prof_json: InferenceProfileReport =
        serde_json::from_str(&profile_detector_handle(&handle, Some(&img), &prof_opts).unwrap()).unwrap();
    let pred_eff: EffectiveInference = serde_json::from_value(pred_json["effective"].clone()).unwrap();
    let prof_bal = &prof_json.presets[1].effective;
    assert_eq!(
        (
            pred_eff.score.as_str(),
            pred_eff.fusion.as_str(),
            pred_eff.iou,
            pred_eff.iou_alpha,
            pred_eff.refine_edges,
        ),
        (
            prof_bal.score.as_str(),
            prof_bal.fusion.as_str(),
            prof_bal.iou,
            prof_bal.iou_alpha,
            prof_bal.refine_edges,
        )
    );
    assert_eq!(
        (pred_eff.score.as_str(), pred_eff.fusion.as_str(), pred_eff.iou_alpha, pred_eff.refine_edges),
        ("dfl-rank", "sebf", 0.0, true)
    );

    // Explicit conflicting `iou_alpha > 0` fails up front during `validate_predict_opts`.
    let bad_opts = PredictOptions::parse(Some(r#"{"iou_alpha":0.5}"#)).unwrap();
    let err = validate_predict_opts(&handle, &bad_opts).unwrap_err();
    assert!(err.message.contains("iou_alpha == 0.0"), "{err:?}");
    // Valid profile options pass `validate_profile_options`, including embedded-table resolution.
    validate_profile_options(&handle, &prof_opts).unwrap();
}
