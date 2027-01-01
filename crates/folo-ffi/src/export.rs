//! Model export (`folo`, `folo-f16`, `weights`, `onnx`) preserving `folo.coco_fit` metadata.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use folo_nn::io::{FloatDType, Purpose};
use folo_vision::Detector;
use folo_vision::export::onnx::{self, DynamicAxes, OnnxOptions, OnnxValue, proto::Dim};
use folo_vision::model::v2::FoloV2Model;
use folo_vision::preset::{file_has_coco_fit, propagate_coco_fit};
use folo_vision::train::{Reads, check_weights};
use serde_json::json;

use crate::error::{
    FfiError, FfiResult, check_non_empty_path, ensure_ffi, read_model_file, to_json, validate_imgsz,
};
use crate::options::ExportOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExportFormat {
    Folo,
    FoloF16,
    Weights,
    Onnx,
}

impl ExportFormat {
    fn parse(s: &str) -> FfiResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "folo" | "folo-f32" | "fused" => Ok(Self::Folo),
            "folo-f16" | "folo_f16" | "f16" => Ok(Self::FoloF16),
            "weights" => Ok(Self::Weights),
            "onnx" => Ok(Self::Onnx),
            other => Err(FfiError::invalid_config(format!(
                "export format must be folo, folo-f16, weights, or onnx, got `{other}`"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Folo => "folo",
            Self::FoloF16 => "folo-f16",
            Self::Weights => "weights",
            Self::Onnx => "onnx",
        }
    }
}

fn ensure_parent(path: &Path) -> FfiResult<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            let (path, parent) = (path.display(), parent.display());
            FfiError::io(format!("cannot create {path}: its folder {parent} cannot be created: {e}"))
        })?;
    }
    Ok(())
}

/// RAII cleanup guard removing a temporary sibling file on error or panic unless disarmed.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn write_atomic_with<F>(dst: &Path, write_fn: F) -> FfiResult<()>
where
    F: FnOnce(&mut BufWriter<std::fs::File>) -> FfiResult<()>,
{
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    ensure_parent(dst)?;
    let dir = dst.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let dst_name = dst.file_name().map(|n| n.to_string_lossy().to_lowercase());
    let (tmp, file) = loop {
        let name = format!(
            "{}ffi-{}-{}.tmp",
            folo_nn::io::TEMP_PREFIX,
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        );
        if Some(name.to_lowercase()) == dst_name {
            continue;
        }
        let candidate = dir.join(&name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(FfiError::io(format!("cannot create {}: {e}", dst.display())));
            }
        }
    };

    // Guard is declared before `writer` so on unwind `writer` drops and closes the handle before `remove_file`.
    let mut guard = TempFileGuard { path: tmp, armed: true };
    {
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        write_fn(&mut writer)?;
        let inner = writer
            .into_inner()
            .map_err(|e| FfiError::io(format!("cannot write {}: {}", dst.display(), e.error())))?;
        inner.sync_all().map_err(|e| FfiError::io(format!("cannot write {}: {e}", dst.display())))?;
    }
    folo_nn::io::rename_over(&guard.path, dst)
        .map_err(|e| FfiError::io(format!("cannot publish {}: {e}", dst.display())))?;
    guard.armed = false;
    Ok(())
}

/// [`write_atomic_with`] for a `.folo` writer, which does not know the file. A failed write gets its name here.
fn write_folo_atomic<F>(dst: &Path, write_fn: F) -> FfiResult<()>
where
    F: FnOnce(&mut BufWriter<std::fs::File>) -> folo_nn::Result<()>,
{
    write_atomic_with(dst, |w| write_fn(w).map_err(|e| FfiError::from_nn(e.in_file(dst))))
}

/// Exports `model_path` to `output_path` in `format_str`, returning a JSON summary string.
pub(crate) fn export_model(
    model_path: &Path,
    format_str: &str,
    output_path: &Path,
    opts: &ExportOptions,
) -> FfiResult<String> {
    check_non_empty_path(model_path, "model_path")?;
    check_non_empty_path(output_path, "output_path")?;
    ensure_ffi! {
        !std::fs::metadata(output_path).is_ok_and(|m| m.is_dir()) => FfiError::invalid_config(format!("output_path {} is a directory, not a file", output_path.display()));
    }

    let format = ExportFormat::parse(format_str)?;
    let onnx = format == ExportFormat::Onnx;
    let axes = DynamicAxes::new(opts.dynamic || opts.dynamic_batch, opts.dynamic || opts.dynamic_hw);

    if !onnx {
        let onnx_only = [
            ("imgsz", opts.imgsz.is_some()),
            ("frame", opts.frame.is_some()),
            ("batch", opts.batch.is_some()),
            ("dynamic", opts.dynamic),
            ("dynamic_batch", opts.dynamic_batch),
            ("dynamic_hw", opts.dynamic_hw),
            ("half", opts.half),
            ("project_neck", opts.project_neck),
            ("decode", opts.decode),
            ("max_det", opts.max_det.is_some()),
            ("head", opts.head.is_some()),
        ];
        if let Some((flag, _)) = onnx_only.into_iter().find(|&(_, on)| on) {
            return Err(FfiError::invalid_config(format!(
                "option `{flag}` only applies to format `onnx`, not `{}`",
                format.as_str()
            )));
        }
    }

    ensure_ffi! {
        !(axes.batch && opts.batch.is_some()) => FfiError::invalid_config("options `batch` and `dynamic` / `dynamic_batch` are mutually exclusive");
        !(axes.hw && opts.frame.is_some()) => FfiError::invalid_config("options `frame` and `dynamic` / `dynamic_hw` are mutually exclusive");
        opts.frame.is_none_or(|f| f.iter().all(|side| (1..=8192).contains(side))) => FfiError::invalid_config("option `frame` must be [width, height] with each side in 1..=8192");
        opts.batch != Some(0) => FfiError::invalid_config("option `batch` must be at least 1");
        opts.max_det != Some(0) => FfiError::invalid_config("option `max_det` must be at least 1");
    }
    if let Some(sz) = opts.imgsz
        && onnx
    {
        validate_imgsz(sz, "ONNX export imgsz")?;
    }

    let file = read_model_file(model_path)?;
    check_weights(model_path, file.as_folo_file(), Reads::Averaged).map_err(FfiError::from_vision)?;
    let meta = file.metadata();
    let source = if file.has_ema() { "ema" } else { "model" };
    let coco_fit = file_has_coco_fit(&file);
    let t0 = Instant::now();
    let summary = |bytes: u64, fmt: &str, dtype_name: &str, fused: bool| {
        json!({
            "path": folo_api::json::path(output_path), "bytes": bytes, "format": fmt, "dtype": dtype_name,
            "fused": fused, "source": source, "arch": meta.arch, "classes": meta.classes,
            "coco_fit": coco_fit, "seconds": t0.elapsed().as_secs_f64(),
        })
    };

    if onnx {
        let imgsz = opts.imgsz.unwrap_or(meta.imgsz);
        validate_imgsz(imgsz, "ONNX export imgsz")?;
        let [width, height] = onnx::graph_size(imgsz, opts.frame);
        let mut marked = meta.for_weights();
        propagate_coco_fit(&file, &mut marked);
        let mut onnx_opts = OnnxOptions {
            height,
            width,
            batch: opts.batch.unwrap_or(1),
            dynamic: axes.batch && axes.hw,
            half: opts.half,
            decode: opts.decode,
            max_det: opts.max_det.unwrap_or(300),
            head: opts.head,
            metadata: marked.to_map(),
        };
        let exported = if opts.project_neck {
            onnx::export_projected_file(&file, &onnx_opts, axes).map_err(FfiError::from_vision)?
        } else if meta.config.is_v2() {
            let names: BTreeMap<_, _> =
                meta.classes.iter().enumerate().map(|(i, c)| (i.to_string(), c.as_str())).collect();
            if let Ok(json_names) = serde_json::to_string(&names) {
                onnx_opts.metadata.insert("names".into(), json_names);
            }
            let (mut model, _) =
                FoloV2Model::from_file(&file, Purpose::Inference).map_err(FfiError::from_nn)?;
            if let Some(h) = opts.head {
                model.set_head_mode(h).map_err(|e| FfiError::invalid_config(format!("ONNX export: {e}")))?;
            }
            model.fuse().map_err(FfiError::from_nn)?;
            onnx::export_v2_with_axes(&model, &onnx_opts, axes).map_err(FfiError::from_vision)?
        } else {
            onnx::export_file_with_axes(&file, &onnx_opts, axes).map_err(FfiError::from_vision)?
        };
        write_atomic_with(output_path, |w| {
            w.write_all(&exported.bytes)
                .map_err(|e| FfiError::io(format!("cannot write {}: {e}", output_path.display())))
        })?;
        let val_json = |v: &OnnxValue| {
            let shape: Vec<_> = v
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Value(n) => json!(n),
                    Dim::Param(p) => json!(p),
                })
                .collect();
            json!({ "name": v.name, "dtype": v.dtype, "shape": shape })
        };
        let mut out =
            summary(exported.bytes.len() as u64, "onnx", if opts.half { "f16" } else { "f32" }, true);
        let extra = json!({
            "opset": onnx::OPSET, "imgsz": imgsz,
            "height": (!axes.hw).then_some(height), "width": (!axes.hw).then_some(width),
            "batch": if axes.batch { json!("dynamic") } else { json!(onnx_opts.batch) },
            "dynamic": axes.is_any(), "dynamic_batch": axes.batch, "dynamic_hw": axes.hw,
            "decode": opts.decode, "project_neck": opts.project_neck,
            "head": exported.metadata.get("folo.onnx.head"),
            "inputs": exported.inputs.iter().map(val_json).collect::<Vec<_>>(),
            "outputs": exported.outputs.iter().map(val_json).collect::<Vec<_>>(),
        });
        out.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        return to_json(&out);
    }

    ensure_ffi!(
        !(format == ExportFormat::Weights && meta.fused),
        FfiError::invalid_config(format!(
            "{} is already fused (Conv+BN folded) and cannot be exported as unfused `weights`",
            model_path.display()
        )),
    );
    let dtype = if format == ExportFormat::FoloF16 { FloatDType::F16 } else { FloatDType::F32 };
    let fused = format != ExportFormat::Weights;
    let mut out_meta = meta.clone();
    propagate_coco_fit(&file, &mut out_meta);
    if dtype != FloatDType::F32 {
        out_meta.extra.remove(folo_vision::model::quant::META_KEY);
    }
    if fused && meta.config.is_v2() {
        let (mut model, _) = FoloV2Model::from_file(&file, Purpose::Inference).map_err(FfiError::from_nn)?;
        model.fuse().map_err(FfiError::from_nn)?;
        out_meta.fused = true;
        write_folo_atomic(output_path, |w| folo_nn::io::write_export(w, &out_meta, model.state(), dtype))?;
    } else if fused {
        let tensors = file.inference_tensors().map_err(FfiError::from_nn)?;
        write_folo_atomic(output_path, |w| folo_nn::io::write_export(w, &out_meta, tensors, dtype))?;
    } else {
        let (model, _) = Detector::from_file(&file, Purpose::Inference).map_err(FfiError::from_nn)?;
        write_folo_atomic(output_path, |w| folo_nn::io::write_weights(w, &out_meta, &model))?;
    }
    let bytes = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    to_json(&summary(bytes, format.as_str(), &dtype.as_str().to_ascii_lowercase(), fused))
}
