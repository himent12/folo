//! Model export (`folo`, `folo-f16`, `weights`, `onnx`) preserving `folo.coco_fit` metadata.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_vision::Detector;
use folo_vision::export::onnx::{self, DynamicAxes, OnnxOptions, OnnxValue, proto::Dim};
use folo_vision::model::v2::FoloV2Model;
use folo_vision::preset::{file_has_coco_fit, propagate_coco_fit};
use serde_json::json;

use crate::error::{FfiError, FfiResult};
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
        std::fs::create_dir_all(parent)
            .map_err(|e| FfiError::io(format!("cannot create directory {}: {e}", parent.display())))?;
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
                return Err(FfiError::io(format!("cannot create temp file {}: {e}", candidate.display())));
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
            .map_err(|e| FfiError::io(format!("cannot flush {}: {}", guard.path.display(), e.error())))?;
        inner.sync_all().map_err(|e| FfiError::io(format!("cannot sync {}: {e}", guard.path.display())))?;
    }
    folo_nn::io::rename_over(&guard.path, dst)
        .map_err(|e| FfiError::io(format!("cannot publish {}: {e}", dst.display())))?;
    guard.armed = false;
    Ok(())
}

fn check_onnx_imgsz(imgsz: u32) -> FfiResult<()> {
    if imgsz == 0 || !imgsz.is_multiple_of(32) || imgsz > 8192 {
        return Err(FfiError::invalid_config(format!(
            "ONNX export imgsz must be a multiple of 32 in 32..=8192, got {imgsz}"
        )));
    }
    Ok(())
}

/// Exports `model_path` to `output_path` in `format_str`, returning a JSON summary string.
pub(crate) fn export_model(
    model_path: &Path,
    format_str: &str,
    output_path: &Path,
    opts: &ExportOptions,
) -> FfiResult<String> {
    if model_path.as_os_str().is_empty() {
        return Err(FfiError::invalid_config("model_path must not be empty"));
    }
    if output_path.as_os_str().is_empty() {
        return Err(FfiError::invalid_config("output_path must not be empty"));
    }
    if std::fs::metadata(output_path).is_ok_and(|m| m.is_dir()) {
        return Err(FfiError::invalid_config(format!(
            "output_path {} is a directory, not a file",
            output_path.display()
        )));
    }

    let format = ExportFormat::parse(format_str)?;
    let onnx = format == ExportFormat::Onnx;
    let axes = DynamicAxes::new(opts.dynamic || opts.dynamic_batch, opts.dynamic || opts.dynamic_hw);

    if !onnx {
        let onnx_only = [
            ("imgsz", opts.imgsz.is_some()),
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

    if axes.batch && opts.batch.is_some() {
        return Err(FfiError::invalid_config(
            "options `batch` and `dynamic` / `dynamic_batch` are mutually exclusive",
        ));
    }
    if opts.batch == Some(0) {
        return Err(FfiError::invalid_config("option `batch` must be at least 1"));
    }
    if opts.max_det == Some(0) {
        return Err(FfiError::invalid_config("option `max_det` must be at least 1"));
    }
    if let Some(sz) = opts.imgsz
        && onnx
    {
        check_onnx_imgsz(sz)?;
    }

    let raw_bytes = std::fs::read(model_path)
        .map_err(|e| FfiError::io(format!("cannot read {}: {e}", model_path.display())))?;
    let file = ModelFile::from_bytes(raw_bytes).map_err(FfiError::from_nn)?;
    let meta = file.metadata();
    let source = if file.has_ema() { "ema" } else { "model" };
    let coco_fit = file_has_coco_fit(&file);
    let t0 = Instant::now();

    if onnx {
        let imgsz = opts.imgsz.unwrap_or(meta.imgsz);
        check_onnx_imgsz(imgsz)?;
        let mut onnx_opts = OnnxOptions {
            height: imgsz,
            width: imgsz,
            batch: opts.batch.unwrap_or(1),
            dynamic: axes.batch && axes.hw,
            half: opts.half,
            decode: opts.decode,
            max_det: opts.max_det.unwrap_or(300),
            head: opts.head,
            metadata: meta.for_weights().to_map(),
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
        let dtype_name = if opts.half { "f16" } else { "f32" };
        let summary = json!({
            "path": folo_api::json::path(output_path),
            "bytes": exported.bytes.len(),
            "format": "onnx",
            "dtype": dtype_name,
            "fused": true,
            "source": source,
            "arch": meta.arch,
            "classes": meta.classes,
            "coco_fit": coco_fit,
            "opset": onnx::OPSET,
            "imgsz": imgsz,
            "batch": if axes.batch { json!("dynamic") } else { json!(onnx_opts.batch) },
            "dynamic": axes.is_any(),
            "dynamic_batch": axes.batch,
            "dynamic_hw": axes.hw,
            "decode": opts.decode,
            "project_neck": opts.project_neck,
            "head": exported.metadata.get("folo.onnx.head"),
            "inputs": exported.inputs.iter().map(val_json).collect::<Vec<_>>(),
            "outputs": exported.outputs.iter().map(val_json).collect::<Vec<_>>(),
            "seconds": t0.elapsed().as_secs_f64(),
        });
        return serde_json::to_string(&summary)
            .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")));
    }

    if format == ExportFormat::Weights && meta.fused {
        return Err(FfiError::invalid_config(format!(
            "{} is already fused (Conv+BN folded) and cannot be exported as unfused `weights`",
            model_path.display()
        )));
    }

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
        let state = model.state();
        write_atomic_with(output_path, |w| {
            folo_nn::io::write_export(w, &out_meta, state, dtype).map_err(FfiError::from_nn)
        })?;
    } else if fused {
        let tensors = file.inference_tensors().map_err(FfiError::from_nn)?;
        write_atomic_with(output_path, |w| {
            folo_nn::io::write_export(w, &out_meta, tensors, dtype).map_err(FfiError::from_nn)
        })?;
    } else {
        let (model, _) = Detector::from_file(&file, Purpose::Inference).map_err(FfiError::from_nn)?;
        write_atomic_with(output_path, |w| {
            folo_nn::io::write_weights(w, &out_meta, &model).map_err(FfiError::from_nn)
        })?;
    }

    let bytes = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    let summary = json!({
        "path": folo_api::json::path(output_path),
        "bytes": bytes,
        "format": format.as_str(),
        "dtype": dtype.as_str().to_ascii_lowercase(),
        "fused": fused,
        "source": source,
        "arch": meta.arch,
        "classes": meta.classes,
        "coco_fit": coco_fit,
        "seconds": t0.elapsed().as_secs_f64(),
    });
    serde_json::to_string(&summary).map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))
}
