//! `.folo` header metadata reading ([`read_meta`]), [`FileMeta`], [`ModelRef`], FLOPs estimates, and ID helpers.

use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use folo_api::{Arch, Head, Model, ModelMetrics, ModelPrecision, ModelSource, TrainedWith};
use folo_nn::io::safetensors::Container;
use folo_nn::io::{Metadata, Namespace};
use serde::Deserialize;

use crate::engine::nn_error;
use crate::error::{Error, Result};
use crate::runs::DatasetRef;
use crate::util::{fnv1a, rfc3339};

/// Metadata extracted from a `.folo` file header.
#[derive(Clone, Debug)]
pub struct FileMeta {
    pub arch: Arch,
    pub arch_name: String,
    pub spec: u32,
    pub imgsz: u32,
    pub classes: Vec<String>,
    pub params: u64,
    pub bytes: u64,
    pub created: String,
    pub metrics: Option<ModelMetrics>,
    pub head: Head,
    pub trained_with: Option<TrainedWith>,
    pub precision: Option<ModelPrecision>,
    pub fused: Option<bool>,
}

pub(super) fn precision(dtype: Option<&str>) -> Option<ModelPrecision> {
    match dtype? {
        "F32" => Some(ModelPrecision::F32),
        "F16" => Some(ModelPrecision::F16),
        _ => None,
    }
}

pub(super) fn fused(fused: Option<&str>) -> Option<bool> {
    match fused {
        None | Some("false") => Some(false),
        Some("true") => Some(true),
        Some(_) => None,
    }
}

#[derive(Deserialize)]
struct TrainMeta {
    #[serde(default)]
    amp: bool,
    imgsz: u32,
    epochs: u32,
}

pub(super) fn trained_with(train: Option<&String>) -> Option<TrainedWith> {
    let t: TrainMeta = serde_json::from_str(train?).ok()?;
    Some(TrainedWith { amp: t.amp, imgsz: t.imgsz, epochs: t.epochs })
}

pub(crate) fn gflops_640(arch: Arch) -> f64 {
    match arch {
        Arch::N => 6.54,
        Arch::S => 21.59,
        Arch::M => 68.10,
        Arch::L => 87.15,
        Arch::X => 195.27,
    }
}

pub(crate) fn gflops_640_for(arch_name: &str, spec: u32, fallback: Arch) -> f64 {
    let legacy = spec == folo_nn::io::FOLO2_SPEC_LEGACY;
    match arch_name {
        "folo2-n" => {
            if legacy {
                6.57
            } else {
                5.43
            }
        }
        "folo2-s" => {
            if legacy {
                21.67
            } else {
                18.20
            }
        }
        "folo2-m" => {
            if legacy {
                56.52
            } else {
                48.46
            }
        }
        "folo2-l" => {
            if legacy {
                103.00
            } else {
                83.32
            }
        }
        "folo2-x" => {
            if legacy {
                180.32
            } else {
                135.57
            }
        }
        _ => gflops_640(fallback),
    }
}

/// GFLOPs per image at `imgsz` for a canonical architecture name (`folo-*` or `folo2-*`) and `spec`.
pub fn flops_g_for(arch_name: &str, spec: u32, fallback: Arch, imgsz: u32) -> f64 {
    let g = gflops_640_for(arch_name, spec, fallback) * (imgsz as f64 / 640.0).powi(2);
    (g * 100.0).round() / 100.0
}

fn is_buffer(name: &str) -> bool {
    name.ends_with("running_mean") || name.ends_with("running_var") || name.ends_with("num_batches_tracked")
}

pub(crate) fn read_meta(path: &Path) -> Result<FileMeta> {
    let header = Container::read_header(path).map_err(|e| match e {
        folo_nn::Error::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound => Error::new(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("{} no longer exists", path.display()),
        ),
        e => nn_error(e),
    })?;
    let mut map = header.metadata.unwrap_or_default();
    let precision = precision(map.get("folo.dtype").map(String::as_str));
    let fused = fused(map.get("folo.fused").map(String::as_str));
    if precision.is_none() {
        map.remove("folo.dtype");
    }
    if fused.is_none() {
        map.remove("folo.fused");
    }
    let m = &Metadata::from_map(&map).map_err(nn_error)?;
    let params = header
        .tensors
        .iter()
        .filter(|t| Namespace::of(&t.name) == Namespace::Model && !is_buffer(&t.name))
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum();
    let fs = std::fs::metadata(path).map_err(|e| Error::internal(format!("{}: {e}", path.display())))?;
    let mtime = fs
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64());
    let prefix = if m.config.is_v2() { "folo2" } else { "folo" };
    Ok(FileMeta {
        arch: Arch::parse(&format!("folo-{}", m.config.scale)).unwrap_or_default(),
        arch_name: format!("{prefix}-{}", m.config.scale),
        spec: m.config.spec,
        imgsz: m.imgsz,
        classes: m.classes.clone(),
        params,
        bytes: fs.len(),
        created: m.created.clone().unwrap_or_else(|| rfc3339(mtime)),
        metrics: m.metrics.map(|x| ModelMetrics {
            map50: x.map50 as f32,
            map50_95: x.map50_95 as f32,
            precision: x.precision as f32,
            recall: x.recall as f32,
            best_f1_conf: x.best_f1_conf.map(|c| c as f32),
        }),
        head: if m.config.has_o2o() { Head::O2o } else { Head::O2m },
        trained_with: trained_with(m.extra.get("folo.train")),
        precision,
        fused,
    })
}

/// A resolved model record along with its weights path and originating dataset.
#[derive(Clone, Debug)]
pub struct ModelRef {
    pub model: Model,
    pub arch_name: String,
    pub path: PathBuf,
    pub dataset: Option<DatasetRef>,
}

impl ModelRef {
    /// Builds a [`ModelRef`], populating `Model.path` with `/` separators.
    pub fn new(mut model: Model, path: PathBuf, dataset: Option<DatasetRef>) -> ModelRef {
        model.path = Some(folo_api::json::path(&path));
        let arch_name = model.arch.as_str().to_string();
        ModelRef { model, arch_name, path, dataset }
    }

    /// Sets the exact architecture name from the weights header (e.g. `"folo2-n"`).
    pub fn with_arch_name(mut self, arch_name: String) -> ModelRef {
        self.arch_name = arch_name;
        self
    }
}

/// Builds a [`Model`] API record from header metadata.
pub fn model_of(
    id: String,
    name: String,
    meta: &FileMeta,
    run_id: Option<String>,
    metrics: Option<ModelMetrics>,
) -> Model {
    Model {
        source: Some(if run_id.is_some() { ModelSource::Run } else { ModelSource::File }),
        about: None,
        path: None,
        id,
        name,
        arch: meta.arch,
        imgsz: meta.imgsz,
        classes: meta.classes.clone(),
        params: meta.params,
        flops_g: flops_g_for(&meta.arch_name, meta.spec, meta.arch, meta.imgsz),
        bytes: meta.bytes,
        created: meta.created.clone(),
        run_id,
        metrics,
        head: meta.head,
        trained_with: meta.trained_with,
        precision: meta.precision,
        fused: meta.fused,
    }
}

/// Stable 8-hex-digit id (`m_xxxxxxxx`) for a `.folo` file under `<data dir>/models`.
pub fn file_model_id(path: &Path) -> String {
    let h = fnv1a(path.to_string_lossy().as_bytes());
    format!("m_{:08x}", (h >> 32) as u32 ^ h as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY};

    #[test]
    fn flops_g_for_matches_640_specs_across_v1_legacy_v2_and_compact_v2() {
        for (name, arch, legacy_gf, compact_gf) in [
            ("folo2-n", Arch::N, 6.57, 5.43),
            ("folo2-s", Arch::S, 21.67, 18.20),
            ("folo2-m", Arch::M, 56.52, 48.46),
            ("folo2-l", Arch::L, 103.00, 83.32),
            ("folo2-x", Arch::X, 180.32, 135.57),
        ] {
            assert_eq!(flops_g_for(name, FOLO2_SPEC_LEGACY, arch, 640), legacy_gf);
            assert_eq!(flops_g_for(name, FOLO2_SPEC, arch, 640), compact_gf);
        }
        assert_eq!(flops_g_for("folo-n", 1, Arch::N, 640), 6.54);
    }
}
