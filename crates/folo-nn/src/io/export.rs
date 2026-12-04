//! Weights files and export: Conv+BN fusion in `F32`, then an optional `F16` cast (docs/FORMAT.md).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use folo_core::{DType, Tensor};

use super::checkpoint::FileContents;
use super::file::{FoloFile, LoadOptions, ModelFile, Purpose, Source};
use super::meta::{FileKind, FloatDType, Metadata};
use super::safetensors;
use super::task::FileMetadata;
use crate::module::Module;
use crate::{Error, Result, fuse_conv_bn};

/// Fold every BatchNorm of a named tensor set into its conv: each `<p>.bn.{weight, bias, running_mean,
/// running_var}` with `<p>.conv.weight` (and optional `<p>.conv.bias`) becomes `<p>.conv.weight` and
/// `<p>.conv.bias` (docs/MODEL.md §5). Order is preserved with the fused bias right after its weight.
pub fn fuse_bn_tensors(tensors: Vec<(String, Tensor)>, eps: f64) -> Result<Vec<(String, Tensor)>> {
    let index: HashMap<&str, usize> = tensors.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i)).collect();
    let get = |name: &str| index.get(name).map(|&i| &tensors[i].1);
    let (mut fused, mut consumed) = (HashMap::new(), HashSet::new());
    for (name, _) in &tensors {
        let Some(p) = (if name == "bn.weight" {
            Some("")
        } else {
            name.strip_suffix("bn.weight").filter(|p| p.ends_with('.'))
        }) else {
            continue;
        };
        let need = |s: &str| -> Result<&Tensor> {
            get(&format!("{p}{s}"))
                .ok_or_else(|| Error::Invalid(format!("fuse: `{name}` has a BatchNorm but no `{p}{s}`")))
        };
        let pair = fuse_conv_bn(
            need("conv.weight")?,
            get(&format!("{p}conv.bias")),
            need("bn.weight")?,
            need("bn.bias")?,
            need("bn.running_mean")?,
            need("bn.running_var")?,
            eps,
        )?;
        for s in ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var", "conv.bias"] {
            consumed.insert(format!("{p}{s}"));
        }
        fused.insert(format!("{p}conv.weight"), pair);
    }
    if let Some((name, _)) =
        tensors.iter().find(|(n, _)| (n.starts_with("bn.") || n.contains(".bn.")) && !consumed.contains(n))
    {
        return Err(Error::Invalid(format!("fuse: `{name}` has no matching `.bn.weight`")));
    }
    let mut out = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        if consumed.contains(&name) {
            continue;
        }
        match fused.remove(&name) {
            Some((w, b)) => {
                let bias = format!("{}bias", name.strip_suffix("weight").expect("conv.weight"));
                out.push((name, w));
                out.push((bias, b));
            }
            None => out.push((name, t)),
        }
    }
    Ok(out)
}

/// Write a weights file: `meta` (kind forced to `weights`, checkpoint keys dropped) and every tensor of `model`.
pub fn save_weights(path: impl AsRef<Path>, meta: &Metadata, model: &dyn Module) -> Result<()> {
    save_weights_any(path, &FileMetadata::Detect(meta.clone()), model)
}

/// Write a weights file for any task: `meta` (kind forced to `weights`, checkpoint keys dropped) and every
/// tensor of `model`.
pub fn save_weights_any(path: impl AsRef<Path>, meta: &FileMetadata, model: &dyn Module) -> Result<()> {
    let (m, tensors) = weights_contents_any(meta, model)?;
    safetensors::write_file(path.as_ref(), Some(&m), &tensors)
}

/// [`save_weights`] to a writer.
pub fn write_weights(w: &mut dyn Write, meta: &Metadata, model: &dyn Module) -> Result<()> {
    write_weights_any(w, &FileMetadata::Detect(meta.clone()), model)
}

/// [`save_weights_any`] to a writer.
pub fn write_weights_any(w: &mut dyn Write, meta: &FileMetadata, model: &dyn Module) -> Result<()> {
    let (m, tensors) = weights_contents_any(meta, model)?;
    safetensors::write(w, Some(&m), &tensors)
}

fn weights_contents_any(meta: &FileMetadata, model: &dyn Module) -> Result<FileContents> {
    meta.validate()?;
    let tensors: Vec<(String, Tensor)> =
        model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    let mut seen = None;
    for (n, t) in &tensors {
        super::file::validate_model_tensor_name(n)?;
        let d = match t.dtype() {
            DType::F32 => FloatDType::F32,
            DType::F16 => FloatDType::F16,
            _ => continue,
        };
        if seen.is_some_and(|s| s != d) {
            return Err(Error::Invalid(format!("mixed floating dtypes (at `{n}`): a .folo file has one")));
        }
        seen = Some(d);
    }
    let mut m = meta.for_weights();
    m.set_dtype(seen.unwrap_or(FloatDType::F32));
    Ok((m.to_map(), tensors))
}

/// Export a named tensor set: fuse Conv+BN in `F32` unless already fused, cast floats to `dtype`, and write.
pub fn export_tensors(
    path: impl AsRef<Path>,
    meta: &Metadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
) -> Result<()> {
    export_tensors_any(path, &FileMetadata::Detect(meta.clone()), tensors, dtype, true)
}

/// Export a named tensor set for any task: optionally fuse Conv+BN in `F32` (when `fuse` is `true` and the
/// file is not already fused), cast floats to `dtype`, and write a `weights` file.
///
/// When `fuse` is `false`, `folo.fused` is preserved from `meta` (so models without BatchNorm export
/// `F16`/`F32` weights without falsely stamping `folo.fused = "true"`).
pub fn export_tensors_any(
    path: impl AsRef<Path>,
    meta: &FileMetadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
    fuse: bool,
) -> Result<()> {
    let (m, tensors) = export_contents_any(meta, tensors, dtype, fuse)?;
    safetensors::write_file(path.as_ref(), Some(&m), &tensors)
}

/// [`export_tensors`] to a writer.
pub fn write_export(
    w: &mut dyn Write,
    meta: &Metadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
) -> Result<()> {
    write_export_any(w, &FileMetadata::Detect(meta.clone()), tensors, dtype, true)
}

/// [`export_tensors_any`] to a writer.
pub fn write_export_any(
    w: &mut dyn Write,
    meta: &FileMetadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
    fuse: bool,
) -> Result<()> {
    let (m, tensors) = export_contents_any(meta, tensors, dtype, fuse)?;
    safetensors::write(w, Some(&m), &tensors)
}

fn bn_eps_for(meta: &FileMetadata) -> Result<f64> {
    match meta {
        FileMetadata::Detect(m) => Ok(m.config.bn_eps),
        FileMetadata::Custom(c) => match c.config.get("bn_eps") {
            None => Ok(crate::BN_EPS),
            Some(v) => v
                .as_f64()
                .filter(|&eps| {
                    let eps32 = eps as f32;
                    eps > 0.0 && eps.is_finite() && eps32 > 0.0 && eps32.is_finite()
                })
                .ok_or_else(|| {
                    Error::Metadata(
                        "folo.config.bn_eps must be a positive finite f32-representable number".into(),
                    )
                }),
        },
    }
}

fn export_contents_any(
    meta: &FileMetadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
    fuse: bool,
) -> Result<FileContents> {
    meta.validate()?;
    let mut seen = std::collections::HashSet::with_capacity(tensors.len());
    for (n, _) in &tensors {
        super::file::validate_model_tensor_name(n)?;
        if !seen.insert(n.as_str()) {
            return Err(Error::Invalid(format!("duplicate model tensor name `{n}`")));
        }
    }
    let tensors = if fuse && !meta.fused() {
        let before_len = tensors.len();
        let fused = fuse_bn_tensors(tensors, bn_eps_for(meta)?)?;
        if matches!(meta, FileMetadata::Custom(_)) && fused.len() == before_len {
            return Err(Error::Invalid(
                "fuse = true on a custom-task model requires at least one `<prefix>.conv.weight` + \
                 `<prefix>.bn.{weight,bias,running_mean,running_var}` Conv+BN pair; pass fuse = false for \
                 models without BatchNorm"
                    .into(),
            ));
        }
        fused
    } else {
        tensors
    };
    let tensors = tensors
        .into_iter()
        .map(|(n, t)| {
            let t = if t.dtype().is_float() { t.to_dtype(DType::F32)?.to_dtype(dtype.core())? } else { t };
            Ok((n, t))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut m = meta.for_weights();
    m.set_kind(FileKind::Weights);
    if fuse {
        m.set_fused(true);
    }
    m.set_dtype(dtype);
    Ok((m.to_map(), tensors))
}

/// Export a module's current weights (see [`export_tensors`]).
pub fn export_module(
    path: impl AsRef<Path>,
    meta: &Metadata,
    model: &dyn Module,
    dtype: FloatDType,
) -> Result<()> {
    export_module_any(path, &FileMetadata::Detect(meta.clone()), model, dtype, true)
}

/// Export a module's current weights for any task (see [`export_tensors_any`]).
pub fn export_module_any(
    path: impl AsRef<Path>,
    meta: &FileMetadata,
    model: &dyn Module,
    dtype: FloatDType,
    fuse: bool,
) -> Result<()> {
    let tensors = model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    export_tensors_any(path, meta, tensors, dtype, fuse)
}

impl FoloFile {
    /// Tensors for inference/export: EMA set if present (prefix stripped), else model namespace, as `F32`, sorted.
    pub fn inference_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let source = if self.has_ema() { Source::Ema } else { Source::Model };
        self.source_names(source)
            .into_iter()
            .map(|(m, f)| {
                let t = self.tensor(f)?;
                Ok((m, if t.dtype() == DType::F16 { t.to_dtype(DType::F32)? } else { t }))
            })
            .collect()
    }

    /// Export inference weights (EMA if present, else model namespace): optionally fuse Conv+BN in `F32`,
    /// cast floating tensors to `dtype`, and write a `weights` file to `path`.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType, fuse: bool) -> Result<()> {
        export_tensors_any(path, self.file_metadata(), self.inference_tensors()?, dtype, fuse)
    }

    /// [`FoloFile::export`] to a writer.
    pub fn export_to(&self, w: &mut dyn Write, dtype: FloatDType, fuse: bool) -> Result<()> {
        write_export_any(w, self.file_metadata(), self.inference_tensors()?, dtype, fuse)
    }

    /// [`FoloFile::load`] with strict inference options.
    pub fn load_for_inference(&self, model: &dyn Module) -> Result<super::file::LoadReport> {
        self.load(model, &LoadOptions::strict(Purpose::Inference))
    }
}

impl ModelFile {
    /// Tensors for inference/export: EMA set if present (prefix stripped), else model namespace, as `F32`, sorted.
    pub fn inference_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        self.0.inference_tensors()
    }

    /// `folo export`: fuse Conv+BN in `F32`, optionally cast to `F16`, and write a fused `weights` file to `path`.
    pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> {
        self.0.export(path, dtype, true)
    }

    /// [`ModelFile::export`] to a writer.
    pub fn export_to(&self, w: &mut dyn Write, dtype: FloatDType) -> Result<()> {
        self.0.export_to(w, dtype, true)
    }

    /// [`ModelFile::load`] with strict inference options.
    pub fn load_for_inference(&self, model: &dyn Module) -> Result<super::file::LoadReport> {
        self.0.load_for_inference(model)
    }
}
