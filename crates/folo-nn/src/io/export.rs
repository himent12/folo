//! Weights files and export: Conv+BN fusion in `F32`, then an optional `F16` cast (docs/FORMAT.md).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use folo_core::{DType, Tensor};
use rayon::prelude::*;

use super::checkpoint::FileContents;
use super::ensure_err;
use super::file::{FoloFile, LoadOptions, ModelFile, Purpose, Source};
use super::meta::{FloatDType, Metadata};
use super::safetensors;
use super::task::FileMetadata;
use crate::module::Module;
use crate::optim::{PAR_THRESHOLD, cpu_fast};
use crate::{Error, Result, fuse_conv_bn};

/// One convolution's `(weight, bias)` and its BatchNorm's `[weight, bias, running_mean, running_var]`.
type ConvBn<'a> = (&'a Tensor, Option<&'a Tensor>, [&'a Tensor; 4]);

/// [`fuse_conv_bn`] of every pair, in order, or the first error in that order.
fn fuse_all(pairs: &[ConvBn], eps: f64) -> Result<Vec<(Tensor, Tensor)>> {
    let fuse = |&(w, b, [gamma, beta, mean, var]): &ConvBn| fuse_conv_bn(w, b, gamma, beta, mean, var, eps);
    // Other tensors are cast or copied by loops that use the pool themselves, with the tensor locked.
    let plain = |&(w, b, bn): &ConvBn| cpu_fast(&[w]) && b.is_none_or(|b| cpu_fast(&[b])) && cpu_fast(&bn);
    if pairs.iter().map(|(w, ..)| w.numel()).sum::<usize>() < PAR_THRESHOLD || !pairs.iter().all(plain) {
        return pairs.iter().map(fuse).collect();
    }
    let fused: Vec<_> = folo_core::cpu::in_pool(|| pairs.par_iter().map(fuse).collect());
    fused.into_iter().collect()
}

/// Fold every BatchNorm of a named tensor set into its conv: each `<p>.bn.{weight, bias, running_mean,
/// running_var}` with `<p>.conv.weight` (and optional `<p>.conv.bias`) becomes `<p>.conv.weight` and
/// `<p>.conv.bias` (docs/MODEL.md §5). Order is preserved with the fused bias right after its weight.
pub fn fuse_bn_tensors(tensors: Vec<(String, Tensor)>, eps: f64) -> Result<Vec<(String, Tensor)>> {
    let index: HashMap<&str, usize> = tensors.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i)).collect();
    let get = |name: &str| index.get(name).map(|&i| &tensors[i].1);
    let (mut names, mut pairs, mut consumed) = (Vec::new(), Vec::new(), HashSet::new());
    let mut missing = None;
    for (name, _) in &tensors {
        let Some(p) = name.strip_suffix("bn.weight").filter(|p| p.is_empty() || p.ends_with('.')) else {
            continue;
        };
        let need = |s: &str| -> Result<&Tensor> {
            get(&format!("{p}{s}"))
                .ok_or_else(|| Error::Invalid(format!("fuse: `{name}` has a BatchNorm but no `{p}{s}`")))
        };
        let pair = || -> Result<ConvBn> {
            let conv = need("conv.weight")?;
            let bn =
                [need("bn.weight")?, need("bn.bias")?, need("bn.running_mean")?, need("bn.running_var")?];
            Ok((conv, get(&format!("{p}conv.bias")), bn))
        };
        match pair() {
            Ok(pair) => pairs.push(pair),
            Err(e) => {
                missing = Some(e);
                break;
            }
        }
        names.push(format!("{p}conv.weight"));
        for s in ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var", "conv.bias"] {
            consumed.insert(format!("{p}{s}"));
        }
    }
    let fused = fuse_all(&pairs, eps)?;
    // An error of an earlier pair comes first.
    if let Some(e) = missing {
        return Err(e);
    }
    let mut fused: HashMap<String, _> = names.into_iter().zip(fused).collect();
    if let Some((name, _)) =
        tensors.iter().find(|(n, _)| (n.starts_with("bn.") || n.contains(".bn.")) && !consumed.contains(n))
    {
        return Err(Error::Invalid(format!("fuse: `{name}` has no matching `.bn.weight`")));
    }
    let mut out = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        if !consumed.contains(&name) {
            match fused.remove(&name) {
                Some((w, b)) => {
                    let bias = format!("{}bias", name.strip_suffix("weight").expect("conv.weight"));
                    out.extend([(name, w), (bias, b)]);
                }
                None => out.push((name, t)),
            }
        }
    }
    Ok(out)
}

/// Forwards detection-task metadata export entry points to their task-generic `*_any` counterparts.
macro_rules! detect_meta_fwd {
    ($($(#[$m:meta])* pub fn $name:ident($a:ident: $at:ty, meta: &Metadata $(, $p:ident: $pt:ty)*) -> Result<()> => $any:ident($($extra:expr),*);)*) => {
        $($(#[$m])* pub fn $name($a: $at, meta: &Metadata $(, $p: $pt)*) -> Result<()> { $any($a, &FileMetadata::Detect(meta.clone()) $(, $p)* $(, $extra)*) })*
    };
}

/// Generates concise export wrappers and methods while preserving doc comments.
macro_rules! export_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* } )*) => {
        $( $(#[$m])* $vis fn $name ($($args)*) -> $ret { $($body)* } )*
    };
}

detect_meta_fwd! {
    /// Write a weights file: `meta` (kind forced to `weights`, checkpoint keys dropped) and every tensor of `model`.
    pub fn save_weights(path: impl AsRef<Path>, meta: &Metadata, model: &dyn Module) -> Result<()> => save_weights_any();
    /// [`save_weights`] to a writer.
    pub fn write_weights(w: &mut dyn Write, meta: &Metadata, model: &dyn Module) -> Result<()> => write_weights_any();
    /// Export a named tensor set: fuse Conv+BN in `F32` unless already fused, cast floats to `dtype`, and write.
    pub fn export_tensors(path: impl AsRef<Path>, meta: &Metadata, tensors: Vec<(String, Tensor)>, dtype: FloatDType) -> Result<()> => export_tensors_any(true);
    /// [`export_tensors`] to a writer.
    pub fn write_export(w: &mut dyn Write, meta: &Metadata, tensors: Vec<(String, Tensor)>, dtype: FloatDType) -> Result<()> => write_export_any(true);
    /// Export a module's current weights (see [`export_tensors`]).
    pub fn export_module(path: impl AsRef<Path>, meta: &Metadata, model: &dyn Module, dtype: FloatDType) -> Result<()> => export_module_any(true);
}

export_fns! {
    /// Write a weights file for any task: `meta` (kind forced to `weights`, checkpoint keys dropped) and every
    /// tensor of `model`.
    pub fn save_weights_any(path: impl AsRef<Path>, meta: &FileMetadata, model: &dyn Module) -> Result<()> { let (m, tensors) = weights_contents_any(meta, model)?; safetensors::write_file(path.as_ref(), Some(&m), &tensors) }
    /// [`save_weights_any`] to a writer.
    pub fn write_weights_any(w: &mut dyn Write, meta: &FileMetadata, model: &dyn Module) -> Result<()> { let (m, tensors) = weights_contents_any(meta, model)?; safetensors::write(w, Some(&m), &tensors) }
    /// Export a named tensor set for any task: optionally fuse Conv+BN in `F32` (when `fuse` is `true` and the
    /// file is not already fused), cast floats to `dtype`, and write a `weights` file.
    ///
    /// When `fuse` is `false`, `folo.fused` is preserved from `meta` (so models without BatchNorm export
    /// `F16`/`F32` weights without falsely stamping `folo.fused = "true"`).
    pub fn export_tensors_any(path: impl AsRef<Path>, meta: &FileMetadata, tensors: Vec<(String, Tensor)>, dtype: FloatDType, fuse: bool) -> Result<()> { let (m, tensors) = export_contents_any(meta, tensors, dtype, fuse)?; safetensors::write_file(path.as_ref(), Some(&m), &tensors) }
    /// [`export_tensors_any`] to a writer.
    pub fn write_export_any(w: &mut dyn Write, meta: &FileMetadata, tensors: Vec<(String, Tensor)>, dtype: FloatDType, fuse: bool) -> Result<()> { let (m, tensors) = export_contents_any(meta, tensors, dtype, fuse)?; safetensors::write(w, Some(&m), &tensors) }
    /// Export a module's current weights for any task (see [`export_tensors_any`]).
    pub fn export_module_any(path: impl AsRef<Path>, meta: &FileMetadata, model: &dyn Module, dtype: FloatDType, fuse: bool) -> Result<()> { export_tensors_any(path, meta, model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect(), dtype, fuse) }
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
        ensure_err!(
            seen.is_none_or(|s| s == d),
            Invalid,
            "mixed floating dtypes (at `{n}`): a .folo file has one"
        );
        seen = Some(d);
    }
    let mut m = meta.for_weights();
    m.set_dtype(seen.unwrap_or(FloatDType::F32));
    Ok((m.to_map(), tensors))
}

fn bn_eps_for(meta: &FileMetadata) -> Result<f64> {
    match meta {
        FileMetadata::Detect(m) => Ok(m.config.bn_eps),
        FileMetadata::Custom(c) => match c.config.get("bn_eps") {
            None => Ok(crate::BN_EPS),
            Some(v) => v
                .as_f64()
                .filter(|&e| e > 0.0 && e.is_finite() && (e as f32) > 0.0 && (e as f32).is_finite())
                .ok_or_else(|| {
                    Error::Metadata(
                        "folo.config.bn_eps must be a positive finite f32-representable number".into(),
                    )
                }),
        },
    }
}

pub(super) fn export_contents_any(
    meta: &FileMetadata,
    tensors: Vec<(String, Tensor)>,
    dtype: FloatDType,
    fuse: bool,
) -> Result<FileContents> {
    meta.validate()?;
    let mut seen = HashSet::with_capacity(tensors.len());
    for (n, _) in &tensors {
        super::file::validate_model_tensor_name(n)?;
        ensure_err!(seen.insert(n.as_str()), Invalid, "duplicate model tensor name `{n}`");
    }
    let tensors = if fuse && !meta.fused() {
        let before_len = tensors.len();
        let fused = fuse_bn_tensors(tensors, bn_eps_for(meta)?)?;
        ensure_err!(
            !(matches!(meta, FileMetadata::Custom(_)) && fused.len() == before_len),
            Invalid,
            "fuse = true on a custom-task model requires at least one `<prefix>.conv.weight` + \
             `<prefix>.bn.{{weight,bias,running_mean,running_var}}` Conv+BN pair; pass fuse = false for \
             models without BatchNorm"
        );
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
    if fuse {
        m.set_fused(true);
    }
    m.set_dtype(dtype);
    Ok((m.to_map(), tensors))
}

impl FoloFile {
    export_fns! {
        /// Tensors for inference/export: EMA set if present (prefix stripped), else model namespace, as `F32`, sorted.
        pub fn inference_tensors(&self) -> Result<Vec<(String, Tensor)>> { let src = if self.has_ema() { Source::Ema } else { Source::Model }; self.source_names(src).into_iter().map(|(m, f)| { let t = self.tensor(f)?; Ok((m, if t.dtype() == DType::F16 { t.to_dtype(DType::F32)? } else { t })) }).collect() }
        /// Export inference weights (EMA if present, else model namespace): optionally fuse Conv+BN in `F32`,
        /// cast floating tensors to `dtype`, and write a `weights` file to `path`.
        pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType, fuse: bool) -> Result<()> { export_tensors_any(path, self.file_metadata(), self.inference_tensors()?, dtype, fuse) }
        /// [`FoloFile::export`] to a writer.
        pub fn export_to(&self, w: &mut dyn Write, dtype: FloatDType, fuse: bool) -> Result<()> { write_export_any(w, self.file_metadata(), self.inference_tensors()?, dtype, fuse) }
        /// [`FoloFile::load`] with strict inference options.
        pub fn load_for_inference(&self, model: &dyn Module) -> Result<super::file::LoadReport> { self.load(model, &LoadOptions::strict(Purpose::Inference)) }
    }
}

impl ModelFile {
    export_fns! {
        /// Tensors for inference/export: EMA set if present (prefix stripped), else model namespace, as `F32`, sorted.
        pub fn inference_tensors(&self) -> Result<Vec<(String, Tensor)>> { self.0.inference_tensors() }
        /// `folo export`: fuse Conv+BN in `F32`, optionally cast to `F16`, and write a fused `weights` file to `path`.
        pub fn export(&self, path: impl AsRef<Path>, dtype: FloatDType) -> Result<()> { self.0.export(path, dtype, true) }
        /// [`ModelFile::export`] to a writer.
        pub fn export_to(&self, w: &mut dyn Write, dtype: FloatDType) -> Result<()> { self.0.export_to(w, dtype, true) }
        /// [`ModelFile::load`] with strict inference options.
        pub fn load_for_inference(&self, model: &dyn Module) -> Result<super::file::LoadReport> { self.0.load_for_inference(model) }
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;

    use super::*;
    use crate::test_device::in_threads;

    #[test]
    fn fusion_gives_the_same_bits_and_the_first_error_for_any_thread_count() {
        let mut rng = Rng::seed(45);
        let mut tensors = Vec::new();
        for (i, (o, c, k)) in
            [(64, 32, 3), (128, 64, 3), (96, 256, 1), (32, 1, 5), (80, 80, 1)].iter().enumerate()
        {
            let mut add = |name: &str, shape: &[usize], lo: f32, hi: f32| {
                let t = Tensor::rand_uniform(shape, lo, hi, &mut rng);
                tensors.push((format!("m.{i}.{name}"), t));
            };
            add("conv.weight", &[*o, *c, *k, *k], -0.1, 0.1);
            if i % 2 == 0 {
                add("conv.bias", &[*o], -1.0, 1.0);
            }
            add("bn.weight", &[*o], 0.5, 1.5);
            add("bn.bias", &[*o], -1.0, 1.0);
            add("bn.running_mean", &[*o], -1.0, 1.0);
            add("bn.running_var", &[*o], 0.1, 2.0);
        }
        let host = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let fuse = |n, set: &[(String, Tensor)]| in_threads(n, || fuse_bn_tensors(set.to_vec(), 1e-3));
        let halves: Vec<_> =
            tensors.iter().map(|(n, t)| (n.clone(), t.to_dtype(DType::F16).unwrap())).collect();
        for set in [&tensors, &halves] {
            let get = |name: String| set.iter().find(|(n, _)| *n == name).map(|(_, t)| host(t));
            let mut want = Vec::new();
            for i in 0..5 {
                let get = |s: &str| get(format!("m.{i}.{s}"));
                let [mut w, gamma, beta, mean, var] =
                    ["conv.weight", "bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"]
                        .map(|s| get(s).unwrap());
                let scale: Vec<f32> = gamma.iter().zip(&var).map(|(g, v)| g / (v + 1e-3f32).sqrt()).collect();
                let per = w.len() / scale.len();
                w.iter_mut().enumerate().for_each(|(at, v)| *v *= scale[at / per]);
                let b = (0..scale.len()).map(|c| match get("conv.bias") {
                    Some(b) => (b[c] - mean[c]) * scale[c] + beta[c],
                    None => beta[c] - mean[c] * scale[c],
                });
                let b = b.collect::<Vec<_>>();
                want.extend([(format!("m.{i}.conv.weight"), bits(w)), (format!("m.{i}.conv.bias"), bits(b))]);
            }
            for threads in [1, 4] {
                let got = fuse(threads, set).unwrap().into_iter().map(|(n, t)| (n, bits(host(&t))));
                assert_eq!(got.collect::<Vec<_>>(), want, "{threads} threads");
            }
        }
        for (name, len) in [("m.3.bn.bias", 9), ("m.1.bn.weight", 7)] {
            tensors.iter_mut().find(|(n, _)| n == name).unwrap().1 = Tensor::zeros([len]);
        }
        for threads in [1, 4] {
            let e = fuse(threads, &tensors).unwrap_err().to_string();
            assert!(e.contains("weight is [7], expected [128]"), "{threads} threads: {e}");
        }
        // A pair without its conv is reported in its turn: after a bad shape before it, and before one behind it.
        for (gone, want) in [("m.2", "weight is [7], expected [128]"), ("m.0", "no `m.0.conv.weight`")] {
            let set: Vec<_> =
                tensors.iter().filter(|(n, _)| *n != format!("{gone}.conv.weight")).cloned().collect();
            for threads in [1, 4] {
                let e = fuse(threads, &set).unwrap_err().to_string();
                assert!(e.contains(want), "{threads} threads without {gone}: {e}");
            }
        }
    }
}
