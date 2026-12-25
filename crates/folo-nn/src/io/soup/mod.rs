//! Model Soup: weighted linear averaging of `.folo` checkpoints and weights files.
//!
//! Averages compatible `.folo` models in weight space using exact `f64` accumulation and writes a clean
//! `weights` `.folo` file atomically.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use folo_core::{DType, Tensor, f16};
use serde::Serialize;

use super::export::export_contents_any;
use super::file::{FoloFile, Source};
use super::meta::FloatDType;
use super::safetensors::{self, FileDType};
use super::task::{FileMetadata, TaskKind};
use super::{ensure_err, to_json};
use crate::{Error, Result};

#[cfg(test)]
mod tests;

/// Options for [`soup_files`] and [`soup_to_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoupOptions {
    /// Prefer each input's `ema.*` namespace when present (default: `true`).
    ///
    /// - When `true`, each input reads its `ema.*` tensors if it has an EMA namespace and falls back
    ///   to its model namespace otherwise (matching [`FoloFile::inference_tensors`] so checkpoints with
    ///   EMA and plain weight files can be averaged together).
    /// - When `false`, every input reads its live model namespace (`Source::Model`).
    pub use_ema: bool,
    /// Fuse Conv+BN pairs on export via [`super::fuse_bn_tensors`] when inputs are unfused (default: `false`).
    ///
    /// When `false`, inputs' fusion status is preserved so unfused inputs produce unfused `weights`
    /// files suitable for `folo val`, `folo predict`, `folo train --weights`, or LUT packing.
    pub fuse_bn: bool,
}

impl Default for SoupOptions {
    fn default() -> Self {
        Self { use_ema: true, fuse_bn: false }
    }
}

/// Summary of a model soup produced by [`soup_files`] or [`soup_to_bytes`].
#[derive(Debug, Clone, PartialEq)]
pub struct SoupSummary {
    /// Output `.folo` path written.
    pub output: PathBuf,
    /// Model architecture (`folo.arch`, e.g. `"folo-n"`).
    pub arch: String,
    /// File task (`TaskKind::Detect`, `TaskKind::World`, ...).
    pub task: TaskKind,
    /// Normalized weights in input order (sum to `1.0`).
    pub weights: Vec<f64>,
    /// Tensor namespace read from each input (`Source::Ema` or `Source::Model`).
    pub sources: Vec<Source>,
    /// Total tensors written to `output` (after optional Conv+BN fusion).
    pub tensors_written: usize,
    /// Number of floating-point tensors averaged (before optional Conv+BN fusion).
    pub float_tensors: usize,
    /// Number of non-floating tensors combined (before optional Conv+BN fusion).
    pub non_float_tensors: usize,
    /// Whether the written file has fused Conv+BN weights (`folo.fused`).
    pub fused: bool,
    /// Size of the written file in bytes.
    pub bytes: u64,
}

#[derive(Serialize)]
struct SoupProvenance {
    inputs: Vec<String>,
    weights: Vec<f64>,
    sources: Vec<&'static str>,
    use_ema: bool,
    fuse_bn: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TensorKindAvg {
    Float,
    I64,
    U32,
    U8,
}

fn is_quantized_dtype(d: FileDType) -> bool {
    matches!(d, FileDType::I8 | FileDType::F8E5M2 | FileDType::F8E4M3)
}

fn classify_dtype(name: &str, path: &Path, d: FileDType) -> Result<TensorKindAvg> {
    if is_quantized_dtype(d) {
        return Err(Error::Invalid(format!(
            "{}: tensor `{name}` has quantized dtype {}; linear averaging requires floating-point tensors",
            path.display(),
            d.as_str()
        )));
    }
    match d {
        FileDType::F32 | FileDType::F16 | FileDType::BF16 | FileDType::F64 => Ok(TensorKindAvg::Float),
        FileDType::I64 => Ok(TensorKindAvg::I64),
        FileDType::U32 => Ok(TensorKindAvg::U32),
        FileDType::U8 => Ok(TensorKindAvg::U8),
        other => Err(Error::Invalid(format!(
            "{}: tensor `{name}` has unsupported dtype {} for model soup",
            path.display(),
            other.as_str()
        ))),
    }
}

fn check_not_packed_or_quantized(path: &Path, file: &FoloFile) -> Result<()> {
    ensure_err!(
        !file.is_packed(),
        Invalid,
        "{}: cannot average LUT-packed weights; model soup requires unpacked floating-point tensors",
        path.display()
    );
    ensure_err!(
        !file.file_metadata().extra().contains_key("folo.quant"),
        Invalid,
        "{}: cannot average int8-quantized weights (`folo.quant` is present); model soup requires \
         unquantized floating-point checkpoints or weights",
        path.display()
    );
    Ok(())
}

fn check_metadata_compatible(
    first_path: &Path,
    first: &FileMetadata,
    path: &Path,
    meta: &FileMetadata,
) -> Result<()> {
    ensure_err!(
        first.task() == meta.task(),
        Invalid,
        "incompatible tasks: {} has folo.task `{}`, but {} has `{}`",
        first_path.display(),
        first.task(),
        path.display(),
        meta.task()
    );
    ensure_err!(
        first.fused() == meta.fused(),
        Invalid,
        "cannot mix fused and unfused models: {} has folo.fused={}, but {} has folo.fused={}",
        first_path.display(),
        first.fused(),
        path.display(),
        meta.fused()
    );
    match (first, meta) {
        (FileMetadata::Detect(a), FileMetadata::Detect(b)) => {
            ensure_err!(
                a.arch == b.arch,
                Invalid,
                "incompatible architectures: {} is `{}`, but {} is `{}`",
                first_path.display(),
                a.arch,
                path.display(),
                b.arch
            );
            ensure_err!(
                a.config == b.config,
                Invalid,
                "incompatible model configs between {} and {} (all folo.config fields must match)",
                first_path.display(),
                path.display()
            );
            ensure_err!(
                a.classes == b.classes,
                Invalid,
                "incompatible class lists: {} has {:?}, but {} has {:?}",
                first_path.display(),
                a.classes,
                path.display(),
                b.classes
            );
        }
        (FileMetadata::Custom(a), FileMetadata::Custom(b)) => {
            ensure_err!(
                a.arch == b.arch,
                Invalid,
                "incompatible architectures: {} is `{}`, but {} is `{}`",
                first_path.display(),
                a.arch,
                path.display(),
                b.arch
            );
            ensure_err!(
                a.config == b.config,
                Invalid,
                "incompatible model configs between {} and {} (all folo.config fields must match)",
                first_path.display(),
                path.display()
            );
        }
        _ => unreachable!("task equality checked above"),
    }
    Ok(())
}

fn accumulate_float(
    acc: &mut [f64],
    dtype: FileDType,
    bytes: &[u8],
    weight: f64,
    path: &Path,
    logical: &str,
) -> Result<()> {
    macro_rules! accum {
        ($chunks:expr, $decode:expr) => {
            for (dst, &chunk) in acc.iter_mut().zip($chunks) {
                let v: f64 = $decode(chunk);
                ensure_err!(
                    v.is_finite(),
                    Invalid,
                    "{}: tensor `{logical}` contains non-finite value ({v})",
                    path.display()
                );
                *dst += weight * v;
            }
        };
    }
    match dtype {
        FileDType::F32 => accum!(bytes.as_chunks::<4>().0, |c| f32::from_le_bytes(c) as f64),
        FileDType::F16 => accum!(bytes.as_chunks::<2>().0, |c| f16::from_le_bytes(c).to_f32() as f64),
        FileDType::BF16 => accum!(bytes.as_chunks::<2>().0, |c| {
            f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16) as f64
        }),
        FileDType::F64 => accum!(bytes.as_chunks::<8>().0, f64::from_le_bytes),
        _ => unreachable!("non-float dtype passed to accumulate_float"),
    }
    Ok(())
}

fn combine_int_tensor(
    kind: TensorKindAvg,
    numel: usize,
    shape: &[usize],
    inputs: &[(&FoloFile, &str)],
) -> Result<Tensor> {
    match kind {
        TensorKindAvg::I64 => {
            let mut acc = vec![i64::MIN; numel];
            for &(file, fname) in inputs {
                let (_, bytes) = file.raw_tensor_bytes(fname)?;
                for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    let v = i64::from_le_bytes(chunk);
                    if v > *dst {
                        *dst = v;
                    }
                }
            }
            Ok(Tensor::from_vec(acc, shape)?)
        }
        TensorKindAvg::U32 => {
            let mut acc = vec![0u32; numel];
            for &(file, fname) in inputs {
                let (_, bytes) = file.raw_tensor_bytes(fname)?;
                for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    let v = u32::from_le_bytes(chunk);
                    if v > *dst {
                        *dst = v;
                    }
                }
            }
            Ok(Tensor::from_vec(acc, shape)?)
        }
        TensorKindAvg::U8 => {
            let mut acc = vec![0u8; numel];
            for &(file, fname) in inputs {
                let (_, bytes) = file.raw_tensor_bytes(fname)?;
                for (dst, &v) in acc.iter_mut().zip(bytes.iter()) {
                    if v > *dst {
                        *dst = v;
                    }
                }
            }
            Ok(Tensor::from_vec(acc, shape)?)
        }
        TensorKindAvg::Float => unreachable!("float passed to combine_int_tensor"),
    }
}

struct PreparedSoup {
    meta_map: BTreeMap<String, String>,
    tensors: Vec<(String, Tensor)>,
    arch: String,
    task: TaskKind,
    weights: Vec<f64>,
    sources: Vec<Source>,
    float_tensors: usize,
    non_float_tensors: usize,
    fused: bool,
}

struct ValidatedInputs {
    files: Vec<FoloFile>,
    sources: Vec<Source>,
    entries_per_file: Vec<Vec<(String, String)>>,
    plan: Vec<(String, Vec<usize>, usize, TensorKindAvg)>,
    float_tensors: usize,
    non_float_tensors: usize,
}

fn open_and_validate_inputs(
    paths: &[PathBuf],
    opts: &SoupOptions,
    min_inputs: usize,
) -> Result<ValidatedInputs> {
    ensure_err!(
        paths.len() >= min_inputs,
        Invalid,
        "model soup requires at least {min_inputs} input .folo {}, got {}",
        if min_inputs == 1 { "file" } else { "files" },
        paths.len()
    );

    let mut files = Vec::with_capacity(paths.len());
    for path in paths {
        let f = FoloFile::open(path)?;
        check_not_packed_or_quantized(path, &f)?;
        files.push(f);
    }

    let first_path = &paths[0];
    let first_meta = files[0].file_metadata();
    for (i, f) in files.iter().enumerate().skip(1) {
        check_metadata_compatible(first_path, first_meta, &paths[i], f.file_metadata())?;
    }

    if opts.fuse_bn && !first_meta.fused() && first_meta.as_detect().is_some_and(|m| m.config.is_v2()) {
        return Err(Error::Invalid(
            "cannot fuse BatchNorm directly on unfused folo2-* models (WsQARepConv3x3 requires full \
             model reparameterization); run soup without --fuse-bn and then `folo export`"
                .into(),
        ));
    }

    let sources: Vec<Source> =
        files.iter().map(|f| if opts.use_ema && f.has_ema() { Source::Ema } else { Source::Model }).collect();
    let entries_per_file: Vec<Vec<(String, String)>> = files
        .iter()
        .zip(&sources)
        .map(|(f, &src)| f.source_names(src).into_iter().map(|(m, n)| (m, n.to_string())).collect())
        .collect();

    let ref_entries = &entries_per_file[0];
    ensure_err!(!ref_entries.is_empty(), Invalid, "{} has no model tensors to average", first_path.display());

    let ref_keys: BTreeSet<&str> = ref_entries.iter().map(|(m, _)| m.as_str()).collect();
    for (i, entries) in entries_per_file.iter().enumerate().skip(1) {
        let keys: BTreeSet<&str> = entries.iter().map(|(m, _)| m.as_str()).collect();
        if keys != ref_keys {
            let missing: Vec<&str> = ref_keys.difference(&keys).copied().take(5).collect();
            let extra: Vec<&str> = keys.difference(&ref_keys).copied().take(5).collect();
            return Err(Error::Invalid(format!(
                "tensor keys differ between {} and {} (missing: {missing:?}, unexpected: {extra:?})",
                first_path.display(),
                paths[i].display()
            )));
        }
    }

    // Validate shapes and dtype compatibility across all inputs before allocating averaged tensors.
    let mut plan: Vec<(String, Vec<usize>, usize, TensorKindAvg)> = Vec::with_capacity(ref_entries.len());
    let (mut float_tensors, mut non_float_tensors) = (0usize, 0usize);
    for (t_idx, (logical, ref_fname)) in ref_entries.iter().enumerate() {
        let ref_info = files[0].info(ref_fname).expect("indexed");
        let kind = classify_dtype(logical, first_path, ref_info.dtype)?;
        for (f_idx, f) in files.iter().enumerate().skip(1) {
            let (_, fname) = &entries_per_file[f_idx][t_idx];
            debug_assert_eq!(entries_per_file[f_idx][t_idx].0, *logical);
            let info = f.info(fname).expect("indexed");
            ensure_err!(
                info.shape == ref_info.shape,
                Invalid,
                "tensor `{logical}` shape mismatch: {} has {:?}, but {} has {:?}",
                first_path.display(),
                ref_info.shape,
                paths[f_idx].display(),
                info.shape
            );
            let other_kind = classify_dtype(logical, &paths[f_idx], info.dtype)?;
            ensure_err!(
                other_kind == kind,
                Invalid,
                "tensor `{logical}` dtype mismatch: {} has {}, but {} has {}",
                first_path.display(),
                ref_info.dtype.as_str(),
                paths[f_idx].display(),
                info.dtype.as_str()
            );
        }
        if kind == TensorKindAvg::Float {
            float_tensors += 1;
        } else {
            non_float_tensors += 1;
        }
        plan.push((logical.clone(), ref_info.shape.clone(), ref_info.numel(), kind));
    }

    Ok(ValidatedInputs { files, sources, entries_per_file, plan, float_tensors, non_float_tensors })
}

fn prepare_soup(inputs: &[(PathBuf, f32)], opts: &SoupOptions, min_inputs: usize) -> Result<PreparedSoup> {
    let paths: Vec<PathBuf> = inputs.iter().map(|(p, _)| p.clone()).collect();
    ensure_err!(
        inputs.len() >= min_inputs,
        Invalid,
        "model soup requires at least {min_inputs} input .folo {}, got {}",
        if min_inputs == 1 { "file" } else { "files" },
        inputs.len()
    );

    let mut weight_sum = 0.0f64;
    for (path, w) in inputs {
        ensure_err!(
            w.is_finite() && *w > 0.0,
            Invalid,
            "soup weight for {} must be finite and > 0, got {w}",
            path.display()
        );
        weight_sum += f64::from(*w);
    }
    ensure_err!(
        weight_sum.is_finite() && weight_sum > 0.0,
        Invalid,
        "sum of soup weights must be finite and > 0, got {weight_sum}"
    );
    let weights_norm: Vec<f64> = inputs.iter().map(|(_, w)| f64::from(*w) / weight_sum).collect();

    let ValidatedInputs { files, sources, entries_per_file, plan, float_tensors, non_float_tensors } =
        open_and_validate_inputs(&paths, opts, min_inputs)?;
    let first_meta = files[0].file_metadata();

    let mut averaged: Vec<(String, Tensor)> = Vec::with_capacity(plan.len());
    for (t_idx, (logical, shape, numel, kind)) in plan.into_iter().enumerate() {
        let tensor = if kind == TensorKindAvg::Float {
            let mut acc = vec![0.0f64; numel];
            for (f_idx, (file, &w)) in files.iter().zip(&weights_norm).enumerate() {
                let (_, fname) = &entries_per_file[f_idx][t_idx];
                let (info, bytes) = file.raw_tensor_bytes(fname)?;
                accumulate_float(&mut acc, info.dtype, bytes, w, &inputs[f_idx].0, &logical)?;
            }
            let mut vals = Vec::with_capacity(numel);
            for v in acc {
                let f = v as f32;
                ensure_err!(
                    f.is_finite(),
                    Invalid,
                    "averaged tensor `{logical}` overflowed F32 (non-finite value {f} from f64 {v})"
                );
                vals.push(f);
            }
            Tensor::from_vec(vals, shape.as_slice())?
        } else {
            let refs: Vec<(&FoloFile, &str)> = files
                .iter()
                .enumerate()
                .map(|(f_idx, file)| (file, entries_per_file[f_idx][t_idx].1.as_str()))
                .collect();
            combine_int_tensor(kind, numel, shape.as_slice(), &refs)?
        };
        averaged.push((logical, tensor));
    }

    let all_coco_fit = files
        .iter()
        .all(|f| f.file_metadata().extra().get("folo.coco_fit").is_some_and(|v| v.trim() == "true"));

    let mut out_meta = first_meta.for_weights();
    let provenance = SoupProvenance {
        inputs: inputs
            .iter()
            .map(|(p, _)| p.file_name().unwrap_or(p.as_os_str()).to_string_lossy().into_owned())
            .collect(),
        weights: weights_norm.clone(),
        sources: sources.iter().map(|s| s.as_str()).collect(),
        use_ema: opts.use_ema,
        fuse_bn: opts.fuse_bn,
    };
    let soup_json = to_json(&provenance);
    match &mut out_meta {
        FileMetadata::Detect(m) => {
            m.metrics = None;
            m.created = None;
            if all_coco_fit {
                m.extra.insert("folo.coco_fit".into(), "true".into());
            } else {
                m.extra.remove("folo.coco_fit");
            }
            m.extra.insert("folo.soup".into(), soup_json);
        }
        FileMetadata::Custom(c) => {
            c.metrics = None;
            c.created = None;
            c.extra.insert("folo.soup".into(), soup_json);
        }
    }
    let arch = out_meta.arch().to_string();
    let task = out_meta.task();
    let was_fused = out_meta.fused();
    let final_fused = was_fused || opts.fuse_bn;

    // Release all mapped input files before returning (safe if the caller overwrites an input on Windows).
    drop(files);

    let (meta_map, final_tensors) = export_contents_any(&out_meta, averaged, FloatDType::F32, opts.fuse_bn)?;
    if opts.fuse_bn && !was_fused {
        for (name, tensor) in &final_tensors {
            if tensor.dtype() == DType::F32 {
                let host = tensor.to_vec::<f32>()?;
                ensure_err!(
                    host.iter().all(|v| v.is_finite()),
                    Invalid,
                    "fused tensor `{name}` contains non-finite values (check BatchNorm running_var and weight)"
                );
            }
        }
    }

    Ok(PreparedSoup {
        meta_map,
        tensors: final_tensors,
        arch,
        task,
        weights: weights_norm,
        sources,
        float_tensors,
        non_float_tensors,
        fused: final_fused,
    })
}

/// Validate upfront that two or more `.folo` files are compatible for [`soup_files`] / [`soup_to_bytes`]
/// (unpacked, unquantized, matching task/architecture/config/classes/fusion status, identical logical tensor
/// keys, shapes, and dtype categories) without decoding tensor payloads or leaving file handles open.
pub fn validate_soup_inputs(inputs: &[PathBuf], opts: &SoupOptions) -> Result<()> {
    let validated = open_and_validate_inputs(inputs, opts, 2)?;
    drop(validated);
    Ok(())
}

/// Compute a weighted linear average ("model soup") of two or more compatible `.folo` files and write the
/// resulting `weights` file atomically to `output`.
///
/// # Validation
/// - Requires at least 2 inputs; every weight must be finite and strictly positive (weights are normalized to
///   sum to `1.0`).
/// - Rejects LUT-packed (`folo.packing`) and int8-quantized (`folo.quant`) files as well as quantized tensor
///   dtypes (`I8`, `F8_E5M2`, `F8_E4M3`).
/// - Requires matching task, architecture, `folo.config`, `folo.classes` (for detection), fusion status, and
///   identical logical tensor keys, shapes, and dtype categories across all inputs.
/// - Rejects non-finite (`NaN`/`Inf`) floating-point input elements, `F64 -> F32` overflow, and non-finite
///   post-fusion outputs (such as corrupted negative `running_var`).
///
/// # Precision & buffers
/// - Floating-point tensors (`F32`, `F16`, `BF16`, `F64`) are accumulated in `f64` and written as `F32`.
/// - Non-floating integer tensors (`I64`, `U32`, `U8`, e.g. `num_batches_tracked` or index buffers) take the
///   element-wise maximum across inputs (preserving identical buffers verbatim).
/// - `folo.coco_fit` is preserved on detection outputs only when every input carries `folo.coco_fit = "true"`
///   (order-independent).
/// - All input handles are dropped before `output` (and any missing parent directories) are created and
///   written atomically, so replacing an input path in place is safe on Windows as well as Unix.
pub fn soup_files(inputs: &[(PathBuf, f32)], output: &Path, opts: &SoupOptions) -> Result<SoupSummary> {
    let prepared = prepare_soup(inputs, opts, 2)?;
    let tensors_written = prepared.tensors.len();

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
    }
    safetensors::write_file(output, Some(&prepared.meta_map), &prepared.tensors)?;
    let bytes = std::fs::metadata(output).map_err(|e| Error::io(output, e))?.len();

    Ok(SoupSummary {
        output: output.to_path_buf(),
        arch: prepared.arch,
        task: prepared.task,
        weights: prepared.weights,
        sources: prepared.sources,
        tensors_written,
        float_tensors: prepared.float_tensors,
        non_float_tensors: prepared.non_float_tensors,
        fused: prepared.fused,
        bytes,
    })
}

fn serialize_prepared_to_bytes(prepared: PreparedSoup) -> Result<(Vec<u8>, SoupSummary)> {
    let tensors_written = prepared.tensors.len();
    let mut bytes = Vec::new();
    safetensors::write(&mut bytes, Some(&prepared.meta_map), &prepared.tensors)?;
    let byte_len = bytes.len() as u64;

    Ok((
        bytes,
        SoupSummary {
            output: PathBuf::new(),
            arch: prepared.arch,
            task: prepared.task,
            weights: prepared.weights,
            sources: prepared.sources,
            tensors_written,
            float_tensors: prepared.float_tensors,
            non_float_tensors: prepared.non_float_tensors,
            fused: prepared.fused,
            bytes: byte_len,
        },
    ))
}

/// Compute a weighted linear average ("model soup") of two or more compatible `.folo` files into an in-memory
/// `.folo` container (avoiding any temporary files on disk when the caller needs post-processing such as
/// BatchNorm recalibration before writing the final output).
///
/// Follows the exact validation, precision, and provenance rules of [`soup_files`]; [`SoupSummary::output`]
/// is empty because nothing is written to disk.
pub fn soup_to_bytes(inputs: &[(PathBuf, f32)], opts: &SoupOptions) -> Result<(Vec<u8>, SoupSummary)> {
    serialize_prepared_to_bytes(prepare_soup(inputs, opts, 2)?)
}

/// Variant of [`soup_to_bytes`] that also accepts a single input (`inputs.len() >= 1`), extracting the chosen
/// namespace (`ema.*` or live model) into a clean `F32` in-memory `weights` container with `folo.soup`
/// provenance. Used by validation-guided Greedy Model Soup when a single candidate wins or during per-candidate
/// evaluation.
pub fn soup_to_bytes_allow_single(
    inputs: &[(PathBuf, f32)],
    opts: &SoupOptions,
) -> Result<(Vec<u8>, SoupSummary)> {
    serialize_prepared_to_bytes(prepare_soup(inputs, opts, 1)?)
}
