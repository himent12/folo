//! Model Soup: weighted linear averaging of `.folo` checkpoints and weights files.
//!
//! Averages compatible `.folo` models in weight space using exact `f64` accumulation and writes a clean
//! `weights` `.folo` file atomically.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use folo_core::{DType, Tensor, f16};
use rayon::prelude::*;
use serde::Serialize;

use super::checksum::{Reads, check_weights};
use super::export::export_contents_any;
use super::file::{FoloFile, Source};
use super::meta::FloatDType;
use super::safetensors::{self, FileDType};
use super::task::{FileMetadata, TaskKind};
use super::{ensure_err, to_json};
use crate::copy::nbytes;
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
    invalid_if!(
        is_quantized_dtype(d),
        "{}: tensor `{name}` has quantized dtype {}; linear averaging requires floating-point tensors",
        path.display(),
        d.as_str()
    );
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
    let (fp, p) = (first_path.display(), path.display());
    ensure_err!(
        first.task() == meta.task(),
        Invalid,
        "incompatible tasks: {fp} has folo.task `{}`, but {p} has `{}`",
        first.task(),
        meta.task()
    );
    ensure_err!(
        first.fused() == meta.fused(),
        Invalid,
        "cannot mix fused and unfused models: {fp} has folo.fused={}, but {p} has folo.fused={}",
        first.fused(),
        meta.fused()
    );
    ensure_err!(
        first.arch() == meta.arch(),
        Invalid,
        "incompatible architectures: {fp} is `{}`, but {p} is `{}`",
        first.arch(),
        meta.arch()
    );
    let configs_match = match (first, meta) {
        (FileMetadata::Detect(a), FileMetadata::Detect(b)) => {
            ensure_err!(
                a.classes == b.classes,
                Invalid,
                "incompatible class lists: {fp} has {:?}, but {p} has {:?}",
                a.classes,
                b.classes
            );
            a.config == b.config
        }
        (FileMetadata::Custom(a), FileMetadata::Custom(b)) => a.config == b.config,
        _ => unreachable!("task equality checked above"),
    };
    ensure_err!(
        configs_match,
        Invalid,
        "incompatible model configs between {fp} and {p} (all folo.config fields must match)"
    );
    Ok(())
}

/// Elements averaged at a time, so the `f64` sums stay in the L1 cache.
const BLOCK: usize = 1024;

/// Decode elements `start..start + acc.len()` of `bytes` and add `weight` times each to `acc`. Returns the first
/// non-finite value.
fn accumulate_float(
    acc: &mut [f64],
    start: usize,
    dtype: FileDType,
    bytes: &[u8],
    weight: f64,
) -> Option<f64> {
    macro_rules! accum {
        ($size:literal, $decode:expr) => {{
            let block = &bytes.as_chunks::<$size>().0[start..start + acc.len()];
            let mut finite = true;
            for (dst, &chunk) in acc.iter_mut().zip(block) {
                let v: f64 = $decode(chunk);
                finite &= v.is_finite();
                *dst += weight * v;
            }
            if finite { None } else { block.iter().map(|&c| $decode(c)).find(|v: &f64| !v.is_finite()) }
        }};
    }
    match dtype {
        FileDType::F32 => accum!(4, |c| f32::from_le_bytes(c) as f64),
        FileDType::F16 => accum!(2, |c| f16::from_le_bytes(c).to_f32() as f64),
        FileDType::BF16 => accum!(2, |c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16) as f64),
        FileDType::F64 => accum!(8, f64::from_le_bytes),
        _ => unreachable!("non-float dtype passed to accumulate_float"),
    }
}

/// Weighted average of one tensor over `inputs` (`(path, dtype, bytes, weight)`).
fn average_float(
    logical: &str,
    shape: &[usize],
    numel: usize,
    inputs: &[(&Path, FileDType, &[u8], f64)],
) -> Result<Tensor> {
    // From the CPU buffer cache, which the tensor's memory returns to when it is dropped.
    let mut vals = folo_core::cpu::take_buffer(numel);
    for (i, out) in vals.chunks_mut(BLOCK).enumerate() {
        let sums = &mut [0.0f64; BLOCK][..out.len()];
        for &(path, dtype, bytes, weight) in inputs {
            if let Some(v) = accumulate_float(sums, i * BLOCK, dtype, bytes, weight) {
                return Err(Error::Invalid(format!(
                    "{}: tensor `{logical}` contains non-finite value ({v})",
                    path.display()
                )));
            }
        }
        for (f, &v) in out.iter_mut().zip(sums.iter()) {
            *f = v as f32;
            ensure_err!(
                f.is_finite(),
                Invalid,
                "averaged tensor `{logical}` overflowed F32 (non-finite value {f} from f64 {v})"
            );
        }
    }
    Ok(Tensor::from_vec(vals, shape)?)
}

fn combine_int_tensor(
    kind: TensorKindAvg,
    numel: usize,
    shape: &[usize],
    inputs: &[(&FoloFile, &str)],
) -> Result<Tensor> {
    macro_rules! max_int {
        ($init:expr, $n:literal, $from:expr) => {{
            let mut acc = vec![$init; numel];
            for &(file, fname) in inputs {
                let (_, bytes) = file.raw_tensor_bytes(fname)?;
                for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<$n>().0) {
                    *dst = (*dst).max($from(chunk));
                }
            }
            Ok(Tensor::from_vec(acc, shape)?)
        }};
    }
    match kind {
        TensorKindAvg::I64 => max_int!(i64::MIN, 8, i64::from_le_bytes),
        TensorKindAvg::U32 => max_int!(0u32, 4, u32::from_le_bytes),
        TensorKindAvg::U8 => max_int!(0u8, 1, |[v]: [u8; 1]| v),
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

impl PreparedSoup {
    fn into_summary(self, output: PathBuf, tensors_written: usize, bytes: u64) -> SoupSummary {
        SoupSummary {
            output,
            arch: self.arch,
            task: self.task,
            weights: self.weights,
            sources: self.sources,
            tensors_written,
            float_tensors: self.float_tensors,
            non_float_tensors: self.non_float_tensors,
            fused: self.fused,
            bytes,
        }
    }
}

/// Logical name, shape, element count and kind of one output tensor.
type PlanItem = (String, Vec<usize>, usize, TensorKindAvg);

struct ValidatedInputs {
    files: Vec<FoloFile>,
    sources: Vec<Source>,
    entries_per_file: Vec<Vec<(String, String)>>,
    plan: Vec<PlanItem>,
    float_tensors: usize,
    non_float_tensors: usize,
}

fn check_min_inputs(len: usize, min_inputs: usize) -> Result<()> {
    ensure_err!(
        len >= min_inputs,
        Invalid,
        "model soup requires at least {min_inputs} input .folo {}, got {len}",
        if min_inputs == 1 { "file" } else { "files" }
    );
    Ok(())
}

fn open_and_validate_inputs(
    paths: &[PathBuf],
    opts: &SoupOptions,
    min_inputs: usize,
) -> Result<ValidatedInputs> {
    check_min_inputs(paths.len(), min_inputs)?;

    let reads = if opts.use_ema { Reads::Averaged } else { Reads::All };
    let mut files = Vec::with_capacity(paths.len());
    for path in paths {
        let f = FoloFile::open(path).map_err(|e| e.in_file(path))?;
        check_not_packed_or_quantized(path, &f)?;
        // A greedy soup opens its files again and again, and a run that still trains can replace them in between.
        check_weights(&f, reads, path.display())?;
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
    let mut plan: Vec<PlanItem> = Vec::with_capacity(ref_entries.len());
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
    check_min_inputs(inputs.len(), min_inputs)?;
    let paths: Vec<PathBuf> = inputs.iter().map(|(p, _)| p.clone()).collect();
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
    let ValidatedInputs { files, sources, entries_per_file, plan, float_tensors, non_float_tensors } =
        open_and_validate_inputs(&paths, opts, min_inputs)?;
    let weights_norm: Vec<f64> = inputs.iter().map(|(_, w)| f64::from(*w) / weight_sum).collect();
    let first_meta = files[0].file_metadata();

    let average = |(t_idx, (logical, shape, numel, kind)): (usize, PlanItem)| -> Result<(String, Tensor)> {
        let fname = |f_idx: usize| entries_per_file[f_idx][t_idx].1.as_str();
        let tensor = if kind == TensorKindAvg::Float {
            let sources = files
                .iter()
                .enumerate()
                .map(|(i, file)| {
                    let (info, bytes) = file.raw_tensor_bytes(fname(i))?;
                    Ok((inputs[i].0.as_path(), info.dtype, bytes, weights_norm[i]))
                })
                .collect::<Result<Vec<_>>>()?;
            average_float(&logical, &shape, numel, &sources)?
        } else {
            let refs: Vec<(&FoloFile, &str)> =
                files.iter().enumerate().map(|(i, file)| (file, fname(i))).collect();
            combine_int_tensor(kind, numel, &shape, &refs)?
        };
        Ok((logical, tensor))
    };
    // Each tensor is independent, so the average does not depend on the thread count.
    let averaged: Vec<Result<(String, Tensor)>> =
        folo_core::cpu::in_pool(|| plan.into_par_iter().enumerate().map(average).collect());
    let averaged = averaged.into_iter().collect::<Result<Vec<_>>>()?;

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
    let extra = match &mut out_meta {
        FileMetadata::Detect(m) => {
            (m.metrics, m.created) = (None, None);
            // Readouts fitted to one source detector do not describe the averaged weights.
            m.extra.remove(crate::io::Metadata::RANK_TABLE);
            m.extra.remove(crate::io::Metadata::EDGE_TABLE);
            if all_coco_fit {
                m.extra.insert("folo.coco_fit".into(), "true".into());
            } else {
                m.extra.remove("folo.coco_fit");
            }
            &mut m.extra
        }
        FileMetadata::Custom(c) => {
            (c.metrics, c.created) = (None, None);
            &mut c.extra
        }
    };
    // It describes the run of one input.
    extra.remove(crate::io::Metadata::START_RECORD);
    extra.insert("folo.soup".into(), soup_json);
    let (arch, task, was_fused) = (out_meta.arch().to_string(), out_meta.task(), out_meta.fused());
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
    Ok(prepared.into_summary(output.to_path_buf(), tensors_written, bytes))
}

fn serialize_prepared_to_bytes(prepared: PreparedSoup) -> Result<(Vec<u8>, SoupSummary)> {
    let tensors_written = prepared.tensors.len();
    // Room for the whole file (generous for the header), since growing the buffer would hold it twice.
    let header = prepared.meta_map.iter().map(|(k, v)| 2 * (k.len() + v.len()) + 16);
    let tensors = prepared.tensors.iter().map(|(n, t)| nbytes(t).saturating_add(2 * n.len() + 160));
    let capacity = header.chain(tensors).try_fold(0usize, usize::checked_add);
    let mut bytes = Vec::with_capacity(capacity.filter(|&n| n <= isize::MAX as usize).unwrap_or(0));
    safetensors::write_to(&mut bytes, Some(&prepared.meta_map), &prepared.tensors, safetensors::Sink::Own)?;
    let byte_len = bytes.len() as u64;
    Ok((bytes, prepared.into_summary(PathBuf::new(), tensors_written, byte_len)))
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
