//! Model Soup: weighted linear averaging of `.folo` checkpoints and weights files.
//!
//! Averages compatible `.folo` models in weight space using exact `f64` accumulation and writes a clean
//! `weights` `.folo` file atomically.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use folo_core::{Tensor, f16};
use serde::Serialize;

use super::export::export_contents_any;
use super::file::{FoloFile, Source};
use super::meta::FloatDType;
use super::safetensors::{self, FileDType};
use super::task::{FileMetadata, TaskKind};
use super::{ensure_err, to_json};
use crate::{Error, Result};

/// Options for [`soup_files`].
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

/// Summary of a model soup written by [`soup_files`].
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

fn accumulate_float(acc: &mut [f64], dtype: FileDType, bytes: &[u8], weight: f64) {
    match dtype {
        FileDType::F32 => {
            for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<4>().0) {
                let v = f32::from_le_bytes(chunk) as f64;
                *dst += weight * v;
            }
        }
        FileDType::F16 => {
            for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let v = f16::from_le_bytes(chunk).to_f32() as f64;
                *dst += weight * v;
            }
        }
        FileDType::BF16 => {
            for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(chunk);
                let v = f32::from_bits(u32::from(bits) << 16) as f64;
                *dst += weight * v;
            }
        }
        FileDType::F64 => {
            for (dst, &chunk) in acc.iter_mut().zip(bytes.as_chunks::<8>().0) {
                let v = f64::from_le_bytes(chunk);
                *dst += weight * v;
            }
        }
        _ => unreachable!("non-float dtype passed to accumulate_float"),
    }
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
///
/// # Precision & buffers
/// - Floating-point tensors (`F32`, `F16`, `BF16`, `F64`) are accumulated in `f64` and written as `F32`.
/// - Non-floating integer tensors (`I64`, `U32`, `U8`, e.g. `num_batches_tracked` or index buffers) take the
///   element-wise maximum across inputs (preserving identical buffers verbatim).
/// - All input handles are dropped before `output` is written atomically, so replacing an input path in place
///   is safe on Windows as well as Unix.
pub fn soup_files(inputs: &[(PathBuf, f32)], output: &Path, opts: &SoupOptions) -> Result<SoupSummary> {
    ensure_err!(
        inputs.len() >= 2,
        Invalid,
        "model soup requires at least 2 input .folo files, got {}",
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

    let mut files = Vec::with_capacity(inputs.len());
    for (path, _) in inputs {
        let f = FoloFile::open(path)?;
        check_not_packed_or_quantized(path, &f)?;
        files.push(f);
    }

    let first_path = &inputs[0].0;
    let first_meta = files[0].file_metadata();
    for (i, f) in files.iter().enumerate().skip(1) {
        check_metadata_compatible(first_path, first_meta, &inputs[i].0, f.file_metadata())?;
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
                inputs[i].0.display()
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
                inputs[f_idx].0.display(),
                info.shape
            );
            let other_kind = classify_dtype(logical, &inputs[f_idx].0, info.dtype)?;
            ensure_err!(
                other_kind == kind,
                Invalid,
                "tensor `{logical}` dtype mismatch: {} has {}, but {} has {}",
                first_path.display(),
                ref_info.dtype.as_str(),
                inputs[f_idx].0.display(),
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

    let mut averaged: Vec<(String, Tensor)> = Vec::with_capacity(plan.len());
    for (t_idx, (logical, shape, numel, kind)) in plan.into_iter().enumerate() {
        let tensor = if kind == TensorKindAvg::Float {
            let mut acc = vec![0.0f64; numel];
            for (f_idx, (file, &w)) in files.iter().zip(&weights_norm).enumerate() {
                let (_, fname) = &entries_per_file[f_idx][t_idx];
                let (info, bytes) = file.raw_tensor_bytes(fname)?;
                accumulate_float(&mut acc, info.dtype, bytes, w);
            }
            let vals: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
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
    let final_fused = out_meta.fused() || opts.fuse_bn;

    // Release all mapped input files before writing `output` (safe if `output` overwrites an input on Windows).
    drop(files);

    let (meta_map, final_tensors) = export_contents_any(&out_meta, averaged, FloatDType::F32, opts.fuse_bn)?;
    let tensors_written = final_tensors.len();
    safetensors::write_file(output, Some(&meta_map), &final_tensors)?;
    let bytes = std::fs::metadata(output).map_err(|e| Error::io(output, e))?.len();

    Ok(SoupSummary {
        output: output.to_path_buf(),
        arch,
        task,
        weights: weights_norm,
        sources,
        tensors_written,
        float_tensors,
        non_float_tensors,
        fused: final_fused,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use folo_core::{Tensor, f16, rng::Rng};
    use folo_test_support::TestDir;

    use super::*;
    use crate::io::{
        BestState, CheckpointParts, FileKind, Metadata, ModelConfig, ModelFile, RngState, save_checkpoint,
        save_weights,
    };
    use crate::optim::{Sgd, StandardGroups};
    use crate::{Activation, ConvBnAct, DecayKind, LrSchedule, ModelEma, Module, Sequential, TensorKind};

    struct SimpleNet {
        w: Tensor,
        b: Tensor,
        steps: Tensor,
    }

    impl SimpleNet {
        fn new(w: Vec<f32>, b: Vec<f32>, steps: i64) -> Self {
            let w = Tensor::from_vec(w, [2, 2]).unwrap();
            let b = Tensor::from_vec(b, [2]).unwrap();
            w.set_requires_grad(true);
            b.set_requires_grad(true);
            Self { w, b, steps: Tensor::from_vec(vec![steps], folo_core::Shape::scalar()).unwrap() }
        }
    }

    impl Module for SimpleNet {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("layer.weight", &self.w, TensorKind::Parameter);
            f("layer.bias", &self.b, TensorKind::Parameter);
            f("layer.num_batches_tracked", &self.steps, TensorKind::Buffer);
        }
    }

    fn detect_meta(scale: &str, classes: &[&str]) -> Metadata {
        let classes: Vec<String> = classes.iter().map(|s| (*s).to_string()).collect();
        Metadata::new(FileKind::Weights, ModelConfig::new(scale, classes.len()).unwrap(), classes, 640)
            .unwrap()
    }

    fn write_ckpt(path: &Path, meta: &Metadata, live: &SimpleNet, ema_net: Option<&SimpleNet>) {
        let opt = Sgd::new(StandardGroups::from_module(live).into_groups(0.01, 0.9, 0.0)).unwrap();
        let sched = LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap();
        let rng = RngState::default();
        let train = serde_json::json!({"epochs": 1});
        let ema = ema_net.map(|e| {
            let shadow = SimpleNet::new(
                e.w.to_vec::<f32>().unwrap(),
                e.b.to_vec::<f32>().unwrap(),
                e.steps.item::<i64>().unwrap(),
            );
            ModelEma::new(shadow, e).unwrap()
        });
        let parts = CheckpointParts {
            model: live,
            ema: ema.as_ref().map(|e| e as &dyn crate::EmaState),
            optimizer: &opt,
            schedule: &sched,
            rng: &rng,
            epoch: 1,
            best: BestState::default(),
            train_config: &train,
        };
        save_checkpoint(path, meta, &parts).unwrap();
    }

    #[test]
    fn uniform_two_way_and_weighted_three_way_math() {
        let dir = TestDir::new("soup-math");
        let meta = detect_meta("n", &["cat", "dog"]);
        let a_path = dir.join("a.folo");
        let b_path = dir.join("b.folo");
        let c_path = dir.join("c.folo");

        let a = SimpleNet::new(vec![1.0, 2.0, 3.0, 4.0], vec![10.0, -2.0], 10);
        let b = SimpleNet::new(vec![5.0, 6.0, 7.0, 8.0], vec![20.0, 6.0], 25);
        let c = SimpleNet::new(vec![9.0, 14.0, 19.0, 24.0], vec![40.0, 14.0], 15);
        save_weights(&a_path, &meta, &a).unwrap();
        save_weights(&b_path, &meta, &b).unwrap();
        save_weights(&c_path, &meta, &c).unwrap();

        // 2-way uniform soup.
        let out2 = dir.join("soup2.folo");
        let s2 = soup_files(&[(a_path.clone(), 1.0), (b_path.clone(), 1.0)], &out2, &SoupOptions::default())
            .unwrap();
        assert_eq!(s2.weights, vec![0.5, 0.5]);
        assert_eq!(s2.sources, vec![Source::Model, Source::Model]);
        assert_eq!((s2.float_tensors, s2.non_float_tensors, s2.tensors_written), (2, 1, 3));
        assert!(!s2.fused);
        assert!(s2.bytes > 0);

        let opened = ModelFile::open(&out2).unwrap();
        assert_eq!(opened.metadata().kind, FileKind::Weights);
        assert_eq!(opened.metadata().classes, vec!["cat", "dog"]);
        assert_eq!(opened.metadata().imgsz, 640);
        assert!(opened.metadata().extra.contains_key("folo.soup"));
        assert_eq!(opened.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
        assert_eq!(opened.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [15.0, 2.0]);
        assert_eq!(opened.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 25);

        // 3-way weighted soup with unnormalized weights (1, 2, 1) -> (0.25, 0.5, 0.25).
        let out3 = dir.join("soup3.folo");
        let s3 = soup_files(&[(a_path, 1.0), (b_path, 2.0), (c_path, 1.0)], &out3, &SoupOptions::default())
            .unwrap();
        assert_eq!(s3.weights, vec![0.25, 0.5, 0.25]);
        let opened3 = ModelFile::open(&out3).unwrap();
        let w3 = opened3.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap();
        let b3 = opened3.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap();
        let expected_w = [5.0f32, 7.0, 9.0, 11.0];
        let expected_b = [22.5f32, 6.0];
        for (got, want) in w3.iter().zip(&expected_w) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
        for (got, want) in b3.iter().zip(&expected_b) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
        assert_eq!(opened3.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 25);
    }

    #[test]
    fn ema_preference_vs_no_ema_and_bf16_f16_support() {
        let dir = TestDir::new("soup-ema-dtypes");
        let meta = detect_meta("n", &["obj"]);
        let c1 = dir.join("c1.folo");
        let c2 = dir.join("c2.folo");

        let live1 = SimpleNet::new(vec![0.0; 4], vec![0.0; 2], 5);
        let ema1 = SimpleNet::new(vec![10.0; 4], vec![20.0; 2], 5);
        let live2 = SimpleNet::new(vec![2.0; 4], vec![4.0; 2], 8);
        let ema2 = SimpleNet::new(vec![30.0; 4], vec![40.0; 2], 8);
        write_ckpt(&c1, &meta, &live1, Some(&ema1));
        write_ckpt(&c2, &meta, &live2, Some(&ema2));

        // Default use_ema = true reads EMA tensors.
        let out_ema = dir.join("ema.folo");
        let s_ema =
            soup_files(&[(c1.clone(), 1.0), (c2.clone(), 1.0)], &out_ema, &SoupOptions::default()).unwrap();
        assert_eq!(s_ema.sources, vec![Source::Ema, Source::Ema]);
        let f_ema = ModelFile::open(&out_ema).unwrap();
        assert_eq!(f_ema.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [20.0; 4]);
        assert_eq!(f_ema.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [30.0; 2]);
        assert_eq!(f_ema.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 8);

        // use_ema = false reads live model tensors.
        let out_live = dir.join("live.folo");
        let s_live =
            soup_files(&[(c1, 1.0), (c2, 1.0)], &out_live, &SoupOptions { use_ema: false, fuse_bn: false })
                .unwrap();
        assert_eq!(s_live.sources, vec![Source::Model, Source::Model]);
        let f_live = ModelFile::open(&out_live).unwrap();
        assert_eq!(f_live.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [1.0; 4]);
        assert_eq!(f_live.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [2.0; 2]);

        // F16 + BF16 inputs decode to f64, average, and store as F32.
        let f16_path = dir.join("in_f16.folo");
        let bf16_path = dir.join("in_bf16.folo");
        let mut m_f16 = meta.clone();
        m_f16.dtype = FloatDType::F16;
        safetensors::write_file(
            &f16_path,
            Some(&m_f16.to_map()),
            &[("w".into(), Tensor::from_vec(vec![f16::from_f32(2.0), f16::from_f32(4.0)], [2]).unwrap())],
        )
        .unwrap();

        // Build a valid BF16 safetensors file directly (6.0f32 -> 0x40c0, 8.0f32 -> 0x4100).
        let bf16_bytes: Vec<u8> =
            [6.0f32, 8.0f32].into_iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let meta_json = serde_json::to_string(&meta.to_map()).unwrap();
        let header = format!(
            "{{\"__metadata__\":{meta_json},\"w\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}}}"
        );
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&bf16_bytes);
        std::fs::write(&bf16_path, raw).unwrap();

        let out_mixed = dir.join("mixed_float.folo");
        soup_files(&[(f16_path, 1.0), (bf16_path, 1.0)], &out_mixed, &SoupOptions::default()).unwrap();
        let f_mixed = ModelFile::open(&out_mixed).unwrap();
        assert_eq!(f_mixed.metadata().dtype, FloatDType::F32);
        assert_eq!(f_mixed.tensor("w").unwrap().to_vec::<f32>().unwrap(), [4.0, 6.0]);
    }

    #[test]
    fn fuse_bn_option_folds_conv_bn_cleanly() {
        let dir = TestDir::new("soup-fuse");
        let meta = detect_meta("n", &["a"]);
        let build = |seed: u64| {
            let mut rng = Rng::seed(seed);
            Sequential::new().push_named("stem", ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut rng))
        };
        let m1 = build(1);
        let m2 = build(2);
        let p1 = dir.join("m1.folo");
        let p2 = dir.join("m2.folo");
        save_weights(&p1, &meta, &m1).unwrap();
        save_weights(&p2, &meta, &m2).unwrap();

        let out_unfused = dir.join("unfused.folo");
        let s_unfused =
            soup_files(&[(p1.clone(), 1.0), (p2.clone(), 1.0)], &out_unfused, &SoupOptions::default())
                .unwrap();
        assert!(!s_unfused.fused);
        let f_unfused = ModelFile::open(&out_unfused).unwrap();
        assert!(!f_unfused.metadata().fused);
        assert!(f_unfused.info("stem.bn.weight").is_some());

        let out_fused = dir.join("fused.folo");
        let s_fused =
            soup_files(&[(p1, 1.0), (p2, 1.0)], &out_fused, &SoupOptions { use_ema: true, fuse_bn: true })
                .unwrap();
        assert!(s_fused.fused);
        assert!(s_fused.tensors_written < s_unfused.tensors_written);
        let f_fused = ModelFile::open(&out_fused).unwrap();
        assert!(f_fused.metadata().fused);
        assert!(f_fused.info("stem.conv.weight").is_some());
        assert!(f_fused.info("stem.conv.bias").is_some());
        assert!(f_fused.info("stem.bn.weight").is_none());
    }

    #[test]
    fn rejects_invalid_inputs_weights_metadata_shapes_quant_and_lut() {
        let dir = TestDir::new("soup-errors");
        let meta = detect_meta("n", &["cat", "dog"]);
        let a_path = dir.join("a.folo");
        let b_path = dir.join("b.folo");
        let net = SimpleNet::new(vec![1.0; 4], vec![0.0; 2], 1);
        save_weights(&a_path, &meta, &net).unwrap();
        save_weights(&b_path, &meta, &net).unwrap();
        let out = dir.join("out.folo");

        // < 2 inputs.
        let err = soup_files(&[(a_path.clone(), 1.0)], &out, &SoupOptions::default()).unwrap_err();
        assert!(err.to_string().contains("at least 2"), "{err}");

        // Non-positive / NaN / Inf weights.
        for bad_w in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let err =
                soup_files(&[(a_path.clone(), 1.0), (b_path.clone(), bad_w)], &out, &SoupOptions::default())
                    .unwrap_err();
            assert!(err.to_string().contains("finite and > 0"), "{bad_w}: {err}");
        }

        // Mismatched classes.
        let diff_cls = dir.join("diff_cls.folo");
        save_weights(&diff_cls, &detect_meta("n", &["cat", "bird"]), &net).unwrap();
        let err =
            soup_files(&[(a_path.clone(), 1.0), (diff_cls, 1.0)], &out, &SoupOptions::default()).unwrap_err();
        assert!(err.to_string().contains("class"), "{err}");

        // Mismatched config / scale.
        let diff_cfg = dir.join("diff_cfg.folo");
        save_weights(&diff_cfg, &detect_meta("s", &["cat", "dog"]), &net).unwrap();
        let err =
            soup_files(&[(a_path.clone(), 1.0), (diff_cfg, 1.0)], &out, &SoupOptions::default()).unwrap_err();
        assert!(err.to_string().contains("architectures") || err.to_string().contains("config"), "{err}");

        // Mismatched fused vs unfused.
        let fused_path = dir.join("fused.folo");
        let mut m_fused = meta.clone();
        m_fused.fused = true;
        save_weights(&fused_path, &m_fused, &net).unwrap();
        let err = soup_files(&[(a_path.clone(), 1.0), (fused_path, 1.0)], &out, &SoupOptions::default())
            .unwrap_err();
        assert!(err.to_string().contains("fused"), "{err}");

        // Mismatched shapes.
        let diff_shape = dir.join("diff_shape.folo");
        let wide_tensors = vec![
            ("layer.weight".into(), Tensor::zeros([3, 2])),
            ("layer.bias".into(), Tensor::zeros([2])),
            (
                "layer.num_batches_tracked".into(),
                Tensor::from_vec(vec![1i64], folo_core::Shape::scalar()).unwrap(),
            ),
        ];
        safetensors::write_file(&diff_shape, Some(&meta.to_map()), &wide_tensors).unwrap();
        let err = soup_files(&[(a_path.clone(), 1.0), (diff_shape, 1.0)], &out, &SoupOptions::default())
            .unwrap_err();
        assert!(err.to_string().contains("shape mismatch"), "{err}");

        // Quantized (folo.quant).
        let quant_path = dir.join("quant.folo");
        let mut m_quant = meta.clone();
        m_quant.extra.insert("folo.quant".into(), "{}".into());
        save_weights(&quant_path, &m_quant, &net).unwrap();
        let err = soup_files(&[(a_path.clone(), 1.0), (quant_path, 1.0)], &out, &SoupOptions::default())
            .unwrap_err();
        assert!(err.to_string().contains("quantized"), "{err}");

        // LUT1-packed file.
        let lut_path = dir.join("lut.folo");
        let mut m_lut = meta.clone();
        m_lut.fused = true;
        m_lut.dtype = FloatDType::F16;
        let mut h: BTreeMap<String, String> = m_lut.to_map();
        h.insert("folo.packing".into(), "lut1".into());
        // Minimal valid 4-bit LUT1 block (2x3, group=3, no escape).
        let mut block = vec![4u8, 0, 3, 0];
        for d in [2u32, 3, 0, 0] {
            block.extend_from_slice(&d.to_le_bytes());
        }
        for i in 0..16 {
            block.extend_from_slice(&f16::from_f32(i as f32 * 0.1 - 0.5).to_le_bytes());
        }
        for s in [0.5f32, 1.0] {
            block.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        block.extend([0u8; 3]); // 6 * 4 bits = 24 bits = 3 bytes
        let n = block.len();
        safetensors::write_file(
            &lut_path,
            Some(&h),
            &[
                ("layer.bias".into(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()),
                ("layer.weight".into(), Tensor::from_vec(block, [n]).unwrap()),
            ],
        )
        .unwrap();
        assert!(ModelFile::open(&lut_path).unwrap().is_packed());
        let err = soup_files(&[(lut_path, 1.0), (a_path, 1.0)], &out, &SoupOptions::default()).unwrap_err();
        assert!(err.to_string().contains("LUT-packed"), "{err}");
        assert!(!out.exists(), "failed soup must not write output");
    }
}
