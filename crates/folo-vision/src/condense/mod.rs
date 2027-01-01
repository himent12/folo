//! Zero-teacher structural model condensation for trained `.folo` detectors.
//!
//! Lets trained FOLO v2 (and compatible v1) checkpoints be slimmed into lighter, faster `.folo`
//! weights files without distillation teachers while preserving valid weights, metadata, immediate
//! inference compatibility, and (when left unfused in `f32`) immediate recovery fine-tuning via
//! `folo train --weights condensed.folo`.

#[cfg(test)]
mod tests;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use folo_core::{DType, f16};
use folo_nn::Module;
use folo_nn::io::{
    FileMetadata, FloatDType, LoadOptions, Metadata, ModelConfig, ModelFile, Namespace, Purpose, SkipReason,
    TEMP_PREFIX, rename_over, write_export_any,
};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::v2::{SPARSE_REFINE_MAX_K, SPARSE_REFINE_MAX_LAYERS, SPARSE_REFINE_MIN_K};
use crate::model::{Detector, quant};

/// Maximum supported `LoopedFdrHead` refinement loop count (matches `FoloV2Config::validate`).
pub const MAX_FDR_LOOPS: usize = 8;

/// Metadata provenance key stamped onto condensed `.folo` weight files.
pub const CONDENSE_META_KEY: &str = "folo.condense";

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Composable, zero-teacher structural condensation and conversion options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CondenseOptions {
    /// Prune outer `SparseQueryRefiner` decoder layers (`0..=current`), preserving `layer0..layer{N-1}`,
    /// multi-scale projections, `out_norm`, and zero-init residual delta heads (FOLO v2 only).
    pub sparse_layers: Option<usize>,
    /// Override `SparseQueryRefiner` top-K candidate proposals (`0` strips `SparseQueryRefiner` completely;
    /// `16..=current` reduces runtime top-K proposals without modifying weights; FOLO v2 only).
    pub sparse_k: Option<usize>,
    /// Reduce `LoopedFdrHead` refinement iterations (`0..=current`; `0` strips `LoopedFdrHead` and its
    /// `fdr_cls_ctx`/`fdr_edge_sample` metadata cleanly, `1..=current` preserves shared FDR weights and
    /// trims `step{N}..step{L-1}`; FOLO v2 only).
    pub fdr_loops: Option<usize>,
    /// Drop the auxiliary `o2o` (`PeakSuppress` / dual-head) branch and switch `folo.config.head` to `"o2m"`.
    pub drop_o2o: bool,
    /// Fold `Conv+BN` (and FOLO v2 `WsQARepConv3x3`) training branches into compact fused inference weights.
    pub fuse_bn: bool,
    /// Convert floating-point weights to `DType::F16` or `DType::F32` (`None` preserves the source dtype).
    pub dtype: Option<DType>,
}

impl CondenseOptions {
    /// Returns `true` when no condensation or conversion operation has been requested.
    pub fn is_empty(&self) -> bool {
        self.sparse_layers.is_none()
            && self.sparse_k.is_none()
            && self.fdr_loops.is_none()
            && !self.drop_o2o
            && !self.fuse_bn
            && self.dtype.is_none()
    }

    /// Validate option ranges and mutual consistency independently of any input model file.
    pub fn validate(&self) -> Result<()> {
        config_error_if!(
            self.is_empty(),
            "at least one condensation option (sparse_k, sparse_layers, fdr_loops, drop_o2o, fuse_bn, or dtype) must be requested"
        );
        if let Some(dt) = self.dtype {
            config_error_if!(
                !matches!(dt, DType::F32 | DType::F16),
                "condense dtype must be f32 or f16, got {dt}"
            );
        }
        if let Some(k) = self.sparse_k {
            config_error_if!(
                k != 0 && !(SPARSE_REFINE_MIN_K..=SPARSE_REFINE_MAX_K).contains(&k),
                "sparse_k must be 0 or in {SPARSE_REFINE_MIN_K}..={SPARSE_REFINE_MAX_K}, got {k}"
            );
        }
        if let Some(l) = self.sparse_layers {
            config_error_if!(
                l > SPARSE_REFINE_MAX_LAYERS,
                "sparse_layers must be in 0..={SPARSE_REFINE_MAX_LAYERS}, got {l}"
            );
        }
        if self.sparse_k == Some(0) && self.sparse_layers.is_some_and(|l| l > 0) {
            return Err(Error::Config(
                "cannot combine sparse_k = 0 (removing SparseQueryRefiner) with sparse_layers > 0".into(),
            ));
        }
        if let Some(loops) = self.fdr_loops {
            config_error_if!(loops > MAX_FDR_LOOPS, "fdr_loops must be in 0..={MAX_FDR_LOOPS}, got {loops}");
        }
        Ok(())
    }

    fn has_v2_only_options(&self) -> bool {
        self.sparse_layers.is_some() || self.sparse_k.is_some() || self.fdr_loops.is_some()
    }
}

/// Exact parameter, byte, operation, and metadata summary produced by structural condensation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CondenseReport {
    /// Model architecture identifier (`folo.arch`, e.g. `"folo2-n"`).
    pub arch: String,
    /// Learnable parameter count before condensation.
    pub before_params: usize,
    /// Learnable parameter count after condensation.
    pub after_params: usize,
    /// Source `.folo` container size in bytes.
    pub before_bytes: u64,
    /// Condensed `.folo` container size in bytes.
    pub after_bytes: u64,
    /// Whether the condensed output stores fused `Conv+BN` / `WsQARepConv3x3` inference weights.
    pub fused: bool,
    /// Output floating-point dtype (`"f32"` or `"f16"`).
    pub dtype: String,
    /// Ordered list of applied condensation and conversion operations.
    pub operations: Vec<String>,
    /// Embedded calibration table metadata keys stripped from the condensed output.
    pub stripped_tables: Vec<String>,
}

#[derive(Serialize)]
struct CondenseProvenance<'a> {
    operations: &'a [String],
    before_params: usize,
    after_params: usize,
    fused: bool,
    dtype: &'a str,
    stripped_tables: &'a [String],
}

#[derive(Default)]
struct DropSpec {
    drop_all_sparse: bool,
    drop_sparse_layers_from: Option<usize>,
    drop_sparse_iter_gammas_from: Option<usize>,
    drop_all_fdr: bool,
    drop_fdr_steps_from: Option<usize>,
    drop_o2o: bool,
}

impl DropSpec {
    fn allows(&self, name: &str) -> bool {
        if self.drop_all_sparse && name.starts_with("head.sparse.") {
            return true;
        }
        if let Some(from) = self.drop_sparse_layers_from
            && let Some(rest) = name.strip_prefix("head.sparse.")
            && let Some(idx) = parse_indexed_prefix(rest, "layer")
            && idx >= from
        {
            return true;
        }
        if let Some(from) = self.drop_sparse_iter_gammas_from
            && let Some(digits) = name.strip_prefix("head.sparse.iter_gamma")
            && let Some(idx) = parse_ascii_uint(digits)
            && idx >= from
        {
            return true;
        }
        if self.drop_all_fdr && name.starts_with("head.fdr.") {
            return true;
        }
        if let Some(from) = self.drop_fdr_steps_from
            && let Some(rest) = name.strip_prefix("head.fdr.")
            && let Some(idx) = parse_indexed_prefix(rest, "step")
            && idx >= from
        {
            return true;
        }
        self.drop_o2o && name.starts_with("head.o2o.")
    }
}

fn parse_ascii_uint(s: &str) -> Option<usize> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<usize>().ok()).flatten()
}

fn parse_indexed_prefix(rest: &str, prefix: &str) -> Option<usize> {
    let tail = rest.strip_prefix(prefix)?;
    let (digits, _) = tail.split_once('.')?;
    parse_ascii_uint(digits)
}

fn is_buffer_name(name: &str) -> bool {
    name.ends_with(".running_mean")
        || name.ends_with(".running_var")
        || name.ends_with(".num_batches_tracked")
}

fn count_file_params(file: &ModelFile) -> usize {
    file.names(Namespace::Model)
        .into_iter()
        .filter(|name| !is_buffer_name(name))
        .filter_map(|name| file.info(name))
        .map(|info| info.numel())
        .sum()
}

struct CondensePlan {
    target_cfg: ModelConfig,
    target_dtype: FloatDType,
    operations: Vec<String>,
    structural_changed: bool,
    drops: DropSpec,
}

fn plan_condense(file: &ModelFile, opts: &CondenseOptions) -> Result<CondensePlan> {
    opts.validate()?;
    config_error_if!(
        file.is_packed(),
        "cannot condense LUT-packed weights (`folo.packing`); condense requires unpacked floating-point checkpoints or weights"
    );
    let src_meta = file.metadata();
    let src_cfg = &src_meta.config;

    if !src_cfg.is_v2() && opts.has_v2_only_options() {
        return Err(Error::Config(format!(
            "cannot apply FOLO v2 condensation options (sparse_k, sparse_layers, fdr_loops) to v1 model `{}`",
            src_meta.arch
        )));
    }
    if opts.fuse_bn && src_meta.fused {
        return Err(Error::Config(
            "cannot apply fuse_bn: input weights are already fused (`folo.fused = true`)".into(),
        ));
    }

    let mut target_cfg = src_cfg.clone();
    let mut operations = Vec::new();
    let mut structural_changed = false;
    let mut drops = DropSpec::default();

    let src_k = src_cfg.sparse_refine_k.unwrap_or(0) as usize;
    let src_layers = src_cfg.sparse_refine_layers.unwrap_or(0) as usize;

    if let Some(k) = opts.sparse_k {
        config_error_if!(
            src_k == 0,
            "cannot apply sparse_k = {k}: model `{}` has no SparseQueryRefiner (`sparse_refine_k = 0`)",
            src_meta.arch
        );
        config_error_if!(
            k > src_k,
            "cannot increase sparse_k from {src_k} to {k} (must be 0 or in {SPARSE_REFINE_MIN_K}..={src_k})"
        );
        if k == 0 {
            target_cfg.sparse_refine_k = None;
            target_cfg.sparse_refine_layers = None;
            target_cfg.sparse_refine_iter = None;
            drops.drop_all_sparse = true;
            structural_changed = true;
            operations.push(format!("sparse_k:{src_k}->0"));
        } else {
            target_cfg.sparse_refine_k = Some(k as u32);
            if k < src_k {
                structural_changed = true;
                operations.push(format!("sparse_k:{src_k}->{k}"));
            } else {
                operations.push(format!("sparse_k:{k}"));
            }
        }
    }

    if let Some(l) = opts.sparse_layers {
        config_error_if!(
            src_k == 0,
            "cannot apply sparse_layers = {l}: model `{}` has no SparseQueryRefiner (`sparse_refine_k = 0`)",
            src_meta.arch
        );
        config_error_if!(
            l > src_layers,
            "cannot increase sparse_layers from {src_layers} to {l} (must be in 0..={src_layers})"
        );
        if !drops.drop_all_sparse {
            target_cfg.sparse_refine_layers = (l > 0).then_some(l as u32);
            if l < src_layers {
                drops.drop_sparse_layers_from = Some(l);
                let src_sparse_iter = src_cfg.sparse_refine_iter.unwrap_or(false);
                if l < 2 {
                    target_cfg.sparse_refine_iter = None;
                    if src_sparse_iter {
                        drops.drop_sparse_iter_gammas_from = Some(0);
                    }
                } else if src_sparse_iter {
                    drops.drop_sparse_iter_gammas_from = Some(l - 1);
                }
                structural_changed = true;
                operations.push(format!("sparse_layers:{src_layers}->{l}"));
            } else {
                operations.push(format!("sparse_layers:{l}"));
            }
        }
    }

    let src_fdr = src_cfg.fdr_loops.unwrap_or(0) as usize;
    if let Some(loops) = opts.fdr_loops {
        config_error_if!(
            src_fdr == 0,
            "cannot apply fdr_loops = {loops}: model `{}` has no LoopedFdrHead (`fdr_loops = 0`)",
            src_meta.arch
        );
        config_error_if!(
            loops > src_fdr,
            "cannot increase fdr_loops from {src_fdr} to {loops} (must be in 0..={src_fdr})"
        );
        if loops == 0 {
            target_cfg.fdr_loops = None;
            target_cfg.fdr_cls_ctx = None;
            target_cfg.fdr_edge_sample = None;
            drops.drop_all_fdr = true;
            structural_changed = true;
            operations.push(format!("fdr_loops:{src_fdr}->0"));
        } else {
            target_cfg.fdr_loops = Some(loops as u32);
            if loops < src_fdr {
                drops.drop_fdr_steps_from = Some(loops);
                structural_changed = true;
                operations.push(format!("fdr_loops:{src_fdr}->{loops}"));
            } else {
                operations.push(format!("fdr_loops:{loops}"));
            }
        }
    }

    if opts.drop_o2o {
        config_error_if!(
            !src_cfg.has_o2o(),
            "cannot apply drop_o2o: model `{}` has no one-to-one (`o2o`) head branch",
            src_meta.arch
        );
        target_cfg.head = "o2m".into();
        drops.drop_o2o = true;
        structural_changed = true;
        operations.push("drop_o2o".into());
    }

    if opts.fuse_bn {
        operations.push("fuse_bn".into());
    }

    let target_dtype = match opts.dtype {
        Some(DType::F16) => FloatDType::F16,
        Some(DType::F32) => FloatDType::F32,
        None => src_meta.dtype,
        Some(_) => unreachable!("validated above"),
    };
    if opts.dtype.is_some() {
        let from = src_meta.dtype.as_str().to_ascii_lowercase();
        let to = target_dtype.as_str().to_ascii_lowercase();
        if target_dtype != src_meta.dtype {
            operations.push(format!("dtype:{from}->{to}"));
        } else {
            operations.push(format!("dtype:{to}"));
        }
    }

    target_cfg.validate()?;
    Ok(CondensePlan { target_cfg, target_dtype, operations, structural_changed, drops })
}

fn validate_tensors_finite(detector: &Detector, target_dtype: FloatDType) -> Result<()> {
    for nt in detector.named_tensors() {
        if nt.tensor.dtype() == DType::F32 {
            let host = nt.tensor.to_vec::<f32>()?;
            for &v in &host {
                if !v.is_finite() {
                    return Err(folo_nn::Error::Load(format!(
                        "condensed tensor `{}` contains non-finite value ({v})",
                        nt.name
                    ))
                    .into());
                }
                if target_dtype == FloatDType::F16 && !f16::from_f32(v).is_finite() {
                    return Err(Error::Config(format!(
                        "condensed tensor `{}` value ({v}) overflows f16; omit `--dtype f16` or keep `f32`",
                        nt.name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Validate `opts` against `file`'s metadata without allocating target tensors or writing output.
///
/// Lets CLI callers reject model-dependent configuration errors (e.g. v2-only options on a v1 model
/// or `--fuse-bn` on already-fused weights) before creating any output parent directories or staging
/// temporary files.
pub fn validate_model_file(file: &ModelFile, opts: &CondenseOptions) -> Result<()> {
    plan_condense(file, opts).map(|_| ())
}

/// Condense an already-opened detection [`ModelFile`] into an in-memory `.folo` weights container.
///
/// Always emits clean `FileKind::Weights` (preferring `ema.*` weights over live model weights when
/// the input is a training checkpoint, and dropping `ema.*`, `optim.*`, `sched.*`, `aux_head.*`,
/// `distill_adapter.*`, and `folo.quant`). Whenever structural condensation alters the model
/// architecture or runtime head behavior, stale embedded `folo.rank_table`, `folo.edge_table`,
/// `folo.metrics`, and `folo.coco_fit` metadata are stripped as well.
pub fn condense_model_file(file: &ModelFile, opts: &CondenseOptions) -> Result<(Vec<u8>, CondenseReport)> {
    let plan = plan_condense(file, opts)?;
    let src_meta = file.metadata();
    let before_bytes = file.raw_bytes().len() as u64;
    let before_params = count_file_params(file);

    // Build target detector with source fusion layout so every retained tensor loads 1-to-1.
    let mut load_meta = src_meta.for_weights();
    load_meta.config = plan.target_cfg.clone();
    load_meta.fused = src_meta.fused;
    let mut target = Detector::for_strict_load(&load_meta, Purpose::Inference)?;
    let load_report = target.load(file, LoadOptions::partial(Purpose::Inference))?;

    if !load_report.missing.is_empty() {
        let preview: Vec<&str> = load_report.missing.iter().take(5).map(String::as_str).collect();
        return Err(folo_nn::Error::Load(format!(
            "condense failed: missing {} target tensor(s) (e.g. {preview:?})",
            load_report.missing.len()
        ))
        .into());
    }
    for skipped in &load_report.skipped {
        if skipped.reason != SkipReason::NotInModel || !plan.drops.allows(&skipped.name) {
            return Err(folo_nn::Error::Load(format!(
                "condense failed: unexpected skipped tensor `{}` ({:?})",
                skipped.name, skipped.reason
            ))
            .into());
        }
    }

    if opts.fuse_bn {
        target.fuse()?;
    }
    validate_tensors_finite(&target, plan.target_dtype)?;

    let after_params = target.num_parameters();
    let mut out_meta = src_meta.for_weights();
    out_meta.config = plan.target_cfg;
    out_meta.fused = target.is_fused();
    out_meta.dtype = plan.target_dtype;
    for key in [
        quant::META_KEY,
        crate::train::NONFINITE_STREAK_KEY,
        crate::train::WIOU_IOU_MEAN_KEY,
        crate::train::WIOU_IOU_MEAN_O2O_KEY,
    ] {
        out_meta.extra.remove(key);
    }

    // The network is no longer the one that the run trained.
    out_meta.extra.remove(Metadata::START_RECORD);
    let mut stripped_tables = Vec::new();
    if plan.structural_changed {
        out_meta.metrics = None;
        out_meta.created = None;
        for key in [Metadata::RANK_TABLE, Metadata::EDGE_TABLE] {
            if out_meta.extra.remove(key).is_some() {
                stripped_tables.push(key.to_string());
            }
        }
        out_meta.extra.remove(crate::preset::COCO_FIT_META_KEY);
    } else {
        crate::preset::propagate_coco_fit(file, &mut out_meta);
    }

    let dtype_label = plan.target_dtype.as_str().to_ascii_lowercase();
    let provenance = CondenseProvenance {
        operations: &plan.operations,
        before_params,
        after_params,
        fused: out_meta.fused,
        dtype: &dtype_label,
        stripped_tables: &stripped_tables,
    };
    out_meta
        .extra
        .insert(CONDENSE_META_KEY.into(), serde_json::to_string(&provenance).expect("provenance serializes"));

    let tensors: Vec<_> = target.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    let mut out_bytes = Vec::new();
    write_export_any(&mut out_bytes, &FileMetadata::Detect(out_meta), tensors, plan.target_dtype, false)?;
    let after_bytes = out_bytes.len() as u64;

    let report = CondenseReport {
        arch: src_meta.arch.clone(),
        before_params,
        after_params,
        before_bytes,
        after_bytes,
        fused: target.is_fused(),
        dtype: dtype_label,
        operations: plan.operations,
        stripped_tables,
    };
    Ok((out_bytes, report))
}

/// Condense an in-memory `.folo` byte buffer according to `opts`.
pub fn condense_bytes(src_bytes: Vec<u8>, opts: &CondenseOptions) -> Result<(Vec<u8>, CondenseReport)> {
    opts.validate()?;
    let file = ModelFile::from_bytes(src_bytes)?;
    condense_model_file(&file, opts)
}

fn paths_alias(src: &Path, dst: &Path) -> bool {
    if src == dst {
        return true;
    }
    match (std::fs::canonicalize(src), std::fs::canonicalize(dst)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

struct TempCleanup(Option<PathBuf>);

impl Drop for TempCleanup {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn write_bytes_atomic(dst: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
    }
    let dir = dst.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let dst_name = dst.file_name().map(|n| n.to_string_lossy().to_lowercase());
    let (tmp_path, file) = loop {
        let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let name = format!("{TEMP_PREFIX}{}-{n}.tmp", std::process::id());
        if dst_name.as_deref() == Some(name.as_str()) {
            continue;
        }
        let candidate = dir.join(&name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::io(dst, e)),
        }
    };
    let mut guard = TempCleanup(Some(tmp_path.clone()));
    {
        let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
        w.write_all(bytes).map_err(|e| Error::io(dst, e))?;
        let f = w.into_inner().map_err(|e| Error::io(dst, e.into_error()))?;
        f.sync_all().map_err(|e| Error::io(dst, e))?;
    }
    rename_over(&tmp_path, dst).map_err(|e| Error::io(dst, e))?;
    guard.0 = None;
    Ok(())
}

/// Condense a `.folo` detection model file from `src` and write the condensed weights atomically to `dst`.
///
/// Refuses to overwrite `src` (including canonical path aliases).
pub fn condense_file(src: &Path, dst: &Path, opts: &CondenseOptions) -> Result<CondenseReport> {
    opts.validate()?;
    config_error_if!(dst.as_os_str().is_empty() || dst.is_dir(), "destination must be a file path");
    config_error_if!(paths_alias(src, dst), "destination path must differ from the source weights path");

    let file = ModelFile::open(src)?;
    let (bytes, report) = condense_model_file(&file, opts)?;
    drop(file);

    // Re-check after parent creation in case `dst` uses `missing/../src.folo`.
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
    }
    config_error_if!(paths_alias(src, dst), "destination path must differ from the source weights path");

    write_bytes_atomic(dst, &bytes)?;
    Ok(report)
}
