//! [`FoloFile`] and [`ModelFile`]: opened `.folo` files, their namespaces, and the loading rules of
//! docs/FORMAT.md.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use folo_core::{DType, Tensor};
use rayon::prelude::*;

use super::checkpoint::{self, CheckpointMeta};
use super::ensure_err;
use super::meta::{FileKind, Metadata};
use super::safetensors::{Container, FileDType, TensorInfo, decode};
use super::task::{CustomMetadata, FileMetadata, TaskKind};
use crate::copy::copy_each;
use crate::module::Module;
use crate::{Error, Result};

/// Fewer packed bytes than this are validated on the calling thread: waking the pool would cost more.
pub(super) const PAR_VALIDATE_BYTES: usize = 2 << 20;

/// Tensor namespace, decided by the first dotted segment (docs/FORMAT.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Namespace {
    /// Model parameters and buffers.
    Model,
    /// `ema.*`.
    Ema,
    /// `optim.*`.
    Optim,
    /// `sched.*`.
    Sched,
    /// `distill_adapter.*`: training-only distillation adapter parameters (checkpoints only).
    DistillAdapter,
    /// `aux_head.*`: training-only auxiliary backbone supervision head parameters and buffers (checkpoints only).
    AuxHead,
    /// `lora.*`: factors and frozen base weights of a low-rank fine-tuning run (checkpoints only).
    Lora,
    /// Top-level `__*`, reserved (ignored with a warning).
    Reserved,
}

impl Namespace {
    /// The namespace of `name`.
    pub fn of(name: &str) -> Self {
        match name.split('.').next().unwrap_or("") {
            s if s.starts_with("__") => Self::Reserved,
            "ema" => Self::Ema,
            "optim" => Self::Optim,
            "sched" => Self::Sched,
            "distill_adapter" => Self::DistillAdapter,
            "aux_head" => Self::AuxHead,
            "lora" => Self::Lora,
            _ => Self::Model,
        }
    }
}

/// Why loading needs the tensors (docs/FORMAT.md loading rule 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// Inference or export: EMA weights if present, else model namespace. Fused files allowed.
    Inference,
    /// Training (resume or fine-tune): model namespace. Fused files refused.
    Training,
}

/// Options for [`ModelFile::load`] and [`FoloFile::load`].
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Strict (default) vs partial (transfer) loading.
    pub strict: bool,
    /// Which tensors to load.
    pub purpose: Purpose,
    /// Target model's class list, if known.
    pub classes: Option<Vec<String>>,
    /// Predicate identifying classification output layers (defaults to [`is_class_output`]).
    pub class_output: fn(&str) -> bool,
}

impl LoadOptions {
    /// Strict loading for `purpose`.
    pub fn strict(purpose: Purpose) -> Self {
        Self { strict: true, purpose, classes: None, class_output: is_class_output }
    }

    /// Partial (transfer) loading for `purpose`.
    pub fn partial(purpose: Purpose) -> Self {
        Self { strict: false, ..Self::strict(purpose) }
    }

    /// Set the target model's class list.
    pub fn with_classes(mut self, classes: Vec<String>) -> Self {
        self.classes = Some(classes);
        self
    }
}

/// Class-dependent output layers for v1 and v2 (`o2m` and `o2o`, docs/MODEL.md §5/§6.6/§11).
pub fn is_class_output(name: &str) -> bool {
    let mut p = name.split('.');
    let mut n = || p.next().unwrap_or("");
    let segs = [n(), n(), n(), n(), n(), n()];
    !name.ends_with('.')
        && p.next().is_none()
        && matches!(
            segs,
            ["head", "cls", "p3" | "p4" | "p5", "out", "weight" | "bias", ""]
                | ["head", "fdr", "cls_delta", "weight" | "bias", "", ""]
                | ["head", "sparse", "delta_cls", "weight" | "bias", "", ""]
                | ["head", "o2o", "cls", "p3" | "p4" | "p5", "out", "weight" | "bias"]
                | ["head", "o2o", "p3" | "p4" | "p5", "cls", "out", "weight" | "bias"]
                | ["head", "o2o", "p3" | "p4" | "p5", "suppress", "alpha_raw", ""]
        )
}

/// Where loaded tensors came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The model namespace.
    Model,
    /// The EMA namespace (prefix stripped).
    Ema,
}

impl Source {
    /// `"model"` or `"ema"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Ema => "ema",
        }
    }
}

/// Why a tensor was skipped (partial loading).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    /// Not in the target model.
    NotInModel,
    /// Same name, different shape.
    ShapeMismatch {
        /// Shape in the file.
        file: Vec<usize>,
        /// Shape in the model.
        model: Vec<usize>,
    },
    /// Incompatible dtype (only identical dtypes and `F16 → F32` convert).
    DTypeMismatch {
        /// Dtype in the file.
        file: &'static str,
        /// Dtype in the model.
        model: DType,
    },
    /// Classification output layer skipped because class lists differ.
    ClassMismatch,
    /// Bias of a classification output whose weight was not loaded, when a transfer matches classes by name.
    BiasWithoutWeight,
}

/// A file tensor that was not loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    /// Model name (EMA prefix stripped).
    pub name: String,
    /// Why.
    pub reason: SkipReason,
}

/// Report returned by [`ModelFile::load`] and [`FoloFile::load`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadReport {
    /// Source namespace read.
    pub source: Source,
    /// Loaded tensors in canonical order.
    pub loaded: Vec<String>,
    /// Unloaded file tensors, sorted by name.
    pub skipped: Vec<Skipped>,
    /// Unfilled model tensors in canonical order.
    pub missing: Vec<String>,
}

enum Bytes {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// An opened, validated `.folo` file for any task (tensors decoded on demand; drop before replacing on Windows).
pub struct FoloFile {
    bytes: Bytes,
    container: Container,
    packed: Vec<Option<super::lut::Packed>>,
    meta: FileMetadata,
    index: HashMap<String, usize>,
    warnings: Vec<String>,
    checkpoint: Option<CheckpointMeta>,
}

pub(crate) fn valid_segments(name: &str) -> bool {
    !name.is_empty() && !name.split('.').any(str::is_empty)
}

pub(crate) fn validate_model_tensor_name(name: &str) -> Result<()> {
    ensure_err!(
        Namespace::of(name) == Namespace::Model && valid_segments(name),
        Invalid,
        "invalid model tensor name `{name}` (must not be empty, have empty segments, or use reserved prefix `ema.`, `optim.`, `sched.`, `distill_adapter.`, `aux_head.`, or `__`)"
    );
    Ok(())
}

impl FoloFile {
    /// Open `path`, memory-mapping it (falling back to reading into memory).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_inner(path.as_ref(), false)
    }

    fn open_inner(path: &Path, detect_only: bool) -> Result<Self> {
        let f = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
        Self::from_open_file(f, path, detect_only)
    }

    fn from_open_file(mut f: std::fs::File, path: &Path, detect_only: bool) -> Result<Self> {
        use std::io::{Read, Seek};
        // SAFETY: read-only private mapping; FOLO writers replace atomically via rename.
        let bytes = match unsafe { memmap2::Mmap::map(&f) } {
            Ok(m) => Bytes::Mapped(m),
            Err(_) => {
                let mut data = Vec::new();
                f.rewind().and_then(|()| f.read_to_end(&mut data)).map_err(|e| Error::io(path, e))?;
                Bytes::Owned(data)
            }
        };
        Self::from_parts(bytes, None, detect_only)
    }

    /// Parse an in-memory file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_parts(Bytes::Owned(bytes), None, false)
    }

    /// Import a plain safetensors file with caller-supplied `weights` metadata.
    pub fn import(bytes: Vec<u8>, meta: FileMetadata) -> Result<Self> {
        meta.validate()?;
        ensure_err!(
            meta.kind() == FileKind::Weights,
            Metadata,
            "import produces a weights file; folo.kind must be `weights`"
        );
        Self::from_parts(Bytes::Owned(bytes), Some(meta), false)
    }

    fn from_parts(bytes: Bytes, imported: Option<FileMetadata>, detect_only: bool) -> Result<Self> {
        let mut container = Container::parse(&bytes)?;
        let packed = super::lut::prepare(&mut container, &bytes, imported.is_some())?;
        let meta = match imported {
            Some(m) => m,
            None => {
                let empty = BTreeMap::new();
                let raw = container.metadata.as_ref().unwrap_or(&empty);
                if detect_only {
                    FileMetadata::Detect(Metadata::from_map(raw)?)
                } else {
                    FileMetadata::from_map(raw)?
                }
            }
        };
        let check_float_dtype = |t: &TensorInfo| -> Result<()> {
            ensure_err!(
                !t.dtype.to_core().is_some_and(DType::is_float)
                    || t.dtype.to_core() == Some(meta.dtype().core()),
                Metadata,
                "tensor `{}` is {}, but folo.dtype is {}",
                t.name,
                t.dtype.as_str(),
                meta.dtype().as_str()
            );
            Ok(())
        };
        let (mut warnings, mut non_model) = (Vec::new(), Vec::new());
        let mut index = HashMap::with_capacity(container.tensors.len());
        for (i, t) in container.tensors.iter().enumerate() {
            let ns = Namespace::of(&t.name);
            let is_weights = meta.kind() == FileKind::Weights;
            match ns {
                Namespace::Reserved => warnings.push(format!("ignoring reserved tensor `{}`", t.name)),
                Namespace::Model => {
                    ensure_err!(valid_segments(&t.name), Metadata, "invalid tensor name `{}`", t.name);
                    check_float_dtype(t)?;
                }
                Namespace::Optim | Namespace::Sched => {
                    ensure_err!(t.name.contains('.'), Metadata, "invalid tensor name `{}`", t.name);
                    if is_weights {
                        non_model.push(t.name.as_str());
                    }
                }
                Namespace::Ema | Namespace::DistillAdapter | Namespace::AuxHead | Namespace::Lora => {
                    ensure_err!(
                        t.name.contains('.') && valid_segments(&t.name),
                        Metadata,
                        "invalid tensor name `{}`",
                        t.name
                    );
                    if ns == Namespace::Ema {
                        if is_weights {
                            if meta.fused() || t.name.starts_with("ema.__") {
                                non_model.push(t.name.as_str());
                            } else {
                                check_float_dtype(t)?;
                            }
                        }
                    } else {
                        let ns_label = t.name.split('.').next().unwrap_or_default();
                        ensure_err!(
                            t.dtype.to_core() == Some(DType::F32),
                            Metadata,
                            "{ns_label} tensor `{}` is {}, expected F32",
                            t.name,
                            t.dtype.as_str()
                        );
                        if is_weights {
                            non_model.push(t.name.as_str());
                        }
                    }
                }
            }
            index.insert(t.name.clone(), i);
        }
        ensure_err!(
            non_model.is_empty(),
            Metadata,
            "a weights file holds only the model namespace (and optional unfused ema. weights), but it has {}",
            non_model.join(", ")
        );
        let mut file = Self { bytes, container, packed, meta, index, warnings, checkpoint: None };
        if file.meta.kind() == FileKind::Checkpoint {
            file.checkpoint = Some(checkpoint::validate(&file)?);
        } else if file.has_ema() {
            checkpoint::validate_ema_coverage(&file)?;
        }
        Ok(file)
    }

    /// Task-agnostic metadata (`Detect` or `Custom`).
    pub fn file_metadata(&self) -> &FileMetadata {
        &self.meta
    }

    /// Raw bytes of the opened `.folo` container (for integrity or known-checkpoint digest checks).
    pub fn raw_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// CRC-32 of the file's data section as it is now. It reads all of it, and the header is not part of it.
    pub fn data_crc32(&self) -> u32 {
        crc32fast::hash(self.container.data_section(&self.bytes))
    }

    /// CRC-32 of the averaged weights and their counter (`ema.*`), in the order of the file. `None` if it has none.
    pub fn ema_crc32(&self) -> Option<u32> {
        let (data, mut crc) = (self.container.data_section(&self.bytes), crc32fast::Hasher::new());
        let mut ema: Vec<_> = self.container.tensors.iter().filter(|t| t.name.starts_with("ema.")).collect();
        ema.sort_by_key(|t| t.offsets);
        ema.iter().for_each(|t| crc.update(&data[t.offsets.0..t.offsets.1]));
        (!ema.is_empty()).then(|| crc.finalize())
    }

    /// The file's task (`TaskKind::Detect` for detection models).
    pub fn task(&self) -> TaskKind {
        self.meta.task()
    }

    /// Detection metadata, if this is a detection file.
    pub fn as_detect_metadata(&self) -> Option<&Metadata> {
        self.meta.as_detect()
    }

    /// Custom task metadata, if this is a non-detection file.
    pub fn as_custom_metadata(&self) -> Option<&CustomMetadata> {
        self.meta.as_custom()
    }

    /// Convert into a detection [`ModelFile`], rejecting non-detection files with `Error::Metadata`.
    pub fn into_model_file(self) -> Result<ModelFile> {
        match &self.meta {
            FileMetadata::Detect(_) => Ok(ModelFile(self)),
            FileMetadata::Custom(c) => Err(Error::Metadata(format!(
                "folo.task is `{}`, not a detection model; open it with FoloFile instead of ModelFile",
                c.task
            ))),
        }
    }

    /// Parsed checkpoint contracts (`None` for a weights file).
    pub fn checkpoint(&self) -> Option<&CheckpointMeta> {
        self.checkpoint.as_ref()
    }

    /// Warnings from opening (ignored reserved tensors).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Logical tensors in header order. Packed tensors retain their physical byte offsets.
    pub fn tensor_infos(&self) -> &[TensorInfo] {
        &self.container.tensors
    }

    /// Logical dtype and shape of `name`, with its physical byte offsets.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.container.tensors[i])
    }

    /// Full names in namespace `ns`, sorted.
    pub fn names(&self, ns: Namespace) -> Vec<&str> {
        let mut v: Vec<&str> = self
            .container
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .filter(|n| Namespace::of(n) == ns)
            .collect();
        v.sort_unstable();
        v
    }

    /// True if the file has `ema.*` model tensors.
    pub fn has_ema(&self) -> bool {
        self.container.tensors.iter().any(|t| t.name.starts_with("ema.") && !t.name.starts_with("ema.__"))
    }

    /// True if the file stores LUT-packed detector weights (`folo.packing`).
    pub fn is_packed(&self) -> bool {
        !self.packed.is_empty()
    }

    pub(super) fn raw_tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let &i =
            self.index.get(name).ok_or_else(|| Error::Load(format!("the file has no tensor `{name}`")))?;
        let info = &self.container.tensors[i];
        Ok((info, self.container.data(&self.bytes, info)))
    }

    /// Decode a tensor (CPU).
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let &i =
            self.index.get(name).ok_or_else(|| Error::Load(format!("the file has no tensor `{name}`")))?;
        self.tensor_at(i)
    }

    fn tensor_at(&self, i: usize) -> Result<Tensor> {
        let info = &self.container.tensors[i];
        let data = self.container.data(&self.bytes, info);
        match self.packed.get(i) {
            Some(Some(block)) => block.decode(info, data),
            _ => decode(info, data),
        }
    }

    pub(crate) fn counter(&self, name: &str) -> Result<u64> {
        let info = self.info(name).ok_or_else(|| Error::Metadata(format!("checkpoint has no `{name}`")))?;
        ensure_err!(
            info.dtype == FileDType::I64 && info.shape.is_empty(),
            Metadata,
            "`{name}` must be a scalar I64"
        );
        let v = self.tensor(name)?.item::<i64>()?;
        u64::try_from(v).map_err(|_| Error::Metadata(format!("`{name}` is negative ({v})")))
    }

    pub(crate) fn source_names(&self, source: Source) -> Vec<(String, &str)> {
        let mut out: Vec<(String, &str)> = match source {
            Source::Model => self.names(Namespace::Model).into_iter().map(|n| (n.to_string(), n)).collect(),
            Source::Ema => {
                let mut ema_entries: Vec<(String, &str)> = self
                    .names(Namespace::Ema)
                    .into_iter()
                    .filter(|n| !n.starts_with("ema.__"))
                    .map(|n| (n["ema.".len()..].to_string(), n))
                    .collect();
                // Non-floating buffers (e.g. U32/I64 index buffers) are not tracked by ModelEma;
                // carry them from the live model namespace for inference and export.
                for n in self.names(Namespace::Model) {
                    if self.info(n).is_some_and(|i| !i.dtype.to_core().is_some_and(DType::is_float))
                        && !self.index.contains_key(&format!("ema.{n}"))
                    {
                        ema_entries.push((n.to_string(), n));
                    }
                }
                ema_entries
            }
        };
        out.sort();
        out
    }

    /// Load the file into `model` under `no_grad` following docs/FORMAT.md's loading rules.
    pub fn load(&self, model: &dyn Module, opts: &LoadOptions) -> Result<LoadReport> {
        ensure_err!(
            !(self.meta.fused() && opts.purpose == Purpose::Training),
            Load,
            "this file has fused Conv+BN weights (folo.fused = \"true\"), which can only be loaded for \
             inference; load an unfused weights file or a checkpoint to train"
        );
        let source =
            if opts.purpose == Purpose::Inference && self.has_ema() { Source::Ema } else { Source::Model };
        let file_names = self.source_names(source);
        let by_name: HashMap<&str, &str> = file_names.iter().map(|(m, f)| (m.as_str(), *f)).collect();
        let classes_differ = match (&self.meta, &opts.classes) {
            (FileMetadata::Detect(m), Some(c)) if *c != m.classes => {
                ensure_err!(
                    !opts.strict,
                    Load,
                    "the file's classes {:?} differ from the model's {c:?}; use partial loading (strict: false) to \
                     transfer the other weights",
                    m.classes
                );
                true
            }
            (FileMetadata::Custom(c), Some(_)) => {
                return Err(Error::Load(format!(
                    "class-list checking is only valid for detection files, but this file has folo.task = `{}`",
                    c.task
                )));
            }
            _ => false,
        };

        let targets = model.named_tensors();
        let (mut model_names, mut plan, mut skipped, mut absent, mut problems) =
            (HashSet::with_capacity(targets.len()), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in &targets {
            model_names.insert(t.name.as_str());
            let Some(&fname) = by_name.get(t.name.as_str()) else {
                absent.push(t.name.clone());
                continue;
            };
            let i = self.index[fname];
            let info = &self.container.tensors[i];
            let reason = if !opts.strict && classes_differ && (opts.class_output)(&t.name) {
                Some(SkipReason::ClassMismatch)
            } else if info.shape != t.tensor.dims() {
                Some(SkipReason::ShapeMismatch { file: info.shape.clone(), model: t.tensor.dims().to_vec() })
            } else if !(info.dtype.to_core() == Some(t.tensor.dtype())
                || (info.dtype == FileDType::F16 && t.tensor.dtype() == DType::F32))
            {
                Some(SkipReason::DTypeMismatch { file: info.dtype.as_str(), model: t.tensor.dtype() })
            } else {
                None
            };
            match reason {
                None => plan.push((&t.tensor, t.name.as_str(), i, None)),
                Some(r) => {
                    if opts.strict {
                        problems.push(describe(&t.name, &r));
                    }
                    skipped.push(Skipped { name: t.name.clone(), reason: r });
                }
            }
        }
        for (m, _) in &file_names {
            if !model_names.contains(m.as_str()) {
                if opts.strict {
                    problems.push(format!("unexpected `{m}` (not in the model)"));
                }
                skipped.push(Skipped { name: m.clone(), reason: SkipReason::NotInModel });
            }
        }
        if opts.strict {
            problems.extend(absent.iter().map(|n| format!("missing `{n}`")));
            ensure_err!(problems.is_empty(), Load, "strict load failed: {}", problems.join("; "));
        }
        // A malformed late block must fail before changing earlier parameters.
        // Visit only selected weights, without retaining a second decoded model.
        if !self.packed.is_empty() {
            let data = |i: usize| self.container.data(&self.bytes, &self.container.tensors[i]);
            let validate = |&(_, _, i, _): &(_, _, usize, _)| {
                self.packed[i].as_ref().map_or(Ok(None), |block| block.validate(data(i)))
            };
            let packed = plan.iter().filter(|p| self.packed[p.2].is_some()).map(|p| data(p.2).len());
            // On a fresh mapping this is also the first read of every page.
            let checked: Vec<_> = if packed.sum::<usize>() >= PAR_VALIDATE_BYTES {
                folo_core::cpu::in_pool(|| plan.par_iter().map(validate).collect())
            } else {
                plan.iter().map(validate).collect()
            };
            for (item, checked) in plan.iter_mut().zip(checked) {
                item.3 = checked?;
            }
        }
        copy_each(
            &plan,
            |&(dst, ..)| (dst, None),
            |&(_, _, i, ref checked), host| {
                if let Some(block) = checked
                    && host.dtype() == DType::F32
                    && host.is_contiguous()
                {
                    host.update_f32(|values| block.expand(values))?;
                    return Ok(true);
                }
                self.try_load_dense(i, host)
            },
            |&(dst, _, i, ref checked)| {
                let value = match checked {
                    Some(block) => block.tensor(&self.container.tensors[i])?,
                    None => self.tensor_at(i)?,
                };
                Ok(value.to_dtype(dst.dtype())?)
            },
        )?;
        let loaded: Vec<String> = plan.iter().map(|&(_, name, ..)| name.to_string()).collect();
        skipped.sort_by(|a, b| a.name.cmp(&b.name));
        let done: HashSet<&str> = loaded.iter().map(String::as_str).collect();
        let missing =
            targets.iter().filter(|t| !done.contains(t.name.as_str())).map(|t| t.name.clone()).collect();
        Ok(LoadReport { source, loaded, skipped, missing })
    }

    fn try_load_dense(&self, i: usize, dst: &Tensor) -> Result<bool> {
        // A packed block that needs scalar decoding also has no checked fast path.
        // Its logical dtype is F16, but its physical bytes are still LUT1 codes.
        if cfg!(target_endian = "big") || matches!(self.packed.get(i), Some(Some(_))) {
            return Ok(false);
        }
        let info = &self.container.tensors[i];
        let Some(dtype) = info.dtype.to_core() else { return Ok(false) };
        Ok(dst.try_copy_from_float_bytes(self.container.data(&self.bytes, info), dtype)?)
    }
}

macro_rules! delegate_folo {
    ($( $(#[$attr:meta])* pub fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty; )*) => {
        $(
            $(#[$attr])*
            pub fn $name(&self $(, $arg: $ty)*) -> $ret {
                self.0.$name($($arg),*)
            }
        )*
    };
}

/// An opened, validated detection `.folo` file (tensors decoded on demand; drop before replacing on Windows).
pub struct ModelFile(pub(super) FoloFile);

impl ModelFile {
    /// Open `path`, memory-mapping it (falling back to reading into memory).
    ///
    /// Rejects non-detection `.folo` files (`folo.task != "detect"`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        FoloFile::open_inner(path.as_ref(), true)?.into_model_file()
    }

    /// Open a detection file from the same handle used to inspect its header.
    /// Reads from the beginning and uses `path` only for diagnostics.
    pub fn from_open_file(file: std::fs::File, path: &Path) -> Result<Self> {
        FoloFile::from_open_file(file, path, true)?.into_model_file()
    }

    /// Parse an in-memory detection `.folo` file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        FoloFile::from_parts(Bytes::Owned(bytes), None, true)?.into_model_file()
    }

    /// Import a plain safetensors file with caller-supplied detection `weights` metadata.
    pub fn import(bytes: Vec<u8>, meta: Metadata) -> Result<Self> {
        FoloFile::import(bytes, FileMetadata::Detect(meta))?.into_model_file()
    }

    /// Borrow the underlying task-agnostic [`FoloFile`].
    pub fn as_folo_file(&self) -> &FoloFile {
        &self.0
    }

    /// Unwrap into the underlying [`FoloFile`].
    pub fn into_folo_file(self) -> FoloFile {
        self.0
    }

    /// The detection metadata.
    pub fn metadata(&self) -> &Metadata {
        self.0.as_detect_metadata().expect("ModelFile always wraps Detect metadata")
    }

    /// Copy this detection file with edits to its raw metadata only. Preserves all physical
    /// tensor descriptors and bytes, including LUT packing, EMA and training state. The caller
    /// must keep metadata consistent with the original tensors.
    pub fn write_with_metadata_edits(
        &self,
        writer: &mut dyn std::io::Write,
        edit: impl FnOnce(&mut BTreeMap<String, String>),
    ) -> Result<()> {
        self.0.container.write_with_metadata_edits(self.raw_bytes(), writer, self.metadata(), edit)
    }

    delegate_folo! {
        /// Parsed checkpoint contracts (`None` for a weights file).
        pub fn checkpoint(&self) -> Option<&CheckpointMeta>;
        /// Raw bytes of the opened `.folo` container.
        pub fn raw_bytes(&self) -> &[u8];
        /// CRC-32 of the file's data section as it is now. It reads all of it, and the header is not part of it.
        pub fn data_crc32(&self) -> u32;
        /// CRC-32 of the averaged weights and their counter (`ema.*`), in the order of the file. `None` if it has none.
        pub fn ema_crc32(&self) -> Option<u32>;
        /// Warnings from opening (ignored reserved tensors).
        pub fn warnings(&self) -> &[String];
        /// Logical tensors in header order. Packed tensors retain their physical byte offsets.
        pub fn tensor_infos(&self) -> &[TensorInfo];
        /// Logical dtype and shape of `name`, with its physical byte offsets.
        pub fn info(&self, name: &str) -> Option<&TensorInfo>;
        /// Full names in namespace `ns`, sorted.
        pub fn names(&self, ns: Namespace) -> Vec<&str>;
        /// True if the file has `ema.*` model tensors.
        pub fn has_ema(&self) -> bool;
        /// True if the file stores LUT-packed detector weights (`folo.packing`).
        pub fn is_packed(&self) -> bool;
        /// Decode a tensor (CPU).
        pub fn tensor(&self, name: &str) -> Result<Tensor>;
        /// Load the file into `model` under `no_grad` following docs/FORMAT.md's loading rules.
        pub fn load(&self, model: &dyn Module, opts: &LoadOptions) -> Result<LoadReport>;
    }
}

fn describe(name: &str, r: &SkipReason) -> String {
    match r {
        SkipReason::ShapeMismatch { file, model } => {
            format!("`{name}` has shape {file:?} in the file, {model:?} in the model")
        }
        SkipReason::DTypeMismatch { file, model } => {
            format!("`{name}` is {file} in the file, {model} in the model")
        }
        SkipReason::ClassMismatch => format!("`{name}` depends on the class list"),
        SkipReason::BiasWithoutWeight => format!("the weight of `{name}` was not loaded"),
        SkipReason::NotInModel => format!("unexpected `{name}`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for (n, want) in [
            ("backbone.stem.conv.weight", Namespace::Model),
            ("ema.backbone.stem.conv.weight", Namespace::Ema),
            ("optim.__step", Namespace::Optim),
            ("sched.__step", Namespace::Sched),
            ("distill_adapter.cwd.p3.weight", Namespace::DistillAdapter),
            ("aux_head.box.p3.conv0.conv.weight", Namespace::AuxHead),
            ("lora.backbone.stem.conv.lora_a", Namespace::Lora),
            ("__future", Namespace::Reserved),
            ("emax.w", Namespace::Model),
        ] {
            assert_eq!(Namespace::of(n), want);
        }
        for ok in [
            "head.cls.p3.out.weight",
            "head.fdr.cls_delta.weight",
            "head.fdr.cls_delta.bias",
            "head.sparse.delta_cls.weight",
            "head.sparse.delta_cls.bias",
            "head.o2o.cls.p5.out.bias",
            "head.o2o.p3.cls.out.weight",
            "head.o2o.p4.cls.out.bias",
            "head.o2o.p5.suppress.alpha_raw",
        ] {
            assert!(is_class_output(ok), "{ok}");
        }
        for no in [
            "head.cls.p3.pw1.conv.weight",
            "head.fdr.box_delta.weight",
            "head.fdr.in_proj.weight",
            "head.sparse.delta_box.weight",
            "head.sparse.query_proj.weight",
            "head.o2o.p3.cls.c1.conv.weight",
            "head.o2o.p3.suppress.gate.weight",
            "head.box.p3.out.bias",
            "head.cls.p6.out.bias",
        ] {
            assert!(!is_class_output(no), "{no}");
        }
    }
}
