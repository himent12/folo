//! Checkpoints: full training state with docs/FORMAT.md metadata contracts.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::file::{FoloFile, LoadOptions, LoadReport, ModelFile, Namespace, Purpose};
use super::meta::{FileKind, Metadata};
use super::task::FileMetadata;
use super::{ensure_err, parse_json, req_meta, to_json};
use crate::ema::{EmaContract, EmaState};
use crate::module::Module;
use crate::optim::{OptimContract, OptimKind, Optimizer};
use crate::sched::{LrSchedule, SchedContract};
use crate::{Error, Result};

/// Named RNG streams (`folo.rng`): run seed and each stream's exact position.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RngState {
    /// The run seed.
    pub seed: u64,
    /// Stream name (`data`, `augment`, `init`, ...) → generator.
    pub streams: BTreeMap<String, Rng>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RngJson {
    algo: String,
    seed: u64,
    streams: BTreeMap<String, String>,
}

impl RngState {
    /// `folo.rng` JSON: each stream's four state words as 8 little-endian bytes, lowercase hex.
    pub fn to_json(&self) -> String {
        let streams = self
            .streams
            .iter()
            .map(|(k, r)| {
                (
                    k.clone(),
                    r.state().iter().flat_map(|w| w.to_le_bytes()).map(|b| format!("{b:02x}")).collect(),
                )
            })
            .collect();
        to_json(&RngJson { algo: Rng::ALGO.into(), seed: self.seed, streams })
    }

    /// Parse `folo.rng`.
    pub fn from_json(s: &str) -> Result<Self> {
        let bad = |m: String| Error::Metadata(format!("folo.rng: {m}"));
        let j: RngJson = serde_json::from_str(s).map_err(|e| bad(e.to_string()))?;
        ensure_err!(
            j.algo == Rng::ALGO,
            Metadata,
            "folo.rng: generator `{}` is not supported (expected {})",
            j.algo,
            Rng::ALGO
        );
        let mut streams = BTreeMap::new();
        for (name, hex) in j.streams {
            let digits = hex.as_bytes();
            ensure_err!(
                digits.len() == 64 && digits.iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c)),
                Metadata,
                "folo.rng: stream `{name}`: expected 64 lowercase hex digits"
            );
            let words: [u64; 4] = std::array::from_fn(|w| {
                u64::from_le_bytes(std::array::from_fn(|b| {
                    u8::from_str_radix(&hex[16 * w + 2 * b..16 * w + 2 * b + 2], 16).expect("validated")
                }))
            });
            let rng = Rng::from_state(words)
                .ok_or_else(|| bad(format!("stream `{name}` has the all-zero state")))?;
            streams.insert(name, rng);
        }
        Ok(Self { seed: j.seed, streams })
    }
}

/// Early-stopping state (`folo.best`, docs/MODEL.md §8.7).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BestState {
    /// Best epoch, −1 if none yet.
    pub epoch: i64,
    /// Best fitness, `None` while −∞.
    pub fitness: Option<f64>,
}

impl Default for BestState {
    fn default() -> Self {
        Self { epoch: -1, fitness: None }
    }
}

/// Parsed, cross-checked checkpoint metadata.
#[derive(Debug, Clone)]
pub struct CheckpointMeta {
    /// `folo.train` (informational).
    pub train: serde_json::Value,
    /// `folo.optim`.
    pub optim: OptimContract,
    /// `folo.sched`.
    pub sched: SchedContract,
    /// `folo.ema`, when the checkpoint has EMA tensors.
    pub ema: Option<EmaContract>,
    /// `ema.__updates`, when it has EMA.
    pub ema_updates: Option<u64>,
    /// `folo.rng`.
    pub rng: RngState,
    /// `folo.epoch`: completed epochs.
    pub epoch: u64,
    /// `folo.best`.
    pub best: BestState,
}

fn ema_model_names(file: &FoloFile) -> BTreeSet<&str> {
    file.names(Namespace::Ema)
        .into_iter()
        .filter(|n| !n.starts_with("ema.__"))
        .map(|n| &n["ema.".len()..])
        .collect()
}

fn is_lora_factor(name: &str) -> bool {
    name.ends_with(".lora_a") || name.ends_with(".lora_b")
}

pub(crate) fn validate_ema_coverage(file: &FoloFile) -> Result<()> {
    let model: BTreeSet<&str> = file.names(Namespace::Model).into_iter().collect();
    let ema_names = ema_model_names(file);
    // ModelEma tracks every floating model tensor (parameters and floating buffers);
    // non-floating buffers (e.g. U32/I64 index buffers) stay in the model namespace only,
    // though legacy custom EmaState checkpoints that also snapshot non-floating model buffers
    // remain valid as long as every `ema.*` tensor matches a model tensor of identical shape and dtype.
    let tracked: BTreeSet<&str> = model
        .iter()
        .copied()
        .filter(|n| file.info(n).is_some_and(|i| i.dtype.to_core().is_some_and(DType::is_float)))
        .collect();
    let (missing, extra): (Vec<_>, Vec<_>) =
        (tracked.difference(&ema_names).collect(), ema_names.difference(&model).collect());
    ensure_err!(
        missing.is_empty() && extra.is_empty(),
        Metadata,
        "the ema. set must cover the model's floating tensors (and no non-model tensors); missing {missing:?}, unexpected {extra:?}"
    );
    for n in &ema_names {
        let (a, b) = (file.info(n).expect("model"), file.info(&format!("ema.{n}")).expect("ema"));
        ensure_err!(
            a.shape == b.shape,
            Metadata,
            "`ema.{n}` is {:?}, the model tensor is {:?}",
            b.shape,
            a.shape
        );
        ensure_err!(
            a.dtype == b.dtype,
            Metadata,
            "`ema.{n}` is {}, the model tensor is {}",
            b.dtype.as_str(),
            a.dtype.as_str()
        );
    }
    Ok(())
}

pub(crate) fn validate(file: &FoloFile) -> Result<CheckpointMeta> {
    let meta = file.file_metadata();
    ensure_err!(
        !meta.fused(),
        Metadata,
        "a checkpoint cannot be fused (folo.fused = \"true\" is inference-only)"
    );
    let req = |k| req_meta(meta.extra(), k, "checkpoint is missing ");
    let optim: OptimContract = parse_json("folo.optim", req("folo.optim")?)?;
    let sched: SchedContract = parse_json("folo.sched", req("folo.sched")?)?;
    let rng = RngState::from_json(req("folo.rng")?)?;
    let best: BestState = parse_json("folo.best", req("folo.best")?)?;
    let train: serde_json::Value = parse_json("folo.train", req("folo.train")?)?;
    let epoch: u64 = req("folo.epoch")?
        .parse()
        .map_err(|_| Error::Metadata("folo.epoch is not a non-negative integer".into()))?;

    let (o, s) = (file.counter("optim.__step")?, file.counter("sched.__step")?);
    ensure_err!(
        o == optim.step && s == sched.step && o == s,
        Metadata,
        "step counters disagree: optim.__step {o}, folo.optim.step {}, sched.__step {s}, folo.sched.step {}",
        optim.step,
        sched.step
    );
    LrSchedule::from_contract(sched.clone()).map_err(|e| Error::Metadata(format!("folo.sched: {e}")))?;

    crate::optim::check_optim_contract_fields(&optim, Error::Metadata)?;
    if let Some(w) = &optim.musgd {
        w.validate().map_err(|e| Error::Metadata(format!("folo.optim: {e}")))?;
    }

    let model: BTreeSet<&str> = file.names(Namespace::Model).into_iter().collect();
    let adapters: BTreeSet<&str> = file.names(Namespace::DistillAdapter).into_iter().collect();
    let aux_head: BTreeSet<&str> = file.names(Namespace::AuxHead).into_iter().collect();
    let lora: BTreeSet<&str> = file.names(Namespace::Lora).into_iter().collect();
    let (mut seen, mut muon_params) = (BTreeSet::new(), BTreeSet::new());
    for g in &optim.groups {
        let is_muon = crate::optim::is_muon_group(&g.name);
        for p in &g.params {
            ensure_err!(seen.insert(p.as_str()), Metadata, "folo.optim: `{p}` is in more than one group");
            ensure_err!(
                [&model, &adapters, &aux_head, &lora].iter().any(|ns| ns.contains(p.as_str())),
                Metadata,
                "folo.optim: group `{}` lists `{p}`, which is not a model, distill_adapter, aux_head, or lora tensor",
                g.name
            );
            if is_muon {
                muon_params.insert(p.as_str());
            }
        }
    }
    let ungrouped_adapters: Vec<&str> = adapters.difference(&seen).copied().collect();
    ensure_err!(
        ungrouped_adapters.is_empty(),
        Metadata,
        "folo.optim: distill_adapter tensors not in any optimizer group: {ungrouped_adapters:?}"
    );
    let ungrouped_aux: Vec<&str> = aux_head
        .iter()
        .copied()
        .filter(|n| !n.ends_with(".running_mean") && !n.ends_with(".running_var") && !seen.contains(n))
        .collect();
    ensure_err!(
        ungrouped_aux.is_empty(),
        Metadata,
        "folo.optim: aux_head parameters not in any optimizer group: {ungrouped_aux:?}"
    );
    let ungrouped_lora: Vec<&str> =
        lora.iter().copied().filter(|n| is_lora_factor(n) && !seen.contains(n)).collect();
    ensure_err!(
        ungrouped_lora.is_empty(),
        Metadata,
        "folo.optim: lora factors not in any optimizer group: {ungrouped_lora:?}"
    );
    optim.check_depthwise(
        |name| {
            muon_params
                .contains(name)
                .then(|| file.info(name).expect("muon param is a model tensor").shape.as_slice())
        },
        Error::Metadata,
    )?;
    for (p, &ps) in &optim.param_steps {
        ensure_err!(
            seen.contains(p.as_str()),
            Metadata,
            "folo.optim: `param_steps` names `{p}`, which is not in any optimizer group"
        );
        ensure_err!(
            ps <= optim.step,
            Metadata,
            "folo.optim: `param_steps[{p}]` ({ps}) exceeds optimizer step ({})",
            optim.step
        );
    }

    let ema_names = ema_model_names(file);
    let ema = meta.extra().get("folo.ema").map(|s| parse_json::<EmaContract>("folo.ema", s)).transpose()?;
    if let Some(p) = ema.as_ref().and_then(|e| e.power) {
        p.validate().map_err(|e| Error::Metadata(format!("folo.ema: {e}")))?;
    }
    let ema_updates = match (!ema_names.is_empty(), ema.is_some()) {
        (false, false) => {
            ensure_err!(
                file.info("ema.__updates").is_none(),
                Metadata,
                "`ema.__updates` without EMA tensors"
            );
            None
        }
        (true, true) => {
            validate_ema_coverage(file)?;
            Some(file.counter("ema.__updates")?)
        }
        (true, false) => return Err(Error::Metadata("EMA tensors without `folo.ema`".into())),
        (false, true) => return Err(Error::Metadata("`folo.ema` without EMA tensors".into())),
    };
    Ok(CheckpointMeta { train, optim, sched, ema, ema_updates, rng, epoch, best })
}

/// Everything a checkpoint stores (docs/FORMAT.md: `folo.kind = "checkpoint"`).
pub struct CheckpointParts<'a> {
    /// Live training model.
    pub model: &'a dyn Module,
    /// EMA, if enabled.
    pub ema: Option<&'a dyn EmaState>,
    /// Optimizer (step count must equal schedule's).
    pub optimizer: &'a dyn Optimizer,
    /// Learning-rate schedule.
    pub schedule: &'a LrSchedule,
    /// RNG streams.
    pub rng: &'a RngState,
    /// Completed epochs.
    pub epoch: u64,
    /// Early-stopping state.
    pub best: BestState,
    /// Resolved TrainConfig (`folo.train`).
    pub train_config: &'a serde_json::Value,
}

fn counter(v: u64) -> Result<Tensor> {
    let v = i64::try_from(v).map_err(|_| Error::Invalid(format!("counter {v} does not fit an I64")))?;
    Ok(Tensor::from_vec(vec![v], folo_core::Shape::scalar())?)
}

/// Metadata map and named tensor list of a `.folo` file.
pub type FileContents = (BTreeMap<String, String>, Vec<(String, Tensor)>);

/// Tensors and metadata map of a checkpoint (what [`save_checkpoint`] writes).
pub fn checkpoint_contents(meta: &Metadata, p: &CheckpointParts<'_>) -> Result<FileContents> {
    checkpoint_contents_with_extras(meta, p, None, None)
}
/// [`checkpoint_contents`] with optional training-only distillation adapters (`distill_adapter.*`).
///
/// Adapter tensors are written in [`Namespace::DistillAdapter`] (checkpoint-only, excluded from
/// `ema.*` and exported inference weights) and must be grouped in `p.optimizer`.
pub fn checkpoint_contents_with_adapters(
    meta: &Metadata,
    p: &CheckpointParts<'_>,
    adapters: Option<&dyn Module>,
) -> Result<FileContents> {
    checkpoint_contents_with_extras(meta, p, adapters, None)
}
/// [`checkpoint_contents`] with optional training-only modules (`distill_adapter.*` and `aux_head.*`).
///
/// Both namespaces are checkpoint-only (excluded from `ema.*` and exported inference weights); all
/// parameters in either module must be grouped in `p.optimizer`.
pub fn checkpoint_contents_with_extras(
    meta: &Metadata,
    p: &CheckpointParts<'_>,
    adapters: Option<&dyn Module>,
    aux_head: Option<&dyn Module>,
) -> Result<FileContents> {
    checkpoint_contents_any_with_extras(&FileMetadata::Detect(meta.clone()), p, adapters, aux_head)
}
/// Tensors and metadata map of a checkpoint for any task (what [`save_checkpoint_any`] writes).
pub fn checkpoint_contents_any(meta: &FileMetadata, p: &CheckpointParts<'_>) -> Result<FileContents> {
    checkpoint_contents_any_with_extras(meta, p, None, None)
}
/// [`checkpoint_contents_any`] with optional training-only distillation adapters (`distill_adapter.*`).
pub fn checkpoint_contents_any_with_adapters(
    meta: &FileMetadata,
    p: &CheckpointParts<'_>,
    adapters: Option<&dyn Module>,
) -> Result<FileContents> {
    checkpoint_contents_any_with_extras(meta, p, adapters, None)
}

/// [`checkpoint_contents_any`] with optional training-only modules (`distill_adapter.*` and `aux_head.*`).
pub fn checkpoint_contents_any_with_extras(
    meta: &FileMetadata,
    p: &CheckpointParts<'_>,
    adapters: Option<&dyn Module>,
    aux_head: Option<&dyn Module>,
) -> Result<FileContents> {
    checkpoint_contents_any_with_lora(meta, p, adapters, aux_head, None)
}

/// [`checkpoint_contents_any_with_extras`] of a low-rank fine-tuning run, with its state in `lora.*`.
///
/// Such a run trains only part of the model, so a model parameter may be in no optimizer group. It must then not
/// require gradients, or be the weight that a pair of factors stands for (`<layer>.weight` for
/// `lora.<layer>.lora_a`).
pub fn checkpoint_contents_any_with_lora(
    meta: &FileMetadata,
    p: &CheckpointParts<'_>,
    adapters: Option<&dyn Module>,
    aux_head: Option<&dyn Module>,
    lora: Option<&dyn Module>,
) -> Result<FileContents> {
    meta.validate()?;
    ensure_err!(!meta.fused(), Invalid, "a checkpoint cannot be fused");
    let step = p.optimizer.step_count();
    ensure_err!(
        step == p.schedule.step(),
        Invalid,
        "optimizer step {step} and schedule step {} disagree; they must advance together",
        p.schedule.step()
    );
    let model = p.model.named_tensors();
    for t in &model {
        super::file::validate_model_tensor_name(&t.name)?;
    }
    let validate_extra = |module: Option<&dyn Module>,
                          ns: Namespace,
                          label: &str,
                          params_only: bool|
     -> Result<Vec<crate::NamedTensor>> {
        let tensors = module.map(Module::named_tensors).unwrap_or_default();
        for t in &tensors {
            ensure_err!(
                Namespace::of(&t.name) == ns && super::file::valid_segments(&t.name),
                Invalid,
                "invalid {label} tensor name `{}` (must start with `{label}.`)",
                t.name
            );
            ensure_err!(
                t.tensor.dtype() == DType::F32 && (!params_only || t.kind == crate::TensorKind::Parameter),
                Invalid,
                "{label} tensor `{}` must be {}",
                t.name,
                if params_only { "an F32 parameter" } else { "F32" }
            );
        }
        Ok(tensors)
    };
    let adapter_tensors = validate_extra(adapters, Namespace::DistillAdapter, "distill_adapter", true)?;
    let aux_tensors = validate_extra(aux_head, Namespace::AuxHead, "aux_head", false)?;
    let lora_tensors = validate_extra(lora, Namespace::Lora, "lora", false)?;
    let adapted: BTreeSet<String> = lora_tensors
        .iter()
        .filter_map(|t| t.name.strip_prefix("lora.")?.strip_suffix(".lora_a"))
        .map(|layer| format!("{layer}.weight"))
        .collect();
    let grouped: BTreeSet<&str> =
        p.optimizer.groups().iter().flat_map(|g| &g.params).map(|(n, _)| n.as_str()).collect();
    let trains = |t: &&crate::NamedTensor| {
        lora.is_none()
            || grouped.contains(t.name.as_str())
            || (t.tensor.requires_grad() && !adapted.contains(&t.name))
    };
    let params: BTreeSet<&str> = model
        .iter()
        .filter(trains)
        .chain(&adapter_tensors)
        .chain(&aux_tensors)
        .chain(&lora_tensors)
        .filter(|t| t.kind == crate::TensorKind::Parameter)
        .map(|t| t.name.as_str())
        .collect();
    if params != grouped {
        let (missing, extra): (Vec<_>, Vec<_>) =
            (params.difference(&grouped).collect(), grouped.difference(&params).collect());
        return Err(Error::Invalid(format!(
            "every trained model, distill_adapter, aux_head, and lora parameter must be in exactly one optimizer group; ungrouped {missing:?}, not in the model {extra:?}"
        )));
    }

    let mut m = meta.clone();
    m.set_kind(FileKind::Checkpoint);
    let mut map = m.to_map();
    map.remove("folo.ema");
    map.extend([
        ("folo.train".into(), to_json(p.train_config)),
        ("folo.optim".into(), to_json(&p.optimizer.contract())),
        ("folo.sched".into(), to_json(p.schedule.contract())),
        ("folo.rng".into(), p.rng.to_json()),
        ("folo.epoch".into(), p.epoch.to_string()),
        ("folo.best".into(), to_json(&p.best)),
    ]);

    let mut tensors: Vec<(String, Tensor)> = model.into_iter().map(|t| (t.name, t.tensor)).collect();
    tensors.extend(adapter_tensors.into_iter().map(|t| (t.name, t.tensor)));
    tensors.extend(aux_tensors.into_iter().map(|t| (t.name, t.tensor)));
    tensors.extend(lora_tensors.into_iter().map(|t| (t.name, t.tensor)));
    if let Some(ema) = p.ema {
        map.insert("folo.ema".into(), to_json(&ema.contract()));
        tensors.extend(ema.ema_tensors().into_iter().map(|(n, t)| (format!("ema.{n}"), t)));
        tensors.push(("ema.__updates".into(), counter(ema.updates())?));
    }
    tensors.extend(p.optimizer.state_tensors()?.into_iter().map(|(n, t)| (format!("optim.{n}"), t)));
    tensors.push(("optim.__step".into(), counter(step)?));
    tensors.push(("sched.__step".into(), counter(p.schedule.step())?));
    Ok((map, tensors))
}

/// Write a checkpoint atomically to `path`.
pub fn save_checkpoint(path: impl AsRef<Path>, meta: &Metadata, parts: &CheckpointParts<'_>) -> Result<()> {
    save_checkpoint_any(path, &FileMetadata::Detect(meta.clone()), parts)
}

/// Write a checkpoint for any task atomically to `path`, with its checksums.
pub fn save_checkpoint_any(
    path: impl AsRef<Path>,
    meta: &FileMetadata,
    parts: &CheckpointParts<'_>,
) -> Result<()> {
    let (map, tensors) = checkpoint_contents_any(meta, parts)?;
    super::write_checkpoint(path.as_ref(), &map, &tensors)
}

/// Non-tensor state restored by [`ModelFile::resume`] or [`FoloFile::resume`].
#[derive(Debug, Clone)]
pub struct Resumed {
    /// Schedule at the saved step.
    pub schedule: LrSchedule,
    /// RNG streams.
    pub rng: RngState,
    /// Completed epochs.
    pub epoch: u64,
    /// Early-stopping state.
    pub best: BestState,
    /// `folo.train`.
    pub train_config: serde_json::Value,
    /// Strict model load report.
    pub report: LoadReport,
}

fn optim_state_keys(kind: OptimKind) -> &'static [&'static str] {
    match kind {
        OptimKind::Sgd => &["momentum_buffer"],
        OptimKind::AdamW => &["exp_avg", "exp_avg_sq"],
        OptimKind::MuSgd => &["momentum_buffer", "muon_buffer"],
    }
}

impl FoloFile {
    /// Resume training for any task without class-list checking: strictly load model, restore optimizer,
    /// rebuild schedule, and restore EMA. It does not compare the checksum, so call
    /// [`check_checkpoint`](super::check_checkpoint) first.
    pub fn resume(
        &self,
        model: &dyn Module,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
    ) -> Result<Resumed> {
        self.resume_inner(model, optimizer, ema, None)
    }

    fn require_checkpoint(&self) -> Result<&CheckpointMeta> {
        self.checkpoint().ok_or_else(|| Error::Load("not a checkpoint (folo.kind is `weights`)".into()))
    }

    fn begin_resume(
        &self,
        model: &dyn Module,
        has_ema: bool,
        classes: Option<Vec<String>>,
    ) -> Result<(&CheckpointMeta, LoadReport)> {
        let c = self.require_checkpoint()?;
        match (has_ema, c.ema.is_some()) {
            (true, false) => return Err(Error::Load("the run has EMA but the checkpoint has none".into())),
            (false, true) => return Err(Error::Load("the checkpoint has EMA but the run has none".into())),
            _ => {}
        }
        let report = self.load(model, &LoadOptions { classes, ..LoadOptions::strict(Purpose::Training) })?;
        Ok((c, report))
    }

    /// Decode the tensors `names` on every core, keyed by their names without `prefix`.
    fn decode_all(&self, names: &[&str], prefix: &str) -> Result<HashMap<String, Tensor>> {
        let decode = |n: &&str| Ok((n[prefix.len()..].to_string(), self.tensor(n)?));
        let decoded: Vec<Result<_>> = folo_core::cpu::in_pool(|| names.par_iter().map(decode).collect());
        decoded.into_iter().collect()
    }

    fn copy_named_tensor(&self, t: &crate::NamedTensor) -> Result<()> {
        let src = self.tensor(&t.name)?.to_dtype(t.tensor.dtype())?.to_device(t.tensor.device())?;
        t.tensor.copy_from(&src)?;
        Ok(())
    }

    fn extra_namespace_problems(&self, ns: Namespace, live: &[crate::NamedTensor]) -> Vec<String> {
        let file_set: BTreeSet<&str> = self.names(ns).into_iter().collect();
        let live_set: BTreeSet<&str> = live.iter().map(|t| t.name.as_str()).collect();
        let mut problems: Vec<String> = live_set
            .difference(&file_set)
            .map(|n| format!("missing `{n}`"))
            .chain(file_set.difference(&live_set).map(|n| format!("unexpected `{n}`")))
            .collect();
        let mut bad_dtype = false;
        for t in live {
            if let Some(i) = self.info(&t.name) {
                if i.shape != t.tensor.dims() {
                    problems.push(format!(
                        "`{}` has shape {:?} in the checkpoint, {:?} in the run",
                        t.name,
                        i.shape,
                        t.tensor.dims()
                    ));
                } else if i.dtype.to_core() != Some(DType::F32) {
                    bad_dtype = true;
                }
            }
        }
        if problems.is_empty() && bad_dtype {
            problems.push("dtype mismatch".into());
        }
        problems
    }

    fn finish_resume(
        &self,
        c: &CheckpointMeta,
        ema: Option<&mut dyn EmaState>,
        report: LoadReport,
    ) -> Result<Resumed> {
        if let (Some(ema), Some(contract)) = (ema, c.ema) {
            let mut names = self.names(Namespace::Ema);
            names.retain(|n| !n.starts_with("ema.__"));
            let t = self.decode_all(&names, "ema.")?;
            ema.restore(&t, c.ema_updates.expect("validated with folo.ema"), contract)?;
        }
        Ok(Resumed {
            schedule: LrSchedule::from_contract(c.sched.clone())?,
            rng: c.rng.clone(),
            epoch: c.epoch,
            best: c.best,
            train_config: c.train.clone(),
            report,
        })
    }

    pub(super) fn resume_inner(
        &self,
        model: &dyn Module,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
    ) -> Result<Resumed> {
        let (c, report) = self.begin_resume(model, ema.is_some(), classes)?;

        optimizer.apply_contract(&c.optim)?;
        let states = optim_state_keys(optimizer.kind());
        let mut state_names: BTreeSet<String> = optimizer
            .groups()
            .iter()
            .flat_map(|g| &g.params)
            .flat_map(|(n, _)| states.iter().map(move |s| format!("{n}.{s}")))
            .collect();
        if optimizer.kind() == OptimKind::MuSgd && c.optim.muon_norm.and_then(|m| m.config()).is_some() {
            for g in optimizer.groups() {
                for (n, p) in &g.params {
                    if crate::optim::MuSgd::uses_muon(g, p) {
                        state_names.insert(format!("{n}.normuon_v"));
                    }
                }
            }
        }
        let (mut wanted, mut unexpected) = (Vec::new(), Vec::new());
        for n in self.names(Namespace::Optim) {
            let key = &n["optim.".len()..];
            if key.starts_with("__") {
                continue;
            }
            if state_names.contains(key) {
                wanted.push(n);
            } else {
                unexpected.push(n);
            }
        }
        ensure_err!(unexpected.is_empty(), Load, "unexpected optimizer state: {}", unexpected.join(", "));
        let state = self.decode_all(&wanted, "optim.")?;
        optimizer.load_state(c.optim.step, &state)?;
        self.finish_resume(c, ema, report)
    }

    /// Restore the `lora.*` state of a low-rank fine-tuning run into `lora`, whose tensors must match it exactly.
    /// Call it beside [`Self::resume`], which restores the model, the optimizer state of the factors and the EMA.
    pub fn restore_lora(&self, lora: &dyn Module) -> Result<()> {
        self.require_checkpoint()?;
        let live = lora.named_tensors();
        let problems = self.extra_namespace_problems(Namespace::Lora, &live);
        ensure_err!(problems.is_empty(), Load, "lora mismatch on resume: {}", problems.join("; "));
        let _g = folo_core::no_grad();
        live.iter().try_for_each(|t| self.copy_named_tensor(t))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resume_with_extras_inner(
        &self,
        model: &dyn Module,
        adapters: Option<&dyn Module>,
        aux_head: Option<&dyn Module>,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
        allow_adapter_change: bool,
    ) -> Result<Resumed> {
        self.require_checkpoint()?;
        let live_aux = aux_head.map(Module::named_tensors).unwrap_or_default();
        let aux_problems = self.extra_namespace_problems(Namespace::AuxHead, &live_aux);
        ensure_err!(
            aux_problems.is_empty(),
            Load,
            "aux_head mismatch on resume: {}",
            aux_problems.join("; ")
        );

        let live_adapters = adapters.map(Module::named_tensors).unwrap_or_default();
        let adapter_problems = self.extra_namespace_problems(Namespace::DistillAdapter, &live_adapters);
        if adapter_problems.is_empty() {
            let resumed = self.resume_inner(model, optimizer, ema, classes)?;
            let _g = folo_core::no_grad();
            for t in live_adapters.iter().chain(&live_aux) {
                self.copy_named_tensor(t)?;
            }
            return Ok(resumed);
        }
        ensure_err!(
            allow_adapter_change,
            Load,
            "distill_adapter mismatch on resume: {}",
            adapter_problems.join("; ")
        );

        let (c, report) = self.begin_resume(model, ema.is_some(), classes)?;

        let mut reused_adapters = BTreeSet::new();
        {
            let _g = folo_core::no_grad();
            for t in &live_aux {
                self.copy_named_tensor(t)?;
            }
            for t in &live_adapters {
                if self
                    .info(&t.name)
                    .is_some_and(|i| i.shape == t.tensor.dims() && i.dtype.to_core() == Some(DType::F32))
                {
                    self.copy_named_tensor(t)?;
                    reused_adapters.insert(t.name.as_str());
                }
            }
        }

        ensure_err!(
            c.optim.kind == optimizer.kind(),
            Load,
            "checkpoint optimizer is {}, but the run uses {}",
            c.optim.kind.as_str(),
            optimizer.kind().as_str()
        );
        let opt_groups = optimizer.groups();
        ensure_err!(
            opt_groups.len() == c.optim.groups.len()
                && opt_groups.iter().zip(&c.optim.groups).all(|(g, f)| g.name == f.name),
            Load,
            "optimizer group mismatch on resume"
        );
        fn non_adapter<'a>(it: impl Iterator<Item = &'a str>) -> BTreeSet<&'a str> {
            it.filter(|n| Namespace::of(n) != Namespace::DistillAdapter).collect()
        }
        let mut adapted_contract = c.optim.clone();
        let mut live_param_set = BTreeSet::new();
        for (g, gc) in opt_groups.iter().zip(&mut adapted_contract.groups) {
            ensure_err!(
                non_adapter(g.params.iter().map(|(n, _)| n.as_str()))
                    == non_adapter(gc.params.iter().map(String::as_str)),
                Load,
                "optimizer model parameter mismatch in group `{}`",
                g.name
            );
            gc.params = g.params.iter().map(|(n, _)| n.clone()).collect();
            live_param_set.extend(g.params.iter().map(|(n, _)| n.as_str()));
        }
        adapted_contract.muon_depthwise.retain(|n| live_param_set.contains(n.as_str()));
        adapted_contract.param_steps.retain(|n, _| {
            live_param_set.contains(n.as_str())
                && (Namespace::of(n) != Namespace::DistillAdapter || reused_adapters.contains(n.as_str()))
        });
        if c.optim.kind == OptimKind::AdamW && c.optim.step > 0 {
            for t in &live_adapters {
                if !reused_adapters.contains(t.name.as_str()) {
                    adapted_contract.param_steps.insert(t.name.clone(), 0);
                }
            }
        }
        optimizer.apply_contract(&adapted_contract)?;

        let states = optim_state_keys(optimizer.kind());
        let want_normuon = optimizer.kind() == OptimKind::MuSgd
            && adapted_contract.muon_norm.and_then(|m| m.config()).is_some();
        let mut state = HashMap::new();
        for g in optimizer.groups() {
            for (pname, param) in &g.params {
                let is_fresh_adapter = Namespace::of(pname) == Namespace::DistillAdapter
                    && !reused_adapters.contains(pname.as_str());
                let mut insert_state = |key: String, shape: &[usize]| -> Result<()> {
                    let full = format!("optim.{key}");
                    let val = if !is_fresh_adapter {
                        self.info(&full).is_some().then(|| self.tensor(&full)).transpose()?
                    } else if c.optim.step == 0 {
                        None
                    } else {
                        Some(Tensor::zeros_with(shape, DType::F32, folo_core::Device::Cpu)?)
                    };
                    if let Some(t) = val {
                        state.insert(key, t);
                    }
                    Ok(())
                };
                for &s in states {
                    if (s == "muon_buffer" && !crate::optim::MuSgd::uses_muon(g, param))
                        || (s == "momentum_buffer"
                            && matches!(optimizer.kind(), OptimKind::Sgd | OptimKind::MuSgd)
                            && g.base_momentum == 0.0)
                    {
                        continue;
                    }
                    insert_state(format!("{pname}.{s}"), param.dims())?;
                }
                if want_normuon && crate::optim::MuSgd::uses_muon(g, param) {
                    insert_state(format!("{pname}.normuon_v"), &[param.dims()[0]])?;
                }
            }
        }
        optimizer.load_state(c.optim.step, &state)?;
        self.finish_resume(c, ema, report)
    }
}

impl ModelFile {
    /// Resume training: strictly load model, restore optimizer, rebuild schedule, and restore EMA.
    /// As [`FoloFile::resume`], it does not compare the checksum.
    pub fn resume(
        &self,
        model: &dyn Module,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
    ) -> Result<Resumed> {
        self.0.resume_inner(model, optimizer, ema, classes)
    }

    /// Resume training with optional training-only distillation adapters (`distill_adapter.*`).
    ///
    /// When `allow_adapter_change` is `false`, the checkpoint's `distill_adapter.*` tensors must match
    /// `adapters` strictly (bit-exact resume). When `allow_adapter_change` is `true` (e.g. a resume
    /// override changed distillation settings), model parameters and their optimizer state are still
    /// strictly restored while newly attached adapters start with fresh zero optimizer state.
    pub fn resume_with_distill_adapters(
        &self,
        model: &dyn Module,
        adapters: Option<&dyn Module>,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
        allow_adapter_change: bool,
    ) -> Result<Resumed> {
        self.resume_with_extras(model, adapters, None, optimizer, ema, classes, allow_adapter_change)
    }

    /// Resume training with optional training-only modules (`distill_adapter.*` and `aux_head.*`).
    ///
    /// `aux_head.*` tensors always require a strict match on resume. `distill_adapter.*` tensors require
    /// a strict match when `allow_adapter_change` is `false`, and allow fresh/dropped adapters when
    /// `allow_adapter_change` is `true`.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_with_extras(
        &self,
        model: &dyn Module,
        adapters: Option<&dyn Module>,
        aux_head: Option<&dyn Module>,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
        allow_adapter_change: bool,
    ) -> Result<Resumed> {
        self.0.resume_with_extras_inner(
            model,
            adapters,
            aux_head,
            optimizer,
            ema,
            classes,
            allow_adapter_change,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_json() {
        let mut r = Rng::seed(7);
        r.next_u64();
        let s = RngState { seed: 7, streams: [("data".to_string(), r.clone())].into() };
        let j = s.to_json();
        assert!(j.contains("\"algo\":\"xoshiro256pp\""), "{j}");
        assert_eq!(RngState::from_json(&j).unwrap(), s);
        let hex = &serde_json::from_str::<serde_json::Value>(&j).unwrap()["streams"]["data"];
        assert_eq!(&hex.as_str().unwrap()[..2], format!("{:02x}", r.state()[0] & 0xff));
        assert!(RngState::from_json(&j.replace("xoshiro256pp", "pcg")).is_err());
        assert!(
            RngState::from_json(&format!(
                r#"{{"algo":"xoshiro256pp","seed":0,"streams":{{"a":"{}"}}}}"#,
                "0".repeat(64)
            ))
            .is_err()
        );
    }
}
