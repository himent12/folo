//! Checkpoints: full training state with docs/FORMAT.md metadata contracts.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use serde::{Deserialize, Serialize};

use super::file::{FoloFile, LoadOptions, LoadReport, ModelFile, Namespace, Purpose};
use super::meta::{FileKind, Metadata};
use super::task::FileMetadata;
use super::{ensure_err, parse_json, req_meta, safetensors, to_json};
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

pub(crate) fn validate_ema_coverage(file: &FoloFile) -> Result<()> {
    let model: BTreeSet<&str> = file.names(Namespace::Model).into_iter().collect();
    let ema_names: BTreeSet<&str> = file
        .names(Namespace::Ema)
        .into_iter()
        .filter(|n| !n.starts_with("ema.__"))
        .map(|n| &n["ema.".len()..])
        .collect();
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
    let (mut seen, mut muon_params) = (BTreeSet::new(), BTreeSet::new());
    for g in &optim.groups {
        let is_muon = crate::optim::is_muon_group(&g.name);
        for p in &g.params {
            ensure_err!(seen.insert(p.as_str()), Metadata, "folo.optim: `{p}` is in more than one group");
            ensure_err!(
                model.contains(p.as_str()) || adapters.contains(p.as_str()) || aux_head.contains(p.as_str()),
                Metadata,
                "folo.optim: group `{}` lists `{p}`, which is not a model, distill_adapter, or aux_head tensor",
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
    let mut dw_seen = BTreeSet::new();
    for p in &optim.muon_depthwise {
        ensure_err!(dw_seen.insert(p.as_str()), Metadata, "folo.optim: duplicate `{p}` in `muon_depthwise`");
        ensure_err!(
            muon_params.contains(p.as_str()),
            Metadata,
            "folo.optim: `muon_depthwise` names `{p}`, which is not in a Muon group"
        );
        let info = file.info(p.as_str()).expect("muon param is a model tensor");
        ensure_err!(
            crate::optim::is_depthwise_conv_shape(&info.shape),
            Metadata,
            "folo.optim: `muon_depthwise` names `{p}` with shape {:?}, expected depthwise conv weight `[C > 1, 1, kH, kW]`",
            info.shape
        );
    }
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

    let ema_names: BTreeSet<&str> = file
        .names(Namespace::Ema)
        .into_iter()
        .filter(|n| !n.starts_with("ema.__"))
        .map(|n| &n["ema.".len()..])
        .collect();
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
    checkpoint_contents_with_adapters(meta, p, None)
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
    let adapter_tensors = adapters.map(Module::named_tensors).unwrap_or_default();
    for t in &adapter_tensors {
        ensure_err!(
            Namespace::of(&t.name) == Namespace::DistillAdapter && super::file::valid_segments(&t.name),
            Invalid,
            "invalid distill_adapter tensor name `{}` (must start with `distill_adapter.`)",
            t.name
        );
        ensure_err!(
            t.kind == crate::TensorKind::Parameter && t.tensor.dtype() == DType::F32,
            Invalid,
            "distill_adapter tensor `{}` must be an F32 parameter",
            t.name
        );
    }
    let aux_tensors = aux_head.map(Module::named_tensors).unwrap_or_default();
    for t in &aux_tensors {
        ensure_err!(
            Namespace::of(&t.name) == Namespace::AuxHead && super::file::valid_segments(&t.name),
            Invalid,
            "invalid aux_head tensor name `{}` (must start with `aux_head.`)",
            t.name
        );
        ensure_err!(t.tensor.dtype() == DType::F32, Invalid, "aux_head tensor `{}` must be F32", t.name);
    }
    let params: BTreeSet<&str> = model
        .iter()
        .chain(&adapter_tensors)
        .chain(&aux_tensors)
        .filter(|t| t.kind == crate::TensorKind::Parameter)
        .map(|t| t.name.as_str())
        .collect();
    let grouped: BTreeSet<&str> =
        p.optimizer.groups().iter().flat_map(|g| &g.params).map(|(n, _)| n.as_str()).collect();
    if params != grouped {
        let (missing, extra): (Vec<_>, Vec<_>) =
            (params.difference(&grouped).collect(), grouped.difference(&params).collect());
        return Err(Error::Invalid(format!(
            "every model, distill_adapter, and aux_head parameter must be in exactly one optimizer group; ungrouped {missing:?}, not in the model {extra:?}"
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
    let (map, tensors) = checkpoint_contents(meta, parts)?;
    safetensors::write_file(path.as_ref(), Some(&map), &tensors)
}

/// Write a checkpoint for any task atomically to `path`.
pub fn save_checkpoint_any(
    path: impl AsRef<Path>,
    meta: &FileMetadata,
    parts: &CheckpointParts<'_>,
) -> Result<()> {
    let (map, tensors) = checkpoint_contents_any(meta, parts)?;
    safetensors::write_file(path.as_ref(), Some(&map), &tensors)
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

impl FoloFile {
    /// Resume training for any task without class-list checking: strictly load model, restore optimizer,
    /// rebuild schedule, and restore EMA.
    pub fn resume(
        &self,
        model: &dyn Module,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
    ) -> Result<Resumed> {
        self.resume_inner(model, optimizer, ema, None)
    }

    pub(super) fn resume_inner(
        &self,
        model: &dyn Module,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
        classes: Option<Vec<String>>,
    ) -> Result<Resumed> {
        let c = self
            .checkpoint()
            .ok_or_else(|| Error::Load("not a checkpoint (folo.kind is `weights`)".into()))?;
        match (&ema, c.ema) {
            (Some(_), None) => return Err(Error::Load("the run has EMA but the checkpoint has none".into())),
            (None, Some(_)) => return Err(Error::Load("the checkpoint has EMA but the run has none".into())),
            _ => {}
        }
        let report = self.load(model, &LoadOptions { classes, ..LoadOptions::strict(Purpose::Training) })?;

        optimizer.apply_contract(&c.optim)?;
        let states: &[&str] = match optimizer.kind() {
            OptimKind::Sgd => &["momentum_buffer"],
            OptimKind::AdamW => &["exp_avg", "exp_avg_sq"],
            OptimKind::MuSgd => &["momentum_buffer", "muon_buffer"],
        };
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
        let (mut state, mut unexpected) = (HashMap::new(), Vec::new());
        for n in self.names(Namespace::Optim) {
            let key = &n["optim.".len()..];
            if key.starts_with("__") {
                continue;
            }
            if state_names.contains(key) {
                state.insert(key.to_string(), self.tensor(n)?);
            } else {
                unexpected.push(n);
            }
        }
        ensure_err!(unexpected.is_empty(), Load, "unexpected optimizer state: {}", unexpected.join(", "));
        optimizer.load_state(c.optim.step, &state)?;

        if let (Some(ema), Some(contract)) = (ema, c.ema) {
            self.restore_ema(ema, c, contract)?;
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

    fn restore_ema(
        &self,
        ema: &mut dyn EmaState,
        c: &CheckpointMeta,
        contract: crate::ema::EmaContract,
    ) -> Result<()> {
        let t = self
            .names(Namespace::Ema)
            .into_iter()
            .filter(|n| !n.starts_with("ema.__"))
            .map(|f| Ok((f["ema.".len()..].to_string(), self.tensor(f)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        ema.restore(&t, c.ema_updates.expect("validated with folo.ema"), contract)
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
        let _ = self
            .checkpoint()
            .ok_or_else(|| Error::Load("not a checkpoint (folo.kind is `weights`)".into()))?;
        let file_aux: BTreeSet<&str> = self.names(Namespace::AuxHead).into_iter().collect();
        let live_aux = aux_head.map(Module::named_tensors).unwrap_or_default();
        let live_aux_names: BTreeSet<&str> = live_aux.iter().map(|t| t.name.as_str()).collect();
        let aux_shapes_match = live_aux.iter().all(|t| {
            self.info(&t.name)
                .is_some_and(|i| i.shape == t.tensor.dims() && i.dtype.to_core() == Some(DType::F32))
        });
        if file_aux != live_aux_names || !aux_shapes_match {
            let mut problems = Vec::new();
            for n in live_aux_names.difference(&file_aux) {
                problems.push(format!("missing `{n}`"));
            }
            for n in file_aux.difference(&live_aux_names) {
                problems.push(format!("unexpected `{n}`"));
            }
            for t in &live_aux {
                if let Some(i) = self.info(&t.name)
                    && i.shape != t.tensor.dims()
                {
                    problems.push(format!(
                        "`{}` has shape {:?} in the checkpoint, {:?} in the run",
                        t.name,
                        i.shape,
                        t.tensor.dims()
                    ));
                }
            }
            return Err(Error::Load(format!("aux_head mismatch on resume: {}", problems.join("; "))));
        }

        let file_adapters: BTreeSet<&str> = self.names(Namespace::DistillAdapter).into_iter().collect();
        let live_adapters = adapters.map(Module::named_tensors).unwrap_or_default();
        let live_names: BTreeSet<&str> = live_adapters.iter().map(|t| t.name.as_str()).collect();
        let shapes_match = live_adapters.iter().all(|t| {
            self.info(&t.name)
                .is_some_and(|i| i.shape == t.tensor.dims() && i.dtype.to_core() == Some(DType::F32))
        });
        if file_adapters == live_names && shapes_match {
            let resumed = self.resume_inner(model, optimizer, ema, classes)?;
            let _g = folo_core::no_grad();
            for t in live_adapters.iter().chain(&live_aux) {
                let src = self.tensor(&t.name)?.to_dtype(t.tensor.dtype())?.to_device(t.tensor.device())?;
                t.tensor.copy_from(&src)?;
            }
            return Ok(resumed);
        }
        if !allow_adapter_change {
            let mut problems = Vec::new();
            for n in live_names.difference(&file_adapters) {
                problems.push(format!("missing `{n}`"));
            }
            for n in file_adapters.difference(&live_names) {
                problems.push(format!("unexpected `{n}`"));
            }
            for t in &live_adapters {
                if let Some(i) = self.info(&t.name)
                    && i.shape != t.tensor.dims()
                {
                    problems.push(format!(
                        "`{}` has shape {:?} in the checkpoint, {:?} in the run",
                        t.name,
                        i.shape,
                        t.tensor.dims()
                    ));
                }
            }
            return Err(Error::Load(format!("distill_adapter mismatch on resume: {}", problems.join("; "))));
        }

        let c = self
            .checkpoint()
            .ok_or_else(|| Error::Load("not a checkpoint (folo.kind is `weights`)".into()))?;
        match (&ema, c.ema) {
            (Some(_), None) => return Err(Error::Load("the run has EMA but the checkpoint has none".into())),
            (None, Some(_)) => return Err(Error::Load("the checkpoint has EMA but the run has none".into())),
            _ => {}
        }
        let report = self.load(model, &LoadOptions { classes, ..LoadOptions::strict(Purpose::Training) })?;

        let mut reused_adapters = BTreeSet::new();
        {
            let _g = folo_core::no_grad();
            for t in &live_aux {
                let src = self.tensor(&t.name)?.to_dtype(t.tensor.dtype())?.to_device(t.tensor.device())?;
                t.tensor.copy_from(&src)?;
            }
            for t in &live_adapters {
                if let Some(info) = self.info(&t.name)
                    && info.shape == t.tensor.dims()
                    && info.dtype.to_core() == Some(DType::F32)
                {
                    let src =
                        self.tensor(&t.name)?.to_dtype(t.tensor.dtype())?.to_device(t.tensor.device())?;
                    t.tensor.copy_from(&src)?;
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
        let mut adapted_contract = c.optim.clone();
        let mut live_param_set = BTreeSet::new();
        for (g, gc) in opt_groups.iter().zip(&mut adapted_contract.groups) {
            let ours: BTreeSet<&str> = g
                .params
                .iter()
                .map(|(n, _)| n.as_str())
                .filter(|n| Namespace::of(n) != Namespace::DistillAdapter)
                .collect();
            let theirs: BTreeSet<&str> = gc
                .params
                .iter()
                .map(String::as_str)
                .filter(|n| Namespace::of(n) != Namespace::DistillAdapter)
                .collect();
            ensure_err!(ours == theirs, Load, "optimizer model parameter mismatch in group `{}`", g.name);
            gc.params = g.params.iter().map(|(n, _)| n.clone()).collect();
            for (n, _) in &g.params {
                live_param_set.insert(n.as_str());
            }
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

        let states: &[&str] = match optimizer.kind() {
            OptimKind::Sgd => &["momentum_buffer"],
            OptimKind::AdamW => &["exp_avg", "exp_avg_sq"],
            OptimKind::MuSgd => &["momentum_buffer", "muon_buffer"],
        };
        let want_normuon = optimizer.kind() == OptimKind::MuSgd
            && adapted_contract.muon_norm.and_then(|m| m.config()).is_some();
        let mut state = HashMap::new();
        for g in optimizer.groups() {
            for (pname, param) in &g.params {
                let is_fresh_adapter = Namespace::of(pname) == Namespace::DistillAdapter
                    && !reused_adapters.contains(pname.as_str());
                let load_or_zero = |key: String, shape: &[usize]| -> Result<Option<Tensor>> {
                    let full = format!("optim.{key}");
                    if !is_fresh_adapter {
                        if self.info(&full).is_some() {
                            return Ok(Some(self.tensor(&full)?));
                        }
                        return Ok(None);
                    }
                    if c.optim.step == 0 {
                        return Ok(None);
                    }
                    Ok(Some(Tensor::zeros_with(shape, DType::F32, folo_core::Device::Cpu)?))
                };
                for &s in states {
                    if s == "muon_buffer" && !crate::optim::MuSgd::uses_muon(g, param) {
                        continue;
                    }
                    if s == "momentum_buffer"
                        && matches!(optimizer.kind(), OptimKind::Sgd | OptimKind::MuSgd)
                        && g.base_momentum == 0.0
                    {
                        continue;
                    }
                    let key = format!("{pname}.{s}");
                    if let Some(t) = load_or_zero(key.clone(), param.dims())? {
                        state.insert(key, t);
                    }
                }
                if want_normuon && crate::optim::MuSgd::uses_muon(g, param) {
                    let key = format!("{pname}.normuon_v");
                    if let Some(t) = load_or_zero(key.clone(), &[param.dims()[0]])? {
                        state.insert(key, t);
                    }
                }
            }
        }
        optimizer.load_state(c.optim.step, &state)?;
        if let (Some(ema), Some(contract)) = (ema, c.ema) {
            self.restore_ema(ema, c, contract)?;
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
}

impl ModelFile {
    /// Resume training: strictly load model, restore optimizer, rebuild schedule, and restore EMA.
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
