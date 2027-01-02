//! `folo train`: a run under `<project>/<name>/` with a live progress view (or JSON lines with `--json`).
//!
//! - `config.rs`: trainer config from flags and `--set KEY=VALUE`.
//! - `resume.rs`: `--resume` and which flags a resumed run may change.
//! - `progress.rs`: live view / JSON lines during training and final summary.
//! - `stop.rs`: `folo stop` (stop file, marker, lock) and Ctrl+C.
//! - `amp_note.rs`: the note when a run could use `--amp`.
//! - `cloud.rs`: `--cloud` launch, `--max-preempt-retries`, and live preemption progress.
//! - `tests.rs`: unit tests of `--set`, `--resume`, run-folder reservation, and `folo stop`.

mod amp_note;
mod cloud;
mod config;
mod progress;
mod resume;
mod stop;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use folo_api::json;
use folo_data::{Dataset, Split};
use folo_vision::{LocalSwarmTrainer, TrainConfig, TrainData, TrainOptions, Trainer};

use crate::bench::{io_err, rt_err};
use crate::cli::{CacheArg, TaskArg, TrainArgs};
use crate::engine::{engine_error, open_dataset, open_dataset_recorded, weights_error};
use crate::output::{CliError, Out, invalid_config, usage_err};
use config::{apply_sets, apply_weights_backbone, config_of};
use progress::{finish, progress_sink};
pub(crate) use resume::find_checkpoint;
use resume::resume;

pub use stop::request_stop;
pub(crate) use stop::{RUN_LOCK, RUN_MARKER, RunClaim, watch_interrupt, watch_stop_file};

/// `folo stop <run_dir>` creates this file in the run folder; `folo train` polls for it and stops after the
/// current batch.
pub const STOP_FILE: &str = "stop";

pub(super) fn check_auto_batch_target(target: f64) -> Result<(), CliError> {
    invalid_if!(
        !crate::cli::bounds::TRAIN_AUTO_BATCH_TARGET.contains_f64(target),
        "--auto-batch-target must be finite in {}..={}, got {target}",
        folo_vision::train::MIN_AUTO_BATCH_UTILIZATION,
        folo_vision::train::MAX_AUTO_BATCH_UTILIZATION
    );
    Ok(())
}

pub(super) enum ActiveTrainer {
    Single(Box<Trainer>),
    Swarm(Box<LocalSwarmTrainer>),
}

/// Forwards methods with identical signatures on both [`Trainer`] and [`LocalSwarmTrainer`].
macro_rules! delegate_trainer {
    () => {};
    ($name:ident(&self) -> $ret:ty; $($rest:tt)*) => {
        fn $name(&self) -> $ret {
            match self { Self::Single(t) => t.$name(), Self::Swarm(s) => s.$name() }
        }
        delegate_trainer!($($rest)*);
    };
    ($name:ident(&mut self) -> $ret:ty; $($rest:tt)*) => {
        fn $name(&mut self) -> $ret {
            match self { Self::Single(t) => t.$name(), Self::Swarm(s) => s.$name() }
        }
        delegate_trainer!($($rest)*);
    };
}

impl ActiveTrainer {
    delegate_trainer! {
        batches_per_epoch(&self) -> usize;
        config(&self) -> &TrainConfig;
        auto_batch_plan(&self) -> Option<&folo_vision::AutoBatchPlan>;
        accumulate(&self) -> usize;
        resolved_train(&self) -> folo_api::ResolvedTrain;
        run(&mut self) -> folo_vision::Result<folo_vision::train::TrainSummary>;
    }

    /// Whether every device of the run can train in mixed precision.
    fn can_use_amp(&self) -> bool {
        let can = |device| folo_vision::train::amp_available(device).is_ok();
        match self {
            Self::Single(t) => can(t.device()),
            Self::Swarm(s) => s.devices().iter().all(|d| can(*d)),
        }
    }
}

pub fn train(mut args: TrainArgs, out: Out) -> Result<(), CliError> {
    // The other tasks refuse `--resume`, whatever it names.
    if args.task == TaskArg::Detect {
        find_checkpoint(&mut args.resume)?;
    }
    if let Some(done) = crate::task::train(&args, out) {
        return done;
    }
    usage_if!(
        args.hsv.len() != 3,
        "--hsv takes three gains h,s,v (e.g. 0.015,0.7,0.4), got {}",
        args.hsv.len()
    );
    if args.cloud.is_some() {
        return cloud::train_cloud(args, out);
    }
    cloud::reject_explicit_cloud_conn_flags(&args)?;
    // Mixed precision needs tensor cores before anything creates the shared GPU context.
    if args.amp || args.resume.as_deref().is_some_and(checkpoint_uses_amp) {
        folo_gpu::context::request_tensor_cores();
    }
    let init_spec = if args.resume.is_some() && !args.explicit.iter().any(|f| f == "device") {
        args.resume.as_deref().and_then(checkpoint_device).unwrap_or_else(|| args.device.clone())
    } else {
        args.device.clone()
    };
    let init_devices = crate::engine::init_train_device(&init_spec);
    let stop = Arc::new(AtomicBool::new(false));
    watch_interrupt(stop.clone(), "stopping after the current batch (interrupt again to abort)…");
    let nb = Arc::new(AtomicU64::new(0));
    let fresh = args.resume.is_none();
    // `claim` is held until this returns: `folo stop` asks this process only while it is.
    let (mut trainer, run_dir, claim) = match &args.resume {
        Some(ckpt) => resume(&args, ckpt, out, stop.clone(), nb.clone(), init_devices.as_deref())?,
        None => start(&args, out, stop.clone(), nb.clone(), init_devices.as_deref())?,
    };
    watch_stop_file(&run_dir, stop);
    nb.store(trainer.batches_per_epoch() as u64, Ordering::Relaxed);
    let auto_batch_info =
        progress::auto_batch_json(trainer.config(), trainer.auto_batch_plan(), trainer.accumulate(), !fresh);
    if let Some(ab) = &auto_batch_info {
        crate::bench::record_event(ab, "auto_batch", out);
    }
    if !out.json {
        out.human(format!("Run folder: {}", json::path(&run_dir)));
    }
    if fresh && let Some(note) = amp_note::note(trainer.config(), &args.set, || trainer.can_use_amp()) {
        out.human(note);
    }
    let summary = match trainer.run() {
        Ok(s) => s,
        Err(e) => {
            drop(trainer);
            drop(claim);
            if fresh {
                discard_if_empty(&run_dir, out);
            }
            return Err(engine_error("train", e));
        }
    };
    finish(&summary, &run_dir, trainer.config(), &trainer.resolved_train(), auto_batch_info.as_ref(), out);
    Ok(())
}

/// Opens the `.folo` file of a detector to start or go on from.
fn open_detector(path: &Path) -> Result<folo_nn::io::ModelFile, CliError> {
    folo_nn::io::ModelFile::open(path).map_err(|e| weights_error("train", path, e))
}

/// Reads a field from `folo.train` in a checkpoint header without loading tensors.
fn checkpoint_train_field<T>(ckpt: &Path, read: impl FnOnce(&serde_json::Value) -> Option<T>) -> Option<T> {
    folo_nn::io::ModelFile::open(ckpt).ok().and_then(|f| read(&f.checkpoint()?.train))
}

/// Whether `ckpt` belongs to a mixed-precision run (`folo.train.amp == true`).
fn checkpoint_uses_amp(ckpt: &Path) -> bool {
    checkpoint_train_field(ckpt, |t| t.get("amp")?.as_bool()) == Some(true)
}

/// Stored `folo.train.device` of `ckpt`, used to initialize multi-GPU backends when `--resume`
/// omits `--device`.
fn checkpoint_device(ckpt: &Path) -> Option<String> {
    checkpoint_train_field(ckpt, |t| t.get("device")?.as_str().map(str::to_string))
}

/// Returns `init_devices` when `spec` asks for all GPUs and initialization discovered at least one.
pub(super) fn init_all_gpus<'a>(
    spec: &str,
    init_devices: Option<&'a [folo_core::Device]>,
) -> Option<&'a [folo_core::Device]> {
    init_devices.filter(|devs| !devs.is_empty() && folo_vision::train::is_all_gpus_spec(spec))
}

/// Removes the folder of a new run that failed before writing any checkpoint or step snapshot.
pub(crate) fn discard_if_empty(run_dir: &Path, out: Out) {
    let weights = run_dir.join("weights");
    if !weights.join("last.folo").exists()
        && !weights.join("step.folo").exists()
        && std::fs::remove_dir_all(run_dir).is_ok()
    {
        out.human(format!("removed {} (no epoch finished)", json::path(run_dir)));
    }
}

/// Validates an explicit `--name` as a single safe folder name under the current OS's path rules,
/// preserving the exact spelling on valid names.
pub(crate) fn check_run_name(raw: &str) -> Result<String, CliError> {
    let bad = |msg: String| {
        invalid_config(msg)
            .hint("pass a single folder name for --name (e.g. --name shapes-n); use --project for the parent folder")
    };
    let mut comps = Path::new(raw).components();
    let single = matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none();
    for (bad_cond, msg) in [
        (
            raw.chars().any(char::is_control),
            "--name must not contain line breaks or other control characters".into(),
        ),
        (raw.trim().is_empty(), "--name must not be empty".into()),
        (
            !single || raw.contains('/'),
            format!("--name `{raw}` must be a single folder name without path separators, `.`, or `..`"),
        ),
    ] {
        if bad_cond {
            return Err(bad(msg));
        }
    }
    #[cfg(windows)]
    for (bad_cond, msg) in [
        (
            raw.contains(['\\', ':', '<', '>', '"', '|', '?', '*']),
            format!("--name `{raw}` contains characters Windows forbids in folder names"),
        ),
        (raw.ends_with(['.', ' ']), format!("--name `{raw}` must not end with a dot or space on Windows")),
        (
            raw.eq_ignore_ascii_case("nul"),
            format!("--name `{raw}` uses the reserved Windows device name NUL"),
        ),
    ] {
        if bad_cond {
            return Err(bad(msg));
        }
    }
    Ok(raw.to_string())
}

/// The folder of `--cache disk`.
fn image_cache_dir(cache: CacheArg) -> Result<Option<PathBuf>, CliError> {
    match (cache, crate::cache_dir()) {
        (CacheArg::Disk, None) => {
            Err(usage_err("--cache disk keeps images in FOLO's cache folder, which FOLO_NO_CACHE turns off")
                .hint("unset FOLO_NO_CACHE, and choose the folder with FOLO_CACHE_DIR"))
        }
        (_, dir) => Ok(dir.map(|dir| dir.join("images"))),
    }
}

fn start(
    args: &TrainArgs,
    out: Out,
    stop: Arc<AtomicBool>,
    nb: Arc<AtomicU64>,
    init_devices: Option<&[folo_core::Device]>,
) -> Result<(ActiveTrainer, PathBuf, RunClaim), CliError> {
    let explicit_name = args.name.as_deref().map(check_run_name).transpose()?;
    let cache_dir = image_cache_dir(args.cache)?;
    let data_arg = args.data.as_deref().expect("clap requires --data without --resume");
    let recorded = config::sets_start_record(&args.set)?;
    let (ds, ds_name) =
        open_data(data_arg, crate::dataset::format_of(args.format), recorded, args.cache, out)?;
    let (mut weights, mut weights_head, mut weights_config) = (None, folo_vision::model::HeadMode::O2m, None);
    // The scratch architecture and the published weights can have the same name.
    // Only --weights or an explicit .folo file opts in to transfer.
    let init =
        args.weights.as_deref().or_else(|| args.model.ends_with(".folo").then_some(args.model.as_str()));
    let arch = if let Some(init) = init {
        let p = crate::weights::resolve(Path::new(init))?;
        let file = open_detector(&p)?;
        weights = Some(p);
        if file.metadata().config.has_o2o() {
            weights_head = folo_vision::model::HeadMode::O2o;
        }
        weights_config = Some(file.metadata().config.clone());
        file.metadata().arch.clone()
    } else {
        args.model.clone()
    };
    let suffix = arch.strip_prefix("folo-").unwrap_or(&arch);
    let name = explicit_name.unwrap_or_else(|| format!("{ds_name}-{suffix}"));
    let mut base = config_of(args, name.clone(), absolute(data_arg), arch, weights_head)?;
    if let Some(config) = &weights_config {
        apply_weights_backbone(&mut base, args.recipe, config);
    }
    let teacher_count = apply_distill_cli_flags(&mut base, args.teacher.as_deref(), args.vfm_dir.as_deref())?;
    let prev_teacher = base.distill.as_ref().map(|d| d.teacher.clone());
    let mut cfg = apply_sets(base, &args.set)?;
    cfg.transfer = weights.is_some();
    finalize_distill_after_sets(&mut cfg, prev_teacher.as_deref(), teacher_count, false)?;
    if let Some(target) = args.auto_batch_target {
        check_auto_batch_target(target)?;
        if !cfg.auto_batch {
            return Err(invalid_config(
                "--auto-batch-target requires `--batch auto` (or `--set auto_batch=true`)",
            )
            .hint("pass `--batch auto` alongside `--auto-batch-target`"));
        }
    }
    if let Some(devs) = init_all_gpus(&cfg.device, init_devices) {
        cfg.device = folo_vision::train::format_device_list(devs);
    }
    cfg.validate().map_err(|e| engine_error("train", e))?;
    let devices = folo_vision::train::resolve_devices(&cfg.device).map_err(|e| engine_error("train", e))?;
    let data = train_data(&ds)?;
    let (run_dir, claim) = reserve_dir(&args.project, &name).map_err(|e| {
        io_err(format!("cannot create a run folder under {}: {e}", json::path(&args.project)))
    })?;
    cfg.name = run_dir.file_name().map_or(name, |n| n.to_string_lossy().into_owned());
    let opts = TrainOptions {
        run_dir: Some(run_dir.clone()),
        events: Some(progress_sink(out, args.json_events, cfg.epochs, nb)),
        stop,
        weights,
        cache: args.cache.into(),
        cache_dir,
        warnings: ds.report.left_out_warning().into_iter().collect(),
        program: Some(folo_cli::VERSION.into()),
        ..TrainOptions::default()
    };
    let created = if devices.len() == 1 {
        Trainer::new(cfg, data, opts).map(|t| ActiveTrainer::Single(Box::new(t)))
    } else {
        LocalSwarmTrainer::new(cfg, devices, data, opts).map(|s| ActiveTrainer::Swarm(Box::new(s)))
    };
    match created {
        Ok(t) => Ok((t, run_dir, claim)),
        Err(e) => {
            drop(claim);
            discard_if_empty(&run_dir, out);
            Err(engine_error("train", e))
        }
    }
}

/// Applies CLI `--teacher` and `--vfm-dir` flags onto `base.distill`, returning any resolved teacher count.
pub(super) fn apply_distill_cli_flags(
    base: &mut folo_vision::TrainConfig,
    teacher: Option<&str>,
    vfm_dir: Option<&str>,
) -> Result<Option<usize>, CliError> {
    let mut teacher_count = None;
    if let Some(t) = teacher {
        let (resolved, count) = resolve_teacher_setting_with_count(t)?;
        teacher_count = Some(count);
        let mut d = base.distill.take().unwrap_or_else(|| folo_vision::DistillConfig::new(String::new()));
        d.teacher = resolved;
        base.distill = Some(d);
    }
    if let Some(v) = vfm_dir {
        let resolved = resolve_vfm_dir_setting(v)?;
        base.distill = Some(match base.distill.take() {
            Some(mut d) => {
                d.vfm_dir = Some(resolved);
                if !d.has_vfm() {
                    d.vfm_gain = folo_vision::loss::DEFAULT_VFM_GAIN;
                }
                d
            }
            None => folo_vision::DistillConfig::new_vfm(resolved, folo_vision::loss::DEFAULT_VFM_GAIN),
        });
    }
    Ok(teacher_count)
}

/// Re-resolves teacher/VFM paths changed via `--set distill.*` and validates teacher weights.
pub(super) fn finalize_distill_after_sets(
    cfg: &mut folo_vision::TrainConfig,
    prev_teacher: Option<&str>,
    mut teacher_count: Option<usize>,
    validate_distill: bool,
) -> Result<(), CliError> {
    if let Some(d) = cfg.distill.as_mut() {
        if d.has_teacher() && prev_teacher != Some(d.teacher.as_str()) {
            let (teacher, count) = resolve_teacher_setting_with_count(&d.teacher)?;
            d.teacher = teacher;
            teacher_count = Some(count);
        }
        if let Some(raw_vfm) = d.vfm_dir.clone()
            && !raw_vfm.trim().is_empty()
        {
            d.vfm_dir = Some(resolve_vfm_dir_setting(&raw_vfm)?);
        }
        if validate_distill {
            d.validate().map_err(invalid_config)?;
        }
        if d.has_teacher()
            && let Some(count) = teacher_count
        {
            d.normalized_teacher_weights(count).map_err(|e| engine_error("train", e))?;
        }
    }
    Ok(())
}

/// `p` made absolute (so a resume from another folder finds the dataset).
pub(crate) fn absolute(p: &str) -> String {
    std::path::absolute(p).map_or_else(|_| p.to_string(), json::path)
}

/// `distill.teacher` of a single teacher entry `t`: an existing file made absolute, else `t` as given.
pub(super) fn teacher_setting(t: &str) -> String {
    if Path::new(t).is_file() { absolute(t) } else { t.to_string() }
}

/// Validates and normalizes `--teacher` for `distill.teacher`: a single `.folo` file (even with a
/// comma in its filename), a single published name, or a comma-separated list of `.folo` files /
/// published names for multi-teacher ensembling.
#[cfg(test)]
pub(super) fn resolve_teacher_setting(t: &str) -> Result<String, CliError> {
    resolve_teacher_setting_with_count(t).map(|(s, _)| s)
}

pub(super) fn resolve_teacher_setting_with_count(t: &str) -> Result<(String, usize), CliError> {
    if Path::new(t).is_file() || !t.contains(',') {
        crate::weights::resolve(Path::new(t))?;
        return Ok((teacher_setting(t), 1));
    }
    let out = t
        .split(',')
        .map(|part| {
            let trimmed = part.trim();
            invalid_if!(
                trimmed.is_empty(),
                "--teacher `{t}` contains an empty entry in its comma-separated teacher list"
            );
            crate::weights::resolve(Path::new(trimmed))?;
            Ok(teacher_setting(trimmed))
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    Ok((out.join(","), out.len()))
}

/// Validates and normalizes `--vfm-dir` (or `--set distill.vfm_dir=...`) into absolute directory paths.
pub(super) fn resolve_vfm_dir_setting(spec: &str) -> Result<String, CliError> {
    let dirs =
        folo_data::VfmStore::parse_spec(spec).map_err(|e| invalid_config(format!("--vfm-dir: {e}")))?;
    let mut out = Vec::with_capacity(dirs.len());
    for dir in dirs {
        if !dir.is_dir() {
            return Err(invalid_config(format!(
                "--vfm-dir {} does not exist or is not a directory",
                json::path(&dir)
            ))
            .hint("pass a .fvfm directory containing meta.json and features.bin (or a comma-separated list of directories)"));
        }
        out.push(absolute(&dir.to_string_lossy()));
    }
    Ok(folo_data::VfmStore::format_spec(&out))
}

/// Opens the dataset of a run. One with a start record (`recorded`) reads every image and label of it first, so a
/// `cache` that it cannot use is refused before that.
fn open_data(
    data: &str,
    format: folo_data::Format,
    recorded: bool,
    cache: CacheArg,
    out: Out,
) -> Result<(folo_data::LoadedDataset, String), CliError> {
    if !recorded {
        return open_dataset(data, format);
    }
    folo_vision::train::check_start_record_cache(cache.into()).map_err(|e| engine_error("train", e))?;
    out.human("start record: reading every image and label of the dataset…");
    open_dataset_recorded(data, format)
}

fn train_data(ds: &folo_data::LoadedDataset) -> Result<TrainData, CliError> {
    if ds.train.is_empty() {
        return Err(rt_err("invalid_dataset", "the dataset has no training images")
            .hint("YOLO datasets need images/train (or a `train:` entry in data.yaml)"));
    }
    Ok(TrainData {
        train: Arc::new(ds.split(Split::Train).clone()),
        val: Arc::new(ds.split(Split::Val).clone()),
        classes: ds.classes.clone(),
    })
}

/// Atomically creates `<project>/<name>` (or `<name>2`, `<name>3`, …) and claims it with [`RunClaim`].
pub(crate) fn reserve_dir(project: &Path, name: &str) -> std::io::Result<(PathBuf, RunClaim)> {
    std::fs::create_dir_all(project)?;
    for i in 1.. {
        let dir = if i == 1 { project.join(name) } else { project.join(format!("{name}{i}")) };
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                let claim = RunClaim::take(&dir)
                    .and_then(|c| c.ok_or_else(|| std::io::Error::other("the new folder is locked")))
                    .inspect_err(|_| {
                        let _ = std::fs::remove_dir_all(&dir);
                    })?;
                return Ok((dir, claim));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    unreachable!("some suffix is free")
}

#[cfg(test)]
mod tests;
