//! The start of a training run, as far as the tasks share it: the flags they all take, `--set`, the weights to start
//! from, the split to evaluate on, and what `config.json` and the first log lines say.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use folo_api::{LogLevel, json};
use folo_core::{Device, Tensor};
use folo_data::LoadReport;
use folo_data::dataset::task::Unreadable;
use folo_nn::io::{FoloFile, ModelConfig, ModelFile, Purpose};
use folo_nn::{DecayKind, LrSchedule, Module};
use folo_vision::TrainConfig;
use folo_vision::train::{SHORT_RUN_STEPS, can_place, is_all_gpus_spec, resolve_device, schedule_warnings};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::run::{LogLines, Plan};
use super::{Evaluation, Task, a};
use crate::bench::{rt_err, usage_err};
use crate::cli::{BatchArg, FormatArg, SplitArg, TrainArgs};
use crate::engine::{dataset_name, engine_error, init_device, no_images, weights_error};
use crate::output::{CliError, invalid_config};
use crate::train::absolute;

/// The `folo train` flags of every task.
pub(super) const TRAIN_FLAGS: [&str; 19] = [
    "task",
    "data",
    "model",
    "weights",
    "name",
    "epochs",
    "batch",
    "imgsz",
    "device",
    "optimizer",
    "lr0",
    "lrf",
    "warmup_epochs",
    "patience",
    "seed",
    "fliplr",
    "set",
    "project",
    "json_events",
];

/// What a dataset without training images needs.
pub(super) const YOLO_HINT: &str = "YOLO datasets need images/train (or a `train:` entry in data.yaml)";

/// Refuses values of the common flags that only detectors take, and returns the batch size.
pub(super) fn batch_size(args: &TrainArgs, task: &str) -> Result<usize, CliError> {
    let BatchArg::Fixed(batch) = args.batch else {
        return Err(usage_err(format!("--batch auto is for detectors: give {task} models a batch size"))
            .hint("the default is --batch 16"));
    };
    if args.device.contains(',') || is_all_gpus_spec(&args.device) {
        return Err(usage_err(format!("{task} models train on one device, not on {}", args.device))
            .hint("pass auto, cpu or gpu:<n> to --device"));
    }
    Ok(batch as usize)
}

/// Refuses `--format` for anything but the YOLO datasets that a task reads.
pub(super) fn yolo_only(args: &TrainArgs, task: &str) -> Result<(), CliError> {
    if matches!(args.format, FormatArg::Auto | FormatArg::Yolo) {
        return Ok(());
    }
    Err(usage_err(format!("{task} models train on YOLO datasets only"))
        .hint("leave out --format and pass a YOLO folder or data.yaml to --data"))
}

/// The dataset named by `--data`.
pub(super) fn data_arg(args: &TrainArgs) -> &str {
    args.data.as_deref().expect("clap requires --data without --resume")
}

/// The device of `--device`, ready to train on, with `model` moved onto it.
pub(super) fn place_train(args: &TrainArgs, model: &mut dyn Module) -> Result<Device, CliError> {
    let eng = |e| engine_error("train", e);
    init_device(&args.device);
    let device = resolve_device(&args.device).map_err(eng)?;
    can_place(device).map_err(eng)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;
    Ok(device)
}

/// Converts a task's training config (`TaskTrainConfig` or `DepthTrainConfig`) into a [`TrainConfig`] for
/// shared detector range checks and short-run warnings.
macro_rules! as_detector_cfg {
    ($cfg:expr, $patience:expr) => {{
        let cfg = $cfg;
        folo_vision::TrainConfig {
            epochs: u32::try_from(cfg.epochs).unwrap_or(u32::MAX),
            batch: cfg.batch,
            nbs: cfg.nbs,
            imgsz: cfg.imgsz,
            lr0: cfg.lr0,
            lrf: cfg.lrf,
            momentum: cfg.momentum,
            weight_decay: cfg.weight_decay,
            warmup_epochs: cfg.warmup_epochs,
            warmup_bias_lr: cfg.warmup_bias_lr,
            warmup_momentum: cfg.warmup_momentum,
            clip_grad_norm: cfg.clip_grad_norm,
            patience: $patience,
            seed: cfg.seed,
            augment: folo_data::AugmentConfig { fliplr: cfg.flip_lr, ..Default::default() },
            ..Default::default()
        }
    }};
}
pub(super) use as_detector_cfg;

/// Reports newly discovered unreadable training images once per count increase.
pub(super) fn training_unreadable(
    unreadable: &std::collections::BTreeMap<usize, String>,
    skipped: &mut usize,
    path_of: impl FnOnce(usize) -> String,
) -> Option<String> {
    if unreadable.len() <= *skipped {
        return None;
    }
    *skipped = unreadable.len();
    let (&index, reason) = unreadable.iter().next()?;
    let file = path_of(index);
    Some(format!("{} training image(s) could not be read; the first: {file}: {reason}", unreadable.len()))
}

/// The error of a `--set` that cannot be used. `example` is one that works, for the hint.
pub(super) fn bad_set(message: String, example: &str) -> CliError {
    invalid_config(message).hint(format!(
        "--set takes KEY=VALUE with a key of the run's config.json `train` object, e.g. --set {example}"
    ))
}

/// Whether `--set` gives this key a value.
pub(super) fn sets(sets: &[String], key: &str) -> bool {
    sets.iter().filter_map(|set| set.split_once('=')).any(|(name, _)| name.trim() == key)
}

/// Applies `--set KEY=VALUE` to `settings`, the `train` object of `config.json`, and reads it back.
pub(super) fn apply_sets<S: DeserializeOwned>(
    mut settings: Value,
    sets: &[String],
    example: &str,
) -> Result<S, CliError> {
    let bad = |message| bad_set(message, example);
    for set in sets {
        let (key, raw) =
            set.split_once('=').ok_or_else(|| bad(format!("--set {set}: expected KEY=VALUE")))?;
        let (key, raw) = (key.trim(), raw.trim());
        let mut slot = &mut settings;
        for part in key.split('.') {
            let known = slot.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "));
            slot = slot.get_mut(part).ok_or_else(|| {
                let known = known.map_or_else(String::new, |k| format!(" (there are: {k})"));
                bad(format!("--set {key}: no training key `{part}`{known}"))
            })?;
        }
        // Whole groups would lose the keys that the value leaves out.
        if slot.is_object() {
            return Err(bad(format!("--set {key}: name one key of the group, as in {key}.<key>=<value>")));
        }
        *slot = serde_json::from_str(raw).unwrap_or_else(|_| raw.into());
    }
    serde_json::from_value(settings).map_err(|e| bad(format!("--set: {e}")))
}

/// Warnings for a run too short to learn from, as for a detector. `like` holds the run's settings.
pub(super) fn short_run_warnings(
    like: &TrainConfig,
    images: usize,
    from_scratch: bool,
) -> folo_vision::Result<Vec<String>> {
    let schedule = LrSchedule::new(
        DecayKind::Linear,
        like.epochs.into(),
        steps_per_epoch(like, images),
        like.lrf,
        like.warmup_epochs,
        like.warmup_bias_lr,
        like.warmup_momentum,
    )?;
    Ok(schedule_warnings(like, &schedule, images, from_scratch))
}

/// As [`short_run_warnings`], for a `kind` of model whose records have no mAP. One that had too few steps gives `result`.
pub(super) fn own_short_run_warnings(
    kind: &str,
    result: &str,
    like: &TrainConfig,
    images: usize,
    from_scratch: bool,
) -> folo_vision::Result<Vec<String>> {
    let steps = u64::from(like.epochs) * steps_per_epoch(like, images);
    let short = (from_scratch && steps < SHORT_RUN_STEPS).then(|| {
        format!(
            "this run takes only {steps} optimizer steps; a {kind} trained from scratch usually needs a few hundred to \
             learn anything, so expect {result}. Train for more epochs, add images, or start from pretrained weights"
        )
    });
    // The detector's own warning about this speaks of its mAP.
    Ok(short.into_iter().chain(short_run_warnings(like, images, false)?).collect())
}

/// Optimizer steps per epoch on `images` images.
pub(super) fn steps_per_epoch(like: &TrainConfig, images: usize) -> u64 {
    images.div_ceil(like.batch).div_ceil(like.accumulate()) as u64
}

/// The file that a run starts from.
pub(super) struct Source {
    /// As it was given.
    pub(super) given: String,
    pub(super) path: PathBuf,
    pub(super) file: FoloFile,
}

impl Source {
    /// As for a detector, only `--weights` or a `.folo` file as `--model` asks for a transfer.
    pub(super) fn of(args: &TrainArgs) -> Result<Option<Source>, CliError> {
        let given = args.weights.as_deref().or_else(|| args.model.ends_with(".folo").then_some(&args.model));
        let Some(given) = given else { return Ok(None) };
        let path = crate::weights::resolve(Path::new(given))?;
        let file = FoloFile::open(&path).map_err(|e| weights_error("train", &path, e))?;
        // `--set` has no key here for the averaged weights, so the way to them is a file that has only those.
        let averaged = "folo export --format weights writes them to a new file that training can start from";
        folo_vision::train::check_start(&path, &file, averaged).map_err(|e| engine_error("train", e))?;
        Ok(Some(Source { given: given.to_string(), path, file }))
    }

    /// Says that a model of `task` cannot start from this file, only from what `from` names.
    pub(super) fn refuse(&self, task: &str, from: &str) -> CliError {
        let kind = self.file.task().to_string();
        usage_err(format!("{} is {} model, so --task {task} cannot start from it", self.given, a(&kind)))
            .hint(format!("start from {from}"))
    }
}

/// Where the first weights of a detector with something added come from.
pub(super) enum Start<M> {
    Scratch,
    Detector(PathBuf, Box<ModelFile>),
    /// A model of the same task.
    Task(PathBuf, Box<M>),
}

impl<M> Start<M> {
    pub(super) fn of<T: Task<Model = M>>(args: &TrainArgs) -> Result<Self, CliError> {
        let Some(source) = Source::of(args)? else { return Ok(Start::Scratch) };
        let task = source.file.task();
        if !task.is_detect() && task.as_str() != T::NAME {
            return Err(source.refuse(T::NAME, &format!("a detector or {} model", a(T::NAME))));
        }
        let Source { path, file, .. } = source;
        if task.is_detect() {
            let file = file.into_model_file().map_err(|e| weights_error("train", &path, e))?;
            return Ok(Start::Detector(path, Box::new(file)));
        }
        // Loading it checks its metadata and tensors as for the other commands.
        let model = T::load(&file, Purpose::Training).map_err(|e| engine_error("train", e))?;
        Ok(Start::Task(path, Box::new(model)))
    }

    pub(super) fn path(&self) -> Option<&Path> {
        match self {
            Start::Scratch => None,
            Start::Detector(path, _) | Start::Task(path, _) => Some(path),
        }
    }
}

/// The config of an architecture such as `folo-n` or `folo2-s`. The caller sets the classes.
pub(super) fn scratch_config(arch: &str) -> folo_vision::Result<ModelConfig> {
    let named = TrainConfig { arch: arch.into(), ..Default::default() };
    let scale = named.scale()?;
    Ok(if named.is_v2() { ModelConfig::new_v2(scale, 1)? } else { ModelConfig::new(scale, 1)? })
}

/// Copies the tensors of `source` that fit to `model`, and returns how many did. `same` says whether a tensor means the
/// same in both: an output with another meaning stays fresh, also when it has the same size.
pub(super) fn copy_fitting(
    source: &dyn Module,
    model: &dyn Module,
    same: impl Fn(&str) -> bool,
) -> folo_vision::Result<usize> {
    let _guard = folo_core::no_grad();
    let from: HashMap<_, _> = source.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    let mut copied = 0;
    for to in model.named_tensors() {
        let fits = |value: &&Tensor| same(&to.name) && value.dims() == to.tensor.dims();
        if let Some(value) = from.get(&to.name).filter(fits) {
            to.tensor.copy_from(value)?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// The log line for `loaded` tensors of `model` that come from the file at `path`.
pub(super) fn transferred(loaded: usize, model: &dyn Module, path: &Path) -> (LogLevel, String) {
    let total = model.named_tensors().len();
    (LogLevel::Info, format!("{loaded} of {total} tensors come from {}", json::path(path)))
}

/// A run about to start.
pub(super) struct About<'a> {
    pub(super) task: &'static str,
    pub(super) arch: String,
    pub(super) device: Device,
    /// The file it starts from.
    pub(super) weights: Option<String>,
    /// None for a task without classes.
    pub(super) classes: &'a [String],
    /// Training and validation images.
    pub(super) images: [usize; 2],
    pub(super) report: &'a LoadReport,
    pub(super) epochs: usize,
    /// The `train` object of `config.json`.
    pub(super) settings: Value,
    /// Log lines about the weights.
    pub(super) log: LogLines,
    pub(super) warnings: Vec<String>,
}

impl About<'_> {
    pub(super) fn plan(self, args: &TrainArgs) -> Plan {
        let About { task, arch, device, weights, classes, images: [train, val], report, mut log, .. } = self;
        let data = data_arg(args);
        let config = json!({
            "task": task, "arch": arch, "dataset": absolute(data), "classes": classes, "weights": weights,
            "device": device.to_string(), "patience": args.patience, "train": self.settings,
        });
        let classes = if classes.is_empty() { String::new() } else { format!(", {} classes", classes.len()) };
        let images = format!("{train} training and {val} validation images");
        log.push((LogLevel::Info, format!("{arch} on {device}: {images}{classes}")));
        let mut warn = |message| log.push((LogLevel::Warn, message));
        if let Some(first) = report.issues.first() {
            let (n, path) = (report.issues.len(), json::path(&first.path));
            warn(format!("the dataset has {n} problem(s); the first: {path}: {}", first.message));
        }
        if val == 0 {
            warn("the dataset has no validation images; validating on the training split".into());
        }
        self.warnings.into_iter().for_each(warn);
        let name =
            format!("{}-{}", dataset_name(Path::new(data)), arch.strip_prefix("folo-").unwrap_or(&arch));
        Plan { task, name, epochs: self.epochs, config, log }
    }
}

/// The split of `splits` (train, val and test) to evaluate `on`. `len` counts its images, and `report` has the problems
/// found while loading them.
pub(super) fn pick<D>(
    on: &Evaluation<'_>,
    splits: [D; 3],
    report: &LoadReport,
    len: impl Fn(&D) -> usize,
) -> Result<D, CliError> {
    let [train, val, test] = splits;
    let data = match on.split {
        SplitArg::Train => train,
        SplitArg::Val => val,
        SplitArg::Test => test,
    };
    if len(&data) == 0 {
        return Err(no_images(on.data, on.split.into(), report)
            .hint("pass --split train, val or test for a split that has images"));
    }
    Ok(data)
}

/// Says that an evaluation goes without these images.
pub(super) fn unreadable(images: &[Unreadable]) -> Option<String> {
    let (n, first) = (images.len(), images.first()?);
    Some(format!("{n} image(s) could not be read and are left out: {}", first.reason))
}

/// Says that class ids of the dataset and the model may not mean the same.
pub(super) fn other_classes(data: &[String], model: &[String]) -> Option<String> {
    (data != model).then(|| {
        format!(
            "the dataset's classes {data:?} differ from the model's {model:?}; class ids are compared as is"
        )
    })
}

/// The error of a dataset without training images.
pub(super) fn no_training_images(hint: &str) -> CliError {
    rt_err("invalid_dataset", "the dataset has no training images").hint(hint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(arg: &str) -> Result<Value, CliError> {
        apply_sets(json!({ "epochs": 1, "loss": { "gain": 2.0 } }), &[arg.to_string()], "epochs=9")
    }

    #[test]
    fn sets_change_keys_at_any_depth() {
        assert_eq!(set("loss.gain = 3").unwrap(), json!({ "epochs": 1, "loss": { "gain": 3 } }));
        assert_eq!(set("epochs=many").unwrap()["epochs"], "many");
    }

    #[test]
    fn a_wrong_set_names_its_key() {
        for (arg, needle) in [
            ("epochs", "KEY=VALUE"),
            ("mosaic=1", "no training key `mosaic` (there are: epochs, loss)"),
            ("loss.nope=1", "no training key `nope` (there are: gain)"),
            ("epochs.x=1", "no training key `x`"),
            ("loss={}", "name one key of the group"),
        ] {
            let e = set(arg).unwrap_err();
            assert_eq!(e.code, "invalid_config");
            assert!(e.message.contains(needle), "{arg}: {}", e.message);
            assert!(e.hint.unwrap().ends_with("--set epochs=9"));
        }
        let e = apply_sets::<Vec<u8>>(json!({ "epochs": 1 }), &[], "x=1").unwrap_err();
        assert!(e.message.starts_with("--set: "), "{}", e.message);
    }
}
