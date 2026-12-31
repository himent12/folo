//! Training and evaluation of tasks that are a detector with an extra head: `folo_vision`'s `TaskModel`s.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use folo_api::{LogLevel, json};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::AugmentConfig;
use folo_data::dataset::task::{
    LoadedTask, TaskDataset, TaskFiles, TaskLabel, TaskLoaderConfig, Unreadable, epoch_batches,
};
use folo_nn::io::{
    CustomMetadata, FileMetadata, FoloFile, ModelConfig, ModelFile, Purpose, is_class_output,
    save_weights_any,
};
use folo_nn::{DecayKind, LrSchedule, Module};
use folo_vision::segment::{ApReport, TaskModel, TaskTrainConfig, TaskTrainer};
use folo_vision::train::{
    can_place, f32_decimal, is_all_gpus_spec, resolve_device, rfc3339_now, schedule_warnings,
};
use folo_vision::val::val_metrics;
use folo_vision::{Detector, EvalReport, TrainConfig};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::run::{Epoch, Epochs, LogLines, Plan};
use super::{Evaluation, Measured, Task, check_flags, run};
use crate::bench::{rt_err, usage_err};
use crate::cli::{BatchArg, FormatArg, OptimizerArg, SplitArg, TrainArgs};
use crate::engine::{dataset_name, engine_error, init_device, open_path};
use crate::infer::weights_error;
use crate::output::{CliError, Out, invalid_config};
use crate::train::absolute;

/// The `folo train` flags of these tasks.
const TRAIN_FLAGS: [&str; 20] = [
    "task",
    "data",
    "format",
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

type Label<T> = <<T as Task>::Model as TaskModel>::Label;
type Loss<T> = <<T as Task>::Model as TaskModel>::LossConfig;

/// What training and evaluation need to know about such a task.
pub(super) trait HeadTask:
    Task<Model: TaskModel<LossConfig: Default + Serialize + DeserializeOwned>>
{
    fn open(path: &Path) -> folo_data::Result<LoadedTask<Label<Self>>>;
    /// Adds a fresh head to a detector, for labels of `layout`. `source` is the model that its weights will come from.
    fn attach(
        detector: Detector,
        layout: &<Label<Self> as TaskLabel>::Layout,
        source: Option<&Self::Model>,
        rng: &mut Rng,
    ) -> folo_vision::Result<Self::Model>;
    /// Whether the numbers that the head's tensor `name` computes mean something else in `source` than in `model`.
    fn redefines(_source: &Self::Model, _model: &Self::Model, _name: &str) -> bool {
        false
    }
    fn metadata(model: &Self::Model) -> folo_vision::Result<CustomMetadata>;
    fn measured(report: <Self::Model as TaskModel>::Report) -> Measured;
}

/// `folo train --task <T>`.
pub(super) fn train<T: HeadTask>(args: &TrainArgs, out: Out) -> Result<(), CliError> {
    check_flags("train", T::NAME, &args.explicit, &TRAIN_FLAGS)?;
    let eng = |e| engine_error("train", e);
    let (cfg, loss) = settings::<T>(args)?;
    let start = Start::<T>::of(args)?;
    let data_arg = args.data.as_deref().expect("clap requires --data without --resume");
    let data = open::<T>(data_arg)?;
    if data.train.is_empty() {
        return Err(rt_err("invalid_dataset", "the dataset has no training images")
            .hint("YOLO datasets need images/train (or a `train:` entry in data.yaml)"));
    }
    init_device(&args.device);
    let device = resolve_device(&args.device).map_err(eng)?;
    can_place(device).map_err(eng)?;
    let weights = start.path().map(json::path);
    let from_scratch = weights.is_none();
    let (mut model, mut log) = start.build(&args.model, &data, cfg.seed)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;

    let arch = format!("{}-{}", model.detector().arch(), T::NAME);
    let mut train = serde_json::to_value(&cfg).expect("the settings serialize");
    train["loss"] = serde_json::to_value(&loss).expect("the settings serialize");
    let config = json!({
        "task": T::NAME, "arch": arch, "dataset": absolute(data_arg), "classes": data.classes,
        "weights": weights, "device": device.to_string(), "patience": args.patience,
        "train": train,
    });
    log.push((
        LogLevel::Info,
        format!(
            "{arch} on {device}: {} training and {} validation images, {} classes",
            data.train.len(),
            data.val.len(),
            data.classes.len()
        ),
    ));
    if let Some(first) = data.report.issues.first() {
        let (n, path) = (data.report.issues.len(), json::path(&first.path));
        log.push((
            LogLevel::Warn,
            format!("the dataset has {n} problem(s); the first: {path}: {}", first.message),
        ));
    }
    if data.val.is_empty() {
        let message = "the dataset has no validation images; validating on the training split";
        log.push((LogLevel::Warn, message.into()));
    }
    let short = short_run_warnings(&cfg, args.patience, data.train.len(), from_scratch).map_err(eng)?;
    log.extend(short.into_iter().map(|w| (LogLevel::Warn, w)));
    let name =
        format!("{}-{}", dataset_name(Path::new(data_arg)), arch.strip_prefix("folo-").unwrap_or(&arch));
    let plan = Plan { task: T::NAME, name, epochs: cfg.epochs, config, log };
    let trainer = TaskTrainer::new(model, loss, cfg.clone(), data.train.len()).map_err(eng)?;
    run::train(args, plan, Training::<T> { data, trainer, cfg, skipped: 0 }, out)
}

fn open<T: HeadTask>(arg: &str) -> Result<LoadedTask<Label<T>>, CliError> {
    let path = Path::new(arg);
    let accepted = format!("a YOLO dataset folder with {} labels, or its data.yaml", T::NAME);
    open_path(path, arg, &accepted, || T::open(path))
}

/// The settings of the flags and of `--set`, checked as for a detector.
fn settings<T: HeadTask>(args: &TrainArgs) -> Result<(TaskTrainConfig, Loss<T>), CliError> {
    let task = T::NAME;
    let BatchArg::Fixed(batch) = args.batch else {
        return Err(usage_err(format!("--batch auto is for detectors: give {task} models a batch size"))
            .hint("the default is --batch 16"));
    };
    if !matches!(args.format, FormatArg::Auto | FormatArg::Yolo) {
        return Err(usage_err(format!("{task} models train on YOLO datasets only"))
            .hint("leave out --format and pass a YOLO folder or data.yaml to --data"));
    }
    if args.optimizer == OptimizerArg::Musgd {
        return Err(usage_err(format!("--optimizer musgd is for detectors: {task} models use sgd or adamw"))
            .hint("the default, auto, is sgd here"));
    }
    if args.device.contains(',') || is_all_gpus_spec(&args.device) {
        return Err(usage_err(format!("{task} models train on one device, not on {}", args.device))
            .hint("pass auto, cpu or gpu:<n> to --device"));
    }
    let cfg = TaskTrainConfig {
        epochs: args.epochs as usize,
        batch: batch as usize,
        imgsz: args.imgsz,
        adamw: args.optimizer == OptimizerArg::Adamw,
        lr0: f32_decimal(args.lr0),
        lrf: args.lrf,
        warmup_epochs: args.warmup_epochs,
        flip_lr: args.fliplr,
        seed: args.seed,
        ..Default::default()
    };
    let (cfg, loss) = apply_sets(cfg, Loss::<T>::default(), &args.set)?;
    // The detection trainer knows the range of each setting.
    as_detector(&cfg, args.patience).validate().map_err(|e| engine_error("train", e))?;
    Ok((cfg, loss))
}

/// The settings as those of a detector's run, for its checks and warnings.
fn as_detector(cfg: &TaskTrainConfig, patience: u32) -> TrainConfig {
    TrainConfig {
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
        patience,
        seed: cfg.seed,
        augment: AugmentConfig { fliplr: cfg.flip_lr, ..Default::default() },
        ..Default::default()
    }
}

/// Warnings for a run too short to learn from, as for a detector.
fn short_run_warnings(
    cfg: &TaskTrainConfig,
    patience: u32,
    images: usize,
    from_scratch: bool,
) -> folo_vision::Result<Vec<String>> {
    let like = as_detector(cfg, patience);
    let steps = images.div_ceil(cfg.batch).div_ceil(like.accumulate()) as u64;
    let schedule = LrSchedule::new(
        DecayKind::Linear,
        cfg.epochs as u64,
        steps,
        cfg.lrf,
        cfg.warmup_epochs,
        cfg.warmup_bias_lr,
        cfg.warmup_momentum,
    )?;
    Ok(schedule_warnings(&like, &schedule, images, from_scratch))
}

/// Applies `--set KEY=VALUE` to the settings and, below `loss.`, to those of the loss.
fn apply_sets<L: Serialize + DeserializeOwned>(
    cfg: TaskTrainConfig,
    loss: L,
    sets: &[String],
) -> Result<(TaskTrainConfig, L), CliError> {
    let bad = |message: String| {
        invalid_config(message).hint(
            "--set takes KEY=VALUE with a key of the run's config.json `train` object, e.g. --set loss.detect.box_gain=5",
        )
    };
    let mut all = serde_json::to_value(&cfg).expect("the settings serialize");
    all["loss"] = serde_json::to_value(&loss).expect("the settings serialize");
    for set in sets {
        let (key, raw) =
            set.split_once('=').ok_or_else(|| bad(format!("--set {set}: expected KEY=VALUE")))?;
        let (key, raw) = (key.trim(), raw.trim());
        let mut slot = &mut all;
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
    let loss = all.as_object_mut().and_then(|o| o.remove("loss")).expect("set above");
    let wrong = |e: serde_json::Error| bad(format!("--set: {e}"));
    Ok((serde_json::from_value(all).map_err(wrong)?, serde_json::from_value(loss).map_err(wrong)?))
}

/// Where the first weights come from.
enum Start<T: HeadTask> {
    Scratch,
    Detector(PathBuf, Box<ModelFile>),
    /// A model of the same task.
    Task(PathBuf, Box<T::Model>),
}

impl<T: HeadTask> Start<T> {
    /// As for a detector, only `--weights` or a `.folo` file as `--model` asks for a transfer.
    fn of(args: &TrainArgs) -> Result<Self, CliError> {
        let given = args.weights.as_deref().or_else(|| args.model.ends_with(".folo").then_some(&args.model));
        let Some(given) = given else { return Ok(Start::Scratch) };
        let path = crate::weights::resolve(Path::new(given))?;
        let wrong = |e| weights_error("train", &path, e);
        let file = FoloFile::open(&path).map_err(wrong)?;
        let task = file.task();
        if task.is_detect() {
            let file = file.into_model_file().map_err(wrong)?;
            return Ok(Start::Detector(path, Box::new(file)));
        }
        if task.as_str() != T::NAME {
            return Err(usage_err(format!(
                "{given} is a {task} model, so --task {} cannot start from it",
                T::NAME
            ))
            .hint(format!("start from a detector or a {} model", T::NAME)));
        }
        // Loading it checks its metadata and tensors as for the other commands.
        let model = T::load(&file, Purpose::Training).map_err(|e| engine_error("train", e))?;
        Ok(Start::Task(path, Box::new(model)))
    }

    fn path(&self) -> Option<&Path> {
        match self {
            Start::Scratch => None,
            Start::Detector(path, _) | Start::Task(path, _) => Some(path),
        }
    }

    /// The model for the classes and labels of `data`, on the CPU, with all weights of the file that fit. Takes `self`,
    /// so that a source model does not stay in memory while the new one trains.
    fn build(
        self,
        arch: &str,
        data: &LoadedTask<Label<T>>,
        seed: u64,
    ) -> Result<(T::Model, LogLines), CliError> {
        let eng = |e: folo_vision::Error| engine_error("train", e);
        let nn = |e: folo_nn::Error| eng(e.into());
        let base = match &self {
            Start::Scratch => scratch_config(arch).map_err(eng)?,
            Start::Detector(_, file) => file.metadata().config.clone(),
            Start::Task(_, source) => source.detector().metadata().map_err(nn)?.config,
        };
        // The one-to-one head has no counterpart in these tasks.
        let config = ModelConfig { num_classes: data.classes.len(), head: "o2m".into(), ..base };
        let rng = &mut Rng::seed(seed);
        let mut detector = Detector::from_model_config(&config, rng).map_err(nn)?;
        detector.set_classes(data.classes.clone()).map_err(nn)?;
        let source = match &self {
            Start::Task(_, source) => Some(&**source),
            _ => None,
        };
        let model = |detector, rng: &mut Rng| T::attach(detector, &data.layout, source, rng).map_err(eng);
        let (model, loaded, total) = match &self {
            Start::Scratch => return Ok((model(detector, rng)?, Vec::new())),
            Start::Detector(_, file) => {
                let loaded = detector.transfer_from(file).map_err(nn)?.loaded.len();
                let total = detector.named_tensors().len();
                (model(detector, rng)?, loaded, total)
            }
            Start::Task(_, source) => {
                let model = model(detector, rng)?;
                let loaded = transfer::<T>(source, &model).map_err(eng)?;
                let total = model.named_tensors().len();
                (model, loaded, total)
            }
        };
        let from = self.path().map(json::path).unwrap_or_default();
        Ok((model, vec![(LogLevel::Info, format!("{loaded} of {total} tensors come from {from}"))]))
    }
}

/// The config of an architecture such as `folo-n` or `folo2-s`. The caller sets the classes.
fn scratch_config(arch: &str) -> folo_vision::Result<ModelConfig> {
    let named = TrainConfig { arch: arch.into(), ..Default::default() };
    let scale = named.scale()?;
    Ok(if named.is_v2() { ModelConfig::new_v2(scale, 1)? } else { ModelConfig::new(scale, 1)? })
}

/// Copies the tensors of `source` that fit to `model`, and returns how many did. Outputs with another meaning stay
/// fresh, also when they have the same size: those for the classes when the classes are others, and those that
/// [`HeadTask::redefines`] names.
fn transfer<T: HeadTask>(source: &T::Model, model: &T::Model) -> folo_vision::Result<usize> {
    let _guard = folo_core::no_grad();
    let classes = source.detector().classes() == model.detector().classes();
    let from: HashMap<_, _> = source.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    let mut copied = 0;
    for to in model.named_tensors() {
        let same = (classes || !is_class_output(&to.name)) && !T::redefines(source, model, &to.name);
        let fits = |value: &&Tensor| same && value.dims() == to.tensor.dims();
        if let Some(value) = from.get(&to.name).filter(fits) {
            to.tensor.copy_from(value)?;
            copied += 1;
        }
    }
    Ok(copied)
}

struct Training<T: HeadTask> {
    data: LoadedTask<Label<T>>,
    trainer: TaskTrainer<T::Model>,
    cfg: TaskTrainConfig,
    /// How many unreadable training images were reported.
    skipped: usize,
}

impl<T: HeadTask> Epochs for Training<T> {
    fn batches(&self) -> usize {
        self.data.train.len().div_ceil(self.cfg.batch)
    }

    fn epoch(
        &mut self,
        epoch: usize,
        go_on: &mut dyn FnMut(usize) -> bool,
    ) -> folo_vision::Result<Option<Epoch>> {
        let TaskTrainConfig { batch, imgsz, seed, flip_lr, .. } = self.cfg;
        let loader = TaskLoaderConfig { batch_size: batch, imgsz, seed, shuffle: true, flip_lr };
        let train = &self.data.train;
        let (mut loss, mut total): (Vec<(&'static str, f32)>, _) = (Vec::new(), 0.0);
        for (i, batch) in epoch_batches(train, &loader, epoch)?.enumerate() {
            let batch = batch?;
            let share = batch.shape[0] as f32 / train.len() as f32;
            let items = self.trainer.step(batch)?.items;
            let [first, second] = items.task;
            let detect = [("box", items.detect.box_), ("cls", items.detect.cls), ("dfl", items.detect.dfl)];
            let terms = detect.into_iter().chain([("aux", items.aux), first, second]);
            if loss.is_empty() {
                loss = terms.clone().map(|(name, _)| (name, 0.0)).collect();
            }
            for (sum, (_, value)) in loss.iter_mut().zip(terms) {
                sum.1 += share * value;
            }
            total += share * items.total();
            if !go_on(i + 1) {
                return Ok(None);
            }
        }
        self.trainer.update()?;
        let model = self.trainer.model();
        // Only v2 detectors, and others with GO-LSD, have this term.
        loss.retain(|&(name, value)| name != "aux" || value != 0.0 || model.detector().is_v2());
        model.eval();
        let on = if self.data.val.is_empty() { train } else { &self.data.val };
        let mut val = T::measured(model.validate(on, imgsz, self.cfg.batch)?);
        let unreadable = self.trainer.unreadable();
        if unreadable.len() > self.skipped {
            let n = unreadable.len();
            let list = unreadable.iter().map(|(&index, reason)| Unreadable { index, reason: reason.clone() });
            val.warnings.extend(unreadable_warning("training", train, list.collect()));
            self.skipped = n;
        }
        Ok(Some(Epoch { loss, total, val }))
    }

    fn save(&self, path: &Path, metrics: &Value) -> folo_vision::Result<()> {
        let model = self.trainer.model();
        let mut meta = T::metadata(model)?;
        (meta.metrics, meta.created) = (Some(metrics.clone()), Some(rfc3339_now()));
        Ok(save_weights_any(path, &FileMetadata::Custom(meta), model)?)
    }
}

fn unreadable_warning<L: TaskLabel>(
    split: &str,
    data: &TaskFiles<L>,
    unreadable: Vec<Unreadable>,
) -> Option<String> {
    let first = unreadable.first()?;
    let file = data.entries().get(first.index).map(|e| json::path(&e.image)).unwrap_or_default();
    let n = unreadable.len();
    Some(format!("{n} {split} image(s) could not be read; the first: {file}: {}", first.reason))
}

/// `folo val` of a model of `T`.
pub(super) fn evaluate<T: HeadTask>(model: &T::Model, on: &Evaluation<'_>) -> Result<Measured, CliError> {
    let data = open::<T>(on.data)?;
    let (split, name) = match on.split {
        SplitArg::Train => (&data.train, "train"),
        SplitArg::Val => (&data.val, "val"),
        SplitArg::Test => (&data.test, "test"),
    };
    if split.is_empty() {
        return Err(rt_err("invalid_dataset", format!("the dataset has no {name} images"))
            .hint("pass --split train, val or test for a split that has images"));
    }
    let report = model.validate(split, on.imgsz, on.batch).map_err(|e| engine_error("val", e))?;
    let mut measured = T::measured(report);
    let classes = model.detector().classes();
    if data.classes != classes {
        measured.warnings.push(format!(
            "the dataset's classes {:?} differ from the model's {classes:?}; class ids are compared as is",
            data.classes
        ));
    }
    Ok(measured)
}

/// The names under which a task's own metrics are reported.
pub(super) struct Names {
    /// The key of their object in the records.
    pub(super) key: &'static str,
    /// The path of the metric that picks `best.folo`.
    pub(super) fitness: &'static str,
    /// Their two columns in tables, after those of the boxes.
    pub(super) columns: [&'static str; 2],
}

/// Joins the metrics of the boxes with a task's own.
pub(super) fn measured(
    names: &Names,
    boxes: &EvalReport,
    own: &ApReport,
    unreadable: &[Unreadable],
) -> Measured {
    let mut metrics = serde_json::to_value(val_metrics(boxes)).expect("metrics serialize");
    let own_classes = own
        .per_class
        .iter()
        .map(|c| json!({ "class": c.class, "map50": c.map50, "map50_95": c.map50_95, "truths": c.truths }));
    metrics[names.key] = json!({
        "map50": own.map50, "map50_95": own.map50_95, "map_per_iou": own.map_per_iou, "recall": own.recall,
        "per_class": own_classes.collect::<Vec<_>>(),
    });
    let of_class =
        |c: u32| own.per_class.iter().find(|o| o.class == c).map_or([0.0; 2], |o| [o.map50, o.map50_95]);
    let per_class = boxes.per_class.iter().map(|b| {
        let [map50, map50_95] = of_class(b.class);
        (b.class, vec![b.map50, b.map50_95, map50, map50_95])
    });
    let warnings = unreadable.first().map(|first| {
        format!("{} image(s) could not be read and are left out: {}", unreadable.len(), first.reason)
    });
    Measured {
        images: boxes.num_images,
        objects: boxes.num_truths,
        metrics,
        fitness: (names.fitness, f64::from(own.map50_95)),
        columns: ["box mAP50", "box mAP50-95"].into_iter().chain(names.columns).collect(),
        overall: vec![boxes.map50, boxes.map50_95, own.map50, own.map50_95],
        per_class: per_class.collect(),
        warnings: warnings.into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use folo_data::dataset::pose::KeypointLayout;
    use folo_vision::pose::FoloPoseModel;
    use folo_vision::segment::SegLossConfig;

    use super::*;
    use crate::task::pose::Pose;

    fn set(sets: &[&str]) -> Result<(TaskTrainConfig, SegLossConfig), CliError> {
        let sets: Vec<_> = sets.iter().map(|s| (*s).to_string()).collect();
        apply_sets(TaskTrainConfig::default(), SegLossConfig::default(), &sets)
    }

    #[test]
    fn sets_change_training_and_loss_keys() {
        let (cfg, loss) = set(&["momentum=0.8", "ema=false", "loss.mask.dice_gain = 3"]).unwrap();
        assert_eq!((cfg.momentum, cfg.ema, loss.mask.dice_gain), (0.8, false, 3.0));
        assert_eq!(cfg.nbs, TaskTrainConfig::default().nbs);
    }

    #[test]
    fn keypoint_outputs_of_another_layout_stay_fresh() {
        let model = |shape, flip_idx, seed| {
            let layout = KeypointLayout::new(shape, flip_idx).unwrap();
            FoloPoseModel::new(&scratch_config("folo-n").unwrap(), layout, &mut Rng::seed(seed)).unwrap()
        };
        let value = |m: &FoloPoseModel, name: &str| {
            let tensors = m.named_tensors();
            tensors.iter().find(|t| t.name == name).unwrap().tensor.to_vec::<f32>().unwrap()
        };
        // Both layouts have 12 outputs, and the last two differ in what a mirror image swaps.
        let source = model([6, 2], Some(vec![1, 0, 2, 3, 4, 5]), 1);
        for (shape, flip_idx, fresh) in [
            ([4, 3], None, true),
            ([6, 2], None, false),
            ([6, 2], Some(vec![1, 0, 2, 3, 4, 5]), false),
            ([6, 2], Some(vec![0, 1, 3, 2, 4, 5]), true),
        ] {
            let target = model(shape, flip_idx, 2);
            let (out, hidden) = ("kpt.p3.out.weight", "kpt.p3.conv0.conv.weight");
            let before = value(&target, out);
            let copied = transfer::<Pose>(&source, &target).unwrap();
            assert_eq!(copied, target.named_tensors().len() - if fresh { 6 } else { 0 }, "{shape:?}");
            assert_eq!(value(&target, out), if fresh { before } else { value(&source, out) }, "{shape:?}");
            assert_eq!(value(&target, hidden), value(&source, hidden), "{shape:?}");
        }
    }

    #[test]
    fn a_wrong_set_names_its_key() {
        for (arg, needle) in [
            ("momentum", "KEY=VALUE"),
            ("mosaic=1", "no training key `mosaic` (there are: "),
            ("loss.mask.nope=1", "no training key `nope`"),
            ("epochs.x=1", "no training key `x`"),
            ("loss.mask={}", "name one key of the group"),
            ("epochs=many", "--set: "),
        ] {
            let e = set(&[arg]).unwrap_err();
            assert_eq!(e.code, "invalid_config");
            assert!(e.message.contains(needle), "{arg}: {}", e.message);
        }
    }
}
