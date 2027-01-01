//! Training and evaluation of tasks that are a detector with an extra head: `folo_vision`'s `TaskModel`s.

use std::path::Path;

use folo_api::json;
use folo_core::rng::Rng;
use folo_data::AugmentConfig;
use folo_data::dataset::task::{
    LoadedTask, TaskDataset, TaskFiles, TaskLabel, TaskLoaderConfig, Unreadable, epoch_batches,
};
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, ModelConfig, is_class_output};
use folo_vision::segment::{ApReport, TaskModel, TaskTrainConfig, TaskTrainer};
use folo_vision::train::f32_decimal;
use folo_vision::val::val_metrics;
use folo_vision::{Detector, EvalReport, TrainConfig};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::run::{Epoch, Epochs, LogLines, save_weights};
use super::setup::{self, Start, scratch_config};
use super::{Evaluation, FindTask, Measured, Task, check_flags, run};
use crate::bench::usage_err;
use crate::cli::{OptimizerArg, TrainArgs};
use crate::engine::{engine_error, open_path};
use crate::output::{CliError, Out};

type Label<T> = <<T as Task>::Model as TaskModel>::Label;
type Loss<T> = <<T as Task>::Model as TaskModel>::LossConfig;

/// What training and evaluation need to know about such a task.
pub(super) trait HeadTask:
    FindTask<Model: TaskModel<LossConfig: Default + Serialize + DeserializeOwned>>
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
    check_flags("train", T::NAME, &args.explicit, &[&setup::TRAIN_FLAGS[..], &["format"]].concat())?;
    let eng = |e| engine_error("train", e);
    let (cfg, loss) = settings::<T>(args)?;
    let start = Start::of::<T>(args)?;
    let data = open::<T>(setup::data_arg(args))?;
    if data.train.is_empty() {
        return Err(setup::no_training_images(setup::YOLO_HINT));
    }
    let device = setup::device(args)?;
    let weights = start.path().map(json::path);
    let from_scratch = weights.is_none();
    let (mut model, log) = build::<T>(start, &args.model, &data, cfg.seed)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;

    let warnings =
        setup::short_run_warnings(&as_detector(&cfg, args.patience), data.train.len(), from_scratch);
    let plan = setup::About {
        task: T::NAME,
        arch: format!("{}-{}", model.detector().arch(), T::NAME),
        device,
        weights,
        classes: &data.classes,
        images: [data.train.len(), data.val.len()],
        report: &data.report,
        epochs: cfg.epochs,
        settings: together(&cfg, &loss),
        log,
        warnings: warnings.map_err(eng)?,
    }
    .plan(args);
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
    let batch = setup::batch_size(args, task)?;
    setup::yolo_only(args, task)?;
    if args.optimizer == OptimizerArg::Musgd {
        return Err(usage_err(format!("--optimizer musgd is not for {task} models: they use sgd or adamw"))
            .hint("the default, auto, is sgd here"));
    }
    let cfg = TaskTrainConfig {
        epochs: args.epochs as usize,
        batch,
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

/// The `train` object of `config.json`.
fn together(cfg: &TaskTrainConfig, loss: &impl Serialize) -> Value {
    let mut all = serde_json::to_value(cfg).expect("the settings serialize");
    all["loss"] = serde_json::to_value(loss).expect("the settings serialize");
    all
}

/// Applies `--set KEY=VALUE` to the settings and, below `loss.`, to those of the loss.
fn apply_sets<L: Serialize + DeserializeOwned>(
    cfg: TaskTrainConfig,
    loss: L,
    sets: &[String],
) -> Result<(TaskTrainConfig, L), CliError> {
    const EXAMPLE: &str = "loss.detect.box_gain=5";
    let mut all: Value = setup::apply_sets(together(&cfg, &loss), sets, EXAMPLE)?;
    let loss = all.as_object_mut().and_then(|o| o.remove("loss")).expect("set above");
    let wrong = |e: serde_json::Error| setup::bad_set(format!("--set: {e}"), EXAMPLE);
    Ok((serde_json::from_value(all).map_err(wrong)?, serde_json::from_value(loss).map_err(wrong)?))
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

/// The model for the classes and labels of `data`, on the CPU, with all weights of `start` that fit. Takes `start`, so
/// that a source model does not stay in memory while the new one trains.
fn build<T: HeadTask>(
    start: Start<T::Model>,
    arch: &str,
    data: &LoadedTask<Label<T>>,
    seed: u64,
) -> Result<(T::Model, LogLines), CliError> {
    let eng = |e: folo_vision::Error| engine_error("train", e);
    let nn = |e: folo_nn::Error| eng(e.into());
    let base = match &start {
        Start::Scratch => scratch_config(arch).map_err(eng)?,
        Start::Detector(_, file) => file.metadata().config.clone(),
        Start::Task(_, source) => source.detector().metadata().map_err(nn)?.config,
    };
    // The one-to-one head has no counterpart in these tasks.
    let config = ModelConfig { num_classes: data.classes.len(), head: "o2m".into(), ..base };
    let rng = &mut Rng::seed(seed);
    let mut detector = Detector::from_model_config(&config, rng).map_err(nn)?;
    detector.set_classes(data.classes.clone()).map_err(nn)?;
    let source = match &start {
        Start::Task(_, source) => Some(&**source),
        _ => None,
    };
    let model = |detector, rng: &mut Rng| T::attach(detector, &data.layout, source, rng).map_err(eng);
    let (model, log) = match &start {
        Start::Scratch => return Ok((model(detector, rng)?, Vec::new())),
        Start::Detector(path, file) => {
            let loaded = detector.transfer_from(file).map_err(nn)?.loaded.len();
            let log = setup::transferred(loaded, &detector, path);
            (model(detector, rng)?, log)
        }
        Start::Task(path, source) => {
            let model = model(detector, rng)?;
            let loaded = transfer::<T>(source, &model).map_err(eng)?;
            let log = setup::transferred(loaded, &model, path);
            (model, log)
        }
    };
    Ok((model, vec![log]))
}

/// Copies the tensors of `source` that fit to `model`, and returns how many did. Outputs with another meaning stay
/// fresh, also when they have the same size: those for the classes when the classes are others, and those that
/// [`HeadTask::redefines`] names.
fn transfer<T: HeadTask>(source: &T::Model, model: &T::Model) -> folo_vision::Result<usize> {
    let classes = source.detector().classes() == model.detector().classes();
    let same = |name: &str| (classes || !is_class_output(name)) && !T::redefines(source, model, name);
    setup::copy_fitting(source, model, same)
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
        save_weights(path, T::metadata(model)?.into(), metrics, model)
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
    let split = setup::pick(on, [&data.train, &data.val, &data.test], &data.report, |split| split.len())?;
    let report = model.validate(split, on.imgsz, on.batch).map_err(|e| engine_error("val", e))?;
    let mut measured = T::measured(report);
    measured.warnings.extend(setup::other_classes(&data.classes, model.detector().classes()));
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
        objects: Some(boxes.num_truths),
        metrics,
        fitness: (names.fitness, f64::from(own.map50_95)),
        columns: ["box mAP50", "box mAP50-95"].into_iter().chain(names.columns).collect(),
        overall: vec![boxes.map50, boxes.map50_95, own.map50, own.map50_95],
        per_class: per_class.collect(),
        notes: Vec::new(),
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
            ("mosaic=1", "no training key `mosaic` (there are: "),
            ("loss.mask.nope=1", "no training key `nope`"),
            ("epochs=many", "--set: "),
        ] {
            let e = set(&[arg]).unwrap_err();
            assert_eq!(e.code, "invalid_config");
            assert!(e.message.contains(needle), "{arg}: {}", e.message);
        }
    }
}
