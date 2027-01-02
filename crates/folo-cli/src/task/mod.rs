//! Models other than detectors: `folo train --task`, and `val`, `predict`, `export` and `describe` of the files it
//! writes, which name their task in `folo.task`.
//!
//! - `mod.rs`: the [`Task`] trait, the table of tasks, and which flags they take.
//! - `setup.rs`: the start of a training run: its flags, `--set`, and the weights it starts from.
//! - `run.rs`: a training run: its folder, records, progress and weights files.
//! - `infer.rs` and `predict.rs`: `val`, `export` and `predict` of any task.
//! - `depth.rs`: models that give every pixel a depth, and `depth/train.rs`: their training.
//! - `semseg.rs`: models that give every pixel a class. They have no training here yet.
//! - `heads.rs`: training and evaluation of tasks that are a detector with an extra head: `segment.rs` and `pose.rs`.
//! - `fit.rs`: training of tasks with a trainer of their own: `classify.rs` and `obb.rs`.
//! - `draw.rs`: masks, skeletons, rotated boxes and rankings on images.
//! - `visible.rs`: the part of a rotated box inside its image, for label files.
//!
//! A new task is a file with a type that implements [`Task`] and either [`FindTask`] or [`MapTask`], its line in
//! [`TASKS`], and its value in `cli/task.rs` if `folo train` has it. The detector commands ask [`open`] about every model
//! first, so they need no change. What they say about files of any other task is in [`unsupported`].

mod classify;
mod depth;
mod draw;
mod fit;
mod heads;
mod infer;
mod obb;
mod pose;
mod predict;
mod run;
mod segment;
mod semseg;
mod setup;
#[cfg(test)]
mod tests;
mod visible;

use std::path::Path;

use clap::{CommandFactory, ValueEnum};
use folo_api::json;
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FoloFile, Purpose};
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::preset::FAST_IOU;
use folo_vision::{InputSize, NmsConfig};
use serde_json::{Value, json};

use crate::bench::{rt_err, usage_err};
use crate::cli::{Cli, ExportArgs, PredictArgs, SplitArg, TaskArg, TrainArgs, ValArgs};
use crate::infer::{ExportTarget, MapFiles};
use crate::output::{CliError, Out, record_path};

/// Writes the label file of an image of a width and height, with or without the scores.
type Labels<Found> = fn(&[Found], (u32, u32), bool) -> String;

/// `folo train --task <NAME>`.
type Train = fn(&TrainArgs, Out) -> Result<(), CliError>;

/// A kind of model besides the detector: what `val` and `export` need to know about it. `predict` also needs a
/// [`FindTask`] or a [`MapTask`].
trait Task: 'static {
    /// `folo.task` of its files and its `--task` value.
    const NAME: &'static str;
    /// The flags of `val` and `predict` that only some tasks have, besides those for objects.
    const FLAGS: &'static [&'static str] = &[];
    /// The flags of `folo train` that no other task has.
    const TRAIN_FLAGS: &'static [&'static str] = &[];
    /// Whether an ONNX graph can decode what was found. Without it, `export` refuses `--decode` and `--max-det`.
    const DECODES: bool = true;
    /// Whether the model sees only a square part of the image, so that its graph cannot get the image's shape (`--frame`).
    const CROPS: bool = false;
    type Model: Module;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<Self::Model>;
    fn fuse(model: &mut Self::Model) -> folo_vision::Result<()>;
    fn evaluate(model: &Self::Model, on: &Evaluation<'_>) -> Result<Measured, CliError>;
    /// Exports a fused model.
    fn to_onnx(model: &Self::Model, opts: &OnnxOptions, axes: DynamicAxes)
    -> folo_vision::Result<OnnxExport>;
}

/// Implements [`Task::Model`], [`Task::load`], [`Task::fuse`], and [`Task::to_onnx`] for a model type exposing
/// `from_file`, `fuse`, and `to_onnx_with_axes`.
macro_rules! task_model_methods {
    ($model:ty) => {
        type Model = $model;

        fn load(
            file: &folo_nn::io::FoloFile,
            purpose: folo_nn::io::Purpose,
        ) -> folo_vision::Result<Self::Model> {
            <$model>::from_file(file, purpose).map_err(Into::into)
        }

        fn fuse(model: &mut Self::Model) -> folo_vision::Result<()> {
            model.fuse().map_err(Into::into)
        }

        fn to_onnx(
            model: &Self::Model,
            opts: &folo_vision::export::onnx::OnnxOptions,
            axes: folo_vision::export::onnx::DynamicAxes,
        ) -> folo_vision::Result<folo_vision::export::onnx::OnnxExport> {
            model.to_onnx_with_axes(opts, axes)
        }
    };
}
use task_model_methods;

/// A [`Task`] that finds objects in an image, or ranks the classes of it.
trait FindTask: Task {
    /// The key of what was found in the records of `predict`.
    const FOUND: &'static str = "boxes";
    /// Whether the model ranks the classes of a whole image, and finds no objects in it. `predict` then has no flags for
    /// objects, and gives the best [`RANKED`] classes without `--max-det`.
    const RANKS: bool = false;
    /// `--iou` of `predict` without the flag.
    const IOU: f32 = FAST_IOU;
    /// Writes the label files of `predict --save-txt`, for a task that has them.
    const LABELS: Option<Labels<Self::Found>> = None;
    /// One object found in an image.
    type Found;

    /// `folo train --task <NAME>`.
    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError>;
    /// The objects in each image, best first.
    fn predict(
        model: &Self::Model,
        images: &[Image],
        size: InputSize,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<Self::Found>>>;
    /// Class and score of an object.
    fn label(found: &Self::Found) -> (u32, f32);
    /// Where an object is, as the JSON object that `predict --json` gives class, name and score.
    fn place(found: &Self::Found) -> Value;
    /// Draws the objects of an image for `predict --save`.
    fn draw(model: &Self::Model, canvas: &mut Image, found: &[Self::Found]);
}

/// A [`Task`] that gives every pixel of an image a value.
trait MapTask: Task {
    /// What `predict --save-maps` writes.
    const FILES: &'static MapFiles;
    /// `folo train --task <NAME>`, for a task that has it.
    const TRAIN: Option<Train> = None;
    /// The values of an image.
    type Map;

    /// Fails before the first image if `--save-maps` cannot write what the model predicts.
    fn check_files(_model: &Self::Model, _args: &PredictArgs) -> Result<(), CliError> {
        Ok(())
    }
    /// The map of each image, in its size.
    fn predict(model: &Self::Model, images: &[Image], size: InputSize)
    -> folo_vision::Result<Vec<Self::Map>>;
    /// Fails if a map is no answer, like that of a model with damaged weights, and [`MapTask::predict`] does not.
    fn check_map(_model: &Self::Model, _map: &Self::Map) -> Result<(), CliError> {
        Ok(())
    }
    /// What a map holds in short: the object that `predict --json` gives under [`Task::NAME`], and the same for people.
    fn summary(model: &Self::Model, map: &Self::Map) -> (Value, String);
    /// Draws the map of an image on it for `predict --save`.
    fn draw(model: &Self::Model, canvas: &mut Image, map: &Self::Map);
    /// The PNG file of a map for `predict --save-maps`.
    fn encode(map: &Self::Map, args: &PredictArgs) -> Result<Vec<u8>, CliError>;
    /// Adds to the last record how the files are to be read.
    fn report_files(_args: &PredictArgs, _record: &mut Value) {}
}

/// How many objects or classes a line for people lists.
const LISTED: usize = 6;

/// How many classes of a ranking `predict` gives without `--max-det`.
const RANKED: u32 = 5;

/// What to evaluate a model on.
struct Evaluation<'a> {
    data: &'a str,
    split: SplitArg,
    imgsz: u32,
    batch: usize,
    /// `--depth-scale` and `--median-scaling`, for depth.
    depth_scale: Option<f32>,
    median_scaling: bool,
}

/// The result of an evaluation.
struct Measured {
    /// Images it was measured on.
    images: u64,
    /// Labeled objects in them, for a task with objects.
    objects: Option<u64>,
    /// All metrics as they are in the records: those of the boxes as for a detector, and the task's own in an object.
    metrics: Value,
    /// The metric that picks `best.folo`: its path in `metrics` and its value.
    fitness: (&'static str, f64),
    /// Names of the numbers in `overall` and `per_class`, for people.
    columns: Vec<&'static str>,
    overall: Vec<f32>,
    /// The numbers of each class id, which can be fewer than in `overall`. One that does not exist is NaN.
    per_class: Vec<(u32, Vec<f32>)>,
    /// Lines for people after the table.
    notes: Vec<String>,
    /// What went wrong without stopping the evaluation.
    warnings: Vec<String>,
}

/// The commands of a [`Task`], for the table.
pub(crate) struct Commands {
    name: &'static str,
    /// `None` if `folo train` does not support the task yet.
    train: Option<Train>,
    val: fn(&TaskFile, &ValArgs, Out) -> Result<(), CliError>,
    predict: fn(&TaskFile, PredictArgs, Out) -> Result<(), CliError>,
    export: fn(&TaskFile, &ExportArgs, ExportTarget, Out) -> Result<(), CliError>,
    /// Whether the files have the detection head of a detector.
    head: bool,
    /// [`Task::FLAGS`].
    flags: &'static [&'static str],
    /// [`Task::TRAIN_FLAGS`].
    train_flags: &'static [&'static str],
}

const fn finds<T: FindTask>() -> Commands {
    Commands {
        name: T::NAME,
        train: Some(T::train),
        val: infer::val::<T>,
        predict: predict::objects::<T>,
        export: infer::export::<T>,
        head: !T::RANKS,
        flags: T::FLAGS,
        train_flags: T::TRAIN_FLAGS,
    }
}

const fn maps<T: MapTask>() -> Commands {
    Commands {
        name: T::NAME,
        train: T::TRAIN,
        val: infer::val::<T>,
        predict: predict::maps::<T>,
        export: infer::export::<T>,
        head: false,
        flags: T::FLAGS,
        train_flags: T::TRAIN_FLAGS,
    }
}

static TASKS: [Commands; 6] = [
    finds::<segment::Segment>(),
    finds::<pose::Pose>(),
    finds::<classify::Classify>(),
    finds::<obb::Obb>(),
    maps::<depth::Depth>(),
    maps::<semseg::SemSeg>(),
];

fn find(name: &str) -> Option<&'static Commands> {
    TASKS.iter().find(|t| t.name == name)
}

/// What `folo <command>` says about a valid `.folo` file of a task that it does not support. `None` for the file of a
/// detector, and for one that cannot be read.
pub(crate) fn unsupported(command: &str, path: &Path) -> Option<CliError> {
    let task = FoloFile::open(path).ok()?.task();
    if task.is_detect() {
        return None;
    }
    let (task, found) = (task.as_str(), find(task.as_str()));
    let untrained = command == "train" && found.is_some_and(|t| t.train.is_none());
    let yet = if untrained { " yet" } else { "" };
    let hint = match task {
        _ if untrained => format!(
            "the Rust API trains it (docs/VISION.md#vision-tasks); `folo predict`, `folo val` and `folo export` take \
             {task} models"
        ),
        "world" | "world-vae" => "see `folo world --help` for its commands".into(),
        "omni" | "omni-rl" => "see `folo omni --help` for its commands".into(),
        _ if found.is_some() => {
            format!("`folo predict`, `folo val`, `folo export` and `folo describe` take {task} models")
        }
        _ => format!("`folo {command}` takes detectors, such as runs/<name>/weights/best.folo"),
    };
    let message =
        format!("{} is {} model, which `folo {command}` does not support{yet}", json::path(path), a(task));
    Some(rt_err("invalid_weights", message).hint(hint))
}

/// `folo describe MODEL.folo`: the keys of a detector's summary that apply, the task, and the settings of its head. `None`
/// leaves every file but those of the [`TASKS`] to the detector's code.
pub(crate) fn describe(path: &Path) -> Option<Value> {
    let file = FoloFile::open(path).ok()?;
    let meta = file.as_custom_metadata()?;
    let task = meta.task.as_str();
    let commands = find(task)?;
    let mut summary = json!({
        "path": record_path(path), "task": task, "arch": meta.arch, "kind": meta.kind.as_str(),
        "imgsz": imgsz(meta), "dtype": meta.dtype.as_str(), "fused": meta.fused,
        "packed": file.is_packed(), "ema": file.has_ema(), "metrics": meta.metrics,
    });
    // The others have only the backbone, or the backbone and the neck, of their detector.
    if commands.head {
        summary["head"] = meta.config["detector"]["head"].clone();
    }
    for (key, value) in meta.config.as_object().into_iter().flatten() {
        // A setting never replaces one of the keys above.
        if !matches!(key.as_str(), "family" | "spec" | "detector") && summary.get(key).is_none() {
            summary[key] = value.clone();
        }
    }
    Some(summary)
}

/// The input size a model was trained for.
fn imgsz(meta: &CustomMetadata) -> u32 {
    meta.config["imgsz"].as_u64().and_then(|n| n.try_into().ok()).unwrap_or(640)
}

/// An opened `.folo` file of one of the [`TASKS`].
pub(crate) struct TaskFile {
    file: FoloFile,
    task: &'static Commands,
}

/// The file of `model` (a path or a published name) if it belongs to one of the [`TASKS`]. `None` leaves every other
/// file, and one that cannot be read, to the detector's code and its errors.
pub(crate) fn open(model: &Path) -> Option<TaskFile> {
    let path = crate::weights::resolve(model).ok()?;
    let file = FoloFile::open(&path).ok()?;
    let task = find(file.task().as_str())?;
    Some(TaskFile { file, task })
}

impl TaskFile {
    pub(crate) fn val(&self, args: &ValArgs, out: Out) -> Result<(), CliError> {
        (self.task.val)(self, args, out)
    }

    pub(crate) fn predict(&self, args: PredictArgs, out: Out) -> Result<(), CliError> {
        (self.task.predict)(self, args, out)
    }

    pub(crate) fn export(&self, args: &ExportArgs, target: ExportTarget, out: Out) -> Result<(), CliError> {
        (self.task.export)(self, args, target, out)
    }

    fn meta(&self) -> &CustomMetadata {
        self.file.as_custom_metadata().expect("a task file has custom metadata")
    }

    fn classes(&self) -> Vec<String> {
        serde_json::from_value(self.meta().config["classes"].clone()).unwrap_or_default()
    }

    /// The input size the model was trained for.
    fn imgsz(&self) -> u32 {
        imgsz(self.meta())
    }
}

/// Runs `folo train` for `--task` other than `detect`. `None` is a detector's run.
pub(crate) fn train(args: &TrainArgs, out: Out) -> Option<Result<(), CliError>> {
    if args.task == TaskArg::Detect {
        return other_task(args).or_else(|| other_flag(args)).map(Err);
    }
    let value = args.task.to_possible_value().expect("no --task value is hidden");
    let train = find(value.get_name()).and_then(|t| t.train).expect("every --task value has its training");
    Some(train(args, out))
}

/// Refuses a flag of `folo train` that only one of the [`TASKS`] has, for a detector's run.
fn other_flag(args: &TrainArgs) -> Option<CliError> {
    let (flag, task) = TASKS.iter().find_map(|task| {
        let id = task.train_flags.iter().find(|id| given(&args.explicit, id))?;
        Some((id.replace('_', "-"), task.name))
    })?;
    let hint = format!("leave it out, or add --task {task} to train {} model", a(task));
    Some(usage_err(format!("`folo train` uses --{flag} for {task} models, not for detectors")).hint(hint))
}

/// Says how to train on from the file of a [`TASKS`] model that was given without its `--task`. `None` if it is no such
/// file, or if its task has no training here.
fn other_task(args: &TrainArgs) -> Option<CliError> {
    let trained =
        |model: &Path| open(model).map(|file| file.task).filter(|t| t.train.is_some()).map(|t| t.name);
    if let Some(checkpoint) = &args.resume {
        let name = trained(checkpoint)?;
        let start = "train on from its weights: folo train --task {task} --weights {model} --data <dataset>";
        return Some(
            usage_err(format!(
                "{} is {} model, whose runs cannot be resumed",
                json::path(checkpoint),
                a(name)
            ))
            .hint(json::cli_command(&start.replace("{task}", name), &[("model", checkpoint)])),
        );
    }
    let start = args.weights.as_deref().or_else(|| args.model.ends_with(".folo").then_some(&args.model))?;
    let name = trained(Path::new(start))?;
    Some(
        usage_err(format!("{start} is {} model", a(name)))
            .hint(format!("add --task {name} to train it further")),
    )
}

/// `name` with its article.
fn a(name: &str) -> String {
    let article = if name.starts_with(['a', 'e', 'i', 'o', 'u']) { "an" } else { "a" };
    format!("{article} {name}")
}

/// Whether the flag with this clap id is on the command line.
fn given(explicit: &[String], id: &str) -> bool {
    explicit.iter().any(|given| given == id)
}

/// Refuses the flags of `val` and `predict` that only some of the [`TASKS`] have, for a `model` of none of them. Leaves a
/// model that does not exist or cannot be read to the detector's errors.
pub(crate) fn check_detector_flags(command: &str, model: &Path, explicit: &[String]) -> Result<(), CliError> {
    let Some(id) = TASKS.iter().flat_map(|t| t.flags).find(|id| given(explicit, id)) else { return Ok(()) };
    if !crate::weights::resolve(model).is_ok_and(|path| FoloFile::open(path).is_ok()) {
        return Ok(());
    }
    let names: Vec<_> = TASKS.iter().filter(|t| t.flags.contains(id)).map(|t| t.name).collect();
    let (flag, names, model) = (id.replace('_', "-"), names.join(" and "), json::path(model));
    Err(usage_err(format!("`folo {command}` uses --{flag} for {names} models, not for {model}"))
        .hint("leave it out"))
}

/// Refuses flags of `folo <command>` that a task does not use, instead of ignoring them. `given` are the clap ids on the
/// command line.
fn check_flags(command: &str, task: &str, given: &[String], used: &[&str]) -> Result<(), CliError> {
    let cli = Cli::command();
    let args = || cli.find_subcommand(command).into_iter().flat_map(clap::Command::get_arguments);
    // Ids that are not arguments are clap's groups.
    let refused = |id: &&String| !used.contains(&id.as_str()) && args().any(|a| a.get_id() == id.as_str());
    let Some(id) = given.iter().find(refused) else { return Ok(()) };
    let flags: Vec<_> =
        args().filter(|a| used.contains(&a.get_id().as_str())).filter_map(clap::Arg::get_long).collect();
    let flag = args().find(|a| a.get_id() == id.as_str()).and_then(clap::Arg::get_long).unwrap_or(id);
    Err(usage_err(format!("`folo {command}` does not use --{flag} for {task} models"))
        .hint(format!("leave it out; {task} models take --{}", flags.join(", --"))))
}
