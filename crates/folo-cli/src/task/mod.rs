//! Models other than detectors: `folo train --task`, and `val`, `predict`, `export` and `describe` of the files it
//! writes, which name their task in `folo.task`.
//!
//! - `mod.rs`: the [`Task`] trait, the table of tasks, and which flags they take.
//! - `setup.rs`: the start of a training run: its flags, `--set`, and the weights it starts from.
//! - `run.rs`: a training run: its folder, records, progress and weights files.
//! - `infer.rs`: `val`, `predict` and `export` of any task.
//! - `heads.rs`: training and evaluation of tasks that are a detector with an extra head: `segment.rs` and `pose.rs`.
//! - `fit.rs`: training of tasks with a trainer of their own: `classify.rs` and `obb.rs`.
//! - `draw.rs`: masks, skeletons, rotated boxes and rankings on images.
//!
//! A new task is a file with a type that implements [`Task`], its line in [`TASKS`], and its value in
//! `cli/task.rs`. The detector commands ask [`open`] about every model first, so they need no change.

mod classify;
mod draw;
mod fit;
mod heads;
mod infer;
mod obb;
mod pose;
mod run;
mod segment;
mod setup;
mod visible;

use std::path::{Path, PathBuf};

use clap::{CommandFactory, ValueEnum};
use folo_api::json;
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FoloFile, Purpose};
use folo_vision::NmsConfig;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::preset::FAST_IOU;
use serde_json::{Value, json};

use crate::bench::usage_err;
use crate::cli::{Cli, ExportArgs, PredictArgs, SplitArg, TaskArg, TrainArgs, ValArgs};
use crate::infer::ExportTarget;
use crate::output::{CliError, Out, record_path};

/// Writes the label file of an image of a width and height, with or without the scores.
type Labels<Found> = fn(&[Found], (u32, u32), bool) -> String;

/// A kind of model besides the detector: what `train`, `val`, `predict` and `export` need to know about it.
trait Task: 'static {
    /// `folo.task` of its files and its `--task` value.
    const NAME: &'static str;
    /// The key of what was found in the records of `predict`.
    const FOUND: &'static str = "boxes";
    /// Whether the model ranks the classes of a whole image, and finds no objects in it. `predict` then has no flags for
    /// objects, and gives the best [`RANKED`] classes without `--max-det`.
    const RANKS: bool = false;
    /// `--iou` of `predict` without the flag.
    const IOU: f32 = FAST_IOU;
    /// Writes the label files of `predict --save-txt`, for a task that has them.
    const LABELS: Option<Labels<Self::Found>> = None;
    type Model: Module;
    /// One object found in an image.
    type Found;

    /// `folo train --task <NAME>`.
    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError>;
    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<Self::Model>;
    fn fuse(model: &mut Self::Model) -> folo_vision::Result<()>;
    fn evaluate(model: &Self::Model, on: &Evaluation<'_>) -> Result<Measured, CliError>;
    /// The objects in each image, best first.
    fn predict(
        model: &Self::Model,
        images: &[Image],
        imgsz: u32,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<Self::Found>>>;
    /// Class and score of an object.
    fn label(found: &Self::Found) -> (u32, f32);
    /// Where an object is, as the JSON object that `predict --json` gives class, name and score.
    fn place(found: &Self::Found) -> Value;
    /// Draws the objects of an image for `predict --save`.
    fn draw(model: &Self::Model, canvas: &mut Image, found: &[Self::Found]);
    /// Exports a fused model.
    fn to_onnx(model: &Self::Model, opts: &OnnxOptions, axes: DynamicAxes)
    -> folo_vision::Result<OnnxExport>;
}

/// How many classes of a ranking `predict` gives without `--max-det`.
const RANKED: u32 = 5;

/// What to evaluate a model on.
struct Evaluation<'a> {
    data: &'a str,
    split: SplitArg,
    imgsz: u32,
    batch: usize,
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
    /// The numbers of each class id.
    per_class: Vec<(u32, Vec<f32>)>,
    /// Lines for people after the table.
    notes: Vec<String>,
    /// What went wrong without stopping the evaluation.
    warnings: Vec<String>,
}

/// The commands of a [`Task`], for the table.
pub(crate) struct Commands {
    name: &'static str,
    train: fn(&TrainArgs, Out) -> Result<(), CliError>,
    val: fn(&TaskFile, &ValArgs, Out) -> Result<(), CliError>,
    predict: fn(&TaskFile, PredictArgs, Out) -> Result<(), CliError>,
    export: fn(&TaskFile, &ExportArgs, ExportTarget, Out) -> Result<(), CliError>,
    /// [`Task::RANKS`].
    ranks: bool,
}

const fn commands<T: Task>() -> Commands {
    Commands {
        name: T::NAME,
        train: T::train,
        val: infer::val::<T>,
        predict: infer::predict::<T>,
        export: infer::export::<T>,
        ranks: T::RANKS,
    }
}

static TASKS: [Commands; 4] = [
    commands::<segment::Segment>(),
    commands::<pose::Pose>(),
    commands::<classify::Classify>(),
    commands::<obb::Obb>(),
];

fn find(name: &str) -> Option<&'static Commands> {
    TASKS.iter().find(|t| t.name == name)
}

/// An opened `.folo` file of one of the [`TASKS`].
pub(crate) struct TaskFile {
    path: PathBuf,
    file: FoloFile,
    task: &'static Commands,
}

/// The file of `model` (a path or a published name) if it belongs to one of the [`TASKS`]. `None` leaves every other
/// file, and one that cannot be read, to the detector's code and its errors.
pub(crate) fn open(model: &Path) -> Option<TaskFile> {
    let path = crate::weights::resolve(model).ok()?;
    let file = FoloFile::open(&path).ok()?;
    let task = find(file.task().as_str())?;
    Some(TaskFile { path, file, task })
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

    /// `folo describe MODEL.folo`: the keys of a detector's summary that apply, the task, and the settings of its head.
    pub(crate) fn describe(&self) -> Value {
        let meta = self.meta();
        let mut summary = json!({
            "path": record_path(&self.path), "task": self.task.name, "arch": meta.arch, "kind": meta.kind.as_str(),
            "imgsz": self.imgsz(), "classes": self.classes(), "dtype": meta.dtype.as_str(), "fused": meta.fused,
            "packed": self.file.is_packed(), "ema": self.file.has_ema(), "metrics": meta.metrics,
        });
        // A classifier has only the backbone of its detector.
        if !self.task.ranks {
            summary["head"] = meta.config["detector"]["head"].clone();
        }
        for (key, value) in meta.config.as_object().into_iter().flatten() {
            // A setting never replaces one of the keys above.
            if !matches!(key.as_str(), "family" | "spec" | "detector") && summary.get(key).is_none() {
                summary[key] = value.clone();
            }
        }
        summary
    }

    fn meta(&self) -> &CustomMetadata {
        self.file.as_custom_metadata().expect("a task file has custom metadata")
    }

    fn classes(&self) -> Vec<String> {
        serde_json::from_value(self.meta().config["classes"].clone()).unwrap_or_default()
    }

    /// The input size the model was trained for.
    fn imgsz(&self) -> u32 {
        self.meta().config["imgsz"].as_u64().and_then(|n| n.try_into().ok()).unwrap_or(640)
    }
}

/// Runs `folo train` for `--task` other than `detect`. `None` is a detector's run.
pub(crate) fn train(args: &TrainArgs, out: Out) -> Option<Result<(), CliError>> {
    if args.task == TaskArg::Detect {
        return other_task(args).map(Err);
    }
    let value = args.task.to_possible_value().expect("no --task value is hidden");
    Some((find(value.get_name()).expect("every --task value has its commands").train)(args, out))
}

/// Says how to train on from the file of a [`TASKS`] model that was given without its `--task`.
fn other_task(args: &TrainArgs) -> Option<CliError> {
    if let Some(checkpoint) = &args.resume {
        let name = open(checkpoint)?.task.name;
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
    let name = open(Path::new(start))?.task.name;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_value_but_detect_has_its_commands() {
        let names: Vec<_> = TaskArg::value_variants()
            .iter()
            .filter(|t| **t != TaskArg::Detect)
            .map(|t| t.to_possible_value().unwrap().get_name().to_string())
            .collect();
        assert_eq!(names, TASKS.iter().map(|t| t.name).collect::<Vec<_>>());
    }

    #[test]
    fn flags_that_a_task_does_not_use_are_refused_by_name() {
        let given = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
        // `input` and `TrainArgs` are clap's groups.
        check_flags("train", "pose", &given(&["input", "TrainArgs", "data"]), &["data"]).unwrap();
        let e =
            check_flags("train", "pose", &given(&["data", "close_mosaic"]), &["data", "imgsz"]).unwrap_err();
        assert_eq!(e.message, "`folo train` does not use --close-mosaic for pose models");
        assert!(e.hint.unwrap().ends_with("take --data, --imgsz"));
    }
}
