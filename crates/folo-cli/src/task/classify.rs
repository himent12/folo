//! Image classification: one class for the whole image (`folo_vision::classify`).

use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use folo_api::json;
use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::dataset::classify::{
    ClassifyAugment, ClassifyBatch, ClassifyDataset, ClassifyLoader, ClassifyLoaderConfig, ClassifySource,
    LoadedClassifyDataset, center_crop, open_image_folder,
};
use folo_nn::io::{FileMetadata, FoloFile, ModelConfig, Purpose};
use folo_vision::classify::{
    ClassifyHeadConfig, ClassifyReport, ClassifyTrainConfig, ClassifyTrainer, FoloClassifier,
    evaluate_classifier,
};
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::train::SHORT_RUN_STEPS;
use folo_vision::{InputSize, NmsConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::fit::{self, Settings};
use super::run::{Epoch, Epochs, LogLines, save_weights};
use super::setup::{self, Source, scratch_config};
use super::{Evaluation, FindTask, Measured, Task, check_flags, draw, find, given, run};
use crate::bench::rt_err;
use crate::cli::TrainArgs;
use crate::draw::class_color;
use crate::engine::{engine_error, open_path};
use crate::infer::class_name;
use crate::output::{CliError, Out, invalid_config};

/// Image size without `--imgsz`, the usual one for classifiers.
const IMGSZ: u32 = 224;
/// How many kinds of mistakes the records hold, and how many `folo val` prints.
const CONFUSIONS: usize = 20;
const PRINTED: usize = 5;

/// One class of the ranking of an image.
pub(super) struct Ranked {
    class: u32,
    score: f32,
}

pub(super) struct Classify;

impl Task for Classify {
    const NAME: &'static str = "classify";
    const CROPS: bool = true;
    type Model = FoloClassifier;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<FoloClassifier> {
        Ok(FoloClassifier::from_file(file, purpose)?)
    }

    fn fuse(model: &mut FoloClassifier) -> folo_vision::Result<()> {
        Ok(model.fuse()?)
    }

    fn evaluate(model: &FoloClassifier, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        let LoadedClassifyDataset { train, val, test, report, .. } = open(on.data)?;
        let split = setup::pick(on, [train, val, test], &report, |split| split.len())?;
        let source = Arc::new(renumber(split, model.classes())?);
        let loader = ClassifyLoader::new(source, ClassifyLoaderConfig::val(on.batch, on.imgsz))
            .map_err(fit::data_error("val"))?;
        let report = evaluate_classifier(model, &loader).map_err(|e| engine_error("val", e))?;
        Ok(measured(&report, model.classes()))
    }

    fn to_onnx(
        model: &FoloClassifier,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

impl FindTask for Classify {
    const FOUND: &'static str = "top";
    const RANKS: bool = true;
    type Found = Ranked;

    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
        train(args, out)
    }

    fn predict(
        model: &FoloClassifier,
        images: &[Image],
        size: InputSize,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<Ranked>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let squares: Vec<_> = images.iter().map(|image| center_crop(image, size.imgsz)).collect();
        let results = model.classify(&fit::input(&squares, size.imgsz, model.device())?)?;
        Ok(results.into_iter().map(|r| rank(&r.probs, nms.max_det)).collect())
    }

    fn label(found: &Ranked) -> (u32, f32) {
        (found.class, found.score)
    }

    /// The class of an image is nowhere in particular.
    fn place(_: &Ranked) -> Value {
        json!({})
    }

    fn draw(model: &FoloClassifier, canvas: &mut Image, found: &[Ranked]) {
        let row = |f: &Ranked| draw::Row {
            name: draw::printable(&class_name(model.classes(), f.class), f.class),
            score: f.score,
            color: class_color(f.class),
        };
        draw::ranking(canvas, &found.iter().map(row).collect::<Vec<_>>());
    }
}

/// The `k` most likely classes, best first. Equal ones are in the order of their ids.
fn rank(probs: &[f32], k: usize) -> Vec<Ranked> {
    let mut all: Vec<_> = (0..).zip(probs).map(|(class, &score)| Ranked { class, score }).collect();
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    all.truncate(k);
    all
}

/// The settings of a run that only classifiers have.
#[derive(Serialize, Deserialize)]
struct Own {
    label_smoothing: f32,
    dropout: f32,
    augment: ClassifyAugment,
}

fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
    let used = [&setup::TRAIN_FLAGS[..], &fit::TRAIN_FLAGS].concat();
    check_flags("train", Classify::NAME, &args.explicit, &used)?;
    let eng = |e| engine_error("train", e);
    let source = Source::of(args)?;
    let settings = settings(args, head_of(source.as_ref()).dropout)?;
    let mut data = open(setup::data_arg(args))?;
    if data.val.is_empty() {
        // The run's own warning about this says what it does instead.
        data.report.issues.retain(|issue| issue.path != data.root);
    }
    let (mut model, log) = build(source.as_ref(), args, &settings, &data.classes)?;
    let device = setup::device(args)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;

    let images = [data.train.len(), data.val.len()];
    let plan = setup::About {
        task: Classify::NAME,
        arch: model.arch(),
        device,
        weights: source.as_ref().map(|s| json::path(&s.path)),
        classes: &data.classes,
        images,
        report: &data.report,
        epochs: settings.fit.epochs as usize,
        settings: settings.json(),
        log,
        warnings: warnings(&settings, args.patience, images[0], source.is_none()).map_err(eng)?,
    }
    .plan(args);

    let Settings { batch, imgsz, seed, fit, task } = settings;
    let train: Arc<dyn ClassifySource> = Arc::new(data.train);
    let val = if data.val.is_empty() { train.clone() } else { Arc::new(data.val) };
    let cfg = ClassifyLoaderConfig {
        batch_size: batch,
        imgsz,
        seed,
        augment: Some(task.augment),
        ..Default::default()
    };
    let train = ClassifyLoader::new(train, cfg).map_err(fit::data_error("train"))?;
    let val = ClassifyLoader::new(val, ClassifyLoaderConfig::val(batch, imgsz))
        .map_err(fit::data_error("train"))?;
    let cfg = ClassifyTrainConfig { fit, label_smoothing: task.label_smoothing };
    let trainer = ClassifyTrainer::new(model, cfg, &train).map_err(eng)?;
    run::train(args, plan, Training { trainer, train, val }, out)
}

fn open(arg: &str) -> Result<LoadedClassifyDataset, CliError> {
    let path = Path::new(arg);
    let accepted = "a folder with train/<class>/<image>, and val/ or test/ alike";
    open_path(path, arg, accepted, || open_image_folder(path))
}

/// The settings of the flags and of `--set`. `dropout` is the one of the model that the run starts from.
fn settings(args: &TrainArgs, dropout: f32) -> Result<Settings<Own>, CliError> {
    // These flags have a detector's default.
    let imgsz = if given(&args.explicit, "imgsz") { args.imgsz } else { IMGSZ };
    let mut augment = ClassifyAugment { fliplr: args.fliplr, ..Default::default() };
    if given(&args.explicit, "hsv") {
        augment.hsv = fit::hsv(args)?;
    }
    let own = Own { label_smoothing: 0.0, dropout, augment };
    let settings = Settings::of(args, Classify::NAME, imgsz, own, "label_smoothing=0.1")?;
    let Own { dropout, .. } = settings.task;
    if !(0.0..1.0).contains(&dropout) {
        return Err(invalid_config(format!("dropout must be in [0, 1), got {dropout}")));
    }
    Ok(settings)
}

/// The head of a classifier that a run starts from, and the default one for another model or none.
fn head_of(source: Option<&Source>) -> ClassifyHeadConfig {
    let config = source.and_then(|s| s.file.as_custom_metadata()).map(|m| m.config.clone());
    let config = config.unwrap_or_default();
    serde_json::from_value(config).unwrap_or_default()
}

/// A classifier for `classes` on the CPU, with all weights of `source` that fit.
fn build(
    source: Option<&Source>,
    args: &TrainArgs,
    settings: &Settings<Own>,
    classes: &[String],
) -> Result<(FoloClassifier, LogLines), CliError> {
    let eng = |e: folo_vision::Error| engine_error("train", e);
    let nn = |e: folo_nn::Error| eng(e.into());
    let base = match source {
        None => scratch_config(&args.model).map_err(eng)?,
        Some(source) => backbone_config(source)?,
    };
    let config = ModelConfig { num_classes: classes.len(), ..base };
    let head = ClassifyHeadConfig { dropout: settings.task.dropout, ..head_of(source) };
    let mut model = FoloClassifier::with_rng(&config, head, &mut Rng::seed(settings.seed)).map_err(nn)?;
    model.set_classes(classes.to_vec()).map_err(nn)?;
    model.seed_dropout(settings.seed);
    let Some(source) = source else { return Ok((model, Vec::new())) };
    let loaded = model.transfer_from(&source.file).map_err(nn)?;
    let log = setup::transferred(loaded.loaded.len(), &model, &source.path);
    Ok((model, vec![log]))
}

/// The config of the detector whose backbone the file has. Every model with a detector's backbone will do.
fn backbone_config(source: &Source) -> Result<ModelConfig, CliError> {
    let config = match source.file.file_metadata() {
        FileMetadata::Detect(meta) => Some(meta.config.clone()),
        FileMetadata::Custom(meta) if find(meta.task.as_str()).is_some() => {
            serde_json::from_value(meta.config["detector"].clone()).ok()
        }
        FileMetadata::Custom(_) => None,
    };
    config
        .ok_or_else(|| source.refuse(Classify::NAME, "a detector or a model that `folo train --task` wrote"))
}

/// Warnings for a run too short to learn from.
fn warnings(
    settings: &Settings<Own>,
    patience: u32,
    images: usize,
    from_scratch: bool,
) -> folo_vision::Result<Vec<String>> {
    let like = settings.as_detector(patience);
    let steps = u64::from(like.epochs) * setup::steps_per_epoch(&like, images);
    let short = (from_scratch && steps < SHORT_RUN_STEPS).then(|| {
        format!(
            "this run takes only {steps} optimizer steps; a classifier trained from scratch usually needs a few hundred \
             to learn anything, so expect it to guess. Train for more epochs, add images, or start from pretrained weights"
        )
    });
    // The detector's own warning about this speaks of its mAP.
    let others = setup::short_run_warnings(&like, images, false)?;
    Ok(short.into_iter().chain(others).collect())
}

struct Training {
    trainer: ClassifyTrainer,
    train: ClassifyLoader,
    val: ClassifyLoader,
}

impl Epochs for Training {
    fn batches(&self) -> usize {
        self.train.num_batches()
    }

    fn epoch(
        &mut self,
        epoch: usize,
        go_on: &mut dyn FnMut(usize) -> bool,
    ) -> folo_vision::Result<Option<Epoch>> {
        let Training { trainer, train, val } = self;
        let step = |batch: &ClassifyBatch| Ok((batch.labels.len(), [trainer.train_step(batch)?]));
        let Some([loss]) = fit::mean_losses(train.epoch(epoch as u32), go_on, step)? else {
            return Ok(None);
        };
        trainer.end_epoch()?;
        let report = trainer.validate(val)?;
        let val = measured(&report, trainer.model().classes());
        Ok(Some(Epoch { loss: vec![("cls", loss)], total: loss, val }))
    }

    fn save(&self, path: &Path, metrics: &Value) -> folo_vision::Result<()> {
        self.trainer.with_averaged(|model| save_weights(path, model.metadata()?, metrics, model))
    }
}

/// `data` with the class ids of a model. Folders are found by their names, so a dataset may have only some of the
/// model's classes.
fn renumber(mut data: ClassifyDataset, classes: &[String]) -> Result<ClassifyDataset, CliError> {
    let ids: HashMap<&str, u32> = classes.iter().map(String::as_str).zip(0..).collect();
    let id = |name: &String| {
        ids.get(name.as_str()).copied().ok_or_else(|| {
            rt_err(
                "invalid_dataset",
                format!("the dataset has a class {name:?}, which the model does not know"),
            )
            .hint("name the folders after the model's classes, which `folo describe MODEL.folo` lists")
        })
    };
    let to = data.classes.iter().map(id).collect::<Result<Vec<_>, _>>()?;
    data.entries.iter_mut().for_each(|e| e.class = to[e.class as usize]);
    data.classes = classes.to_vec();
    Ok(data)
}

fn measured(report: &ClassifyReport, classes: &[String]) -> Measured {
    let confusions = confusions(&report.confusion);
    let per_class = report.classes.iter().map(
        |c| json!({ "class": c.class, "images": c.images, "top1_acc": c.top1_acc, "top5_acc": c.top5_acc }),
    );
    let pairs = confusions.iter().map(
        |&(class, predicted, images)| json!({ "class": class, "predicted": predicted, "images": images }),
    );
    let name = |class| class_name(classes, class);
    let notes = confusions.iter().take(PRINTED).map(|&(class, predicted, images)| {
        format!("{} taken for {}: {images} image(s)", name(class), name(predicted))
    });
    let numbers = |top1: f64, top5: f64| vec![top1 as f32, top5 as f32];
    Measured {
        images: report.images as u64,
        objects: None,
        metrics: json!({
            "top1_acc": report.top1_acc, "top5_acc": report.top5_acc, "mean_class_acc": report.mean_class_acc,
            "per_class": per_class.collect::<Vec<_>>(), "confusions": pairs.collect::<Vec<_>>(),
        }),
        fitness: ("top1_acc", report.top1_acc),
        columns: vec!["top-1", "top-5"],
        overall: numbers(report.top1_acc, report.top5_acc),
        per_class: report.classes.iter().map(|c| (c.class, numbers(c.top1_acc, c.top5_acc))).collect(),
        notes: notes.collect(),
        warnings: Vec::new(),
    }
}

/// The most frequent mistakes as `(class, predicted, images)`, from the table `matrix[class][predicted]`.
fn confusions(matrix: &[Vec<usize>]) -> Vec<(u32, u32, usize)> {
    let row = |(class, row): (u32, &Vec<usize>)| {
        let counts: Vec<_> =
            (0u32..).zip(row).map(|(predicted, &images)| (class, predicted, images)).collect();
        counts.into_iter().filter(|&(class, predicted, images)| class != predicted && images > 0)
    };
    let mut all: Vec<_> = (0u32..).zip(matrix).flat_map(row).collect();
    all.sort_by_key(|&(class, predicted, images)| (Reverse(images), class, predicted));
    all.truncate(CONFUSIONS);
    all
}

#[cfg(test)]
mod tests {
    use folo_data::Split;
    use folo_data::dataset::classify::ClassifyEntry;

    use super::super::tests::{Files, SHAPES, names, weights};
    use super::*;

    #[test]
    fn mistakes_are_listed_by_how_often_they_happen() {
        let matrix = [vec![9, 1, 0], vec![2, 5, 2], vec![0, 0, 7]];
        assert_eq!(confusions(&matrix), [(1, 0, 2), (1, 2, 2), (0, 1, 1)]);
        assert!(confusions(&[]).is_empty());
        let all_wrong: Vec<Vec<usize>> = (0..9).map(|i| (0..9).map(|k| i * k).collect()).collect();
        let most = confusions(&all_wrong);
        assert_eq!((most.len(), most[0]), (CONFUSIONS, (7, 8, 56)));
    }

    /// The model that a run with these flags starts with, how many of its tensors come from a file, and all of them.
    fn start(f: &Files, flags: &str) -> (FoloClassifier, usize, usize) {
        let args = f.train_args(&format!("--task classify --data @none {flags}"));
        let source = Source::of(&args).unwrap();
        let settings = settings(&args, head_of(source.as_ref()).dropout).unwrap();
        let (model, log) = build(source.as_ref(), &args, &settings, &names(&SHAPES)).unwrap();
        let numbers = log.first().map_or(String::new(), |(_, line)| line.clone());
        let mut numbers = numbers.split(' ').filter_map(|word| word.parse().ok());
        (model, numbers.next().unwrap_or(0), numbers.next().unwrap_or(0))
    }

    #[test]
    fn a_run_starts_from_any_model_with_a_backbone() {
        let f = Files::new("task-classify-start").detector().v2().obb("o2o");
        let (_, loaded, total) = start(&f, "--weights @detector.folo");
        assert!(0 < loaded && loaded < total, "{loaded} of {total}: the head stays fresh");
        assert_eq!(start(&f, "--weights @obb.folo").1, loaded, "any backbone will do");
        let (v2, loaded, total) = start(&f, "--weights @v2.folo");
        assert!(0 < loaded && loaded < total && v2.arch() == "folo2-n-classify", "{loaded} of {total}");
    }

    #[test]
    fn a_run_from_a_classifier_keeps_its_head() {
        let f = Files::new("task-classify-again").classifier();
        // And --set changes its dropout.
        let (model, loaded, total) = start(&f, "--model @classify.folo --set dropout=0.5");
        assert!(0 < loaded && loaded == total, "{loaded} of {total}");
        let meta = model.metadata().unwrap();
        let head = meta.as_custom().map(|m| [&m.config["embed"], &m.config["dropout"]]).unwrap();
        assert_eq!(head, [&json!(32), &json!(0.5)]);
    }

    #[test]
    fn set_seed_also_gives_the_fresh_weights() {
        let f = Files::new("task-classify-seed");
        let [flag, set, other] = ["--seed 3", "--set seed=3", ""].map(|flags| weights(&start(&f, flags).0));
        assert!(flag == set, "--set seed is --seed");
        assert!(flag != other);
    }

    #[test]
    fn only_a_short_run_from_scratch_gets_a_warning() {
        let f = Files::new("task-classify-short");
        let settings = settings(&f.train_args("--task classify --data @none --epochs 2"), 0.0).unwrap();
        assert_eq!(settings.json()["optimizer"], "musgd");
        assert!(warnings(&settings, 100, 6, false).unwrap().is_empty());
        let short = warnings(&settings, 100, 6, true).unwrap();
        assert!(short.len() == 1 && short[0].contains("only 2 optimizer steps"), "{short:?}");
    }

    #[test]
    fn a_ranking_starts_with_the_best_class() {
        let ids = |k| rank(&[0.1, 0.4, 0.1, 0.4], k).iter().map(|r| r.class).collect::<Vec<_>>();
        assert_eq!(ids(9), [1, 3, 0, 2]);
        assert_eq!(ids(1), [1]);
    }

    #[test]
    fn a_dataset_with_some_of_the_classes_gets_the_models_ids() {
        let data = |classes: &[&str]| ClassifyDataset {
            split: Split::Val,
            classes: names(classes),
            entries: (0..classes.len() as u32)
                .map(|class| ClassifyEntry { image: "x".into(), class })
                .collect(),
        };
        let model = names(&["ant", "bee", "cow"]);
        let some = renumber(data(&["bee", "cow"]), &model).unwrap();
        assert_eq!(some.entries.iter().map(|e| e.class).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(some.classes, model);
        let e = renumber(data(&["bee", "yak"]), &model).unwrap_err();
        assert!(e.code == "invalid_dataset" && e.message.contains("\"yak\""), "{}", e.message);
    }
}
