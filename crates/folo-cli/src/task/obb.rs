//! Oriented bounding boxes: boxes turned to follow their objects (`folo_vision::obb`).

use std::path::Path;
use std::sync::Arc;

use clap::ValueEnum;
use folo_api::json;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::dataset::obb::{
    LoadedObbDataset, ObbBatch, ObbLabel, ObbLoader, ObbLoaderConfig, ObbSource, format_obb_labels, open_obb,
    unletterbox,
};
use folo_data::{AugmentConfig, Image, Letterbox, LetterboxOptions};
use folo_nn::io::{FoloFile, ModelConfig, Purpose, is_class_output};
use folo_vision::NmsConfig;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::HeadMode;
use folo_vision::obb::{
    FoloObbModel, ObbDetection, ObbLossConfig, ObbNmsConfig, ObbReport, ObbTrainConfig, ObbTrainer,
    evaluate_obb, obb_nms,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::fit::{self, Settings};
use super::run::{Epoch, Epochs, LogLines, save_weights};
use super::setup::{self, Start, scratch_config};
use super::{Evaluation, Labels, Measured, Task, check_flags, draw, run};
use crate::cli::TrainArgs;
use crate::draw::class_color;
use crate::engine::{engine_error, open_path};
use crate::infer::class_name;
use crate::output::{CliError, Out};

/// The `folo train` flags that classifiers do not have.
const TRAIN_FLAGS: [&str; 6] = ["format", "head", "mosaic", "scale", "translate", "close_mosaic"];

pub(super) struct Obb;

impl Task for Obb {
    const NAME: &'static str = "obb";
    const IOU: f32 = 0.45;
    const LABELS: Option<Labels<ObbDetection>> = Some(labels);
    type Model = FoloObbModel;
    type Found = ObbDetection;

    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
        train(args, out)
    }

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<FoloObbModel> {
        Ok(FoloObbModel::from_file(file, purpose)?)
    }

    fn fuse(model: &mut FoloObbModel) -> folo_vision::Result<()> {
        Ok(model.fuse()?)
    }

    fn evaluate(model: &FoloObbModel, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        let LoadedObbDataset { train, val, test, classes, .. } = open(on.data)?;
        let split = setup::pick(on.split, [train, val, test], |split| split.len())?;
        let loader = ObbLoader::new(Arc::new(split), ObbLoaderConfig::val(on.batch, on.imgsz))
            .map_err(fit::data_error("val"))?;
        let report =
            evaluate_obb(model, &loader, &ObbNmsConfig::eval()).map_err(|e| engine_error("val", e))?;
        let mut measured = measured(&report);
        measured.warnings.extend(setup::other_classes(&classes, model.classes()));
        Ok(measured)
    }

    fn predict(
        model: &FoloObbModel,
        images: &[Image],
        imgsz: u32,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<ObbDetection>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let options = LetterboxOptions::default();
        let square = |image: &Image| {
            let lb = Letterbox::compute(image.width, image.height, imgsz, imgsz, &options);
            (lb.apply(image, options.pad_value), lb)
        };
        let (squares, letterboxes): (Vec<_>, Vec<_>) = images.iter().map(square).unzip();
        let mut found = detect(model, &fit::input(&squares, imgsz, model.device())?, nms)?;
        for (found, lb) in found.iter_mut().zip(&letterboxes) {
            found.retain_mut(|d| unletterbox(&d.bbox, lb).map(|bbox| d.bbox = bbox).is_some());
        }
        Ok(found)
    }

    fn label(found: &ObbDetection) -> (u32, f32) {
        (found.class, found.score)
    }

    fn place(found: &ObbDetection) -> Value {
        let b = found.bbox;
        json!({ "cx": b.cx, "cy": b.cy, "w": b.w, "h": b.h, "angle": b.angle, "corners": b.corners() })
    }

    fn draw(model: &FoloObbModel, canvas: &mut Image, found: &[ObbDetection]) {
        // The best object is drawn last, on top.
        for f in found.iter().rev() {
            let name = draw::printable(&class_name(model.classes(), f.class), f.class);
            draw::rotated_box(
                canvas,
                &f.bbox.corners(),
                &format!("{name} {:.2}", f.score),
                class_color(f.class),
            );
        }
    }

    fn to_onnx(
        model: &FoloObbModel,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

/// The objects in a batch of prepared images. As for a detector, boxes of other classes than `nms.classes` go first, so
/// that they neither suppress a box nor count as one of `max_det`.
fn detect(model: &FoloObbModel, x: &Tensor, nms: &NmsConfig) -> folo_vision::Result<Vec<Vec<ObbDetection>>> {
    let cfg = ObbNmsConfig {
        conf: nms.conf,
        iou: nms.iou,
        max_det: nms.max_det,
        agnostic: nms.agnostic,
        multi_label: nms.multi_label,
        ..Default::default()
    };
    let Some(classes) = &nms.classes else { return model.detect(x, &cfg) };
    // Within a class, the other classes make no difference. Across classes, nothing is suppressed or cut yet.
    let iou = if cfg.agnostic { 1.0 } else { cfg.iou };
    let every = ObbNmsConfig { iou, max_det: usize::MAX, agnostic: false, ..cfg };
    let mut found = model.detect(x, &every)?;
    for found in &mut found {
        found.retain(|d| classes.contains(&d.class));
        match model.head_mode() {
            HeadMode::O2m => *found = obb_nms(found, &cfg),
            // This head has one box per object already, best first.
            HeadMode::O2o => found.truncate(cfg.max_det),
        }
    }
    Ok(found)
}

/// A YOLO-OBB label file: `class x1 y1 x2 y2 x3 y3 x4 y4 [score]` for each object, in fractions of the image size.
/// Corners outside the image move to its edge, because label readers refuse them there.
fn labels(found: &[ObbDetection], (width, height): (u32, u32), with_score: bool) -> String {
    let mut text = String::new();
    for d in found {
        let mut label = ObbLabel::from_box(d.class, &d.bbox, width, height);
        label.corners.iter_mut().flatten().for_each(|v| *v = v.clamp(0.0, 1.0));
        // Nothing is left of a box outside the image.
        if label.to_box(width, height).is_none() {
            continue;
        }
        let line = format_obb_labels(&[label]);
        text.push_str(line.trim_end());
        if with_score {
            text.push_str(&format!(" {:.6}", d.score));
        }
        text.push('\n');
    }
    text
}

/// The settings of a run that only oriented boxes have.
#[derive(Serialize, Deserialize)]
struct Own {
    loss: ObbLossConfig,
    augment: AugmentConfig,
}

fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
    let used = [&setup::TRAIN_FLAGS[..], &fit::TRAIN_FLAGS, &TRAIN_FLAGS].concat();
    check_flags("train", Obb::NAME, &args.explicit, &used)?;
    let eng = |e| engine_error("train", e);
    let settings = settings(args)?;
    let start = Start::of::<Obb>(args)?;
    let data = open(setup::data_arg(args))?;
    if data.train.is_empty() {
        return Err(setup::no_training_images(setup::YOLO_HINT));
    }
    let weights = start.path().map(json::path);
    let from_scratch = weights.is_none();
    let (mut model, log) = build(start, args, &data.classes)?;
    let device = setup::device(args)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;

    let images = [data.train.len(), data.val.len()];
    let warnings = setup::short_run_warnings(&settings.as_detector(args.patience), images[0], from_scratch);
    let plan = setup::About {
        task: Obb::NAME,
        arch: model.arch(),
        device,
        weights,
        classes: &data.classes,
        images,
        report: &data.report,
        epochs: settings.fit.epochs as usize,
        settings: settings.json(),
        log,
        warnings: warnings.map_err(eng)?,
    }
    .plan(args);

    let Settings { batch, imgsz, seed, fit, task } = settings;
    let train: Arc<dyn ObbSource> = Arc::new(data.train);
    let val = if data.val.is_empty() { train.clone() } else { Arc::new(data.val) };
    let cfg = ObbLoaderConfig {
        batch_size: batch,
        imgsz,
        seed,
        augment: Some(task.augment),
        epochs: fit.epochs,
        ..Default::default()
    };
    let train = ObbLoader::new(train, cfg).map_err(fit::data_error("train"))?;
    let val = ObbLoader::new(val, ObbLoaderConfig::val(batch, imgsz)).map_err(fit::data_error("train"))?;
    let trainer = ObbTrainer::new(model, ObbTrainConfig { fit, loss: task.loss }, &train).map_err(eng)?;
    run::train(args, plan, Training { trainer, train, val }, out)
}

fn open(arg: &str) -> Result<LoadedObbDataset, CliError> {
    let path = Path::new(arg);
    open_path(path, arg, "a YOLO dataset folder with obb labels, or its data.yaml", || open_obb(path))
}

/// The settings of the flags and of `--set`.
fn settings(args: &TrainArgs) -> Result<Settings<Own>, CliError> {
    setup::yolo_only(args, Obb::NAME)?;
    let augment = AugmentConfig {
        mosaic: args.mosaic,
        hsv: fit::hsv(args)?,
        fliplr: args.fliplr,
        scale: args.scale,
        translate: args.translate,
        close_mosaic: args.close_mosaic,
        ..Default::default()
    };
    let own = Own { loss: ObbLossConfig::default(), augment };
    Settings::of(args, Obb::NAME, args.imgsz, own, "augment.degrees=180")
}

/// A model for `classes` on the CPU, with all weights of `start` that fit.
fn build(
    start: Start<FoloObbModel>,
    args: &TrainArgs,
    classes: &[String],
) -> Result<(FoloObbModel, LogLines), CliError> {
    let eng = |e: folo_vision::Error| engine_error("train", e);
    let nn = |e: folo_nn::Error| eng(e.into());
    let base = match &start {
        Start::Scratch => scratch_config(&args.model).map_err(eng)?,
        Start::Detector(_, file) => file.metadata().config.clone(),
        Start::Task(_, source) => source.config().map_err(nn)?,
    };
    let head = args.head.and_then(|head| head.to_possible_value()).map(|value| value.get_name().to_string());
    let config = ModelConfig { num_classes: classes.len(), head: head.unwrap_or(base.head), ..base };
    let mut model = FoloObbModel::with_rng(&config, &mut Rng::seed(args.seed)).map_err(nn)?;
    model.set_classes(classes.to_vec()).map_err(nn)?;
    let (loaded, path) = match &start {
        Start::Scratch => return Ok((model, Vec::new())),
        Start::Detector(path, file) => (model.transfer_from(file).map_err(nn)?.loaded.len(), path),
        Start::Task(path, source) => {
            let classes = source.classes() == model.classes();
            let same = |name: &str| classes || !is_class_output(name);
            (setup::copy_fitting(&**source, &model, same).map_err(eng)?, path)
        }
    };
    let log = setup::transferred(loaded, &model, path);
    Ok((model, vec![log]))
}

struct Training {
    trainer: ObbTrainer,
    train: ObbLoader,
    val: ObbLoader,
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
        let step = |batch: &ObbBatch| {
            let loss = trainer.train_step(batch)?;
            Ok((batch.indices.len(), [loss.box_, loss.cls, loss.dfl, loss.angle]))
        };
        let Some(loss) = fit::mean_losses(train.epoch(epoch as u32), go_on, step)? else { return Ok(None) };
        trainer.end_epoch()?;
        let val = measured(&trainer.validate(val)?);
        let terms = ["box", "cls", "dfl", "angle"].into_iter().zip(loss).collect();
        Ok(Some(Epoch { loss: terms, total: loss.iter().sum(), val }))
    }

    fn save(&self, path: &Path, metrics: &Value) -> folo_vision::Result<()> {
        self.trainer.with_averaged(|model| save_weights(path, model.metadata()?, metrics, model))
    }
}

/// The metrics under the names of a detector's. Here they compare rotated boxes.
fn measured(report: &ObbReport) -> Measured {
    let per_class = report.classes.iter().map(|c| {
        json!({
            "class": c.class, "truths": c.instances, "map50": c.ap50, "map75": c.ap75, "map50_95": c.ap50_95,
            "recall50": c.recall50,
        })
    });
    let numbers = |of: [f64; 3]| of.map(|v| v as f32).to_vec();
    Measured {
        images: report.images,
        objects: Some(report.instances),
        metrics: json!({
            "map50": report.map50, "map75": report.map75, "map50_95": report.map50_95, "recall50": report.recall50,
            "per_class": per_class.collect::<Vec<_>>(),
        }),
        fitness: ("map50_95", report.map50_95),
        columns: vec!["mAP50", "mAP75", "mAP50-95"],
        overall: numbers([report.map50, report.map75, report.map50_95]),
        per_class: report.classes.iter().map(|c| (c.class, numbers([c.ap50, c.ap75, c.ap50_95]))).collect(),
        notes: Vec::new(),
        warnings: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use folo_core::with_no_grad;
    use folo_data::dataset::obb::{ObbBox, parse_obb_labels};
    use folo_nn::Module;

    use super::*;

    fn found(class: u32, [cx, cy, w, h, angle]: [f32; 5]) -> ObbDetection {
        ObbDetection { bbox: ObbBox { cx, cy, w, h, angle }, score: 0.5, class }
    }

    #[test]
    fn label_files_read_back_as_the_same_boxes() {
        let boxes = [
            found(2, [30.0, 20.0, 24.0, 8.0, 0.6]),
            // Its left half is outside, and the last one is all outside.
            found(0, [0.0, 20.0, 40.0, 10.0, 0.0]),
            found(1, [-50.0, 20.0, 10.0, 10.0, 0.3]),
        ];
        let text = labels(&boxes, (80, 40), false);
        let (lines, warnings) = parse_obb_labels(&text, Some(3)).unwrap();
        assert!(lines.len() == 2 && warnings.is_empty(), "{text}{warnings:?}");
        let read = |i: usize| lines[i].to_box(80, 40).unwrap();
        for (got, want) in read(0).corners().iter().flatten().zip(boxes[0].bbox.corners().iter().flatten()) {
            assert!((got - want).abs() < 1e-3, "{text}");
        }
        assert_eq!((lines[1].class, read(1).cx, read(1).w.max(read(1).h)), (0, 10.0, 20.0));
        let scored = labels(&boxes, (80, 40), true);
        assert!(scored.lines().all(|l| l.split(' ').count() == 10 && l.ends_with(" 0.500000")), "{scored}");
    }
    #[test]
    fn other_classes_take_no_place_from_a_wanted_box() {
        let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(2));
        for head in ["o2m", "o2o"] {
            let config = ModelConfig { head: head.into(), ..ModelConfig::new("n", 2).unwrap() };
            let mut model = FoloObbModel::with_rng(&config, &mut Rng::seed(1)).unwrap();
            // A new model gives all boxes the same class. Here it changes from one stride to the next.
            let outputs = model.named_tensors().into_iter().filter(|t| is_class_output(&t.name));
            let (biases, weights): (Vec<_>, Vec<_>) = outputs.partition(|t| t.tensor.dims().len() == 1);
            assert!(biases.len() >= 3 && biases.len() == weights.len());
            for (i, (bias, weight)) in biases.iter().zip(&weights).enumerate() {
                let own = if i % 2 == 0 { [1.0f32, -1.0] } else { [-1.0, 1.0] };
                with_no_grad(|| {
                    bias.tensor.copy_from(&Tensor::from_slice(&own, [2]).unwrap()).unwrap();
                    weight.tensor.copy_from(&weight.tensor.mul_scalar(0.01).unwrap()).unwrap();
                });
            }
            model.fuse().unwrap();
            let find = |classes, max_det| {
                let nms = NmsConfig { conf: 0.0, iou: Obb::IOU, max_det, classes, ..Default::default() };
                detect(&model, &x, &nms).unwrap().remove(0)
            };
            let all = find(None, usize::MAX);
            // Not the class of the best box.
            let class = 1 - all[0].class;
            let mut wanted: Vec<_> = all.into_iter().filter(|d| d.class == class).collect();
            wanted.truncate(2);
            assert!(!wanted.is_empty(), "{head}: no box of class {class}");
            assert_eq!(find(Some(vec![class]), 2), wanted, "{head}");
        }
    }
}
