//! Semantic segmentation: the class of every pixel (`folo_vision::semseg`).

use std::cmp::Reverse;
use std::path::Path;

use folo_data::dataset::semseg::{ClassMask, LoadedSemSeg, SemSegDataset, open_semseg_splits};
use folo_data::{Image, Split};
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::InputSize;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::semseg::{FoloSemSegModel, SemSegReport, TASK};
use serde_json::{Value, json};

use super::{Evaluation, LISTED, MapTask, Measured, Task, draw, setup};
use crate::bench::rt_err;
use crate::cli::PredictArgs;
use crate::engine::{engine_error, open_path};
use crate::infer::{MapFiles, class_name};
use crate::output::CliError;

pub(super) struct SemSeg;

impl Task for SemSeg {
    const NAME: &'static str = TASK;
    const FLAGS: &'static [&'static str] = &["save_maps"];
    type Model = FoloSemSegModel;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<FoloSemSegModel> {
        FoloSemSegModel::from_file(file, purpose)
    }

    fn fuse(model: &mut FoloSemSegModel) -> folo_vision::Result<()> {
        model.fuse()
    }

    fn evaluate(model: &FoloSemSegModel, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        let data = open(on.data, on.split.into())?;
        let files = setup::pick(on, [&data.train, &data.val, &data.test], &data.report, |split| {
            split.entries().len()
        })?;
        let classes = model.detector.classes();
        check_names(files.class_names(), classes)?;
        let report = model.validate(files, on.imgsz, on.batch).map_err(|e| engine_error("val", e))?;
        // Every score would be 0, like those of a bad model.
        if report.num_pixels == 0 {
            let message = format!(
                "nothing to measure: no pixel in the masks of the {} images has a class, all have the ignore index {}",
                report.num_images,
                files.ignore_index()
            );
            return Err(rt_err("invalid_dataset", message)
                .hint("check the masks, and `label_mapping` and `ignore_index` in data.yaml"));
        }
        let mut all = measured(&report, classes);
        all.warnings.splice(..0, data.report.left_out_warning());
        all.metrics["skipped_images"] = json!(data.report.left_out() + report.unreadable.len());
        Ok(all)
    }

    fn to_onnx(
        model: &FoloSemSegModel,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

impl MapTask for SemSeg {
    const FILES: &'static MapFiles =
        &MapFiles { name: "mask", folder: "masks", saved_to: "masks_saved_to", key: "mask" };
    type Map = ClassMask;

    fn predict(
        model: &FoloSemSegModel,
        images: &[Image],
        size: InputSize,
    ) -> folo_vision::Result<Vec<ClassMask>> {
        model.predict(images, size)
    }

    fn summary(model: &FoloSemSegModel, map: &ClassMask) -> (Value, String) {
        let (classes, shares) = (model.detector.classes(), shares(map));
        let object = |s: &Share| {
            json!({ "class": s.class, "name": class_name(classes, s.class), "pixels": s.pixels,
                    "fraction": s.fraction })
        };
        let listed = shares.iter().take(LISTED);
        let mut line: Vec<_> =
            listed.map(|s| format!("{} {}", class_name(classes, s.class), s.percent())).collect();
        if shares.len() > LISTED {
            line.push(format!("{} more", shares.len() - LISTED));
        }
        (json!({ "classes": shares.iter().map(object).collect::<Vec<_>>() }), line.join(", "))
    }

    /// Every pixel in the colour of its class, and a list of the classes.
    fn draw(model: &FoloSemSegModel, canvas: &mut Image, map: &ClassMask) {
        draw::classes(canvas, map);
        let row = |s: &Share| draw::Row {
            name: draw::printable(&class_name(model.detector.classes(), s.class), s.class),
            value: s.percent(),
            bar: 1.0,
            color: draw::map_color(s.class),
        };
        draw::list(canvas, &shares(map).iter().map(row).collect::<Vec<_>>());
    }

    fn encode(map: &ClassMask, _: &PredictArgs) -> Result<Vec<u8>, CliError> {
        map.encode_png().map_err(|e| engine_error("predict", e.into()))
    }
}

/// How much of an image a class covers.
struct Share {
    class: u32,
    pixels: u64,
    fraction: f64,
}

impl Share {
    /// What is there is never called 0%.
    fn percent(&self) -> String {
        let percent = format!("{:.0}%", 100.0 * self.fraction);
        if percent == "0%" { "<1%".into() } else { percent }
    }
}

/// The classes that have a pixel of `map`: the largest first, equal ones by id.
fn shares(map: &ClassMask) -> Vec<Share> {
    let mut counts = [0u64; 256];
    map.data().iter().for_each(|&class| counts[usize::from(class)] += 1);
    let total = map.data().len() as f64;
    let share = |(class, pixels)| Share { class, pixels, fraction: pixels as f64 / total };
    let mut shares: Vec<_> = (0..).zip(counts).filter(|&(_, n)| n > 0).map(share).collect();
    shares.sort_by_key(|s| Reverse(s.pixels));
    shares
}

/// The dataset of `--data` with only this split filled.
fn open(data: &str, split: Split) -> Result<LoadedSemSeg, CliError> {
    let path = Path::new(data);
    let accepted = format!(
        "a data.yaml, or a folder with classes.txt, pictures in images/{split} and a PNG of the same name for each in \
         masks/{split}"
    );
    open_path(path, data, &accepted, || open_semseg_splits(path, &[split]))
}

/// Refuses a dataset whose class ids mean something else than those of the model: every score would be wrong. The model
/// itself compares the number of classes and the ignore index.
fn check_names(data: &[String], model: &[String]) -> Result<(), CliError> {
    let other = data.iter().zip(model).enumerate().find(|(_, (data, model))| data != model);
    let Some((class, (have, want))) = other.filter(|_| data.len() == model.len()) else { return Ok(()) };
    Err(rt_err(
        "invalid_dataset",
        format!("class {class} is `{have}` in the dataset and `{want}` in the model"),
    )
    .hint(
        "give the dataset the classes of the model in the same order, with `names` and `label_mapping` in data.yaml; \
         `folo describe <model>` lists them",
    ))
}

/// The scores of a model with these classes, in the order of the records.
fn measured(report: &SemSegReport, classes: &[String]) -> Measured {
    let all = &report.per_class;
    let total = all.len();
    let scored = all.iter().filter(|c| c.iou.is_some()).count();
    let in_masks = all.iter().filter(|c| c.accuracy.is_some()).count();
    let mut notes = Vec::new();
    // A class that is only predicted has an IoU, but no accuracy.
    if in_masks < total {
        notes.push(format!(
            "mean IoU over {scored} of {total} classes (in the masks or predicted), mean accuracy over {in_masks} (in \
             the masks): the others show -"
        ));
    }
    // Without them the mean would be higher, and nothing else says where it comes from.
    let wrong: Vec<_> = all.iter().filter(|c| c.pixels == 0 && c.iou.is_some()).collect();
    if !wrong.is_empty() {
        let names = wrong.iter().take(LISTED).map(|c| class_name(classes, c.class as u32));
        let more = if wrong.len() > LISTED { ", ..." } else { "" };
        notes.push(format!(
            "predicted but in no mask, which counts as an IoU of 0: {}{more}",
            names.collect::<Vec<_>>().join(", ")
        ));
    }
    let per_class = all
        .iter()
        .map(|c| json!({ "class": c.class, "pixels": c.pixels, "iou": c.iou, "accuracy": c.accuracy }));
    let share = |pixels: u64| pixels as f64 / report.num_pixels as f64;
    let row = |c: &folo_vision::semseg::ClassIou| {
        let number = |v: Option<f64>| v.unwrap_or(f64::NAN);
        let cells = [number(c.iou), number(c.accuracy), share(c.pixels)];
        (c.class as u32, cells.map(|v| v as f32).to_vec())
    };
    Measured {
        images: report.num_images as u64,
        objects: None,
        metrics: json!({
            "miou": report.miou, "fw_iou": report.fw_iou, "pixel_accuracy": report.pixel_accuracy,
            "mean_accuracy": report.mean_accuracy, "classes_with_iou": scored, "pixels": report.num_pixels,
            "per_class": per_class.collect::<Vec<_>>(),
            "confusion": report.confusion.chunks_exact(total.max(1)).collect::<Vec<_>>(),
        }),
        fitness: ("miou", report.miou),
        columns: vec!["IoU", "accuracy", "share", "fwIoU", "pixel acc"],
        overall: [report.miou, report.mean_accuracy, 1.0, report.fw_iou, report.pixel_accuracy]
            .map(|v| v as f32)
            .to_vec(),
        per_class: all.iter().map(row).collect(),
        notes,
        warnings: setup::unreadable(&report.unreadable).into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use folo_vision::semseg::SemSegEvaluator;

    use super::*;

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn the_largest_class_comes_first_and_none_is_called_0_percent() {
        let mut data = vec![7; 1000];
        data[..300].fill(2);
        data[300..600].fill(1);
        data[999] = 255;
        let shares = shares(&ClassMask::from_raw(50, 20, data).unwrap());
        let found: Vec<_> = shares.iter().map(|s| (s.class, s.pixels, s.percent())).collect();
        assert_eq!(
            found,
            [(7, 399, "40%".into()), (1, 300, "30%".into()), (2, 300, "30%".into()), (255, 1, "<1%".into())]
        );
        assert_eq!(shares[1].fraction, 0.3);
    }

    #[test]
    fn classes_without_an_iou_and_those_in_no_mask_are_named() {
        let of = |predicted: &[u8], truth: &[u8]| {
            let mask = |values: &[u8]| ClassMask::from_raw(values.len(), 1, values.to_vec()).unwrap();
            let mut all = SemSegEvaluator::new(4, 255).unwrap();
            all.add_image(&mask(predicted), &mask(truth)).unwrap();
            measured(&all.compute(), &names(&["road", "sky", "car", "bus"]))
        };
        // Every class is in a mask, and the pixel without one does not count.
        let all = of(&[0, 1, 2, 2, 0], &[0, 1, 2, 3, 255]);
        assert!(all.notes.is_empty(), "{:?}", all.notes);
        assert_eq!((&all.metrics["classes_with_iou"], &all.metrics["pixels"]), (&json!(4), &json!(4)));
        assert_eq!(all.fitness, ("miou", 0.625));

        // A car is nowhere, and a bus only where the model sees one.
        let some = of(&[0, 1, 3, 1], &[0, 1, 1, 1]);
        assert_eq!(some.notes.len(), 2, "{:?}", some.notes);
        assert!(some.notes[0].starts_with("mean IoU over 3 of 4 classes"), "{}", some.notes[0]);
        assert!(some.notes[0].contains("mean accuracy over 2 (in the masks)"), "{}", some.notes[0]);
        assert!(some.notes[1].ends_with("an IoU of 0: bus"), "{}", some.notes[1]);
        let car = &some.metrics["per_class"][2];
        assert_eq!(car, &json!({ "class": 2, "pixels": 0, "iou": null, "accuracy": null }));
        let (class, cells) = &some.per_class[2];
        assert!(*class == 2 && cells[0].is_nan() && cells[1].is_nan() && cells[2] == 0.0, "{cells:?}");
        assert_eq!(some.metrics["per_class"][3]["iou"], 0.0);
        assert_eq!(some.metrics["confusion"][1], json!([0, 2, 0, 1]));
        assert_eq!(some.overall.len(), some.columns.len());

        // Every class has an IoU, but the bus has no accuracy.
        let bus = of(&[0, 1, 2, 3], &[0, 1, 2, 2]);
        assert!(bus.notes[0].starts_with("mean IoU over 4 of 4 classes"), "{}", bus.notes[0]);
        assert!(bus.notes[0].contains("mean accuracy over 3 (in the masks)"), "{}", bus.notes[0]);
        assert_eq!(bus.metrics["mean_accuracy"], json!(2.5 / 3.0));
    }

    #[test]
    fn a_class_with_another_name_is_refused() {
        let model = names(&["road", "sky"]);
        check_names(&model, &model).unwrap();
        let e = check_names(&names(&["road", "car"]), &model).unwrap_err();
        assert_eq!(
            (e.code.as_str(), e.message.as_str()),
            ("invalid_dataset", "class 1 is `car` in the dataset and `sky` in the model")
        );
        // The model itself refuses another number of classes.
        check_names(&names(&["sky", "road", "car"]), &model).unwrap();
    }
}
