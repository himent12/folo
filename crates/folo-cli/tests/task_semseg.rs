//! `folo val`, `predict` and `export` of semantic segmentation models on a small dataset, with the scores checked against
//! the masks that `predict --save-maps` writes. What does not need the program is in `src/task/`.

mod common;

use std::path::Path;

use common::{Cli, assert_match, assert_omits, events_of, varr, vf, vs, vu, write_files};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::dataset::semseg::ClassMask;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_vision::InputSize;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::{Value, json};

/// The model predicts only `road` and `ghost`. The masks have the first three.
const CLASSES: [&str; 5] = ["road", "sky", "car", "ghost", "never"];
/// The pictures to validate on. They differ in size, and each counts with all of its pixels.
const PICTURES: [(&str, [usize; 2]); 3] = [("a", [64, 48]), ("b", [40, 64]), ("c", [96, 32])];
/// What the mask files hold for the first three classes, and for a pixel without a class.
const VALUES: ([u8; 3], u8) = ([7, 23, 26], 0);

/// The class of a pixel in the masks: blocks of 8 x 8 pixels, below four rows without a class.
fn truth(x: usize, y: usize) -> Option<usize> {
    (y >= 4).then_some((x / 8 + y / 8) % 3)
}

fn picture(path: &Path, [w, h]: [usize; 2]) {
    let pixel =
        |x: u32, y: u32| image::Rgb([x * 255 / w as u32, y * 255 / h as u32, x * y % 256].map(|v| v as u8));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::RgbImage::from_fn(w as u32, h as u32, pixel).save(path).unwrap();
}

fn yaml(t: &Cli, names: &[&str], keys: &str) {
    let text = format!("train: images/train\nval: images/val\nnames: {names:?}\n{keys}\n");
    write_files(t, &[("data/data.yaml", text.as_bytes())]);
}

const MAPPING: &str = "label_mapping: {0: ignore_label, 7: 0, 23: 1, 26: 2}";

/// Sets the scores that each class has everywhere.
fn set_bias(model: &FoloSemSegModel, values: [f32; 5]) {
    let parameters = model.named_parameters();
    let (_, bias) = parameters.iter().find(|(name, _)| name == "decoder.out.bias").unwrap();
    let _guard = folo_core::no_grad();
    bias.copy_from(&Tensor::from_vec(values.to_vec(), bias.dims()).unwrap()).unwrap();
}

/// Searches the score with which `ghost` gets about half of a picture, and `road` the rest.
fn mix(model: &FoloSemSegModel, name: &str, t: &Cli) {
    let picture = [folo_data::read_image(&t.join(format!("data/images/val/{name}.png"))).unwrap()];
    let (mut low, mut high) = (-100.0, 100.0);
    loop {
        let score = (low + high) / 2.0;
        set_bias(model, [0.0, -1e4, -1e4, score, -1e4]);
        let map = model.predict(&picture, 64).unwrap().remove(0);
        let ghost = map.data().iter().filter(|&&class| class == 3).count() as f32 / map.data().len() as f32;
        if (0.3..=0.7).contains(&ghost) {
            break;
        }
        *(if ghost < 0.3 { &mut low } else { &mut high }) = score;
        assert!(high - low > 1e-4, "the scores are the same for every pixel");
    }
}

/// `@semseg.folo`, and `@data` with one image to train on and [`PICTURES`] to validate on.
fn files(t: &Cli) -> FoloSemSegModel {
    for (split, name, [w, h]) in
        PICTURES.map(|(name, size)| ("val", name, size)).into_iter().chain([("train", "d", [64, 64])])
    {
        picture(&t.join("data/images").join(split).join(format!("{name}.png")), [w, h]);
        let value = |i: usize| truth(i % w, i / w).map_or(VALUES.1, |class| VALUES.0[class]);
        let mask = ClassMask::from_raw(w, h, (0..w * h).map(value).collect()).unwrap();
        std::fs::create_dir_all(t.join("data/masks").join(split)).unwrap();
        mask.write_png(&t.join("data/masks").join(split).join(format!("{name}.png"))).unwrap();
    }
    yaml(t, &CLASSES, MAPPING);

    let config = ModelConfig { bn_momentum: 0.9, ..ModelConfig::new("n", CLASSES.len()).unwrap() };
    let rng = &mut Rng::seed(1);
    let mut model = FoloSemSegModel::new(&config, rng).unwrap();
    model.detector.set_classes(CLASSES.map(String::from).to_vec()).unwrap();
    model.detector.set_imgsz(64);
    // A new model gives every pixel the same scores until its running statistics fit.
    let noise: Vec<f32> = (0..2 * 3 * 64 * 64).map(|_| rng.uniform(0.0, 1.0)).collect();
    model.train();
    model.forward(&Tensor::from_vec(noise, [2, 3, 64, 64]).unwrap()).unwrap();
    model.eval();
    mix(&model, "a", t);
    model.save(t.join("semseg.folo")).unwrap();
    model
}

/// The records of a command, and what it says to people.
fn both(t: &Cli, spec: &str) -> (Vec<Value>, String) {
    let (code, lines, text) = t.run(spec);
    assert_eq!(code, 0, "{spec}: {text}");
    (lines, text)
}

fn mean(values: &[Option<f64>]) -> f64 {
    let values: Vec<_> = values.iter().flatten().collect();
    values.iter().copied().sum::<f64>() / values.len() as f64
}

#[test]
fn the_scores_are_those_of_the_masks_that_predict_saves() {
    let t = Cli::new("task-semseg").cpu();
    files(&t);
    let lines = t.lines("predict --model @semseg.folo @data/images/val --batch 2 --save @out --save-maps");
    let images = events_of(&lines, "prediction");
    assert_eq!(images.len(), 3);
    let mut confusion = [[0u64; 5]; 5];
    for (image, (name, [w, h])) in images.iter().zip(PICTURES) {
        assert_match(
            image,
            json!({ "task": "semseg", "image": { "width": w, "height": h }, "dtype": "f32" }),
        );
        assert_omits(image, &["boxes", "labels", "depth_map"]);
        let saved = t.join("out/masks").join(format!("{name}.png"));
        assert_eq!(Path::new(vs(&image["mask"])).file_name(), saved.file_name());
        // Without the `label_mapping` of the dataset: the file holds the class ids of the model.
        let map = ClassMask::read_png(&saved).unwrap();
        assert_eq!([map.width(), map.height()], [w, h]);
        let mut counts = [0; 5];
        for (i, &class) in map.data().iter().enumerate() {
            counts[usize::from(class)] += 1;
            if let Some(truth) = truth(i % w, i / w) {
                confusion[truth][usize::from(class)] += 1;
            }
        }
        let classes = varr(&image["semseg"]["classes"]);
        assert_eq!(classes.len(), counts.iter().filter(|n| **n > 0).count(), "{image}");
        assert!(classes.is_sorted_by(|a, b| vu(&a["pixels"]) >= vu(&b["pixels"])), "{image}");
        for one in classes {
            let class = vu(&one["class"]) as usize;
            assert_eq!((vs(&one["name"]), vu(&one["pixels"])), (CLASSES[class], counts[class]));
            assert!((vf(&one["fraction"]) - counts[class] as f64 / (w * h) as f64).abs() < 1e-6, "{one}");
        }
        let [source, copy] =
            [&t.join("data/images/val").join(format!("{name}.png")), Path::new(vs(&image["saved"]))]
                .map(|path| folo_data::read_image(path).unwrap());
        assert_eq!((source.width, source.height), (copy.width, copy.height));
        assert_ne!(source.data, copy.data, "the copy shows the classes");
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({ "event": "done", "task": "semseg", "images": 3, "failed": 0 }));
    assert!(vs(&done["masks_saved_to"]).ends_with("masks"), "{done}");
    assert_omits(done, &["depths_saved_to", "depth_scale"]);

    let of_truth = confusion.map(|row| row.iter().sum::<u64>());
    let predicted: [u64; 5] = std::array::from_fn(|c| confusion.iter().map(|row| row[c]).sum());
    let hits: [u64; 5] = std::array::from_fn(|c| confusion[c][c]);
    let ratio = |a: u64, b: u64| (b > 0).then_some(a as f64 / b as f64);
    let ious: [_; 5] = std::array::from_fn(|c| ratio(hits[c], of_truth[c] + predicted[c] - hits[c]));
    let accuracies: [_; 5] = std::array::from_fn(|c| ratio(hits[c], of_truth[c]));
    // `ghost` is in no mask but predicted, which counts as 0. `never` is neither, and is left out of the means.
    assert_eq!((of_truth[3], ious[3], ious[4]), (0, Some(0.0), None));
    assert!(predicted[3] > 0 && ious[0] > Some(0.0), "{confusion:?}");

    let (lines, text) = both(&t, "val --model @semseg.folo --data @data --batch 2");
    let val = &lines[0];
    let pixels: u64 = of_truth.iter().sum();
    assert_match(
        val,
        json!({ "task": "semseg", "split": "val", "imgsz": 64, "images": 3, "skipped_images": 0,
                "classes_with_iou": 4, "pixels": pixels, "device": "cpu", "dtype": "f32" }),
    );
    assert_omits(val, &["boxes", "map50", "depth_scale"]);
    assert_eq!(pixels, PICTURES.iter().map(|(_, [w, h])| (w * (h - 4)) as u64).sum::<u64>());
    assert_eq!(val["confusion"], json!(confusion));
    let weighted = (0..5).map(|c| ious[c].unwrap_or(0.0) * of_truth[c] as f64 / pixels as f64).sum::<f64>();
    for (key, want) in [
        ("miou", mean(&ious)),
        ("mean_accuracy", mean(&accuracies)),
        ("fw_iou", weighted),
        ("pixel_accuracy", hits.iter().sum::<u64>() as f64 / pixels as f64),
    ] {
        assert!((vf(&val[key]) - want).abs() < 1e-9, "{key}: {want} in {val}");
    }
    let per_class = varr(&val["per_class"]);
    assert_eq!(per_class.len(), 5);
    for (c, one) in per_class.iter().enumerate() {
        assert_match(one, json!({ "class": c, "name": CLASSES[c], "pixels": of_truth[c] }));
        for (key, want) in [("iou", ious[c]), ("accuracy", accuracies[c])] {
            let close = match want {
                Some(want) => (vf(&one[key]) - want).abs() < 1e-9,
                None => one[key].is_null(),
            };
            assert!(close, "{key}: {want:?} in {one}");
        }
    }
    for needle in [
        "(3 images) at 64px",
        "pixel acc",
        "mean IoU over 4 of 5 classes",
        "mean accuracy over 3 (in the masks)",
        "an IoU of 0: ghost",
    ] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    let row = |name: &str| text.lines().find_map(|l| l.trim_start().strip_prefix(name)).unwrap_or_default();
    assert_eq!(row("never ").split_whitespace().collect::<Vec<_>>(), ["-", "-", "0.000"], "{text}");
    assert!(row("ghost ").trim_start().starts_with("0.000"), "{text}");
}

#[test]
fn masks_are_written_only_on_request_and_never_over_those_of_the_dataset() {
    let t = Cli::new("task-semseg-save").cpu();
    files(&t);
    let predict = "predict --model @semseg.folo @data/images/val";
    let (_, text) = both(&t, &format!("{predict} --max-frames 1 --save @out --save-maps"));
    assert!(text.contains("masks in ") && text.contains("semseg ") && text.contains("% "), "{text}");
    let lines = t.lines(&format!("{predict} --save @pictures"));
    assert_omits(&lines[0], &["mask"]);
    assert_omits(lines.last().unwrap(), &["masks_saved_to"]);
    assert!(!t.join("pictures/masks").exists());

    let read =
        || PICTURES.map(|(name, _)| std::fs::read(t.join(format!("data/masks/val/{name}.png"))).unwrap());
    let before = read();
    for flags in ["", " --save-maps"] {
        let e = t.usage(&format!("{predict} --save @data/masks/val{flags}"));
        assert!(vs(&e["message"]).contains("would overwrite the mask of"), "{e}");
    }
    assert_eq!(read(), before);
    // A source folder with a `masks` folder of its own.
    let e = t.usage("predict --model @semseg.folo @data --save @mixed --save-maps");
    assert!(vs(&e["message"]).contains("--save-maps would mix masks with"), "{e}");
}

#[test]
fn a_dataset_that_does_not_fit_is_refused() {
    let t = Cli::new("task-semseg-data").cpu();
    files(&t);
    let val = "val --model @semseg.folo --data @data";
    let refused = |needle: &str| t.err_msg(1, "invalid_dataset", needle, val);
    yaml(&t, &["sky", "road", "car", "ghost", "never"], MAPPING);
    refused("class 0 is `sky` in the dataset and `road` in the model");
    yaml(&t, &CLASSES[..4], MAPPING);
    refused("the dataset has 4 classes, the model 5");
    yaml(&t, &CLASSES, &format!("ignore_index: 200\n{MAPPING}"));
    refused("the dataset ignores the value 200, the model 255");
    let ignored = "ignore_label";
    yaml(
        &t,
        &CLASSES,
        &format!("label_mapping: {{0: {ignored}, 7: {ignored}, 23: {ignored}, 26: {ignored}}}"),
    );
    refused("nothing to measure: no pixel in the masks of the 3 images has a class");
    yaml(&t, &CLASSES, MAPPING);
    t.err_msg(1, "invalid_dataset", "no test images", &format!("{val} --split test"));
    t.err(3, "dataset_not_found", "val --model @semseg.folo --data @none");

    // An image without its mask is left out, but not one of another split.
    for mask in ["val/a.png", "train/d.png"] {
        std::fs::remove_file(t.join("data/masks").join(mask)).unwrap();
    }
    let (lines, text) = both(&t, val);
    assert_match(&lines[0], json!({ "images": 2, "skipped_images": 1 }));
    assert!(text.contains("warning: 1 image(s) are left out") && text.contains("no mask for"), "{text}");
}

#[test]
fn damaged_weights_are_an_error_and_not_class_0() {
    let t = Cli::new("task-semseg-damaged").cpu();
    let model = files(&t);
    set_bias(&model, [0.0, 0.0, f32::NAN, 0.0, 0.0]);
    model.save(t.join("semseg.folo")).unwrap();
    for command in
        ["val --data @data", "predict @data/images/val", "predict @data/images/val --save @out --save-maps"]
    {
        let command = format!("{command} --model @semseg.folo");
        t.err_msg(1, "internal", "its weights are damaged, or too large for f32", &command);
    }
    assert!(!t.join("out").exists());
}

#[test]
fn a_model_is_exported_and_runs_on() {
    let t = Cli::new("task-semseg-export").cpu();
    files(&t);
    let roads = |file: &str| {
        let lines = t.lines(&format!("predict --model @{file} @data/images/val"));
        let road = |image: &&Value| {
            let classes = varr(&image["semseg"]["classes"]).iter();
            classes.filter(|c| c["name"] == "road").map(|c| vf(&c["fraction"])).sum::<f64>()
        };
        events_of(&lines, "prediction").iter().map(road).collect::<Vec<_>>()
    };
    let want = roads("semseg.folo");
    assert_eq!(want.len(), 3);
    for (format, file, off) in [("folo", "semseg-fused.folo", 0.01), ("folo-f16", "semseg-f16.folo", 0.05)] {
        let made = t.ok(&format!("export --model @semseg.folo --format {format}"));
        assert_match(&made, json!({ "task": "semseg", "format": format, "fused": true, "classes": CLASSES }));
        let got = roads(file);
        assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < off), "{format}: {got:?} is not {want:?}");
    }
    // The scores of an eighth of each side, or the probabilities of every pixel.
    for (flags, name, side) in [("", "logits", 8), ("--decode", "scores", 64)] {
        let onnx = t.ok(&format!("export --model @semseg.folo --format onnx --output @{name}.onnx {flags}"));
        assert_match(&onnx, json!({ "task": "semseg", "imgsz": 64, "decode": !flags.is_empty() }));
        let outputs = varr(&onnx["outputs"]);
        assert_eq!(
            (outputs.len(), &outputs[0]["name"], &outputs[0]["shape"]),
            (1, &json!(name), &json!([1, 5, side, side]))
        );
    }
}

#[test]
fn the_padding_of_a_wide_picture_can_be_left_out() {
    let t = Cli::new("task-semseg-rect").cpu();
    let mut model = files(&t);
    mix(&model, "c", &t);
    model.save(t.join("wide.folo")).unwrap();
    model.fuse().unwrap();
    let picture = [folo_data::read_image(&t.join("data/images/val/c.png")).unwrap()];
    let [square, trimmed] =
        [("", InputSize::from(64)), ("--rect", InputSize::rect(64))].map(|(flag, size)| {
            let out = format!("out{flag}");
            let command =
                format!("predict --model @wide.folo @data/images/val/c.png --save @{out} --save-maps {flag}");
            let lines = t.lines(&command);
            assert_match(lines.last().unwrap(), json!({ "event": "done", "imgsz": 64, "rect": size.rect }));
            let saved = ClassMask::read_png(&t.join(out).join("masks/c.png")).unwrap();
            assert_eq!([saved.width(), saved.height()], [96, 32], "{command}");
            assert!(saved == model.predict(&picture, size).unwrap()[0], "{command}");
            saved
        });
    assert!(square.data() != trimmed.data(), "nothing was compared");
}
