//! `folo val`, `predict`, and `export` of semantic segmentation models on a small dataset, with scores checked
//! against the masks that `predict --save-maps` writes.

mod common;

use std::path::Path;

use common::{
    Cli, assert_annotated, assert_contains_all, assert_match, assert_omits, events_of, varr, vf, vs, vu,
    write_files,
};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::dataset::semseg::ClassMask;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_vision::InputSize;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::json;

const CLASSES: [&str; 5] = ["road", "sky", "car", "ghost", "never"];
const PICTURES: [(&str, [usize; 2]); 3] = [("a", [64, 48]), ("b", [40, 64]), ("c", [96, 32])];
const VALUES: ([u8; 3], u8) = ([7, 23, 26], 0);
const MAPPING: &str = "label_mapping: {0: ignore_label, 7: 0, 23: 1, 26: 2}";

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

fn set_bias(model: &FoloSemSegModel, values: [f32; 5]) {
    let params = model.named_parameters();
    let (_, bias) = params.iter().find(|(n, _)| n == "decoder.out.bias").unwrap();
    let _g = folo_core::no_grad();
    bias.copy_from(&Tensor::from_vec(values.to_vec(), bias.dims()).unwrap()).unwrap();
}

fn mix(model: &FoloSemSegModel, name: &str, t: &Cli) {
    let pic = [folo_data::read_image(&t.join(format!("data/images/val/{name}.png"))).unwrap()];
    let (mut low, mut high) = (-100.0, 100.0);
    loop {
        let score = (low + high) / 2.0;
        set_bias(model, [0.0, -1e4, -1e4, score, -1e4]);
        let map = model.predict(&pic, 64).unwrap().remove(0);
        let ghost = map.data().iter().filter(|&&c| c == 3).count() as f32 / map.data().len() as f32;
        if (0.3..=0.7).contains(&ghost) {
            break;
        }
        *(if ghost < 0.3 { &mut low } else { &mut high }) = score;
        assert!(high - low > 1e-4, "scores are flat");
    }
}

fn files(t: &Cli) -> FoloSemSegModel {
    for (split, name, [w, h]) in
        PICTURES.map(|(n, sz)| ("val", n, sz)).into_iter().chain([("train", "d", [64, 64])])
    {
        picture(&t.join("data/images").join(split).join(format!("{name}.png")), [w, h]);
        let value = |i: usize| truth(i % w, i / w).map_or(VALUES.1, |c| VALUES.0[c]);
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
    let noise: Vec<f32> = (0..2 * 3 * 64 * 64).map(|_| rng.uniform(0.0, 1.0)).collect();
    model.train();
    model.forward(&Tensor::from_vec(noise, [2, 3, 64, 64]).unwrap()).unwrap();
    model.eval();
    mix(&model, "a", t);
    model.save(t.join("semseg.folo")).unwrap();
    model
}

fn mean(values: &[Option<f64>]) -> f64 {
    let vals: Vec<_> = values.iter().flatten().collect();
    vals.iter().copied().sum::<f64>() / vals.len() as f64
}

#[test]
fn semseg_predict_val_export_rect_and_save_guards() {
    let t = Cli::new("task-semseg").cpu();
    let mut model = files(&t);

    // 1. `predict --save-maps` masks match `val` confusion matrix and derived metrics.
    let pred = t.sub("predict --model @semseg.folo @data/images/val");
    let (lines, text) = pred.both("--batch 2 --save @out --save-maps");
    assert!(text.contains("masks in ") && text.contains("semseg ") && text.contains("% "), "{text}");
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
        let map = ClassMask::read_png(&saved).unwrap();
        assert_eq!([map.width(), map.height()], [w, h]);
        let mut counts = [0; 5];
        for (i, &c) in map.data().iter().enumerate() {
            counts[usize::from(c)] += 1;
            if let Some(gt) = truth(i % w, i / w) {
                confusion[gt][usize::from(c)] += 1;
            }
        }
        let classes = varr(&image["semseg"]["classes"]);
        assert_eq!(classes.len(), counts.iter().filter(|n| **n > 0).count());
        assert!(classes.is_sorted_by(|a, b| vu(&a["pixels"]) >= vu(&b["pixels"])));
        for one in classes {
            let c = vu(&one["class"]) as usize;
            assert_eq!((vs(&one["name"]), vu(&one["pixels"])), (CLASSES[c], counts[c]));
            assert!((vf(&one["fraction"]) - counts[c] as f64 / (w * h) as f64).abs() < 1e-6);
        }
        assert_annotated(image);
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({ "event": "done", "task": "semseg", "images": 3, "failed": 0 }));
    assert!(vs(&done["masks_saved_to"]).ends_with("masks"));
    assert_omits(done, &["depths_saved_to", "depth_scale"]);

    let of_truth = confusion.map(|row| row.iter().sum::<u64>());
    let predicted: [u64; 5] = std::array::from_fn(|c| confusion.iter().map(|row| row[c]).sum());
    let hits: [u64; 5] = std::array::from_fn(|c| confusion[c][c]);
    let ratio = |a: u64, b: u64| (b > 0).then_some(a as f64 / b as f64);
    let ious: [_; 5] = std::array::from_fn(|c| ratio(hits[c], of_truth[c] + predicted[c] - hits[c]));
    let accuracies: [_; 5] = std::array::from_fn(|c| ratio(hits[c], of_truth[c]));
    assert!(
        of_truth[3] == 0
            && ious[3] == Some(0.0)
            && ious[4].is_none()
            && predicted[3] > 0
            && ious[0] > Some(0.0)
    );

    let (lines, text) = t.both("val --model @semseg.folo --data @data --batch 2");
    let val = &lines[0];
    let pixels: u64 = of_truth.iter().sum();
    assert_match(
        val,
        json!({ "task": "semseg", "split": "val", "imgsz": 64, "images": 3, "skipped_images": 0, "classes_with_iou": 4, "pixels": pixels, "device": "cpu", "dtype": "f32" }),
    );
    assert_omits(val, &["boxes", "map50", "depth_scale"]);
    assert_eq!(val["confusion"], json!(confusion));
    let weighted = (0..5).map(|c| ious[c].unwrap_or(0.0) * of_truth[c] as f64 / pixels as f64).sum::<f64>();
    for (k, want) in [
        ("miou", mean(&ious)),
        ("mean_accuracy", mean(&accuracies)),
        ("fw_iou", weighted),
        ("pixel_accuracy", hits.iter().sum::<u64>() as f64 / pixels as f64),
    ] {
        assert!((vf(&val[k]) - want).abs() < 1e-9, "{k}: {want} in {val}");
    }
    for (c, one) in varr(&val["per_class"]).iter().enumerate() {
        assert_match(one, json!({ "class": c, "name": CLASSES[c], "pixels": of_truth[c] }));
        for (k, want) in [("iou", ious[c]), ("accuracy", accuracies[c])] {
            assert!(want.map_or(one[k].is_null(), |w| (vf(&one[k]) - w).abs() < 1e-9));
        }
    }
    assert_contains_all(
        &text,
        &[
            "(3 images) at 64px",
            "pixel acc",
            "mean IoU over 4 of 5 classes",
            "mean accuracy over 3 (in the masks)",
            "an IoU of 0: ghost",
        ],
    );
    let row = |n: &str| text.lines().find_map(|l| l.trim_start().strip_prefix(n)).unwrap_or_default();
    assert!(
        row("never ").split_whitespace().collect::<Vec<_>>() == ["-", "-", "0.000"]
            && row("ghost ").trim_start().starts_with("0.000")
    );

    // 2. Save guards (no masks without `--save-maps`, never overwrite dataset masks or mix into `masks`).
    let no_maps = pred.lines("--save @pictures");
    assert_omits(&no_maps[0], &["mask"]);
    assert_omits(no_maps.last().unwrap(), &["masks_saved_to"]);
    assert!(!t.join("pictures/masks").exists());
    let read_masks =
        || PICTURES.map(|(n, _)| std::fs::read(t.join(format!("data/masks/val/{n}.png"))).unwrap());
    let before = read_masks();
    pred.usage_msgs(&[
        ("would overwrite the mask of", "--save @data/masks/val"),
        ("would overwrite the mask of", "--save @data/masks/val --save-maps"),
    ]);
    assert_eq!(read_masks(), before);
    t.err_msg(
        2,
        "usage",
        "--save-maps would mix masks with",
        "predict --model @semseg.folo @data --save @mixed --save-maps",
    );

    // 3. Export (`folo`, `folo-f16`, `onnx` raw & `--decode`).
    let roads = |file: &str| {
        events_of(&t.lines(&format!("predict --model @{file} @data/images/val")), "prediction")
            .iter()
            .map(|img| {
                varr(&img["semseg"]["classes"])
                    .iter()
                    .filter(|c| c["name"] == "road")
                    .map(|c| vf(&c["fraction"]))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    let want = roads("semseg.folo");
    for (format, file, off) in [("folo", "semseg-fused.folo", 0.01), ("folo-f16", "semseg-f16.folo", 0.05)] {
        assert_match(
            &t.ok(&format!("export --model @semseg.folo --format {format}")),
            json!({ "task": "semseg", "format": format, "fused": true, "classes": CLASSES }),
        );
        assert!(want.iter().zip(&roads(file)).all(|(a, b)| (a - b).abs() < off));
    }
    for (flags, name, side) in [("", "logits", 8), ("--decode", "scores", 64)] {
        let onnx = t.ok(&format!("export --model @semseg.folo --format onnx --output @{name}.onnx {flags}"));
        assert_match(&onnx, json!({ "task": "semseg", "imgsz": 64, "decode": !flags.is_empty() }));
        let outputs = varr(&onnx["outputs"]);
        assert_eq!(
            (outputs.len(), &outputs[0]["name"], &outputs[0]["shape"]),
            (1, &json!(name), &json!([1, 5, side, side]))
        );
    }

    // 4. `--rect` drops letterbox padding on wide images.
    mix(&model, "c", &t);
    model.save(t.join("wide.folo")).unwrap();
    model.fuse().unwrap();
    let pic = [folo_data::read_image(&t.join("data/images/val/c.png")).unwrap()];
    let [square, trimmed] =
        [("", InputSize::from(64)), ("--rect", InputSize::rect(64))].map(|(flag, size)| {
            let out = format!("out{flag}");
            let lines = t.lines(&format!(
                "predict --model @wide.folo @data/images/val/c.png --save @{out} --save-maps {flag}"
            ));
            assert_match(lines.last().unwrap(), json!({ "event": "done", "imgsz": 64, "rect": size.rect }));
            let saved = ClassMask::read_png(&t.join(out).join("masks/c.png")).unwrap();
            assert!(
                [saved.width(), saved.height()] == [96, 32] && saved == model.predict(&pic, size).unwrap()[0]
            );
            saved
        });
    assert!(square.data() != trimmed.data());
}

#[test]
fn semseg_dataset_validation_and_damaged_weights() {
    let t = Cli::new("task-semseg-err").cpu();
    let model = files(&t);
    let val = "val --model @semseg.folo --data @data";

    for (names, keys, needle) in [
        (
            &["sky", "road", "car", "ghost", "never"][..],
            MAPPING,
            "class 0 is `sky` in the dataset and `road` in the model",
        ),
        (
            &CLASSES[..],
            "label_mapping: {0: ignore_label, 7: ignore_label, 23: ignore_label, 26: ignore_label}",
            "nothing to measure: no pixel in the masks of the 3 images has a class",
        ),
    ] {
        yaml(&t, names, keys);
        t.err_msg(1, "invalid_dataset", needle, val);
    }
    yaml(&t, &CLASSES, MAPPING);
    t.err_msg(1, "invalid_dataset", "no test images", &format!("{val} --split test"));
    t.err(3, "dataset_not_found", "val --model @semseg.folo --data @none");

    for mask in ["val/a.png", "train/d.png"] {
        std::fs::remove_file(t.join("data/masks").join(mask)).unwrap();
    }
    let (lines, text) = t.both(val);
    assert_match(&lines[0], json!({ "images": 2, "skipped_images": 1 }));
    assert!(text.contains("warning: 1 image(s) are left out") && text.contains("no mask for"));

    // NaN weights fail instead of silently mapping to class 0.
    set_bias(&model, [0.0, 0.0, f32::NAN, 0.0, 0.0]);
    model.save(t.join("semseg.folo")).unwrap();
    for cmd in ["val --data @data", "predict @data/images/val --save @out --save-maps"] {
        t.err_msg(
            1,
            "internal",
            "its weights are damaged, or too large for f32",
            &format!("{cmd} --model @semseg.folo"),
        );
    }
    assert!(!t.join("out").exists());
}
