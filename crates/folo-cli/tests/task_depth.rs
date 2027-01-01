//! `folo train`, `val` and `predict` of depth models on small generated datasets, with the scores checked against the
//! depth maps that `predict --save-maps` writes. What does not need the program is in `src/task/`.

mod common;

use std::path::{Path, PathBuf};

use common::{
    Cli, assert_files, assert_match, assert_no_temp_files, assert_omits, events_of, read_json,
    save_tiny_model, varr, vf, vs, vu,
};
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::dataset::depth::{DepthMap, DepthUnits, SyntheticDepthConfig, read_depth, write_depth};
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_vision::depth::{DepthRange, FoloDepthModel};
use serde_json::{Value, json};

const RANGE: DepthRange = DepthRange { min_depth: 0.5, max_depth: 8.0 };

/// `@depth.folo` and `@data`, with two images to train on and three to validate on.
fn files(t: &Cli) {
    let config = ModelConfig { bn_momentum: 0.9, ..ModelConfig::new("n", 2).unwrap() };
    let rng = &mut Rng::seed(1);
    let mut model = FoloDepthModel::new(&config, RANGE, rng).unwrap();
    // A new model gives every pixel the same depth until its running statistics fit. One pass in training mode is
    // enough for maps with some contrast.
    let noise: Vec<f32> = (0..2 * 3 * 64 * 64).map(|_| rng.uniform(0.0, 1.0)).collect();
    model.train();
    model.forward(&Tensor::from_vec(noise, [2, 3, 64, 64]).unwrap()).unwrap();
    model.eval();
    model.set_imgsz(64);
    model.save(t.join("depth.folo")).unwrap();
    let cfg = SyntheticDepthConfig {
        images: 5,
        width: 64,
        height: 48,
        seed: 5,
        val_fraction: 0.6,
        ..Default::default()
    };
    write_depth(&cfg, &t.join("data"), ImageFormat::Png).unwrap();
}

/// The maps of `@data/depths/val`, by name.
fn measured(t: &Cli) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(t.join("data/depths/val")).unwrap();
    let mut paths: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
    paths.sort();
    paths
}

fn read(path: &Path, depth_scale: f32) -> DepthMap {
    read_depth(path, &DepthUnits { depth_scale, ..DepthUnits::default() }).unwrap()
}

/// The records of a command, and what it says to people.
fn both(t: &Cli, spec: &str) -> (Vec<Value>, String) {
    let (code, lines, text) = t.run(spec);
    assert_eq!(code, 0, "{spec}: {text}");
    (lines, text)
}

/// Mean relative error, root mean square error and share within a factor of 1.25 of one image, each with how far the
/// rounding of a map to steps of `step` can move it.
fn scores(predicted: &DepthMap, measured: &DepthMap, step: f64) -> [(f64, f64); 3] {
    let pairs = predicted.data.iter().zip(&measured.data).map(|(&p, &t)| (f64::from(p), f64::from(t)));
    let pairs: Vec<_> = pairs.filter(|(_, t)| (0.5..=8.0).contains(t)).collect();
    let mean =
        |of: &dyn Fn(f64, f64) -> f64| pairs.iter().map(|&(p, t)| of(p, t)).sum::<f64>() / pairs.len() as f64;
    let near = |p: f64, t: f64| [-step, 0.0, step].map(|d| ((p + d) / t).max(t / (p + d)) < 1.25);
    [
        (mean(&|p, t| (p - t).abs() / t), mean(&|_, t| step / t)),
        (mean(&|p, t| (p - t) * (p - t)).sqrt(), step),
        (mean(&|p, t| f64::from(near(p, t)[1])), mean(&|p, t| f64::from(near(p, t)[0] != near(p, t)[2]))),
    ]
}

#[test]
fn the_scores_are_those_of_the_maps_that_predict_saves() {
    let t = Cli::new("task-depth").cpu();
    files(&t);
    let truth = measured(&t);

    let (lines, text) = both(&t, "val --model @depth.folo --data @data --batch 2");
    let val = &lines[0];
    assert_match(
        val,
        json!({ "task": "depth", "split": "val", "imgsz": 64, "images": 3, "images_without_depth": 0,
                "skipped_images": 0, "min_depth": 0.5, "max_depth": 8.0, "in_range_share": 1.0,
                "depth_scale": 1000.0, "median_scaling": false, "device": "cpu", "dtype": "f32" }),
    );
    assert_omits(val, &["boxes", "per_class", "map50"]);
    for needle in ["(3 images) at 64px", "AbsRel", "<1.25^3", "100.0% of the measured", "1000 steps per unit"]
    {
        assert!(text.contains(needle), "{needle}: {text}");
    }

    let lines = t.lines("predict --model @depth.folo @data/images/val --batch 2 --save @out --save-maps");
    let images = events_of(&lines, "prediction");
    assert_eq!(images.len(), 3);
    let mut sums = [(0.0, 0.0); 3];
    for (image, truth) in images.iter().zip(&truth) {
        assert_match(
            image,
            json!({ "task": "depth", "image": { "width": 64, "height": 48 }, "dtype": "f32" }),
        );
        assert_omits(image, &["boxes", "labels"]);
        let name = truth.file_name().unwrap();
        let saved = t.join("out/depths").join(name);
        assert_eq!(Path::new(vs(&image["depth_map"])).file_name(), saved.file_name());
        let map = read(&saved, 1000.0);
        assert_eq!((map.width, map.height), (64, 48));
        let depths: Vec<_> = map.data.iter().map(|&d| f64::from(d)).collect();
        let (min, max) = depths.iter().fold((f64::MAX, 0.0_f64), |(a, b), &d| (a.min(d), b.max(d)));
        let mean = depths.iter().sum::<f64>() / depths.len() as f64;
        assert!(max > min, "the map is not flat");
        for (key, want) in [("min", min), ("mean", mean), ("max", max)] {
            assert!((vf(&image["depth"][key]) - want).abs() < 6e-4, "{key}: {want} in {image}");
        }
        let [source, copy] = [t.join("data/images/val").join(name), vs(&image["saved"]).into()]
            .map(|p: PathBuf| folo_data::read_image(&p).unwrap());
        assert_eq!((source.width, source.height), (copy.width, copy.height));
        assert_ne!(source.data, copy.data, "the copy shows the depths");
        for (sum, (score, off)) in sums.iter_mut().zip(scores(&map, &read(truth, 1000.0), 0.0005)) {
            *sum = (sum.0 + score / 3.0, sum.1 + off / 3.0);
        }
    }
    for (key, (want, off)) in ["abs_rel", "rmse", "delta1"].into_iter().zip(sums) {
        assert!((vf(&val[key]) - want).abs() <= off + 1e-5, "{key}: {want} +- {off} in {val}");
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": "depth", "images": 3, "failed": 0, "depth_scale": 1000.0 }),
    );
    assert!(vs(&done["depths_saved_to"]).ends_with("depths"), "{done}");

    // Other steps per metre, and no maps.
    let (lines, text) = both(
        &t,
        "predict --model @depth.folo @data/images/val --max-frames 1 --save @kitti --save-maps --depth-scale 256",
    );
    assert!(text.contains("depth maps in ") && text.contains(", mean "), "{text}");
    assert_eq!(lines[1]["depth_scale"], 256.0);
    let name = truth[0].file_name().unwrap();
    let [fine, coarse] = [("out", 1000.0), ("kitti", 256.0)]
        .map(|(dir, scale)| read(&t.join(dir).join("depths").join(name), scale));
    assert!(fine.data.iter().zip(&coarse.data).all(|(a, b)| (a - b).abs() < 0.003));
    let lines = t.lines("predict --model @depth.folo @data/images/val --save @pictures");
    assert_omits(&lines[0], &["depth_map"]);
    assert_omits(lines.last().unwrap(), &["depths_saved_to", "depth_scale"]);
    assert!(!t.join("pictures/depths").exists());

    // The pictures have the names of the measured maps, and must not replace them.
    let bytes = || measured(&t).iter().map(|p| (p.clone(), std::fs::read(p).unwrap())).collect::<Vec<_>>();
    let before = bytes();
    for flags in ["", " --save-maps"] {
        let e =
            t.usage(&format!("predict --model @depth.folo @data/images/val --save @data/depths/val{flags}"));
        assert!(vs(&e["message"]).contains("would overwrite the depth map of"), "{e}");
        assert_eq!(bytes(), before, "{flags}");
    }
    // Nor the masks of the same images.
    let mask = t.join("data/masks/val").join(name);
    std::fs::create_dir_all(mask.parent().unwrap()).unwrap();
    image::GrayImage::from_pixel(64, 48, image::Luma([1])).save(&mask).unwrap();
    let before = std::fs::read(&mask).unwrap();
    let e = t.usage("predict --model @depth.folo @data/images/val --save @data/masks/val");
    assert!(vs(&e["message"]).contains("would overwrite the mask of"), "{e}");
    assert_eq!(std::fs::read(&mask).unwrap(), before);
}

#[test]
fn a_dataset_says_how_its_maps_are_read_and_which_images_it_lacks() {
    let t = Cli::new("task-depth-data").cpu();
    files(&t);
    let val = "val --model @depth.folo --data @data";
    let plain = t.ok(val);

    // Four times the depths, and some of them too far for the model.
    let (lines, text) = both(&t, &format!("{val} --depth-scale 250 --median-scaling"));
    let scaled = &lines[0];
    assert_match(scaled, json!({ "depth_scale": 250.0, "median_scaling": true }));
    // A picture can have all of its depths too far away.
    assert_eq!(vu(&scaled["images"]) + vu(&scaled["images_without_depth"]), 3, "{scaled}");
    let share = vf(&scaled["in_range_share"]);
    assert!(share > 0.0 && share < 1.0 && scaled["rmse"] != plain["rmse"], "{scaled}");
    assert!(text.contains("250 steps per unit") && text.contains("--median-scaling"), "{text}");
    // Nothing is left when millimetres are read as metres.
    let e = t.err(1, "invalid_dataset", &format!("{val} --depth-scale 1"));
    assert!(vs(&e["hint"]).contains("--depth-scale"), "{e}");

    // An image without its map is left out, but not one of another split.
    let maps = measured(&t);
    std::fs::remove_file(&maps[0]).unwrap();
    for entry in std::fs::read_dir(t.join("data/depths/train")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let (lines, text) = both(&t, val);
    assert_match(&lines[0], json!({ "images": 2, "skipped_images": 1 }));
    assert!(text.contains("warning: 1 image(s) are left out") && text.contains("has no depth map"), "{text}");

    // 8-bit maps have no scale.
    for map in &maps[1..] {
        let gray = image::GrayImage::from_fn(64, 48, |x, _| image::Luma([if x < 16 { 51 } else { 204 }]));
        gray.save(map).unwrap();
    }
    let (lines, text) = both(&t, val);
    assert_match(&lines[0], json!({ "images": 2, "depth_scale": null, "in_range_share": 0.75 }));
    assert!(text.contains("warning: 2 of 2 depth maps have 8 bits"), "{text}");
    let e = t.usage(&format!("{val} --depth-scale 1000"));
    assert!(vs(&e["message"]).contains("has 8 bits"), "{e}");

    // An unreadable image is reported and the others go on.
    std::fs::write(t.join("data/images/val/broken.png"), "no image").unwrap();
    let lines = t.lines("predict --model @depth.folo @data/images/val");
    assert_eq!((events_of(&lines, "error").len(), events_of(&lines, "prediction").len()), (1, 3));
    assert_match(lines.last().unwrap(), json!({ "images": 3, "failed": 1 }));
}

#[test]
fn a_depth_model_is_exported_and_runs_on() {
    let t = Cli::new("task-depth-export").cpu();
    files(&t);
    let depths = |file: &str| {
        let lines = t.lines(&format!("predict --model @{file} @data/images/val"));
        events_of(&lines, "prediction").iter().map(|l| vf(&l["depth"]["mean"])).collect::<Vec<_>>()
    };
    let want = depths("depth.folo");
    for (format, file, off) in [("folo", "depth-fused.folo", 1e-4), ("folo-f16", "depth-f16.folo", 1e-2)] {
        let made = t.ok(&format!("export --model @depth.folo --format {format}"));
        assert_match(&made, json!({ "task": "depth", "format": format, "fused": true }));
        let got = depths(file);
        assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < off), "{format}: {got:?} is not {want:?}");
    }
    let onnx = t.ok("export --model @depth.folo --format onnx --dynamic-batch");
    assert_match(&onnx, json!({ "task": "depth", "imgsz": 64, "batch": "dynamic" }));
    assert_eq!(varr(&onnx["outputs"]).iter().map(|o| vs(&o["name"])).collect::<Vec<_>>(), ["depth"]);
    assert!(vu(&onnx["bytes"]) > 0, "{onnx}");

    // The shape of a camera, and a depth for every fourth pixel of each side.
    let wide = t.ok("export --model @depth.folo --format onnx --output @wide.onnx --frame 1280x480");
    assert_match(&wide, json!({ "task": "depth", "imgsz": 64, "height": 32, "width": 64 }));
    assert_eq!(wide["inputs"][0]["shape"], json!([1, 3, 32, 64]));
    assert_eq!(wide["outputs"][0]["shape"], json!([1, 1, 8, 16]));
}

/// The messages of the log lines of a run.
fn said(lines: &[Value]) -> Vec<String> {
    events_of(lines, "log").iter().map(|l| vs(&l["message"]).to_string()).collect()
}

/// The smallest size, so that a run is short.
const TRAIN: &str = "train --task depth --data @data --imgsz 64 --batch 2 --seed 3 --project @runs";

#[test]
fn training_writes_the_model_that_it_measured() {
    let t = Cli::new("task-depth-train").cpu();
    files(&t);
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);
    // With averaged weights, which is the default, and without.
    for (name, flags) in [("mean", "--weights @detector.folo"), ("last", "--set ema=false")] {
        let train = format!("{TRAIN} --epochs 2 --max-depth 20 --name {name} {flags}");
        let lines = t.lines(&train);
        let run = t.join("runs").join(name);
        let said = said(&lines);
        let all = said.join("\n");
        assert!(said.iter().any(|l| l == "folo-n-depth on cpu: 2 training and 3 validation images"), "{all}");
        assert_eq!(said[0].contains("tensors come from"), name == "mean", "{all}");
        // Two steps are too few for a model from scratch. Its records have no mAP.
        let short = "a depth model trained from scratch usually needs a few hundred";
        assert!(all.contains(short) == (name == "last") && !all.contains("mAP"), "{all}");
        let epochs = events_of(&lines, "epoch");
        assert_eq!(epochs.iter().map(|e| vu(&e["epoch"])).collect::<Vec<_>>(), [1, 2]);
        for epoch in &epochs {
            let loss = &epoch["train_loss"];
            let [silog, grad, total] = ["silog", "grad", "total"].map(|key| vf(&loss[key]));
            assert!(silog > 0.0 && grad > 0.0 && (silog + grad - total).abs() < 1e-3 * total, "{loss}");
            let val = json!({ "images_without_depth": 0, "depth_scale": 1000.0, "median_scaling": false });
            assert_match(&epoch["val"], val);
        }
        let done = lines.last().unwrap();
        assert_match(
            done,
            json!({ "event": "done", "task": "depth", "status": "completed", "epochs_completed": 2 }),
        );
        let best = &done["best"];
        let deltas: Vec<_> = epochs.iter().map(|e| vf(&e["val"]["delta1"])).collect();
        assert_eq!((vs(&best["metric"]), vf(&best["delta1"])), ("delta1", deltas[0].max(deltas[1])));
        assert_files(&run, &["config.json", "metrics.jsonl", "weights/best.folo", "weights/last.folo"]);
        assert_no_temp_files(&run.join("weights"));
        let config: Value = read_json(&run.join("config.json"));
        let want = json!({ "epochs": 2, "imgsz": 64, "batch": 2, "adamw": true, "lr0": 5e-4, "ema": name == "mean",
                           "min_depth": 0.1, "max_depth": 20.0, "depth_scale": 1000.0 });
        assert_match(&config, json!({ "task": "depth", "arch": "folo-n-depth", "train": want }));

        // The files hold the weights that were measured, and say what they can predict.
        for (file, metrics) in [("last", &epochs[1]["val"]), ("best", &done["best_metrics"])] {
            let model = format!("@runs/{name}/weights/{file}.folo");
            let val = t.ok(&format!("val --model {model} --data @data --batch 2"));
            assert_match(&val, json!({ "task": "depth", "imgsz": 64, "images": 3, "max_depth": 20.0 }));
            for key in ["abs_rel", "rmse", "silog", "delta1", "in_range_share"] {
                let (got, want) = (vf(&val[key]), vf(&metrics[key]));
                assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{name} {file} {key}: {got} {want}"
                );
            }
            assert_match(
                &t.ok(&format!("describe {model}")),
                json!({ "task": "depth", "imgsz": 64, "min_depth": 0.1, "max_depth": 20.0, "metrics": metrics }),
            );
        }
    }

    // A depth model is trained further, here for other depths.
    let last = "@runs/last/weights/last.folo";
    let (_, text) =
        both(&t, &format!("{TRAIN} --epochs 1 --name far --weights {last} --max-depth 40 --optimizer sgd"));
    for needle in ["depths from 0.1 to 40 now, and 0.1 to 20 in", "AbsRel", "silog", "delta1"] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    let model = t.ok("describe @runs/far/weights/best.folo");
    assert_eq!((vf(&model["min_depth"]), vf(&model["max_depth"])), (0.1, 40.0));
}

#[test]
fn training_says_what_is_wrong_with_the_depths() {
    let t = Cli::new("task-depth-wrong").cpu();
    files(&t);
    // Every depth is a thousand times too far for the model.
    let (code, lines, text) = t.run(&format!("{TRAIN} --epochs 1 --name far --depth-scale 1"));
    assert_eq!(code, 1, "{text}");
    assert!(said(&lines).iter().any(|l| l.starts_with("only 0% of the measured depths")), "{lines:?}");
    let failed = events_of(&lines, "status").pop().unwrap();
    assert_match(failed, json!({ "status": "failed" }));
    assert!(vs(&failed["error"]).contains("no training image has a measured depth between"), "{failed}");

    // 8-bit maps have no scale, in whichever split they are and however it is given.
    for (split, flag, value) in [("val", "--set depth_scale", "=1000"), ("train", "--depth-scale", " 1000")] {
        for entry in std::fs::read_dir(t.join("data/depths").join(split)).unwrap() {
            let gray = image::GrayImage::from_fn(64, 48, |x, _| image::Luma([if x < 16 { 51 } else { 204 }]));
            gray.save(entry.unwrap().path()).unwrap();
        }
        let e = t.usage(&format!("{TRAIN} --epochs 1 {flag}{value}"));
        let message = vs(&e["message"]);
        assert!(message.contains("has 8 bits") && message.contains(&format!("depths/{split}")), "{e}");
        assert!(vs(&e["hint"]).contains(flag), "{e}");
    }

    // An image whose file ends in its pixels can be opened, but not read. Another one takes its place.
    let image = t.join("data/images/train/000001.png");
    let bytes = std::fs::read(&image).unwrap();
    std::fs::write(&image, &bytes[..bytes.len() / 2]).unwrap();
    std::fs::remove_dir_all(t.join("data/depths/val")).unwrap();
    std::fs::remove_dir_all(t.join("data/images/val")).unwrap();
    let lines = t.lines(&format!("{TRAIN} --epochs 1 --name near --max-depth 1 --set median_scaling=true"));
    let val = json!({ "depth_scale": null, "median_scaling": true });
    assert_match(&events_of(&lines, "epoch")[0]["val"], val);
    let all = said(&lines).join("\n");
    for needle in ["2 of 2 depth maps have 8 bits", "validating on the training split", "1 training image(s)"]
    {
        assert!(all.contains(needle), "{needle}: {all}");
    }
}
