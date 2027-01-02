//! `folo train`, `val`, `predict`, and `export` of depth models on small generated datasets, with scores checked
//! against the depth maps that `predict --save-maps` writes.

mod common;

use std::path::{Path, PathBuf};

use common::{
    Cli, assert_annotated, assert_contains_all, assert_files, assert_match, assert_no_temp_files,
    assert_omits, events_of, log_messages as said, read_json, save_tiny_model, vf, vmap_str, vs, vu,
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
const TRAIN: &str = "train --task depth --data @data --imgsz 64 --batch 2 --seed 3 --project @runs";

fn files(t: &Cli) {
    let config = ModelConfig { bn_momentum: 0.9, ..ModelConfig::new("n", 2).unwrap() };
    let rng = &mut Rng::seed(1);
    let mut model = FoloDepthModel::new(&config, RANGE, rng).unwrap();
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

fn measured(t: &Cli) -> Vec<PathBuf> {
    let mut paths: Vec<_> =
        std::fs::read_dir(t.join("data/depths/val")).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    paths
}

fn read(path: &Path, depth_scale: f32) -> DepthMap {
    read_depth(path, &DepthUnits { depth_scale, ..DepthUnits::default() }).unwrap()
}

fn scores(predicted: &DepthMap, measured: &DepthMap, step: f64) -> [(f64, f64); 3] {
    let pairs: Vec<_> = predicted
        .data
        .iter()
        .zip(&measured.data)
        .map(|(&p, &t)| (f64::from(p), f64::from(t)))
        .filter(|(_, t)| (0.5..=8.0).contains(t))
        .collect();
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
fn depth_val_predict_export_and_dataset_guards() {
    let t = Cli::new("task-depth").cpu();
    files(&t);
    let truth = measured(&t);

    // 1. `val` scores match the maps that `predict --save-maps` writes.
    let val_cli = t.sub("val --model @depth.folo --data @data");
    let (lines, text) = val_cli.both("--batch 2");
    let val = &lines[0];
    assert_match(
        val,
        json!({ "task": "depth", "split": "val", "imgsz": 64, "images": 3, "images_without_depth": 0,
                "skipped_images": 0, "min_depth": 0.5, "max_depth": 8.0, "in_range_share": 1.0,
                "depth_scale": 1000.0, "median_scaling": false, "device": "cpu", "dtype": "f32" }),
    );
    assert_omits(val, &["boxes", "per_class", "map50"]);
    assert_contains_all(
        &text,
        &["(3 images) at 64px", "AbsRel", "<1.25^3", "100.0% of the measured", "1000 steps per unit"],
    );

    let pred = t.sub("predict --model @depth.folo @data/images/val");
    let lines = pred.lines("--batch 2 --save @out --save-maps");
    let images = events_of(&lines, "prediction");
    assert_eq!(images.len(), 3);
    let mut sums = [(0.0, 0.0); 3];
    for (image, truth_p) in images.iter().zip(&truth) {
        assert_match(
            image,
            json!({ "task": "depth", "image": { "width": 64, "height": 48 }, "dtype": "f32" }),
        );
        assert_omits(image, &["boxes", "labels"]);
        let saved = t.join("out/depths").join(truth_p.file_name().unwrap());
        assert_eq!(Path::new(vs(&image["depth_map"])).file_name(), saved.file_name());
        let map = read(&saved, 1000.0);
        assert_eq!((map.width, map.height), (64, 48));
        let depths: Vec<_> = map.data.iter().map(|&d| f64::from(d)).collect();
        let (min, max) = depths.iter().fold((f64::MAX, 0.0_f64), |(a, b), &d| (a.min(d), b.max(d)));
        let mean = depths.iter().sum::<f64>() / depths.len() as f64;
        assert!(max > min);
        for (k, want) in [("min", min), ("mean", mean), ("max", max)] {
            assert!((vf(&image["depth"][k]) - want).abs() < 6e-4, "{k}: {want} in {image}");
        }
        assert_annotated(image);
        for (sum, (score, off)) in sums.iter_mut().zip(scores(&map, &read(truth_p, 1000.0), 0.0005)) {
            *sum = (sum.0 + score / 3.0, sum.1 + off / 3.0);
        }
    }
    for (k, (want, off)) in ["abs_rel", "rmse", "delta1"].into_iter().zip(sums) {
        assert!((vf(&val[k]) - want).abs() <= off + 1e-5, "{k}: {want} +- {off} in {val}");
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": "depth", "images": 3, "failed": 0, "depth_scale": 1000.0 }),
    );
    assert!(vs(&done["depths_saved_to"]).ends_with("depths"));

    // Custom depth scale, no-maps mode, and overwrite guards for depth maps & masks.
    let (lines, text) = pred.both("--max-frames 1 --save @kitti --save-maps --depth-scale 256");
    assert!(text.contains("depth maps in ") && text.contains(", mean ") && lines[1]["depth_scale"] == 256.0);
    let name = truth[0].file_name().unwrap();
    let [fine, coarse] =
        [("out", 1000.0), ("kitti", 256.0)].map(|(d, sc)| read(&t.join(d).join("depths").join(name), sc));
    assert!(fine.data.iter().zip(&coarse.data).all(|(a, b)| (a - b).abs() < 0.003));
    let no_maps = pred.lines("--save @pictures");
    assert_omits(&no_maps[0], &["depth_map"]);
    assert_omits(no_maps.last().unwrap(), &["depths_saved_to", "depth_scale"]);
    assert!(!t.join("pictures/depths").exists());

    let bytes = || measured(&t).iter().map(|p| (p.clone(), std::fs::read(p).unwrap())).collect::<Vec<_>>();
    let before = bytes();
    for flags in ["", "--save-maps"] {
        pred.err_msg(
            2,
            "usage",
            "would overwrite the depth map of",
            &format!("--save @data/depths/val {flags}"),
        );
        assert_eq!(bytes(), before);
    }
    let mask = t.join("data/masks/val").join(name);
    std::fs::create_dir_all(mask.parent().unwrap()).unwrap();
    image::GrayImage::from_pixel(64, 48, image::Luma([1])).save(&mask).unwrap();
    let before_mask = std::fs::read(&mask).unwrap();
    pred.err_msg(2, "usage", "would overwrite the mask of", "--save @data/masks/val");
    assert_eq!(std::fs::read(&mask).unwrap(), before_mask);

    // 2. Export (`folo`, `folo-f16`, `onnx` dynamic & `--frame`).
    let means = |file: &str| {
        events_of(&t.lines(&format!("predict --model @{file} @data/images/val")), "prediction")
            .iter()
            .map(|l| vf(&l["depth"]["mean"]))
            .collect::<Vec<_>>()
    };
    let want = means("depth.folo");
    let exp = t.sub("export --model @depth.folo");
    for (format, file, off) in [("folo", "depth-fused.folo", 1e-4), ("folo-f16", "depth-f16.folo", 1e-2)] {
        assert_match(
            &exp.ok(&format!("--format {format}")),
            json!({ "task": "depth", "format": format, "fused": true }),
        );
        assert!(want.iter().zip(&means(file)).all(|(a, b)| (a - b).abs() < off));
    }
    let onnx = exp.ok("--format onnx --dynamic-batch");
    assert_match(&onnx, json!({ "task": "depth", "imgsz": 64, "batch": "dynamic" }));
    assert!(vmap_str(&onnx["outputs"], "name") == ["depth"] && vu(&onnx["bytes"]) > 0);
    let wide = exp.ok("--format onnx --output @wide.onnx --frame 1280x480");
    assert_match(&wide, json!({ "task": "depth", "imgsz": 64, "height": 32, "width": 64 }));
    assert_eq!(
        (&wide["inputs"][0]["shape"], &wide["outputs"][0]["shape"]),
        (&json!([1, 3, 32, 64]), &json!([1, 1, 8, 16]))
    );

    // 3. Depth scale, median scaling, missing/8-bit maps, and unreadable image handling.
    let (lines, text) = val_cli.both("--depth-scale 250 --median-scaling");
    let scaled = &lines[0];
    assert_match(scaled, json!({ "depth_scale": 250.0, "median_scaling": true }));
    assert_eq!(vu(&scaled["images"]) + vu(&scaled["images_without_depth"]), 3);
    assert!((0.0..1.0).contains(&vf(&scaled["in_range_share"])) && scaled["rmse"] != val["rmse"]);
    assert!(text.contains("250 steps per unit") && text.contains("--median-scaling"));
    assert!(vs(&val_cli.err(1, "invalid_dataset", "--depth-scale 1")["hint"]).contains("--depth-scale"));

    std::fs::remove_file(&truth[0]).unwrap();
    for entry in std::fs::read_dir(t.join("data/depths/train")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let (lines, text) = val_cli.both("");
    assert_match(&lines[0], json!({ "images": 2, "skipped_images": 1 }));
    assert!(text.contains("warning: 1 image(s) are left out") && text.contains("has no depth map"));

    for map in &truth[1..] {
        image::GrayImage::from_fn(64, 48, |x, _| image::Luma([if x < 16 { 51 } else { 204 }]))
            .save(map)
            .unwrap();
    }
    let (lines, text) = val_cli.both("");
    assert_match(&lines[0], json!({ "images": 2, "depth_scale": null, "in_range_share": 0.75 }));
    assert!(text.contains("warning: 2 of 2 depth maps have 8 bits"));
    val_cli.err_msg(2, "usage", "has 8 bits", "--depth-scale 1000");

    std::fs::write(t.join("data/images/val/broken.png"), "no image").unwrap();
    let lines = pred.lines("");
    assert_eq!((events_of(&lines, "error").len(), events_of(&lines, "prediction").len()), (1, 3));
    assert_match(lines.last().unwrap(), json!({ "images": 3, "failed": 1 }));
}

#[test]
fn depth_training_parity_and_depth_errors() {
    let t = Cli::new("task-depth-train").cpu();
    files(&t);
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);

    let lines = t.lines(&format!("{TRAIN} --epochs 2 --max-depth 20 --name mean --weights @detector.folo"));
    let run = t.join("runs/mean");
    let logs = said(&lines);
    assert!(logs.iter().any(|l| l == "folo-n-depth on cpu: 2 training and 3 validation images"));
    assert!(logs[0].contains("tensors come from") && !logs.join("\n").contains("mAP"));
    let epochs = events_of(&lines, "epoch");
    assert_eq!(epochs.iter().map(|e| vu(&e["epoch"])).collect::<Vec<_>>(), [1, 2]);
    for epoch in &epochs {
        let [silog, grad, total] = ["silog", "grad", "total"].map(|k| vf(&epoch["train_loss"][k]));
        assert!(silog > 0.0 && grad > 0.0 && (silog + grad - total).abs() < 1e-3 * total);
        assert_match(
            &epoch["val"],
            json!({ "images_without_depth": 0, "depth_scale": 1000.0, "median_scaling": false }),
        );
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": "depth", "status": "completed", "epochs_completed": 2 }),
    );
    assert_eq!(
        (vs(&done["best"]["metric"]), vf(&done["best"]["delta1"])),
        ("delta1", vf(&epochs[0]["val"]["delta1"]).max(vf(&epochs[1]["val"]["delta1"])))
    );
    assert_files(&run, &["config.json", "metrics.jsonl", "weights/best.folo", "weights/last.folo"]);
    assert_no_temp_files(&run.join("weights"));
    assert_match(
        &read_json::<Value>(&run.join("config.json")),
        json!({ "task": "depth", "arch": "folo-n-depth", "train": { "epochs": 2, "imgsz": 64, "batch": 2, "adamw": true, "ema": true, "min_depth": 0.1, "max_depth": 20.0 } }),
    );

    for (file, metrics) in [("last", &epochs[1]["val"]), ("best", &done["best_metrics"])] {
        let model = format!("@runs/mean/weights/{file}.folo");
        let val = t.ok(&format!("val --model {model} --data @data --batch 2"));
        assert_match(&val, json!({ "task": "depth", "imgsz": 64, "images": 3, "max_depth": 20.0 }));
        for key in ["abs_rel", "rmse", "silog", "delta1", "in_range_share"] {
            let (got, want) = (vf(&val[key]), vf(&metrics[key]));
            assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{file} {key}: {got} {want}");
        }
        assert_match(
            &t.ok(&format!("describe {model}")),
            json!({ "task": "depth", "imgsz": 64, "min_depth": 0.1, "max_depth": 20.0, "metrics": metrics }),
        );
    }

    // Continuing depth training with a different depth range.
    let (_, text) = t.both(&format!(
        "{TRAIN} --epochs 1 --name far --weights @runs/mean/weights/last.folo --max-depth 40 --optimizer sgd"
    ));
    assert_contains_all(&text, &["depths from 0.1 to 40 now, and 0.1 to 20 in", "AbsRel", "silog", "delta1"]);
    let model = t.ok("describe @runs/far/weights/best.folo");
    assert_eq!((vf(&model["min_depth"]), vf(&model["max_depth"])), (0.1, 40.0));

    // Out-of-range depths, 8-bit scale rejection, and truncated training image recovery.
    let (code, lines, _) = t.run(&format!("{TRAIN} --epochs 1 --name bad-range --depth-scale 1"));
    assert!(code == 1 && said(&lines).iter().any(|l| l.starts_with("only 0% of the measured depths")));
    assert_eq!(events_of(&lines, "status").pop().unwrap()["status"], "failed");

    for entry in std::fs::read_dir(t.join("data/depths/train")).unwrap() {
        image::GrayImage::from_fn(64, 48, |x, _| image::Luma([if x < 16 { 51 } else { 204 }]))
            .save(entry.unwrap().path())
            .unwrap();
    }
    let e = t.usage(&format!("{TRAIN} --epochs 1 --depth-scale 1000"));
    assert!(vs(&e["message"]).contains("has 8 bits") && vs(&e["hint"]).contains("--depth-scale"));

    let img = t.join("data/images/train/000001.png");
    let bytes = std::fs::read(&img).unwrap();
    std::fs::write(&img, &bytes[..bytes.len() / 2]).unwrap();
    std::fs::remove_dir_all(t.join("data/depths/val")).unwrap();
    std::fs::remove_dir_all(t.join("data/images/val")).unwrap();
    let lines = t.lines(&format!("{TRAIN} --epochs 1 --name near --max-depth 1 --set median_scaling=true"));
    assert_match(
        &events_of(&lines, "epoch")[0]["val"],
        json!({ "depth_scale": null, "median_scaling": true }),
    );
    assert_contains_all(
        &said(&lines).join("\n"),
        &["2 of 2 depth maps have 8 bits", "validating on the training split", "1 training image(s)"],
    );
}
