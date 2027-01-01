//! `folo train --task segment` and `--task pose` on small generated datasets, then `val`, `predict`, `export` and
//! `describe` of the files they write, which find the task in the file.

mod common;

use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use common::{
    Cli, assert_contains_all, assert_files, assert_match, assert_no_temp_files, assert_omits, events_of,
    first_event, folo_cmd, read_json, save_tiny_model, tiny_model, varr, vf, vs, vstrs, vu, wait_exit_within,
};
use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::synthetic::SyntheticConfig;
use folo_data::synthetic::polygons::write_seg_yolo;
use folo_data::synthetic::stick::{StickConfig, write_pose_yolo};
use folo_nn::io::{CustomMetadata, FileMetadata, save_weights_any};
use folo_test_support::ChildGuard;
use folo_vision::segment::{FoloSegmentModel, NUM_PROTOS};
use serde_json::{Value, json};

const TINY: &str = "--imgsz 64 --batch 4 --seed 3 --project @runs";
const SHAPES: [&str; 2] = ["circle", "square"];

fn shapes(dir: &Path, images: usize, val_fraction: f32) {
    let classes = SHAPES.map(String::from).to_vec();
    let cfg = SyntheticConfig { images, imgsz: 64, seed: 5, classes, val_fraction, ..Default::default() };
    write_seg_yolo(&cfg, dir, ImageFormat::Png).unwrap();
}

fn figures(dir: &Path, images: usize, val_fraction: f32) {
    let cfg = StickConfig { images, imgsz: 64, seed: 5, val_fraction, ..Default::default() };
    write_pose_yolo(&cfg, dir, ImageFormat::Png).unwrap();
}

fn segment_file(path: &Path) {
    segment_file_with(path, &[]);
}

/// A segmentation model with changed keys of `folo.config`.
fn segment_file_with(path: &Path, changes: &[(&str, Value)]) {
    let detector = tiny_model(&SHAPES, Some(64), 1).into();
    let model = FoloSegmentModel::from_detector(detector, NUM_PROTOS, &mut Rng::seed(1)).unwrap();
    let meta = model.metadata().unwrap();
    let mut config = meta.config;
    for (key, value) in changes {
        config[key] = value.clone();
    }
    let meta = CustomMetadata::new(meta.task, meta.kind, meta.arch, config).unwrap();
    save_weights_any(path, &FileMetadata::Custom(meta), &model).unwrap();
}

fn warnings(lines: &[Value]) -> Vec<String> {
    let logs = events_of(lines, "log");
    logs.iter().filter(|l| l["level"] == "warn").map(|l| vs(&l["message"]).into()).collect()
}

/// What differs between the tasks.
struct Expected {
    task: &'static str,
    classes: &'static [&'static str],
    /// The task's loss terms and the key of its metrics.
    terms: [&'static str; 2],
    metrics: &'static str,
    /// The raw outputs that the head adds to the ONNX graph.
    outputs: &'static [&'static str],
}

/// Trains on `@data`, then runs every command on the result.
fn from_training_to_export(t: &Cli, want: &Expected, check_object: impl Fn(&Value)) {
    let (task, arch) = (want.task, format!("folo-n-{}", want.task));
    let lines = t.lines(&format!("train --task {task} --data @data --epochs 2 {TINY}"));
    let run = t.join(format!("runs/data-n-{task}"));
    let status: Vec<_> = events_of(&lines, "status").iter().map(|s| vs(&s["status"])).collect();
    assert_eq!(status, ["running", "completed"]);
    assert!(warnings(&lines)[0].contains("only 2 optimizer steps"), "{:?}", warnings(&lines));
    let epochs = events_of(&lines, "epoch");
    assert_eq!(epochs.iter().map(|e| vu(&e["epoch"])).collect::<Vec<_>>(), [1, 2]);
    for e in &epochs {
        let loss = &e["train_loss"];
        let parts: f64 = ["box", "cls", "dfl"].iter().chain(&want.terms).map(|k| vf(&loss[k])).sum();
        assert!(parts > 0.0 && (parts - vf(&loss["total"])).abs() < 1e-3 * parts, "{loss}");
        assert!(vf(&e["val"]["map50"]) <= 1.0 && vf(&e["val"][want.metrics]["map50_95"]) <= 1.0, "{e}");
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": task, "status": "completed", "epochs_completed": 2 }),
    );
    assert_eq!(done["best"]["metric"], format!("{}.map50_95", want.metrics));
    assert_eq!(done["best_metrics"], epochs[vu(&done["best"]["epoch"]) as usize - 1]["val"]);
    assert_files(&run, &["config.json", "metrics.jsonl", "weights/best.folo", "weights/last.folo"]);
    assert_no_temp_files(&run.join("weights"));
    let config: Value = read_json(&run.join("config.json"));
    assert_match(&config, json!({ "task": task, "arch": arch, "train": { "epochs": 2, "imgsz": 64 } }));
    let log = std::fs::read_to_string(run.join("metrics.jsonl")).unwrap();
    assert_eq!(log.lines().count(), lines.len() - 1, "all records but the last are in the log");

    let best = format!("@runs/data-n-{task}/weights/best.folo");
    let described = t.ok(&format!("describe {best}"));
    assert_match(
        &described,
        json!({ "task": task, "arch": arch, "imgsz": 64, "classes": want.classes, "fused": false,
                "dtype": "F32", "metrics": done["best_metrics"] }),
    );

    // The file gives the scores that training measured.
    let val = t.ok(&format!("val --model {best} --data @data --batch 4"));
    assert_match(&val, json!({ "task": task, "split": "val", "imgsz": 64, "images": 2, "device": "cpu" }));
    for (got, trained) in [
        (&val["map50"], &done["best_metrics"]["map50"]),
        (&val[want.metrics]["map50_95"], &done["best_metrics"][want.metrics]["map50_95"]),
    ] {
        assert!((vf(got) - vf(trained)).abs() < 1e-3, "{got} is not {trained}");
    }
    for list in [&val["per_class"], &val[want.metrics]["per_class"]] {
        assert!(!varr(list).is_empty());
        assert!(varr(list).iter().all(|c| want.classes.contains(&vs(&c["name"]))), "{list}");
    }
    let train_split = t.ok(&format!("val --model {best} --data @data --split train"));
    assert_eq!((vs(&train_split["split"]), vu(&train_split["images"])), ("train", 4));

    // After two epochs only a low threshold finds something.
    let predict = "--conf 0.0001 --max-det 3 --batch 2";
    let shown = t.lines(&format!("predict --model {best} @data/images/val {predict} --save @shown"));
    let images = events_of(&shown, "prediction");
    assert_eq!(images.len(), 2);
    for image in &images {
        assert_match(image, json!({ "task": task, "image": { "width": 64, "height": 64 }, "dtype": "f32" }));
        let objects = varr(&image["boxes"]);
        assert!((1..=3).contains(&objects.len()), "{image}");
        common::assert_scores_desc(objects);
        for object in objects {
            assert_eq!(object["name"], want.classes[vu(&object["class"]) as usize]);
            assert!(vf(&object["x1"]) <= vf(&object["x2"]) && vf(&object["y1"]) <= vf(&object["y2"]));
            check_object(object);
        }
        let (source, copy) = (vs(&image["file"]), vs(&image["saved"]));
        let [source, copy] = [source, copy].map(|p| folo_data::read_image(Path::new(p)).unwrap());
        assert_eq!((source.width, source.height), (copy.width, copy.height));
        assert_ne!(source.data, copy.data, "the copy is annotated");
    }
    let end = shown.last().unwrap();
    let found: usize = images.iter().map(|i| varr(&i["boxes"]).len()).sum();
    assert_match(end, json!({ "event": "done", "task": task, "images": 2, "failed": 0, "boxes": found }));

    // Exported weights find the same objects.
    let fused = t.ok(&format!("export --model {best} --output @fused.folo --format folo"));
    assert_match(&fused, json!({ "task": task, "fused": true, "dtype": "f32", "arch": arch }));
    let again = t.lines(&format!("predict --model @fused.folo @data/images/val {predict}"));
    for (a, b) in images.iter().zip(events_of(&again, "prediction")) {
        assert_eq!(a["boxes"], b["boxes"], "fusing before or after the export is the same");
    }
    let half = t.ok(&format!("export --model {best}"));
    assert_match(&half, json!({ "format": "folo-f16", "dtype": "f16", "fused": true }));
    let half_file = format!("@runs/data-n-{task}/weights/best-f16.folo");
    assert_match(
        &t.ok(&format!("describe {half_file}")),
        json!({ "task": task, "dtype": "F16", "fused": true }),
    );
    t.ok(&format!("predict --model {half_file} @data/images/val"));
    t.usage(&format!("export --model {half_file} --output @no.folo --format weights"));
    let weights = t.ok(&format!("export --model {best} --output @weights.folo --format weights"));
    assert_match(&weights, json!({ "fused": false, "dtype": "f32" }));

    let raw = t.ok(&format!("export --model {best} --format onnx --output @raw.onnx --dynamic-batch"));
    assert_match(&raw, json!({ "task": task, "format": "onnx", "imgsz": 64, "batch": "dynamic" }));
    let names = |record: &Value| -> Vec<String> {
        varr(&record["outputs"]).iter().map(|o| vs(&o["name"]).into()).collect()
    };
    assert_eq!(names(&raw), [&["box_raw", "cls_raw"], want.outputs].concat());
    let decoded = t.ok(&format!("export --model {half_file} --format onnx --output @decoded.onnx --decode"));
    assert_eq!(names(&decoded)[0], "det_out");
    // The shape of a camera: 32 + 8 + 2 places, and masks of a quarter of each side.
    let wide = t.ok(&format!("export --model {best} --format onnx --output @wide.onnx --frame 1280x480"));
    assert_match(&wide, json!({ "task": task, "imgsz": 64, "height": 32, "width": 64 }));
    assert_eq!(wide["inputs"][0]["shape"], json!([1, 3, 32, 64]));
    for output in varr(&wide["outputs"]) {
        let sides = if output["name"] == "proto_out" { json!([8, 16]) } else { json!([42]) };
        assert_eq!(varr(&output["shape"])[2..], varr(&sides)[..], "{output}");
    }
    assert_files(t, &["raw.onnx", "decoded.onnx", "wide.onnx"]);
}

#[test]
fn a_segment_model_from_training_to_export() {
    let t = Cli::new("task-segment").cpu();
    shapes(&t.join("data"), 6, 0.34);
    let want = Expected {
        task: "segment",
        classes: &SHAPES,
        terms: ["mask_bce", "mask_dice"],
        metrics: "masks",
        outputs: &["coef_raw", "proto_out"],
    };
    from_training_to_export(&t, &want, |object| {
        let mask = &object["mask"];
        assert_eq!(mask["size"], json!([64, 64]));
        let counts: Vec<u64> = varr(&mask["counts"]).iter().map(vu).collect();
        assert_eq!(counts.iter().sum::<u64>(), 64 * 64);
        assert_eq!(counts.iter().skip(1).step_by(2).sum::<u64>(), vu(&mask["area"]));
        assert_omits(object, &["keypoints"]);
    });
}

#[test]
fn a_pose_model_from_training_to_export() {
    let t = Cli::new("task-pose").cpu();
    figures(&t.join("data"), 6, 0.34);
    let want = Expected {
        task: "pose",
        classes: &["person"],
        terms: ["keypoint", "visibility"],
        metrics: "keypoints",
        outputs: &["kpt_raw"],
    };
    from_training_to_export(&t, &want, |object| {
        let keypoints = varr(&object["keypoints"]);
        assert_eq!(keypoints.len(), 13);
        for k in keypoints {
            let k: Vec<f64> = varr(k).iter().map(vf).collect();
            assert!(k.len() == 3 && k[..2].iter().all(|v| (0.0..=64.0).contains(v)), "{k:?}");
            assert!((0.0..=1.0).contains(&k[2]), "{k:?}");
        }
        assert_omits(object, &["mask"]);
    });
}

#[test]
fn training_starts_from_a_detector_or_a_model_of_the_task() {
    let t = Cli::new("task-weights").cpu();
    shapes(&t.join("data"), 3, 0.0);
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);
    segment_file(&t.join("segment.folo"));
    let count = |lines: &[Value]| {
        let logs = events_of(lines, "log");
        let line = logs.iter().map(|l| vs(&l["message"])).find(|m| m.contains("tensors come from")).unwrap();
        let mut numbers = line.split_whitespace().filter_map(|w| w.parse::<usize>().ok());
        (numbers.next().unwrap(), numbers.next().unwrap())
    };

    let from = |weights: &str| format!("train --task segment --data @data --epochs 1 {TINY} {weights}");
    // Other class names leave the six class outputs fresh.
    let lines = t.lines(&from("--weights @detector.folo --name detector"));
    let (loaded, total) = count(&lines);
    assert_eq!(total - loaded, 6);
    // Only a run from scratch is too short to learn from.
    let warned = warnings(&lines);
    assert!(warned.len() == 1 && warned[0].contains("validating on the training split"), "{warned:?}");
    assert_eq!(first_event(&lines, "epoch")["val"]["masks"]["per_class"].as_array().map(Vec::len), Some(2));

    let (loaded, all) = count(&t.lines(&from("--model @segment.folo --name same")));
    assert!(loaded == all && all > total, "{loaded} of {all}: the head comes along");

    figures(&t.join("figures"), 3, 0.0);
    let to_pose =
        |weights: &str| format!("train --task pose --data @figures --epochs 1 {TINY} --weights {weights}");
    let e = t.usage(&to_pose("@segment.folo"));
    assert_contains_all(vs(&e["message"]), &["is a segment model", "--task pose"]);
    t.err(3, "model_not_found", &to_pose("@missing.folo"));
    assert!(!t.join("runs/figures-n-pose").exists(), "a refused run leaves no folder");
}

#[test]
fn a_run_stops_after_its_batch_and_keeps_the_finished_epochs() {
    let t = Cli::new("task-stop");
    figures(&t.join("data"), 2, 0.0);
    let mut cmd = folo_cmd();
    let train = format!("train --task pose --data @data --epochs 1000 --device cpu --json {TINY}");
    cmd.args(t.args(&train)).stdout(Stdio::null()).stderr(Stdio::null());
    let mut child: ChildGuard = cmd.spawn().unwrap().into();
    let run = t.join("runs/data-n-pose");
    let deadline = Instant::now() + Duration::from_secs(60);
    while !run.join("weights/last.folo").exists() {
        assert!(Instant::now() < deadline && child.try_wait().unwrap().is_none(), "no epoch finished");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(t.ok("stop @runs/data-n-pose")["event"], "stop_requested");
    let status = wait_exit_within(&mut child, Duration::from_secs(60)).expect("the run stops");
    assert!(status.success());
    let log = common::json_lines(&std::fs::read_to_string(run.join("metrics.jsonl")).unwrap());
    assert_match(log.last().unwrap(), json!({ "event": "status", "status": "stopped" }));
    assert!(!events_of(&log, "epoch").is_empty() && events_of(&log, "epoch").len() < 1000);
}

#[test]
fn flags_and_files_that_do_not_fit_are_refused() {
    let t = Cli::new("task-refuse").cpu();
    shapes(&t.join("data"), 2, 0.0);
    segment_file(&t.join("segment.folo"));
    save_tiny_model(&t.join("detector.folo"), &SHAPES, Some(64), 1);

    // A task file with the detection trainer names the flag that is missing.
    for flag in ["--model", "--weights", "--resume"] {
        let e = t.usage(&format!("train --data @data --project @runs {flag} @segment.folo"));
        assert_contains_all(&e.to_string(), &["is a segment model", "--task segment"]);
    }
    let train = |flags: &str| format!("train --task segment --data @data --project @runs {flags}");
    for (flags, needle) in [
        ("--mosaic 0.5", "not use --mosaic for segment"),
        ("--resume @segment.folo", "not use --resume for segment"),
        ("--max-hours 1", "not use --max-hours for segment"),
        ("--classes circle", "not use --classes for segment"),
        ("--single-cls", "not use --single-cls for segment"),
        ("--fraction 0.5", "not use --fraction for segment"),
        ("--rect", "not use --rect for segment"),
        ("--cls-weights 1,2,1", "not use --cls-weights for segment"),
        ("--auto-cls-weights", "not use --auto-cls-weights for segment"),
        ("--weights @segment.folo --model folo-s", "cannot be used with '--model"),
        ("--batch auto", "--batch auto"),
        ("--optimizer musgd", "musgd"),
        ("--format coco", "YOLO"),
        ("--device gpu:0,1", "one device"),
        ("--device gpu:all", "one device"),
    ] {
        let e = t.usage(&train(flags));
        assert!(vs(&e["message"]).contains(needle), "{flags}: {e}");
    }
    t.bad_msgs(&[
        ("epochs", &train("--epochs 0")),
        ("mosaic", &train("--set mosaic=0.5")),
        ("fliplr", &train("--fliplr 2")),
        ("folo-q", &train("--model folo-q")),
        ("separators", &train("--name a/b")),
    ]);
    t.err(3, "dataset_not_found", &format!("train --task segment --data @none {TINY}"));
    // Boxes are no outlines, and polygons are no keypoints.
    t.err(1, "invalid_dataset", &format!("train --task pose --data @data {TINY}"));
    assert!(!t.join("runs").exists(), "a refused run leaves no folder");
    // As for a detector, a run that fails before its first checkpoint removes its folder, after its records said why.
    let (code, lines, _) = t.run(&train("--epochs 1 --imgsz 64 --set loss.detect.cls_gain=3e38"));
    assert_eq!((code, vs(&lines.last().unwrap()["error"]["code"])), (1, "training_failed"));
    let end = events_of(&lines, "status").pop().unwrap();
    assert_match(end, json!({ "status": "failed", "error_code": "training_failed" }));
    assert_eq!(std::fs::read_dir(t.join("runs")).unwrap().count(), 0);
    std::fs::remove_dir(t.join("runs")).unwrap();

    let val = "val --model @segment.folo --data @data --split train";
    for flags in ["--tta-hflip", "--coco", "--conf 0.1", "--precision int8"] {
        t.usage(&format!("{val} {flags}"));
    }
    let yaml = "train: data/images/train\nval: gone\nnames: [circle, square]\n";
    std::fs::write(t.join("gone.yaml"), yaml).unwrap();
    for (data, split, end) in [
        ("data", "test", "data has no test images"),
        ("gone.yaml", "val", "gone.yaml has no val images: val path \"gone\" does not exist"),
    ] {
        let val = format!("val --model @segment.folo --data @{data} --split {split}");
        let e = t.err(1, "invalid_dataset", &val);
        assert!(vs(&e["message"]).ends_with(end), "{e}");
    }
    t.bad(&format!("{val} --imgsz 65"));
    let predict = "predict --model @segment.folo @data/images/train";
    for flags in ["--track", "--tile 32", "--save @crops --save-crop", "--classes triangle"] {
        t.usage(&format!("{predict} {flags}"));
    }
    let e = t.usage("predict --model @segment.folo @clip.mp4");
    assert!(vs(&e["message"]).contains("images only"), "{e}");
    t.usage("export --model @segment.folo --format onnx --head o2m --output @no.onnx");
    t.usage("export --model @segment.folo --format onnx --project-neck --output @no.onnx");
    // Detector-only commands keep refusing the file.
    t.err(1, "invalid_weights", "quantize --model @segment.folo --data @data");

    // An unreadable image is reported and the others go on.
    std::fs::write(t.join("data/images/train/broken.png"), "no image").unwrap();
    let lines = t.lines(&format!("{predict} --classes square"));
    assert_eq!(events_of(&lines, "error").len(), 1);
    assert_match(lines.last().unwrap(), json!({ "images": 2, "failed": 1 }));
    t.err(1, "image_decode_failed", "predict --model @segment.folo @data/images/train/broken.png");

    // Weights that contradict their metadata are refused for training as for validation.
    for (key, value) in [("spec", json!(9)), ("arch", json!("folo-x")), ("classes", json!(["circle"]))] {
        segment_file_with(&t.join("wrong.folo"), &[(key, value)]);
        for command in
            [val.replace("@segment", "@wrong"), train("--epochs 1 --imgsz 64 --weights @wrong.folo")]
        {
            let (code, lines, _) = t.run(&command);
            assert!(code != 0 && lines.last().unwrap()["error"].is_object(), "{key}: {command}: {lines:?}");
        }
    }
    assert!(!t.join("runs").exists());
    // `describe` keeps to the facts when a setting has the name of one of its keys.
    let names = [("path", json!("x")), ("task", json!("x")), ("dtype", json!("x")), ("fused", json!(true))];
    segment_file_with(&t.join("odd.folo"), &names);
    let odd = t.ok("describe @odd.folo");
    assert_match(
        &odd,
        json!({ "task": "segment", "dtype": "F32", "fused": false, "num_protos": NUM_PROTOS }),
    );
    assert!(vs(&odd["path"]).ends_with("odd.folo"));

    // Detectors say what they are.
    assert_match(&t.ok("describe @detector.folo"), json!({ "task": "detect", "arch": "folo-n" }));
    assert_eq!(vstrs(&t.ok("describe @segment.folo")["classes"]), SHAPES);
}
