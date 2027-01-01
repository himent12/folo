//! `folo train --task classify` and `--task obb` on small generated datasets, then `describe`, `val`, `predict` and
//! `export` of the files they write, which find the task in the file. Every command here starts the program, so what does
//! not need that is in `src/task/tests.rs`.

mod common;

use std::f64::consts::FRAC_PI_2;
use std::path::Path;

use common::{
    Cli, assert_files, assert_match, assert_no_temp_files, assert_omits, events_of, read_json,
    save_tiny_model, varr, vf, vs, vu,
};
use folo_data::ImageFormat;
use folo_data::dataset::classify::{SyntheticClassifyConfig, write_synthetic_image_folder};
use folo_data::dataset::obb::{SyntheticObbConfig, write_synthetic_obb};
use serde_json::{Value, json};

const SHAPES: [&str; 3] = ["circle", "ring", "square"];
const TURNED: [&str; 2] = ["bar", "arrow"];

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

/// Trains for an epoch on `@data` and checks what a run of any task leaves. The loss has `terms`, `fitness` picks the
/// best weights, and `logs` are parts of the log lines, in order. Returns the last record.
///
/// SGD and the smallest size keep it short: MuSGD, the default, works on whole weight matrices.
fn trained(t: &Cli, task: &str, flags: &str, terms: &[&str], fitness: &str, logs: &[&str]) -> Value {
    let lines = t.lines(&format!(
        "train --task {task} --data @data --epochs 1 --imgsz 64 --batch 4 --seed 3 --optimizer sgd --project @runs {flags}"
    ));
    let run = t.join(format!("runs/data-n-{task}"));
    let status: Vec<_> = events_of(&lines, "status").iter().map(|s| vs(&s["status"])).collect();
    assert_eq!(status, ["running", "completed"]);
    let said: Vec<_> = events_of(&lines, "log").iter().map(|l| vs(&l["message"]).to_string()).collect();
    assert!(said.len() == logs.len() && said.iter().zip(logs).all(|(a, b)| a.contains(b)), "{said:?}");
    let epochs = events_of(&lines, "epoch");
    assert_eq!(epochs.iter().map(|e| vu(&e["epoch"])).collect::<Vec<_>>(), [1]);
    let loss = &epochs[0]["train_loss"];
    let parts: f64 = terms.iter().map(|k| vf(&loss[k])).sum();
    assert!(parts > 0.0 && (parts - vf(&loss["total"])).abs() < 1e-3 * parts, "{loss}");
    assert_eq!(loss.as_object().unwrap().len(), terms.len() + 1);
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": task, "status": "completed", "epochs_completed": 1 }),
    );
    let best = &done["best"];
    assert!((0.0..=1.0).contains(&vf(&best[fitness])), "{best}");
    assert_eq!((vs(&best["metric"]), &best[fitness]), (fitness, &done["best_metrics"][fitness]));
    assert_eq!(done["best_metrics"], epochs[0]["val"]);
    assert_files(&run, &["config.json", "metrics.jsonl", "weights/best.folo", "weights/last.folo"]);
    assert_no_temp_files(&run.join("weights"));
    let config: Value = read_json(&run.join("config.json"));
    let want = json!({ "epochs": 1, "imgsz": 64, "batch": 4, "seed": 3, "optimizer": "sgd", "ema": true });
    assert_match(&config, json!({ "task": task, "arch": format!("folo-n-{task}"), "train": want }));
    done.clone()
}

/// The records of a command, and what it says to people.
fn both(t: &Cli, spec: &str) -> (Vec<Value>, String) {
    let (code, lines, text) = t.run(spec);
    assert_eq!(code, 0, "{spec}: {text}");
    (lines, text)
}

#[test]
fn a_classifier_from_training_to_export() {
    let t = Cli::new("task-classify").cpu();
    // Without images to validate on.
    let data = SyntheticClassifyConfig {
        train_per_class: 1,
        val_per_class: 0,
        classes: names(&SHAPES),
        imgsz: 32,
        seed: 5,
        ..Default::default()
    };
    write_synthetic_image_folder(&data, &t.join("data"), ImageFormat::Png).unwrap();
    let logs = ["folo-n-classify on cpu", "validating on the training split", "only 1 optimizer steps"];
    let done = trained(&t, "classify", "", &["cls"], "top1_acc", &logs);
    let best = "@runs/data-n-classify/weights/best.folo";
    assert_omits(&done["best"], &["map50_95"]);
    let described = t.ok(&format!("describe {best}"));
    assert_match(
        &described,
        json!({ "task": "classify", "arch": "folo-n-classify", "imgsz": 64, "classes": SHAPES, "fused": false,
                "dtype": "F32", "embed": 1280, "dropout": 0.0, "metrics": done["best_metrics"] }),
    );
    assert_omits(&described, &["head"]);

    // The file gives the accuracy that training measured.
    let (val, text) = both(&t, &format!("val --model {best} --data @data --split train --batch 2"));
    let val = val.last().unwrap();
    assert!(text.contains("(3 images) at 64px") && text.contains("top-5"), "{text}");
    assert_match(val, json!({ "task": "classify", "split": "train", "imgsz": 64, "images": 3 }));
    assert_omits(val, &["boxes"]);
    for key in ["top1_acc", "top5_acc", "mean_class_acc"] {
        assert_eq!(val[key], done["best_metrics"][key], "{key}");
    }
    assert_eq!(val["top5_acc"], 1.0, "there are only three classes");
    let per_class = varr(&val["per_class"]);
    assert_eq!(per_class.iter().map(|c| vs(&c["name"])).collect::<Vec<_>>(), SHAPES);
    let wrong: u64 = varr(&val["confusions"]).iter().map(|c| vu(&c["images"])).sum();
    assert!((vf(&val["top1_acc"]) * 3.0 + wrong as f64 - 3.0).abs() < 1e-6, "{val}");
    for c in varr(&val["confusions"]) {
        assert!(SHAPES.contains(&vs(&c["name"])) && c["name"] != c["predicted_name"], "{c}");
    }

    // An unreadable image is reported and the others go on. A JPEG without its end marker is marked.
    std::fs::write(t.join("data/train/ring/broken.png"), "no image").unwrap();
    let cut = folo_data::encode(&folo_data::Image::new(32, 32, [9, 99, 199]), ImageFormat::Jpeg(90)).unwrap();
    std::fs::write(t.join("data/train/ring/cut.jpg"), &cut[..cut.len() - 2]).unwrap();
    let (shown, text) = both(&t, &format!("predict --model {best} @data/train --batch 2 --save @shown"));
    assert!(text.contains("circle 0.") && !text.contains("box"), "{text}");
    assert!(
        text.contains("cut.jpg ends too early") && text.contains("4 images, 1 unreadable, 1 cut off; mean")
    );
    assert_eq!(events_of(&shown, "error").len(), 1);
    let images = events_of(&shown, "prediction");
    assert_eq!(images.len(), 4);
    for image in &images {
        assert_eq!(image.get("truncated").is_some(), vs(&image["file"]).ends_with("cut.jpg"), "{image}");
        assert_match(image, json!({ "task": "classify", "image": { "width": 32, "height": 32 } }));
        assert_omits(image, &["boxes", "labels"]);
        let top = varr(&image["top"]);
        common::assert_scores_desc(top);
        assert!((top.iter().map(|c| vf(&c["score"])).sum::<f64>() - 1.0).abs() < 1e-4, "{image}");
        assert!(top.iter().all(|c| c["name"] == SHAPES[vu(&c["class"]) as usize]) && top.len() == 3);
        assert_annotated(image);
    }
    let end = shown.last().unwrap();
    assert_match(
        end,
        json!({ "event": "done", "task": "classify", "images": 4, "failed": 1, "truncated": 1 }),
    );
    assert_omits(end, &["top", "boxes"]);
    exported(&t, "classify", "probs");
}

/// Exports the best weights of the run as ONNX, whose decoded output is `output`.
fn exported(t: &Cli, task: &str, output: &str) {
    let best = format!("@runs/data-n-{task}/weights/best.folo");
    let onnx = t.ok(&format!("export --model {best} --format onnx --decode --output @model.onnx"));
    assert_match(&onnx, json!({ "task": task, "format": "onnx", "imgsz": 64, "batch": 1 }));
    assert_eq!(varr(&onnx["outputs"]).iter().map(|o| vs(&o["name"])).collect::<Vec<_>>(), [output]);
    assert_files(t, &["model.onnx"]);
    let wide = format!("export --model {best} --format onnx --decode --output @wide.onnx --frame 1280x480");
    if task == "classify" {
        t.err_msg(2, "usage", "--frame does not apply: a classify model", &wide);
        assert!(!t.join("wide.onnx").exists());
    } else {
        let wide = t.ok(&wide);
        assert_match(&wide, json!({ "task": task, "imgsz": 64, "height": 32, "width": 64 }));
        assert_eq!(wide["inputs"][0]["shape"], json!([1, 3, 32, 64]));
        assert_eq!(wide["outputs"][0]["shape"][1], 42);
    }
}

fn assert_annotated(image: &Value) {
    let [source, copy] =
        ["file", "saved"].map(|key| folo_data::read_image(Path::new(vs(&image[key]))).unwrap());
    assert_eq!((source.width, source.height), (copy.width, copy.height));
    assert_ne!(source.data, copy.data, "the copy is annotated");
}

/// Checks that the corners of a box are those of its centre, size and angle.
fn assert_turned(object: &Value) {
    assert_eq!(object["name"], TURNED[vu(&object["class"]) as usize]);
    let [cx, cy, w, h, angle] = ["cx", "cy", "w", "h", "angle"].map(|key| vf(&object[key]));
    assert!(w > 0.0 && h > 0.0 && angle.abs() <= FRAC_PI_2 + 1e-4, "{object}");
    let corners: Vec<[f64; 2]> = varr(&object["corners"]).iter().map(|c| [vf(&c[0]), vf(&c[1])]).collect();
    assert_eq!(corners.len(), 4, "{object}");
    let mean = |k: usize| corners.iter().map(|c| c[k]).sum::<f64>() / 4.0;
    assert!((mean(0) - cx).abs() < 1e-2 && (mean(1) - cy).abs() < 1e-2, "{object}");
    let side = |a: usize, b: usize| (corners[b][0] - corners[a][0]).hypot(corners[b][1] - corners[a][1]);
    assert!((side(0, 1) - h).abs() < 1e-2 && (side(1, 2) - w).abs() < 1e-2, "{object}");
    // The `w` side has the angle, up to half a turn.
    let across =
        (corners[2][0] - corners[1][0]) * angle.sin() - (corners[2][1] - corners[1][1]) * angle.cos();
    assert!(across.abs() < 1e-2, "{object}");
}

#[test]
fn an_obb_model_from_training_to_export() {
    let t = Cli::new("task-obb").cpu();
    let data = SyntheticObbConfig {
        images: 3,
        classes: names(&TURNED),
        imgsz: 32,
        seed: 5,
        val_fraction: 0.34,
        ..Default::default()
    };
    write_synthetic_obb(&data, &t.join("data"), ImageFormat::Png).unwrap();
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);
    let logs = ["tensors come from", "2 training and 1 validation images"];
    let terms = ["box", "cls", "dfl", "angle"];
    let done = trained(&t, "obb", "--weights @detector.folo", &terms, "map50_95", &logs);
    let best = "@runs/data-n-obb/weights/best.folo";
    assert_match(
        &t.ok(&format!("describe {best}")),
        json!({ "task": "obb", "arch": "folo-n-obb", "imgsz": 64, "classes": TURNED, "head": "o2m", "fused": false,
                "dtype": "F32", "metrics": done["best_metrics"] }),
    );

    let (val, text) = both(&t, &format!("val --model {best} --data @data --batch 4"));
    let val = val.last().unwrap();
    assert!(text.contains("(1 images, ") && text.contains("mAP50"), "{text}");
    assert_match(val, json!({ "task": "obb", "split": "val", "imgsz": 64, "images": 1, "device": "cpu" }));
    assert!(vu(&val["boxes"]) >= 1, "{val}");
    for key in ["map50", "map75", "map50_95", "recall50"] {
        assert!((vf(&val[key]) - vf(&done["best_metrics"][key])).abs() < 1e-3, "{key}: {val}");
    }
    let per_class = varr(&val["per_class"]);
    assert!(!per_class.is_empty() && per_class.iter().all(|c| TURNED.contains(&vs(&c["name"]))), "{val}");
    assert_eq!(per_class.iter().map(|c| vu(&c["truths"])).sum::<u64>(), vu(&val["boxes"]));

    // Boxes of one class alone. After an epoch only a low threshold finds something.
    let flags = "--conf 0.0001 --max-det 3 --classes bar --multi-label --agnostic-nms --batch 2";
    let shown = t.lines(&format!(
        "predict --model {best} @data/images/train {flags} --save @shown --save-txt --save-conf"
    ));
    let images = events_of(&shown, "prediction");
    assert_eq!(images.len(), 2);
    let mut found = 0;
    for image in &images {
        assert_match(image, json!({ "task": "obb", "image": { "width": 32, "height": 32 }, "dtype": "f32" }));
        let boxes = varr(&image["boxes"]);
        assert!((1..=3).contains(&boxes.len()) && boxes.iter().all(|b| b["name"] == "bar"), "{image}");
        found += boxes.len();
        common::assert_scores_desc(boxes);
        boxes.iter().for_each(assert_turned);
        assert_annotated(image);
        // The label file has the same boxes for the program that reads it.
        let text = std::fs::read_to_string(vs(&image["labels"])).unwrap();
        let scores: Vec<f64> = text.lines().map(|l| l.rsplit(' ').next().unwrap().parse().unwrap()).collect();
        assert!(text.lines().all(|l| l.split(' ').count() == 10) && scores.len() <= boxes.len(), "{text}");
        assert!(scores.iter().all(|s| boxes.iter().any(|b| (vf(&b["score"]) - s).abs() < 1e-5)), "{text}");
    }
    let end = shown.last().unwrap();
    assert_match(end, json!({ "event": "done", "task": "obb", "images": 2, "failed": 0, "boxes": found }));
    assert!(Path::new(vs(&end["labels_saved_to"])).is_dir(), "{end}");
    exported(&t, "obb", "detections");
}
