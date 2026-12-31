//! `folo train --task classify` and `--task obb` on small generated datasets, then `val`, `predict`, `export` and
//! `describe` of the files they write, which find the task in the file.

mod common;

use std::f64::consts::FRAC_PI_2;
use std::path::Path;

use common::{
    Cli, assert_contains_all, assert_files, assert_match, assert_no_temp_files, assert_omits, events_of,
    folo_cmd, read_json, run_cmd, save_tiny_model, save_tiny_v2_model, varr, vf, vs, vstrs, vu,
};
use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::dataset::classify::{SyntheticClassifyConfig, write_synthetic_image_folder};
use folo_data::dataset::obb::{SyntheticObbConfig, parse_obb_labels, write_synthetic_obb};
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::obb::FoloObbModel;
use serde_json::{Value, json};

const TINY: &str = "--imgsz 64 --batch 4 --seed 3 --project @runs";
const SHAPES: [&str; 3] = ["circle", "ring", "square"];
const TURNED: [&str; 2] = ["bar", "arrow"];

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

/// An image folder with `train_per_class` and `val_per_class` images of each class.
fn folders(dir: &Path, classes: &[&str], train_per_class: usize, val_per_class: usize) {
    let classes = names(classes);
    let cfg = SyntheticClassifyConfig {
        train_per_class,
        val_per_class,
        classes,
        imgsz: 64,
        seed: 5,
        ..Default::default()
    };
    write_synthetic_image_folder(&cfg, dir, ImageFormat::Png).unwrap();
}

fn turned(dir: &Path, images: usize, val_fraction: f32) {
    let classes = names(&TURNED);
    let cfg = SyntheticObbConfig { images, classes, imgsz: 64, seed: 5, val_fraction, ..Default::default() };
    write_synthetic_obb(&cfg, dir, ImageFormat::Png).unwrap();
}

/// A classifier with a small head.
fn classify_file(path: &Path, classes: &[&str]) {
    let config = ModelConfig::new("n", classes.len()).unwrap();
    let head = ClassifyHeadConfig { embed: 32, dropout: 0.25 };
    let mut model = FoloClassifier::with_rng(&config, head, &mut Rng::seed(1)).unwrap();
    model.set_classes(names(classes)).unwrap();
    model.set_imgsz(64);
    model.eval();
    model.save(path).unwrap();
}

fn obb_file(path: &Path, classes: &[&str], head: &str) {
    let config = ModelConfig { head: head.into(), ..ModelConfig::new("n", classes.len()).unwrap() };
    let mut model = FoloObbModel::with_rng(&config, &mut Rng::seed(1)).unwrap();
    model.set_classes(names(classes)).unwrap();
    model.set_imgsz(64);
    model.eval();
    model.save(path).unwrap();
}

/// What `run` returns for each of `items`. The runs do not need each other and go side by side.
fn side_by_side<const N: usize, T: Send>(items: [&str; N], run: impl Fn(&str) -> T + Sync) -> [T; N] {
    let run = &run;
    std::thread::scope(|s| {
        let threads = items.map(|item| s.spawn(move || run(item)));
        threads.map(|thread| thread.join().unwrap())
    })
}

fn warnings(lines: &[Value]) -> Vec<String> {
    let logs = events_of(lines, "log");
    logs.iter().filter(|l| l["level"] == "warn").map(|l| vs(&l["message"]).into()).collect()
}

/// How many tensors of how many came from another file.
fn transferred(lines: &[Value]) -> (usize, usize) {
    let logs = events_of(lines, "log");
    let line = logs.iter().map(|l| vs(&l["message"])).find(|m| m.contains("tensors come from")).unwrap();
    let mut numbers = line.split_whitespace().filter_map(|w| w.parse().ok());
    (numbers.next().unwrap(), numbers.next().unwrap())
}

/// The losses of the first epoch.
fn losses(lines: &[Value]) -> Value {
    events_of(lines, "epoch")[0]["train_loss"].clone()
}

/// [`TINY`], without its seed if `flags` set one.
fn tiny(flags: &str) -> String {
    if flags.contains("seed=") { TINY.replace("--seed 3 ", "") } else { TINY.to_string() }
}

/// Trains for two epochs on `@data` and checks what a run of any task leaves. Returns the last record.
fn trained(t: &Cli, task: &str, terms: &[&str], fitness: &str) -> Value {
    let lines = t.lines(&format!("train --task {task} --data @data --epochs 2 {TINY}"));
    let run = t.join(format!("runs/data-n-{task}"));
    let status: Vec<_> = events_of(&lines, "status").iter().map(|s| vs(&s["status"])).collect();
    assert_eq!(status, ["running", "completed"]);
    assert!(warnings(&lines)[0].contains("only 2 optimizer steps"), "{:?}", warnings(&lines));
    let epochs = events_of(&lines, "epoch");
    assert_eq!(epochs.iter().map(|e| vu(&e["epoch"])).collect::<Vec<_>>(), [1, 2]);
    for e in &epochs {
        let loss = &e["train_loss"];
        let parts: f64 = terms.iter().map(|k| vf(&loss[k])).sum();
        assert!(parts > 0.0 && (parts - vf(&loss["total"])).abs() < 1e-3 * parts, "{loss}");
        assert_eq!(loss.as_object().unwrap().len(), terms.len() + 1);
        assert!((0.0..=1.0).contains(&vf(&e["val"][fitness])), "{e}");
    }
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({ "event": "done", "task": task, "status": "completed", "epochs_completed": 2 }),
    );
    let best = &done["best"];
    assert_eq!((vs(&best["metric"]), &best[fitness]), (fitness, &done["best_metrics"][fitness]));
    assert_eq!(done["best_metrics"], epochs[vu(&best["epoch"]) as usize - 1]["val"]);
    assert_files(&run, &["config.json", "metrics.jsonl", "weights/best.folo", "weights/last.folo"]);
    assert_no_temp_files(&run.join("weights"));
    let config: Value = read_json(&run.join("config.json"));
    let want = json!({ "epochs": 2, "imgsz": 64, "batch": 4, "seed": 3, "optimizer": "musgd", "ema": true });
    assert_match(&config, json!({ "task": task, "arch": format!("folo-n-{task}"), "train": want }));
    done.clone()
}

/// Exports `@runs/data-n-<task>/weights/best.folo` in every format. `outputs` are those of the raw and of the decoded
/// ONNX graph.
fn exported(t: &Cli, task: &str, outputs: [&[&str]; 2]) {
    let best = format!("@runs/data-n-{task}/weights/best.folo");
    let arch = format!("folo-n-{task}");
    let files = ["@fused.folo --format folo", "@half.folo", "@weights.folo --format weights"];
    let [fused, half, weights] =
        side_by_side(files, |output| t.ok(&format!("export --model {best} --output {output}")));
    assert_match(&fused, json!({ "task": task, "fused": true, "dtype": "f32", "arch": arch }));
    assert_match(&half, json!({ "format": "folo-f16", "dtype": "f16", "fused": true }));
    assert_match(&weights, json!({ "fused": false, "dtype": "f32" }));
    assert_match(&t.ok("describe @half.folo"), json!({ "task": task, "dtype": "F16", "fused": true }));
    let graphs = side_by_side(["--dynamic-batch", "--decode"], |flag| {
        t.ok(&format!("export --model @half.folo --format onnx --output @model{flag}.onnx {flag}"))
    });
    for ((onnx, batch), outputs) in graphs.iter().zip([json!("dynamic"), json!(1)]).zip(outputs) {
        assert_match(onnx, json!({ "task": task, "format": "onnx", "imgsz": 64, "batch": batch }));
        assert_eq!(varr(&onnx["outputs"]).iter().map(|o| vs(&o["name"])).collect::<Vec<_>>(), outputs);
    }
}

#[test]
fn a_classifier_from_training_to_export() {
    let t = Cli::new("task-classify").cpu();
    folders(&t.join("data"), &SHAPES, 2, 1);
    let done = trained(&t, "classify", &["cls"], "top1_acc");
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
    let val = t.ok(&format!("val --model {best} --data @data --batch 2"));
    assert_match(&val, json!({ "task": "classify", "split": "val", "imgsz": 64, "images": 3 }));
    assert_omits(&val, &["boxes"]);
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
    let train_split = t.ok(&format!("val --model {best} --data @data --split train"));
    assert_eq!((vs(&train_split["split"]), vu(&train_split["images"])), ("train", 6));

    let shown = t.lines(&format!("predict --model {best} @data/val --batch 2 --save @shown"));
    let images = events_of(&shown, "prediction");
    assert_eq!(images.len(), 3);
    for image in &images {
        assert_match(image, json!({ "task": "classify", "image": { "width": 64, "height": 64 } }));
        assert_omits(image, &["boxes", "labels"]);
        let top = varr(&image["top"]);
        common::assert_scores_desc(top);
        assert!((top.iter().map(|c| vf(&c["score"])).sum::<f64>() - 1.0).abs() < 1e-4, "{image}");
        assert!(top.iter().all(|c| c["name"] == SHAPES[vu(&c["class"]) as usize]) && top.len() == 3);
        assert_annotated(image);
    }
    let end = shown.last().unwrap();
    assert_match(end, json!({ "event": "done", "task": "classify", "images": 3, "failed": 0 }));
    assert_omits(end, &["top", "boxes"]);

    exported(&t, "classify", [&["logits"], &["probs"]]);
    let again = t.lines("predict --model @fused.folo @data/val --max-det 1");
    for (a, b) in images.iter().zip(events_of(&again, "prediction")) {
        let (a, b) = (&a["top"][0], varr(&b["top"]));
        assert!(b.len() == 1 && a["class"] == b[0]["class"], "{a} {b:?}");
        assert!((vf(&a["score"]) - vf(&b[0]["score"])).abs() < 1e-4, "{a} {b:?}");
    }
    let (code, text) = human(&t, &format!("val --model {best} --data @data"));
    assert!(code == 0 && text.contains("(3 images) at 64px") && text.contains("top-5"), "{text}");
    let (code, text) = human(&t, &format!("predict --model {best} @data/val/ring"));
    assert!(code == 0 && text.contains("circle 0.") && !text.contains("box"), "{text}");
}

/// The exit code and the text for people of a command.
fn human(t: &Cli, spec: &str) -> (i32, String) {
    let (code, stdout, stderr) = run_cmd(folo_cmd().args(t.args(&format!("{spec} --device cpu"))));
    (code, stdout + &stderr)
}

fn assert_annotated(image: &Value) {
    let [source, copy] =
        ["file", "saved"].map(|key| folo_data::read_image(Path::new(vs(&image[key]))).unwrap());
    assert_eq!((source.width, source.height), (copy.width, copy.height));
    assert_ne!(source.data, copy.data, "the copy is annotated");
}

#[test]
fn an_obb_model_from_training_to_export() {
    let t = Cli::new("task-obb").cpu();
    turned(&t.join("data"), 6, 0.34);
    let done = trained(&t, "obb", &["box", "cls", "dfl", "angle"], "map50_95");
    let best = "@runs/data-n-obb/weights/best.folo";
    assert_match(
        &t.ok(&format!("describe {best}")),
        json!({ "task": "obb", "arch": "folo-n-obb", "imgsz": 64, "classes": TURNED, "head": "o2m", "fused": false,
                "dtype": "F32", "metrics": done["best_metrics"] }),
    );

    let val = t.ok(&format!("val --model {best} --data @data --batch 4"));
    assert_match(&val, json!({ "task": "obb", "split": "val", "imgsz": 64, "images": 2, "device": "cpu" }));
    assert!(vu(&val["boxes"]) >= 2, "{val}");
    for key in ["map50", "map75", "map50_95", "recall50"] {
        assert!((vf(&val[key]) - vf(&done["best_metrics"][key])).abs() < 1e-3, "{key}: {val}");
    }
    let per_class = varr(&val["per_class"]);
    assert!(!per_class.is_empty() && per_class.iter().all(|c| TURNED.contains(&vs(&c["name"]))), "{val}");
    assert_eq!(per_class.iter().map(|c| vu(&c["truths"])).sum::<u64>(), vu(&val["boxes"]));

    // After two epochs only a low threshold finds something.
    let low = "--conf 0.0001 --max-det 3 --batch 2";
    let save = "--save @shown --save-txt --save-conf";
    let shown = t.lines(&format!("predict --model {best} @data/images/val {low} {save}"));
    let images = events_of(&shown, "prediction");
    assert_eq!(images.len(), 2);
    let mut found = 0;
    for image in &images {
        assert_match(image, json!({ "task": "obb", "image": { "width": 64, "height": 64 }, "dtype": "f32" }));
        let boxes = varr(&image["boxes"]);
        assert!((1..=3).contains(&boxes.len()), "{image}");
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
    // Without scores, the labels are a dataset's.
    let lines = t.lines(&format!("predict --model {best} @data/images/val {low} --save @plain --save-txt"));
    for image in events_of(&lines, "prediction") {
        let text = std::fs::read_to_string(vs(&image["labels"])).unwrap();
        let (labels, _) = parse_obb_labels(&text, Some(TURNED.len())).unwrap();
        assert!(!labels.is_empty() && labels.len() <= varr(&image["boxes"]).len(), "{text}");
    }

    let bars =
        t.lines(&format!("predict --model {best} @data/images/val {low} --classes bar --agnostic-nms"));
    for image in events_of(&bars, "prediction") {
        assert!(
            !varr(&image["boxes"]).is_empty() && varr(&image["boxes"]).iter().all(|b| b["name"] == "bar")
        );
        assert_omits(image, &["labels"]);
    }

    exported(&t, "obb", [&["box_raw", "cls_raw", "angle_raw"], &["detections"]]);
    let again = t.lines(&format!("predict --model @fused.folo @data/images/val {low}"));
    for (a, b) in images.iter().zip(events_of(&again, "prediction")) {
        assert_eq!(a["boxes"], b["boxes"], "fusing before or after the export is the same");
    }
    let (code, text) = human(&t, &format!("val --model {best} --data @data"));
    assert!(code == 0 && text.contains("(2 images, ") && text.contains("mAP50"), "{text}");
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
fn a_classifier_starts_from_any_model_with_a_backbone() {
    let t = Cli::new("task-classify-from").cpu();
    folders(&t.join("shapes"), &SHAPES, 1, 0);
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);
    save_tiny_v2_model(&t.join("v2.folo"), &["cat", "dog"], 64, 1);
    classify_file(&t.join("classify.folo"), &SHAPES);
    obb_file(&t.join("obb.folo"), &TURNED, "o2o");

    let runs = [
        "--weights @detector.folo --name detector",
        "--weights @obb.folo --name obb",
        "--weights @v2.folo --name v2",
        "--model @classify.folo --name same --set dropout=0.5",
        "--weights @detector.folo --name seeded --set seed=3",
    ];
    let [detector, obb, v2, same, seeded] = side_by_side(runs, |weights| {
        let lines =
            t.lines(&format!("train --task classify --data @shapes --epochs 1 {} {weights}", tiny(weights)));
        // Only a run from scratch is too short to learn from.
        let warned = warnings(&lines);
        assert!(warned.len() == 1 && warned[0].contains("validating on the training split"), "{warned:?}");
        let (loaded, total) = transferred(&lines);
        (loaded, total, losses(&lines))
    });
    assert_eq!(seeded, detector, "--set seed is --seed, also for the fresh weights");
    assert!(detector.0 > 0 && detector.0 < detector.1, "{detector:?}: the head stays fresh");
    assert_eq!((obb.0, obb.1), (detector.0, detector.1), "any backbone will do");
    assert!(v2.0 > 0 && v2.0 < v2.1, "{v2:?}");
    assert_eq!(t.ok("describe @runs/v2/weights/last.folo")["arch"], "folo2-n-classify");
    // A classifier also gives the settings of its head, and --set changes its dropout.
    assert_eq!(same.0, same.1);
    let same = t.ok("describe @runs/same/weights/last.folo");
    assert_match(&same, json!({ "embed": 32, "dropout": 0.5, "classes": SHAPES }));
    t.err(3, "model_not_found", &format!("train --task classify --data @shapes {TINY} --weights @none.folo"));
}

#[test]
fn an_obb_model_starts_from_a_detector_or_an_obb_model() {
    let t = Cli::new("task-obb-from").cpu();
    turned(&t.join("turned"), 2, 0.0);
    save_tiny_model(&t.join("detector.folo"), &["cat", "dog"], Some(64), 1);
    classify_file(&t.join("classify.folo"), &SHAPES);
    obb_file(&t.join("obb.folo"), &TURNED, "o2o");

    let runs = [
        "--weights @detector.folo --name turned",
        "--weights @obb.folo --name o2o",
        "--weights @obb.folo --name o2m --head o2m",
        "--weights @detector.folo --name seeded --set seed=3",
    ];
    let [detector, o2o, o2m, seeded] = side_by_side(runs, |weights| {
        let lines =
            t.lines(&format!("train --task obb --data @turned --epochs 1 {} {weights}", tiny(weights)));
        let (loaded, total) = transferred(&lines);
        (loaded, total, losses(&lines))
    });
    assert_eq!(seeded, detector, "--set seed is --seed, also for the fresh weights");
    assert!(detector.0 > 0 && detector.0 < detector.1, "{detector:?}: the angles stay fresh");
    // The head is that of the weights unless a flag names one.
    assert_eq!(o2o.0, o2o.1);
    assert!(o2m.0 > 0 && o2m.0 <= o2m.1, "{o2m:?}");
    for head in ["o2o", "o2m"] {
        assert_eq!(t.ok(&format!("describe @runs/{head}/weights/last.folo"))["head"], head);
    }

    let e = t.usage(&format!("train --task obb --data @turned {TINY} --weights @classify.folo --name no"));
    assert_contains_all(&e.to_string(), &["is a classify model", "--task obb", "a detector or an obb model"]);
    assert!(!t.join("runs/no").exists(), "a refused run leaves no folder");
}

#[test]
fn flags_and_files_that_do_not_fit_are_refused() {
    let t = Cli::new("task-misfit").cpu();
    folders(&t.join("shapes"), &SHAPES, 1, 1);
    turned(&t.join("turned"), 2, 0.0);
    classify_file(&t.join("classify.folo"), &SHAPES);
    obb_file(&t.join("obb.folo"), &TURNED, "o2m");

    let train = |task: &str, flags: &str| {
        let data = if task == "obb" { "@turned" } else { "@shapes" };
        format!("train --task {task} --data {data} --project @runs {flags}")
    };
    for (task, flags, needle) in [
        ("classify", "--mosaic 0.5", "not use --mosaic for classify"),
        ("classify", "--head o2o", "not use --head for classify"),
        ("classify", "--format yolo", "not use --format for classify"),
        ("classify", "--batch auto", "--batch auto"),
        ("classify", "--hsv 0.1,0.2", "--hsv takes three gains"),
        ("obb", "--resume @obb.folo", "not use --resume for obb"),
        ("obb", "--format coco", "YOLO"),
        ("obb", "--device gpu:0,1", "one device"),
    ] {
        let e = t.usage(&train(task, flags));
        assert!(vs(&e["message"]).contains(needle), "{task} {flags}: {e}");
    }
    t.bad_msgs(&[
        ("epochs", &train("classify", "--epochs 0")),
        ("mosaic", &train("classify", "--set mosaic=0.5")),
        ("smoothing", &train("classify", "--imgsz 64 --set label_smoothing=2")),
        ("dropout", &train("classify", "--set dropout=1.5")),
        ("min_area", &train("classify", "--set augment.min_area=0")),
        ("32", &train("classify", "--imgsz 65")),
        ("mixup", &train("obb", "--imgsz 64 --set augment.mixup=0.5")),
        ("name one key", &train("obb", "--set augment={}")),
        ("folo-q", &train("obb", "--model folo-q")),
    ]);
    // Each dataset is for one of the tasks.
    t.err(3, "dataset_not_found", &format!("train --task classify --data @none {TINY}"));
    t.err(1, "invalid_dataset", &format!("train --task classify --data @turned {TINY}"));
    let e = t.err(1, "invalid_dataset", "val --model @obb.folo --data @turned --split test");
    assert!(vs(&e["message"]).contains("no test images"), "{e}");
    assert!(!t.join("runs").exists(), "a refused run leaves no folder");

    // A dataset may have some of the model's classes, which are found by name, and no others.
    folders(&t.join("some"), &["ring", "square"], 1, 1);
    folders(&t.join("other"), &["ring", "star"], 1, 1);
    let some = t.ok("val --model @classify.folo --data @some");
    let tested: Vec<_> = varr(&some["per_class"]).iter().map(|c| (vu(&c["class"]), vs(&c["name"]))).collect();
    assert_eq!((vu(&some["images"]), tested), (2, vec![(1, "ring"), (2, "square")]));
    let e = t.err(1, "invalid_dataset", "val --model @classify.folo --data @other");
    assert_contains_all(&e.to_string(), &["star", "folo describe"]);
    let val = "val --model @classify.folo --data @shapes";
    for flags in ["--tta-hflip", "--coco", "--conf 0.1", "--precision int8"] {
        t.usage(&format!("{val} {flags}"));
    }

    let image = "@shapes/val/ring";
    for flags in
        ["--conf 0.1", "--classes ring", "--agnostic-nms", "--save @x --save-txt", "--track", "--tile 32"]
    {
        t.usage(&format!("predict --model @classify.folo {image} {flags}"));
    }
    let predict = format!("predict --model @obb.folo {image}");
    for flags in ["--track", "--tile 32", "--save @x --save-crop", "--save-txt", "--classes ring"] {
        t.usage(&format!("{predict} {flags}"));
    }
    assert!(!t.join("x").exists());
    t.usage("export --model @obb.folo --format onnx --head o2m --output @no.onnx");
    t.usage("export --model @classify.folo --format onnx --project-neck --output @no.onnx");
    // Detector-only commands keep refusing the files.
    t.err(1, "invalid_weights", "quantize --model @obb.folo --data @turned");
    let e = t.usage(&train("obb", "").replace("--task obb", "--model @classify.folo"));
    assert_contains_all(&e.to_string(), &["is a classify model", "--task classify"]);

    // An unreadable image is reported and the others go on.
    std::fs::write(t.join("shapes/val/ring/broken.png"), "no image").unwrap();
    let lines = t.lines(&format!("predict --model @classify.folo {image}"));
    assert_eq!(events_of(&lines, "error").len(), 1);
    assert_match(lines.last().unwrap(), json!({ "images": 1, "failed": 1 }));
    assert_eq!(vstrs(&t.ok("describe @classify.folo")["classes"]), SHAPES);
}
