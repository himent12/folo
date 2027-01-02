//! The real store end to end: embedded train/val/predict/export/resume, published weights,
//! SAHI/TTA & Pascal VOC split-leakage, Sprint 12 curation/audit, FOLO v2-Iso, and `dataset_export`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::common::write_synth_yolo;
use super::harness::{
    ALL_TOOLS, Client, assert_match, s, save_tiny_model, spawn_cpu, spawn_old, spawn_weights_old, tmp_dir,
    varr, vmap_str, vs, vstr, vu,
};

fn wait_run(c: &mut Client, run_id: &str, secs: u64, done: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        let st = c.ok("run_status", json!({"run_id": run_id, "log_lines": 5}));
        if done(&st) {
            return st;
        }
        assert!(Instant::now() < deadline, "run {run_id} did not get there: {st}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn wait_finished(c: &mut Client, run_id: &str) -> Value {
    wait_run(c, run_id, 120, |s| !matches!(s["status"].as_str(), Some("queued" | "running")))
}

#[test]
fn real_store_end_to_end() {
    let dir = tmp_dir("real");
    let mut c = spawn_cpu(&dir);
    c.check_tools(&ALL_TOOLS);
    assert_eq!(
        (c.chk0("folo_info")["mode"].as_str(), c.ok0("list_runs")["total"].as_u64()),
        (Some("embedded"), Some(0))
    );
    c.tool_error("val", json!({"model_id": "m_1", "dataset_id": "ds_1"}), "model_not_found");

    let ds = c.synth_ds("tiny", 12, &["circle", "square"], 5);
    let ds_id = vstr(&ds["id"]);
    let tiny = |epochs: u32, name: &str| json!({"dataset_id": ds_id, "name": name, "epochs": epochs, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}});

    let mut gpu7 = tiny(1, "nogpu");
    gpu7["device"] = json!("gpu:7");
    assert!(vs(&c.tool_error("train", gpu7, "device_not_found")["hint"]).contains("cpu"));
    let mut amp = tiny(1, "amp");
    amp["amp"] = json!(true);
    assert!(vs(&c.tool_error("train", amp, "not_supported")["hint"]).contains("`amp: false`"));

    let run_id = vstr(&c.chk("train", tiny(1, "tiny-n"))["run_id"]);
    let done = wait_finished(&mut c, &run_id);
    assert!(done["status"] == "completed" && done["last_epoch"]["epoch"] == 1);
    let mid = vstr(&done["model_id"]);

    let models = c.chk0("list_models");
    let ids = vmap_str(&models["items"], "id");
    assert!(ids.contains(&mid.as_str()) && ids.contains(&format!("{mid}-last").as_str()));
    let mut other = tiny(1, "other-arch");
    (other["weights"], other["arch"]) = (json!(mid), json!("folo-s"));
    assert!(vs(&c.tool_error("train", other, "invalid_config")["message"]).contains("folo-n"));

    let val = c.chk("val", json!({"model_id": mid, "dataset_id": ds_id}));
    assert_match(&val, json!({"split": "val", "images": 2, "dataset_name": "tiny", "imgsz": 64}));
    assert_eq!(
        c.chk(
            "val",
            json!({"model_id": mid, "dataset_id": ds_id, "split": "train", "conf": 0.25, "iou": 0.6})
        )["images"],
        10
    );
    c.tool_error("val", json!({"model_id": mid, "dataset_id": ds_id, "split": "test"}), "invalid_dataset");

    let imgs = c.chk("list_dataset_images", json!({"dataset_id": ds_id, "split": "val", "limit": 1}));
    let img_id = vstr(&imgs["items"][0]["image_id"]);
    let pred =
        c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": img_id, "conf": 0.001}));
    let path = dir.join("datasets/tiny").join(vs(&imgs["items"][0]["file"]));
    assert_eq!(
        c.chk("predict", json!({"model_id": mid, "image_path": s(&path), "conf": 0.001}))["boxes"],
        pred["boxes"]
    );
    assert_eq!(c.read_jpeg(&format!("folo://runs/{run_id}/samples/1"))[..2], [0xFF, 0xD8]);
    c.read_err(&format!("folo://runs/{run_id}/samples/9"));

    let x_f16 = c.chk("export", json!({"model_id": mid, "format": "folo-f16"}));
    assert_eq!(std::fs::metadata(vs(&x_f16["path"])).unwrap().len(), vu(&x_f16["bytes"]));
    let x_onnx = c.chk("export", json!({"model_id": mid, "format": "onnx"}));
    let h = c.chk(
        "export",
        json!({"model_id": mid, "format": "onnx", "half": true, "decode": true, "dynamic": true}),
    );
    assert!(vs(&h["path"]).ends_with("-decoded-f16.onnx") && vu(&h["bytes"]) < vu(&x_onnx["bytes"]) * 3 / 4);
    c.tool_error("export", json!({"model_id": mid, "format": "folo-f16", "half": true}), "invalid_arguments");

    // Subscribe, stop, reject bad resume, resume, compare, and verify clean shutdown on restart.
    let long_id = vstr(&c.chk("train", tiny(200, "tiny-long"))["run_id"]);
    let long_uri = format!("folo://runs/{long_id}");
    c.result("resources/subscribe", json!({"uri": long_uri}));
    assert_eq!(
        c.notification(Duration::from_secs(30), |n| n["method"] == "notifications/resources/updated")["params"]
            ["uri"],
        long_uri
    );
    c.result("resources/unsubscribe", json!({"uri": long_uri}));
    let ep = |s: &Value| s["last_epoch"]["epoch"].as_u64().unwrap_or(0);
    wait_run(&mut c, &long_id, 60, |s| ep(s) >= 1);
    c.chk("stop_run", json!({"run_id": long_id}));
    let epoch = ep(&wait_run(&mut c, &long_id, 60, |s| s["status"] == "stopped"));
    c.tool_errors(&[
        ("train", json!({"resume_run_id": long_id, "epochs": 3}), "invalid_config"),
        ("train", json!({"resume_run_id": run_id}), "run_not_resumable"),
    ]);
    assert_eq!(
        c.chk("train", json!({"resume_run_id": long_id})),
        json!({"run_id": long_id, "status": "queued"})
    );
    wait_run(&mut c, &long_id, 60, |s| s["status"] == "running" && ep(s) > epoch);
    assert_eq!(
        c.chk("compare_runs", json!({"run_ids": [run_id, long_id]}))["config_diff"]["epochs"],
        json!([1, 200])
    );
    c.finish();

    let mut c = spawn_cpu(&dir);
    let after = c.ok("run_status", json!({"run_id": long_id, "log_lines": 200}));
    assert!(after["status"] == "stopped" && ep(&after) > epoch && c.ok0("list_runs")["total"] == 2);
    c.finish();
}

#[test]
fn published_weights_sahi_tta_voc_diagnostics_and_curation() {
    let dir = tmp_dir("pub-sahi-curate");
    let (weights, home, yolo_dir, voc_dir) =
        (dir.join("weights"), dir.join("home"), dir.join("yolo"), dir.join("voc"));
    std::fs::create_dir_all(&weights).unwrap();
    let mut c = spawn_weights_old(&["--data-dir", s(&home), "--device", "cpu"], &weights);
    c.check_tools(&ALL_TOOLS);

    // 1. Published weights missing hint -> save -> discovered as published model -> fine-tune.
    let ds_a = vstr(&c.synth_ds("s12_a", 6, &["circle", "square"], 11)["id"]);
    let ds_b = vstr(&c.synth_ds("s12_b", 6, &["Circle", "star"], 12)["id"]);
    let cfg = json!({"dataset_id": ds_a, "weights": "folo-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}});
    assert!(
        vs(&c.tool_error("train", cfg.clone(), "model_not_found")["hint"])
            .contains("folo weights pull folo-n")
    );

    save_tiny_model(&weights.join("folo-n.folo"), &["circle", "square"], None, 19);
    let p = varr(&c.ok0("list_models")["items"]).iter().find(|m| m["id"] == "folo-n").unwrap().clone();
    assert!(p["source"] == "published" && p["arch"] == "folo-n");
    let tr = c.ok("train", cfg);
    assert_eq!(c.ok("run_status", json!({"run_id": tr["run_id"]}))["config"]["weights"], "folo-n");
    wait_finished(&mut c, vs(&tr["run_id"]));

    // 2. VOC split-leakage + SAHI tile + TTA on predict & predict_batch.
    write_synth_yolo(&yolo_dir, 6, 64, &["circle", "square"], 7, 0.34);
    folo_data::convert::convert(&folo_data::open(&yolo_dir).unwrap(), &voc_dir, folo_data::Format::Voc)
        .unwrap();
    let first_stem = std::fs::read_to_string(voc_dir.join("ImageSets/Main/train.txt"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .trim()
        .to_string();
    let mut val_txt = std::fs::read_to_string(voc_dir.join("ImageSets/Main/val.txt")).unwrap();
    val_txt.push_str(&format!("{first_stem}\n"));
    std::fs::write(voc_dir.join("ImageSets/Main/val.txt"), val_txt).unwrap();

    let voc_id = vstr(
        &c.chk("register_dataset", json!({"name": "voc-leaked", "path": s(&voc_dir), "format": "auto"}))["id"],
    );
    assert!(
        varr(
            &c.chk("list_dataset_issues", json!({"dataset_id": voc_id, "kind": "duplicate_image"}))["items"]
        )
        .iter()
        .any(|i| vs(&i["message"]).starts_with("split leakage ("))
    );
    let imgs = c.chk("list_dataset_images", json!({"dataset_id": voc_id, "limit": 2}));
    let (img_id, img_p) = (vstr(&imgs["items"][0]["image_id"]), voc_dir.join(vs(&imgs["items"][0]["file"])));
    let ip = s(&img_p);
    assert_eq!(c.chk("predict", json!({"model_id": "folo-n", "dataset_id": voc_id, "image_id": img_id, "conf": 0.001, "max_det": 1, "tile": 32, "tile_overlap": 0.25}))["image"]["width"], 64);
    assert_match(
        &c.chk(
            "predict_batch",
            json!({"model_id": "folo-n", "paths": [ip], "conf": 0.001, "tile": 32, "tile_full_image": false}),
        ),
        json!({"processed": 1, "failed_total": 0}),
    );
    c.tool_error(
        "predict",
        json!({"model_id": "folo-n", "image_path": ip, "tile": 32, "tta": true}),
        "invalid_arguments",
    );

    // 3. Diagnostics, dynamic ONNX export, merge/filter/audit.
    let val = c.chk("val", json!({"model_id": "folo-n", "dataset_id": ds_a, "split": "val", "imgsz": 64, "diagnostics": true, "worst": 2, "diag_conf": 0.05}));
    let sum = &val["diagnostics"]["summary"];
    assert_eq!(vu(&sum["tp"]) + vu(&sum["fn_count"]), vu(&sum["num_truths"]));
    assert!(
        Path::new(vs(
            &c.chk("export", json!({"model_id": "folo-n", "format": "onnx", "dynamic_batch": true}))["path"]
        ))
        .is_file()
    );
    c.tool_error(
        "export",
        json!({"model_id": "folo-n", "format": "folo-f16", "dynamic_batch": true}),
        "invalid_arguments",
    );

    let merged = c.chk("merge_datasets", json!({"dataset_ids": [ds_a, ds_b], "name": "s12_merged", "normalize": "case-and-whitespace", "class_map": {"star": "triangle"}, "splits": "stratified", "val": 0.25, "seed": 5}));
    assert!(
        merged["classes"] == json!(["circle", "square", "triangle"]) && vu(&merged["renamed_collisions"]) > 0
    );
    let mid = vstr(&merged["dataset_id"]);
    let f = c.chk("filter_dataset", json!({"dataset_id": mid, "name": "s12_circles", "format": "coco", "include_classes": ["circle"], "drop_empty_images": true}));
    assert!(f["classes"] == json!(["circle"]) && vu(&f["kept_boxes"]) > 0);
    c.tool_error(
        "filter_dataset",
        json!({"dataset_id": mid, "name": "s12_empty", "min_width": 9999}),
        "invalid_dataset",
    );
    assert_eq!(c.chk("audit_dataset", json!({"dataset_id": voc_id}))["has_split_leakage"], true);
    c.finish();
}

#[test]
fn folo2_end_to_end_and_dataset_export_guards() {
    let dir = tmp_dir("real-folo2-export");
    let home = dir.join("home");
    let mut c = spawn_cpu(&home);
    c.check_tools(&ALL_TOOLS);

    let ds = c.synth_ds("v2tiny", 8, &["circle", "square"], 14);
    let ds_id = vstr(&ds["id"]);
    let run_id = vstr(&c.chk("train", json!({"dataset_id": ds_id, "name": "mcp-v2", "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}}))["run_id"]);
    let done = wait_finished(&mut c, &run_id);
    assert_eq!(done["status"], "completed");
    let mid = vstr(&done["model_id"]);
    assert!(vs(&c.tool_error("train", json!({"dataset_id": ds_id, "weights": mid, "arch": "folo-s", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu"}), "invalid_config")["message"]).contains("folo2-n"));
    let img_id = vstr(
        &c.chk("list_dataset_images", json!({"dataset_id": ds_id, "split": "val", "limit": 1}))["items"][0]["image_id"],
    );
    assert_eq!(
        c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": img_id, "conf": 0.01}))["image"]
            ["width"],
        64
    );
    assert!(
        vs(&c.chk("export", json!({"model_id": mid, "format": "onnx", "dynamic_batch": true}))["path"])
            .ends_with(".onnx")
    );

    // `dataset_export`: default copy, custom reference, overlap/split/confine guards.
    let exp = c.chk("dataset_export", json!({"dataset_id": ds_id, "format": "coco", "pretty": true}));
    assert_match(&exp, json!({"format": "coco", "images": "copy", "categories": 2}));
    assert!(PathBuf::from(vs(&exp["path"])).join("annotations/instances_train.json").is_file());

    let custom = dir.join("custom_ref_export");
    let exp_ref = c.chk(
        "dataset_export",
        json!({"dataset_id": ds_id, "out": s(&custom), "splits": ["val"], "images": "reference"}),
    );
    assert!(
        exp_ref["images"] == "reference"
            && !custom.join("images").exists()
            && custom.join("annotations/instances_val.json").is_file()
    );
    c.tool_error("dataset_export", json!({"dataset_id": ds_id, "out": s(&custom)}), "output_exists");

    let ds_path = PathBuf::from(vs(&ds["path"]));
    c.tool_error(
        "dataset_export",
        json!({"dataset_id": ds_id, "out": s(&ds_path.join("nested_abs"))}),
        "invalid_arguments",
    );
    c.tool_error("dataset_export", json!({"dataset_id": ds_id, "splits": ["test"]}), "invalid_dataset");
    let schemas = c.schemas.clone();
    c.finish();

    let mut conf = spawn_old(&["--data-dir", s(&home), "--confine", "--device", "cpu"]);
    conf.schemas = schemas;
    let outside = dir.join("escaped_export");
    let e = conf.tool_error(
        "dataset_export",
        json!({"dataset_id": ds_id, "out": s(&outside)}),
        "path_outside_data_dir",
    );
    assert!(vs(&e["hint"]).contains("output directory inside --data-dir") && !outside.exists());
    let hname = home.file_name().unwrap().to_str().unwrap();
    conf.chk("dataset_export", json!({"dataset_id": ds_id, "out": format!("../stray/../{hname}/confined_out"), "images": "reference"}));
    assert!(
        home.join("confined_out/annotations/instances_train.json").is_file() && !dir.join("stray").exists()
    );
    conf.finish();
}
