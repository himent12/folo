//! The real store end to end: embedded train/val/predict/export/resume, published weights,
//! SAHI/TTA & Pascal VOC split-leakage, Sprint 12 curation/audit, FOLO v2-Iso, and `dataset_export`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::common::write_synth_yolo;
use super::harness::{
    ALL_TOOLS, Client, assert_match, s, save_tiny_model, spawn_old, spawn_weights_old, tmp_dir, varr, vs,
    vstr, write_files,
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

fn synth_ds(c: &mut Client, name: &str, images: u64, classes: &[&str], seed: u64) -> Value {
    c.chk(
        "create_synthetic_dataset",
        json!({"name": name, "images": images, "imgsz": 64, "classes": classes, "seed": seed}),
    )
}

#[test]
fn real_store_end_to_end() {
    let dir = tmp_dir("real");
    let data_dir = s(&dir);
    let mut c = spawn_old(&["--data-dir", data_dir, "--device", "cpu"]);
    c.check_tools(&ALL_TOOLS);
    assert_eq!(c.chk("folo_info", json!({}))["mode"], "embedded");
    assert_eq!(c.ok("list_runs", json!({}))["total"], 0);
    c.tool_error("val", json!({"model_id": "m_1", "dataset_id": "ds_1"}), "model_not_found");

    let ds = synth_ds(&mut c, "tiny", 12, &["circle", "square"], 5);
    let ds_id = vstr(&ds["id"]);
    assert_match(&ds["splits"], json!({"train": 10, "val": 2}));
    let tiny = |epochs: u32, name: &str| json!({"dataset_id": ds_id, "name": name, "epochs": epochs, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}});

    let mut gpu7 = tiny(1, "nogpu");
    gpu7["device"] = json!("gpu:7");
    let e = c.tool_error("train", gpu7, "device_not_found");
    assert!(vs(&e["hint"]).contains("cpu") && !vs(&e["message"]).contains("--device"));

    let mut amp = tiny(1, "amp");
    amp["amp"] = json!(true);
    let e = c.tool_error("train", amp, "not_supported");
    let hint = vs(&e["hint"]);
    assert!(hint.contains("`amp: false`") && hint.contains("`folo mcp`") && hint.contains("--tensor-cores"));
    assert_eq!(c.ok("list_runs", json!({}))["total"], 0);

    let run_id = vstr(&c.chk("train", tiny(1, "tiny-n"))["run_id"]);
    let run_uri = format!("folo://runs/{run_id}");
    let done =
        wait_run(&mut c, &run_id, 120, |s| !matches!(s["status"].as_str(), Some("queued" | "running")));
    assert!(done["status"] == "completed" && done["last_epoch"]["epoch"] == 1);
    assert!(!varr(&done["log"]).is_empty());
    let mid = vstr(&done["model_id"]);

    let models = c.chk("list_models", json!({}));
    let ids: Vec<&str> = varr(&models["items"]).iter().map(|m| vs(&m["id"])).collect();
    assert!(ids.contains(&mid.as_str()) && ids.contains(&format!("{mid}-last").as_str()));

    let mut other = tiny(1, "other-arch");
    other["weights"] = json!(mid);
    other["arch"] = json!("folo-s");
    assert!(vs(&c.tool_error("train", other, "invalid_config")["message"]).contains("folo-n"));

    let val = c.chk("val", json!({"model_id": mid, "dataset_id": ds_id}));
    assert_match(&val, json!({"split": "val", "images": 2, "dataset_name": "tiny", "imgsz": 64}));
    assert!(val["timing"]["per_image_ms"].as_f64().unwrap() > 0.0);
    let tr_v = c.chk(
        "val",
        json!({"model_id": mid, "dataset_id": ds_id, "split": "train", "conf": 0.25, "iou": 0.6}),
    );
    assert_eq!(tr_v["images"], 10);
    c.tool_error("val", json!({"model_id": mid, "dataset_id": ds_id, "split": "test"}), "invalid_dataset");

    let imgs = c.chk("list_dataset_images", json!({"dataset_id": ds_id, "split": "val", "limit": 1}));
    let img_id = vstr(&imgs["items"][0]["image_id"]);
    let pred =
        c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": img_id, "conf": 0.001}));
    assert!(!varr(&pred["boxes"]).is_empty() && pred["image"]["width"] == 64 && pred["device"] == "cpu");
    let path = dir.join("datasets/tiny").join(vs(&imgs["items"][0]["file"]));
    let p2 = c.chk("predict", json!({"model_id": mid, "image_path": s(&path), "conf": 0.001}));
    assert_eq!(p2["boxes"], pred["boxes"]);

    assert_eq!(c.read_jpeg(&format!("{run_uri}/samples/1"))[..2], [0xFF, 0xD8]);
    c.read_err(&format!("{run_uri}/samples/9"));

    let x_f16 = c.chk("export", json!({"model_id": mid, "format": "folo-f16"}));
    assert_eq!(std::fs::metadata(vs(&x_f16["path"])).unwrap().len(), x_f16["bytes"].as_u64().unwrap());
    let x_onnx = c.chk("export", json!({"model_id": mid, "format": "onnx"}));
    let ox_p = vs(&x_onnx["path"]);
    assert!(
        ox_p.ends_with(".onnx")
            && std::fs::metadata(ox_p).unwrap().len() == x_onnx["bytes"].as_u64().unwrap()
    );
    let h = c.chk(
        "export",
        json!({"model_id": mid, "format": "onnx", "half": true, "decode": true, "dynamic": true}),
    );
    assert!(vs(&h["path"]).ends_with("-decoded-f16.onnx"));
    assert!(h["bytes"].as_u64().unwrap() < x_onnx["bytes"].as_u64().unwrap() * 3 / 4);
    c.tool_error("export", json!({"model_id": mid, "format": "folo-f16", "half": true}), "invalid_arguments");

    // Stop, resume, and graceful shutdown on disconnect.
    let long_id = vstr(&c.chk("train", tiny(200, "tiny-long"))["run_id"]);
    let long_uri = format!("folo://runs/{long_id}");
    c.result("resources/subscribe", json!({"uri": long_uri}));
    let upd = c.notification(Duration::from_secs(30), |n| n["method"] == "notifications/resources/updated");
    assert_eq!(upd["params"]["uri"], long_uri);
    c.result("resources/unsubscribe", json!({"uri": long_uri}));
    let ep = |s: &Value| s["last_epoch"]["epoch"].as_u64().unwrap_or(0);
    wait_run(&mut c, &long_id, 60, |s| ep(s) >= 1);
    c.chk("stop_run", json!({"run_id": long_id}));
    let epoch = ep(&wait_run(&mut c, &long_id, 60, |s| s["status"] == "stopped"));
    assert!(epoch >= 1);
    c.tool_error("train", json!({"resume_run_id": long_id, "epochs": 3}), "invalid_config");
    c.tool_error("train", json!({"resume_run_id": run_id}), "run_not_resumable");
    let res = c.chk("train", json!({"resume_run_id": long_id}));
    assert_eq!(res, json!({"run_id": long_id, "status": "queued"}));
    wait_run(&mut c, &long_id, 60, |s| s["status"] == "running" && ep(s) > epoch);
    let cmp = c.chk("compare_runs", json!({"run_ids": [run_id, long_id]}));
    assert_eq!(cmp["config_diff"]["epochs"], json!([1, 200]));
    assert_eq!(c.chk("list_runs", json!({"status": "running"}))["total"], 1);
    c.finish();

    let mut c = spawn_old(&["--data-dir", data_dir, "--device", "cpu"]);
    let after = c.ok("run_status", json!({"run_id": long_id, "log_lines": 200}));
    assert!(after["status"] == "stopped" && ep(&after) > epoch);
    assert!(varr(&after["log"]).iter().all(|l| !vs(&l["message"]).contains("the server stopped")));
    assert_eq!(c.ok("list_runs", json!({}))["total"], 2);
    assert!(c.ok("list_models", json!({}))["total"].as_u64().unwrap() >= 2);
    c.finish();
}

#[test]
fn published_weights_are_models() {
    let dir = tmp_dir("published");
    let (weights, home) = (dir.join("weights"), dir.join("home"));
    std::fs::create_dir_all(&weights).unwrap();
    let mut c = spawn_weights_old(&["--data-dir", s(&home), "--device", "cpu"], &weights);
    let a = json!({"name": "pub", "images": 8, "imgsz": 64, "classes": ["circle", "square"], "seed": 5});
    let ds_id = vstr(&c.ok("create_synthetic_dataset", a)["id"]);
    let cfg = json!({"dataset_id": ds_id, "weights": "folo-n-coco", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}});
    let e = c.tool_error("train", cfg.clone(), "model_not_found");
    assert!(vs(&e["hint"]).contains("folo weights pull folo-n-coco"));

    save_tiny_model(&weights.join("folo-n-coco.folo"), &["circle", "square"], None, 9);
    let models = c.ok("list_models", json!({}));
    let p = varr(&models["items"]).iter().find(|m| m["id"] == "folo-n-coco").expect("not listed");
    assert!(p["source"] == "published" && p["arch"] == "folo-n" && vs(&p["about"]).contains("COCO"));
    let t = c.ok("train", cfg);
    assert_eq!(c.ok("run_status", json!({"run_id": t["run_id"]}))["config"]["weights"], "folo-n-coco");
    c.finish();
}

#[test]
fn predict_sahi_tta_and_voc_leakage() {
    let dir = tmp_dir("sahi-tta-voc");
    let (weights, home, yolo_dir, voc_dir) =
        (dir.join("weights"), dir.join("home"), dir.join("yolo"), dir.join("voc"));
    std::fs::create_dir_all(&home).unwrap();
    write_synth_yolo(&yolo_dir, 6, 64, &["circle", "square"], 7, 0.34);
    folo_data::convert::convert(&folo_data::open(&yolo_dir).unwrap(), &voc_dir, folo_data::Format::Voc)
        .unwrap();
    let tr_txt = std::fs::read_to_string(voc_dir.join("ImageSets/Main/train.txt")).unwrap();
    let first_stem = tr_txt.lines().next().unwrap().trim();
    let mut val_txt = std::fs::read_to_string(voc_dir.join("ImageSets/Main/val.txt")).unwrap();
    val_txt.push_str(&format!("{first_stem}\n"));
    std::fs::write(voc_dir.join("ImageSets/Main/val.txt"), val_txt).unwrap();
    save_tiny_model(&weights.join("folo-n-coco.folo"), &["circle", "square"], None, 11);

    let mut c = spawn_weights_old(&["--data-dir", s(&home), "--device", "cpu"], &weights);
    c.check_tools(&ALL_TOOLS);

    let ds = c.chk("register_dataset", json!({"name": "voc-leaked", "path": s(&voc_dir), "format": "auto"}));
    let ds_id = vstr(&ds["id"]);
    assert!(ds["splits"]["train"].as_u64().unwrap() > 0 && ds["splits"]["val"].as_u64().unwrap() > 0);
    let issues = c.chk("list_dataset_issues", json!({"dataset_id": ds_id, "kind": "duplicate_image"}));
    assert!(varr(&issues["items"]).iter().any(|i| vs(&i["message"]).starts_with("split leakage (")));

    let imgs = c.chk("list_dataset_images", json!({"dataset_id": ds_id, "limit": 2}));
    let (img_id, img_p) = (vstr(&imgs["items"][0]["image_id"]), voc_dir.join(vs(&imgs["items"][0]["file"])));
    let ip = s(&img_p);

    let tiled = c.chk("predict", json!({"model_id": "folo-n-coco", "dataset_id": ds_id, "image_id": img_id, "conf": 0.001, "max_det": 1, "tile": 32, "tile_overlap": 0.25, "tile_full_image": true}));
    assert!(tiled["image"]["width"] == 64 && varr(&tiled["boxes"]).len() <= 1);
    let tta = c.chk("predict", json!({"model_id": "folo-n-coco", "image_path": ip, "conf": 0.001, "tta": true, "tta_scales": [1.0], "tta_hflip": true}));
    assert_eq!(tta["image"]["width"], 64);

    for args in [
        json!({"model_id": "folo-n-coco", "paths": [ip], "conf": 0.001, "tile": 32, "tile_full_image": false}),
        json!({"model_id": "folo-n-coco", "paths": [ip], "conf": 0.001, "tta": true, "tta_scales": [1.0], "tta_hflip": false}),
    ] {
        assert_match(&c.chk("predict_batch", args), json!({"processed": 1, "failed_total": 0}));
    }
    let bad = json!({"model_id": "folo-n-coco", "image_path": ip, "tile": 32, "tta": true});
    c.tool_error("predict", bad, "invalid_arguments");
    c.finish();
}

#[test]
fn s12_val_diagnostics_dynamic_export_and_dataset_curate() {
    let dir = tmp_dir("s12-mcp");
    let (weights, home) = (dir.join("weights"), dir.join("home"));
    save_tiny_model(&weights.join("folo-n-coco.folo"), &["circle", "square"], None, 19);

    let mut c = spawn_weights_old(&["--data-dir", s(&home), "--device", "cpu"], &weights);
    c.check_tools(&ALL_TOOLS);

    let ds_a = vstr(&synth_ds(&mut c, "s12_a", 6, &["circle", "square"], 11)["id"]);
    let ds_b = vstr(&synth_ds(&mut c, "s12_b", 6, &["Circle", "star"], 12)["id"]);

    let val = c.chk("val", json!({"model_id": "folo-n-coco", "dataset_id": ds_a, "split": "val", "imgsz": 64, "diagnostics": true, "worst": 2, "diag_conf": 0.05}));
    let sum = &val["diagnostics"]["summary"];
    let u = |k: &str| sum[k].as_u64().unwrap();
    assert_eq!(val["diagnostics"]["images_diagnosed"], 1);
    assert_eq!((u("tp") + u("fn_count"), u("tp") + u("fp")), (u("num_truths"), u("num_preds")));

    for args in [
        json!({"model_id": "folo-n-coco", "format": "onnx", "dynamic_batch": true}),
        json!({"model_id": "folo-n-coco", "format": "onnx", "dynamic_hw": true}),
    ] {
        assert!(Path::new(vs(&c.chk("export", args)["path"])).is_file());
    }
    let bad = json!({"model_id": "folo-n-coco", "format": "folo-f16", "dynamic_batch": true});
    c.tool_error("export", bad, "invalid_arguments");

    let merged = c.chk("merge_datasets", json!({"dataset_ids": [ds_a, ds_b], "name": "s12_merged", "normalize": "case-and-whitespace", "class_map": {"star": "triangle"}, "splits": "stratified", "val": 0.25, "seed": 5}));
    assert_eq!(merged["classes"], json!(["circle", "square", "triangle"]));
    assert!(merged["renamed_collisions"].as_u64().unwrap() > 0);
    let mid = vstr(&merged["dataset_id"]);

    let f = c.chk("filter_dataset", json!({"dataset_id": mid, "name": "s12_circles", "format": "coco", "include_classes": ["circle"], "drop_empty_images": true}));
    assert!(
        f["classes"] == json!(["circle"])
            && f["dataset_id"].is_string()
            && f["kept_boxes"].as_u64().unwrap() > 0
    );
    let t =
        c.chk("filter_dataset", json!({"dataset_id": mid, "name": "s12_typo", "exclude_classes": ["quda"]}));
    assert_eq!(t["unmatched_classes"], json!(["quda"]));
    let e = c.tool_error(
        "filter_dataset",
        json!({"dataset_id": mid, "name": "s12_empty", "min_width": 9999}),
        "invalid_dataset",
    );
    assert!(vs(&e["message"]).contains("matched the filter"));

    let leak_dir = home.join("leak_ds");
    let img = image::RgbImage::from_fn(64, 64, |x, y| {
        image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x ^ y) * 3) as u8])
    });
    let mut jpeg = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 75).encode_image(&img).unwrap();
    write_files(
        &leak_dir,
        &[
            ("data.yaml", b"names:\n  0: obj\ntrain: images/train\nval: images/val\n"),
            ("images/val/a_recomp.jpg", &jpeg.into_inner()),
            ("labels/train/a.txt", b"0 0.5 0.5 0.3 0.3\n"),
            ("labels/val/a_recomp.txt", b"0 0.5 0.5 0.3 0.3\n"),
        ],
    );
    std::fs::create_dir_all(leak_dir.join("images/train")).unwrap();
    img.save(leak_dir.join("images/train/a.png")).unwrap();

    let leak_id = vstr(&c.chk("register_dataset", json!({"name": "leak_ds", "path": s(&leak_dir)}))["id"]);
    let audit =
        c.chk("audit_dataset", json!({"dataset_id": leak_id, "perceptual": true, "dhash_threshold": 6}));
    assert!(audit["exact_leakage_groups"] == 0 && audit["has_split_leakage"] == true);
    assert!(audit["near_leakage_groups"].as_u64().unwrap() >= 1);

    let mock_home = dir.join("mock_home");
    let mut mock_c = spawn_old(&["--data-dir", s(&mock_home), "--mock"]);
    let mock_id =
        vstr(&mock_c.ok("register_dataset", json!({"name": "mock_disk", "path": s(&leak_dir)}))["id"]);
    mock_c.tool_error(
        "filter_dataset",
        json!({"dataset_id": mock_id, "name": "should_not_write"}),
        "not_supported",
    );
    assert!(!mock_home.join("datasets").exists());
    mock_c.finish();
    c.finish();
}

#[test]
fn folo2_end_to_end_embedded() {
    let dir = tmp_dir("real-folo2");
    let mut c = spawn_old(&["--data-dir", s(&dir), "--device", "cpu"]);
    c.check_tools(&ALL_TOOLS);

    let ds_id = vstr(&synth_ds(&mut c, "v2tiny", 8, &["circle", "square"], 14)["id"]);
    let tr = json!({"dataset_id": ds_id, "name": "mcp-v2", "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "augment": {"close_mosaic": 1}});
    let run_id = vstr(&c.chk("train", tr)["run_id"]);
    let done =
        wait_run(&mut c, &run_id, 120, |s| !matches!(s["status"].as_str(), Some("queued" | "running")));
    assert_eq!(done["status"], "completed");
    let mid = vstr(&done["model_id"]);

    let bad = json!({"dataset_id": ds_id, "weights": mid, "arch": "folo-s", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu"});
    assert!(vs(&c.tool_error("train", bad, "invalid_config")["message"]).contains("folo2-n"));
    let v = c.chk("val", json!({"model_id": mid, "dataset_id": ds_id, "diagnostics": true, "worst": 2}));
    assert_eq!(v["imgsz"], 64);

    let imgs = c.chk("list_dataset_images", json!({"dataset_id": ds_id, "split": "val", "limit": 1}));
    let img_id = vstr(&imgs["items"][0]["image_id"]);
    let p1 =
        c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": img_id, "conf": 0.01}));
    assert_eq!(p1["image"]["width"], 64);
    let p2 = c.chk("predict", json!({"model_id": mid, "dataset_id": ds_id, "image_id": img_id, "conf": 0.01, "tile": 32, "tile_overlap": 0.2}));
    assert_eq!(p2["image"]["width"], 64);

    let f16 = c.chk("export", json!({"model_id": mid, "format": "folo-f16"}));
    assert!(Path::new(vs(&f16["path"])).is_file());
    let onnx = c.chk("export", json!({"model_id": mid, "format": "onnx", "dynamic_batch": true}));
    assert!(vs(&onnx["path"]).ends_with(".onnx") && Path::new(vs(&onnx["path"])).is_file());
    c.finish();
}

#[test]
fn dataset_export_coco_modes_and_guards() {
    let dir = tmp_dir("mcp-dataset-export");
    let home = dir.join("home");
    let mut c = spawn_old(&["--data-dir", s(&home), "--device", "cpu"]);
    c.check_tools(&ALL_TOOLS);

    let ds = synth_ds(&mut c, "export_src", 8, &["circle", "square"], 21);
    let ds_id = vstr(&ds["id"]);

    let a = json!({"dataset_id": ds_id, "format": "coco", "pretty": true, "description": "mcp export"});
    let exp = c.chk("dataset_export", a);
    assert_match(&exp, json!({"format": "coco", "images": "copy", "categories": 2}));
    assert_eq!(exp["splits"]["train"].as_u64().unwrap() + exp["splits"]["val"].as_u64().unwrap(), 8);
    let def_out = PathBuf::from(vs(&exp["path"]));
    assert!(def_out.join("annotations/instances_train.json").is_file());
    assert!(def_out.join("annotations/instances_val.json").is_file());

    let custom = dir.join("custom_ref_export");
    let a = json!({"dataset_id": ds_id, "out": s(&custom), "splits": ["val"], "images": "reference"});
    let exp_ref = c.chk("dataset_export", a);
    assert!(exp_ref["images"] == "reference" && varr(&exp_ref["exported_splits"]).len() == 1);
    assert_eq!(exp_ref["exported_splits"][0]["split"], "val");
    assert!(!custom.join("images").exists() && custom.join("annotations/instances_val.json").is_file());
    c.tool_error("dataset_export", json!({"dataset_id": ds_id, "out": s(&custom)}), "output_exists");

    let ds_path = PathBuf::from(vs(&ds["path"]));
    let ds_folder = ds_path.file_name().unwrap().to_str().unwrap();
    let dd = if cfg!(windows) { ds_folder.to_ascii_uppercase() } else { ds_folder.to_string() };
    for (out_str, absent) in [
        (format!("datasets/{ds_folder}/nested_inside_new"), ds_path.join("nested_inside_new")),
        (format!("exports/../datasets/{dd}/nested_dotdot_new"), ds_path.join("nested_dotdot_new")),
        (s(&ds_path.join("nested_abs_new")).to_string(), ds_path.join("nested_abs_new")),
    ] {
        c.tool_error("dataset_export", json!({"dataset_id": ds_id, "out": out_str}), "invalid_arguments");
        assert!(!absent.exists());
    }

    let before = std::fs::read_dir(home.join("exports")).unwrap().count();
    c.tool_error("dataset_export", json!({"dataset_id": ds_id, "splits": ["test"]}), "invalid_dataset");
    assert_eq!(std::fs::read_dir(home.join("exports")).unwrap().count(), before);

    let rooted = dir.join("rooted_home");
    write_synth_yolo(&rooted, 4, 64, &["circle"], 22, 0.25);
    let mut rc = spawn_old(&["--data-dir", s(&rooted), "--device", "cpu"]);
    let rid =
        vstr(&rc.ok("register_dataset", json!({"name": "rooted_at_data_dir", "path": s(&rooted)}))["id"]);
    rc.tool_error("dataset_export", json!({"dataset_id": rid}), "invalid_arguments");
    assert!(!rooted.join("exports").exists());
    rc.finish();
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
    let hint = e["hint"].as_str().unwrap_or("");
    assert!(hint.contains("output directory inside --data-dir") && !hint.contains("only reads"));
    assert!(!outside.exists());

    let hname = home.file_name().unwrap().to_str().unwrap();
    let stray = format!("../stray_outside/../{hname}/confined_dotdot_out");
    conf.chk("dataset_export", json!({"dataset_id": ds_id, "out": stray, "images": "reference"}));
    assert!(home.join("confined_dotdot_out/annotations/instances_train.json").is_file());
    assert!(!dir.join("stray_outside").exists());
    conf.finish();

    let mock_home = dir.join("mock_home");
    let mut mock_c = spawn_old(&["--data-dir", s(&mock_home), "--mock", "--confine"]);
    let mock_id = vstr(&mock_c.ok("list_datasets", json!({}))["items"][0]["id"]);
    mock_c.tool_error("dataset_export", json!({"dataset_id": mock_id, "out": "sub"}), "not_supported");
    assert!(!mock_home.join("exports").exists() && !mock_home.join("sub").exists());
    mock_c.finish();
}
