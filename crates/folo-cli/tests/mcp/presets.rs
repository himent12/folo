//! Cross-surface inference preset and `profile_model` parity tests across CLI, HTTP, embedded MCP,
//! and proxied MCP (`folo mcp --server`).

use std::path::Path;

use folo_api::ScoredBox;
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::{Image, ImageFormat, write_image};
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_vision::preset::{InferenceTask, PresetOverrides, resolve_inference, synthetic_probe_image};
use folo_vision::{Detector, FoloModel, ModelConfig, Predictor};
use serde_json::{Value, json};

use super::common::{Cli, fastest_preset, first_event, write_synth_yolo};
use super::harness::{
    ALL_TOOLS, assert_match, assert_near, s, save_coco_model, save_tiny_model, spawn_cpu, spawn_old,
    spawn_serve_with, tmp_dir, varr, vf, vs, vstr,
};

/// Saves a model whose boxes depend on the image. The signal of a new model fades out before its head, so here batch
/// norm gets the statistics of one batch. Its scores are also too low for `--conf 0.01`, so every class starts at 0.5.
fn save_seeing_model(path: &Path, classes: &[&str], imgsz: u32) {
    let mut cfg = ModelConfig::new("n", classes.len()).unwrap();
    cfg.bn_momentum = 0.999;
    let mut m = FoloModel::with_rng(cfg, &mut Rng::seed(41)).unwrap();
    {
        let _guard = no_grad();
        m.forward(&Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5))).unwrap();
    }
    for (name, t) in m.named_parameters() {
        if name.starts_with("head.cls.") && name.ends_with(".out.bias") {
            folo_nn::init::constant_(&t, 0.0).unwrap();
        }
    }
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

/// The boxes of the Rust API at `--conf 0.01`. Checks first that a wrong image or shape gives others, because a
/// comparison with them would otherwise pass on anything.
fn rust_boxes(weights: &Path, img: &Image, preset: &str) -> Vec<ScoredBox> {
    let predictor = |rect| {
        let det = Detector::open(weights).unwrap();
        let ov = PresetOverrides { conf: Some(0.01), rect, ..Default::default() };
        let preset = Some(preset.parse().unwrap());
        let resolved =
            resolve_inference(&det.checkpoint_profile(), preset, InferenceTask::Predict, &ov).unwrap();
        Predictor::from_resolved(det, &resolved).unwrap()
    };
    let find = |p: &Predictor, img: &Image| p.predict(img).unwrap().scored_boxes(p.classes());
    let changed = |change: fn(&mut [u8; 3])| {
        let mut img = img.clone();
        img.data.as_chunks_mut::<3>().0.iter_mut().for_each(change);
        img
    };
    let (default, square) = (predictor(None), predictor(Some(false)));
    let want = find(&default, img);
    assert!(!want.is_empty(), "{preset} finds nothing");
    for (what, other) in [
        ("the negative", find(&default, &changed(|px| *px = px.map(|v| !v)))),
        ("red and blue swapped", find(&default, &changed(|px| px.swap(0, 2)))),
        ("a square canvas", find(&square, img)),
    ] {
        assert_ne!(other, want, "{preset} gives the same boxes for {what}");
    }
    want
}

#[test]
fn cli_http_and_mcp_presets_and_profile_parity() {
    let dir = tmp_dir("presets-parity");
    let (home, ds_dir) = (dir.join("home"), dir.join("ds"));
    std::fs::create_dir_all(home.join("models")).unwrap();
    write_synth_yolo(&ds_dir, 6, 64, &["circle", "square"], 23, 0.34);
    let model_path = home.join("models/demo.folo");
    save_tiny_model(&model_path, &["circle", "square"], None, 29);
    let (seeing_path, tall_path) = (home.join("models/seeing.folo"), dir.join("tall.png"));
    save_seeing_model(&seeing_path, &["circle", "square"], 64);
    // On a canvas of 32x64, or 64x64 when it is square.
    let tall = synthetic_probe_image(128, 256);
    write_image(&tall, &tall_path, ImageFormat::Png).unwrap();
    save_coco_model(&home.join("models/coco_fit.folo"), HeadMode::O2m, 64, 31, true, false);
    save_coco_model(&home.join("models/coco_custom.folo"), HeadMode::O2m, 64, 37, false, false);

    // 1. Embedded `folo mcp` (RealStore, CPU) validates schemas, presets, and `profile_model`.
    let mut mcp = spawn_cpu(&home);
    mcp.check_tools(&ALL_TOOLS);
    let ds_id = vstr(
        &mcp.chk("register_dataset", json!({"name": "shapes", "path": s(&ds_dir), "format": "yolo"}))["id"],
    );
    let models = mcp.chk0("list_models");
    let id_of = |name: &str| vstr(&varr(&models["items"]).iter().find(|m| m["name"] == name).unwrap()["id"]);
    let (model_id, coco_fit_id, coco_custom_id) = (id_of("demo"), id_of("coco_fit"), id_of("coco_custom"));
    let seeing_id = id_of("seeing");
    let imgs = mcp.chk("list_dataset_images", json!({"dataset_id": ds_id, "split": "val", "limit": 1}));
    let (img_id, img_path) =
        (vstr(&imgs["items"][0]["image_id"]), ds_dir.join(vs(&imgs["items"][0]["file"])));
    let cli = Cli::bare().cpu().with(&[&model_path, &ds_dir, &img_path, &seeing_path, &tall_path]);
    let boxes = |v: &Value| serde_json::from_value::<Vec<ScoredBox>>(v["boxes"].clone()).unwrap();

    for (preset, want_fusion, want_score, want_iou) in [
        ("fast", "none", "none", 0.70),
        ("balanced", "sebf", "none", 0.70),
        ("accurate", "sebf", "dfl-loop", 0.78),
    ] {
        let mp = mcp.chk_match(
            "predict",
            json!({"model_id": seeing_id, "image_path": s(&tall_path), "preset": preset, "conf": 0.01}),
            json!({"effective": {"preset": preset, "fusion": want_fusion, "score": want_score}}),
        );
        assert_near(&mp["effective"]["iou"], want_iou, 1e-5);

        let cli_lines = cli.lines(&format!("predict --model {{3}} {{4}} --preset {preset} --conf 0.01"));
        let want = rust_boxes(&seeing_path, &tall, preset);
        assert_eq!(boxes(first_event(&cli_lines, "prediction")), want, "folo predict and Rust, {preset}");
        assert_eq!(boxes(&mp), want, "MCP and Rust, {preset}");
        assert_eq!(mp["effective"], first_event(&cli_lines, "done")["effective"]);
    }

    for (id, profile, score) in
        [(&coco_fit_id, "coco_o2m", "dfl-rank"), (&coco_custom_id, "custom_o2m", "none")]
    {
        let r = mcp.chk_match(
            "predict",
            json!({"model_id": id, "image_path": s(&img_path)}),
            json!({"effective": {"checkpoint_profile": profile, "preset": "balanced", "score": score}}),
        );
        assert!(profile != "coco_o2m" || r["effective"]["nms_sigma"].as_f64().is_none());
    }
    for id in [&coco_fit_id, &coco_custom_id] {
        let legacy = mcp.chk_match(
            "predict",
            json!({"model_id": id, "image_path": s(&img_path), "iou": 0.7}),
            json!({"effective": {"fusion": "none", "score": "none", "refine_edges": false}}),
        );
        assert!(legacy["effective"].get("preset").is_none());
    }
    let soft = mcp.chk_match("predict", json!({"model_id": coco_fit_id, "image_path": s(&img_path), "preset": "balanced", "nms_kind": r#"{"kind":"soft_gaussian","sigma":0.4}"#}), json!({"effective": {"nms_kind": "soft_gaussian"}}));
    assert_near(&soft["effective"]["nms_sigma"], 0.4, 1e-6);

    mcp.chk_match(
        "predict_batch",
        json!({"model_id": model_id, "paths": [s(&img_path)], "preset": "accurate", "conf": 0.01}),
        json!({"effective": {"preset": "accurate", "score": "dfl-loop"}}),
    );
    let mcp_val = mcp.chk_match(
        "val",
        json!({"model_id": model_id, "dataset_id": ds_id, "preset": "accurate"}),
        json!({"effective": {"preset": "accurate", "task": "val", "rect": false, "score": "dfl-loop"}}),
    );

    let cli_v = cli.ok("val --model {0} --data {1} --preset accurate");
    assert_eq!(mcp_val["effective"], cli_v["effective"]);
    assert_near(&mcp_val["val"]["map50_95"], vf(&cli_v["map50_95"]), 1e-5);

    let prof = mcp.chk_match(
        "profile_model",
        json!({"model_id": model_id, "budget_ms": 10000.0, "override_preset": "fast", "dataset_id": ds_id, "image_id": img_id, "warmup": 1, "repeats": 2}),
        json!({"model_id": model_id, "device": "cpu", "probe_source": "image", "recommended": "accurate", "selected": "fast", "overridden": true, "meets_budget": true}),
    );
    assert_eq!(varr(&prof["presets"]).len(), 3);
    mcp.finish();

    // 2. Proxied `folo mcp --server` against `folo serve`.
    let srv = spawn_serve_with(
        &["--data-dir", s(&home), "--device", "cpu", "--port", "0", "--json"],
        &[("FOLO_DATASET_RECHECK_MS", "0")],
        false,
    );
    let mut proxy = spawn_old(&["--server", &srv.url, "--data-dir", s(&home)]);
    proxy.check_tools(&ALL_TOOLS);
    proxy.chk_match("predict", json!({"model_id": model_id, "dataset_id": ds_id, "image_id": img_id, "preset": "accurate", "conf": 0.01}), json!({"effective": {"preset": "accurate", "score": "dfl-loop"}}));
    let prox_prof = proxy
        .chk("profile_model", json!({"model_id": model_id, "budget_ms": 0.001, "warmup": 1, "repeats": 2}));
    let fastest = fastest_preset(&prox_prof).unwrap();
    assert_match(
        &prox_prof,
        json!({"recommended": fastest, "selected": fastest, "overridden": false, "meets_budget": false}),
    );
    proxy.tool_error("profile_model", json!({"model_id": model_id, "budget_ms": -5.0}), "invalid_arguments");
    proxy.finish();
    drop(srv);

    let done_p = cli.ok("profile --model {0} --image {2} --budget-ms 10000 --warmup 1 --repeats 2");
    assert!(done_p["recommended"] == "accurate" && varr(&done_p["presets"]).len() == 3);
}
