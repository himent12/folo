//! Cross-surface inference preset and `profile_model` parity tests across CLI, HTTP, embedded MCP,
//! and proxied MCP (`folo mcp --server`).

use serde_json::{Value, json};

use super::common::{folo, json_lines, write_synth_yolo};
use super::harness::{
    ALL_TOOLS, assert_match, s, save_tiny_model, spawn_cpu, spawn_old, spawn_serve_with, tmp_dir, vs, vstr,
};

fn save_coco_fixture(path: &std::path::Path, seed: u64, coco_fit: bool) {
    let classes: Vec<String> = folo_vision::preset::COCO_CLASSES.iter().map(|c| (*c).to_string()).collect();
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", 80).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(classes).unwrap();
    m.set_imgsz(64);
    m.set_coco_fit(coco_fit);
    m.save(path).unwrap();
}

fn run_json(args: &[&str]) -> Vec<Value> {
    let (code, stdout, stderr) = folo(args);
    assert_eq!(code, 0, "folo {args:?} failed ({code}): {stderr}");
    json_lines(&stdout)
}

#[test]
fn cli_http_and_mcp_presets_and_profile_parity() {
    let dir = tmp_dir("presets-parity");
    let (home, ds_dir) = (dir.join("home"), dir.join("ds"));
    std::fs::create_dir_all(home.join("models")).unwrap();
    write_synth_yolo(&ds_dir, 6, 64, &["circle", "square"], 23, 0.34);
    let model_path = home.join("models/demo.folo");
    save_tiny_model(&model_path, &["circle", "square"], None, 29);
    save_coco_fixture(&home.join("models/coco_fit.folo"), 31, true);
    save_coco_fixture(&home.join("models/coco_custom.folo"), 37, false);

    // 1. Embedded `folo mcp` (RealStore, CPU) validates schemas, presets, and `profile_model`.
    let mut mcp = spawn_cpu(&home);
    mcp.check_tools(&ALL_TOOLS);
    let ds = mcp.chk("register_dataset", json!({ "name": "shapes", "path": s(&ds_dir), "format": "yolo" }));
    let ds_id = vstr(&ds["id"]);
    let models = mcp.chk0("list_models");
    let id_of = |name: &str| {
        models["items"].as_array().unwrap().iter().find(|m| m["name"] == name).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let model_id = id_of("demo");
    let coco_fit_id = id_of("coco_fit");
    let coco_custom_id = id_of("coco_custom");
    let imgs = mcp.chk("list_dataset_images", json!({ "dataset_id": ds_id, "split": "val", "limit": 1 }));
    let img_id = vstr(&imgs["items"][0]["image_id"]);
    let img_path = ds_dir.join(vs(&imgs["items"][0]["file"]));

    for (preset, want_fusion, want_score, want_iou) in [
        ("fast", "none", "none", 0.70),
        ("balanced", "sebf", "none", 0.70),
        ("accurate", "sebf", "dfl-loop", 0.78),
    ] {
        // Embedded MCP `predict`.
        let mp = mcp.chk(
            "predict",
            json!({
                "model_id": model_id, "image_path": s(&img_path),
                "preset": preset, "conf": 0.01
            }),
        );
        assert_eq!(mp["effective"]["preset"], preset);
        assert_eq!(mp["effective"]["fusion"], want_fusion);
        assert_eq!(mp["effective"]["score"], want_score);
        assert!((mp["effective"]["iou"].as_f64().unwrap() - want_iou).abs() < 1e-5);

        // CLI `folo predict --json` on the exact same model + image + preset.
        let cli_lines = run_json(&[
            "predict",
            "--model",
            s(&model_path),
            s(&img_path),
            "--device",
            "cpu",
            "--preset",
            preset,
            "--conf",
            "0.01",
            "--json",
        ]);
        let cli_img = cli_lines.iter().find(|v| v["event"] == "prediction").expect("cli prediction event");
        let cli_done = cli_lines.iter().find(|v| v["event"] == "done").expect("cli done event");
        assert_eq!(mp["boxes"], cli_img["boxes"], "CLI vs MCP boxes mismatch on {preset}");
        assert_eq!(mp["effective"], cli_done["effective"], "CLI vs MCP effective mismatch on {preset}");
    }

    // Verified COCO (`coco_fit: true`) resolves `coco_o2m`, unmarked 80-class stays `custom_o2m`,
    // legacy explicit `iou: 0.7` without `preset` matches raw post-processing on both, and Gaussian
    // Soft-NMS reports `nms_sigma`.
    let coco_def = mcp.chk("predict", json!({ "model_id": coco_fit_id, "image_path": s(&img_path) }));
    assert_eq!(
        (
            coco_def["effective"]["checkpoint_profile"].as_str(),
            coco_def["effective"]["preset"].as_str(),
            coco_def["effective"]["score"].as_str(),
            coco_def["effective"]["nms_sigma"].as_f64(),
        ),
        (Some("coco_o2m"), Some("balanced"), Some("dfl-rank"), None)
    );
    let custom80_def = mcp.chk("predict", json!({ "model_id": coco_custom_id, "image_path": s(&img_path) }));
    assert_eq!(
        (
            custom80_def["effective"]["checkpoint_profile"].as_str(),
            custom80_def["effective"]["preset"].as_str(),
            custom80_def["effective"]["score"].as_str(),
        ),
        (Some("custom_o2m"), Some("balanced"), Some("none"))
    );
    for id in [&coco_fit_id, &coco_custom_id] {
        let legacy = mcp.chk("predict", json!({ "model_id": id, "image_path": s(&img_path), "iou": 0.7 }));
        assert_eq!(
            (
                legacy["effective"].get("preset"),
                legacy["effective"]["fusion"].as_str(),
                legacy["effective"]["score"].as_str(),
                legacy["effective"]["refine_edges"].as_bool(),
            ),
            (None, Some("none"), Some("none"), Some(false))
        );
    }
    let soft = mcp.chk(
        "predict",
        json!({
            "model_id": coco_fit_id, "image_path": s(&img_path),
            "preset": "balanced", "nms_kind": r#"{"kind":"soft_gaussian","sigma":0.4}"#
        }),
    );
    assert_eq!(soft["effective"]["nms_kind"], "soft_gaussian");
    assert!((soft["effective"]["nms_sigma"].as_f64().unwrap() - 0.4).abs() < 1e-6);

    // Embedded MCP `predict_batch` reports `effective` and `val` matches CLI `folo val`.
    let batch = mcp.chk(
        "predict_batch",
        json!({ "model_id": model_id, "paths": [s(&img_path)], "preset": "accurate", "conf": 0.01 }),
    );
    assert_eq!(batch["effective"]["preset"], "accurate");
    assert_eq!(batch["effective"]["score"], "dfl-loop");

    let mcp_val = mcp.chk("val", json!({ "model_id": model_id, "dataset_id": ds_id, "preset": "accurate" }));
    assert_eq!(mcp_val["effective"]["preset"], "accurate");
    assert_eq!(mcp_val["effective"]["task"], "val");
    assert_eq!(mcp_val["effective"]["rect"], false);
    assert_eq!(mcp_val["effective"]["score"], "dfl-loop");

    let cli_val = run_json(&[
        "val",
        "--model",
        s(&model_path),
        "--data",
        s(&ds_dir),
        "--device",
        "cpu",
        "--preset",
        "accurate",
        "--json",
    ]);
    let cli_v = cli_val.last().expect("cli val record");
    assert_eq!(mcp_val["effective"], cli_v["effective"]);
    assert!(
        (mcp_val["val"]["map50_95"].as_f64().unwrap() - cli_v["map50_95"].as_f64().unwrap()).abs() < 1e-5
    );

    // Embedded MCP `profile_model` with budget and explicit override.
    let prof = mcp.chk(
        "profile_model",
        json!({
            "model_id": model_id, "budget_ms": 10000.0, "override_preset": "fast",
            "dataset_id": ds_id, "image_id": img_id, "warmup": 1, "repeats": 2
        }),
    );
    assert_match(
        &prof,
        json!({
            "model_id": model_id, "device": "cpu", "probe_source": "image",
            "recommended": "accurate", "selected": "fast", "overridden": true, "meets_budget": true
        }),
    );
    assert_eq!(prof["presets"].as_array().unwrap().len(), 3);
    mcp.finish();

    // 2. Proxied `folo mcp --server` against `folo serve` (same data dir, CPU).
    let srv = spawn_serve_with(
        &["--data-dir", s(&home), "--device", "cpu", "--port", "0", "--json"],
        &[("FOLO_DATASET_RECHECK_MS", "0")],
        false,
    );
    let mut proxy = spawn_old(&["--server", &srv.url, "--data-dir", s(&home)]);
    proxy.check_tools(&ALL_TOOLS);
    let prox_pred = proxy.chk(
        "predict",
        json!({
            "model_id": model_id, "dataset_id": ds_id, "image_id": img_id,
            "preset": "accurate", "conf": 0.01
        }),
    );
    assert_eq!(prox_pred["effective"]["preset"], "accurate");
    assert_eq!(prox_pred["effective"]["score"], "dfl-loop");
    let prox_prof = proxy
        .chk("profile_model", json!({ "model_id": model_id, "budget_ms": 0.001, "warmup": 1, "repeats": 2 }));
    let fastest_measured = prox_prof["presets"]
        .as_array()
        .unwrap()
        .iter()
        .min_by(|a, b| a["median_ms"].as_f64().unwrap().total_cmp(&b["median_ms"].as_f64().unwrap()))
        .unwrap()["preset"]
        .as_str()
        .unwrap();
    assert_match(
        &prox_prof,
        json!({
            "recommended": fastest_measured, "selected": fastest_measured,
            "overridden": false, "meets_budget": false
        }),
    );
    proxy.tool_error(
        "profile_model",
        json!({ "model_id": model_id, "budget_ms": -5.0 }),
        "invalid_arguments",
    );
    proxy.finish();
    drop(srv);

    // Ensure `folo profile --json` agrees with MCP/HTTP profile structure.
    let cli_prof: Vec<Value> = run_json(&[
        "profile",
        "--model",
        s(&model_path),
        "--image",
        s(&img_path),
        "--device",
        "cpu",
        "--budget-ms",
        "10000",
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--json",
    ]);
    let done_p = cli_prof.last().expect("cli profile json");
    assert_eq!(done_p["recommended"], "accurate");
    assert_eq!(done_p["presets"].as_array().unwrap().len(), 3);
}
