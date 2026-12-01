//! The benchmark tools on the real store over stdio: a published model entered on a benchmark of a synthetic
//! dataset, followed with `bench_entry`'s `wait` to its score.

use serde_json::json;

use super::harness::{ALL_TOOLS, s, save_tiny_model, spawn_with_weights, tmp_dir};

#[test]
fn a_published_model_runs_a_benchmark() {
    let dir = tmp_dir("bench");
    let (weights, home) = (dir.join("weights"), dir.join("home"));
    save_tiny_model(&weights.join("folo-n-coco.folo"), &["circle", "square"], Some(64), 9);
    let mut c = spawn_with_weights(&["--data-dir", s(&home), "--device", "cpu"], None, &weights);
    c.init_old();
    c.check_tools(&ALL_TOOLS);
    let ds = c.ok(
        "create_synthetic_dataset",
        json!({"name": "shapes", "images": 20, "imgsz": 64, "classes": ["circle", "square"], "seed": 3}),
    );
    let plan = json!({"conditions": [{"condition": "haze", "severities": [2]}]});
    let b = c.chk("create_benchmark", json!({"name": "shapes", "dataset_id": ds["id"], "plan": plan}));
    let started = c.chk(
        "start_bench_entry",
        json!({"benchmark_id": b["id"], "model_id": "folo-n-coco", "name": "published"}),
    );
    assert!(started["total"] == 8 && started["result"].is_null());

    let ids = json!({"benchmark_id": b["id"], "entry_id": started["entry_id"], "wait": 20});
    let mut entry = c.chk("bench_entry", ids.clone());
    for _ in 0..15 {
        if entry["result"].is_object() {
            break;
        }
        entry = c.chk("bench_entry", ids.clone());
    }
    assert!(entry["status"] == "done" && entry["done"] == 8, "{entry}");
    let r = &entry["result"];
    assert!(
        r["axes"].as_array().unwrap().len() == 5
            && r["conditions"][0]["condition"] == "haze"
            && r["ms_per_image"].as_f64().unwrap() > 0.0
    );
    let lb = &c.chk("get_benchmark", json!({"benchmark_id": b["id"]}))["leaderboard"][0];
    assert!(lb["name"] == "published" && lb["kind"] == "model");
    c.finish();
}
