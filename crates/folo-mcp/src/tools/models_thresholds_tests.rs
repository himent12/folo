//! Tests for calibrated per-class F1 thresholds across MCP `val`, `predict`, and `predict_batch` (embedded,
//! proxied, `--confine`, older-server gating, and 32 KB response budget handling).

use std::sync::Arc;

use super::*;
use crate::server::FoloMcp;
use crate::tools::tests::harness::{
    LoopbackServer, call_code, call_ok, json_merge, opts, png_bytes, proxy_mcp, proxy_mcp_features,
};
use folo_api::{ClassMetrics, Split, ValMetrics, ValReport, ValTiming};
use folo_server::Store;

fn write_thresholds_file(path: &Path, num_classes: usize, best_conf: f64) {
    let per_class: Vec<_> = (0..num_classes)
        .map(|c| json!({ "class": c, "best_conf": best_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5, "truths": 4, "preds": 4 }))
        .collect();
    let payload = json!({
        "global": { "best_conf": best_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5 },
        "per_class": per_class,
        "macro_f1": 0.5,
    });
    std::fs::write(path, serde_json::to_vec(&payload).unwrap()).unwrap();
}

/// `val` returns calibrated per-class `thresholds` on both embedded and proxied servers; `predict` and
/// `predict_batch` apply `thresholds_path` (enforcing `--confine`, including nonexistent outside paths) and
/// `per_class_conf`, reject out-of-range class IDs and mutually exclusive arguments upfront, and gate older
/// servers on `threshold_calibration`.
#[tokio::test]
async fn val_and_predict_wire_calibrated_thresholds_embedded_and_proxied() {
    let home = folo_test_support::TestDir::new("mcp-threshold-calibration");
    let outside = folo_test_support::TestDir::new("mcp-threshold-outside");
    let mock_store: Arc<dyn Store> = Arc::new(folo_server::MockStore::new());
    let datasets = mock_store.list_datasets().unwrap();
    let (model, ds_id) = mock_store
        .list_models()
        .unwrap()
        .into_iter()
        .find_map(|m| {
            datasets
                .iter()
                .find(|d| d.classes.iter().any(|c| m.classes.contains(c)))
                .map(|d| (m, d.id.clone()))
        })
        .expect("matching mock model and dataset");
    let image_id = mock_store
        .list_images(&ds_id, &folo_server::store::ImageQuery { limit: 1, ..Default::default() })
        .unwrap()
        .images[0]
        .id
        .clone();

    let srv = LoopbackServer::start(Arc::clone(&mock_store)).await;
    let embedded = FoloMcp::new(Arc::clone(&mock_store), None, opts(home.path(), true));
    let proxied = proxy_mcp(&srv.url, home.path(), true);
    let old_mcp = proxy_mcp_features(&srv.url, home.path(), true, &[]);

    let ds_pred = |extra: serde_json::Value| {
        json_merge(
            json!({ "model_id": model.id, "dataset_id": ds_id, "image_id": image_id, "max_det": 50 }),
            extra,
        )
    };
    let batch = |extra: serde_json::Value| {
        json_merge(json!({ "model_id": model.id, "paths": ["sample.png"] }), extra)
    };

    // 1. `val` returns calibrated `thresholds` on both embedded and proxied servers.
    for backend in [&embedded, &proxied] {
        let v = call_ok(backend, "val", json!({ "model_id": model.id, "dataset_id": ds_id })).await;
        let thr = &v["thresholds"];
        assert!(thr.is_object() && thr["global"]["best_conf"].is_f64() && thr["macro_f1"].is_f64(), "{thr}");
        assert!(!thr["per_class"].as_array().unwrap().is_empty(), "{thr}");
    }

    // 2. Write calibrated thresholds files inside `data_dir` (1.0 suppresses all boxes, 0.0 keeps detections).
    let keep_path = home.join("keep.json");
    write_thresholds_file(&home.join("suppress.json"), model.classes.len(), 1.0);
    write_thresholds_file(&keep_path, model.classes.len(), 0.0);

    let png = png_bytes(32, 32, [100, 100, 100]);
    std::fs::write(home.join("sample.png"), &png).unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let all_one: BTreeMap<u32, f32> = (0..model.classes.len() as u32).map(|c| (c, 1.0)).collect();

    for backend in [&embedded, &proxied] {
        let kept = call_ok(backend, "predict", ds_pred(json!({ "thresholds_path": "keep.json" }))).await;
        let dropped =
            call_ok(backend, "predict", ds_pred(json!({ "thresholds_path": "suppress.json" }))).await;
        assert!(!kept["boxes"].as_array().unwrap().is_empty());
        assert!(dropped["boxes"].as_array().unwrap().is_empty());

        let mp = call_ok(
            backend,
            "predict",
            json!({ "model_id": model.id, "image_base64": b64, "conf": 0.0, "max_det": 50, "per_class_conf": all_one }),
        )
        .await;
        assert!(mp["boxes"].as_array().unwrap().is_empty());

        let bk = call_ok(backend, "predict_batch", batch(json!({ "thresholds_path": "keep.json" }))).await;
        let bd =
            call_ok(backend, "predict_batch", batch(json!({ "conf": 0.0, "per_class_conf": all_one }))).await;
        assert!(bk["boxes_total"].as_u64().unwrap() > 0 && bd["boxes_total"] == 0);
    }

    // 3. Mutual exclusion, `--confine` (existing and nonexistent outside paths), OOB class IDs, and old-server gate.
    for (tool, args) in [
        ("predict", ds_pred(json!({ "thresholds_path": "keep.json", "per_class_conf": { "0": 0.5 } }))),
        ("predict", ds_pred(json!({ "conf": 0.9, "thresholds_path": "keep.json" }))),
        ("predict_batch", batch(json!({ "conf": 0.9, "thresholds_path": "keep.json" }))),
    ] {
        assert_eq!(call_code(&embedded, tool, args).await, "invalid_arguments", "{tool}");
    }

    let escaped_file = outside.join("outside.json");
    std::fs::copy(&keep_path, &escaped_file).unwrap();
    for escaped in [
        escaped_file.to_string_lossy().into_owned(),
        outside.join("does-not-exist.json").to_string_lossy().into_owned(),
        "../nonexistent-outside.json".to_string(),
    ] {
        assert_eq!(
            call_code(&embedded, "predict", ds_pred(json!({ "thresholds_path": escaped }))).await,
            "path_outside_data_dir"
        );
    }

    let oob = BTreeMap::from([(model.classes.len() as u32 + 3, 0.5)]);
    for backend in [&embedded, &proxied] {
        for (tool, args) in [
            ("predict", ds_pred(json!({ "per_class_conf": oob }))),
            ("predict_batch", batch(json!({ "per_class_conf": oob }))),
        ] {
            assert_eq!(call_code(backend, tool, args).await, "invalid_config", "{tool}");
        }
    }
    for (tool, args) in [
        ("predict", ds_pred(json!({ "per_class_conf": { "0": 0.5 } }))),
        ("predict_batch", batch(json!({ "per_class_conf": { "0": 0.5 } }))),
    ] {
        assert_eq!(call_code(&old_mcp, tool, args).await, "not_implemented", "{tool}");
    }

    srv.shutdown().await;
}

/// When a `ValToolResult` exceeds the 32 KiB MCP budget, `fit_val_result` omits `thresholds` whole (never
/// returning a silently truncated partial calibration).
#[test]
fn oversized_val_result_omits_thresholds_whole_instead_of_partial() {
    let per_class_thr: Vec<ClassThresholdOut> = (0..400)
        .map(|class| ClassThresholdOut {
            class,
            best_conf: 0.35,
            best_f1: 0.8,
            precision: 0.8,
            recall: 0.8,
            truths: 10,
            preds: 10,
        })
        .collect();
    let mut result = ValToolResult {
        report: ValReport {
            model_id: "m_big".into(),
            dataset_id: "ds_big".into(),
            dataset_name: Some("big".into()),
            split: Split::Val,
            imgsz: 640,
            images: 100,
            val: ValMetrics {
                map50: 0.7,
                map50_95: 0.5,
                precision: 0.8,
                recall: 0.7,
                best_f1_conf: Some(0.35),
                per_class: vec![ClassMetrics {
                    class: 0,
                    map50: 0.7,
                    map50_95: 0.5,
                    precision: 0.8,
                    recall: 0.7,
                }],
            },
            timing: ValTiming { total_s: 1.0, per_image_ms: 10.0 },
        },
        diagnostics: Some(ValDiagnosticsOut {
            conf: 0.25,
            tp_iou: 0.5,
            bg_iou: 0.1,
            images_diagnosed: 1,
            failing_images: 1,
            summary: ValDiagnosticsSummaryOut {
                num_truths: 2,
                num_preds: 2,
                tp: 1,
                fp: 1,
                fn_count: 1,
                localization_errors: 1,
                class_confusions: 0,
                duplicate_errors: 0,
                background_fp: 0,
                mean_f1: 0.5,
                mean_tp_iou: 0.7,
            },
            worst_images: vec![ImageDiagnosticsOut {
                image_index: 0,
                image_id: Some("images/val/0.jpg".into()),
                num_truths: 2,
                num_preds: 2,
                tp: 1,
                fp: 1,
                fn_count: 1,
                localization_errors: 1,
                class_confusions: 0,
                duplicate_errors: 0,
                background_fp: 0,
                f1: 0.5,
                mean_tp_iou: 0.7,
            }],
        }),
        thresholds: Some(ThresholdCalibrationOut {
            global: OperatingPointOut { best_conf: 0.35, best_f1: 0.75, precision: 0.8, recall: 0.7 },
            per_class: per_class_thr,
            macro_f1: 0.8,
        }),
    };
    assert!(json_len(&result) > MAX_RESULT_BYTES);
    assert!(fit_val_result(&mut result) && result.thresholds.is_none());
    assert_eq!(result.diagnostics.as_ref().unwrap().worst_images.len(), 1);
    assert!(json_len(&result) <= MAX_RESULT_BYTES);
}
