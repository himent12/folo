use std::sync::Arc;

use super::*;
use crate::proxy::HttpStore;
use crate::server::FoloMcp;
use crate::tools::tests::harness::{
    CountingListener, LoopbackServer, call_code, call_ok, json_merge, mock_mcp, opts, png_bytes, proxy_mcp,
    proxy_mcp_features,
};
use folo_api::{ClassMetrics, Split, ValMetrics, ValReport, ValTiming};
use folo_server::Store;

/// Tools validate paging and argument ranges before hitting the store or proxy server.
#[tokio::test]
async fn tools_validate_paging_and_args_before_proxy_access() {
    let listener = CountingListener::start().await;
    let home = folo_test_support::TestDir::new("mcp-upfront-validation");
    let server = proxy_mcp(&listener.url, home.path(), false);

    for (tool, args) in [
        ("list_datasets", json!({ "limit": 0 })),
        ("list_datasets", json!({ "limit": crate::types::MAX_LIMIT + 1 })),
        ("list_datasets", json!({ "cursor": "bogus" })),
        ("list_datasets", json!({ "cursor": "o-1" })),
        ("list_datasets", json!({ "cursor": "o99999999999999999999" })),
        ("list_models", json!({ "limit": 0 })),
        ("list_models", json!({ "limit": 10, "cursor": "bogus" })),
        ("list_runs", json!({ "limit": 0 })),
        ("list_label_jobs", json!({ "limit": 0 })),
        ("list_benchmarks", json!({ "limit": 0 })),
        ("val", json!({ "model_id": "m_1", "dataset_id": "ds_1", "imgsz": 33 })),
        ("export", json!({ "model_id": "m_1", "format": "onnx", "dynamic": true, "dynamic_batch": false })),
        ("export", json!({ "model_id": "m_1", "format": "folo-f16", "dynamic_batch": false })),
        ("filter_dataset", json!({ "dataset_id": "ds_1", "name": "filtered", "min_width": 0 })),
        ("predict_batch", json!({ "model_id": "m_missing", "paths": [] })),
        ("predict_batch", json!({ "model_id": "m_missing" })),
        ("predict_batch", json!({ "model_id": "m_missing", "paths": ["a.jpg"], "glob": "*.jpg" })),
        ("profile_model", json!({ "model_id": "   " })),
        ("profile_model", json!({ "model_id": "m_1", "budget_ms": 0.0 })),
        ("profile_model", json!({ "model_id": "m_1", "budget_ms": -1.0 })),
        ("profile_model", json!({ "model_id": "m_1", "imgsz": 33 })),
        ("profile_model", json!({ "model_id": "m_1", "warmup": 101 })),
        ("profile_model", json!({ "model_id": "m_1", "repeats": 0 })),
        ("profile_model", json!({ "model_id": "m_1", "max_det": 0 })),
        ("profile_model", json!({ "model_id": "m_1", "dataset_id": "ds_1" })),
    ] {
        assert_eq!(call_code(&server, tool, args).await, "invalid_arguments", "{tool}");
    }

    let embedded = mock_mcp(home.path(), false);
    let max_page = call_ok(&embedded, "list_datasets", json!({ "cursor": format!("o{}", u64::MAX) })).await;
    assert_eq!((&max_page["items"], &max_page["next_cursor"]), (&json!([]), &json!(null)));
    for backend in [&server, &embedded] {
        for args in [
            json!({ "model_id": "   ", "image_base64": "AAAA" }),
            json!({ "model_id": "m_1", "image_base64": "" }),
            json!({ "model_id": "m_1", "dataset_id": "  ", "image_id": "img_1" }),
            json!({ "model_id": "m_1", "image_base64": "AAAA", "tile": 640, "tta": true }),
            json!({ "model_id": "m_1", "image_base64": "AAAA", "tile_overlap": 0.2 }),
            json!({ "model_id": "m_1", "image_base64": "AAAA", "tta_scales": [1.0] }),
        ] {
            assert_eq!(call_code(backend, "predict", args).await, "invalid_arguments");
        }
    }

    assert_eq!(listener.hits(), 0, "invalid arguments must never hit the proxy server");
    listener.stop().await;

    let empty_img = home.join("empty.jpg");
    std::fs::write(&empty_img, b"").unwrap();
    let mock_store: Arc<dyn Store> = Arc::new(folo_server::MockStore::new());
    let model_id = mock_store.list_models().unwrap()[0].id.clone();
    let srv = LoopbackServer::start(mock_store).await;
    let proxied_live = proxy_mcp(&srv.url, home.path(), false);
    let args = json!({ "model_id": model_id, "paths": [empty_img.to_string_lossy()] });
    for backend in [&embedded, &proxied_live] {
        let failed = call_ok(backend, "predict_batch", args.clone()).await["failed"].clone();
        assert_eq!(
            (failed.as_array().unwrap().len(), failed[0]["code"].as_str()),
            (1, Some("invalid_arguments"))
        );
    }
    srv.shutdown().await;
}

/// Blank or dot-only resource IDs return the same `<resource>_not_found` error across embedded and proxied backends.
#[tokio::test]
async fn proxied_blank_and_dot_resource_ids_match_embedded_not_found() {
    let home = folo_test_support::TestDir::new("mcp-blank-id-parity");
    let srv = LoopbackServer::start(Arc::new(folo_server::MockStore::new())).await;
    let (embedded, proxied) = (mock_mcp(home.path(), false), proxy_mcp(&srv.url, home.path(), false));
    let real_store = Arc::new(folo_server::RealStore::open(home.join("real")).device("cpu"));
    let real_srv = LoopbackServer::start(real_store.clone()).await;
    let rhttp = Arc::new(HttpStore::new(&real_srv.url, None));
    let (benches, labels) =
        (crate::bench::Benchmarks::Http(rhttp.clone()), crate::label::Labels::Http(rhttp));

    for bad in ["", ".", ".."] {
        for backend in [&embedded, &proxied] {
            for (tool, args, want) in [
                ("get_dataset", json!({ "dataset_id": bad }), "dataset_not_found"),
                ("run_status", json!({ "run_id": bad, "log_lines": 0 }), "run_not_found"),
                ("export", json!({ "model_id": bad, "format": "onnx" }), "model_not_found"),
            ] {
                assert_eq!(call_code(backend, tool, args).await, want, "{tool}({bad:?})");
            }
        }
        let (b, l, s1, s2) = (benches.clone(), labels.clone(), bad.to_string(), bad.to_string());
        assert_eq!(
            tokio::task::spawn_blocking(move || b.get(&s1)).await.unwrap().unwrap_err().body.code,
            "bench_not_found"
        );
        assert_eq!(
            tokio::task::spawn_blocking(move || l.job(&s2)).await.unwrap().unwrap_err().body.code,
            "label_job_not_found"
        );
    }

    real_srv.shutdown().await;
    real_store.shutdown();
    srv.shutdown().await;
}

/// Proxied `predict` gates and forwards `tile`/`tta` options, and wires calibrated thresholds across `val`/`predict`/`predict_batch`.
#[tokio::test]
async fn proxied_predict_options_and_calibrated_thresholds() {
    let home = folo_test_support::TestDir::new("mcp-proxy-predict-opts");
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

    // 1. Tile/TTA gating, JSON + multipart forwarding, model bounds, and mixed predict_batch.
    assert_eq!(
        call_code(
            &old_mcp,
            "predict",
            ds_pred(json!({ "tile": 320, "tile_overlap": 0.2, "tile_full_image": true }))
        )
        .await,
        "not_implemented"
    );
    assert_eq!(
        call_ok(
            &proxied,
            "predict",
            ds_pred(json!({ "tile": 320, "tile_overlap": 0.2, "tile_full_image": false }))
        )
        .await["model_id"],
        model.id
    );
    assert_eq!(
        call_code(
            &proxied,
            "predict",
            ds_pred(json!({ "tta": true, "tta_scales": [200.0], "tta_hflip": false }))
        )
        .await,
        "invalid_config"
    );

    let png = png_bytes(32, 32, [100, 100, 100]);
    std::fs::write(home.join("sample.png"), &png).unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let b64_base = json!({ "model_id": model.id, "image_base64": b64, "max_det": 50 });
    assert_eq!(
        call_ok(
            &proxied,
            "predict",
            json_merge(b64_base.clone(), json!({ "tta": true, "tta_scales": [1.0], "tta_hflip": true }))
        )
        .await["model_id"],
        model.id
    );
    assert_eq!(
        call_code(
            &proxied,
            "predict",
            json_merge(b64_base.clone(), json!({ "tile": 1, "tile_overlap": 0.0, "tile_full_image": false }))
        )
        .await,
        "invalid_config"
    );
    assert_eq!(
        call_code(&proxied, "predict_batch", json!({ "model_id": model.id, "paths": ["does-not-exist.png"], "tta": true, "tta_scales": [200.0] })).await,
        "invalid_arguments"
    );

    std::fs::write(home.join("huge.png"), png_bytes(640, 640, [64, 64, 64])).unwrap();
    let mixed = call_ok(
        &proxied,
        "predict_batch",
        json!({ "model_id": model.id, "paths": ["sample.png", "huge.png", "sample.png"], "tile": 32, "tile_overlap": 0.0, "tile_full_image": false }),
    )
    .await;
    assert_eq!((mixed["processed"].as_u64(), mixed["failed_total"].as_u64()), (Some(2), Some(1)));
    assert_eq!(mixed["failed"][0]["code"], "invalid_config");
    let batch_id = mixed["details_uri"].as_str().unwrap().strip_prefix("folo://predictions/").unwrap();
    let parsed = proxied.inner.batches.lock().unwrap().get(batch_id).unwrap();
    let imgs = parsed["images"].as_array().unwrap();
    assert!(
        imgs.len() == 3
            && imgs[0]["error"].is_null()
            && imgs[2]["error"].is_null()
            && imgs[1]["error"]["code"] == "invalid_config"
    );

    // 2. Calibrated thresholds: `val` output, `thresholds_path` & `per_class_conf`, mutual exclusion, `--confine`, OOB, old-server gate.
    for backend in [&embedded, &proxied] {
        let thr = &call_ok(backend, "val", json!({ "model_id": model.id, "dataset_id": ds_id })).await["thresholds"];
        assert!(
            thr["global"]["best_conf"].is_f64()
                && thr["macro_f1"].is_f64()
                && !thr["per_class"].as_array().unwrap().is_empty()
        );
    }
    let write_thr = |path: &Path, best_conf: f64| {
        let per_class: Vec<_> = (0..model.classes.len())
            .map(|c| json!({ "class": c, "best_conf": best_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5, "truths": 4, "preds": 4 }))
            .collect();
        std::fs::write(
            path,
            serde_json::to_vec(&json!({
                "global": { "best_conf": best_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5 },
                "per_class": per_class,
                "macro_f1": 0.5,
            }))
            .unwrap(),
        )
        .unwrap();
    };
    let keep_path = home.join("keep.json");
    write_thr(&keep_path, 0.0);
    write_thr(&home.join("suppress.json"), 1.0);
    let all_one: BTreeMap<u32, f32> = (0..model.classes.len() as u32).map(|c| (c, 1.0)).collect();

    for backend in [&embedded, &proxied] {
        assert!(
            !call_ok(backend, "predict", ds_pred(json!({ "thresholds_path": "keep.json" }))).await["boxes"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(call_ok(backend, "predict", ds_pred(json!({ "thresholds_path": "suppress.json" }))).await["boxes"].as_array().unwrap().is_empty());
        assert!(
            call_ok(
                backend,
                "predict",
                json_merge(b64_base.clone(), json!({ "conf": 0.0, "per_class_conf": all_one }))
            )
            .await["boxes"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(call_ok(backend, "predict_batch", batch(json!({ "thresholds_path": "keep.json" }))).await["boxes_total"].as_u64().unwrap() > 0);
        assert_eq!(
            call_ok(backend, "predict_batch", batch(json!({ "conf": 0.0, "per_class_conf": all_one }))).await
                ["boxes_total"],
            0
        );
    }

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

#[test]
fn read_image_thresholds_errors_and_fit_val_omits_oversized_thresholds_whole() {
    let dir = folo_test_support::TestDir::new("mcp-read-bounded-meta");
    let missing = dir.join("missing.bin");
    for err in [super::read_image(&missing).unwrap_err(), super::read_thresholds(&missing).unwrap_err()] {
        assert_eq!(
            (err.status.as_u16(), err.body.code.as_str(), err.body.hint.is_none()),
            (404, "path_not_found", true)
        );
        assert!(err.body.message.ends_with("does not exist"));
    }

    let invalid = std::path::Path::new("bad\0path");
    let img_err = super::read_image(invalid).unwrap_err();
    assert_eq!(
        (img_err.status.as_u16(), img_err.body.code.as_str(), img_err.body.hint.is_none()),
        (404, "path_not_found", true)
    );
    assert_eq!(img_err.body.message, format!("{} does not exist", folo_api::json::path(invalid)));
    let thr_err = super::read_thresholds(invalid).unwrap_err();
    assert_eq!(
        (thr_err.status.as_u16(), thr_err.body.code.as_str(), thr_err.body.hint.is_none()),
        (500, "internal", true)
    );
    assert!(thr_err.body.message.starts_with(&format!("reading {}:", folo_api::json::path(invalid))));

    let mut result = ValToolResult {
        report: ValReport {
            model_id: "m_big".into(),
            dataset_id: "ds_big".into(),
            dataset_name: Some("big".into()),
            dataset_revision: None,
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
            effective: None,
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
            per_class: (0..400)
                .map(|class| ClassThresholdOut {
                    class,
                    best_conf: 0.35,
                    best_f1: 0.8,
                    precision: 0.8,
                    recall: 0.8,
                    truths: 10,
                    preds: 10,
                })
                .collect(),
            macro_f1: 0.8,
        }),
    };
    assert!(json_len(&result) > MAX_RESULT_BYTES);
    assert!(fit_val_result(&mut result) && result.thresholds.is_none());
    assert_eq!(result.diagnostics.as_ref().unwrap().worst_images.len(), 1);
    assert!(json_len(&result) <= MAX_RESULT_BYTES);
}
