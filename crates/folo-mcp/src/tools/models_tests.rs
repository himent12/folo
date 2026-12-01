use std::sync::Arc;

use super::*;
use crate::proxy::HttpStore;
use crate::tools::tests::harness::{
    CountingListener, LoopbackServer, call_code, call_ok, json_merge, mock_mcp, png_bytes, proxy_mcp,
    proxy_mcp_features,
};
use folo_server::Store;

/// `list_models`, `list_runs`, `list_label_jobs`, `list_benchmarks`, `val`, `export`, `filter_dataset`,
/// `predict`, and `predict_batch` validate paging and argument ranges before hitting the store or proxy server.
#[tokio::test]
async fn tools_validate_paging_and_args_before_proxy_access() {
    let listener = CountingListener::start().await;
    let home = folo_test_support::TestDir::new("mcp-upfront-validation");
    let server = proxy_mcp(&listener.url, home.path(), false);

    for (tool, args) in [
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
    ] {
        assert_eq!(call_code(&server, tool, args).await, "invalid_arguments", "{tool}");
    }

    let embedded = mock_mcp(home.path(), false);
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

/// Blank or dot-only resource IDs (`""`, `"."`, `".."`) return the same `<resource>_not_found` error across
/// embedded and proxied MCP backends instead of hitting `404 route_not_found` or parent collection routes.
#[tokio::test]
async fn proxied_blank_and_dot_resource_ids_match_embedded_not_found() {
    let home = folo_test_support::TestDir::new("mcp-blank-id-parity");
    let srv = LoopbackServer::start(Arc::new(folo_server::MockStore::new())).await;
    let embedded = mock_mcp(home.path(), false);
    let proxied = proxy_mcp(&srv.url, home.path(), false);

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

/// Proxied `predict` refuses `tile`/`tta` against an older server without `predict_options` (`not_implemented`),
/// forwards both JSON (dataset source) and multipart (upload) options to a current server, and proves neither
/// transport drops options by confirming model-dependent rejections (`invalid_config`).
#[tokio::test]
async fn proxied_predict_gates_and_forwards_tile_and_tta_options() {
    let home = folo_test_support::TestDir::new("mcp-proxy-predict-opts");
    let mock_store: Arc<dyn Store> = Arc::new(folo_server::MockStore::new());
    let model_id = mock_store.list_models().unwrap()[0].id.clone();
    let ds_id = mock_store.list_datasets().unwrap()[0].id.clone();
    let image_id = mock_store
        .list_images(&ds_id, &folo_server::store::ImageQuery { limit: 1, ..Default::default() })
        .unwrap()
        .images[0]
        .id
        .clone();
    let srv = LoopbackServer::start(mock_store).await;
    let ds_base = json!({ "model_id": model_id, "dataset_id": ds_id, "image_id": image_id, "max_det": 10 });

    // 1. Older server without `predict_options`: refused with `not_implemented`.
    let old_mcp = proxy_mcp_features(&srv.url, home.path(), false, &[]);
    let tiled_req =
        json_merge(ds_base.clone(), json!({ "tile": 320, "tile_overlap": 0.2, "tile_full_image": true }));
    assert_eq!(call_code(&old_mcp, "predict", tiled_req).await, "not_implemented");

    // 2. Current server: forwards `tile` (JSON) and `tta` (multipart) and enforces model-dependent bounds.
    let live_mcp = proxy_mcp(&srv.url, home.path(), false);
    let tiled = call_ok(
        &live_mcp,
        "predict",
        json_merge(ds_base.clone(), json!({ "tile": 320, "tile_overlap": 0.2, "tile_full_image": false })),
    )
    .await;
    assert_eq!(tiled["model_id"], model_id);
    let bad_tta = json_merge(ds_base, json!({ "tta": true, "tta_scales": [200.0], "tta_hflip": false }));
    assert_eq!(call_code(&live_mcp, "predict", bad_tta).await, "invalid_config");

    let b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes(32, 32, [128, 128, 128]));
    let b64_base = json!({ "model_id": model_id, "image_base64": b64, "max_det": 10 });
    let tta_req =
        json_merge(b64_base.clone(), json!({ "tta": true, "tta_scales": [1.0], "tta_hflip": true }));
    assert_eq!(call_ok(&live_mcp, "predict", tta_req).await["model_id"], model_id);
    let bad_tile = json_merge(b64_base, json!({ "tile": 1, "tile_overlap": 0.0, "tile_full_image": false }));
    assert_eq!(call_code(&live_mcp, "predict", bad_tile).await, "invalid_config");

    // `predict_batch` rejects model-incompatible `tta_scales` upfront before reading images.
    assert_eq!(
        call_code(&live_mcp, "predict_batch", json!({ "model_id": model_id, "paths": ["does-not-exist.png"], "tta": true, "tta_scales": [200.0] })).await,
        "invalid_arguments"
    );

    // Mixed `predict_batch`: per-image `invalid_config` recorded in `failed` while valid images succeed.
    let (small_a, huge, small_b) =
        (home.join("small_a.png"), home.join("huge.png"), home.join("small_b.png"));
    let small_png = png_bytes(32, 32, [64, 64, 64]);
    std::fs::write(&small_a, &small_png).unwrap();
    std::fs::write(&huge, png_bytes(640, 640, [64, 64, 64])).unwrap();
    std::fs::write(&small_b, &small_png).unwrap();
    let paths: Vec<_> =
        [&small_a, &huge, &small_b].iter().map(|p| p.to_string_lossy().into_owned()).collect();
    let mixed = call_ok(
        &live_mcp,
        "predict_batch",
        json!({ "model_id": model_id, "paths": paths, "tile": 32, "tile_overlap": 0.0, "tile_full_image": false }),
    )
    .await;
    assert_eq!((mixed["processed"].as_u64(), mixed["failed_total"].as_u64()), (Some(2), Some(1)));
    assert_eq!(mixed["failed"][0]["code"], "invalid_config", "{mixed}");
    let batch_id = mixed["details_uri"].as_str().unwrap().strip_prefix("folo://predictions/").unwrap();
    let parsed = live_mcp.inner.batches.lock().unwrap().get(batch_id).unwrap();
    let imgs = parsed["images"].as_array().unwrap();
    assert_eq!(imgs.len(), 3);
    assert!(
        imgs[0]["error"].is_null()
            && imgs[2]["error"].is_null()
            && imgs[1]["error"]["code"] == "invalid_config"
    );

    srv.shutdown().await;
}

#[test]
fn read_image_and_read_thresholds_preserve_metadata_error_mappings() {
    let dir = folo_test_support::TestDir::new("mcp-read-bounded-meta");
    let missing = dir.join("missing.bin");
    for err in [super::read_image(&missing).unwrap_err(), super::read_thresholds(&missing).unwrap_err()] {
        assert_eq!((err.status.as_u16(), err.body.code.as_str()), (404, "path_not_found"));
        assert!(err.body.message.ends_with("does not exist"), "{}", err.body.message);
        assert!(err.body.hint.is_none(), "{:?}", err.body.hint);
    }

    // Embedded NUL causes a non-`NotFound` (`InvalidInput`) `std::fs::metadata` failure on Unix and Windows.
    let invalid = std::path::Path::new("bad\0path");
    let img_err = super::read_image(invalid).unwrap_err();
    assert_eq!((img_err.status.as_u16(), img_err.body.code.as_str()), (404, "path_not_found"));
    assert_eq!(img_err.body.message, format!("{} does not exist", folo_api::json::path(invalid)));
    assert!(img_err.body.hint.is_none());

    let thr_err = super::read_thresholds(invalid).unwrap_err();
    assert_eq!((thr_err.status.as_u16(), thr_err.body.code.as_str()), (500, "internal"));
    assert!(
        thr_err.body.message.starts_with(&format!("reading {}:", folo_api::json::path(invalid))),
        "{}",
        thr_err.body.message
    );
    assert!(thr_err.body.hint.is_none());
}
