use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use folo_api::{
    ExportFormat, FEATURE_VISION_BENCH, IssueSeverity, OnnxSwitches, Split, TrainConfig, ValRequest,
};
use folo_server::store::{
    DynamicAxes, FEATURE_CLOUD_SPOT_RESUME, FEATURE_EXPORT_DYNAMIC_AXES, FEATURE_FOLO2_ARCH,
    FEATURE_VAL_DIAGNOSTICS, ImageQuery, IssueQuery, LogsQuery, MetricsQuery, QueueMove, RunOptions,
    ValDiagConfig,
};
use serde_json::{Value, json};

use super::*;
use crate::test_support::{
    MockApi, Reply, api_err, assert_all_not_impl, assert_err, assert_not_impl, dataset_json, health_json,
    model_json, obj, proxy_mcp_with, run_json, system_json, test_rt,
};

fn old_proxy() -> HttpStore {
    HttpStore::new("http://127.0.0.1:1", None).assume_features(vec![])
}
fn onnx(o: OnnxSwitches) -> ExportSpec {
    ExportSpec { format: ExportFormat::Onnx, onnx: o }
}
fn val_req() -> ValRequest {
    ValRequest {
        model_id: "m1".into(),
        dataset_id: "ds1".into(),
        split: Split::Val,
        imgsz: None,
        conf: 0.001,
        iou: 0.7,
    }
}
fn pred_input() -> PredictInput {
    PredictInput {
        model_id: "m1".into(),
        source: PredictSource::Dataset { dataset_id: "ds1".into(), image_id: "0".into() },
        conf: 0.25,
        iou: 0.7,
        max_det: 300,
        options: Default::default(),
        per_class_conf: None,
        conf_inclusive: false,
        output: Default::default(),
    }
}

#[test]
fn probe_caching_fallback_concurrency_and_unreachable_errors() {
    // Unreachable server hides auth token.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || listener.incoming().for_each(drop));
    let e = HttpStore::new(&url, Some("s3cret")).list_datasets().unwrap_err();
    assert_err(&e, StatusCode::BAD_GATEWAY, "server_unreachable");
    assert!(e.body.hint.unwrap().contains("folo serve") && !e.body.message.contains("s3cret"));

    // Feature & mock probes share cache across `until` and export, reset on `clear_probe_cache`.
    let srv = MockApi::start(|req, _| match req {
        "GET /api/health" => {
            ("200 OK", health_json(true, &[FEATURE_EXPORT_ONNX_SWITCHES, FEATURE_VISION_BENCH]))
        }
        "POST /api/models/m1/export" => {
            ("200 OK", json!({ "path": "/tmp/m1-f16.onnx", "bytes": 1024 }).to_string())
        }
        other => panic!("unexpected: {other}"),
    });
    let (s, dl) = (HttpStore::new(&srv.server.url, None), Instant::now() + Duration::from_secs(5));
    assert!(
        s.is_mock()
            && s.has_feature(FEATURE_EXPORT_ONNX_SWITCHES).unwrap()
            && s.until(dl).has_feature(FEATURE_VISION_BENCH).unwrap()
    );
    assert_eq!(
        s.export_model("m1", onnx(OnnxSwitches { half: true, ..Default::default() })).unwrap().path,
        "/tmp/m1-f16.onnx"
    );
    s.clear_probe_cache();
    assert!(s.until(dl).has_feature(FEATURE_VISION_BENCH).unwrap() && s.is_mock());
    assert_eq!(srv.requests(), ["GET /api/health", "POST /api/models/m1/export", "GET /api/health"]);

    // Legacy fallback to `/api/system` once, caching missing export feature.
    let legacy = MockApi::start(|req, _| match req {
        "GET /api/health" => ("200 OK", health_json(false, &[])),
        "GET /api/system" => ("200 OK", system_json(&[FEATURE_VISION_BENCH])),
        other => panic!("unexpected: {other}"),
    });
    let ls = HttpStore::new(&legacy.server.url, None);
    assert!(ls.has_feature(FEATURE_VISION_BENCH).unwrap() && !ls.is_mock());
    assert_not_impl(
        &ls.export_model("m1", onnx(OnnxSwitches { decode: true, ..Default::default() })).unwrap_err(),
    );
    assert_eq!(legacy.requests(), ["GET /api/health", "GET /api/system"]);

    // Transient health error is not cached.
    let flaky = MockApi::start(|req, idx| match (req, idx) {
        ("GET /api/health", 0) => api_err("503 Service Unavailable", "internal", "starting"),
        ("GET /api/health", _) => ("200 OK", health_json(true, &[FEATURE_VISION_BENCH])),
        other => panic!("unexpected: {other:?}"),
    });
    let fs = HttpStore::new(&flaky.server.url, None);
    assert!(!fs.is_mock() && fs.is_mock() && fs.has_feature(FEATURE_VISION_BENCH).unwrap());
    assert_eq!(flaky.requests(), ["GET /api/health", "GET /api/health"]);

    // Concurrent legacy checks probe `/api/system` only once.
    let ((etx, erx), (rtx, rrx)) = (mpsc::channel(), mpsc::channel());
    let rrx = Mutex::new(rrx);
    let conc = MockApi::start(move |req, _| match req {
        "GET /api/health" => ("200 OK", health_json(false, &[])),
        "GET /api/system" => {
            let _ = (etx.send(()), rrx.lock().unwrap().recv());
            ("200 OK", system_json(&[FEATURE_VISION_BENCH]))
        }
        other => panic!("unexpected: {other}"),
    });
    let cs = Arc::new(HttpStore::new(&conc.server.url, None));
    let (p, c) = (Arc::clone(&cs), cs.until(Instant::now() + Duration::from_secs(5)));
    let t1 = std::thread::spawn(move || p.has_feature(FEATURE_VISION_BENCH).unwrap());
    erx.recv().unwrap();
    let t2 = std::thread::spawn(move || c.has_feature(FEATURE_VISION_BENCH).unwrap());
    while cs.probe.lock().waiters == 0 {
        std::thread::yield_now();
    }
    rtx.send(()).unwrap();
    assert!(t1.join().unwrap() && t2.join().unwrap());
    assert_eq!(conc.requests(), ["GET /api/health", "GET /api/system"]);

    // In-flight probe does not repopulate after `clear_probe_cache`.
    let ((etx, erx), (rtx, rrx)) = (mpsc::channel(), mpsc::channel());
    let rrx = Mutex::new(rrx);
    let race = MockApi::start(move |req, idx| match (req, idx) {
        ("GET /api/health", 0) => {
            let _ = (etx.send(()), rrx.lock().unwrap().recv());
            ("200 OK", health_json(false, &["stale_feature"]))
        }
        ("GET /api/health", _) => ("200 OK", health_json(true, &[FEATURE_VISION_BENCH])),
        other => panic!("unexpected: {other:?}"),
    });
    let gs = Arc::new(HttpStore::new(&race.server.url, None));
    let gp = Arc::clone(&gs);
    let t = std::thread::spawn(move || gp.has_feature("stale_feature").unwrap());
    erx.recv().unwrap();
    gs.clear_probe_cache();
    rtx.send(()).unwrap();
    assert!(t.join().unwrap() && gs.has_feature(FEATURE_VISION_BENCH).unwrap() && gs.is_mock());
    assert_eq!(race.requests(), ["GET /api/health", "GET /api/health"]);
}

#[test]
fn capability_gating_folo2_arch_spot_resume_simd_and_multipart() {
    // Multipart header injection & boundary collision avoidance.
    for bad in ["m_1\r\n--fake", "m_1\0x"] {
        assert_eq!(
            multipart(&[("model_id", bad.into())], b"img").unwrap_err().body.code,
            "invalid_arguments"
        );
    }
    let (ct, body) = multipart(&[("model_id", "m_1".into())], b"hello--folo-mcp-world").unwrap();
    let b = ct.strip_prefix("multipart/form-data; boundary=").unwrap().as_bytes();
    assert_eq!(body.windows(b.len()).filter(|w| *w == b).count(), 3);

    // Older-server gates: val diagnostics, split dynamic axes, folo2 arch, spot resume.
    let (older, vr) = (old_proxy(), val_req());
    let cfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1"}"#).unwrap();
    let v2 = RunOptions { arch: Some("folo2-n".into()), ..Default::default() };
    let cloud_j = json!({ "dataset_id": "ds_1", "compute": { "connection_id": "cc_1", "offer_id": "o1" } });
    let cloud_cfg: TrainConfig = serde_json::from_value(cloud_j.clone()).unwrap();
    let spot = RunOptions { max_preempt_retries: Some(5), ..Default::default() };
    assert_all_not_impl([
        older.val_with_diagnostics(vr.clone(), Some(ValDiagConfig::default())).unwrap_err(),
        older
            .val_with_spec(
                vr.clone(),
                None,
                InferenceSpec { preset: Some(folo_api::InferencePreset::Accurate), ..Default::default() },
            )
            .unwrap_err(),
        older.val_with_spec(vr, None, InferenceSpec { max_det: Some(50), ..Default::default() }).unwrap_err(),
        older.profile_model("m1", folo_api::InferenceProfileRequest::default()).unwrap_err(),
        older.export_model_with_axes("m1", onnx(Default::default()), DynamicAxes::BATCH).unwrap_err(),
        older.create_run_with_options(cfg.clone(), v2.clone()).unwrap_err(),
        older.estimate_run_with_options(cfg.clone(), v2).unwrap_err(),
        older.resume_run("run_1", &obj(json!({ "arch": "folo2-n" }))).unwrap_err(),
        older.create_run_with_options(cloud_cfg, spot.clone()).unwrap_err(),
        older.resume_run("run_1", &obj(json!({ "max_preempt_retries": 4 }))).unwrap_err(),
    ]);
    assert_err(
        &older
            .profile_model(
                "m1",
                folo_api::InferenceProfileRequest { budget_ms: Some(-1.0), ..Default::default() },
            )
            .unwrap_err(),
        StatusCode::BAD_REQUEST,
        "invalid_body",
    );
    assert_err(
        &older.resume_run("run_1", &obj(json!({ "arch": "folo2-q" }))).unwrap_err(),
        StatusCode::BAD_REQUEST,
        "invalid_config",
    );
    assert_err(
        &older.create_run_with_options(cfg.clone(), spot).unwrap_err(),
        StatusCode::BAD_REQUEST,
        "invalid_config",
    );
    assert_eq!(
        (FEATURE_VAL_DIAGNOSTICS, FEATURE_EXPORT_DYNAMIC_AXES, FEATURE_FOLO2_ARCH),
        ("val_diagnostics", "export_dynamic_axes", "folo2_arch")
    );

    // v1 create_run_with_options passes through, and x-folo-arch / arch_name headers are parsed.
    let v1_srv = MockApi::raw(|req, _, _| {
        match req {
        "POST /api/runs" => Reply::json("201 Created", run_json("run_v1", "queued", json!({ "dataset_id": "ds_1", "arch": "folo-s" }), None)),
        "GET /api/models/m_v2" => Reply::ok(model_json("m_v2", "folo-n", None, 1024).to_string()).header("x-folo-arch: folo2-n"),
        "GET /api/models" => Reply::ok(json!({ "models": [model_json("m_v2", "folo-n", Some("folo2-n"), 1024), model_json("m_legacy", "folo-s", None, 1024)] }).to_string()),
        other => panic!("unexpected: {other}"),
    }
    });
    let hp = HttpStore::new(&v1_srv.server.url, None).assume_features(vec![]);
    assert_eq!(
        hp.create_run_with_options(cfg, RunOptions { arch: Some("folo-s".into()), ..Default::default() })
            .unwrap()
            .config
            .arch,
        folo_api::Arch::S
    );
    assert_eq!(hp.model_arch("m_v2").unwrap(), "folo2-n");
    assert_eq!(
        hp.list_models_with_arch()
            .unwrap()
            .iter()
            .map(|(m, a)| (m.id.as_str(), a.as_str()))
            .collect::<Vec<_>>(),
        [("m_v2", "folo2-n"), ("m_legacy", "folo-s")]
    );

    // Safetensors header fallback detects folo2-n on older server and gates train.
    let mut st = json!({ "__metadata__": { "folo.arch": "folo-n", "folo.config": json!({ "family": "folo2", "scale": "n" }).to_string() } }).to_string().into_bytes();
    st.resize(st.len().div_ceil(8) * 8, b' ');
    let mut wb = (st.len() as u64).to_le_bytes().to_vec();
    wb.extend_from_slice(&st);
    let old_srv = MockApi::raw(move |req, _, _| match req {
        "GET /api/health" => Reply::ok(health_json(false, &[])),
        "GET /api/system" => Reply::ok(system_json(&[])),
        "GET /api/datasets/ds_1" => Reply::ok(dataset_json("ds_1")),
        "GET /api/models/m_old_v2" => Reply::ok(model_json("m_old_v2", "folo-n", None, wb.len()).to_string()),
        "GET /api/models/m_old_v2/weights" => Reply {
            status: "206 Partial Content",
            headers: vec![
                "Content-Type: application/octet-stream".into(),
                format!("Content-Range: bytes 0-{}/{}", wb.len() - 1, wb.len()),
                "ETag: \"v2etag\"".into(),
            ],
            body: wb.clone(),
        },
        other => panic!("unexpected: {other}"),
    });
    let old_p = Arc::new(HttpStore::new(&old_srv.server.url, None));
    assert_eq!(old_p.model_arch("m_old_v2").unwrap(), "folo2-n");
    let home = folo_test_support::TestDir::new("mcp-old-proxy-v2");
    let mcp = proxy_mcp_with(old_p, home.path(), false);
    assert_not_impl(
        &test_rt()
            .block_on(
                mcp.inner.train(obj(json!({ "dataset_id": "ds_1", "weights": "m_old_v2", "epochs": 1 }))),
            )
            .err()
            .unwrap(),
    );
    // Spot resume null-stripping, preemption status, and CPU SIMD parsing.
    let null_fields = obj(json!({ "max_preempt_retries": null }));
    for (feats, expect_null) in [(&[][..], false), (&[FEATURE_CLOUD_SPOT_RESUME][..], true)] {
        let saw = Arc::new(AtomicBool::new(false));
        let (saw_c, cfg_c) = (saw.clone(), cloud_j.clone());
        let srv = MockApi::raw(move |req, body, _| {
            match req {
            "POST /api/runs" => {
                let v: Value = serde_json::from_str(body).unwrap();
                saw_c.store(if expect_null { v.get("max_preempt_retries") == Some(&Value::Null) } else { v.get("max_preempt_retries").is_some() }, Ordering::SeqCst);
                Reply::json("200 OK", run_json("run_c1", "queued", cfg_c.clone(), None))
            }
            "GET /api/runs/run_c1" => Reply::json("200 OK", run_json("run_c1", "running", cfg_c.clone(), Some(("cloud_preemption", json!({ "retries": 1, "max_retries": 5, "recovering": true, "preempted_instances": ["ci_old1"] }))))),
            "GET /api/system" => Reply::json("200 OK", json!({ "cpu": { "name": "T", "threads": 8, "util": 0.1 }, "memory": { "used_bytes": 1, "total_bytes": 2 }, "gpus": [], "data_dir": "/tmp/folo", "features": [FEATURE_CLOUD_SPOT_RESUME], "capabilities": null, "gpu_pool": null, "cpu_simd": { "avx2": true, "avx_vnni": true, "avx512_vnni": true, "neon": false, "int8_fast": true, "int8_kernel": "AVX-512 VNNI (512-bit)" } }).to_string()),
            other => panic!("unexpected: {other}"),
        }
        });
        let p = HttpStore::new(&srv.server.url, None)
            .assume_features(feats.iter().map(|s| (*s).into()).collect());
        p.resume_run("run_c1", &null_fields).unwrap();
        assert_eq!(saw.load(Ordering::SeqCst), expect_null);
        if expect_null {
            let (run, pre) = p.get_run_with_preemption("run_c1").unwrap();
            let pre = pre.expect("cloud_preemption");
            assert_eq!(
                (run.id.as_str(), pre.retries, pre.max_retries, pre.recovering, pre.preempted_instances),
                ("run_c1", 1, 5, true, vec!["ci_old1".to_string()])
            );
            let (sys, simd) = p.system_with_simd().unwrap();
            let simd = simd.expect("cpu_simd");
            assert_eq!(
                (sys.system.cpu.threads, simd.avx512_vnni, simd.int8_fast, simd.int8_kernel.as_str()),
                (8, true, true, "AVX-512 VNNI (512-bit)")
            );
        }
    }
}

#[test]
fn swarm_targets_require_an_explicit_server_capability() {
    let older = old_proxy();
    let body = json!({ "dataset_id": "ds_1", "compute": { "connection_id": "cc_1", "offer_id": "o1", "max_hours": 12.0, "swarm_size": 2 } });
    let cfg: TrainConfig = serde_json::from_value(body.clone()).unwrap();
    assert_all_not_impl([
        older.create_run(cfg.clone()).unwrap_err(),
        older.estimate_run(cfg.clone()).unwrap_err(),
        older.resume_run("run_1", &obj(body.clone())).unwrap_err(),
    ]);
    let srv = MockApi::raw(move |req, bytes, _| {
        assert_eq!(req, "POST /api/runs");
        assert_eq!(serde_json::from_str::<Value>(bytes).unwrap()["compute"], body["compute"]);
        Reply::ok(run_json("run_c1", "queued", body.clone(), None))
    });
    let p = HttpStore::new(&srv.server.url, None).assume_features(vec![folo_api::FEATURE_COLAB_SWARM.into()]);
    assert_eq!(p.create_run(cfg).unwrap().config.compute.unwrap().swarm_size, 2);
}

#[test]
fn route_forwarding_query_encoding_and_segment_guards() {
    for bad in ["", ".", ".."] {
        assert_err(&check_segment("dataset", bad).unwrap_err(), StatusCode::NOT_FOUND, "dataset_not_found");
    }
    let srv = MockApi::start(|req, _| match req {
        "GET /api/datasets/ds%201/images?offset=2&limit=1000&split=val&class=3" => {
            ("200 OK", json!({ "total": 0, "images": [] }).to_string())
        }
        "GET /api/datasets/ds%201/issues?offset=0&limit=50&kind=bad%20box&severity=error" => {
            ("200 OK", json!({ "total": 0, "issues": [] }).to_string())
        }
        "DELETE /api/datasets/ds%201?rollback=tok%2F1"
        | "DELETE /api/datasets/ds%201?files=true"
        | "DELETE /api/runs/r1" => ("204 No Content", String::new()),
        "POST /api/runs/r1/stop" | "POST /api/runs/r1/queue" => {
            ("200 OK", run_json("r1", "queued", json!({ "dataset_id": "ds_1" }), None))
        }
        "GET /api/runs/r1/metrics?every=1&after_step=5&after_epoch=2" => {
            ("200 OK", json!({ "steps": [], "epochs": [] }).to_string())
        }
        "GET /api/runs/r1/logs?limit=5000&after=9" => ("200 OK", json!({ "lines": [] }).to_string()),
        "GET /api/cloud/connections/cc_1/offers?refresh=true" => {
            ("200 OK", json!({ "offers": [], "fetched": "2026-11-27T00:00:00Z" }).to_string())
        }
        other => panic!("unexpected: {other}"),
    });
    let s = HttpStore::new(&srv.server.url, None);
    s.list_images("ds 1", &ImageQuery { offset: 2, limit: 2000, split: Some(Split::Val), class: Some(3) })
        .unwrap();
    s.list_issues(
        "ds 1",
        &IssueQuery {
            offset: 0,
            limit: 50,
            kind: Some("bad box".into()),
            severity: Some(IssueSeverity::Error),
        },
    )
    .unwrap();
    s.delete_dataset_if_unused("ds 1", "tok/1").unwrap();
    s.delete_dataset_files("ds 1").unwrap();
    s.stop_run("r1").unwrap();
    s.move_run("r1", QueueMove::Top).unwrap();
    s.delete_run("r1").unwrap();
    s.run_metrics("r1", &MetricsQuery { every: 0, after_step: Some(5), after_epoch: Some(2) }).unwrap();
    s.run_logs("r1", &LogsQuery { limit: 99999, after: Some(9) }).unwrap();
    s.cloud_offers("cc_1", true).unwrap();
    assert_eq!(srv.requests().len(), 10);
}

#[test]
fn upload_keeps_float_spelling_and_field_order() {
    let (tx, rx) = mpsc::channel();
    let api = MockApi::raw(move |_, body, _| {
        tx.send(body.to_string()).unwrap();
        Reply::json("400 Bad Request", r#"{"error":{"code":"invalid_body","message":"probe"}}"#)
    });
    let proxy = HttpStore::new(&api.server.url, None)
        .assume_features(vec![folo_api::FEATURE_INFERENCE_PRESETS.into()]);
    let input = PredictInput { source: PredictSource::Upload(b"rgb".to_vec()), ..pred_input() };
    let spec = InferenceSpec {
        conf: Some(0.1),
        iou: Some(0.7),
        max_det: Some(10),
        rect: Some(true),
        ..Default::default()
    };
    let err = proxy.predict_with_spec(input, spec).unwrap_err();
    assert_eq!(err.body.code, "invalid_body");
    let body = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let mut rest = body.as_str();
    for (name, value) in
        [("model_id", "m1"), ("conf", "0.1"), ("iou", "0.7"), ("max_det", "10"), ("rect", "true")]
    {
        let field = format!("name=\"{name}\"\r\n\r\n{value}\r\n");
        rest = rest
            .split_once(&field)
            .unwrap_or_else(|| panic!("missing or misordered field {name} in {body}"))
            .1;
    }
}

#[test]
fn legacy_predict_and_val_forward_without_capability_probe() {
    let pred_resp = json!({
        "model_id": "m1",
        "image": { "width": 64, "height": 64 },
        "boxes": [],
        "timing": { "preprocess_ms": 0.1, "inference_ms": 0.2, "postprocess_ms": 0.1, "total_ms": 0.4 },
        "device": "cpu"
    })
    .to_string();
    let val_resp = json!({
        "model_id": "m1",
        "dataset_id": "ds1",
        "dataset_name": "ds1",
        "split": "val",
        "imgsz": 64,
        "images": 1,
        "val": { "map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0, "per_class": [] },
        "timing": { "total_s": 0.1, "per_image_ms": 100.0 }
    })
    .to_string();
    let seen_bodies = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let seen_c = Arc::clone(&seen_bodies);
    let srv = MockApi::raw(move |req, body, _| match req {
        "POST /api/predict" => {
            seen_c.lock().unwrap().push((req.into(), serde_json::from_str(body).unwrap()));
            Reply::json("200 OK", pred_resp.clone())
        }
        "POST /api/val" => {
            seen_c.lock().unwrap().push((req.into(), serde_json::from_str(body).unwrap()));
            Reply::json("200 OK", val_resp.clone())
        }
        other => panic!("legacy proxy call unexpectedly hit {other}"),
    });
    let (s, vr) = (HttpStore::new(&srv.server.url, None), val_req());

    // Omitted preset + omitted iou: sparse body (no `iou` key) and NO `/api/health` or `/api/system` probe.
    s.predict_with_spec(pred_input(), InferenceSpec::default()).unwrap();
    // Explicit legacy `iou`: preserves `iou` and still performs NO capability probe.
    s.predict_with_spec(pred_input(), InferenceSpec { iou: Some(1.0), ..Default::default() }).unwrap();
    // Default `predict_with_postproc` delegates cleanly without probing.
    s.predict_with_postproc(pred_input(), Default::default()).unwrap();
    // Omitted preset + omitted iou on `/api/val`, and explicit `iou` on `/api/val`: no capability probe.
    s.val_with_spec(vr.clone(), None, InferenceSpec::default()).unwrap();
    s.val_with_spec(vr, None, InferenceSpec { iou: Some(0.7), ..Default::default() }).unwrap();

    assert_eq!(
        srv.requests(),
        ["POST /api/predict", "POST /api/predict", "POST /api/predict", "POST /api/val", "POST /api/val"]
    );
    let bodies = seen_bodies.lock().unwrap();
    assert!(bodies[0].1.get("iou").is_none());
    assert_eq!(bodies[1].1["iou"], json!(1.0f32));
    assert_eq!(bodies[2].1["iou"], json!(0.7f32));
    assert!(bodies[3].1.get("iou").is_none());
    assert_eq!(bodies[4].1["iou"], json!(0.7f32));

    // Non-default `predict_with_postproc` still gates on `FEATURE_INFERENCE_PRESETS`.
    assert_not_impl(
        &old_proxy()
            .predict_with_postproc(
                pred_input(),
                PredictPostproc { fusion: folo_server::store::BoxFusion::Sebf, ..Default::default() },
            )
            .unwrap_err(),
    );
}

#[test]
fn folo2_cloud_train_list_models_v2_metadata_and_estimate_resource() {
    let seen_runs = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen_est = Arc::new(Mutex::new(Vec::<Value>::new()));
    let (runs_c, est_c) = (Arc::clone(&seen_runs), Arc::clone(&seen_est));
    let mut m_v2 = model_json("folo-s", "folo-s", Some("folo2-s"), 1024);
    m_v2["v2"] = json!({
        "spec": 3, "plus": true, "iou_head": false, "spd_stem": true, "fullpad": true,
        "fdr_loops": 1, "mhc_neck": true
    });
    let m_v2_list = m_v2.clone();
    let srv = MockApi::raw(move |req, body, _| match req {
        "GET /api/health" => Reply::json(
            "200 OK",
            health_json(false, &[FEATURE_FOLO2_ARCH, folo_api::FEATURE_CLOUD, folo_api::FEATURE_COLAB_SWARM]),
        ),
        "GET /api/datasets/ds_1" => Reply::json("200 OK", dataset_json("ds_1")),
        "GET /api/models" => Reply::json("200 OK", json!({ "models": [m_v2_list] }).to_string()),
        "GET /api/models/folo-s" => Reply::json("200 OK", m_v2.to_string()).header("x-folo-arch: folo2-s"),
        "POST /api/runs" => {
            let v: Value = serde_json::from_str(body).unwrap();
            runs_c.lock().unwrap().push(v.clone());
            Reply::json(
                "201 Created",
                run_json(
                    "run_v2c",
                    "queued",
                    json!({ "dataset_id": "ds_1", "arch": "folo-s", "weights": "folo-s", "compute": v["compute"] }),
                    None,
                ),
            )
        }
        "POST /api/runs/estimate" => {
            let v: Value = serde_json::from_str(body).unwrap();
            est_c.lock().unwrap().push(v);
            Reply::json(
                "200 OK",
                json!({
                    "device": "cpu", "device_name": "CPU",
                    "train_images": 10, "val_images": 2, "batches_per_epoch": 5, "epochs": 1,
                    "phases": [], "val_imgs_per_s": 10.0, "startup_s": 0.1,
                    "est_epoch_s": 1.0, "est_total_s": 1.1,
                    "est_total_s_low": 0.8, "est_total_s_high": 1.4,
                    "source": "reference", "confidence": "low",
                    "basis": {
                        "source": "reference", "arch": "folo-s", "imgsz": 640, "batch": 16, "amp": false,
                        "measured_on": "CPU", "samples": 0, "updated": null, "exact": false, "note": "ref"
                    },
                    "val_source": "reference", "est_peak_vram_bytes": null, "vram_source": null
                })
                .to_string(),
            )
        }
        other => panic!("unexpected: {other}"),
    });

    let home = folo_test_support::TestDir::new("mcp-folo2-cloud");
    let mcp = proxy_mcp_with(Arc::new(HttpStore::new(&srv.server.url, None)), home.path(), false);
    let rt = test_rt();

    // 1. list_models surfaces full v2 structural metadata over proxy.
    let listed = rt.block_on(mcp.inner.list_models(crate::types::PageArgs::default())).unwrap();
    let item = &listed.value["items"][0];
    assert_eq!(
        (&item["arch_name"], &item["v2"]["plus"], &item["v2"]["fdr_loops"], &item["v2"]["mhc_neck"]),
        (&json!("folo2-s"), &json!(true), &json!(1), &json!(true))
    );

    // 2. Cloud train from published folo-s (folo2-s, fdr_loops=1, mhc_neck=true) forwards arch: folo2-s + compute.
    let res = rt
        .block_on(mcp.inner.train(obj(json!({
            "dataset_id": "ds_1",
            "weights": "folo-s",
            "epochs": 2,
            "compute": { "connection_id": "cc_1", "offer_id": "cpu", "swarm_size": 2 }
        }))))
        .unwrap();
    assert!(res.summary.contains("folo2-s"), "{}", res.summary);
    let sent = &seen_runs.lock().unwrap()[0];
    assert_eq!(
        (&sent["arch"], &sent["weights"], &sent["compute"]["swarm_size"]),
        (&json!("folo2-s"), &json!("folo-s"), &json!(2))
    );

    // 3. folo://estimate/{ds}?arch=folo2-s forwards arch: folo2-s via estimate_run_with_options,
    //    and gates cleanly on FEATURE_FOLO2_ARCH for older servers.
    let (cfg, opts) =
        crate::resources::estimate_config("ds_1", &[("arch".into(), "folo2-s".into())]).unwrap();
    let store_ref = HttpStore::new(&srv.server.url, None);
    store_ref.estimate_run_with_options(cfg.clone(), opts.clone()).unwrap();
    assert_eq!(seen_est.lock().unwrap()[0]["arch"], json!("folo2-s"));
    assert_not_impl(&old_proxy().estimate_run_with_options(cfg, opts).unwrap_err());
}
