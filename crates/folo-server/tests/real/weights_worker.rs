//! `GET /api/models/{id}/weights` (validators, ranges, cached f16/ONNX exports, CORS) and worker run
//! history cursors + cross-server checkpoint continuation.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_server::api::*;
use folo_server::store::{WeightsBody, WeightsFormat};
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use folo_vision::FoloModel;
use serde_json::json;

use crate::common::{Http, dir_names, empty_req, get_req, hdr, merge, req_h, save_model_at};
use crate::{TIMEOUT, tiny_b};

async fn check_validators(app: &Http, uri: &str, headers: &HeaderMap, body: &[u8]) -> String {
    assert_eq!(
        (
            hdr(headers, header::CONTENT_TYPE),
            hdr(headers, header::CONTENT_LENGTH),
            hdr(headers, header::CACHE_CONTROL)
        ),
        ("application/octet-stream", &*body.len().to_string(), "no-cache")
    );
    let etag = hdr(headers, header::ETAG).to_string();
    let modified = hdr(headers, header::LAST_MODIFIED).to_string();
    let lm = httpdate::parse_http_date(&modified).unwrap();

    for inm in [etag.clone(), format!("W/{etag}"), "*".into()] {
        let (s, _, b) = app.send_get_h(uri, &[(header::IF_NONE_MATCH, &inm)]).await;
        assert_eq!((s, b.is_empty()), (StatusCode::NOT_MODIFIED, true), "{inm}");
    }
    assert_eq!(app.send_get_h(uri, &[(header::IF_NONE_MATCH, "\"other\"")]).await.0, StatusCode::OK);
    let earlier = httpdate::fmt_http_date(lm - std::time::Duration::from_secs(1));
    assert_eq!(
        app.send_get_h(uri, &[(header::IF_MODIFIED_SINCE, &modified)]).await.0,
        StatusCode::NOT_MODIFIED
    );
    assert_eq!(app.send_get_h(uri, &[(header::IF_MODIFIED_SINCE, &earlier)]).await.0, StatusCode::OK);

    let (s, h, _) = app.send_get_h(uri, &[(header::ACCEPT_ENCODING, "gzip")]).await;
    assert!(s == StatusCode::OK && h.get(header::CONTENT_ENCODING).is_none());
    let (s, h, b) = app.send(empty_req("HEAD", uri)).await;
    assert_eq!((s, b.len(), hdr(&h, header::ETAG)), (StatusCode::OK, 0, etag.as_str()));

    let (s, h, _) = app.send_get_h(uri, &[(header::ORIGIN, "http://localhost:5173")]).await;
    let exposed = hdr(&h, header::ACCESS_CONTROL_EXPOSE_HEADERS).to_ascii_lowercase();
    assert!(s == StatusCode::OK && exposed.contains("etag") && exposed.contains("content-disposition"));
    etag
}

async fn check_ranges(app: &Http, uri: &str, body: &[u8], etag: &str) {
    let len = body.len();
    for (spec, want) in [
        ("bytes=0-9".into(), 0..10),
        (format!("bytes={}-", len - 300), len - 300..len),
        (format!("bytes={}-{}", len - 5, len + 100), len - 5..len),
    ] {
        let (s, h, b) = app.send_get_h(uri, &[(header::RANGE, &spec)]).await;
        assert!(s == StatusCode::PARTIAL_CONTENT && b == body[want.clone()], "{spec}");
        assert_eq!(hdr(&h, header::CONTENT_RANGE), format!("bytes {}-{}/{len}", want.start, want.end - 1));
    }
    let (s, h, _) = app.send_get_h(uri, &[(header::RANGE, &format!("bytes={len}-"))]).await;
    assert_eq!(
        (s, hdr(&h, header::CONTENT_RANGE)),
        (StatusCode::RANGE_NOT_SATISFIABLE, &*format!("bytes */{len}"))
    );
    assert_eq!(app.send_get_h(uri, &[(header::RANGE, "bytes=9-0")]).await.0, StatusCode::OK);
    let (s, _, b) = app.send_get_h(uri, &[(header::IF_MATCH, etag), (header::RANGE, "bytes=10-19")]).await;
    assert!(s == StatusCode::PARTIAL_CONTENT && b == body[10..20]);
    for other in ["\"other\"", &format!("W/{etag}")] {
        let (s, _, b) = app.send_get_h(uri, &[(header::IF_MATCH, other), (header::RANGE, "bytes=0-9")]).await;
        assert_eq!((s, b.len()), (StatusCode::PRECONDITION_FAILED, 0));
    }
    let (s, h, b) = app.send(req_h("HEAD", uri, &[(header::RANGE, "bytes=5-14")], Body::empty())).await;
    assert_eq!((s, b.len(), hdr(&h, header::CONTENT_LENGTH)), (StatusCode::PARTIAL_CONTENT, 0, "10"));
}

fn load_model(bytes: &[u8]) -> ModelFile {
    let file = ModelFile::from_bytes(bytes.to_vec()).unwrap();
    FoloModel::from_file(&file, Purpose::Inference).unwrap();
    file
}

crate::test_fns! {
    fn is_onnx(b: &[u8]) -> bool => b.len() > 1 << 20 && b.windows(6).any(|w| w == b"images");
    fn disp(h: &HeaderMap, name: &str) => assert_eq!(hdr(h, header::CONTENT_DISPOSITION), format!("attachment; filename=\"{name}\""));
}

async fn upload(app: &Http, kind: &str, name: &str, bytes: &[u8]) -> Uploaded {
    let u = app
        .post::<UploadCreated>("/api/uploads", json!({ "kind": kind, "name": name }))
        .await
        .upload
        .unwrap();
    for (n, chunk) in bytes.chunks(u.max_part_bytes as usize).enumerate() {
        app.put_bytes::<Upload>(&format!("/api/uploads/{}/parts/{n}", u.id), chunk.to_vec()).await;
    }
    app.post_empty_created(&format!("/api/uploads/{}/complete", u.id)).await
}

#[tokio::test]
async fn mock_weights_onnx_cursors_and_no_checkpoints() {
    let mock = Http::mock_app();
    assert_eq!(
        (
            mock.bytes("/api/models/m_31aa/weights?format=onnx&decode=true&half=true").await.1.len()
                > 1 << 20,
            mock.run_metrics("run_1a01").await.steps.len() > 5
        ),
        (true, true)
    );
    mock.err_gets(&[
        ("/api/models/m_none/weights", 404, "model_not_found"),
        ("/api/models/m_31aa/weights?format=tflite", 400, "invalid_query"),
        ("/api/models/m_31aa/weights?format=f16&half=true", 400, "invalid_query"),
    ])
    .await;
    mock.err_post(
        "/api/runs",
        json!({ "dataset_id": "ds_5a1e", "checkpoint": "m_31aa" }),
        501,
        "not_implemented",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn real_weights_stream_with_validators_and_cached_exports() {
    let t = TestDir::new("weights-real");
    let home = t.join("home");
    let path = home.join("models/zoo/pets n+v2.folo");
    save_model_at(&path, "n", &["cat", "dog"], 320, 1);
    let on_disk = std::fs::read(&path).unwrap();

    let store = Arc::new(RealStore::open(home.clone()).device("cpu"));
    let app = Http::from_store(store.clone());
    let id = app.models_list().await[0].id.clone();
    let uri = format!("/api/models/{id}/weights");
    let cache_dir = home.join("cache/weights");

    let (status, headers, body, frames) = app.send_frames(get_req(&uri)).await;
    assert!(status == StatusCode::OK && body == on_disk && frames.iter().all(|&n| n <= 256 * 1024));
    disp(&headers, "pets_n_v2.folo");
    let etag = check_validators(&app, &uri, &headers, &body).await;
    check_ranges(&app, &uri, &body, &etag).await;

    let uri16 = format!("{uri}?format=f16");
    let (h16, b16) = app.bytes(&uri16).await;
    assert_eq!(load_model(&b16).metadata().dtype, FloatDType::F16);
    let etag16 = check_validators(&app, &uri16, &h16, &b16).await;
    let (_, bx) = app.bytes(&format!("{uri}?format=onnx")).await;
    assert!(is_onnx(&bx) && dir_names(&cache_dir).len() == 2);

    // Updating weights invalidates cached exports while held open file descriptor keeps old bytes.
    let held = store.model_weights(&id, WeightsFormat::F16).unwrap();
    save_model_at(&path, "n", &["cat", "dog"], 320, 2);
    let (s, h16b, b16b) = app.send_get_h(&uri16, &[(header::IF_NONE_MATCH, &etag16)]).await;
    assert!(s == StatusCode::OK && hdr(&h16b, header::ETAG) != etag16 && b16b != b16);
    let WeightsBody::File(mut f) = held.body else { panic!("real weights are files") };
    let mut old = Vec::new();
    std::io::Read::read_to_end(&mut f, &mut old).unwrap();
    assert!(old == b16 && held.etag == etag16);

    std::fs::remove_file(&path).unwrap();
    app.err_get(&uri16, 404, "model_not_found").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_continues_on_another_server_and_history_has_cursors() {
    let t = TestDir::new("worker");
    let ((app_a, a), (app_b, _)) = (Http::real_cpu(&t.join("a")), Http::real_cpu(&t.join("b")));
    let ds = app_a.synth_ds("tiny", 6).await;

    a.hold_runs_after_epochs(true);
    let run: Run = app_a.post("/api/runs", tiny_b(&ds.id, 2, 2)).await;
    app_a.wait_run(&run.id, TIMEOUT, |r| r.best.is_some()).await;
    app_a.run_stop(&run.id).await;
    let stopped = app_a.wait_run(&run.id, TIMEOUT, |r| r.status == RunStatus::Stopped).await;
    a.hold_runs_after_epochs(false);

    // Metrics & logs cursor paging.
    let m_uri = |q: &str| format!("/api/runs/{}/metrics{q}", run.id);
    let steps = |m: &RunMetrics| m.steps.iter().map(|s| s.step).collect::<Vec<_>>();
    let epochs = |m: &RunMetrics| m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>();
    assert_eq!(steps(&app_a.get(&m_uri("?after_step=1")).await), [2, 3]);
    let thin: RunMetrics = app_a.get(&m_uri("?after_step=0&every=2&after_epoch=1")).await;
    assert_eq!((steps(&thin), epochs(&thin)), (vec![2, 3], vec![]));
    app_a.err_get(&m_uri("?after_step=x"), 400, "invalid_query").await;

    let l_uri = |q: &str| format!("/api/runs/{}/logs{q}", run.id);
    let full: RunLogs = app_a.get(&l_uri("?limit=5000")).await;
    let (mut cursor, mut paged) = (0u64, Vec::new());
    while cursor < full.total {
        let page: RunLogs = app_a.get(&l_uri(&format!("?after={cursor}&limit=2"))).await;
        cursor += page.lines.len() as u64;
        paged.extend(page.lines);
    }
    assert_eq!(paged, full.lines);

    // Upload dataset + checkpoint to server B, verify invalid combinations, then continue training.
    let mut packed = Vec::new();
    folo_data::pack::pack(&folo_data::open(&ds.path).unwrap(), &mut packed).unwrap();
    let ds_b = upload(&app_b, "dataset", "tiny", &packed).await.dataset.unwrap();
    let (_, ckpt) =
        app_a.bytes(&format!("/api/models/m_{}-last/weights", run.id.trim_start_matches("run_"))).await;
    let model = upload(&app_b, "model", "tiny-last", &ckpt).await.model.unwrap();

    let with = |extra| merge(tiny_b(&ds_b.id, 2, 2), extra);
    save_model_at(&t.join("b/models/plain.folo"), "n", &["circle", "square"], 640, 1);
    let plain_id = app_b.model_id("plain").await;
    app_b
        .err_posts(
            "/api/runs",
            &[
                (
                    with(json!({ "checkpoint": model.id, "resume_run_id": run.id })),
                    400,
                    "invalid_body",
                    "cannot be combined",
                ),
                (
                    with(json!({ "checkpoint": model.id, "weights": model.id })),
                    400,
                    "invalid_body",
                    "cannot be combined",
                ),
                (with(json!({ "checkpoint": "m_none" })), 404, "model_not_found", ""),
                (with(json!({ "checkpoint": plain_id })), 422, "invalid_weights", "no training state"),
            ],
        )
        .await;

    let cont: Run = app_b.created("/api/runs", with(json!({ "checkpoint": model.id, "epochs": 5 }))).await;
    assert_eq!((cont.epochs, cont.best), (2, stopped.best));
    let done = app_b.wait_run(&cont.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch, done.step), (RunStatus::Completed, 2, 6));
    assert_eq!(epochs(&app_b.run_metrics(&cont.id).await), [2]);
    assert!(
        app_b
            .run_logs(&cont.id)
            .await
            .lines
            .iter()
            .any(|l| l.message.starts_with("continuing the training state of"))
    );

    let completed_last = format!("m_{}-last", cont.id.trim_start_matches("run_"));
    app_b
        .err_post(
            "/api/runs",
            merge(tiny_b(&ds_b.id, 3, 2), json!({ "checkpoint": completed_last })),
            409,
            "run_not_resumable",
        )
        .await;
}
