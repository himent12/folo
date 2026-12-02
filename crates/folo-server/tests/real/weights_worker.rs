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
    assert_eq!(hdr(headers, header::CONTENT_TYPE), "application/octet-stream");
    assert_eq!(hdr(headers, header::CONTENT_LENGTH), body.len().to_string());
    assert_eq!(hdr(headers, header::CACHE_CONTROL), "no-cache");
    let etag = hdr(headers, header::ETAG).to_string();
    assert!(etag.starts_with('"') && etag.ends_with('"') && etag.len() > 2, "{etag}");
    let modified = hdr(headers, header::LAST_MODIFIED).to_string();
    let lm = httpdate::parse_http_date(&modified).unwrap();

    for inm in [etag.clone(), format!("W/{etag}"), format!("\"x\", {etag}"), "*".into()] {
        let (s, h, b) = app.send_get_h(uri, &[(header::IF_NONE_MATCH, &inm)]).await;
        assert_eq!((s, b.is_empty()), (StatusCode::NOT_MODIFIED, true), "{inm}");
        assert_eq!((hdr(&h, header::ETAG), hdr(&h, header::LAST_MODIFIED)), (etag.as_str(), &*modified));
    }
    let (s, _, b) = app.send_get_h(uri, &[(header::IF_NONE_MATCH, "\"other\"")]).await;
    assert_eq!((s, b.len()), (StatusCode::OK, body.len()));

    let later = httpdate::fmt_http_date(lm + std::time::Duration::from_secs(60));
    let earlier = httpdate::fmt_http_date(lm - std::time::Duration::from_secs(1));
    for (ims, want) in [
        (&*modified, StatusCode::NOT_MODIFIED),
        (&*later, StatusCode::NOT_MODIFIED),
        (&*earlier, StatusCode::OK),
        ("yesterday", StatusCode::OK),
    ] {
        assert_eq!(app.send_get_h(uri, &[(header::IF_MODIFIED_SINCE, ims)]).await.0, want);
    }
    let both = [(header::IF_NONE_MATCH, "\"other\""), (header::IF_MODIFIED_SINCE, &*modified)];
    assert_eq!(app.send_get_h(uri, &both).await.0, StatusCode::OK);

    let (s, h, b) = app.send_get_h(uri, &[(header::ACCEPT_ENCODING, "gzip")]).await;
    assert!(s == StatusCode::OK && h.get(header::CONTENT_ENCODING).is_none());
    assert_eq!((hdr(&h, header::ETAG), b.as_slice()), (etag.as_str(), body));

    let (s, h, b) = app.send(empty_req("HEAD", uri)).await;
    assert_eq!((s, b.len(), hdr(&h, header::ETAG)), (StatusCode::OK, 0, etag.as_str()));
    assert_eq!(hdr(&h, header::CONTENT_LENGTH), body.len().to_string());

    let preflight = req_h(
        "OPTIONS",
        uri,
        &[
            (header::ORIGIN, "http://localhost:5173"),
            (header::ACCESS_CONTROL_REQUEST_METHOD, "HEAD"),
            (header::ACCESS_CONTROL_REQUEST_HEADERS, "if-none-match"),
        ],
        Body::empty(),
    );
    let (s, h, _) = app.send(preflight).await;
    assert!(s.is_success() && hdr(&h, header::ACCESS_CONTROL_ALLOW_ORIGIN) == "http://localhost:5173");
    assert!(hdr(&h, header::ACCESS_CONTROL_ALLOW_METHODS).contains("HEAD"));
    let (s, h, _) = app.send_get_h(uri, &[(header::ORIGIN, "http://localhost:5173")]).await;
    let exposed = hdr(&h, header::ACCESS_CONTROL_EXPOSE_HEADERS).to_ascii_lowercase();
    assert!(s == StatusCode::OK && hdr(&h, header::ACCESS_CONTROL_ALLOW_ORIGIN) == "http://localhost:5173");
    assert!(exposed.contains("etag") && exposed.contains("content-disposition"));
    etag
}

async fn check_ranges(app: &Http, uri: &str, body: &[u8], etag: &str) {
    let len = body.len();
    for (spec, want) in [
        ("bytes=0-9".into(), 0..10),
        (format!("bytes=1000-{}", 1000 + 4095), 1000..5096),
        (format!("bytes={}-{}", len - 7, len - 1), len - 7..len),
        (format!("bytes={}-", len - 300), len - 300..len),
        (format!("bytes={}-{}", len - 5, len + 100), len - 5..len),
        ("bytes=0-".into(), 0..len),
    ] {
        let (s, h, b) = app.send_get_h(uri, &[(header::RANGE, &spec)]).await;
        assert!(s == StatusCode::PARTIAL_CONTENT && b == body[want.clone()], "{spec}");
        assert_eq!(hdr(&h, header::CONTENT_RANGE), format!("bytes {}-{}/{len}", want.start, want.end - 1));
        assert_eq!(hdr(&h, header::CONTENT_LENGTH), want.len().to_string());
        assert_eq!((hdr(&h, header::ETAG), hdr(&h, header::ACCEPT_RANGES)), (etag, "bytes"));
    }
    for spec in [format!("bytes={len}-"), format!("bytes={}-{}", len + 10, len + 20)] {
        let (s, h, _) = app.send_get_h(uri, &[(header::RANGE, &spec)]).await;
        assert_eq!(
            (s, hdr(&h, header::CONTENT_RANGE)),
            (StatusCode::RANGE_NOT_SATISFIABLE, &*format!("bytes */{len}"))
        );
    }
    for spec in ["bytes=0-1,5-9", "bytes=-500", "items=0-9", "bytes=9-0", "bytes=a-b", "bytes=+1-5"] {
        let (s, _, b) = app.send_get_h(uri, &[(header::RANGE, spec)]).await;
        assert_eq!((s, b.len()), (StatusCode::OK, len), "{spec}");
    }
    let list = format!("\"x\", {etag}");
    for im in [etag, "*", &list] {
        let (s, _, b) = app.send_get_h(uri, &[(header::IF_MATCH, im)]).await;
        assert_eq!((s, b.len()), (StatusCode::OK, len), "{im}");
    }
    let (s, _, b) = app.send_get_h(uri, &[(header::IF_MATCH, etag), (header::RANGE, "bytes=10-19")]).await;
    assert!(s == StatusCode::PARTIAL_CONTENT && b == body[10..20]);
    for other in ["\"other\"", &format!("W/{etag}")] {
        let (s, h, b) = app.send_get_h(uri, &[(header::IF_MATCH, other), (header::RANGE, "bytes=0-9")]).await;
        assert_eq!((s, b.len(), hdr(&h, header::ETAG)), (StatusCode::PRECONDITION_FAILED, 0, etag));
    }
    let (s, h, b) = app.send(req_h("HEAD", uri, &[(header::RANGE, "bytes=5-14")], Body::empty())).await;
    assert_eq!((s, b.len(), hdr(&h, header::CONTENT_LENGTH)), (StatusCode::PARTIAL_CONTENT, 0, "10"));
}

fn load_model(bytes: &[u8]) -> ModelFile {
    let file = ModelFile::from_bytes(bytes.to_vec()).unwrap();
    FoloModel::from_file(&file, Purpose::Inference).unwrap();
    file
}

fn is_onnx(b: &[u8]) -> bool {
    b.len() > 1 << 20 && b.windows(6).any(|w| w == b"images")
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
async fn mock_weights_are_a_real_folo_n_file() {
    let app = Http::mock_app();
    let model: Model = app.get("/api/models/m_31aa").await;
    let uri = "/api/models/m_31aa/weights";
    let (headers, body) = app.bytes(uri).await;
    let file = load_model(&body);
    let meta = file.metadata();
    assert_eq!((meta.arch.as_str(), meta.dtype, meta.imgsz), ("folo-n", FloatDType::F32, model.imgsz));
    assert_eq!(
        (&meta.classes, hdr(&headers, header::CONTENT_DISPOSITION)),
        (&model.classes, &*format!("attachment; filename=\"{}.folo\"", model.name))
    );
    let etag = check_validators(&app, uri, &headers, &body).await;
    check_ranges(&app, uri, &body, &etag).await;

    let (h2, b2) = Http::mock_app().bytes(uri).await;
    assert_eq!((hdr(&h2, header::ETAG), &b2), (etag.as_str(), &body));

    let uri16 = "/api/models/m_31aa/weights?format=f16";
    let (h16, b16) = app.bytes(uri16).await;
    let f16 = load_model(&b16);
    assert_eq!((f16.metadata().dtype, f16.metadata().fused), (FloatDType::F16, true));
    assert!(f16.metadata().classes == model.classes && b16.len() < body.len() / 2 + 64 * 1024);
    assert!(hdr(&h16, header::CONTENT_DISPOSITION).ends_with("-f16.folo\""));
    assert_ne!(check_validators(&app, uri16, &h16, &b16).await, etag);

    let (_, o2o) = app.bytes("/api/models/m_31ab/weights").await;
    assert!(load_model(&o2o).metadata().config.has_o2o() && !meta.config.has_o2o());

    let mut f16_models = 0;
    for m in app.get::<ModelList>("/api/models").await.models {
        let (_, b) = app.bytes(&format!("/api/models/{}/weights", m.id)).await;
        let meta = load_model(&b).metadata().clone();
        let dtype = if meta.dtype == FloatDType::F16 { ModelPrecision::F16 } else { ModelPrecision::F32 };
        assert_eq!((m.precision, m.fused), (Some(dtype), Some(meta.fused)), "{}", m.id);
        f16_models += usize::from(dtype == ModelPrecision::F16);
    }
    assert_eq!(f16_models, 1);

    let urionnx = "/api/models/m_31aa/weights?format=onnx";
    let (hx, bx) = app.bytes(urionnx).await;
    assert!(is_onnx(&bx));
    assert_eq!(
        hdr(&hx, header::CONTENT_DISPOSITION),
        format!("attachment; filename=\"{}.onnx\"", model.name)
    );
    let etagx = check_validators(&app, urionnx, &hx, &bx).await;
    let (hh, bh) = app.bytes("/api/models/m_31aa/weights?format=onnx&half=true&decode=true").await;
    assert!(is_onnx(&bh) && bh.len() < bx.len() && hdr(&hh, header::ETAG) != etagx);
    assert!(hdr(&hh, header::CONTENT_DISPOSITION).ends_with("-decoded-f16.onnx\""));
    let (hd, _) = app.bytes("/api/models/m_31aa/weights?format=onnx&decode=true").await;
    assert_eq!(
        hdr(&hd, header::CONTENT_DISPOSITION),
        format!("attachment; filename=\"{}-decoded.onnx\"", model.name)
    );
    let (h53, b53) = app.bytes("/api/models/m_53d2/weights?format=onnx").await;
    assert!(is_onnx(&b53) && hdr(&h53, header::CONTENT_DISPOSITION).ends_with(".onnx\""));

    app.err_gets(&[
        ("/api/models/m_none/weights", 404, "model_not_found"),
        ("/api/models/m_31aa/weights?format=tflite", 400, "invalid_query"),
        ("/api/models/m_31aa/weights?format=f16&half=true", 400, "invalid_query"),
        ("/api/models/m_31aa/weights?decode=false", 400, "invalid_query"),
        ("/api/models/m_31aa/weights?format=onnx&half=maybe", 400, "invalid_query"),
    ])
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn real_weights_stream_with_validators_and_a_cached_f16_export() {
    let t = TestDir::new("weights-real");
    let home = t.join("home");
    let path = home.join("models/zoo/pets n+v2.folo");
    save_model_at(&path, "n", &["cat", "dog"], 320, 1);
    let on_disk = std::fs::read(&path).unwrap();
    assert!(on_disk.len() > 8 << 20);

    let store = Arc::new(RealStore::open(home.clone()).device("cpu"));
    let app = Http::from_store(store.clone());
    let id = app.get::<ModelList>("/api/models").await.models[0].id.clone();
    let uri = format!("/api/models/{id}/weights");
    let cache_dir = home.join("cache/weights");

    let (status, headers, body, frames) = app.send_frames(get_req(&uri)).await;
    assert!(status == StatusCode::OK && body == on_disk);
    assert!(frames.len() >= on_disk.len() / (256 * 1024) && frames.iter().all(|&n| n <= 256 * 1024));
    assert_eq!(hdr(&headers, header::CONTENT_DISPOSITION), "attachment; filename=\"pets_n_v2.folo\"");
    let etag = check_validators(&app, &uri, &headers, &body).await;
    check_ranges(&app, &uri, &body, &etag).await;

    let uri16 = format!("{uri}?format=f16");
    let (h16, b16) = app.bytes(&uri16).await;
    assert_eq!(load_model(&b16).metadata().dtype, FloatDType::F16);
    let cache = dir_names(&cache_dir);
    assert!(cache.len() == 1 && cache[0].starts_with(&format!("{id}.")) && cache[0].ends_with(".f16.folo"));
    let etag16 = check_validators(&app, &uri16, &h16, &b16).await;
    assert_eq!(
        (hdr(&app.bytes(&uri16).await.0, header::ETAG), dir_names(&cache_dir)),
        (etag16.as_str(), cache.clone())
    );

    let urix = format!("{uri}?format=onnx");
    let (hx, bx) = app.bytes(&urix).await;
    assert!(
        is_onnx(&bx) && hdr(&hx, header::CONTENT_DISPOSITION) == "attachment; filename=\"pets_n_v2.onnx\""
    );
    let etagx = check_validators(&app, &urix, &hx, &bx).await;
    let (hh, bh) = app.bytes(&format!("{urix}&decode=true&half=true")).await;
    assert!(is_onnx(&bh) && bh.len() < bx.len() && bh != bx);
    assert_eq!(hdr(&hh, header::CONTENT_DISPOSITION), "attachment; filename=\"pets_n_v2-decoded-f16.onnx\"");
    let names = dir_names(&cache_dir);
    assert_eq!(names.len(), 3, "{names:?}");
    let ver = &cache[0][..id.len() + 18];
    for variant in ["f16.folo", "onnx", "decode-half.onnx"] {
        assert!(names.contains(&format!("{ver}{variant}")), "{variant}: {names:?}");
    }
    assert_eq!(hdr(&app.bytes(&urix).await.0, header::ETAG), etagx);

    let held = store.model_weights(&id, WeightsFormat::F16).unwrap();
    save_model_at(&path, "n", &["cat", "dog"], 320, 2);
    let (s, h2, b2) = app.send_get_h(&uri, &[(header::IF_NONE_MATCH, &etag)]).await;
    assert!(
        s == StatusCode::OK
            && b2 == std::fs::read(&path).unwrap()
            && b2 != on_disk
            && hdr(&h2, header::ETAG) != etag
    );
    let (s, h16b, b16b) = app.send_get_h(&uri16, &[(header::IF_NONE_MATCH, &etag16)]).await;
    assert!(s == StatusCode::OK && hdr(&h16b, header::ETAG) != etag16 && b16b != b16);
    let cache2 = dir_names(&cache_dir);
    assert!(cache2.len() == 1 && cache2 != cache);
    let WeightsBody::File(mut f) = held.body else { panic!("real weights are files") };
    let mut old = Vec::new();
    std::io::Read::read_to_end(&mut f, &mut old).unwrap();
    assert!(old == b16 && held.etag == etag16);

    std::fs::remove_file(&path).unwrap();
    for missing in [&uri, &uri16, &urix, &"/api/models/m_none/weights?format=f16".into()] {
        app.err_get(missing, 404, "model_not_found").await;
    }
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
    assert_eq!((stopped.epoch, stopped.steps_per_epoch), (1, 3));

    let m_uri = |q: &str| format!("/api/runs/{}/metrics{q}", run.id);
    let steps = |m: &RunMetrics| m.steps.iter().map(|s| s.step).collect::<Vec<_>>();
    let epochs = |m: &RunMetrics| m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>();
    let all = app_a.run_metrics(&run.id).await;
    assert_eq!((steps(&all), epochs(&all)), (vec![1, 2, 3], vec![1]));
    assert_eq!(steps(&app_a.get(&m_uri("?after_step=1")).await), [2, 3]);
    assert!(steps(&app_a.get(&m_uri("?after_step=3")).await).is_empty());
    let thin: RunMetrics = app_a.get(&m_uri("?after_step=0&every=2&after_epoch=1")).await;
    assert_eq!((steps(&thin), epochs(&thin)), (vec![2, 3], vec![]));
    assert_eq!(epochs(&app_a.get(&m_uri("?after_epoch=0")).await), [1]);
    app_a.err_get(&m_uri("?after_step=x"), 400, "invalid_query").await;

    let l_uri = |q: &str| format!("/api/runs/{}/logs{q}", run.id);
    let full: RunLogs = app_a.get(&l_uri("?limit=5000")).await;
    let total = full.total;
    assert!(total >= 4 && total == full.lines.len() as u64);
    let none: RunLogs = app_a.get(&l_uri(&format!("?after={total}"))).await;
    assert_eq!((none.lines.len(), none.total), (0, total));
    let two: RunLogs = app_a.get(&l_uri(&format!("?after={}", total - 2))).await;
    assert_eq!(two.lines, full.lines[full.lines.len() - 2..]);
    let first: RunLogs = app_a.get(&l_uri("?after=0&limit=3")).await;
    assert_eq!((first.lines.as_slice(), first.total), (&full.lines[..3], total));
    let (mut cursor, mut paged) = (0u64, Vec::new());
    while cursor < total {
        let page: RunLogs = app_a.get(&l_uri(&format!("?after={cursor}&limit=1"))).await;
        assert_eq!((page.total, page.lines.len()), (total, 1));
        cursor += 1;
        paged.extend(page.lines);
    }
    assert_eq!(paged, full.lines);
    assert!(app_a.get::<RunLogs>(&l_uri(&format!("?after={}", total + 10))).await.lines.is_empty());
    let tail: RunLogs = app_a.get(&l_uri("?limit=2")).await;
    assert_eq!((tail.lines.as_slice(), tail.total), (two.lines.as_slice(), total));

    let src = folo_data::open(&ds.path).unwrap();
    let mut packed = Vec::new();
    folo_data::pack::pack(&src, &mut packed).unwrap();
    let ds_b = upload(&app_b, "dataset", "tiny", &packed).await.dataset.unwrap();
    let (_, ckpt) =
        app_a.bytes(&format!("/api/models/m_{}-last/weights", run.id.trim_start_matches("run_"))).await;
    let model = upload(&app_b, "model", "tiny-last", &ckpt).await.model.unwrap();

    let with = |extra| merge(tiny_b(&ds_b.id, 2, 2), extra);
    save_model_at(&t.join("b/models/plain.folo"), "n", &["circle", "square"], 640, 1);
    let plain_id = app_b
        .get::<ModelList>("/api/models")
        .await
        .models
        .into_iter()
        .find(|x| x.name == "plain")
        .unwrap()
        .id;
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
                (with(json!({ "checkpoint": 7 })), 422, "invalid_body", ""),
                (with(json!({ "checkpoint": plain_id })), 422, "invalid_weights", "no training state"),
            ],
        )
        .await;
    assert!(app_b.get::<RunList>("/api/runs").await.runs.is_empty());

    let cont: Run = app_b.created("/api/runs", with(json!({ "checkpoint": model.id, "epochs": 5 }))).await;
    assert_eq!((cont.status, cont.epochs, cont.best), (RunStatus::Queued, 2, stopped.best));
    let dir = t.join("b/runs").join(&cont.id);
    let done = app_b.wait_run(&cont.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch, done.epochs, done.step), (RunStatus::Completed, 2, 2, 6));
    let m = app_b.run_metrics(&cont.id).await;
    assert_eq!((steps(&m), epochs(&m)), (vec![4, 5, 6], vec![2]));
    let ckpt_best =
        folo_nn::io::ModelFile::open(dir.join("weights/last.folo")).unwrap().checkpoint().unwrap().best;
    let done_best = done.best.expect("completed run has best");
    assert_eq!(done_best.epoch, (ckpt_best.epoch + 1) as u32);
    if let Some(prev) = stopped.best
        && m.epochs[0].val.map50_95 <= prev.map50_95
    {
        assert_eq!(done_best.epoch, prev.epoch);
    }
    let log = app_b.run_logs(&cont.id).await;
    assert!(log.lines.iter().any(|l| l.message.starts_with("continuing the training state of")));
    assert!(done.model_id.is_some() && std::fs::read(dir.join("weights/last.folo")).unwrap() != ckpt);

    let completed_last = format!("m_{}-last", cont.id.trim_start_matches("run_"));
    for ep in [2, 3] {
        let body = merge(tiny_b(&ds_b.id, ep, 2), json!({ "checkpoint": completed_last }));
        let e = app_b.err_post("/api/runs", body, 409, "run_not_resumable").await;
        assert!(
            e.message.contains("already completed")
                && e.hint.as_deref().is_some_and(|h| h.contains("weights"))
        );
    }
    assert_eq!(app_b.get::<RunList>("/api/runs").await.runs.len(), 1);
}

#[tokio::test]
async fn the_mock_has_cursors_but_no_checkpoints() {
    let app = Http::mock_app();
    let all = app.run_metrics("run_1a01").await;
    let after_step = all.steps[all.steps.len() - 5].step;
    let some: RunMetrics =
        app.get(&format!("/api/runs/run_1a01/metrics?after_step={after_step}&after_epoch=2")).await;
    assert_eq!(
        (some.steps.as_slice(), some.epochs.as_slice()),
        (&all.steps[all.steps.len() - 4..], &all.epochs[2..])
    );
    let full: RunLogs = app.get("/api/runs/run_1a01/logs?limit=5000").await;
    assert!(full.total > 2 && full.total == full.lines.len() as u64);
    let rest: RunLogs = app.get(&format!("/api/runs/run_1a01/logs?after={}", full.total - 1)).await;
    assert_eq!((rest.lines.as_slice(), rest.total), (&full.lines[full.lines.len() - 1..], full.total));
    app.err_post(
        "/api/runs",
        json!({ "dataset_id": "ds_5a1e", "checkpoint": "m_31aa" }),
        501,
        "not_implemented",
    )
    .await;
}
