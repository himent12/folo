//! `GET /api/models/{id}/weights`: the mock store's generated folo-n files and the real store's `.folo` files
//! (streamed), their validators (ETag, Last-Modified, 304s), the cached f16 export, errors, compression and CORS.

mod common;

use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use common::{Http, empty_req, get_req, req_h, save_model_at};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_server::api::*;
use folo_server::store::{WeightsBody, WeightsFormat};
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use folo_vision::FoloModel;

fn hdr(h: &HeaderMap, name: header::HeaderName) -> &str {
    h.get(&name).unwrap_or_else(|| panic!("no {name}")).to_str().unwrap()
}

async fn get_h(app: &Http, uri: &str, hs: &[(header::HeaderName, &str)]) -> (StatusCode, HeaderMap, Vec<u8>) {
    app.send(req_h("GET", uri, hs, Body::empty())).await
}

async fn check_validators(app: &Http, uri: &str, headers: &HeaderMap, body: &[u8]) -> String {
    assert_eq!(hdr(headers, header::CONTENT_TYPE), "application/octet-stream");
    assert_eq!(hdr(headers, header::CONTENT_LENGTH), body.len().to_string());
    assert_eq!(hdr(headers, header::CACHE_CONTROL), "no-cache");
    let etag = hdr(headers, header::ETAG).to_string();
    assert!(etag.starts_with('"') && etag.ends_with('"') && etag.len() > 2, "{etag}");
    let modified = hdr(headers, header::LAST_MODIFIED).to_string();
    let lm = httpdate::parse_http_date(&modified).unwrap();

    for inm in [etag.clone(), format!("W/{etag}"), format!("\"x\", {etag}"), "*".into()] {
        let (s, h, b) = get_h(app, uri, &[(header::IF_NONE_MATCH, &inm)]).await;
        assert_eq!((s, b.is_empty()), (StatusCode::NOT_MODIFIED, true), "{inm}");
        assert_eq!((hdr(&h, header::ETAG), hdr(&h, header::LAST_MODIFIED)), (etag.as_str(), &*modified));
    }
    let (s, _, b) = get_h(app, uri, &[(header::IF_NONE_MATCH, "\"other\"")]).await;
    assert_eq!((s, b.len()), (StatusCode::OK, body.len()));

    let later = httpdate::fmt_http_date(lm + std::time::Duration::from_secs(60));
    let earlier = httpdate::fmt_http_date(lm - std::time::Duration::from_secs(1));
    for (ims, want) in [
        (&*modified, StatusCode::NOT_MODIFIED),
        (&*later, StatusCode::NOT_MODIFIED),
        (&*earlier, StatusCode::OK),
        ("yesterday", StatusCode::OK),
    ] {
        assert_eq!(get_h(app, uri, &[(header::IF_MODIFIED_SINCE, ims)]).await.0, want);
    }
    let both = [(header::IF_NONE_MATCH, "\"other\""), (header::IF_MODIFIED_SINCE, &*modified)];
    assert_eq!(get_h(app, uri, &both).await.0, StatusCode::OK);

    let (s, h, b) = get_h(app, uri, &[(header::ACCEPT_ENCODING, "gzip")]).await;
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
    let (s, h, _) = get_h(app, uri, &[(header::ORIGIN, "http://localhost:5173")]).await;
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
        let (s, h, b) = get_h(app, uri, &[(header::RANGE, &spec)]).await;
        assert!(s == StatusCode::PARTIAL_CONTENT && b == body[want.clone()], "{spec}");
        assert_eq!(hdr(&h, header::CONTENT_RANGE), format!("bytes {}-{}/{len}", want.start, want.end - 1));
        assert_eq!(hdr(&h, header::CONTENT_LENGTH), want.len().to_string());
        assert_eq!((hdr(&h, header::ETAG), hdr(&h, header::ACCEPT_RANGES)), (etag, "bytes"));
    }
    for spec in [format!("bytes={len}-"), format!("bytes={}-{}", len + 10, len + 20)] {
        let (s, h, _) = get_h(app, uri, &[(header::RANGE, &spec)]).await;
        assert_eq!(
            (s, hdr(&h, header::CONTENT_RANGE)),
            (StatusCode::RANGE_NOT_SATISFIABLE, &*format!("bytes */{len}"))
        );
    }
    for spec in ["bytes=0-1,5-9", "bytes=-500", "items=0-9", "bytes=9-0", "bytes=a-b", "bytes=+1-5"] {
        let (s, _, b) = get_h(app, uri, &[(header::RANGE, spec)]).await;
        assert_eq!((s, b.len()), (StatusCode::OK, len), "{spec}");
    }
    let list = format!("\"x\", {etag}");
    for im in [etag, "*", &list] {
        let (s, _, b) = get_h(app, uri, &[(header::IF_MATCH, im)]).await;
        assert_eq!((s, b.len()), (StatusCode::OK, len), "{im}");
    }
    let (s, _, b) = get_h(app, uri, &[(header::IF_MATCH, etag), (header::RANGE, "bytes=10-19")]).await;
    assert!(s == StatusCode::PARTIAL_CONTENT && b == body[10..20]);
    for other in ["\"other\"", &format!("W/{etag}")] {
        let (s, h, b) = get_h(app, uri, &[(header::IF_MATCH, other), (header::RANGE, "bytes=0-9")]).await;
        assert_eq!((s, b.len(), hdr(&h, header::ETAG)), (StatusCode::PRECONDITION_FAILED, 0, etag));
    }
    let (s, h, b) = app.send(req_h("HEAD", uri, &[(header::RANGE, "bytes=5-14")], Body::empty())).await;
    assert_eq!((s, b.len(), hdr(&h, header::CONTENT_LENGTH)), (StatusCode::PARTIAL_CONTENT, 0, "10"));
}

fn load(bytes: &[u8]) -> ModelFile {
    let file = ModelFile::from_bytes(bytes.to_vec()).unwrap();
    FoloModel::from_file(&file, Purpose::Inference).unwrap();
    file
}

fn is_onnx(b: &[u8]) -> bool {
    b.len() > 1 << 20 && b.windows(6).any(|w| w == b"images")
}

fn f16_cache(home: &Path) -> Vec<String> {
    std::fs::read_dir(home.join("cache/weights")).map_or_else(
        |_| Vec::new(),
        |d| d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect(),
    )
}

#[tokio::test]
async fn mock_weights_are_a_real_folo_n_file() {
    let app = Http::mock_app();
    let model: Model = app.get("/api/models/m_31aa").await;
    let uri = "/api/models/m_31aa/weights";
    let (headers, body) = app.bytes(uri).await;
    let file = load(&body);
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
    let f16 = load(&b16);
    assert_eq!((f16.metadata().dtype, f16.metadata().fused), (FloatDType::F16, true));
    assert!(f16.metadata().classes == model.classes && b16.len() < body.len() / 2 + 64 * 1024);
    assert!(hdr(&h16, header::CONTENT_DISPOSITION).ends_with("-f16.folo\""));
    assert_ne!(check_validators(&app, uri16, &h16, &b16).await, etag);

    let (_, o2o) = app.bytes("/api/models/m_31ab/weights").await;
    assert!(load(&o2o).metadata().config.has_o2o() && !meta.config.has_o2o());

    let mut f16_models = 0;
    for m in app.get::<ModelList>("/api/models").await.models {
        let (_, b) = app.bytes(&format!("/api/models/{}/weights", m.id)).await;
        let meta = load(&b).metadata().clone();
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

    app.err_get("/api/models/m_none/weights", 404, "model_not_found").await;
    for bad in [
        "/api/models/m_31aa/weights?format=tflite",
        "/api/models/m_31aa/weights?format=f16&half=true",
        "/api/models/m_31aa/weights?decode=false",
        "/api/models/m_31aa/weights?format=onnx&half=maybe",
    ] {
        app.err_get(bad, 400, "invalid_query").await;
    }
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

    let (status, headers, body, frames) = app.send_frames(get_req(&uri)).await;
    assert!(status == StatusCode::OK && body == on_disk);
    assert!(frames.len() >= on_disk.len() / (256 * 1024) && frames.iter().all(|&n| n <= 256 * 1024));
    assert_eq!(hdr(&headers, header::CONTENT_DISPOSITION), "attachment; filename=\"pets_n_v2.folo\"");
    let etag = check_validators(&app, &uri, &headers, &body).await;
    check_ranges(&app, &uri, &body, &etag).await;

    let uri16 = format!("{uri}?format=f16");
    let (h16, b16) = app.bytes(&uri16).await;
    assert_eq!(load(&b16).metadata().dtype, FloatDType::F16);
    let cache = f16_cache(&home);
    assert!(cache.len() == 1 && cache[0].starts_with(&format!("{id}.")) && cache[0].ends_with(".f16.folo"));
    let etag16 = check_validators(&app, &uri16, &h16, &b16).await;
    assert_eq!(
        (hdr(&app.bytes(&uri16).await.0, header::ETAG), f16_cache(&home)),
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
    let mut names = f16_cache(&home);
    names.sort();
    assert_eq!(names.len(), 3, "{names:?}");
    let ver = &cache[0][..id.len() + 18];
    for variant in ["f16.folo", "onnx", "decode-half.onnx"] {
        assert!(names.contains(&format!("{ver}{variant}")), "{variant}: {names:?}");
    }
    assert_eq!(hdr(&app.bytes(&urix).await.0, header::ETAG), etagx);

    let held = store.model_weights(&id, WeightsFormat::F16).unwrap();
    save_model_at(&path, "n", &["cat", "dog"], 320, 2);
    let (s, h2, b2) = get_h(&app, &uri, &[(header::IF_NONE_MATCH, &etag)]).await;
    assert!(
        s == StatusCode::OK
            && b2 == std::fs::read(&path).unwrap()
            && b2 != on_disk
            && hdr(&h2, header::ETAG) != etag
    );
    let (s, h16b, b16b) = get_h(&app, &uri16, &[(header::IF_NONE_MATCH, &etag16)]).await;
    assert!(s == StatusCode::OK && hdr(&h16b, header::ETAG) != etag16 && b16b != b16);
    let cache2 = f16_cache(&home);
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
