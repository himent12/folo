//! `/api/datasets` and `/api/models`.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{DatasetList, ExportSpec, Model, OnnxSwitches, RegisterDataset, Split, SyntheticDataset};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::store::{DynamicAxes, ImageData, ImageQuery, IssueQuery, Store, WeightsBody, WeightsFormat};

use super::{
    Path1, St, WEIGHTS_CHUNK, bad_query, blocking, clamp_limit, conditional_response, invalid_body, large,
    sha256_etag,
};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/datasets",
            get(handler!(json | s | Ok(DatasetList { datasets: s.list_datasets()? }))).post(register_dataset),
        )
        .route("/datasets/synthetic", post(handler!(created |s, r: SyntheticDataset| s.create_synthetic(r))))
        .route(
            "/datasets/{id}",
            get(handler!(json | s, id | s.get_dataset(id)))
                .delete(handler!(no_content |s, id, ?p: DeleteParams| delete_dataset(s, id, p))),
        )
        .route(
            "/datasets/{id}/images",
            get(handler!(json |s, id, ?p: ImagesParams| s.list_images(id, &ImageQuery {
                split: p.split, offset: p.offset, limit: clamp_limit(p.limit), class: p.class
            }))),
        )
        .route("/datasets/{id}/issues", get(handler!(json |s, id, ?p: IssuesParams| list_issues(s, id, p))))
        .route(
            "/datasets/{id}/images/{image_id}",
            get(handler!(img | s, id, im, thumb | s.image(id, im, thumb))),
        )
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        .route("/models/{id}/eval", get(model_eval))
        .route("/models/{id}/export", post(handler!(json |s, id, b: ExportModelBody| export_model(s, id, b))))
        .route("/models/{id}/weights", get(model_weights))
}

const HEADER_DATASET_ROLLBACK: HeaderName = HeaderName::from_static("x-folo-dataset-rollback");

async fn register_dataset(State(st): St, ApiJson(req): ApiJson<RegisterDataset>) -> Result<Response> {
    let (ds, rollback) = blocking(&st, move |s| s.register_dataset_tracked(req)).await?;
    let mut res = (StatusCode::CREATED, Json(ds)).into_response();
    if let Some(val) = rollback.and_then(|t| HeaderValue::from_str(&t).ok()) {
        res.headers_mut().insert(HEADER_DATASET_ROLLBACK, val);
    }
    Ok(res)
}

#[derive(Deserialize)]
struct DeleteParams {
    #[serde(default)]
    files: bool,
    rollback: Option<String>,
}

fn delete_dataset(s: &dyn Store, id: &str, p: DeleteParams) -> Result<()> {
    if p.files && p.rollback.is_some() {
        return Err(bad_query("files=true and rollback cannot be combined"));
    }
    if p.rollback.as_deref() == Some("") {
        return Err(bad_query("rollback token must not be empty"));
    }
    match (p.files, p.rollback) {
        (true, _) => s.delete_dataset_files(id),
        (false, Some(token)) => s.delete_dataset_if_unused(id, &token),
        (false, None) => s.delete_dataset(id),
    }
}

#[derive(Deserialize)]
struct ImagesParams {
    split: Option<Split>,
    class: Option<u32>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

#[derive(Deserialize)]
struct IssuesParams {
    kind: Option<String>,
    severity: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

fn list_issues(s: &dyn Store, id: &str, p: IssuesParams) -> Result<folo_api::IssuePage> {
    if let Some(k) = &p.kind
        && !folo_api::ISSUE_KINDS.contains(&k.as_str())
    {
        return Err(bad_query(format!("unknown issue kind '{k}'"))
            .hint(format!("kind is one of {}", folo_api::ISSUE_KINDS.join(", "))));
    }
    let severity = p
        .severity
        .as_deref()
        .map(|s| {
            folo_api::IssueSeverity::parse(s).ok_or_else(|| {
                bad_query(format!("unknown issue severity '{s}'"))
                    .hint("severity is one of error, warning, info")
            })
        })
        .transpose()?;
    s.list_issues(id, &IssueQuery { kind: p.kind, severity, offset: p.offset, limit: clamp_limit(p.limit) })
}

fn image_etag(img: &ImageData) -> String {
    sha256_etag(false, &[img.content_type.as_bytes(), &[0], &img.bytes])
}

pub(crate) async fn serve_image<F>(st: &AppState, headers: &HeaderMap, load: F) -> Result<Response>
where
    F: FnOnce(&dyn Store) -> Result<ImageData> + Send + 'static,
{
    let (img, etag) = blocking(st, move |s| {
        let img = load(s)?;
        let etag = image_etag(&img);
        Ok((img, etag))
    })
    .await?;
    let cache = if img.immutable { "public, max-age=31536000, immutable" } else { "no-cache" };
    Ok(conditional_response(headers, &etag, cache, false, img.content_type, img.bytes))
}

/// `value` as a JSON answer with an `ETag`: hashes what it serializes, so call it on the blocking pool.
fn cached_json(value: &impl Serialize, headers: &HeaderMap) -> Result<Response> {
    let bytes =
        serde_json::to_vec(value).map_err(|e| Error::internal(format!("serializing JSON response: {e}")))?;
    let etag = sha256_etag(true, &[&bytes]);
    Ok(large::mark(conditional_response(headers, &etag, "no-cache", true, "application/json", bytes)))
}

#[derive(Serialize)]
struct ModelWithArch<'a> {
    #[serde(flatten)]
    model: &'a Model,
    arch_name: &'a str,
}

#[derive(Serialize)]
struct ModelListWithArch<'a> {
    models: Vec<ModelWithArch<'a>>,
}

async fn list_models(State(st): St, headers: HeaderMap) -> Result<Response> {
    blocking(&st, move |s| {
        let entries = s.list_models_with_arch()?;
        let models = entries.iter().map(|(model, arch_name)| ModelWithArch { model, arch_name }).collect();
        cached_json(&ModelListWithArch { models }, &headers)
    })
    .await
}

async fn get_model(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    blocking(&st, move |s| {
        let (model, arch) = s.get_model_with_arch(&id)?;
        let mut res = cached_json(&ModelWithArch { model: &model, arch_name: &arch }, &headers)?;
        if let Ok(val) = HeaderValue::from_str(&arch) {
            res.headers_mut().insert(HeaderName::from_static("x-folo-arch"), val);
        }
        Ok(res)
    })
    .await
}

async fn model_eval(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    blocking(&st, move |s| cached_json(&s.model_eval(&id)?, &headers)).await
}

#[derive(Deserialize)]
struct ExportModelBody {
    #[serde(flatten)]
    base: ExportSpec,
    dynamic_batch: Option<bool>,
    dynamic_hw: Option<bool>,
}

fn export_model(s: &dyn Store, id: &str, body: ExportModelBody) -> Result<folo_api::ExportResult> {
    let spec = body.base;
    if spec.format != folo_api::ExportFormat::Onnx
        && (body.dynamic_batch.is_some() || body.dynamic_hw.is_some())
    {
        return Err(invalid_body("dynamic_batch and dynamic_hw only apply to format `onnx`"));
    }
    if spec.onnx.dynamic && (body.dynamic_batch == Some(false) || body.dynamic_hw == Some(false)) {
        return Err(invalid_body(
            "`dynamic: true` cannot be combined with `dynamic_batch: false` or `dynamic_hw: false`",
        ));
    }
    let axes = DynamicAxes {
        batch: spec.onnx.dynamic || body.dynamic_batch.unwrap_or(false),
        hw: spec.onnx.dynamic || body.dynamic_hw.unwrap_or(false),
    };
    s.export_model_with_axes(id, spec, axes)
}

#[derive(Deserialize)]
struct WeightsParams {
    format: Option<String>,
    decode: Option<bool>,
    dynamic: Option<bool>,
    half: Option<bool>,
}

fn not_modified(headers: &HeaderMap, etag: &str, modified: std::time::SystemTime) -> bool {
    if let Some(m) = crate::web::if_none_match(headers, etag) {
        return m;
    }
    let mut ims = headers.get_all(header::IF_MODIFIED_SINCE).iter();
    let (Some(v), None) = (ims.next(), ims.next()) else { return false };
    let Some(since) = v.to_str().ok().and_then(|v| httpdate::parse_http_date(v).ok()) else { return false };
    let secs = |t: std::time::SystemTime| t.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    secs(modified) <= secs(since)
}

enum ByteRange {
    Whole,
    Part(std::ops::Range<u64>),
    Unsatisfiable,
}

fn byte_range(headers: &HeaderMap, len: u64) -> ByteRange {
    let digits = |s: &str| {
        let s = s.trim();
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<u64>().ok()).flatten()
    };
    let mut values = headers.get_all(header::RANGE).iter();
    let (Some(v), None) = (values.next(), values.next()) else { return ByteRange::Whole };
    let Some((first, last)) =
        v.to_str().ok().and_then(|v| v.trim().strip_prefix("bytes=")).and_then(|s| s.split_once('-'))
    else {
        return ByteRange::Whole;
    };
    let Some(first) = digits(first) else { return ByteRange::Whole };
    let end = match last.trim() {
        "" => len,
        last => match digits(last) {
            Some(last) if last >= first => last.saturating_add(1).min(len),
            _ => return ByteRange::Whole,
        },
    };
    if first >= len { ByteRange::Unsatisfiable } else { ByteRange::Part(first..end) }
}

async fn model_weights(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<WeightsParams>,
    headers: HeaderMap,
) -> Result<Response> {
    let switches = OnnxSwitches {
        decode: p.decode.unwrap_or(false),
        dynamic: p.dynamic.unwrap_or(false),
        half: p.half.unwrap_or(false),
    };
    let format = match p.format.as_deref() {
        None | Some("") => WeightsFormat::Stored,
        Some("f16") => WeightsFormat::F16,
        Some("onnx") => WeightsFormat::Onnx(switches),
        Some(f) => {
            return Err(bad_query(format!("unknown format '{f}'"))
                .hint("format is f16 or onnx, or leave it out for the stored file"));
        }
    };
    if !matches!(format, WeightsFormat::Onnx(_))
        && (p.decode.is_some() || p.dynamic.is_some() || p.half.is_some())
    {
        return Err(bad_query("decode, dynamic and half only apply to format=onnx")
            .hint("format=f16 is already the half-precision .folo file; leave the switches out"));
    }
    serve_weights(&headers, blocking(&st, move |s| s.model_weights(&id, format)).await?).await
}

pub(crate) async fn serve_weights(headers: &HeaderMap, w: crate::store::Weights) -> Result<Response> {
    let etag = HeaderValue::from_str(&w.etag).map_err(|e| Error::internal(format!("bad ETag: {e}")))?;
    let validators = [
        (header::ETAG, etag),
        (header::LAST_MODIFIED, HeaderValue::from_str(&httpdate::fmt_http_date(w.modified)).expect("ASCII")),
        (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (header::ACCEPT_RANGES, HeaderValue::from_static("bytes")),
    ];
    if !crate::web::if_match(headers, &w.etag) {
        return Ok((StatusCode::PRECONDITION_FAILED, validators).into_response());
    }
    if not_modified(headers, &w.etag, w.modified) {
        return Ok((StatusCode::NOT_MODIFIED, validators).into_response());
    }
    let (status, range) = match byte_range(headers, w.len) {
        ByteRange::Whole => (StatusCode::OK, 0..w.len),
        ByteRange::Part(r) => (StatusCode::PARTIAL_CONTENT, r),
        ByteRange::Unsatisfiable => {
            let all = HeaderValue::from_str(&format!("bytes */{}", w.len)).expect("ASCII");
            return Ok((StatusCode::RANGE_NOT_SATISFIABLE, validators, [(header::CONTENT_RANGE, all)])
                .into_response());
        }
    };
    let len = range.end - range.start;
    let body = match w.body {
        WeightsBody::Bytes(b) => Body::from(b.slice(range.start as usize..range.end as usize)),
        WeightsBody::File(f) => {
            let mut file = tokio::fs::File::from_std(f);
            if range.start > 0 {
                tokio::io::AsyncSeekExt::seek(&mut file, std::io::SeekFrom::Start(range.start))
                    .await
                    .map_err(|e| Error::internal(format!("seeking in {}: {e}", w.file_name)))?;
            }
            Body::from_stream(tokio_util::io::ReaderStream::with_capacity(
                tokio::io::AsyncReadExt::take(file, len),
                WEIGHTS_CHUNK,
            ))
        }
    };
    let disp =
        HeaderValue::from_str(&format!("attachment; filename=\"{}\"", w.file_name)).expect("sanitised name");
    let mut res = (
        status,
        validators,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream")),
            (header::CONTENT_LENGTH, HeaderValue::from(len)),
            (header::CONTENT_DISPOSITION, disp),
        ],
        body,
    )
        .into_response();
    if status == StatusCode::PARTIAL_CONTENT {
        let part = format!("bytes {}-{}/{}", range.start, range.end - 1, w.len);
        res.headers_mut().insert(header::CONTENT_RANGE, HeaderValue::from_str(&part).expect("ASCII"));
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::test_util::body_bytes;

    #[test]
    fn etag_is_strong_and_tracks_bytes_and_content_type() {
        let sample = |ct, b: &[u8], imm| ImageData { content_type: ct, bytes: b.to_vec(), immutable: imm };
        let a = image_etag(&sample("image/jpeg", b"hello", false));
        assert!(a.starts_with('"') && a.ends_with('"') && !a.starts_with("W/") && a.len() == 34, "{a}");
        assert_eq!(a, image_etag(&sample("image/jpeg", b"hello", true)));
        assert_ne!(a, image_etag(&sample("image/jpeg", b"world", false)));
        assert_ne!(a, image_etag(&sample("image/png", b"hello", false)));
    }

    #[tokio::test]
    async fn json_etag_and_cached_json_set_weak_etag_and_vary() {
        let a = sha256_etag(true, &[br#"{"models":[]}"#]);
        assert!(a.starts_with("W/\"") && a.ends_with('"') && a.len() == 36, "{a}");
        assert_eq!(a, sha256_etag(true, &[br#"{"models":[]}"#]));
        assert_ne!(a, sha256_etag(true, &[br#"{"models":[1]}"#]));

        let payload = serde_json::json!({ "models": [{ "id": "m_1" }] });
        let res = cached_json(&payload, &HeaderMap::new()).unwrap();
        assert_eq!(
            (res.status(), res.headers()[header::VARY].to_str().unwrap()),
            (StatusCode::OK, "accept-encoding")
        );
        assert!(res.headers()[header::ETAG].to_str().unwrap().starts_with("W/\""));
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&body_bytes(res).await).unwrap(), payload);
    }
}
