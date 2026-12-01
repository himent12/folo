//! `/api/models` and `/api/val`: models, their evaluation and export, and weights downloads (conditional and
//! range requests).

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{ExportResult, ExportSpec, Model, OnnxSwitches, ValReport, ValRequest};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::store::{
    DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU, DEFAULT_VAL_DIAG_WORST,
    DynamicAxes, ThresholdCalibration, ValDiagConfig, ValDiagnostics, WeightsBody, WeightsFormat,
};

use super::{
    Path1, St, WEIGHTS_CHUNK, bad_query, blocking, conditional_response, invalid_body, json, sha256_etag,
};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        .route("/models/{id}/eval", get(model_eval))
        .route("/models/{id}/export", post(export_model))
        .route("/models/{id}/weights", get(model_weights))
        .route("/val", post(val))
}

fn cached_json(value: &impl Serialize, headers: &HeaderMap) -> Result<Response> {
    let bytes =
        serde_json::to_vec(value).map_err(|e| Error::internal(format!("serializing JSON response: {e}")))?;
    let etag = sha256_etag(true, &[&bytes]);
    Ok(conditional_response(headers, &etag, "no-cache", true, "application/json", bytes))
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
    let entries = blocking(&st, |s| s.list_models_with_arch()).await?;
    let models = entries.iter().map(|(model, arch_name)| ModelWithArch { model, arch_name }).collect();
    cached_json(&ModelListWithArch { models }, &headers)
}

async fn get_model(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    let (model, arch) = blocking(&st, move |s| s.get_model_with_arch(&id)).await?;
    let mut res = cached_json(&ModelWithArch { model: &model, arch_name: &arch }, &headers)?;
    if let Ok(val) = HeaderValue::from_str(&arch) {
        res.headers_mut().insert(HeaderName::from_static("x-folo-arch"), val);
    }
    Ok(res)
}

async fn model_eval(State(st): St, ApiPath(id): Path1, headers: HeaderMap) -> Result<Response> {
    let eval = blocking(&st, move |s| s.model_eval(&id)).await?;
    cached_json(&eval, &headers)
}

#[derive(Deserialize)]
struct ExportModelBody {
    #[serde(flatten)]
    base: ExportSpec,
    #[serde(default)]
    dynamic_batch: Option<bool>,
    #[serde(default)]
    dynamic_hw: Option<bool>,
}

async fn export_model(
    State(st): St,
    ApiPath(id): Path1,
    ApiJson(body): ApiJson<ExportModelBody>,
) -> Result<Json<ExportResult>> {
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
    json(&st, move |s| s.export_model_with_axes(&id, spec, axes)).await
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
    let w = blocking(&st, move |s| s.model_weights(&id, format)).await?;
    let etag = HeaderValue::from_str(&w.etag).map_err(|e| Error::internal(format!("bad ETag: {e}")))?;
    let validators = [
        (header::ETAG, etag),
        (header::LAST_MODIFIED, HeaderValue::from_str(&httpdate::fmt_http_date(w.modified)).expect("ASCII")),
        (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (header::ACCEPT_RANGES, HeaderValue::from_static("bytes")),
    ];
    if !crate::web::if_match(&headers, &w.etag) {
        return Ok((StatusCode::PRECONDITION_FAILED, validators).into_response());
    }
    if not_modified(&headers, &w.etag, w.modified) {
        return Ok((StatusCode::NOT_MODIFIED, validators).into_response());
    }
    let (status, range) = match byte_range(&headers, w.len) {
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
            let file = tokio::io::AsyncReadExt::take(file, len);
            Body::from_stream(tokio_util::io::ReaderStream::with_capacity(file, WEIGHTS_CHUNK))
        }
    };
    let disposition = format!("attachment; filename=\"{}\"", w.file_name);
    let mut res = (
        status,
        validators,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream")),
            (header::CONTENT_LENGTH, HeaderValue::from(len)),
            (header::CONTENT_DISPOSITION, HeaderValue::from_str(&disposition).expect("sanitised name")),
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

#[derive(Deserialize)]
struct ValBody {
    #[serde(flatten)]
    base: ValRequest,
    #[serde(default)]
    diagnostics: bool,
    #[serde(default)]
    worst: Option<usize>,
    #[serde(default)]
    diag_conf: Option<f32>,
    #[serde(default)]
    diag_tp_iou: Option<f32>,
    #[serde(default)]
    diag_bg_iou: Option<f32>,
}

#[derive(Serialize)]
struct ValResponse {
    #[serde(flatten)]
    report: ValReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    diagnostics: Option<ValDiagnostics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thresholds: Option<ThresholdCalibration>,
}

async fn val(State(st): St, ApiJson(body): ApiJson<ValBody>) -> Result<Json<ValResponse>> {
    let enabled = body.diagnostics || body.worst.is_some();
    if !enabled && (body.diag_conf.is_some() || body.diag_tp_iou.is_some() || body.diag_bg_iou.is_some()) {
        return Err(invalid_body(
            "diag_conf, diag_tp_iou and diag_bg_iou require diagnostics: true or worst",
        ));
    }
    let diag = enabled.then(|| ValDiagConfig {
        worst: body.worst.unwrap_or(DEFAULT_VAL_DIAG_WORST),
        conf: body.diag_conf.unwrap_or(DEFAULT_VAL_DIAG_CONF),
        tp_iou: body.diag_tp_iou.unwrap_or(DEFAULT_VAL_DIAG_TP_IOU),
        bg_iou: body.diag_bg_iou.unwrap_or(DEFAULT_VAL_DIAG_BG_IOU),
    });
    let out = blocking(&st, move |s| s.val_extended(body.base, diag)).await?;
    Ok(Json(ValResponse { report: out.report, diagnostics: out.diagnostics, thresholds: out.thresholds }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::test_util::body_bytes;

    #[tokio::test]
    async fn json_etag_and_cached_json_set_weak_etag_and_vary() {
        let a = sha256_etag(true, &[br#"{"models":[]}"#]);
        assert!(a.starts_with("W/\"") && a.ends_with('"') && a.len() == 36, "{a}");
        assert_eq!(a, sha256_etag(true, &[br#"{"models":[]}"#]));
        assert_ne!(a, sha256_etag(true, &[br#"{"models":[1]}"#]));

        let payload = serde_json::json!({ "models": [{ "id": "m_1" }] });
        let res = cached_json(&payload, &HeaderMap::new()).unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(res.headers()[header::ETAG].to_str().unwrap().starts_with("W/\""));
        assert_eq!(res.headers()[header::VARY], "accept-encoding");
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&body_bytes(res).await).unwrap(), payload);
    }
}
