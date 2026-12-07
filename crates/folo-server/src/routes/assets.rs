//! `/api/datasets`, `/api/models`, `/api/val`, and `/api/predict`: datasets, images, models, weights downloads,
//! validation, and inference.

use std::collections::BTreeMap;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    DatasetList, ExportSpec, Model, OnnxSwitches, PredictRequest, PredictResponse, RegisterDataset, Split,
    SyntheticDataset, ValReport, ValRequest,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::store::{
    BoxFusion, DEFAULT_IOU_FUSION_ALPHA, DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF,
    DEFAULT_VAL_DIAG_TP_IOU, DEFAULT_VAL_DIAG_WORST, DynamicAxes, FUSION_IOU, ImageData, ImageQuery,
    IssueQuery, NmsKind, PredictInput, PredictOptions, PredictPostproc, PredictSource, ScoreRule, Store,
    ThresholdCalibration, TileConfig, TtaConfig, ValDiagConfig, ValDiagnostics, WeightsBody, WeightsFormat,
    check_per_class_conf, check_predict_options, check_predict_postproc,
};

use super::{
    MAX_UPLOAD_BYTES, Path1, St, WEIGHTS_CHUNK, bad_query, blocking, clamp_limit, conditional_response,
    field_err, invalid_body, is_multipart, json, sha256_etag,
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
        .route("/val", post(handler!(json |s, b: ValBody| val(s, b))))
        .route("/predict", post(predict).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)))
        .route("/predict/stream", get(predict_stream))
}

// --- Datasets & shared image serving ---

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

/// Loads an image on the blocking pool, hashes it for a strong ETag there, and builds the conditional response.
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

// --- Models, weights, and validation ---

fn cached_json(value: &impl Serialize, headers: &HeaderMap) -> Result<Response> {
    let bytes =
        serde_json::to_vec(value).map_err(|e| Error::internal(format!("serializing JSON response: {e}")))?;
    Ok(conditional_response(
        headers,
        &sha256_etag(true, &[&bytes]),
        "no-cache",
        true,
        "application/json",
        bytes,
    ))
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
    cached_json(&blocking(&st, move |s| s.model_eval(&id)).await?, &headers)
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
    let w = blocking(&st, move |s| s.model_weights(&id, format)).await?;
    serve_weights(&headers, w).await
}

/// Streams a [`crate::store::Weights`] response with `ETag`, `Last-Modified`, `If-Match`/`If-None-Match`,
/// `Accept-Ranges` / `206 Partial Content`, `Content-Disposition`, and `application/octet-stream`.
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

fn val(s: &dyn Store, body: ValBody) -> Result<ValResponse> {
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
    let out = s.val_extended(body.base, diag)?;
    Ok(ValResponse { report: out.report, diagnostics: out.diagnostics, thresholds: out.thresholds })
}

// --- Inference (/api/predict) ---

#[derive(Debug, Deserialize)]
struct PredictJsonBody {
    #[serde(flatten)]
    base: PredictRequest,
    #[serde(default)]
    tile: Option<serde_json::Value>,
    #[serde(default)]
    tta: Option<TtaConfig>,
    #[serde(default)]
    per_class_conf: Option<BTreeMap<u32, f32>>,
    #[serde(default)]
    conf_inclusive: bool,
    #[serde(default)]
    fusion: Option<BoxFusion>,
    #[serde(default)]
    fusion_iou: Option<f32>,
    #[serde(default)]
    score: Option<ScoreRule>,
    #[serde(default)]
    nms_kind: Option<serde_json::Value>,
    #[serde(default)]
    iou_alpha: Option<f32>,
}

fn parse_nms_kind_str(s: &str) -> Result<NmsKind> {
    let trimmed = s.trim();
    if trimmed.starts_with('{') {
        return parse_json("nms_kind", trimmed);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "standard" => Ok(NmsKind::Standard),
        "diou" => Ok(NmsKind::Diou),
        "soft_linear" | "soft-linear" => Ok(NmsKind::SoftLinear),
        "soft_gaussian" | "soft-gaussian" => {
            Ok(NmsKind::SoftGaussian { sigma: folo_vision::nms::DEFAULT_SOFT_NMS_SIGMA })
        }
        "matrix_linear" | "matrix-linear" => Ok(NmsKind::MatrixLinear),
        "matrix_gaussian" | "matrix-gaussian" => {
            Ok(NmsKind::MatrixGaussian { sigma: folo_vision::nms::DEFAULT_SOFT_NMS_SIGMA })
        }
        other => Err(field_err(
            "nms_kind",
            format!(
                "expected standard, diou, soft_linear, soft_gaussian, matrix_linear, matrix_gaussian, or a \
                 tagged JSON object, got `{other}`"
            ),
        )),
    }
}

fn parse_nms_kind_value(raw: Option<serde_json::Value>) -> Result<NmsKind> {
    match raw {
        None | Some(serde_json::Value::Null) => Ok(NmsKind::Standard),
        Some(serde_json::Value::String(s)) => parse_nms_kind_str(&s),
        Some(v) => serde_json::from_value(v).map_err(|e| field_err("nms_kind", e)),
    }
}

fn parse_box_fusion_str(s: &str) -> Result<BoxFusion> {
    serde_json::from_value(serde_json::Value::String(s.trim().to_ascii_lowercase()))
        .map_err(|e| field_err("fusion", e))
}

fn parse_score_rule_str(s: &str) -> Result<ScoreRule> {
    serde_json::from_value(serde_json::Value::String(s.trim().to_ascii_lowercase()))
        .map_err(|e| field_err("score", e))
}

fn parse_tile_value(raw: Option<serde_json::Value>, default_max_det: u32) -> Result<Option<TileConfig>> {
    let Some(v) = raw else { return Ok(None) };
    let explicit = v.as_object().is_some_and(|m| m.contains_key("max_det"));
    let mut cfg: TileConfig = serde_json::from_value(v).map_err(|e| field_err("tile", e))?;
    if !explicit {
        cfg.max_det = default_max_det as usize;
    }
    Ok(Some(cfg))
}

fn parse_str<T: std::str::FromStr>(name: &str, text: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    text.parse().map_err(|e| field_err(name, e))
}

fn parse_json<T: DeserializeOwned>(name: &str, text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|e| field_err(name, e))
}

async fn parse_multipart(mut mp: Multipart) -> Result<(PredictInput, PredictPostproc)> {
    let (mut image, mut model_id, mut dataset_id, mut image_id) = (None, None, None, None);
    let (mut conf, mut iou, mut max_det) =
        (folo_api::default_conf(), folo_api::default_iou(), folo_api::default_max_det());
    let (mut tile_raw, mut tta, mut per_class_conf, mut conf_inclusive) = (None, None, None, false);
    let mut postproc = PredictPostproc::default();
    while let Some(field) = mp.next_field().await.map_err(|e| Error::multipart("multipart", e))? {
        let name = field.name().unwrap_or("").to_string();
        if name == "image" {
            image = Some(field.bytes().await.map_err(|e| Error::multipart("image", e))?.to_vec());
            continue;
        }
        let text = field.text().await.map_err(|e| Error::multipart(&name, e))?;
        let text = text.trim();
        match name.as_str() {
            "model_id" => model_id = Some(text.to_string()),
            "dataset_id" => dataset_id = Some(text.to_string()),
            "image_id" => image_id = Some(text.to_string()),
            "conf" => conf = parse_str("conf", text)?,
            "iou" => iou = parse_str("iou", text)?,
            "max_det" => max_det = parse_str("max_det", text)?,
            "tile" if !text.is_empty() => tile_raw = Some(parse_json("tile", text)?),
            "tta" if !text.is_empty() => tta = Some(parse_json("tta", text)?),
            "per_class_conf" if !text.is_empty() => {
                per_class_conf = Some(parse_json("per_class_conf", text)?)
            }
            "conf_inclusive" if !text.is_empty() => conf_inclusive = parse_str("conf_inclusive", text)?,
            "fusion" if !text.is_empty() => postproc.fusion = parse_box_fusion_str(text)?,
            "fusion_iou" if !text.is_empty() => postproc.fusion_iou = parse_str("fusion_iou", text)?,
            "score" if !text.is_empty() => postproc.score = parse_score_rule_str(text)?,
            "nms_kind" if !text.is_empty() => postproc.nms_kind = parse_nms_kind_str(text)?,
            "iou_alpha" if !text.is_empty() => postproc.iou_alpha = parse_str("iou_alpha", text)?,
            _ => {}
        }
    }
    let model_id =
        model_id.filter(|m| !m.is_empty()).ok_or_else(|| field_err("model_id", "missing or empty"))?;
    let source = resolve_predict_source(image, dataset_id, image_id)?;
    let tile = parse_tile_value(tile_raw, max_det)?;
    Ok((
        PredictInput {
            model_id,
            source,
            conf,
            iou,
            max_det,
            options: PredictOptions { tta, tile },
            per_class_conf,
            conf_inclusive,
        },
        postproc,
    ))
}

fn resolve_predict_source(
    image: Option<Vec<u8>>,
    dataset_id: Option<String>,
    image_id: Option<String>,
) -> Result<PredictSource> {
    match (image, dataset_id, image_id) {
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => Err(field_err(
            "image",
            "cannot be combined with dataset_id or image_id (send either a file or dataset_id + image_id)",
        )),
        (Some(bytes), None, None) if !bytes.is_empty() => Ok(PredictSource::Upload(bytes)),
        (Some(_), None, None) => Err(field_err("image", "must not be empty")),
        (None, Some(ds), Some(im)) if !ds.is_empty() && !im.is_empty() => {
            Ok(PredictSource::Dataset { dataset_id: ds, image_id: im })
        }
        (None, Some(_), _) | (None, _, Some(_)) => Err(field_err(
            "dataset_id",
            "dataset_id and image_id must both be non-empty when predicting on a dataset image",
        )),
        (None, None, None) => {
            Err(field_err("image", "missing or empty (send a file, or dataset_id + image_id)"))
        }
    }
}

fn parse_json_predict(body: PredictJsonBody) -> Result<(PredictInput, PredictPostproc)> {
    let r = body.base;
    if r.model_id.trim().is_empty() {
        return Err(field_err("model_id", "missing or empty"));
    }
    if r.dataset_id.trim().is_empty() || r.image_id.trim().is_empty() {
        return Err(field_err(
            "dataset_id",
            "dataset_id and image_id must both be non-empty when predicting on a dataset image",
        ));
    }
    let tile = parse_tile_value(body.tile, r.max_det)?;
    let postproc = PredictPostproc {
        fusion: body.fusion.unwrap_or_default(),
        fusion_iou: body.fusion_iou.unwrap_or(FUSION_IOU),
        score: body.score.unwrap_or_default(),
        nms_kind: parse_nms_kind_value(body.nms_kind)?,
        iou_alpha: body.iou_alpha.unwrap_or(DEFAULT_IOU_FUSION_ALPHA),
    };
    Ok((
        PredictInput {
            model_id: r.model_id,
            source: PredictSource::Dataset { dataset_id: r.dataset_id, image_id: r.image_id },
            conf: r.conf,
            iou: r.iou,
            max_det: r.max_det,
            options: PredictOptions { tta: body.tta, tile },
            per_class_conf: body.per_class_conf,
            conf_inclusive: body.conf_inclusive,
        },
        postproc,
    ))
}

fn check_thresholds(p: &PredictInput) -> Result<()> {
    if !(0.0..=1.0).contains(&p.conf) {
        return Err(field_err("conf", "must be in 0..=1"));
    }
    if !(0.0..=1.0).contains(&p.iou) {
        return Err(field_err("iou", "must be in 0..=1"));
    }
    if p.max_det == 0 {
        return Err(field_err("max_det", "must be at least 1"));
    }
    if let Some(map) = &p.per_class_conf {
        check_per_class_conf(map, None)?;
    }
    check_predict_options(&p.options)
}

async fn predict(State(st): St, req: Request) -> Result<Json<PredictResponse>> {
    let (input, postproc) = if is_multipart(&req) {
        parse_multipart(Multipart::from_request(req, &st).await?).await?
    } else {
        parse_json_predict(ApiJson::<PredictJsonBody>::from_request(req, &st).await?.0)?
    };
    check_thresholds(&input)?;
    check_predict_postproc(&postproc)?;
    json(
        &st,
        move |s| {
            if postproc.is_default() { s.predict(input) } else { s.predict_with_postproc(input, postproc) }
        },
    )
    .await
}

async fn predict_stream() -> Error {
    Error::not_implemented("streaming inference over WebSocket")
        .hint("use POST /api/predict per frame for now")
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

    #[test]
    fn multipart_and_json_predict_reject_blank_conflicting_empty_and_partial_sources() {
        let json_body = |m: &str, d: &str, i: &str| PredictJsonBody {
            base: PredictRequest {
                model_id: m.into(),
                dataset_id: d.into(),
                image_id: i.into(),
                conf: 0.25,
                iou: 0.7,
                max_det: 100,
            },
            tile: None,
            tta: None,
            per_class_conf: None,
            conf_inclusive: false,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
        };
        assert!(
            matches!(resolve_predict_source(Some(vec![1, 2, 3]), None, None).unwrap(), PredictSource::Upload(b) if b == [1, 2, 3])
        );
        assert!(
            matches!(resolve_predict_source(None, Some("ds_1".into()), Some("0".into())).unwrap(), PredictSource::Dataset { dataset_id, image_id } if dataset_id == "ds_1" && image_id == "0")
        );

        for (image, ds, im, expected) in [
            (Some(vec![1]), Some("ds_1"), Some("0"), "cannot be combined"),
            (Some(vec![]), Some("ds_1"), Some("0"), "cannot be combined"),
            (Some(vec![1]), Some("ds_1"), None, "cannot be combined"),
            (Some(vec![]), None, None, "must not be empty"),
            (None, Some("ds_1"), None, "must both be non-empty"),
            (None, None, Some("0"), "must both be non-empty"),
            (None, Some(""), Some("0"), "must both be non-empty"),
            (None, Some("ds_1"), Some(""), "must both be non-empty"),
            (None, None, None, "missing or empty"),
        ] {
            let err = resolve_predict_source(image, ds.map(Into::into), im.map(Into::into)).unwrap_err();
            assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
            assert!(err.body.message.contains(expected), "{err}");
        }
        for (m, d, i) in [
            ("", "ds_1", "0"),
            ("   ", "ds_1", "0"),
            ("m_1", "", "0"),
            ("m_1", "   ", "0"),
            ("m_1", "ds_1", ""),
            ("m_1", "ds_1", "   "),
        ] {
            let err = parse_json_predict(json_body(m, d, i)).unwrap_err();
            assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
        }

        let mut padded_req = json_body(" m_1 ", " ds_1 ", " 0 ");
        padded_req.per_class_conf = Some(BTreeMap::from([(0, 0.35), (1, 0.6)]));
        padded_req.conf_inclusive = true;
        let (padded, postproc) = parse_json_predict(padded_req).unwrap();
        assert!(postproc.is_default());
        assert_eq!(
            (padded.model_id.as_str(), &padded.per_class_conf, padded.conf_inclusive),
            (" m_1 ", &Some(BTreeMap::from([(0, 0.35), (1, 0.6)])), true)
        );
        check_thresholds(&padded).unwrap();

        let mut bad = padded.clone();
        bad.per_class_conf = Some(BTreeMap::from([(0, 1.5)]));
        let err = check_thresholds(&bad).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
        assert!(
            matches!(padded.source, PredictSource::Dataset { dataset_id, image_id } if dataset_id == " ds_1 " && image_id == " 0 ")
        );

        assert_eq!(
            parse_tile_value(Some(serde_json::json!({ "tile_width": 64, "tile_height": 64 })), 5)
                .unwrap()
                .unwrap()
                .max_det,
            5
        );
        assert_eq!(
            parse_tile_value(
                Some(serde_json::json!({ "tile_width": 64, "tile_height": 64, "max_det": 12 })),
                5
            )
            .unwrap()
            .unwrap()
            .max_det,
            12
        );
        let err = crate::store::check_predict_workload(
            &PredictOptions { tile: Some(TileConfig::new(8)), tta: None },
            640,
            Some((1024, 1024)),
        )
        .unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_config"));

        // Post-processing overrides (`fusion`, `fusion_iou`, `score`, `nms_kind`, `iou_alpha`).
        let pp_req: PredictJsonBody = serde_json::from_value(serde_json::json!({
            "model_id": "m_1",
            "dataset_id": "ds_1",
            "image_id": "0",
            "fusion": "sebf",
            "fusion_iou": 0.78,
            "score": "dfl-cgr-diou",
            "nms_kind": "diou",
            "iou_alpha": 0.25
        }))
        .unwrap();
        let (_, pp) = parse_json_predict(pp_req).unwrap();
        assert_eq!(
            (pp.fusion, pp.fusion_iou, pp.score, pp.nms_kind, pp.iou_alpha),
            (BoxFusion::Sebf, 0.78, ScoreRule::DflCgrDiou, NmsKind::Diou, 0.25)
        );
        check_predict_postproc(&pp).unwrap();

        assert_eq!(
            parse_nms_kind_str(r#"{"kind":"soft_gaussian","sigma":0.4}"#).unwrap(),
            NmsKind::SoftGaussian { sigma: 0.4 }
        );
        assert_eq!(parse_box_fusion_str("SEBF").unwrap(), BoxFusion::Sebf);
        assert_eq!(parse_score_rule_str("DFL-CGR").unwrap(), ScoreRule::DflCgr);
        assert!(parse_box_fusion_str("bogus").is_err());
        assert!(parse_score_rule_str("bogus").is_err());
        assert!(parse_nms_kind_str("bogus").is_err());

        for bad in [
            PredictPostproc { fusion_iou: 1.5, ..Default::default() },
            PredictPostproc { iou_alpha: -0.1, ..Default::default() },
            PredictPostproc { iou_alpha: 1.0, ..Default::default() },
            PredictPostproc { nms_kind: NmsKind::SoftGaussian { sigma: 0.0 }, ..Default::default() },
            PredictPostproc { nms_kind: NmsKind::SoftLinear, score: ScoreRule::DflCgr, ..Default::default() },
            PredictPostproc {
                nms_kind: NmsKind::MatrixLinear,
                fusion: BoxFusion::Sebf,
                ..Default::default()
            },
        ] {
            let err = check_predict_postproc(&bad).unwrap_err();
            assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
        }
    }
}
