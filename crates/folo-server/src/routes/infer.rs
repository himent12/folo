//! `/api/val`, `/api/predict`, `/api/predict/stream`, and `/api/models/{id}/profile`.

use std::collections::BTreeMap;

use axum::body::HttpBody;
use axum::extract::multipart::{Field, MultipartError};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{InferencePreset, InferenceProfileRequest, PredictResponse, Split, ValReport, ValRequest};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::AppState;
use crate::error::{ApiJson, Error, Result};
use crate::store::{
    BoxFusion, DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU,
    DEFAULT_VAL_DIAG_WORST, InferenceSpec, PredictInput, PredictOptions, PredictSource, ScoreRule, Store,
    ThresholdCalibration, TileConfig, TtaConfig, ValDiagConfig, ValDiagnostics, check_inference_spec,
    check_per_class_conf, check_predict_options, check_val_inference_spec, parse_nms_kind_str,
    parse_nms_kind_value,
};

use super::{MAX_UPLOAD_BYTES, St, field_err, invalid_body, is_multipart, json};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/models/{id}/profile",
            post(handler!(json |s, id, req: InferenceProfileRequest| s.profile_model(id, req))),
        )
        .route("/val", post(handler!(json |s, b: ValBody| val(s, b))))
        .route("/predict", post(predict).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)))
        .route("/predict/stream", get(predict_stream))
}

fn default_val_split() -> Split {
    Split::Val
}

#[derive(Deserialize)]
struct ValBody {
    model_id: String,
    dataset_id: String,
    #[serde(default = "default_val_split")]
    split: Split,
    #[serde(default)]
    imgsz: Option<u32>,
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<u32>,
    rect: Option<bool>,
    preset: Option<InferencePreset>,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    nms_kind: Option<serde_json::Value>,
    iou_alpha: Option<f32>,
    refine_edges: Option<bool>,
    #[serde(default)]
    diagnostics: bool,
    worst: Option<usize>,
    diag_conf: Option<f32>,
    diag_tp_iou: Option<f32>,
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
    let spec = InferenceSpec {
        preset: body.preset,
        conf: body.conf,
        iou: body.iou,
        max_det: body.max_det,
        rect: body.rect,
        fusion: body.fusion,
        fusion_iou: body.fusion_iou,
        score: body.score,
        nms_kind: parse_nms_kind_value(body.nms_kind)?,
        iou_alpha: body.iou_alpha,
        refine_edges: body.refine_edges,
    };
    check_val_inference_spec(&spec)?;
    let base = ValRequest {
        model_id: body.model_id,
        dataset_id: body.dataset_id,
        split: body.split,
        imgsz: body.imgsz,
        conf: body.conf.unwrap_or_else(folo_api::default_val_conf),
        iou: body.iou.unwrap_or_else(folo_api::default_iou),
    };
    let out = s.val_with_spec(base, diag, spec)?;
    Ok(ValResponse { report: out.report, diagnostics: out.diagnostics, thresholds: out.thresholds })
}

#[derive(Debug, Deserialize)]
struct PredictJsonBody {
    model_id: String,
    dataset_id: String,
    image_id: String,
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<u32>,
    rect: Option<bool>,
    preset: Option<InferencePreset>,
    tile: Option<serde_json::Value>,
    tta: Option<TtaConfig>,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    #[serde(default)]
    conf_inclusive: bool,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    nms_kind: Option<serde_json::Value>,
    iou_alpha: Option<f32>,
    refine_edges: Option<bool>,
}

fn parse_enum_str<T: DeserializeOwned>(name: &str, s: &str) -> Result<T> {
    serde_json::from_value(serde_json::Value::String(s.trim().to_ascii_lowercase()))
        .map_err(|e| field_err(name, e))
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

/// Most memory an upload's `Content-Length` may reserve before its bytes arrive.
const MAX_UPLOAD_RESERVE: usize = 32 << 20;

/// Reads a file field into one buffer, reserved from the request's `Content-Length` (`hint`) so that a large image is
/// not copied again and again while the buffer grows. The header is only a hint: it reserves at most
/// [`MAX_UPLOAD_RESERVE`], and the field may be shorter or longer.
async fn file_bytes(mut field: Field<'_>, hint: usize) -> std::result::Result<Vec<u8>, MultipartError> {
    let mut out = Vec::new();
    while let Some(chunk) = field.chunk().await? {
        if out.is_empty() && !chunk.is_empty() {
            out.reserve(hint.min(MAX_UPLOAD_RESERVE).max(chunk.len()));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn parse_multipart(mut mp: Multipart, body_len: usize) -> Result<(PredictInput, InferenceSpec)> {
    let (mut image, mut model_id, mut dataset_id, mut image_id) = (None, None, None, None);
    let (mut tile_raw, mut tta, mut per_class_conf, mut conf_inclusive) = (None, None, None, false);
    let mut spec = InferenceSpec::default();
    while let Some(field) = mp.next_field().await.map_err(|e| Error::multipart("multipart", e))? {
        let name = field.name().unwrap_or("").to_string();
        if name == "image" {
            image = Some(file_bytes(field, body_len).await.map_err(|e| Error::multipart("image", e))?);
            continue;
        }
        let text = field.text().await.map_err(|e| Error::multipart(&name, e))?;
        let text = text.trim();
        match name.as_str() {
            "model_id" => model_id = Some(text.to_string()),
            "dataset_id" => dataset_id = Some(text.to_string()),
            "image_id" => image_id = Some(text.to_string()),
            "conf" => spec.conf = Some(parse_str("conf", text)?),
            "iou" => spec.iou = Some(parse_str("iou", text)?),
            "max_det" => spec.max_det = Some(parse_str("max_det", text)?),
            "rect" if !text.is_empty() => spec.rect = Some(parse_str("rect", text)?),
            "preset" if !text.is_empty() => spec.preset = Some(parse_str("preset", text)?),
            "tile" if !text.is_empty() => tile_raw = Some(parse_json("tile", text)?),
            "tta" if !text.is_empty() => tta = Some(parse_json("tta", text)?),
            "per_class_conf" if !text.is_empty() => {
                per_class_conf = Some(parse_json("per_class_conf", text)?)
            }
            "conf_inclusive" if !text.is_empty() => conf_inclusive = parse_str("conf_inclusive", text)?,
            "fusion" if !text.is_empty() => spec.fusion = Some(parse_enum_str("fusion", text)?),
            "fusion_iou" if !text.is_empty() => spec.fusion_iou = Some(parse_str("fusion_iou", text)?),
            "score" if !text.is_empty() => spec.score = Some(parse_enum_str("score", text)?),
            "nms_kind" if !text.is_empty() => spec.nms_kind = Some(parse_nms_kind_str(text)?),
            "iou_alpha" if !text.is_empty() => spec.iou_alpha = Some(parse_str("iou_alpha", text)?),
            "refine_edges" if !text.is_empty() => spec.refine_edges = Some(parse_str("refine_edges", text)?),
            _ => {}
        }
    }
    let model_id =
        model_id.filter(|m| !m.is_empty()).ok_or_else(|| field_err("model_id", "missing or empty"))?;
    let source = resolve_predict_source(image, dataset_id, image_id)?;
    let max_det = spec.max_det.unwrap_or_else(folo_api::default_max_det);
    let tile = parse_tile_value(tile_raw, max_det)?;
    Ok((
        PredictInput {
            model_id,
            source,
            conf: spec.conf.unwrap_or_else(folo_api::default_conf),
            iou: spec.iou.unwrap_or_else(folo_api::default_iou),
            max_det,
            options: PredictOptions { tta, tile },
            per_class_conf,
            conf_inclusive,
        },
        spec,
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

fn parse_json_predict(body: PredictJsonBody) -> Result<(PredictInput, InferenceSpec)> {
    if body.model_id.trim().is_empty() {
        return Err(field_err("model_id", "missing or empty"));
    }
    if body.dataset_id.trim().is_empty() || body.image_id.trim().is_empty() {
        return Err(field_err(
            "dataset_id",
            "dataset_id and image_id must both be non-empty when predicting on a dataset image",
        ));
    }
    let max_det = body.max_det.unwrap_or_else(folo_api::default_max_det);
    let tile = parse_tile_value(body.tile, max_det)?;
    let spec = InferenceSpec {
        preset: body.preset,
        conf: body.conf,
        iou: body.iou,
        max_det: body.max_det,
        rect: body.rect,
        fusion: body.fusion,
        fusion_iou: body.fusion_iou,
        score: body.score,
        nms_kind: parse_nms_kind_value(body.nms_kind)?,
        iou_alpha: body.iou_alpha,
        refine_edges: body.refine_edges,
    };
    Ok((
        PredictInput {
            model_id: body.model_id,
            source: PredictSource::Dataset { dataset_id: body.dataset_id, image_id: body.image_id },
            conf: body.conf.unwrap_or_else(folo_api::default_conf),
            iou: body.iou.unwrap_or_else(folo_api::default_iou),
            max_det,
            options: PredictOptions { tta: body.tta, tile },
            per_class_conf: body.per_class_conf,
            conf_inclusive: body.conf_inclusive,
        },
        spec,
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
    let (input, spec) = if is_multipart(&req) {
        let body_len = req.body().size_hint().lower() as usize;
        parse_multipart(Multipart::from_request(req, &st).await?, body_len).await?
    } else {
        parse_json_predict(ApiJson::<PredictJsonBody>::from_request(req, &st).await?.0)?
    };
    check_thresholds(&input)?;
    check_inference_spec(&spec, &input.options)?;
    json(&st, move |s| s.predict_with_spec(input, spec)).await
}

async fn predict_stream() -> Error {
    Error::not_implemented("streaming inference over WebSocket")
        .hint("use POST /api/predict per frame for now")
}

#[cfg(test)]
mod tests {
    use axum::body::{Body, Bytes};
    use axum::http::StatusCode;

    use super::*;
    use crate::store::{NmsKind, PredictPostproc, check_predict_postproc};

    /// `file` as the only field of a multipart body that arrives in pieces of `piece` bytes.
    async fn upload(file: &[u8], piece: usize) -> Multipart {
        let mut body =
            b"--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"f\"\r\n\r\n".to_vec();
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n--B--\r\n");
        let pieces: Vec<_> =
            body.chunks(piece).map(|c| Ok::<_, std::io::Error>(Bytes::copy_from_slice(c))).collect();
        let req = Request::builder()
            .header("content-type", "multipart/form-data; boundary=B")
            .body(Body::from_stream(futures_util::stream::iter(pieces)))
            .unwrap();
        Multipart::from_request(req, &()).await.unwrap()
    }

    #[tokio::test]
    async fn uploads_arrive_whole_whatever_the_length_hint_says() {
        let file: Vec<u8> = (0..300_001u32).map(|i| (i % 251) as u8).collect();
        for len in [0, 1, 4096, file.len()] {
            for piece in [977, 64 * 1024, usize::MAX] {
                for hint in [0, 10, len, len + 200, usize::MAX] {
                    let mut mp = upload(&file[..len], piece).await;
                    let got = file_bytes(mp.next_field().await.unwrap().unwrap(), hint).await.unwrap();
                    assert!(got == file[..len], "{len} bytes in pieces of {piece}, hint {hint}");
                    // A false Content-Length reserves the cap at most, and nothing for an empty file.
                    let cap = if len == 0 { 0 } else { hint.min(MAX_UPLOAD_RESERVE).max(2 * len).max(8) };
                    assert!(got.capacity() <= cap, "{} for {len} bytes, hint {hint}", got.capacity());
                }
            }
        }
    }

    #[tokio::test]
    async fn an_exact_length_hint_reads_an_upload_without_regrowing() {
        let file = vec![7u8; 200_000];
        let mut mp = upload(&file, 8192).await;
        let got = file_bytes(mp.next_field().await.unwrap().unwrap(), file.len() + 90).await.unwrap();
        assert_eq!((got.len(), got.capacity()), (file.len(), file.len() + 90));
    }

    #[test]
    fn json_inference_keeps_field_error_precedence() {
        // Validate each typed field as it arrives, before reporting missing IDs.
        let bad = r#"{"conf":"bad"}"#;
        for err in [
            serde_json::from_str::<PredictJsonBody>(bad).err().unwrap(),
            serde_json::from_str::<ValBody>(bad).err().unwrap(),
        ] {
            assert!(err.to_string().contains("invalid type"), "{err}");
        }

        let body = serde_json::from_value(serde_json::json!({
            "model_id": "m", "dataset_id": "d", "image_id": "0", "tile": false, "nms_kind": "bogus"
        }))
        .unwrap();
        let err = parse_json_predict(body).unwrap_err();
        assert!(err.body.message.contains("tile"), "{err}");
    }

    #[test]
    fn multipart_and_json_predict_reject_blank_conflicting_empty_and_partial_sources() {
        let json_body = |m: &str, d: &str, i: &str| PredictJsonBody {
            model_id: m.into(),
            dataset_id: d.into(),
            image_id: i.into(),
            conf: Some(0.25),
            iou: None,
            max_det: Some(100),
            rect: None,
            preset: None,
            tile: None,
            tta: None,
            per_class_conf: None,
            conf_inclusive: false,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            refine_edges: None,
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
        let (padded, spec) = parse_json_predict(padded_req).unwrap();
        assert_eq!(spec.effective_preset(), Some(InferencePreset::Balanced));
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

        let pp_req: PredictJsonBody = serde_json::from_value(serde_json::json!({
            "model_id": "m_1", "dataset_id": "ds_1", "image_id": "0",
            "fusion": "sebf", "fusion_iou": 0.78, "score": "dfl-cgr-diou", "nms_kind": "diou", "iou_alpha": 0.25
        }))
        .unwrap();
        let (pp_input, pp_spec) = parse_json_predict(pp_req).unwrap();
        assert_eq!(pp_spec.effective_preset(), None);
        assert_eq!(
            (pp_spec.fusion, pp_spec.fusion_iou, pp_spec.score, pp_spec.nms_kind, pp_spec.iou_alpha),
            (Some(BoxFusion::Sebf), Some(0.78), Some(ScoreRule::DflCgrDiou), Some(NmsKind::Diou), Some(0.25))
        );
        check_inference_spec(&pp_spec, &pp_input.options).unwrap();

        let preset_req: PredictJsonBody = serde_json::from_value(serde_json::json!({
            "model_id": "m_1", "dataset_id": "ds_1", "image_id": "0",
            "preset": "accurate", "rect": false, "refine_edges": false
        }))
        .unwrap();
        let (_, preset_spec) = parse_json_predict(preset_req).unwrap();
        assert_eq!(
            (preset_spec.preset, preset_spec.rect, preset_spec.refine_edges),
            (Some(InferencePreset::Accurate), Some(false), Some(false))
        );

        let bad_edges: PredictJsonBody = serde_json::from_value(serde_json::json!({
            "model_id": "m_1", "dataset_id": "ds_1", "image_id": "0",
            "refine_edges": true, "tta": { "scales": [1.0] }
        }))
        .unwrap();
        let (be_in, be_spec) = parse_json_predict(bad_edges).unwrap();
        let err = check_inference_spec(&be_spec, &be_in.options).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));

        assert_eq!(
            parse_nms_kind_str(r#"{"kind":"soft_gaussian","sigma":0.4}"#).unwrap(),
            NmsKind::SoftGaussian { sigma: 0.4 }
        );
        assert_eq!(parse_enum_str::<BoxFusion>("fusion", "SEBF").unwrap(), BoxFusion::Sebf);
        assert_eq!(parse_enum_str::<ScoreRule>("score", "DFL-CGR").unwrap(), ScoreRule::DflCgr);
        assert!(parse_enum_str::<BoxFusion>("fusion", "bogus").is_err());
        assert!(parse_enum_str::<ScoreRule>("score", "bogus").is_err());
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
