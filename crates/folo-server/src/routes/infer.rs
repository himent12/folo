//! `/api/val`, `/api/predict`, `/api/predict/stream`, and `/api/models/{id}/profile`.

use std::collections::BTreeMap;

use axum::Router;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use folo_api::{
    ClassRef, InferencePreset, InferenceProfileRequest, MaskFormat, Split, ValReport, ValRequest,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::AppState;
use crate::error::{ApiJson, Error, Result};
use crate::store::{
    BoxFusion, DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU,
    DEFAULT_VAL_DIAG_WORST, InferenceSpec, OutputOptions, PredictInput, PredictOptions, PredictSource,
    ScoreRule, Store, ThresholdCalibration, TileConfig, TtaConfig, ValDiagConfig, ValDiagnostics,
    check_inference_spec, check_per_class_conf, check_predict_options, check_val_inference_spec,
    parse_classes, parse_nms_kind_str, parse_nms_kind_value,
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
    classes: Option<Vec<ClassRef>>,
    agnostic_nms: Option<bool>,
    top_k: Option<u32>,
    mask_format: Option<MaskFormat>,
    mask_size: Option<u32>,
    mask_threshold: Option<f32>,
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

async fn parse_multipart(mut mp: Multipart) -> Result<(PredictInput, InferenceSpec)> {
    let (mut image, mut model_id, mut dataset_id, mut image_id) = (None, None, None, None);
    let (mut tile_raw, mut tta, mut per_class_conf, mut conf_inclusive) = (None, None, None, false);
    let mut spec = InferenceSpec::default();
    let mut output = OutputOptions::default();
    while let Some(field) = mp.next_field().await.map_err(|e| Error::multipart("multipart", e))? {
        let name = field.name().unwrap_or("").to_string();
        if name == "image" {
            // The last one counts. Free an earlier one first, so that a request never holds two.
            drop(image.take());
            image = Some(field.bytes().await.map_err(|e| Error::multipart("image", e))?.into());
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
            "classes" if !text.is_empty() => output.classes = Some(parse_classes(text)?),
            "agnostic_nms" if !text.is_empty() => {
                output.agnostic_nms = Some(parse_str("agnostic_nms", text)?)
            }
            "top_k" if !text.is_empty() => output.top_k = Some(parse_str("top_k", text)?),
            "mask_format" if !text.is_empty() => {
                output.mask_format = Some(parse_enum_str("mask_format", text)?)
            }
            "mask_size" if !text.is_empty() => output.mask_size = Some(parse_str("mask_size", text)?),
            "mask_threshold" if !text.is_empty() => {
                output.mask_threshold = Some(parse_str("mask_threshold", text)?)
            }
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
            output,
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
            output: OutputOptions {
                classes: body.classes,
                agnostic_nms: body.agnostic_nms,
                top_k: body.top_k,
                mask_format: body.mask_format,
                mask_size: body.mask_size,
                mask_threshold: body.mask_threshold,
            },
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
    p.output.check()?;
    check_predict_options(&p.options)
}

async fn predict(State(st): St, req: Request) -> Result<Response> {
    let (input, spec) = if is_multipart(&req) {
        parse_multipart(Multipart::from_request(req, &st).await?).await?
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

    /// A multipart request of `fields` whose body arrives in pieces of `piece` bytes, with a pause after each: without
    /// one, multer drains the whole body into a single chunk.
    async fn upload(fields: &[(&str, &[u8])], piece: usize) -> Multipart {
        let mut body = Vec::new();
        for (name, data) in fields {
            body.extend_from_slice(
                format!("--B\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"f\"\r\n\r\n")
                    .as_bytes(),
            );
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--B--\r\n");
        let mut pieces = body.chunks(piece).map(Bytes::copy_from_slice).collect::<Vec<_>>().into_iter();
        let mut pause = false;
        let stream = futures_util::stream::poll_fn(move |cx| {
            pause = !pause;
            if pause {
                cx.waker().wake_by_ref();
                return std::task::Poll::Pending;
            }
            std::task::Poll::Ready(pieces.next().map(Ok::<_, std::io::Error>))
        });
        let req = Request::builder()
            .header("content-type", "multipart/form-data; boundary=B")
            .body(Body::from_stream(stream))
            .unwrap();
        Multipart::from_request(req, &()).await.unwrap()
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len as u32).map(|i| (i % 251) as u8).collect()
    }

    #[tokio::test]
    async fn uploads_arrive_whole_however_they_are_cut() {
        for len in [1, 4095, 4096, 300_001] {
            let file = pattern(len);
            for piece in [97, 4097, 64 * 1024, usize::MAX] {
                let mp = upload(&[("model_id", b"m"), ("image", &file)], piece).await;
                let (input, _) = parse_multipart(mp).await.unwrap();
                let PredictSource::Upload(got) = input.source else { panic!("an upload") };
                assert!(got == file, "{len} bytes in pieces of {piece}");
            }
        }
        // The pauses do cut the file: otherwise this would test one chunk again and again.
        let file = pattern(100_000);
        let mut mp = upload(&[("image", &file)], 8192).await;
        let mut field = mp.next_field().await.unwrap().unwrap();
        let mut chunks = 0;
        while let Some(chunk) = field.chunk().await.unwrap() {
            chunks += usize::from(!chunk.is_empty());
        }
        assert!(chunks > 5, "{chunks}");
    }

    #[tokio::test]
    async fn the_last_of_several_images_counts() {
        let (first, last) = (pattern(50_000), pattern(20_000));
        let mp = upload(&[("image", &first), ("model_id", b"m"), ("image", &last)], 8192).await;
        let PredictSource::Upload(got) = parse_multipart(mp).await.unwrap().0.source else {
            panic!("an upload")
        };
        assert!(got == last);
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
        let json_body = |m: &str, d: &str, i: &str| -> PredictJsonBody {
            let body = serde_json::json!({
                "model_id": m, "dataset_id": d, "image_id": i, "conf": 0.25, "max_det": 100
            });
            serde_json::from_value(body).unwrap()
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
