//! `/api/predict`: predictions from an upload or a dataset image.

use std::collections::BTreeMap;

use axum::Json;
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::header;
use folo_api::{PredictRequest, PredictResponse};
use serde::de::DeserializeOwned;

use crate::error::{ApiJson, Error, Result};
use crate::store::{
    PredictInput, PredictOptions, PredictSource, TileConfig, TtaConfig, check_per_class_conf,
    check_predict_options,
};

use super::{St, invalid_body, json};

#[derive(Debug, serde::Deserialize)]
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
}

/// Deserializes optional `tile` JSON, inheriting `default_max_det` when `"max_det"` is omitted.
fn parse_tile_value(raw: Option<serde_json::Value>, default_max_det: u32) -> Result<Option<TileConfig>> {
    let Some(v) = raw else { return Ok(None) };
    let explicit_max_det = v.as_object().is_some_and(|m| m.contains_key("max_det"));
    let mut cfg: TileConfig = serde_json::from_value(v).map_err(|e| field_err("tile", e))?;
    if !explicit_max_det {
        cfg.max_det = default_max_det as usize;
    }
    Ok(Some(cfg))
}

pub(super) fn field_err(name: &str, e: impl std::fmt::Display) -> Error {
    invalid_body(format!("field `{name}`: {e}"))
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

async fn parse_multipart(mut mp: Multipart) -> Result<PredictInput> {
    let (mut image, mut model_id, mut dataset_id, mut image_id) = (None, None, None, None);
    let (mut conf, mut iou, mut max_det) =
        (folo_api::default_conf(), folo_api::default_iou(), folo_api::default_max_det());
    let (mut tile_raw, mut tta, mut per_class_conf, mut conf_inclusive) = (None, None, None, false);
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
                per_class_conf = Some(parse_json("per_class_conf", text)?);
            }
            "conf_inclusive" if !text.is_empty() => conf_inclusive = parse_str("conf_inclusive", text)?,
            _ => {}
        }
    }
    let model_id =
        model_id.filter(|m| !m.is_empty()).ok_or_else(|| field_err("model_id", "missing or empty"))?;
    let source = resolve_predict_source(image, dataset_id, image_id)?;
    let tile = parse_tile_value(tile_raw, max_det)?;
    Ok(PredictInput {
        model_id,
        source,
        conf,
        iou,
        max_det,
        options: PredictOptions { tta, tile },
        per_class_conf,
        conf_inclusive,
    })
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

fn parse_json_predict(body: PredictJsonBody) -> Result<PredictInput> {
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
    Ok(PredictInput {
        model_id: r.model_id,
        source: PredictSource::Dataset { dataset_id: r.dataset_id, image_id: r.image_id },
        conf: r.conf,
        iou: r.iou,
        max_det: r.max_det,
        options: PredictOptions { tta: body.tta, tile },
        per_class_conf: body.per_class_conf,
        conf_inclusive: body.conf_inclusive,
    })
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

/// True for a `multipart/form-data` request (the endpoints that take uploads also take JSON).
pub(super) fn is_multipart(req: &Request) -> bool {
    let ct = req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    ct.to_ascii_lowercase().starts_with("multipart/form-data")
}

pub(super) async fn predict(State(st): St, req: Request) -> Result<Json<PredictResponse>> {
    let input = if is_multipart(&req) {
        parse_multipart(Multipart::from_request(req, &st).await?).await?
    } else {
        parse_json_predict(ApiJson::<PredictJsonBody>::from_request(req, &st).await?.0)?
    };
    check_thresholds(&input)?;
    json(&st, move |s| s.predict(input)).await
}

pub(super) async fn predict_stream() -> Error {
    Error::not_implemented("streaming inference over WebSocket")
        .hint("use POST /api/predict per frame for now")
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

    use super::*;

    fn json_body(model_id: &str, dataset_id: &str, image_id: &str) -> PredictJsonBody {
        PredictJsonBody {
            base: PredictRequest {
                model_id: model_id.into(),
                dataset_id: dataset_id.into(),
                image_id: image_id.into(),
                conf: 0.25,
                iou: 0.7,
                max_det: 100,
            },
            tile: None,
            tta: None,
            per_class_conf: None,
            conf_inclusive: false,
        }
    }

    #[test]
    fn multipart_and_json_predict_reject_blank_conflicting_empty_and_partial_sources() {
        assert!(matches!(
            resolve_predict_source(Some(vec![1, 2, 3]), None, None).unwrap(),
            PredictSource::Upload(b) if b == [1, 2, 3]
        ));
        assert!(matches!(
            resolve_predict_source(None, Some("ds_1".into()), Some("0".into())).unwrap(),
            PredictSource::Dataset { dataset_id, image_id } if dataset_id == "ds_1" && image_id == "0"
        ));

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
        let padded = parse_json_predict(padded_req).unwrap();
        assert_eq!(padded.model_id, " m_1 ");
        assert_eq!(padded.per_class_conf, Some(BTreeMap::from([(0, 0.35), (1, 0.6)])));
        assert!(padded.conf_inclusive);
        check_thresholds(&padded).unwrap();

        let mut bad = padded.clone();
        bad.per_class_conf = Some(BTreeMap::from([(0, 1.5)]));
        let err = check_thresholds(&bad).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
        assert!(matches!(
            padded.source,
            PredictSource::Dataset { dataset_id, image_id } if dataset_id == " ds_1 " && image_id == " 0 "
        ));

        let inherited = parse_tile_value(Some(serde_json::json!({ "tile_width": 64, "tile_height": 64 })), 5)
            .unwrap()
            .unwrap();
        assert_eq!(inherited.max_det, 5);
        let explicit = parse_tile_value(
            Some(serde_json::json!({ "tile_width": 64, "tile_height": 64, "max_det": 12 })),
            5,
        )
        .unwrap()
        .unwrap();
        assert_eq!(explicit.max_det, 12);
        let err = crate::store::check_predict_workload(
            &PredictOptions { tile: Some(TileConfig::new(8)), tta: None },
            640,
            Some((1024, 1024)),
        )
        .unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_config"));
    }
}
