//! Strict JSON option parsers for detector loading, prediction, profiling, tracking, and export.

use std::collections::BTreeMap;
use std::fmt;

use folo_api::{InferencePreset, InferenceTask};
use folo_vision::TrackConfig;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{DEFAULT_SOFT_NMS_SIGMA, NmsKind};
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ProfileConfig, ResolvedInference, resolve_inference,
};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::device::RequestedPrecision;
use crate::error::{FfiError, FfiResult};

/// Matrix-NMS candidate cap matching `folo-server` and `folo-wasm`.
pub(crate) const MAX_MATRIX_NMS_CANDIDATES: usize = 1024;

/// Deserialize a boolean flag accepting JSON `null` as `false` (consistent with all optional fields).
fn deserialize_bool_or_null<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

/// Parse a canonical base-10 non-negative `u32` class ID string (`"0"` or `[1-9][0-9]*`).
fn parse_class_id_key(key: &str) -> Option<u32> {
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if key.len() > 1 && key.starts_with('0') {
        return None;
    }
    key.parse::<u32>().ok()
}

fn deserialize_opt_preset<'de, D>(deserializer: D) -> Result<Option<InferencePreset>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    s.parse::<InferencePreset>().map(Some).map_err(de::Error::custom)
}

fn deserialize_opt_task<'de, D>(deserializer: D) -> Result<Option<InferenceTask>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    s.parse::<InferenceTask>().map(Some).map_err(de::Error::custom)
}

fn deserialize_opt_head<'de, D>(deserializer: D) -> Result<Option<HeadMode>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    s.parse::<HeadMode>().map(Some).map_err(de::Error::custom)
}

fn deserialize_opt_fusion<'de, D>(deserializer: D) -> Result<Option<BoxFusion>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    let norm = s.trim().to_ascii_lowercase();
    let parsed = match norm.as_str() {
        "none" => BoxFusion::None,
        "vote" => BoxFusion::Vote,
        "dfl" => BoxFusion::Dfl,
        "sebf" => BoxFusion::Sebf,
        "w2" => BoxFusion::W2,
        other => {
            return Err(de::Error::custom(format!(
                "unknown fusion `{other}` (expected none, vote, dfl, sebf, or w2)"
            )));
        }
    };
    Ok(Some(parsed))
}

fn deserialize_opt_score<'de, D>(deserializer: D) -> Result<Option<ScoreRule>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    let norm = s.trim().to_ascii_lowercase().replace('_', "-");
    let parsed = match norm.as_str() {
        "none" => ScoreRule::None,
        "consensus" => ScoreRule::Consensus,
        "elc" => ScoreRule::Elc,
        "dfl-consensus" => ScoreRule::DflConsensus,
        "dfl-repulse" => ScoreRule::DflRepulse,
        "dfl-cgr" => ScoreRule::DflCgr,
        "dfl-cgr-diou" => ScoreRule::DflCgrDiou,
        "dfl-loop" => ScoreRule::DflLoop,
        "dfl-rank" => ScoreRule::DflRank,
        other => {
            return Err(de::Error::custom(format!(
                "unknown score `{other}` (expected none, consensus, elc, dfl-consensus, dfl-repulse, dfl-cgr, dfl-cgr-diou, dfl-loop, or dfl-rank)"
            )));
        }
    };
    Ok(Some(parsed))
}

fn parse_nms_kind_str(s: &str, sigma_opt: Option<f32>) -> Result<NmsKind, String> {
    let sigma = sigma_opt.unwrap_or(DEFAULT_SOFT_NMS_SIGMA);
    match s.trim().to_ascii_lowercase().as_str() {
        "standard" | "hard" | "nms" => Ok(NmsKind::Standard),
        "diou" => Ok(NmsKind::Diou),
        "soft_linear" | "soft-linear" | "softlinear" => Ok(NmsKind::SoftLinear),
        "soft_gaussian" | "soft-gaussian" | "softgaussian" => Ok(NmsKind::SoftGaussian { sigma }),
        "matrix_linear" | "matrix-linear" | "matrixlinear" => Ok(NmsKind::MatrixLinear),
        "matrix_gaussian" | "matrix-gaussian" | "matrixgaussian" => Ok(NmsKind::MatrixGaussian { sigma }),
        other => Err(format!(
            "unknown nms_kind `{other}` (expected standard, diou, soft_linear, soft_gaussian, matrix_linear, or matrix_gaussian)"
        )),
    }
}

fn deserialize_opt_nms_kind<'de, D>(deserializer: D) -> Result<Option<NmsKind>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(val) = Option::<serde_json::Value>::deserialize(deserializer)? else { return Ok(None) };
    let kind = match val {
        serde_json::Value::Null => return Ok(None),
        serde_json::Value::String(s) => parse_nms_kind_str(&s, None).map_err(de::Error::custom)?,
        other => serde_json::from_value::<NmsKind>(other).map_err(de::Error::custom)?,
    };
    if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = kind
        && (!sigma.is_finite() || sigma <= 0.0)
    {
        return Err(de::Error::custom(format!("nms_kind sigma must be finite and > 0, got {sigma}")));
    }
    Ok(Some(kind))
}

fn deserialize_per_class_conf<'de, D>(deserializer: D) -> Result<Option<BTreeMap<u32, f32>>, D::Error>
where
    D: Deserializer<'de>,
{
    struct PerClassMap(BTreeMap<u32, f32>);

    impl<'de> Deserialize<'de> for PerClassMap {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct MapVisitor;
            impl<'de> Visitor<'de> for MapVisitor {
                type Value = PerClassMap;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("an object mapping non-negative integer class IDs to thresholds in [0, 1]")
                }

                fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                    let mut map = BTreeMap::new();
                    while let Some((k, v)) = access.next_entry::<String, f64>()? {
                        let id = parse_class_id_key(&k).ok_or_else(|| {
                            de::Error::custom(format!(
                                "per_class_conf key `{k}` must be a non-negative integer class ID"
                            ))
                        })?;
                        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                            return Err(de::Error::custom(format!(
                                "per_class_conf[{k}] must be finite and in [0, 1], got {v}"
                            )));
                        }
                        map.insert(id, v as f32);
                    }
                    Ok(PerClassMap(map))
                }
            }
            deserializer.deserialize_map(MapVisitor)
        }
    }

    Ok(Option::<PerClassMap>::deserialize(deserializer)?.map(|m| m.0))
}

/// Options accepted by `folo_detector_load`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct LoadOptions {
    pub(crate) device: Option<String>,
    pub(crate) precision: Option<String>,
    pub(crate) imgsz: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) tensor_cores: bool,
}

impl LoadOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let Some(json) = raw else { return Ok(Self::default()) };
        let opts: Self = serde_json::from_str(json)
            .map_err(|e| FfiError::invalid_config(format!("invalid load options JSON: {e}")))?;
        if let Some(sz) = opts.imgsz
            && (sz == 0 || !sz.is_multiple_of(32) || sz > 8192)
        {
            return Err(FfiError::invalid_config(format!(
                "imgsz must be a multiple of 32 in 32..=8192, got {sz}"
            )));
        }
        Ok(opts)
    }

    pub(crate) fn requested_precision(&self) -> FfiResult<RequestedPrecision> {
        match self.precision.as_deref() {
            Some(s) => RequestedPrecision::parse(s),
            None => Ok(RequestedPrecision::F32),
        }
    }

    pub(crate) fn device_spec(&self) -> &str {
        self.device.as_deref().unwrap_or("auto")
    }
}

/// Per-call prediction options accepted by `folo_detector_predict_*`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct PredictOptions {
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    pub(crate) preset: Option<InferencePreset>,
    pub(crate) conf: Option<f32>,
    pub(crate) iou: Option<f32>,
    pub(crate) imgsz: Option<u32>,
    pub(crate) max_det: Option<usize>,
    pub(crate) rect: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    pub(crate) head: Option<HeadMode>,
    #[serde(default, deserialize_with = "deserialize_opt_fusion")]
    pub(crate) fusion: Option<BoxFusion>,
    pub(crate) fusion_iou: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_opt_score")]
    pub(crate) score: Option<ScoreRule>,
    #[serde(default, deserialize_with = "deserialize_opt_nms_kind")]
    pub(crate) nms_kind: Option<NmsKind>,
    pub(crate) nms_sigma: Option<f32>,
    pub(crate) iou_alpha: Option<f32>,
    pub(crate) iou_rank_blend: Option<f32>,
    pub(crate) refine_edges: Option<bool>,
    pub(crate) multi_label: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_per_class_conf")]
    pub(crate) per_class_conf: Option<BTreeMap<u32, f32>>,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) conf_inclusive: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) detailed_timing: bool,
}

impl PredictOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let Some(json) = raw else { return Ok(Self::default()) };
        serde_json::from_str(json)
            .map_err(|e| FfiError::invalid_config(format!("invalid predict options JSON: {e}")))
    }

    pub(crate) fn resolve(
        &self,
        profile: &CheckpointProfile,
        default_imgsz: u32,
    ) -> FfiResult<(ResolvedInference, Option<BTreeMap<u32, f32>>)> {
        let nms_kind = match (self.nms_kind, self.nms_sigma) {
            (Some(NmsKind::SoftGaussian { .. }), Some(sigma)) => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Err(FfiError::invalid_config(format!(
                        "nms_sigma must be finite and > 0, got {sigma}"
                    )));
                }
                Some(NmsKind::SoftGaussian { sigma })
            }
            (Some(NmsKind::MatrixGaussian { .. }), Some(sigma)) => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Err(FfiError::invalid_config(format!(
                        "nms_sigma must be finite and > 0, got {sigma}"
                    )));
                }
                Some(NmsKind::MatrixGaussian { sigma })
            }
            (Some(_), Some(_)) | (None, Some(_)) => {
                return Err(FfiError::invalid_config(
                    "nms_sigma only applies when nms_kind is soft_gaussian or matrix_gaussian",
                ));
            }
            (kind, None) => kind,
        };

        let per_class_conf = match &self.per_class_conf {
            Some(map) => {
                validate_per_class_conf(map).map_err(FfiError::from_vision)?;
                (!map.is_empty()).then(|| map.clone())
            }
            None => None,
        };

        let imgsz_ov = self.imgsz.or_else(|| (default_imgsz != profile.imgsz).then_some(default_imgsz));
        let ov = PresetOverrides {
            imgsz: imgsz_ov,
            rect: self.rect,
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            multi_label: self.multi_label,
            head: self.head,
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind,
            iou_alpha: self.iou_alpha,
            iou_rank_blend: self.iou_rank_blend,
            refine_edges: self.refine_edges,
            multi_view: MultiViewMode::SinglePass,
            ..PresetOverrides::default()
        };
        let preset = Some(self.preset.unwrap_or(InferencePreset::Balanced));
        let resolved =
            resolve_inference(profile, preset, InferenceTask::Predict, &ov).map_err(FfiError::from_vision)?;
        Ok((resolved, per_class_conf))
    }
}

/// Options accepted by `folo_detector_profile_file` and `folo_detector_profile_rgb`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ProfileOptions {
    pub(crate) budget_ms: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    pub(crate) override_preset: Option<InferencePreset>,
    #[serde(default, deserialize_with = "deserialize_opt_task")]
    pub(crate) task: Option<InferenceTask>,
    pub(crate) imgsz: Option<u32>,
    pub(crate) rect: Option<bool>,
    pub(crate) conf: Option<f32>,
    pub(crate) max_det: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    pub(crate) head: Option<HeadMode>,
    pub(crate) warmup: Option<usize>,
    pub(crate) repeats: Option<usize>,
}

impl ProfileOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let Some(json) = raw else { return Ok(Self::default()) };
        serde_json::from_str(json)
            .map_err(|e| FfiError::invalid_config(format!("invalid profile options JSON: {e}")))
    }

    pub(crate) fn to_profile_config(&self, default_imgsz: u32, model_imgsz: u32) -> FfiResult<ProfileConfig> {
        let imgsz = self.imgsz.or_else(|| (default_imgsz != model_imgsz).then_some(default_imgsz));
        let cfg = ProfileConfig {
            budget_ms: self.budget_ms,
            override_preset: self.override_preset,
            task: self.task.unwrap_or(InferenceTask::Predict),
            overrides: PresetOverrides {
                imgsz,
                rect: self.rect,
                conf: self.conf,
                max_det: self.max_det,
                head: self.head,
                ..PresetOverrides::default()
            },
            warmup: self.warmup,
            repeats: self.repeats,
            model_id: None,
            device_label: None,
        };
        cfg.validate().map_err(FfiError::from_vision)?;
        Ok(cfg)
    }
}

/// Options accepted by `folo_tracker_new`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct TrackerOptions {
    pub(crate) high_thresh: Option<f32>,
    pub(crate) low_thresh: Option<f32>,
    pub(crate) new_track_thresh: Option<f32>,
    pub(crate) match_iou: Option<f32>,
    pub(crate) second_match_iou: Option<f32>,
    pub(crate) tentative_match_iou: Option<f32>,
    pub(crate) track_buffer: Option<u32>,
    pub(crate) min_hits: Option<u32>,
    pub(crate) class_aware: Option<bool>,
}

impl TrackerOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<TrackConfig> {
        let opts: Self = match raw {
            Some(json) => serde_json::from_str(json)
                .map_err(|e| FfiError::invalid_config(format!("invalid tracker options JSON: {e}")))?,
            None => Self::default(),
        };
        let d = TrackConfig::default();
        let high_thresh = opts.high_thresh.unwrap_or(d.high_thresh);
        let low_thresh = opts.low_thresh.unwrap_or_else(|| d.low_thresh.min(high_thresh));
        let new_track_thresh = opts.new_track_thresh.unwrap_or_else(|| d.new_track_thresh.max(high_thresh));
        let cfg = TrackConfig {
            high_thresh,
            low_thresh,
            new_track_thresh,
            match_iou: opts.match_iou.unwrap_or(d.match_iou),
            second_match_iou: opts.second_match_iou.unwrap_or(d.second_match_iou),
            tentative_match_iou: opts.tentative_match_iou.unwrap_or(d.tentative_match_iou),
            track_buffer: opts.track_buffer.unwrap_or(d.track_buffer),
            min_hits: opts.min_hits.unwrap_or(d.min_hits),
            class_aware: opts.class_aware.unwrap_or(d.class_aware),
        };
        cfg.validate().map_err(FfiError::from_vision)?;
        Ok(cfg)
    }
}

/// Options accepted by `folo_export`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ExportOptions {
    pub(crate) imgsz: Option<u32>,
    pub(crate) batch: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) dynamic: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) dynamic_batch: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) dynamic_hw: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) half: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) project_neck: bool,
    #[serde(default, deserialize_with = "deserialize_bool_or_null")]
    pub(crate) decode: bool,
    pub(crate) max_det: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    pub(crate) head: Option<HeadMode>,
}

impl ExportOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let Some(json) = raw else { return Ok(Self::default()) };
        serde_json::from_str(json)
            .map_err(|e| FfiError::invalid_config(format!("invalid export options JSON: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

    #[test]
    fn rejects_unknown_keys_and_invalid_enums_and_accepts_null_booleans() {
        assert_eq!(
            LoadOptions::parse(Some(r#"{"devcie":"cpu"}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            LoadOptions::parse(Some(r#"{"imgsz":33}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            PredictOptions::parse(Some(r#"{"preset":"turbo"}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            PredictOptions::parse(Some(r#"{"fusion":"bogus"}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            PredictOptions::parse(Some(r#"{"score":"bogus"}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            PredictOptions::parse(Some(r#"{"unknown":1}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            PredictOptions::parse(Some(r#"{"per_class_conf":{"-1":0.5}}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            TrackerOptions::parse(Some(r#"{"min_hits":0}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            ExportOptions::parse(Some(r#"{"nope":true}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );

        // Null booleans behave identically to omission across all option types.
        assert!(!LoadOptions::parse(Some(r#"{"tensor_cores":null}"#)).unwrap().tensor_cores);
        let po = PredictOptions::parse(Some(r#"{"conf_inclusive":null,"detailed_timing":null}"#)).unwrap();
        assert!(!po.conf_inclusive && !po.detailed_timing);
        let eo = ExportOptions::parse(Some(
            r#"{"dynamic":null,"dynamic_batch":null,"dynamic_hw":null,"half":null,"project_neck":null,"decode":null}"#,
        ))
        .unwrap();
        assert!(!eo.dynamic && !eo.half && !eo.decode && !eo.project_neck);
    }
}
