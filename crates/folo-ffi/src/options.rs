//! Strict JSON option parsers for detector loading, prediction, profiling, tracking, and export.

use std::collections::BTreeMap;

use folo_api::{InferencePreset, InferenceTask};
use folo_vision::TrackConfig;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsKind;
pub(crate) use folo_vision::preset::bindings::MAX_MATRIX_NMS_CANDIDATES;
use folo_vision::preset::bindings::{SnakeCase, deserialize_name};
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ProfileConfig, ResolvedInference, resolve_inference,
};
use serde::de;
use serde::{Deserialize, Deserializer};

use crate::device::RequestedPrecision;
use crate::error::{FfiError, FfiResult, validate_imgsz};

fn parse_options<'a, T: Deserialize<'a> + Default>(raw: Option<&'a str>, kind: &str) -> FfiResult<T> {
    let Some(json) = raw else { return Ok(T::default()) };
    serde_json::from_str(json)
        .map_err(|e| FfiError::invalid_config(format!("invalid {kind} options JSON: {e}")))
}

/// Deserialize a boolean flag accepting JSON `null` as `false` (consistent with all optional fields).
fn bool_or_null<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(d)?.unwrap_or(false))
}

fn opt_str_enum<'de, D: Deserializer<'de>, T: Copy>(
    d: D,
    label: &str,
    replace_underscore: bool,
    table: &[(&str, T)],
    expected: &str,
) -> Result<Option<T>, D::Error> {
    let Some(s) = Option::<String>::deserialize(d)? else { return Ok(None) };
    let mut norm = s.trim().to_ascii_lowercase();
    if replace_underscore {
        norm = norm.replace('_', "-");
    }
    table
        .iter()
        .find(|&&(k, _)| k == norm)
        .map(|&(_, v)| Some(v))
        .ok_or_else(|| de::Error::custom(format!("unknown {label} `{norm}` (expected {expected})")))
}

fn opt_fusion<'de, D: Deserializer<'de>>(d: D) -> Result<Option<BoxFusion>, D::Error> {
    use BoxFusion as F;
    opt_str_enum(
        d,
        "fusion",
        false,
        &[("none", F::None), ("vote", F::Vote), ("dfl", F::Dfl), ("sebf", F::Sebf), ("w2", F::W2)],
        "none, vote, dfl, sebf, or w2",
    )
}

fn opt_score<'de, D: Deserializer<'de>>(d: D) -> Result<Option<ScoreRule>, D::Error> {
    use ScoreRule as S;
    opt_str_enum(
        d,
        "score",
        true,
        &[
            ("none", S::None),
            ("consensus", S::Consensus),
            ("elc", S::Elc),
            ("dfl-consensus", S::DflConsensus),
            ("dfl-repulse", S::DflRepulse),
            ("dfl-cgr", S::DflCgr),
            ("dfl-cgr-diou", S::DflCgrDiou),
            ("dfl-loop", S::DflLoop),
            ("dfl-rank", S::DflRank),
        ],
        "none, consensus, elc, dfl-consensus, dfl-repulse, dfl-cgr, dfl-cgr-diou, dfl-loop, or dfl-rank",
    )
}

macro_rules! opt_structs {
    ($($(#[$m:meta])* $name:ident { $($body:tt)* })*) => {$( opt_structs!(@s [$(#[$m])*] $name [] $($body)*); )*};
    (@s [$($m:tt)*] $name:ident [$($out:tt)*]) => {
        $($m)* #[derive(Clone, Debug, Default, Deserialize)] #[serde(default, deny_unknown_fields)]
        pub(crate) struct $name { $($out)* }
    };
    (@s $m:tt $n:ident [$($o:tt)*] @bool $f:ident $(, $($r:tt)*)?) => {
        opt_structs!(@s $m $n [$($o)* #[serde(default, deserialize_with = "bool_or_null")] pub(crate) $f: bool,] $($($r)*)?);
    };
    (@s $m:tt $n:ident [$($o:tt)*] @de($de:literal) $f:ident: $t:ty $(, $($r:tt)*)?) => {
        opt_structs!(@s $m $n [$($o)* #[serde(default, deserialize_with = $de)] pub(crate) $f: $t,] $($($r)*)?);
    };
    (@s $m:tt $n:ident [$($o:tt)*] $f:ident: $t:ty $(, $($r:tt)*)?) => {
        opt_structs!(@s $m $n [$($o)* pub(crate) $f: $t,] $($($r)*)?);
    };
}

opt_structs! {
    /// Options accepted by `folo_detector_load`.
    LoadOptions { device: Option<String>, precision: Option<String>, imgsz: Option<u32>, @bool tensor_cores }
    /// Per-call prediction options accepted by `folo_detector_predict_*`.
    PredictOptions {
        @de("deserialize_name") preset: Option<InferencePreset>, conf: Option<f32>, iou: Option<f32>,
        imgsz: Option<u32>, max_det: Option<usize>, rect: Option<bool>, @de("deserialize_name") head: Option<HeadMode>,
        @de("opt_fusion") fusion: Option<BoxFusion>, fusion_iou: Option<f32>, @de("opt_score") score: Option<ScoreRule>,
        @de("SnakeCase::nms_kind") nms_kind: Option<NmsKind>, nms_sigma: Option<f32>,
        iou_alpha: Option<f32>, iou_rank_blend: Option<f32>, refine_edges: Option<bool>, multi_label: Option<bool>,
        @de("SnakeCase::per_class_conf") per_class_conf: Option<BTreeMap<u32, f32>>,
        @bool conf_inclusive, @bool detailed_timing,
    }
    /// Options accepted by `folo_detector_profile_file` and `folo_detector_profile_rgb`.
    ProfileOptions {
        budget_ms: Option<f64>, @de("deserialize_name") override_preset: Option<InferencePreset>,
        @de("deserialize_name") task: Option<InferenceTask>, imgsz: Option<u32>, rect: Option<bool>,
        conf: Option<f32>, max_det: Option<usize>, @de("deserialize_name") head: Option<HeadMode>,
        warmup: Option<usize>, repeats: Option<usize>,
    }
    /// Options accepted by `folo_tracker_new`.
    TrackerOptions {
        high_thresh: Option<f32>, low_thresh: Option<f32>, new_track_thresh: Option<f32>,
        match_iou: Option<f32>, second_match_iou: Option<f32>, tentative_match_iou: Option<f32>,
        track_buffer: Option<u32>, min_hits: Option<u32>, class_aware: Option<bool>,
    }
    /// Options accepted by `folo_export`.
    ExportOptions {
        imgsz: Option<u32>, batch: Option<usize>, @bool dynamic, @bool dynamic_batch, @bool dynamic_hw,
        @bool half, @bool project_neck, @bool decode, max_det: Option<usize>, @de("deserialize_name") head: Option<HeadMode>,
    }
}

impl LoadOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let opts: Self = parse_options(raw, "load")?;
        if let Some(sz) = opts.imgsz {
            validate_imgsz(sz, "imgsz")?;
        }
        Ok(opts)
    }

    pub(crate) fn requested_precision(&self) -> FfiResult<RequestedPrecision> {
        self.precision.as_deref().map_or(Ok(RequestedPrecision::F32), RequestedPrecision::parse)
    }

    pub(crate) fn device_spec(&self) -> &str {
        self.device.as_deref().unwrap_or("auto")
    }
}

impl PredictOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        parse_options(raw, "predict")
    }

    pub(crate) fn resolve(
        &self,
        profile: &CheckpointProfile,
        default_imgsz: u32,
    ) -> FfiResult<(ResolvedInference, Option<BTreeMap<u32, f32>>)> {
        let mut nms_kind = self.nms_kind;
        if let Some(sigma) = self.nms_sigma {
            let Some(NmsKind::SoftGaussian { sigma: current } | NmsKind::MatrixGaussian { sigma: current }) =
                &mut nms_kind
            else {
                return Err(FfiError::invalid_config(
                    "nms_sigma only applies when nms_kind is soft_gaussian or matrix_gaussian",
                ));
            };
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(FfiError::invalid_config(format!(
                    "nms_sigma must be finite and > 0, got {sigma}"
                )));
            }
            *current = sigma;
        }
        let per_class_conf = match &self.per_class_conf {
            Some(map) => {
                validate_per_class_conf(map).map_err(FfiError::from_vision)?;
                (!map.is_empty()).then(|| map.clone())
            }
            None => None,
        };
        let ov = PresetOverrides {
            imgsz: self.imgsz.or_else(|| (default_imgsz != profile.imgsz).then_some(default_imgsz)),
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

impl ProfileOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        parse_options(raw, "profile")
    }

    pub(crate) fn to_profile_config(&self, default_imgsz: u32, model_imgsz: u32) -> FfiResult<ProfileConfig> {
        let cfg = ProfileConfig {
            budget_ms: self.budget_ms,
            override_preset: self.override_preset,
            task: self.task.unwrap_or(InferenceTask::Predict),
            overrides: PresetOverrides {
                imgsz: self.imgsz.or_else(|| (default_imgsz != model_imgsz).then_some(default_imgsz)),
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

impl TrackerOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<TrackConfig> {
        let o: Self = parse_options(raw, "tracker")?;
        let d = TrackConfig::default();
        let high_thresh = o.high_thresh.unwrap_or(d.high_thresh);
        let cfg = TrackConfig {
            high_thresh,
            low_thresh: o.low_thresh.unwrap_or_else(|| d.low_thresh.min(high_thresh)),
            new_track_thresh: o.new_track_thresh.unwrap_or_else(|| d.new_track_thresh.max(high_thresh)),
            match_iou: o.match_iou.unwrap_or(d.match_iou),
            second_match_iou: o.second_match_iou.unwrap_or(d.second_match_iou),
            tentative_match_iou: o.tentative_match_iou.unwrap_or(d.tentative_match_iou),
            track_buffer: o.track_buffer.unwrap_or(d.track_buffer),
            min_hits: o.min_hits.unwrap_or(d.min_hits),
            class_aware: o.class_aware.unwrap_or(d.class_aware),
        };
        cfg.validate().map_err(FfiError::from_vision)?;
        Ok(cfg)
    }
}

impl ExportOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        parse_options(raw, "export")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

    #[test]
    fn rejects_unknown_keys_and_invalid_enums_and_accepts_null_booleans() {
        for raw in [r#"{"devcie":"cpu"}"#, r#"{"imgsz":33}"#] {
            assert_eq!(LoadOptions::parse(Some(raw)).unwrap_err().status, FoloStatus::InvalidConfig, "{raw}");
        }
        for raw in [
            r#"{"preset":"turbo"}"#,
            r#"{"fusion":"bogus"}"#,
            r#"{"score":"bogus"}"#,
            r#"{"unknown":1}"#,
            r#"{"per_class_conf":{"-1":0.5}}"#,
        ] {
            assert_eq!(
                PredictOptions::parse(Some(raw)).unwrap_err().status,
                FoloStatus::InvalidConfig,
                "{raw}"
            );
        }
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
