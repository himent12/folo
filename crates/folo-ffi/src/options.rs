//! Strict JSON option parsers for model loading, prediction, profiling, tracking, and export.

use std::collections::{BTreeMap, BTreeSet};

use folo_api::{InferencePreset, InferenceTask};
use folo_vision::eval::validate_per_class_conf;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_vision::obb::ObbNmsConfig;
pub(crate) use folo_vision::preset::bindings::MAX_MATRIX_NMS_CANDIDATES;
use folo_vision::preset::bindings::{SnakeCase, deserialize_name};
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ProfileConfig, ResolvedInference, resolve_inference,
};
use folo_vision::segment::SegPredictConfig;
use folo_vision::{BotSortConfig, GmcMethod, OcSortConfig, TrackConfig, TrackerConfig, TrackerKind};
use serde::de;
use serde::{Deserialize, Deserializer};

use crate::device::RequestedPrecision;
use crate::error::{FfiError, FfiResult, ensure_ffi, validate_imgsz};
use crate::task::CallOptions;
use crate::types::FoloMaskFormat;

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

fn opt_mask_format<'de, D: Deserializer<'de>>(d: D) -> Result<Option<FoloMaskFormat>, D::Error> {
    let table = [("bits", FoloMaskFormat::Bits), ("bytes", FoloMaskFormat::Bytes)];
    opt_str_enum(d, "mask_format", false, &table, "bits or bytes")
}

/// Fails if any of these known options was given although `target` has no use for it.
fn reject_unused(target: &str, options: &[(&str, bool)]) -> FfiResult<()> {
    match options.iter().find(|(_, given)| *given) {
        Some((name, _)) => {
            Err(FfiError::invalid_config(format!("option `{name}` does not apply to {target}")))
        }
        None => Ok(()),
    }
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
    /// Options accepted by every `folo_*_load` function.
    LoadOptions { device: Option<String>, precision: Option<String>, imgsz: Option<u32>, tensor_cores: Option<bool> }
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
    /// Per-call options accepted by `folo_segment_predict_*` and `folo_pose_predict_*`. The last three are for masks.
    TaskOptions {
        conf: Option<f32>, iou: Option<f32>, imgsz: Option<u32>, @bool rect, max_det: Option<usize>,
        @de("SnakeCase::nms_kind") nms_kind: Option<NmsKind>, multi_label: Option<bool>,
        @de("SnakeCase::per_class_conf") per_class_conf: Option<BTreeMap<u32, f32>>,
        @bool conf_inclusive, @bool detailed_timing,
        mask_threshold: Option<f32>, @de("opt_mask_format") mask_format: Option<FoloMaskFormat>, polygons: Option<bool>,
    }
    /// Per-call options accepted by `folo_classify_predict_*`.
    ClassifyOptions { top_k: Option<usize>, imgsz: Option<u32>, @bool detailed_timing }
    /// Per-call options accepted by `folo_obb_predict_*`.
    ObbOptions {
        conf: Option<f32>, iou: Option<f32>, imgsz: Option<u32>, @bool rect, max_det: Option<usize>,
        classes: Option<Vec<ClassRef>>, @bool agnostic_nms, @bool detailed_timing,
    }
    /// Per-call options accepted by `folo_semseg_predict_*` and `folo_depth_predict_*`.
    MapOptions { imgsz: Option<u32>, @bool rect, @bool detailed_timing }
    /// Options accepted by `folo_tracker_new` and `folo_tracker_new_kind`: those of every tracker, then of BoT-SORT,
    /// then of OC-SORT.
    TrackerOptions {
        high_thresh: Option<f32>, low_thresh: Option<f32>, new_track_thresh: Option<f32>,
        match_iou: Option<f32>, second_match_iou: Option<f32>, tentative_match_iou: Option<f32>,
        track_buffer: Option<u32>, min_hits: Option<u32>, class_aware: Option<bool>,
        gmc: Option<GmcMethod>, fuse_score: Option<bool>, with_reid: Option<bool>, proximity_iou: Option<f32>,
        appearance_dist: Option<f32>, appearance_momentum: Option<f32>, duplicate_iou: Option<f32>,
        delta_t: Option<u32>, inertia: Option<f32>, use_low_scores: Option<bool>,
    }
    /// Options accepted by `folo_export`.
    ExportOptions {
        imgsz: Option<u32>, frame: Option<[u32; 2]>, batch: Option<usize>, @bool dynamic, @bool dynamic_batch, @bool dynamic_hw,
        @bool half, @bool project_neck, @bool decode, max_det: Option<usize>, @de("deserialize_name") head: Option<HeadMode>,
    }
    /// What `folo_postprocess` has to know about the model that gave the rows.
    PostprocessModel {
        classes: Vec<String>, strides: Vec<u32>, reg_max: Option<usize>, in_channels: Option<usize>, arch: Option<String>,
        @bool iou_head, @bool coco_fit,
    }
    /// Per-call options accepted by `folo_postprocess`.
    PostprocessOptions {
        @de("deserialize_name") preset: Option<InferencePreset>, @de("deserialize_name") task: Option<InferenceTask>,
        conf: Option<f32>, iou: Option<f32>, max_det: Option<usize>, multi_label: Option<bool>,
        @de("opt_fusion") fusion: Option<BoxFusion>, fusion_iou: Option<f32>, @de("opt_score") score: Option<ScoreRule>,
        @de("SnakeCase::per_class_conf") per_class_conf: Option<BTreeMap<u32, f32>>, @bool conf_inclusive,
    }
}

/// One entry of the `classes` option: a class id or a class name.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged, expecting = "expected a class id or a class name in `classes`")]
pub(crate) enum ClassRef {
    Id(u32),
    Name(String),
}

impl ClassRef {
    /// The id among a model's class names. An exact name wins over one in another letter case.
    fn resolve(&self, names: &[String]) -> FfiResult<u32> {
        let found = match self {
            Self::Id(id) => Some(*id as usize).filter(|&id| id < names.len()),
            Self::Name(name) => {
                let exact = names.iter().position(|n| n == name);
                exact.or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name)))
            }
        };
        found.map(|id| id as u32).ok_or_else(|| {
            FfiError::invalid_config(match self {
                Self::Id(id) => {
                    format!("classes: the model has no class {id}, its ids are below {}", names.len())
                }
                Self::Name(name) => format!("classes: the model has no class named {name:?}"),
            })
        })
    }
}

fn check_opt_imgsz(imgsz: Option<u32>) -> FfiResult<()> {
    imgsz.map_or(Ok(()), |sz| validate_imgsz(sz, "imgsz"))
}

fn check_nms_bounds(conf: f32, iou: f32, max_det: usize) -> FfiResult<()> {
    check_unit("conf", conf)?;
    check_unit("iou", iou)?;
    ensure_ffi!(max_det > 0, FfiError::invalid_config("max_det must be at least 1"));
    Ok(())
}

impl LoadOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let opts: Self = parse_options(raw, "load")?;
        check_opt_imgsz(opts.imgsz)?;
        Ok(opts)
    }

    pub(crate) fn requested_precision(&self) -> FfiResult<RequestedPrecision> {
        self.precision.as_deref().map_or(Ok(RequestedPrecision::F32), RequestedPrecision::parse)
    }

    pub(crate) fn device_spec(&self) -> &str {
        self.device.as_deref().unwrap_or("auto")
    }
}

macro_rules! impl_parse_options {
    ($($ty:ident => $kind:literal),* $(,)?) => {$(
        impl $ty {
            pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> { parse_options(raw, $kind) }
        }
    )*};
}
impl_parse_options!(
    PredictOptions => "predict", ProfileOptions => "profile", TaskOptions => "predict",
    ClassifyOptions => "predict", ObbOptions => "predict", ExportOptions => "export",
    PostprocessModel => "model", PostprocessOptions => "postprocess",
);

impl TaskOptions {
    /// Thresholds and NMS, checked before any image is read.
    fn nms(&self) -> FfiResult<NmsConfig> {
        let d = NmsConfig::default();
        let nms = NmsConfig {
            conf: self.conf.unwrap_or(d.conf),
            iou: self.iou.unwrap_or(d.iou),
            max_det: self.max_det.unwrap_or(d.max_det),
            nms_kind: self.nms_kind.unwrap_or(d.nms_kind),
            multi_label: self.multi_label.unwrap_or(d.multi_label),
            per_class_conf: self.per_class_conf.clone().filter(|map| !map.is_empty()),
            conf_inclusive: self.conf_inclusive,
            ..d
        };
        check_nms_bounds(nms.conf, nms.iou, nms.max_det)?;
        ensure_ffi!(
            !nms.nms_kind.is_soft(),
            FfiError::invalid_config("nms_kind must be standard or diou for segmentation and pose"),
        );
        if let Some(map) = &nms.per_class_conf {
            validate_per_class_conf(map).map_err(FfiError::from_vision)?;
        }
        check_opt_imgsz(self.imgsz)?;
        Ok(nms)
    }

    pub(crate) fn segment(&self) -> FfiResult<SegPredictConfig> {
        let d = SegPredictConfig::default();
        let mask_threshold = self.mask_threshold.unwrap_or(d.mask_threshold);
        check_unit("mask_threshold", mask_threshold)?;
        Ok(SegPredictConfig { nms: self.nms()?, mask_threshold, polygons: self.polygons == Some(true), ..d })
    }

    pub(crate) fn pose(&self) -> FfiResult<NmsConfig> {
        reject_unused(
            "pose models",
            &[
                ("mask_threshold", self.mask_threshold.is_some()),
                ("mask_format", self.mask_format.is_some()),
                ("polygons", self.polygons.is_some()),
            ],
        )?;
        self.nms()
    }
}

macro_rules! impl_call_options {
    ($($ty:ident { $($rect:ident)? })*) => {$(
        impl $ty {
            pub(crate) fn call(&self) -> CallOptions {
                let rect = false $(|| self.$rect)?;
                CallOptions { imgsz: self.imgsz, rect, detailed_timing: self.detailed_timing }
            }
        }
    )*};
}
impl_call_options!(TaskOptions { rect } ClassifyOptions {} ObbOptions { rect } MapOptions { rect });

impl MapOptions {
    pub(crate) fn parse(raw: Option<&str>) -> FfiResult<Self> {
        let opts: Self = parse_options(raw, "predict")?;
        check_opt_imgsz(opts.imgsz)?;
        Ok(opts)
    }
}

impl ClassifyOptions {
    /// How many classes to name, for a model with `num_classes` of them.
    pub(crate) fn top_k(&self, num_classes: usize) -> FfiResult<usize> {
        let k = self.top_k.unwrap_or(5);
        ensure_ffi!(k > 0, FfiError::invalid_config("top_k must be at least 1"));
        check_opt_imgsz(self.imgsz)?;
        Ok(k.min(num_classes))
    }
}

impl ObbOptions {
    /// Rotated NMS, and the sorted ids of the only classes to look for, if any were asked for. An unknown class is an
    /// error, so that a typo cannot pass for "none found".
    pub(crate) fn resolve(&self, names: &[String]) -> FfiResult<(ObbNmsConfig, Option<Vec<u32>>)> {
        let d = ObbNmsConfig::default();
        let nms = ObbNmsConfig {
            conf: self.conf.unwrap_or(d.conf),
            iou: self.iou.unwrap_or(d.iou),
            max_det: self.max_det.unwrap_or(d.max_det),
            agnostic: self.agnostic_nms,
            ..d
        };
        check_nms_bounds(nms.conf, nms.iou, nms.max_det)?;
        check_opt_imgsz(self.imgsz)?;
        let ids =
            |list: &Vec<ClassRef>| list.iter().map(|c| c.resolve(names)).collect::<FfiResult<BTreeSet<_>>>();
        let classes = self.classes.as_ref().map(ids).transpose()?;
        Ok((nms, classes.map(|ids| ids.into_iter().collect())))
    }
}

fn check_unit(name: &str, v: f32) -> FfiResult<()> {
    ensure_ffi!(
        (0.0..=1.0).contains(&v),
        FfiError::invalid_config(format!("{name} must be in [0, 1], got {v}"))
    );
    Ok(())
}

impl PredictOptions {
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
            ensure_ffi!(
                sigma.is_finite() && sigma > 0.0,
                FfiError::invalid_config(format!("nms_sigma must be finite and > 0, got {sigma}")),
            );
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
    pub(crate) fn parse(raw: Option<&str>, kind: TrackerKind) -> FfiResult<TrackerConfig> {
        let o: Self = parse_options(raw, "tracker")?;
        let track = o.shared();
        let botsort = [
            ("fuse_score", o.fuse_score.is_some()),
            ("with_reid", o.with_reid.is_some()),
            ("proximity_iou", o.proximity_iou.is_some()),
            ("appearance_dist", o.appearance_dist.is_some()),
            ("appearance_momentum", o.appearance_momentum.is_some()),
            ("duplicate_iou", o.duplicate_iou.is_some()),
        ];
        let ocsort = [
            ("delta_t", o.delta_t.is_some()),
            ("inertia", o.inertia.is_some()),
            ("use_low_scores", o.use_low_scores.is_some()),
        ];
        let cfg = match kind {
            TrackerKind::ByteTrack => {
                reject_unused("ByteTrack", &botsort)?;
                reject_unused("ByteTrack", &ocsort)?;
                reject_unused("ByteTrack", &[("gmc", o.gmc.is_some())])?;
                TrackerConfig::ByteTrack(track)
            }
            TrackerKind::BotSort => {
                reject_unused("BoT-SORT", &ocsort)?;
                let d = BotSortConfig::default();
                TrackerConfig::BotSort(BotSortConfig {
                    track,
                    fuse_score: o.fuse_score.unwrap_or(d.fuse_score),
                    gmc: o.gmc.unwrap_or(d.gmc),
                    with_reid: o.with_reid.unwrap_or(d.with_reid),
                    proximity_iou: o.proximity_iou.unwrap_or(d.proximity_iou),
                    appearance_dist: o.appearance_dist.unwrap_or(d.appearance_dist),
                    appearance_momentum: o.appearance_momentum.unwrap_or(d.appearance_momentum),
                    duplicate_iou: o.duplicate_iou.unwrap_or(d.duplicate_iou),
                })
            }
            TrackerKind::OcSort => {
                reject_unused("OC-SORT", &botsort)?;
                let d = OcSortConfig::default();
                TrackerConfig::OcSort(OcSortConfig {
                    track,
                    delta_t: o.delta_t.unwrap_or(d.delta_t),
                    inertia: o.inertia.unwrap_or(d.inertia),
                    use_low_scores: o.use_low_scores.unwrap_or(d.use_low_scores),
                    gmc: o.gmc.unwrap_or(d.gmc),
                })
            }
        };
        cfg.validate().map_err(FfiError::from_vision)?;
        Ok(cfg)
    }

    /// The thresholds of every tracker.
    fn shared(&self) -> TrackConfig {
        let o = self;
        let d = TrackConfig::default();
        let high_thresh = o.high_thresh.unwrap_or(d.high_thresh);
        TrackConfig {
            high_thresh,
            low_thresh: o.low_thresh.unwrap_or_else(|| d.low_thresh.min(high_thresh)),
            new_track_thresh: o.new_track_thresh.unwrap_or_else(|| d.new_track_thresh.max(high_thresh)),
            match_iou: o.match_iou.unwrap_or(d.match_iou),
            second_match_iou: o.second_match_iou.unwrap_or(d.second_match_iou),
            tentative_match_iou: o.tentative_match_iou.unwrap_or(d.tentative_match_iou),
            track_buffer: o.track_buffer.unwrap_or(d.track_buffer),
            min_hits: o.min_hits.unwrap_or(d.min_hits),
            class_aware: o.class_aware.unwrap_or(d.class_aware),
        }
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
            TrackerOptions::parse(Some(r#"{"min_hits":0}"#), TrackerKind::ByteTrack).unwrap_err().status,
            FoloStatus::InvalidConfig
        );
        assert_eq!(
            ExportOptions::parse(Some(r#"{"nope":true}"#)).unwrap_err().status,
            FoloStatus::InvalidConfig
        );

        // Null booleans behave identically to omission across all option types.
        let tc = |json| LoadOptions::parse(Some(json)).unwrap().tensor_cores;
        assert_eq!((tc("{}"), tc(r#"{"tensor_cores":null}"#)), (None, None));
        assert_eq!(
            (tc(r#"{"tensor_cores":false}"#), tc(r#"{"tensor_cores":true}"#)),
            (Some(false), Some(true))
        );
        let po = PredictOptions::parse(Some(r#"{"conf_inclusive":null,"detailed_timing":null}"#)).unwrap();
        assert!(!po.conf_inclusive && !po.detailed_timing);
        let eo = ExportOptions::parse(Some(
            r#"{"dynamic":null,"dynamic_batch":null,"dynamic_hw":null,"half":null,"project_neck":null,"decode":null}"#,
        ))
        .unwrap();
        assert!(!eo.dynamic && !eo.half && !eo.decode && !eo.project_neck);
    }
    #[test]
    fn trackers_take_their_own_options_and_reject_those_of_the_others() {
        use TrackerKind::{BotSort, ByteTrack, OcSort};
        let parse = |raw: &str, kind| TrackerOptions::parse(Some(raw), kind);
        for kind in TrackerKind::ALL {
            assert_eq!(TrackerOptions::parse(None, kind).unwrap(), kind.into());
            // Null means the default, and the other thresholds follow `high_thresh`.
            let cfg = parse(r#"{"high_thresh":0.8,"min_hits":3,"gmc":null,"inertia":null}"#, kind).unwrap();
            let shared =
                TrackConfig { high_thresh: 0.8, new_track_thresh: 0.8, min_hits: 3, ..Default::default() };
            assert_eq!((cfg.kind(), cfg.shared()), (kind, &shared));
        }

        let raw = r#"{"gmc":"none","fuse_score":false,"with_reid":true,"proximity_iou":0.1,"appearance_dist":0.2,"appearance_momentum":0.3,"duplicate_iou":0.4}"#;
        let want = BotSortConfig {
            track: TrackConfig::default(),
            gmc: GmcMethod::None,
            fuse_score: false,
            with_reid: true,
            proximity_iou: 0.1,
            appearance_dist: 0.2,
            appearance_momentum: 0.3,
            duplicate_iou: 0.4,
        };
        assert_eq!(parse(raw, BotSort).unwrap(), TrackerConfig::BotSort(want));
        let raw = r#"{"gmc":"sparse_block_flow","delta_t":5,"inertia":0.4,"use_low_scores":true}"#;
        let want = OcSortConfig {
            track: TrackConfig::default(),
            gmc: GmcMethod::SparseBlockFlow,
            delta_t: 5,
            inertia: 0.4,
            use_low_scores: true,
        };
        assert_eq!(parse(raw, OcSort).unwrap(), TrackerConfig::OcSort(want));

        for (raw, kind, needle) in [
            (r#"{"gmc":"none"}"#, ByteTrack, "`gmc` does not apply to ByteTrack"),
            (r#"{"with_reid":false}"#, ByteTrack, "`with_reid`"),
            (r#"{"delta_t":3}"#, ByteTrack, "`delta_t`"),
            (r#"{"inertia":0.2}"#, BotSort, "`inertia` does not apply to BoT-SORT"),
            (r#"{"fuse_score":true}"#, OcSort, "`fuse_score` does not apply to OC-SORT"),
            (r#"{"gmc":"optical_flow"}"#, BotSort, "optical_flow"),
            (r#"{"appearance_dist":1.5}"#, BotSort, "appearance_dist"),
            (r#"{"delta_t":0}"#, OcSort, "delta_t"),
            (r#"{"kind":"botsort"}"#, BotSort, "kind"),
        ] {
            let err = parse(raw, kind).unwrap_err();
            assert_eq!(err.status, FoloStatus::InvalidConfig, "{raw}");
            assert!(err.message.contains(needle), "{raw}: {}", err.message);
        }
    }

    #[test]
    fn task_options_are_checked_before_any_image_is_read() {
        let parse = |raw: &str| TaskOptions::parse(Some(raw)).unwrap();
        let defaults = TaskOptions::default();
        assert_eq!(defaults.segment().unwrap(), SegPredictConfig::default());
        assert_eq!(defaults.pose().unwrap(), NmsConfig::default());
        let cfg = parse(
            r#"{"conf":0.1,"iou":0.5,"max_det":7,"nms_kind":"diou","multi_label":true,"per_class_conf":{"1":0.6},"conf_inclusive":true,"mask_threshold":0.3,"mask_format":"BYTES","polygons":true}"#,
        );
        assert_eq!(cfg.mask_format, Some(FoloMaskFormat::Bytes));
        let nms = NmsConfig {
            conf: 0.1,
            iou: 0.5,
            max_det: 7,
            nms_kind: NmsKind::Diou,
            multi_label: true,
            per_class_conf: Some([(1, 0.6)].into()),
            conf_inclusive: true,
            ..Default::default()
        };
        let want = SegPredictConfig { nms, mask_threshold: 0.3, polygons: true, probs: false };
        assert_eq!(cfg.segment().unwrap(), want);
        for raw in [
            r#"{"conf":1.5}"#,
            r#"{"iou":-0.1}"#,
            r#"{"max_det":0}"#,
            r#"{"imgsz":65}"#,
            r#"{"nms_kind":"soft_linear"}"#,
        ] {
            let options = parse(raw);
            for err in [options.segment().unwrap_err(), options.pose().unwrap_err()] {
                assert_eq!(err.status, FoloStatus::InvalidConfig, "{raw}");
            }
        }
        let both = parse(r#"{"imgsz":50,"nms_kind":"soft_linear"}"#);
        for err in [both.segment().unwrap_err(), both.pose().unwrap_err()] {
            assert!(err.message.contains("nms_kind"), "{}", err.message);
        }
        assert!(parse(r#"{"mask_threshold":1.1}"#).segment().is_err());
        for raw in [r#"{"mask_threshold":0.5}"#, r#"{"mask_format":"bits"}"#, r#"{"polygons":false}"#] {
            assert!(parse(raw).pose().unwrap_err().message.contains("does not apply to pose"), "{raw}");
        }
        for raw in [r#"{"mask_format":"rle"}"#, r#"{"preset":"fast"}"#, r#"{"per_class_conf":{"0":2.0}}"#] {
            assert_eq!(TaskOptions::parse(Some(raw)).unwrap_err().status, FoloStatus::InvalidConfig, "{raw}");
        }
    }

    #[test]
    fn classify_options_limit_the_list_to_the_classes_of_the_model() {
        let parse = |raw: &str| ClassifyOptions::parse(Some(raw)).unwrap();
        for (raw, classes, want) in [
            ("{}", 1000, 5),
            ("{}", 3, 3),
            (r#"{"top_k":null,"imgsz":null,"detailed_timing":null}"#, 9, 5),
            (r#"{"top_k":1,"imgsz":96}"#, 9, 1),
            (r#"{"top_k":4294967295}"#, 9, 9),
        ] {
            assert_eq!(parse(raw).top_k(classes).unwrap(), want, "{raw}");
        }
        for (raw, needle) in [(r#"{"top_k":0}"#, "top_k"), (r#"{"imgsz":225}"#, "imgsz")] {
            let err = parse(raw).top_k(9).unwrap_err();
            assert!(err.status == FoloStatus::InvalidConfig && err.message.contains(needle), "{raw}");
        }
        for raw in [r#"{"top_k":-1}"#, r#"{"top_k":2.5}"#, r#"{"conf":0.5}"#] {
            let err = ClassifyOptions::parse(Some(raw)).unwrap_err();
            assert_eq!(err.status, FoloStatus::InvalidConfig, "{raw}");
        }
    }

    #[test]
    fn obb_options_find_classes_by_id_and_by_name() {
        let names = ["ship", "Ship", "7", "harbor"].map(String::from);
        let resolve = |raw: &str| ObbOptions::parse(Some(raw))?.resolve(&names);
        assert_eq!(ObbOptions::default().resolve(&names).unwrap(), (ObbNmsConfig::default(), None));
        let raw = r#"{"conf":0.1,"iou":0.5,"max_det":7,"agnostic_nms":true,"classes":null}"#;
        let nms = ObbNmsConfig { conf: 0.1, iou: 0.5, max_det: 7, agnostic: true, ..Default::default() };
        assert_eq!(resolve(raw).unwrap(), (nms, None));

        for (classes, want) in [
            ("[]", vec![]),
            ("[3,0,3]", vec![0, 3]),
            // The exact name first, then the first one in another letter case.
            (r#"["Ship"]"#, vec![1]),
            (r#"["SHIP"]"#, vec![0]),
            (r#"["HARBOR","ship",1,3]"#, vec![0, 1, 3]),
            // A string is a name, also when it looks like an id.
            (r#"["7"]"#, vec![2]),
        ] {
            assert_eq!(resolve(&format!(r#"{{"classes":{classes}}}"#)).unwrap().1, Some(want), "{classes}");
        }
        for (raw, needle) in [
            (r#"{"classes":[4]}"#, "no class 4, its ids are below 4"),
            (r#"{"classes":["ship","boat"]}"#, "no class named \"boat\""),
            (r#"{"classes":[""]}"#, "no class named"),
            (r#"{"classes":[-1]}"#, "a class id or a class name"),
            (r#"{"classes":[0.5]}"#, "a class id or a class name"),
            (r#"{"classes":"ship"}"#, "sequence"),
            (r#"{"conf":1.5}"#, "conf"),
            (r#"{"iou":-0.1}"#, "iou"),
            (r#"{"max_det":0}"#, "max_det"),
            (r#"{"imgsz":65}"#, "imgsz"),
            (r#"{"multi_label":true}"#, "multi_label"),
        ] {
            let err = resolve(raw).unwrap_err();
            assert_eq!(err.status, FoloStatus::InvalidConfig, "{raw}");
            assert!(err.message.contains(needle), "{raw}: {}", err.message);
        }
    }
}
