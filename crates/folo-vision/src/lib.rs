//! FOLO detection models, losses, assigners, NMS and metrics.
//!
//! The detection math in this crate works on plain slices and small `Copy` structs, with no tensor types, so the
//! trainer, the predictor, the server and the browser (wasm) can all share it. The loss is the exception: it is
//! differentiable, so it works on folo-core tensors.
//!
//! - [`boxes`]: `xyxy` / `cxcywh` boxes, letterbox mapping, IoU / GIoU / DIoU / CIoU.
//! - [`decode`]: anchor grids and DFL decoding of raw head outputs.
//! - [`nms`]: class-aware batched NMS and the full detector post-process.
//! - [`fusion`]: cluster box fusion after NMS (docs/MODEL.md §9.4), opt-in through [`NmsConfig`].
//! - [`metrics`]: COCO-style mAP, precision / recall / F1, PR curves and a confusion matrix (`docs/METRICS.md`).
//! - [`eval`]: per-image error diagnosis ([`ImageDiagnostics`], [`eval::diagnose_image`], [`eval::worst_images`]),
//!   F1-optimal confidence threshold calibration ([`ThresholdCalibration`], [`OperatingPoint`],
//!   [`ClassThreshold`]) wired into [`Evaluator`], tiny-object evaluation metrics ([`TinyEvaluator`],
//!   [`TinyEvalReport`]), and task-aligned assignment / pre-NMS score diagnostics ([`AssignDiagAccumulator`],
//!   [`AssignDiagReport`]).
//! - [`plots`]: diagnostic images of a run and an evaluation (training curves, PR and F1 curves, confusion matrix,
//!   labels, annotated batches), drawn without a plotting library.
//! - [`cocoeval`]: the full pycocotools `COCOeval` (crowd regions, area buckets, AR) for reporting on COCO splits.
//! - [`assign`]: the task-aligned assigner and DFL target encoding.
//! - [`loss`]: the detection loss (BCE + CIoU + DFL) on folo-core tensors, with autograd. The assigner runs on
//!   host copies of the detached head outputs; that read is the loss's only full-size device-to-host transfer.
//!
//! On top of folo-core / folo-nn, [`model`] defines the detector family itself (`folo-n/s/m/l/x`, docs/MODEL.md):
//! blocks, head, forward pass, fusion, raw prediction and `.folo` weight IO. With folo-data on top of that:
//!
//! - [`train`]: the [`Trainer`] (docs/MODEL.md §8: accumulation, schedule, EMA, clipping, validation,
//!   checkpoints, early stopping, resume) and its docs/API.md event stream.
//! - [`val`]: validation of a model on a dataset split.
//! - [`predict`]: the [`Predictor`] (letterbox, forward, decode, NMS, rescale, with a timing breakdown).
//! - [`preset`]: centralized `fast` / `balanced` / `accurate` inference preset resolution ([`resolve_inference`])
//!   and automatic device/model latency-budget profiling ([`profile_predictor`]).
//! - [`tile`]: SAHI tiled inference ([`TileConfig`], [`Predictor::predict_tiled`]) for small objects in large images.
//! - [`tta`]: Test-Time Augmentation ([`TtaConfig`], [`PredictOptions`], [`Predictor::predict_tta`]) with
//!   multi-scale + horizontal-flip ensembling and cross-view box fusion.
//! - [`track`]: multi-object tracking with ByteTrack, BoT-SORT and OC-SORT ([`ByteTracker`], [`BotSortTracker`],
//!   [`OcSortTracker`], or [`MultiObjectTracker`] over all three) and camera motion compensation
//!   ([`CameraMotion`]), wired into [`Predictor::predict_sequence`] and [`Predictor::predict_sequence_with`].
//! - [`segment`] and [`pose`]: detectors that also outline objects or place keypoints on them, with their losses,
//!   metrics, trainer and files.
//! - [`semseg`]: semantic segmentation, a class for every pixel, on the backbone and neck of a detector.
//! - [`depth`]: monocular depth estimation on a detector's backbone and neck, with its loss, metrics, trainer and files.
//! - [`condense`]: zero-teacher structural model condensation ([`CondenseOptions`], [`CondenseReport`],
//!   [`condense_file`], [`condense_bytes`]) for slimming trained `.folo` detectors.
//! - [`classify`]: image classification on the same backbones: [`classify::FoloClassifier`], its loss, metrics,
//!   training and files.
//! - [`obb`]: oriented (rotated) boxes: [`obb::FoloObbModel`], exact rotated IoU, ProbIoU, rotated NMS, loss, metrics,
//!   training and files.
//! - [`export`]: ONNX export of a fused model ([`export::onnx`]).
//! - [`precompile`]: precompiles, on worker threads, the GPU kernels an earlier run of the same kind and shape
//!   used (docs/GPU.md, Pipeline cache).
//!
//! See `docs/ARCHITECTURE.md` for how this crate fits into FOLO.

macro_rules! config_error_if {
    ($condition:expr, $($message:tt)+) => {
        if $condition {
            return Err($crate::Error::Config(format!($($message)+)));
        }
    };
}

/// Evaluates a sequence of `(condition => message)` config validation guards, returning `Error::Config` on the first true condition.
macro_rules! config_checks {
    ($($cond:expr => $fmt:literal $(, $arg:expr)* $(,)?;)*) => {
        $(if $cond { return Err($crate::Error::Config(format!($fmt $(, $arg)*))); })*
    };
}

/// Compact `Default` implementation for configuration and report structs.
macro_rules! impl_default {
    ($ty:ident { $($f:ident: $v:expr),* $(,)? }) => {
        impl Default for $ty {
            fn default() -> Self {
                Self { $($f: $v),* }
            }
        }
    };
}

/// Compact struct definitions preserving every struct and field doc comment, derive list, and attribute.
macro_rules! pub_structs {
    () => {};
    ($(#[$meta:meta])* $svis:vis struct $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields [$(#[$meta])*] $svis $name [] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$meta:meta])* $svis:vis struct $name:ident < $($rest:tt)*) => {
        $crate::pub_structs!(@sgen [$(#[$meta])*] [$svis] [$name] [] $($rest)*);
    };
    (@sgen $m:tt [$sv:vis] [$n:ident] [$($g:tt)*] > { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields $m $sv $n [<$($g)*>] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    (@sgen $m:tt $sv:tt $n:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::pub_structs!(@sgen $m $sv $n [$($g)* $t] $($rest)*);
    };
    (@fields [$($meta:tt)*] $svis:vis $name:ident [$($g:tt)*] [$($out:tt)*]) => {
        $($meta)*
        $svis struct $name $($g)* { $($out)* }
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @skip($s:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default, skip_serializing_if = $s)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] #[serde(default)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty => $d:literal $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* #[doc = $d] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
}

/// Compact enum definitions preserving every enum and variant doc comment, derive list, and attribute.
macro_rules! pub_enums {
    ($($(#[$meta:meta])* $svis:vis enum $name:ident { $($(#[$vm:meta])* $v:ident $(($($t:ty),* $(,)?))? $(= $disc:expr)? => $d:literal),* $(,)? })*) => {$(
        $(#[$meta])*
        $svis enum $name {
            $(#[doc = $d] $(#[$vm])* $v $(($($t),*))? $(= $disc)?,)*
        }
    )*};
}

/// Compact one-line function/method definitions preserving doc comments, attributes, generics, and `const`.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@gen $m $vis $name [$($g)* $t] $($rest)*);
    };
}
pub(crate) use {config_checks, impl_default, pub_enums, pub_structs, short_fns};

pub mod assign;
pub mod boxes;
pub mod classify;
pub mod cocoeval;
pub mod condense;
pub mod decode;
pub mod depth;
pub mod edges;
mod error;
pub mod eval;
pub mod export;
pub mod fusion;
pub mod loss;
pub mod metrics;
pub mod model;
pub mod nms;
pub mod obb;
pub mod plots;
pub mod pose;
pub mod precompile;
pub mod predict;
pub mod preset;
mod readout;
pub mod segment;
pub mod semseg;
mod task_head;
mod tasks;
#[cfg(test)]
pub(crate) mod test_util;
pub mod tile;
pub mod track;
pub mod train;
pub mod tta;
pub mod val;

pub use assign::{Assignment, TalConfig};
pub use boxes::{Cxcywh, IouKind, Letterbox, Xyxy};
pub use condense::{
    CondenseOptions, CondenseReport, condense_bytes, condense_file, condense_model_file, validate_model_file,
};
pub use decode::Anchors;
pub use edges::{EdgeRefineOptions, LoadedEdgeTable};
pub use error::{Error, Result};
pub use eval::{
    AssignClassDiag, AssignDiagAccumulator, AssignDiagConfig, AssignDiagReport, AssignGroupDiag,
    AssignSizeBucketDiag, ClassThreshold, DistSummary, ImageDiagnostics, OperatingPoint, PreNmsClassScores,
    SizeBucketReport, ThresholdCalibration, TinyClassReport, TinyEvalConfig, TinyEvalReport, TinyEvaluator,
};
pub use fusion::{LoadedRankTable, RankTable};
pub use loss::{
    DistillAnneal, DistillConfig, ImageTargets, LossConfig, LossItems, LossOutput, detection_loss,
};
pub use metrics::{EvalConfig, EvalReport, Evaluator, Truth};
pub use model::v2::{FoloV2Config, FoloV2Model};
pub use model::{Detector, DetectorOutput, FoloModel, HeadOutput, ModelConfig};
pub use nms::{Detection, NmsConfig, NmsKind};
pub use predict::{
    EnsembleConfig, EnsembleFusion, EnsemblePredictor, InputSize, Precision, PredictConfig, Prediction,
    Predictor, PreparedBatch, Timing,
};
pub use preset::{
    CheckpointProfile, CheckpointTier, EffectiveInference, InferencePreset, InferenceProfileReport,
    InferenceProfileRequest, InferenceTask, MultiViewMode, PresetOverrides, PresetProfileEntry,
    ProfileConfig, ResolvedInference, profile_detector, profile_predictor, recommend_profile,
    resolve_inference,
};
pub use tile::{TileConfig, TileMergeMetric, TileRect};
pub use track::{
    AffineWarp, BotSortConfig, BotSortTracker, ByteTracker, CameraMotion, CoastingTrack, FrameContext,
    GmcMethod, MultiObjectTracker, ObbTracker, OcSortConfig, OcSortTracker, PoseSmoother, SequenceFrame,
    TrackConfig, TrackPriorBox, Trackable, Tracked, TrackedDetection, TrackedObb, TrackedPose,
    TrackedSegment, TrackerConfig, TrackerKind,
};
pub use train::{
    AutoBatchPlan, AutoBatchRequest, BatchLimitFactor, LocalExchange, LocalSwarmTrainer, TrainConfig,
    TrainData, TrainOptions, TrainRecipe, Trainer, auto_batch_plan, parse_device_list, probe_batch_size,
    resolve_devices, resume_local_swarm, train_local_swarm,
};
pub use tta::{PredictOptions, TtaConfig};

/// Omit zero-valued optional tuning parameters when serializing configurations.
pub(crate) fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub(crate) use web_time::Instant;
