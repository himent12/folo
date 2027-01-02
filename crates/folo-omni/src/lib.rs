//! **FOLO-Omni** (`folo-omni`): FOLO's unified Vision + World Model architecture, inference
//! runtimes, and Object-Aware GPU MPC planner.
//!
//! Built directly on `folo-core`, `folo-nn`, `folo-gpu`, `folo-data`, `folo-vision`, `folo-world`,
//! and `folo-api` with zero service/async dependencies and 100% `wasm32-unknown-unknown` support:
//!
//! - [`FoloOmniModel`] & [`LatentOmniModel`]: unified Vision + World model coupling perception,
//!   bidirectional Vision ↔ World bridges, and 4-level AdaGN + 2-D RoPE Rectified Flow dynamics.
//! - [`engine`]: unified [`OmniModel`] trait, [`OmniRolloutEngine`] (once-per-step perception
//!   context + `ForwardPlans::run_many` replay), [`TemporalDetectEngine`] (streaming predictive
//!   detection + multi-step box anticipation), [`BatchedOmniRolloutEngine`] (parallel `B`-branch
//!   counterfactual rollouts + single-pass batched [`FuturePyramid`] detection decoding), and
//!   [`detect_image_tiled`] (SAHI-style tiled high-resolution detection), [`engine::adaptive_crop`]
//!   (strictly causal motion-guided adaptive cropping with bounded per-frame cost and full-frame
//!   protection), [`detect_image_tta`]
//!   (multi-scale centered-crop & horizontal-flip Test-Time Augmentation with crop-visibility-aware
//!   Weighted Box Fusion), and [`engine::venue_adapt`] (unsupervised photometric LUT calibration &
//!   GroupNorm-affine TTA).
//! - [`planner`]: [`ObjectAwareBranchScorer`] and [`OmniPlanner`] (`Exhaustive`, `BeamSearch`,
//!   `Cem`, `Mppi`) with zero-shot [`folo_api::OmniPlanObjective`] goal switching and optional
//!   [`folo_world::WorldValueHead`] terminal bootstrapping.
//! - [`io`]: unified `.folo` container persistence (`folo.task = "omni"`) with `wasm32`-clean byte
//!   loading and native atomic save/inspect/F16 export.

// Attach the actual dimensions only on failure, borrowing the input once.
macro_rules! expect_dims {
    ($input:expr, $method:ident, $($expected:tt)+) => {{
        let tensor = &$input;
        tensor.$method().map_err(|_| {
            $crate::OmniError::Invalid(format!("{}, got {:?}", format_args!($($expected)+), tensor.dims()))
        })
    }};
}

/// Compact `Default` implementations preserving attributes and exact initializer expressions.
macro_rules! impl_default {
    () => {};
    ($(#[$m:meta])* $ty:ty => { $($body:tt)* }; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $($body)* }
        }
        $crate::impl_default!($($rest)*);
    };
    ($(#[$m:meta])* $ty:ty => $body:expr; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $body }
        }
        $crate::impl_default!($($rest)*);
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
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @skip($s:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = $s)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
}

/// Compact enum definitions preserving every enum and variant doc comment, derive list, and attribute.
macro_rules! pub_enums {
    () => {};
    ($(#[$meta:meta])* $svis:vis enum $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_enums!(@v [$(#[$meta])*] $svis $name [] $($body)*);
        $crate::pub_enums!($($rest)*);
    };
    (@v [$($meta:tt)*] $svis:vis $name:ident [$($out:tt)*]) => {
        $($meta)*
        $svis enum $name { $($out)* }
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident { $($(#[$fm:meta])* $f:ident: $ft:ty $(=> $fd:literal)?),* $(,)? } $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v { $($(#[doc = $fd])? $(#[$fm])* $f: $ft,)* },] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident ( $($(#[$fm:meta])* $t:ty),* $(,)? ) $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v($($(#[$fm])* $t),*), ] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident $(= $disc:expr)? $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v $(= $disc)?,] $($($r)*)?);
    };
}

/// Compact one-line function/method definitions preserving doc comments, attributes, generics, and `const`.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@cgen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@cgen $m $vis $name [$($g)* $t] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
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
pub(crate) use {impl_default, pub_enums, pub_structs, short_fns};

pub mod config;
pub mod engine;
pub mod error;
pub mod io;
pub mod model;
pub mod objective;
pub mod planner;
pub mod rl;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;
pub mod uncertainty;

pub use config::{MAX_BRIDGE_LOOPS, MAX_DFL_MARGIN, OmniModelConfig, OmniScale, OmniScaleSpec};
pub use engine::{
    AdaptiveCropConfig, AdaptiveCropOutput, AdaptiveCropProposal, AdaptiveCropProposer, AdaptiveCropRunner,
    AdaptiveCropStats, AnticipatedStep, AutonomousForecastMode, BatchedOmniRolloutEngine, BatchedOmniState,
    BatchedOmniStep, BatchedPriorMode, ClassHorizonConsensus, ConfidenceFilterStats, CropOrigin,
    CropTrackHint, CutEvaluation, DiverseFutureConfig, DiverseFutureMetrics, DiverseFutureResult,
    DiverseNoiseStrategy, FutureBranch, FutureDecodeSource, FutureNoiseStrategy, FutureStepSample,
    HorizonConsensus, MAX_ADAPTIVE_CROPS, MAX_LOG_ODDS_CLAMP, MAX_PERSISTENCE_OCCLUDED_FRAMES,
    MAX_PERSISTENCE_SLOTS, MAX_STATIONARY_WINDOW, MotionDiffMode, MultiFutureConfig, MultiFutureForecast,
    MultiFutureForecaster, NormAffineSnapshot, OmniModel, OmniReflexRunner, OmniResizePolicy,
    OmniRolloutEngine, OmniRolloutState, OmniRolloutStep, OmniSampleOutput, OmniTileConfig, OmniTiledOutput,
    OmniTrackConfig, OmniTracker, OmniTtaConfig, OmniTtaOutput, OutcomeMode, PersistentObjectSlot,
    PredictedTrackHint, ReflexOutput, SceneCutEvent, SceneCutGuardConfig, StreamCutGuard,
    TemporalConfidenceConfig, TemporalConfidenceFilter, TemporalDetectEngine, TemporalDetectOutput,
    TemporalPersistenceConfig, VenueAdaptConfig, VenueAdaptReport, VenueColorCalibrator, VenueColorProfile,
    adapt_group_norm_affine, cluster_trajectories, compute_horizon_consensus, compute_latent_spread,
    detect_image_tiled, detect_image_tta, merge_full_and_crop_detections, sample_diverse_futures,
    sample_diverse_noise, sample_initial_noise, sample_next_frame_omni, trajectory_distance,
    unmap_tile_detections,
};
pub use error::{OmniError, Result};
pub use io::{
    OMNI_FAMILY, OMNI_FORMAT_SPEC, OMNI_TASK, OmniWeightsMeta, load_omni_weights_from_bytes, omni_task_kind,
    validate_omni_header_tensors, write_omni_weights_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{
    export_omni_f16, inspect_omni_meta, load_omni_weights, load_omni_weights_with_extra, save_omni_weights,
};
pub use model::{
    ActionForecastSampling, ActionPriorHead, ActionPriorOutput, BridgeStepModulator, ConvGnSilu,
    DiffBottleneckAttnBlock, EquilibriumBridgeOutput, FoloOmniModel, FuturePyramid, FuturePyramidAdapter,
    GnResBlock, LatentOmniModel, MemoryWriteGate, ObjectPriorInjector, OmniBoxBranch, OmniClsBranch,
    OmniDetectHead, OmniDynamicsCore, OmniHeadLevel, OmniNeck, OmniNeckFeatures, OmniO2oLevel,
    OmniPerceptionContext, OmniPerceptionEncoder, OmniRewardDoneHead, OmniSppf, OmniVelocityOutput,
    PerceptionPyramid, PredictiveFusionGate, PredictiveFusionLevel, bridge_damping_omega,
    bridge_step_mod_dim, damped_relax_neck, fused_omni_ops_enabled, set_fused_omni_ops_enabled,
};
pub use objective::{
    OmniLoss, OmniLossValues, OmniObjective, OmniObjectiveConfig, apply_current_action_dropout,
    build_motion_salience_map, build_object_weight_map, build_pseudo_saliency_weight_map,
    combine_frame_boxes, combine_object_and_motion_weight_map, corrupt_span_with_fixed_rects,
    corrupt_target_frames, corrupt_target_frames_with_boxes, corrupt_target_frames_with_boxes_in_space,
    frame_box_to_occlusion_rect, jepa_future_feat_loss, mix_feature_style,
};
pub use planner::{ObjectAwareBranchScorer, OmniPlanReport, OmniPlanner, OmniPlannerConfig};
#[cfg(not(target_arch = "wasm32"))]
pub use rl::{
    DetectorMotionPolicy, OmniCollectReport, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainReport,
    OmniRlTrainer, OmniSteeringPolicy, OmniSteeringState, inspect_omni_actor_critic_meta,
    load_omni_actor_critic, save_omni_actor_critic,
};
pub use rl::{
    OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OMNI_RL_TASK, OmniActorCritic, OmniActorCriticConfig,
    OmniActorCriticMeta, OmniCriticAgg, OmniCriticEnsemble, OmniCriticNet, OmniPolicyDist, OmniPolicyHead,
    OmniQCriticEnsemble, OmniQCriticNet, OmniRlFeatureMode, OmniRlFeatures, ReturnNormalizer,
    compute_imagination_lambda_returns, compute_survival_weights, expected_q_actor_loss,
    extract_rl_features_from_batched_state, extract_rl_features_from_batched_state_mode,
    extract_rl_features_from_ctx, extract_rl_features_from_ctx_mode, extract_rl_features_from_future,
    extract_rl_features_from_future_mode, extract_rl_features_from_state,
    extract_rl_features_from_state_mode, load_omni_actor_critic_from_bytes, omni_rl_task_kind, simnorm,
    write_omni_actor_critic_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{
    FrozenVisionTeacher, OcclusionHorizonScore, OcclusionPersistenceConfig, OcclusionPersistenceReport,
    OmniAdaptScope, OmniBestMetric, OmniCheckpointParts, OmniDiagnoseConfig, OmniDiagnoseReport,
    OmniEpochReport, OmniResumed, OmniStepBudgetOutcome, OmniTrainConfig, OmniTrainSummary, OmniTrainer,
    PseudoLabelConfig, PseudoLabelReport, PseudoLabelTeacher, TransferReport, VisionTeacherConfig,
    diagnose_omni_vision_dataset, diagnose_omni_world_split, evaluate_occlusion_persistence,
    filter_temporal_boxes, frame_box_iou, inspect_omni_checkpoint, pseudo_label_world_dataset,
    resume_omni_checkpoint, save_omni_checkpoint, transfer_from_world_or_vision, vae_fingerprint,
};
pub use uncertainty::{
    CHI2_4DOF_95, CHI2_4DOF_99, CHI2_4DOF_999, CalibratedDetection, DEFAULT_EMA_ALPHA, ForecastBoxFilter,
    FusedBoxPair, FusedTemporalBox, FusionReliabilityPolicy, GaussianBox, KalmanBoxFusionConfig,
    KalmanBoxFusionOutput, OmniCalibration, OmniEnsembleOutput, PredictiveUncertainty, SURPRISE_EPS,
    SurpriseTracker, TELEMETRY_LEN, TemporalFusionSource, binary_entropy_and_bald_mi,
    binary_nll_at_temperature, calibrate_detections, compute_surprise_and_gating, dfl_box_uncertainty,
    dfl_box_uncertainty_at, dfl_box_uncertainty_from_logits, fit_conformal_threshold, fit_horizon_decay,
    fit_temperature_binary, fuse_gaussian_box_pair, fuse_temporal_detections, fuse_temporal_gaussian_boxes,
    gaussian_box_mahalanobis_sq, gaussian_box_w2_sq, image_frame_energy, no_prior_uncertainty,
    sample_next_frame_omni_ensemble, stale_prior_uncertainty,
};

#[cfg(test)]
pub(crate) mod test_util {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad};
    use folo_data::Image;
    use folo_nn::Module;
    use folo_world::WorldActionConfig;

    use crate::{FoloOmniModel, OmniModelConfig, OmniScale};

    crate::short_fns! {
        pub fn gpu_ctx() -> Option<(Device, folo_gpu::GpuContext)> => { let ctx = folo_gpu::GpuContext::shared().ok()?; if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() { return None; } Some((folo_gpu::init().ok()?, ctx)) };
        pub fn gpu() -> Option<Device> => gpu_ctx().map(|(d, _)| d);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn private_gpu_with(ord: usize, enable_f16: Option<bool>) -> Option<(Device, folo_gpu::GpuContext)> {
        let mut opts = folo_gpu::GpuOptions::from_env();
        if let Some(f16) = enable_f16 {
            opts.enable_f16 = f16;
        }
        let ctx = match folo_gpu::GpuContext::with_options(&opts) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("note: skipping GPU test, no adapter: {e}");
                return None;
            }
        };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
            return None;
        }
        let dev = Device::Gpu(ord);
        folo_gpu::register(ctx.clone(), dev).ok()?;
        Some((dev, ctx))
    }

    crate::short_fns! {
        pub fn to_cpu_f32(t: &Tensor) -> Vec<f32> => t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        pub fn tensor_bits(t: &Tensor) -> Vec<u32> => to_cpu_f32(t).into_iter().map(f32::to_bits).collect();
        pub fn sq_mean_sum(ts: &[&Tensor]) -> Tensor => ts.iter() .map(|t| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap()) .reduce(|acc, x| acc.add(&x).unwrap()) .expect("non-empty tensor slice");
        pub fn max_diff(a: &Tensor, b: &Tensor) -> f32 => { let (av, bv) = (to_cpu_f32(a), to_cpu_f32(b)); assert_eq!(av.len(), bv.len(), "max_diff len mismatch"); av.iter().zip(bv).fold(0.0f32, |acc, (&x, y)| { let d = (x - y).abs(); if acc.is_nan() || !x.is_finite() || !y.is_finite() || d.is_nan() { f32::NAN } else { acc.max(d) } }) };
        pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) => { let (g, w) = (to_cpu_f32(got), to_cpu_f32(want)); assert_eq!(g.len(), w.len(), "{label} len"); for (i, (&a, &b)) in g.iter().zip(&w).enumerate() { assert!(a.is_finite() && (a - b).abs() <= atol + rtol * b.abs(), "{label}[{i}]: {a} vs {b}"); } };
        pub fn tiny_disc_cfg(num_classes: usize) -> OmniModelConfig => OmniModelConfig::new( OmniScale::TinyTest, [32, 32], num_classes, 2, WorldActionConfig::Discrete { num_actions: 4 }, );
        pub fn perturb_zero_inits(m: &FoloOmniModel, std: f32, include_o2o: bool, rng: &mut Rng) => { let _ng = no_grad(); for (n, p) in m.named_parameters() { if n.contains("spatial_proj.") || n.contains("cond_fc2.") || n.contains("out_conv.") || n.contains("film.proj.") || n.contains("fuse_out.") || n.ends_with(".gamma") || (include_o2o && n.contains("detect_head.o2o.")) { p.copy_from(&Tensor::randn(p.dims(), 0.0, std, rng)).unwrap(); } } };
        pub fn make_img(phase: u8) -> Image => { let mut data = Vec::with_capacity(32 * 32 * 3); for y in 0..32u32 { for x in 0..32u32 { data.extend_from_slice(&[ ((x * 7 + phase as u32 * 19) & 0xFF) as u8, ((y * 11 + phase as u32 * 31) & 0xFF) as u8, (((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8, ]); } } Image { width: 32, height: 32, data } };
    }
}
