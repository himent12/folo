//! Configuration, metadata, and output types for [`super::OmniRuntime`].

use folo_api::{OmniAxis, OmniPlanObjective, ScoredBox};
use folo_data::world::ActionSpace;
use folo_omni::{OmniActorCriticMeta, OmniPlannerConfig, OmniRlFeatureMode};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig};
use serde::{Deserialize, Deserializer, Serialize};

use crate::detector::{Backend, BackendChoice, FrameFitMode, deserialize_fit_mode, validate_detect_params};
use crate::world::{
    WorldPlanOptions, WorldPlanResult, WorldPrecision, WorldPrecisionChoice, WorldStepOptions,
};

use super::MAX_OMNI_SNAPSHOTS;

/// Maximum user-configurable snapshot table capacity (`<= 1024`) to bound browser GPU/WASM memory.
pub const MAX_OMNI_SNAPSHOTS_CAP: usize = 1024;

/// Maximum passive multi-step anticipation horizon (`<= 64`) to bound browser GPU/WASM work.
pub const MAX_OMNI_ANTICIPATE_HORIZON: usize = 64;

/// Maximum total ODE velocity evaluations (`horizon * denoise_steps * solver_evals`) permitted in
/// a single [`super::OmniRuntime::anticipate_passive_async`] call so browser main-thread and
/// WebGPU work stays bounded even when large `denoise_steps` are requested.
pub const MAX_OMNI_ANTICIPATE_EVALS: usize = 256;

/// Options of [`super::OmniRuntime::load`] and [`super::OmniRuntime::load_from_bytes`]
/// (JS: `FoloOmniLoadOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OmniLoadOptions {
    /// `auto` (default), `webgpu`, or `cpu`.
    pub backend: BackendChoice,
    /// `auto` (default), `f16`, or `f32`. Requesting `f16` casts model weights and tensors to `f16` on
    /// WebGPU when `shader-f16` is available, falling back to `f32` otherwise.
    pub precision: WorldPrecisionChoice,
    /// Optional default ODE solver override (`"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"`).
    pub solver: Option<OdeSolver>,
    /// Optional default ODE denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional initial Philox RNG seed (defaults to `0`).
    pub seed: Option<u64>,
    /// Optional paired `world-vae` `.folo` bytes for latent-space (`latent_space = true`) models.
    #[serde(skip)]
    pub vae_bytes: Option<Vec<u8>>,
    /// Maximum number of live counterfactual snapshots retained before evicting the oldest handle
    /// (defaults to [`MAX_OMNI_SNAPSHOTS`] = `64`; must be in `1..=1024`).
    pub max_snapshots: Option<usize>,
}

impl OmniLoadOptions {
    /// Validate load options before touching the model or GPU.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(0) = self.denoise_steps {
            return Err("denoiseSteps must be >= 1, got 0".into());
        }
        if let Some(cap) = self.max_snapshots
            && (cap == 0 || cap > MAX_OMNI_SNAPSHOTS_CAP)
        {
            return Err(format!("maxSnapshots must be in 1..={MAX_OMNI_SNAPSHOTS_CAP}, got {cap}"));
        }
        Ok(())
    }

    /// Effective bounded snapshot table capacity.
    pub fn resolved_max_snapshots(&self) -> usize {
        self.max_snapshots.unwrap_or(MAX_OMNI_SNAPSHOTS)
    }
}

/// Metadata and runtime diagnostics reported by [`super::OmniRuntime::info`] (JS: `FoloOmniInfo`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniInfo {
    /// Backend in use (`"webgpu"` or `"cpu"`).
    pub backend: Backend,
    /// Device string (`"gpu:0"` or `"cpu"`).
    pub device: String,
    /// GPU adapter name when disclosed on WebGPU (`None` on CPU or when hidden by the browser).
    pub adapter: Option<String>,
    /// Reason `backend: "auto"` fell back to the CPU, if it did.
    pub fallback: Option<String>,
    /// Active floating precision (`"f32"` or `"f16"`).
    pub precision: WorldPrecision,
    /// Reason `precision: "f16"` fell back to `f32`, if it did.
    pub precision_fallback: Option<String>,
    /// Architecture identifier, e.g. `"folo-omni-n"` or `"folo-omni-tiny"`.
    pub arch: String,
    /// Short scale string (`"tiny"`, `"n"`, `"s"`, or `"m"`).
    pub scale: String,
    /// Nominal frame width in pixels.
    pub width: u32,
    /// Nominal frame height in pixels.
    pub height: u32,
    /// Number of object detection classes.
    pub num_classes: usize,
    /// Class names in class index order.
    pub class_names: Vec<String>,
    /// Number of past context frames concatenated along channels.
    pub context_len: usize,
    /// Recurrent `SpatialMemoryCell` bottleneck memory channels (`0` when disabled).
    pub memory_channels: usize,
    /// Whether the auxiliary symlog reward and 2-class done head is enabled.
    pub has_reward_done: bool,
    /// Whether the detection head predicts geometric IoU quality scores.
    pub has_iou_head: bool,
    /// Whether the NMS-free one-to-one (`PeakSuppress`) classification head branch is enabled.
    pub has_o2o: bool,
    /// Whether the model operates in a paired `WorldVae` latent space.
    pub latent_space: bool,
    /// Whether Vision → World `ObjectPriorInjector` conditioning is enabled.
    pub object_prior: bool,
    /// Whether World → Vision `PredictiveFusionGate` temporal fusion is enabled.
    pub predictive_fusion: bool,
    /// Action space accepted by the model.
    pub action_space: ActionSpace,
    /// Total learnable parameter count (including paired `WorldVae` parameters when `latent_space` is `true`).
    pub params: usize,
    /// Whether CPU kernels were compiled with wasm SIMD128.
    pub simd128: bool,
    /// CPU thread count (`1` on wasm32).
    pub threads: usize,
    /// Active default ODE solver (`"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"`).
    pub default_solver: OdeSolver,
    /// Active default ODE denoising step count.
    pub default_denoise_steps: u32,
    /// Active built-in shadow environment name when seeded via `reset_env`, if any.
    pub shadow_env: Option<String>,
    /// Whether `plan` / `plan_and_step` (JS: `planAndStep`) is supported on the active backend
    /// (`true` on CPU and native GPU; `false` on `wasm32` WebGPU, where callers should load with
    /// `{ backend: "cpu" }` to run Object-Aware MPC planning in the browser).
    pub supports_planning: bool,
}

/// Output of single-frame detection ([`super::OmniRuntime::detect_rgba`]; JS: `FoloOmniDetectResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniDetectOutput {
    /// Input image width in pixels.
    pub width: u32,
    /// Input image height in pixels.
    pub height: u32,
    /// Detected boxes in input image pixel coordinates, highest score first.
    pub boxes: Vec<ScoredBox>,
    /// End-to-end detection wall time in milliseconds.
    pub timing_ms: f64,
    /// Backend that executed inference (`"webgpu"` or `"cpu"`).
    pub backend: Backend,
    /// Execution device string (`"gpu:0"` or `"cpu"`).
    pub device: String,
}

/// Output of [`super::OmniRuntime::reset_env`] and [`super::OmniRuntime::reset_rgba`]
/// (JS: `FoloOmniResetResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniResetOutput {
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Initial frame packed as tight RGBA bytes (`width * height * 4`, alpha = 255).
    pub rgba: Vec<u8>,
    /// Initial current-frame detections (empty on synchronous `wasm32` WebGPU reset; call `detect()` or
    /// `detectNext()` for async WebGPU detection readbacks).
    pub detections: Vec<ScoredBox>,
    /// Initial anticipated next-frame detections from the temporal prior, when synchronously available.
    pub anticipated_detections: Vec<ScoredBox>,
    /// Initial predicted next-step reward, when synchronously available.
    pub reward: Option<f32>,
    /// Initial predicted next-step termination probability in `[0, 1]`, when synchronously available.
    pub done_prob: Option<f32>,
    /// Active built-in shadow environment ID when seeded via `reset_env`, else `None`.
    pub shadow_env: Option<String>,
    /// Wall time for the reset in milliseconds.
    pub timing_ms: f64,
}

/// Per-step options for [`super::OmniRuntime::step_async`] (JS: `FoloOmniStepOptions`).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OmniStepOptions {
    /// Optional ODE solver override (`"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"`).
    pub solver: Option<OdeSolver>,
    /// Optional ODE denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional classifier-free guidance scale override (`>= 0`; `1.0` disables CFG).
    pub cfg_scale: Option<f32>,
    /// Confidence threshold in `[0, 1]` for decoding anticipated future detections (default `0.25`).
    pub conf: Option<f32>,
    /// NMS IoU threshold in `[0, 1]` for decoding anticipated future detections (default `0.7`).
    pub iou: Option<f32>,
    /// Maximum anticipated detections kept per step (`>= 1`, default `300`).
    pub max_det: Option<usize>,
    /// Whether to decode `FuturePyramid` into `anticipated_detections` (default `true`).
    pub decode_anticipated: Option<bool>,
}

impl OmniStepOptions {
    /// Resolve ODE sampling configuration against `base`.
    pub fn resolve_sample_config(&self, base: &SampleConfig) -> Result<SampleConfig, String> {
        let ws = WorldStepOptions {
            solver: self.solver,
            denoise_steps: self.denoise_steps,
            cfg_scale: self.cfg_scale,
        };
        ws.apply_to(base)
    }

    /// Validate and build [`NmsConfig`] for decoding anticipated future detections.
    pub fn resolve_nms(&self) -> Result<NmsConfig, String> {
        resolve_simple_nms(self.conf, self.iou, self.max_det)
    }

    /// Whether `FuturePyramid` should be decoded into `anticipated_detections`.
    pub fn decode_anticipated(&self) -> bool {
        self.decode_anticipated.unwrap_or(true)
    }
}

/// Output of one autoregressive FOLO-Omni rollout step ([`super::OmniRuntime::step_async`];
/// JS: `FoloOmniStepResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniStepOutput {
    /// 1-based step index since the last reset.
    pub step: u64,
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Predicted frame packed as tight RGBA bytes (`width * height * 4`, alpha = 255).
    pub rgba: Vec<u8>,
    /// Optional ground-truth RGBA frame from the active shadow environment (for Real vs Model split-screen).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow_rgba: Option<Vec<u8>>,
    /// Optional ground-truth scalar reward from the active shadow environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow_reward: Option<f32>,
    /// Optional ground-truth episode termination flag from the active shadow environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow_done: Option<bool>,
    /// Anticipated next-frame detections decoded directly from `FuturePyramid` with zero pixel re-encoding.
    pub anticipated_detections: Vec<ScoredBox>,
    /// Predicted scalar reward (inverted from symlog), if reward/done head is enabled.
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0, 1]`, if enabled.
    pub done_prob: Option<f32>,
    /// Thresholded termination flag (`done_logit > running_logit`), if enabled.
    pub done: Option<bool>,
    /// End-to-end step wall time in milliseconds.
    pub step_ms: f64,
}

/// Per-frame options for [`super::OmniRuntime::detect_next_rgba`] (JS: `FoloOmniTemporalOptions`).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OmniTemporalOptions {
    /// Confidence threshold in `[0, 1]` (default `0.25`).
    pub conf: Option<f32>,
    /// NMS IoU threshold in `[0, 1]` (default `0.7`).
    pub iou: Option<f32>,
    /// Maximum detections kept (`>= 1`, default `300`).
    pub max_det: Option<usize>,
    /// Enable World → Vision `PredictiveFusionGate` blending for this frame (default `true`).
    pub use_predictive_fusion: Option<bool>,
    /// Optional ODE solver override for the temporal prior step.
    pub solver: Option<OdeSolver>,
    /// Optional ODE denoising step count override (`>= 1`) for the temporal prior step.
    pub denoise_steps: Option<u32>,
    /// How non-matching RGBA frames are fitted to the model's `[width, height]` (`"stretch"` default,
    /// or `"letterbox"` for aspect-preserving webcam/video streams).
    #[serde(default, deserialize_with = "deserialize_fit_mode")]
    pub fit_mode: FrameFitMode,
}

impl OmniTemporalOptions {
    /// Validate and build [`NmsConfig`].
    pub fn resolve_nms(&self) -> Result<NmsConfig, String> {
        resolve_simple_nms(self.conf, self.iou, self.max_det)
    }

    /// Resolve optional ODE sampling override against `base`.
    pub fn resolve_sample_config(&self, base: &SampleConfig) -> Result<SampleConfig, String> {
        let ws = WorldStepOptions { solver: self.solver, denoise_steps: self.denoise_steps, cfg_scale: None };
        ws.apply_to(base)
    }

    /// Whether predictive fusion is enabled (default `true`).
    pub fn use_predictive_fusion(&self) -> bool {
        self.use_predictive_fusion.unwrap_or(true)
    }
}

/// Output of one streaming temporal detection frame ([`super::OmniRuntime::detect_next_rgba`];
/// JS: `FoloOmniTemporalResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniTemporalOutput {
    /// 0-based frame index (`0` on reset, incremented by `1` on each `detect_next_rgba`).
    pub frame_index: u64,
    /// Input image width in pixels.
    pub width: u32,
    /// Input image height in pixels.
    pub height: u32,
    /// Current-frame detections (fused with `PredictiveFusionGate` when `used_prior` is `true`).
    pub detections: Vec<ScoredBox>,
    /// Anticipated next-frame (`t + 1`) detections decoded from the world prior's `FuturePyramid`.
    pub anticipated_detections: Vec<ScoredBox>,
    /// Predicted scalar reward for the next transition, if enabled.
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0, 1]`, if enabled.
    pub done_prob: Option<f32>,
    /// `true` iff `PredictiveFusionGate` fused a world-model prior into `detections`.
    pub used_prior: bool,
    /// End-to-end wall time in milliseconds.
    pub timing_ms: f64,
}

/// Options for action-free passive multi-step anticipation
/// ([`super::OmniRuntime::anticipate_passive_async`]; JS: `FoloOmniAnticipateOptions`).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OmniAnticipateOptions {
    /// Confidence threshold in `[0, 1]` for decoding anticipated detections (default `0.25`).
    pub conf: Option<f32>,
    /// NMS IoU threshold in `[0, 1]` for decoding anticipated detections (default `0.7`).
    pub iou: Option<f32>,
    /// Maximum anticipated detections kept per horizon step (`>= 1`, default `300`).
    pub max_det: Option<usize>,
    /// Optional ODE solver override (`"euler"`, `"midpoint"`, `"heun"`, or `"unipc2"`).
    pub solver: Option<OdeSolver>,
    /// Optional ODE denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
}

impl OmniAnticipateOptions {
    /// Validate and build [`NmsConfig`] for decoding anticipated future detections.
    pub fn resolve_nms(&self) -> Result<NmsConfig, String> {
        resolve_simple_nms(self.conf, self.iou, self.max_det)
    }

    /// Resolve optional ODE sampling override against `base`.
    pub fn resolve_sample_config(&self, base: &SampleConfig) -> Result<SampleConfig, String> {
        let ws = WorldStepOptions { solver: self.solver, denoise_steps: self.denoise_steps, cfg_scale: None };
        ws.apply_to(base)
    }
}

/// One future horizon step returned by [`super::OmniRuntime::anticipate_passive_async`]
/// (JS: `FoloOmniAnticipatedStep`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniAnticipatedStep {
    /// 1-based future horizon offset (`1..=horizon`).
    pub horizon: usize,
    /// Anticipated object detections at this horizon in `[0..width, 0..height]` coordinates
    /// (unmapped to the last committed `detect_next_rgba` frame's `(width, height)` and `fit_mode`,
    /// or `[model_width, model_height]` directly after `reset_env` / `reset_rgba`).
    pub detections: Vec<ScoredBox>,
    /// Predicted scalar reward at this horizon (inverted from symlog), if enabled.
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0, 1]` at this horizon, if enabled.
    pub done_prob: Option<f32>,
}

/// Output of [`super::OmniRuntime::anticipate_passive_async`] (JS: `FoloOmniAnticipateResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniAnticipateOutput {
    /// Coordinate-space width in pixels (last committed `detect_next_rgba` frame width, or model width after reset).
    pub width: u32,
    /// Coordinate-space height in pixels (last committed `detect_next_rgba` frame height, or model height after reset).
    pub height: u32,
    /// Passive forecast steps for `horizon = 1..=H`.
    pub steps: Vec<OmniAnticipatedStep>,
    /// End-to-end wall time in milliseconds.
    pub timing_ms: f64,
}

/// Flexible wire helper accepting both `folo-api` snake_case and JS camelCase field names for
/// [`OmniPlanObjective`].
#[derive(Deserialize)]
#[serde(tag = "kind")]
enum JsOmniPlanObjective {
    #[serde(rename = "neural_reward", alias = "neuralReward")]
    NeuralReward {
        #[serde(default = "default_one")]
        weight: f32,
    },
    #[serde(rename = "approach")]
    Approach {
        #[serde(alias = "actorClass")]
        actor_class: String,
        #[serde(alias = "targetClass")]
        target_class: String,
        #[serde(default = "default_one")]
        weight: f32,
    },
    #[serde(rename = "avoid")]
    Avoid {
        #[serde(alias = "actorClass")]
        actor_class: String,
        #[serde(alias = "hazardClass")]
        hazard_class: String,
        #[serde(alias = "minDistNorm")]
        min_dist_norm: f32,
        penalty: f32,
    },
    #[serde(rename = "align_axis", alias = "alignAxis")]
    AlignAxis {
        #[serde(alias = "actorClass")]
        actor_class: String,
        #[serde(alias = "targetClass")]
        target_class: String,
        axis: OmniAxis,
        #[serde(default = "default_one")]
        weight: f32,
    },
    #[serde(rename = "keep_visible", alias = "keepVisible")]
    KeepVisible {
        #[serde(alias = "className")]
        class_name: String,
        bonus: f32,
    },
}

const fn default_one() -> f32 {
    1.0
}

impl From<JsOmniPlanObjective> for OmniPlanObjective {
    fn from(v: JsOmniPlanObjective) -> Self {
        match v {
            JsOmniPlanObjective::NeuralReward { weight } => Self::NeuralReward { weight },
            JsOmniPlanObjective::Approach { actor_class, target_class, weight } => {
                Self::Approach { actor_class, target_class, weight }
            }
            JsOmniPlanObjective::Avoid { actor_class, hazard_class, min_dist_norm, penalty } => {
                Self::Avoid { actor_class, hazard_class, min_dist_norm, penalty }
            }
            JsOmniPlanObjective::AlignAxis { actor_class, target_class, axis, weight } => {
                Self::AlignAxis { actor_class, target_class, axis, weight }
            }
            JsOmniPlanObjective::KeepVisible { class_name, bonus } => Self::KeepVisible { class_name, bonus },
        }
    }
}

fn deserialize_objectives<'de, D>(deserializer: D) -> Result<Option<Vec<OmniPlanObjective>>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Option::<Vec<JsOmniPlanObjective>>::deserialize(deserializer)?;
    Ok(raw.map(|items| items.into_iter().map(OmniPlanObjective::from).collect()))
}

/// Options of [`super::OmniRuntime::plan`] and [`super::OmniRuntime::plan_and_step`]
/// (JS: `FoloOmniPlanOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct OmniPlanOptions {
    /// Core MPC search parameters (`strategy`, `horizon`, `branches`, `beamWidth`, etc.).
    #[serde(flatten)]
    pub world: WorldPlanOptions,
    /// Object-aware planning objectives (`NeuralReward`, `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).
    #[serde(default, deserialize_with = "deserialize_objectives")]
    pub objectives: Option<Vec<OmniPlanObjective>>,
    /// Confidence threshold in `[0, 1]` for imagined `FuturePyramid` detection decoding (default `0.25`).
    pub conf: Option<f32>,
    /// NMS IoU threshold in `[0, 1]` for imagined `FuturePyramid` detection decoding (default `0.7`).
    pub iou: Option<f32>,
    /// Maximum imagined detections kept per branch/step (`>= 1`, default `300`).
    pub max_det: Option<usize>,
    /// Multiplier applied to optional terminal `OmniActorCritic` bootstrapping (`>= 0`, default `1.0`).
    pub value_weight: Option<f32>,
    /// Fraction of `cem`/`mppi` trajectories seeded by an attached `OmniActorCritic` policy (`[0, 1]`).
    pub policy_prior_fraction: Option<f32>,
    /// Prior log-probability bonus weight (`w * log_pi(a|s)`) for policy-guided `beam` ranking (`>= 0`).
    pub policy_prior_weight: Option<f32>,
    /// Reuse `FuturePyramid` directly as the next step's Vision->World prior (`h >= 1`).
    pub fast_future_prior: Option<bool>,
    /// Extract Actor and terminal Critic RL features directly from `FuturePyramid` (`h >= 1`).
    pub fast_future_rl_features: Option<bool>,
}

impl OmniPlanOptions {
    /// Resolve and strictly validate into `(OmniPlannerConfig, SampleConfig)`.
    pub fn resolve(
        &self,
        action_space: &ActionSpace,
        base_sample: &SampleConfig,
        default_seed: u64,
        class_names: &[String],
        num_classes: usize,
    ) -> Result<(OmniPlannerConfig, SampleConfig), String> {
        let (planner, sample_cfg) = self.world.resolve(action_space, base_sample, default_seed)?;
        let nms = resolve_simple_nms(self.conf, self.iou, self.max_det)?;
        let objectives =
            self.objectives.clone().unwrap_or_else(|| vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]);
        let mut cfg = OmniPlannerConfig::new(planner, objectives)
            .with_nms(nms)
            .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA);
        if let Some(vw) = self.value_weight {
            cfg = cfg.with_value_weight(vw);
        }
        if let Some(frac) = self.policy_prior_fraction {
            cfg = cfg.with_policy_prior_fraction(frac);
        }
        if let Some(pw) = self.policy_prior_weight {
            cfg = cfg.with_policy_prior_weight(pw);
        }
        if let Some(ffp) = self.fast_future_prior {
            cfg = cfg.with_fast_future_prior(ffp);
        }
        if let Some(ffrl) = self.fast_future_rl_features {
            cfg = cfg.with_fast_future_rl_features(ffrl);
        }
        cfg.validate(action_space, class_names, num_classes).map_err(|e| e.to_string())?;
        Ok((cfg, sample_cfg))
    }

    /// Extract per-step decoding overrides for the execution step of `plan_and_step`.
    pub fn to_step_options(&self) -> OmniStepOptions {
        OmniStepOptions {
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            decode_anticipated: Some(true),
            ..Default::default()
        }
    }
}

/// Output of [`super::OmniRuntime::plan_and_step`] (JS: `FoloOmniPlanAndStepResult`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniPlanAndStepOutput {
    /// Object-aware MPC plan selected from the pre-step omni state.
    pub plan: WorldPlanResult,
    /// Autoregressive omni step produced by executing `plan.action`.
    pub step: OmniStepOutput,
}

/// Summary metadata returned by `FoloOmni.loadPolicyFromBytes` (JS: `FoloOmniPolicyInfo`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OmniPolicyInfo {
    /// Always `"folo-omni-rl"`.
    pub family: String,
    /// Schema revision (`1` for legacy `LegacyPool` + `V`-critic, `2` for non-legacy features, `SimNorm` or `Q` critics).
    pub spec: u32,
    /// RL perception feature pooling layout (`"legacy_pool"`, `"geo_spatial"` or `"object_relations"`).
    pub feature_mode: OmniRlFeatureMode,
    /// Input feature dimension expected by the Actor and Critic MLPs.
    pub feature_dim: usize,
    /// MLP hidden width.
    pub hidden_dim: usize,
    /// Number of hidden MLP layers.
    pub num_layers: usize,
    /// Number of distributional critics in the ensemble.
    pub num_critics: usize,
    /// TD-MPC2 SimNorm simplex group count (`0` when disabled).
    pub simnorm_groups: usize,
    /// Whether the policy uses action-value `Q(s, a)` critics (`true`) or state-value `V(s)` critics (`false`).
    pub use_q_critic: bool,
    /// Number of `SymlogTwoHot` distributional bins (e.g. `65` for SOTA v2, `255` for legacy v1).
    pub twohot_bins: usize,
    /// Action space accepted by the policy.
    pub action_space: ActionSpace,
}

impl From<&OmniActorCriticMeta> for OmniPolicyInfo {
    fn from(meta: &OmniActorCriticMeta) -> Self {
        Self {
            family: meta.family.clone(),
            spec: meta.spec,
            feature_mode: meta.config.feature_mode,
            feature_dim: meta.config.feature_dim,
            hidden_dim: meta.config.hidden_dim,
            num_layers: meta.config.num_layers,
            num_critics: meta.config.num_critics,
            simnorm_groups: meta.config.simnorm_groups,
            use_q_critic: meta.config.use_q_critic,
            twohot_bins: meta.config.twohot.num_bins,
            action_space: meta.action_space.clone(),
        }
    }
}

pub(crate) fn resolve_simple_nms(
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<usize>,
) -> Result<NmsConfig, String> {
    let conf = conf.unwrap_or(0.25);
    let iou = iou.unwrap_or(0.7);
    let max_det = max_det.unwrap_or(300);
    validate_detect_params(conf, iou, max_det)?;
    Ok(NmsConfig { conf, iou, max_det, ..NmsConfig::default() })
}
