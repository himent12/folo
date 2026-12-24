//! `folo omni` subcommands and value enums (`synth`, `train`, `rl-train`, `detect`, `diagnose`,
//! `rollout`, `plan`, `bench`, `readiness`, `export`).

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

use super::bounds::{define_args, impl_enum_map};
use super::{ForecastNoiseArg, SplitArg, WorldPolicyArg, WorldSolverArg};

/// `folo omni`: unified Vision + World Model (`FoloOmniModel`) workflows — box-annotated synthetic
/// datasets, joint/vision-only/self-supervised training, single-frame & temporal predictive
/// detection, action-conditioned rollouts, object-aware MPC planning, 6-axis benchmarking, and
/// weight export / inspection.
#[derive(Debug, Args)]
pub struct OmniArgs {
    #[command(subcommand)]
    pub command: OmniCommand,
}

/// Subcommands of `folo omni`.
#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum OmniCommand {
    /// Generate a deterministic box-annotated synthetic world dataset (`<split>_boxes.json` + `.fep` shards)
    /// from any built-in environment.
    Synth(OmniSynthArgs),
    /// Train or resume a unified `FoloOmniModel` (`joint`, `vision-only`, or `world-self-supervised`).
    Train(OmniTrainArgs),
    /// Train or resume a native DreamerV3/TD-MPC2 `OmniActorCritic` policy inside a frozen `FoloOmniModel`
    /// (or latent `LatentOmniModel` with `--vae`).
    #[command(name = "rl-train")]
    RlTrain(OmniRlTrainArgs),
    /// Fit a greedy actor from recorded rewards, actions and detected object motion in replay.
    #[command(name = "rl-fit")]
    RlFit(OmniRlFitArgs),
    /// Detect objects in an image, frame directory, RGB24 stdin stream or dataset episode,
    /// with optional multi-step box anticipation (`--anticipate`).
    Detect(OmniDetectArgs),
    /// Diagnose tiny-object detection quality, task-aligned assignment positives, DFL geometry
    /// ceilings, IoU targets, and pre-NMS scores on a box-annotated world or static vision dataset.
    Diagnose(OmniDiagnoseArgs),
    /// Run an action-conditioned unified rollout via `OmniRolloutEngine` from an image, built-in environment,
    /// or dataset episode, emitting predicted frames, anticipated detections, rewards, and done flags.
    Rollout(OmniRolloutArgs),
    /// Run Object-Aware MPC planning (`exhaustive`, `beam`, `cem`, or `mppi`) via `OmniPlanner` over
    /// repeatable `--objective` specs.
    Plan(OmniPlanArgs),
    /// Evaluate a `.folo` omni checkpoint across the 6-axis `folo-bench::omni` benchmark suite.
    Bench(OmniBenchArgs),
    /// Grade a `.folo` omni checkpoint or built-in baseline across the 8-capability real-world readiness suite.
    Readiness(OmniReadinessArgs),
    /// Export `.folo` omni weights to `f16` or `f32`, or inspect `.folo` header metadata (`--info` / no `--output`).
    Export(OmniExportArgs),
}

/// Capacity scale preset of `folo omni train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniScaleArg {
    /// Compact deterministic scale for fast CPU tests and smoke checks (`folo-omni-tiny`).
    #[value(name = "tiny-test", alias = "tiny", alias = "folo-omni-tiny")]
    TinyTest,
    /// Nano unified Vision-World model (`folo-omni-n`).
    #[default]
    #[value(name = "nano", alias = "n", alias = "folo-omni-n")]
    Nano,
    /// Small unified Vision-World model (`folo-omni-s`).
    #[value(name = "small", alias = "s", alias = "folo-omni-s")]
    Small,
    /// Medium unified Vision-World model (`folo-omni-m`).
    #[value(name = "medium", alias = "m", alias = "folo-omni-m")]
    Medium,
}
impl_enum_map!(OmniScaleArg, "Convert to `folo_omni::OmniScale`.", to_omni_scale -> folo_omni::OmniScale {
    TinyTest => folo_omni::OmniScale::TinyTest, Nano => folo_omni::OmniScale::Nano,
    Small => folo_omni::OmniScale::Small, Medium => folo_omni::OmniScale::Medium,
});

/// Training objective mode of `folo omni train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniTrainModeArg {
    /// Train detection and world-model objectives jointly on a box-annotated world dataset.
    #[default]
    Joint,
    /// Train only the vision detection pathway on a YOLO, COCO, or Pascal VOC dataset.
    #[value(name = "vision-only", alias = "vision_only")]
    VisionOnly,
    /// Train only the self-supervised world-model pathway on a world dataset (no box sidecar required).
    #[value(name = "world-self-supervised", alias = "world_self_supervised")]
    WorldSelfSupervised,
}
impl_enum_map!(OmniTrainModeArg, "Convert to `folo_api::OmniTrainMode`.", to_api_mode -> folo_api::OmniTrainMode {
    Joint => folo_api::OmniTrainMode::Joint, VisionOnly => folo_api::OmniTrainMode::VisionOnly,
    WorldSelfSupervised => folo_api::OmniTrainMode::WorldSelfSupervised,
});

/// Explicit `on` / `off` toggle (used by `folo omni detect --predictive-fusion`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniToggleArg {
    /// Enable World → Vision `PredictiveFusionGate` blending.
    #[default]
    On,
    /// Disable World → Vision `PredictiveFusionGate` blending (for clean A/B comparison).
    Off,
}
impl_enum_map!(OmniToggleArg, "Whether this toggle is enabled.", is_on -> bool { On => true, Off => false });

/// MPC planning strategy of `folo omni plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OmniStrategyArg {
    /// Exact exhaustive tree search over all `A^H` discrete action sequences (bounded by `--samples`).
    Exhaustive,
    /// Batched beam search with on-device branch pruning (`beam` or `beam-search`).
    #[value(name = "beam", alias = "beam-search", alias = "beam_search")]
    Beam,
    /// Cross-Entropy Method over discrete categorical or continuous diagonal Gaussian trajectories.
    Cem,
    /// Model Predictive Path Integral with softmax importance-weighted trajectory updates.
    Mppi,
}
impl_enum_map!(OmniStrategyArg, "Convert to `folo_world::PlannerKind`.", to_planner_kind -> folo_world::PlannerKind {
    Exhaustive => folo_world::PlannerKind::Exhaustive, Beam => folo_world::PlannerKind::BeamSearch,
    Cem => folo_world::PlannerKind::Cem, Mppi => folo_world::PlannerKind::Mppi,
});
impl_enum_map!(OmniStrategyArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Exhaustive => "exhaustive", Beam => "beam", Cem => "cem", Mppi => "mppi",
});

/// Classification loss kind for `folo omni train --cls-loss`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OmniClsLossArg {
    /// Standard binary cross-entropy (with optional `--mal-gamma` focal weighting).
    Bce,
    /// Varifocal Loss (IoU-weighted positives, asymmetric focal negatives; requires `--mal-gamma 0`).
    Vfl,
    /// Quality Focal Loss (continuous IoU quality targets; requires `--mal-gamma 0`).
    Qfl,
}
impl_enum_map!(OmniClsLossArg, "Convert to `folo_vision::loss::ClsLossKind`.", to_cls_loss_kind -> folo_vision::loss::ClsLossKind {
    Bce => folo_vision::loss::ClsLossKind::Bce,
    Vfl => folo_vision::loss::ClsLossKind::Vfl,
    Qfl => folo_vision::loss::ClsLossKind::Qfl,
});
impl_enum_map!(OmniClsLossArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Bce => "bce", Vfl => "vfl", Qfl => "qfl",
});

/// Best-checkpoint selection criterion for `folo omni train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniBestMetricArg {
    /// Select `weights/best.folo` by 1-step validation PSNR (`val-psnr`; or `-val_det_loss` in `vision-only`).
    #[default]
    #[value(name = "val-psnr", alias = "val_psnr")]
    ValPsnr,
    /// Select `weights/best.folo` by lowest validation detection loss (`-val_det_loss`).
    #[value(name = "val-det-loss", alias = "val_det_loss")]
    ValDetLoss,
    /// Select `weights/best.folo` by highest validation `mAP@0.50`.
    #[value(name = "val-map50", alias = "val_map50")]
    ValMap50,
    /// Select `weights/best.folo` by balanced joint composite (`1.0 * val_psnr_1step + 20.0 * val_map50`).
    #[value(name = "joint-composite", alias = "joint_composite")]
    JointComposite,
}
impl_enum_map!(OmniBestMetricArg, "Convert to `folo_omni::OmniBestMetric`.", to_omni_best_metric -> folo_omni::OmniBestMetric {
    ValPsnr => folo_omni::OmniBestMetric::ValPsnr,
    ValDetLoss => folo_omni::OmniBestMetric::ValDetLoss,
    ValMap50 => folo_omni::OmniBestMetric::JointComposite { psnr_weight: 0.0, map50_weight: 1.0 },
    JointComposite => folo_omni::OmniBestMetric::joint_balanced(),
});
impl_enum_map!(OmniBestMetricArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    ValPsnr => "val-psnr", ValDetLoss => "val-det-loss", ValMap50 => "val-map50", JointComposite => "joint-composite",
});

/// RL feature pooling layout for `folo omni rl-train`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OmniRlFeatureModeArg {
    /// Legacy global average/max pooling (`v1` `.folo` compatible).
    #[value(name = "legacy", alias = "legacy-pool", alias = "legacy_pool")]
    Legacy,
    /// Coordinate-moment, motion-dipole, quadrant, and pairwise relational pooling (`GeoSpatial`).
    #[value(name = "geospatial", alias = "geo", alias = "geo-spatial", alias = "geo_spatial")]
    Geospatial,
    /// Compact class geometry with proximity-weighted object relations.
    Relations,
}
impl_enum_map!(OmniRlFeatureModeArg, "Convert to `folo_omni::OmniRlFeatureMode`.", to_feature_mode -> folo_omni::OmniRlFeatureMode {
    Legacy => folo_omni::OmniRlFeatureMode::LegacyPool, Geospatial => folo_omni::OmniRlFeatureMode::GeoSpatial,
    Relations => folo_omni::OmniRlFeatureMode::ObjectRelations,
});
impl_enum_map!(OmniRlFeatureModeArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Legacy => "legacy", Geospatial => "geospatial", Relations => "relations",
});

/// Target precision of `folo omni export`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniExportDtypeArg {
    /// Half-precision (`F16`) unfused `.folo` weights.
    #[default]
    F16,
    /// Single-precision (`F32`) unfused `.folo` weights.
    F32,
}

/// Baseline comparator for `folo omni bench`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniBenchBaselineArg {
    /// Evaluate only the omni model (default).
    #[default]
    None,
    /// Compare head-to-head against a Detector + ByteTracker baseline (`DetectorTrackerOmniEntry`).
    Tracker,
    /// Compare head-to-head against a naive copy-last-frame baseline (`CopyLastOmniEntry`).
    #[value(name = "copy-last", alias = "copy_last")]
    CopyLast,
}

define_args! {
    /// `folo omni synth`.
    pub struct OmniSynthArgs {
        /// Built-in environment name (`arena`, `breakout`, `drive`, `pong`, `snake`, `shooter`, `pacman`,
        /// `fps3d`, `flight3d`, `racer3d`).
        #[arg(long, value_name = "ENV")]
        pub env: String,
        /// Output dataset folder (staged atomically; must not exist or be empty).
        #[arg(long, visible_alias = "output", value_name = "DIR")]
        pub out: PathBuf,
        @synth_counts,
        /// Frame resolution as square `N` or `WxH` (`32..=1024` per side; multiples of 32 match `FoloOmniModel` directly).
        #[arg(long, value_name = "WxH", default_value = "64")]
        pub size: String,
        @synth_policy,
        @val_fraction,
        @seed,
        /// Force continuous action space instead of the environment's default (supported by `arena`, `breakout`,
        /// `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`; rejected on discrete-only envs).
        #[arg(long)]
        pub continuous: bool,
    }
}

define_args! {
    /// `folo omni train`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniTrainArgs {
        /// Dataset folder or manifest (`world.yaml` / folder for `joint` & `world-self-supervised`;
        /// YOLO/COCO/VOC dataset for `vision-only`).
        #[arg(long, visible_alias = "data", value_name = "DIR")]
        pub dataset: PathBuf,
        /// Optional output run directory for saving `weights/best.folo` and `weights/last.folo`.
        #[arg(long, visible_alias = "out", value_name = "DIR")]
        pub output: Option<PathBuf>,
        /// Model capacity preset (`tiny-test`, `nano`, `small`, `medium`).
        #[arg(long, value_enum, default_value_t = OmniScaleArg::Nano)]
        pub scale: OmniScaleArg,
        /// Training objective mode (`joint`, `vision-only`, or `world-self-supervised`).
        #[arg(long, value_enum, default_value_t = OmniTrainModeArg::Joint)]
        pub mode: OmniTrainModeArg,
        @device,
        /// Total training epochs [1..=10000] [default: 50 when `--steps` is omitted].
        #[arg(long, value_name = "N")]
        pub epochs: Option<u32>,
        /// Maximum attempted optimizer step windows to execute [>= 1] (overrides full-epoch budget for step-limited runs).
        #[arg(long, value_name = "N")]
        pub steps: Option<u64>,
        /// Training minibatch size [>= 1].
        #[arg(long, default_value_t = 16)]
        pub batch: usize,
        /// Peak learning rate in (0, 10).
        #[arg(long, default_value_t = 3e-4)]
        pub lr: f64,
        /// Frame resolution as square `N` or `WxH` (`32..=2048`, multiple of 32 per side) [default: dataset resolution, or `64` in `vision-only`].
        #[arg(long, value_name = "WxH")]
        pub size: Option<String>,
        /// Number of past context frames concatenated along channels [1..=64].
        #[arg(long, default_value_t = 4)]
        pub context: usize,
        /// Recurrent spatial bottleneck memory channels (`0` disables memory, or multiple of scale groups in `4..=512`).
        #[arg(long, default_value_t = 0)]
        pub memory_channels: usize,
        /// Symmetric DFL box-boundary margin in pixels [0..=4] (`0` disables; expands GT boxes during detection
        /// training and shrinks predicted boxes on decode for tiny/sub-stride objects).
        #[arg(long, value_name = "PX", default_value_t = 0)]
        pub dfl_margin: u32,
        /// Enable the opt-in stride-4 (`P2`) high-resolution detection branch (`[4, 8, 16, 32]` strides) for small objects.
        #[arg(long)]
        pub p2_head: bool,
        /// Maximum repeat factor for windows containing minority-class entity boxes in `joint` mode [1..=16] (`1` disables).
        #[arg(long, value_name = "N", default_value_t = 1)]
        pub rare_class_oversample: usize,
        /// Enable the curated SOTA accuracy objective preset (`OmniObjectiveConfig::sota()`: motion-aware flow,
        /// V-JEPA cosine + EMA teacher target, 2-frame context blackout corruption, EMA self-perceptual sharpening)
        /// before applying explicit overrides.
        #[arg(long, conflicts_with = "sota_v2")]
        pub sota: bool,
        /// Enable the curated SOTA v2 accuracy objective preset (`OmniObjectiveConfig::sota_v2()`: extends `--sota`
        /// with 2-octave Laplacian pyramid flow loss, two-point Straight-Flow trajectory rectification, Vision->World
        /// soft prior gradient scaling, and small-entity knockout occlusion training) before applying explicit overrides.
        #[arg(long, conflicts_with = "sota")]
        pub sota_v2: bool,
        /// Enable deterministic EMA running-scale balancing between flow and detection losses in `joint` mode.
        #[arg(long)]
        pub adaptive_task_balance: bool,
        /// Location loss for current-frame classes with boxes smaller than one finest detection cell (P3 stride 8 by default, or P2 stride 4 with `--p2-head`; default 0).
        #[arg(long, value_name = "W")]
        pub subcell_weight: Option<f32>,
        /// STAL minimum GT scale in pixels for tiny-object TAL assignment [>= 0] (`0` disables; applies when the geometric mean of the `dfl_margin`-expanded GT width and height is below the threshold).
        #[arg(long, value_name = "PX")]
        pub stal_min_px: Option<f32>,
        /// Candidate selection widens GT sides shorter than this in pixels about their center [>= 0] (`0` disables; default `16`).
        #[arg(long, value_name = "PX")]
        pub min_box_size: Option<f32>,
        /// Detection classification loss kind (`bce`, `vfl`, or `qfl`; `vfl`/`qfl` require `--mal-gamma 0`).
        #[arg(long, value_enum)]
        pub cls_loss: Option<OmniClsLossArg>,
        /// MAL focal exponent `gamma` for `bce` classification loss [0..=5] (`0` disables; incompatible with `vfl`/`qfl`).
        #[arg(long, value_name = "G")]
        pub mal_gamma: Option<f32>,
        /// Varifocal Loss negative weighting factor `alpha` [> 0] (active when `--cls-loss vfl`).
        #[arg(long, value_name = "A")]
        pub vfl_alpha: Option<f32>,
        /// Varifocal Loss focusing exponent `gamma` [>= 0] (active when `--cls-loss vfl`).
        #[arg(long, value_name = "G")]
        pub vfl_gamma: Option<f32>,
        /// Quality Focal Loss focusing exponent `beta` (`0` disables, or `>= 1.0`; active when `--cls-loss qfl`).
        #[arg(long, value_name = "B")]
        pub qfl_beta: Option<f32>,
        /// Normalized Wasserstein Distance weight blended into the box regression loss [0..=1].
        #[arg(long, value_name = "W")]
        pub box_nwd_weight: Option<f32>,
        /// Normalized Wasserstein Distance weight blended into TAL assignment IoU [0..=1].
        #[arg(long, value_name = "W")]
        pub tal_nwd_weight: Option<f32>,
        /// Weight applied to the separate geometric IoU localization-quality head loss [>= 0].
        #[arg(long, value_name = "W")]
        pub iou_loss_weight: Option<f32>,
        /// Motion-aware Rectified Flow salience boost `lambda_motion` [>= 0] (`0` disables).
        #[arg(long, value_name = "W")]
        pub motion_flow_weight: Option<f32>,
        /// 2-octave spectral Laplacian pyramid `x1`-space flow loss weight [>= 0] (`0` disables).
        #[arg(long, value_name = "W")]
        pub laplacian_flow_weight: Option<f32>,
        /// Two-point Straight-Flow trajectory rectification MSE loss weight [>= 0] (`0` disables).
        #[arg(long, value_name = "W")]
        pub flow_straightness_weight: Option<f32>,
        /// Straight-through soft gradient scale `alpha` in [0..=1] on Vision->World perception priors (`1.0` = unscaled).
        #[arg(long, value_name = "SCALE")]
        pub prior_grad_scale: Option<f32>,
        /// Probability of 100%-coverage small/minority entity knockout on corrupted boxed frames [0..=1] (`0` disables).
        #[arg(long, value_name = "P")]
        pub small_entity_knockout_prob: Option<f32>,
        /// V-JEPA directional channel cosine distance weight inside `future_feat` loss [>= 0] (`0` disables).
        #[arg(long, value_name = "W")]
        pub jepa_cosine_weight: Option<f32>,
        /// Use the frozen EMA shadow teacher encoder+neck as the V-JEPA `future_feat` target network.
        #[arg(long, conflicts_with = "no_jepa_use_ema_target")]
        pub jepa_use_ema_target: bool,
        /// Disable the frozen EMA shadow teacher V-JEPA target network (overrides `--sota` / `--sota-v2`).
        #[arg(long, conflicts_with = "jepa_use_ema_target")]
        pub no_jepa_use_ema_target: bool,
        /// Probability of also corrupting `c_last` alongside corrupted `x1` for 2-frame blackout recovery [0..=1].
        #[arg(long, value_name = "P")]
        pub context_corrupt_prob: Option<f32>,
        /// Number of initial epochs (`0..N`) during which `encoder.*` and `neck.*` stay frozen [>= 0].
        #[arg(long, value_name = "N", default_value_t = 0)]
        pub freeze_encoder_epochs: u32,
        /// Differential learning-rate multiplier for `encoder.*` and `neck.*` parameters [> 0].
        #[arg(long, value_name = "SCALE", default_value_t = 1.0)]
        pub encoder_lr_scale: f64,
        /// Differential learning-rate multiplier for `dynamics.*`, `future_adapter.*`, and `object_prior.*` [> 0].
        #[arg(long, value_name = "SCALE", default_value_t = 1.0)]
        pub dynamics_lr_scale: f64,
        /// Checkpoint selection metric for `weights/best.folo` (`val-psnr`, `val-det-loss`, `val-map50`, `joint-composite`).
        #[arg(long, value_enum, default_value_t = OmniBestMetricArg::ValPsnr)]
        pub best_metric: OmniBestMetricArg,
        /// Optional static-image YOLO/COCO/VOC dataset for interleaved Vision + World co-training (`joint` or `world-self-supervised`).
        #[arg(long, value_name = "DIR")]
        pub aux_vision: Option<PathBuf>,
        /// With `--aux-vision`: interleave one static-image vision batch every N world optimizer steps [>= 1] [default: 4].
        #[arg(long, value_name = "N", requires = "aux_vision")]
        pub aux_vision_every: Option<usize>,
        /// With `--aux-vision`: loss weight multiplying the interleaved vision detection loss [> 0] [default: 1.0].
        #[arg(long, value_name = "W", requires = "aux_vision")]
        pub aux_vision_weight: Option<f32>,
        /// Optional frozen `WorldVae` `.folo` file for first-class latent-space `FoloOmniModel` training/resuming.
        #[arg(long, value_name = "PATH")]
        pub vae: Option<PathBuf>,
        /// Disable `PC-PEMA` exponential moving average shadow weights.
        #[arg(long)]
        pub no_ema: bool,
        /// Disable in-loop validation even when a validation split is present.
        #[arg(long)]
        pub no_val: bool,
        /// Run validation every N epochs (`0` disables in-loop validation).
        #[arg(long, default_value_t = 5)]
        pub val_every: u32,
        /// Resume bit-exactly from a saved `.folo` (`folo.task = "omni"`) training checkpoint (`weights/last.folo`).
        #[arg(long, value_name = "CKPT", conflicts_with = "transfer_from")]
        pub resume: Option<PathBuf>,
        /// Warm-start shape-compatible weights from a standalone `folo-vision`, `folo-world`, or `folo-omni` `.folo` file.
        #[arg(long, value_name = "PATH", conflicts_with = "resume")]
        pub transfer_from: Option<PathBuf>,
        @seed,
        @amp,
        @omni_tc,
        /// Arguments given explicitly on the command line (populated by `main` for `--resume` compatibility checks).
        #[arg(skip)]
        pub explicit: Vec<String>,
    }
}

define_args! {
    /// `folo omni rl-train`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniRlTrainArgs {
        /// Path to a frozen `.folo` (`folo.task = "omni"`) world model weights or checkpoint file.
        #[arg(long, value_name = "PATH")]
        pub weights: PathBuf,
        /// Optional frozen `WorldVae` `.folo` file (required when `--weights` is a latent-space omni model; rejected for pixel models).
        #[arg(long, value_name = "PATH")]
        pub vae: Option<PathBuf>,
        /// World dataset folder or `world.yaml` providing real seed trajectories (and optional offline rewards/actions).
        #[arg(long, visible_alias = "data", value_name = "DIR")]
        pub dataset: PathBuf,
        /// Output `.folo` (`folo.task = "omni-rl"`) path for saving the trained `OmniActorCritic` policy.
        #[arg(long, visible_alias = "out", value_name = "PATH")]
        pub output: PathBuf,
        /// Optional existing `omni-rl` `.folo` policy file to warm-start `OmniActorCritic` from.
        #[arg(long, value_name = "PATH")]
        pub resume: Option<PathBuf>,
        /// Imagination reward objective spec (repeatable): `neural-reward[:weight]`, `approach:<actor>:<target>[:weight]`,
        /// `avoid:<actor>:<target>[:weight|<min_dist>:<penalty>]`, `align-axis:<actor>:<target>:<x|y>[:weight]`,
        /// `keep-visible:<class>[:bonus]` [default: `neural-reward`].
        #[arg(long = "objective", value_name = "SPEC")]
        pub objectives: Vec<String>,
        /// Total imagination Actor-Critic update iterations [>= 1].
        #[arg(long, default_value_t = 100)]
        pub iterations: usize,
        /// Parallel imagination rollout batch size `B` per iteration [>= 1].
        #[arg(long, default_value_t = 16)]
        pub batch_size: usize,
        /// Imagination rollout horizon `H` in steps [>= 1].
        #[arg(long, default_value_t = 8)]
        pub horizon: usize,
        /// TD(lambda) discount factor `gamma` [0..=1].
        #[arg(long, default_value_t = 0.99)]
        pub gamma: f32,
        /// TD(lambda) trace parameter `lambda` [0..=1].
        #[arg(long, default_value_t = 0.95)]
        pub lambda: f32,
        /// AdamW learning rate for the Actor network in (0, 10).
        #[arg(long, default_value_t = 3e-4)]
        pub actor_lr: f64,
        /// AdamW learning rate for the Critic ensemble in (0, 10).
        #[arg(long, default_value_t = 3e-4)]
        pub critic_lr: f64,
        /// Weight on offline real-dataset TD(lambda) critic grounding loss [>= 0].
        #[arg(long, default_value_t = 0.25)]
        pub offline_critic_weight: f32,
        /// Weight on offline behavior-cloning NLL anchor loss [>= 0] (`0` disables).
        #[arg(long, default_value_t = 0.0)]
        pub bc_weight: f32,
        /// Guide actions using object motion and returns in replay. Requires
        /// `--ranked` or `--feature-mode relations` and at least two classes. Zero disables it.
        #[arg(long, default_value_t = 0.0)]
        pub relation_weight: f32,
        /// ODE denoising steps per imagined frame [>= 1].
        #[arg(long, default_value_t = 1)]
        pub steps: usize,
        /// ODE solver for imagination rollouts (`euler`, `midpoint`, `heun`, or `unipc2`).
        #[arg(long, value_enum, default_value_t = WorldSolverArg::Euler)]
        pub solver: WorldSolverArg,
        /// Hidden width of Actor and Critic LayerNorm + SiLU MLPs [>= 1] [default: 256].
        #[arg(long, value_name = "N")]
        pub hidden_dim: Option<usize>,
        /// Number of independent distributional critics in the ensemble [1..=16] [default: 2].
        #[arg(long, value_name = "K")]
        pub critics: Option<usize>,
        /// Enable the curated SOTA RL preset (`OmniActorCriticConfig::sota_for_model` + `OmniRlTrainConfig::sota()`:
        /// GeoSpatial pooling, SimNorm-8, 65-bin SymlogTwoHot, discrete Q-critic + Exact Expected-Q, PPO-3,
        /// epistemic curiosity, prioritized replay, FuturePyramid imagination, and fast critic/actor LRs)
        /// before applying explicit overrides.
        #[arg(long)]
        pub sota: bool,
        /// Compare actions from shared replay states using object relations. Defaults to 48
        /// branches and two imagined steps. Use a batch divisible by three for discrete Q
        /// policies, or by two for binary actions and mirrored continuous pairs.
        #[arg(long, conflicts_with = "sota")]
        pub ranked: bool,
        /// RL state feature pooling layout (`legacy`, `geospatial` or `relations`).
        #[arg(long, value_enum)]
        pub feature_mode: Option<OmniRlFeatureModeArg>,
        /// Enable discrete action-value distributional `Q(s, a)` critics with Exact Expected-Q soft policy gradients.
        #[arg(long, conflicts_with = "no_q_critic")]
        pub q_critic: bool,
        /// Disable discrete `Q(s, a)` critics (overrides `--sota` back to state-value `V(s)` critics).
        #[arg(long, conflicts_with = "q_critic")]
        pub no_q_critic: bool,
        /// TD-MPC2 SimNorm simplex group count on penultimate MLP hidden layers [>= 0] (`0` disables; must divide `hidden_dim`).
        #[arg(long, value_name = "N")]
        pub simnorm_groups: Option<usize>,
        /// Enable mixed-precision (`f16` autocast + `GradScaler`) for Critic trunk updates (requires GPU tensor cores).
        #[arg(long, conflicts_with = "no_amp")]
        pub amp: bool,
        /// Explicitly disable mixed-precision training.
        #[arg(long, conflicts_with = "amp")]
        pub no_amp: bool,
        @omni_tc,
        @seed,
        @device,
        /// Arguments given explicitly on the command line. Explicit values override preset defaults.
        #[arg(skip)]
        pub explicit: Vec<String>,
    }
}

define_args! {
    /// `folo omni rl-fit`.
    pub struct OmniRlFitArgs {
        /// Frozen Omni world with a trained detector and at least two classes.
        #[arg(long, value_name = "PATH")]
        pub weights: PathBuf,
        /// Matching frozen WorldVae file, required for latent worlds only.
        #[arg(long, value_name = "PATH")]
        pub vae: Option<PathBuf>,
        /// World dataset folder or world.yaml with rewards and varied actions in its training split.
        #[arg(long, visible_alias = "data", value_name = "DIR")]
        pub dataset: PathBuf,
        /// Greedy .folo policy with an untrained critic. Save outside loose replay splits.
        #[arg(long, visible_alias = "out", value_name = "PATH")]
        pub output: PathBuf,
        @omni_tc,
        @device,
    }
}

// Bound the reusable RGB24 buffer before allocation, including on 32-bit targets.
fn rgb24_size(spec: &str) -> Result<[u32; 2], &'static str> {
    const USAGE: &str = "expected WxH with each side in 1..=8192 (e.g. 1920x1080)";
    let (w, h) = spec.split_once(['x', 'X']).ok_or(USAGE)?;
    let side = |s: &str| s.parse::<u32>().ok().filter(|n| (1..=8192).contains(n)).ok_or(USAGE);
    Ok([side(w)?, side(h)?])
}

define_args! {
    /// `folo omni detect`.
    #[command(allow_negative_numbers = true)]
    #[command(group(clap::ArgGroup::new("input").required(true).args(["image", "frames", "stdin_rgb24", "dataset"])))]
    pub struct OmniDetectArgs {
        @omni_model,
        @omni_vae,
        /// Single RGB image file (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) for single-image detection.
        #[arg(long, value_name = "PATH")]
        pub image: Option<PathBuf>,
        /// Directory of ordered RGB image frames for streaming temporal detection via `TemporalDetectEngine`.
        #[arg(long, value_name = "DIR")]
        pub frames: Option<PathBuf>,
        /// Read tightly packed RGB24 frames from stdin until EOF (1..=8192 per side).
        /// With `--json`, flush one frame record per input.
        #[arg(long, value_name = "WxH", value_parser = rgb24_size)]
        pub stdin_rgb24: Option<[u32; 2]>,
        /// With `--stdin-rgb24`, prefix each frame with a byte (0 = continue, 1 = reset before this frame).
        #[arg(long, requires = "stdin_rgb24", conflicts_with_all = ["image", "frames", "dataset"])]
        pub reset_tags: bool,
        /// World dataset folder or `world.yaml` path to stream an episode through `TemporalDetectEngine`.
        #[arg(long, visible_alias = "data", value_name = "DIR")]
        pub dataset: Option<PathBuf>,
        /// With `--dataset`: dataset split to read the episode from (`val`, `train`, or `test`) [default: val].
        #[arg(long, value_enum, requires = "dataset", conflicts_with_all = ["image", "frames", "stdin_rgb24"])]
        pub split: Option<SplitArg>,
        /// With `--dataset`: 0-based episode index inside the chosen split [default: 0].
        #[arg(long, requires = "dataset", conflicts_with_all = ["image", "frames", "stdin_rgb24"])]
        pub episode: Option<usize>,
        /// Maximum number of frames to process from `--frames`, `--stdin-rgb24` or `--dataset` [>= 1].
        #[arg(long, value_name = "N")]
        pub max_frames: Option<usize>,
        /// Toggle World → Vision `PredictiveFusionGate` temporal fusion (`on` or `off`).
        #[arg(long, value_enum, default_value_t = OmniToggleArg::On)]
        pub predictive_fusion: OmniToggleArg,
        /// Anticipate future object detections for `H` steps via `TemporalDetectEngine::anticipate` (`0` disables).
        #[arg(long, value_name = "H", default_value_t = 0)]
        pub anticipate: usize,
        /// Disable speculative null-action next-frame anticipation during streaming temporal detection
        /// (`TemporalDetectEngine::set_emit_anticipated(false)`); conflicts with `--anticipate > 0`.
        #[arg(long)]
        pub no_anticipate: bool,
        /// Skip reward/done head and 4-level UNet decoder upsampling during speculative next-frame anticipation
        /// (`TemporalDetectEngine::with_emit_reward_done(false)`) for faster pure-detection streaming.
        #[arg(long)]
        pub no_reward_done: bool,
        /// Optional action sequence for `--anticipate`: comma-separated discrete indices/names or JSON list
        /// [default: next logged actions for `--dataset`, else action `0` / zeros].
        #[arg(long, value_name = "SPEC", allow_hyphen_values = true)]
        pub actions: Option<String>,
        /// Detection confidence threshold [0..=1].
        #[arg(long, default_value_t = 0.25)]
        pub conf: f32,
        /// NMS IoU threshold [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        /// Maximum detections kept per frame [>= 1].
        #[arg(long, default_value_t = 300)]
        pub max_det: usize,
        /// Enable strictly causal temporal confidence accumulation (`TemporalConfidenceFilter`) on streaming detections
        /// to boost weak moving targets and suppress recurring small stationary false positives.
        #[arg(long)]
        pub temporal_confidence: bool,
        /// Enable world-prior-guided multi-object tracking (`OmniTracker`) on streaming inputs (`--frames`, `--stdin-rgb24`, `--dataset`).
        #[arg(long)]
        pub track: bool,
        /// With `--track`: maximum consecutive missed frames a coasting track stays in the recovery buffer [default: 30].
        #[arg(long, requires = "track", value_name = "N")]
        pub track_buffer: Option<u32>,
        /// Enable motion-guided adaptive high-resolution crops [0..=16] (`0` disables, `1..=16` bounds crops per frame).
        #[arg(long, value_name = "K", default_value_t = 0)]
        pub adaptive_crops: usize,
        /// With `--adaptive-crops`: crop window size in original-frame pixels as square `N` or `WxH` (`16..=4096` per side) [default: 480].
        #[arg(long, value_name = "WxH")]
        pub crop_size: Option<String>,
        /// With `--adaptive-crops`: optional dedicated `.folo` (`folo.task = "omni"`) detector for crops [default: reuse `--model`].
        #[arg(long, value_name = "PATH")]
        pub crop_model: Option<PathBuf>,
        /// With `--crop-model`: optional `.folo` (`folo.task = "world-vae"`) VAE for a latent `--crop-model` (allows pairing a pixel overview with a latent crop model or distinct VAEs).
        #[arg(long, value_name = "PATH")]
        pub crop_vae: Option<PathBuf>,
        /// With `--adaptive-crops`: comma-separated primary class names or numeric IDs kept from crop detections (e.g. `ball` or `1`).
        #[arg(long, value_name = "CSV")]
        pub crop_classes: Option<String>,
        /// With `--adaptive-crops`: confidence threshold [0..=1] for crop detections [default: `--conf`].
        #[arg(long, value_name = "F")]
        pub crop_conf: Option<f32>,
        /// With `--adaptive-crops`: maximum track-prior crops per frame [0..=K] (`0` disables track priors) [default: `min(1, K)`].
        #[arg(long, value_name = "N")]
        pub crop_track_crops: Option<usize>,
        /// Optional source-pixel overview ROI (`x1,y1,x2,y2`) cropped for the primary model and reprojected into full source coordinates (decoupled from `--adaptive-crops`, which still searches the full source frame).
        #[arg(long, value_name = "X1,Y1,X2,Y2")]
        pub overview_roi: Option<String>,
        @device,
        @omni_tc,
        /// Deterministic RNG seed for temporal priors and anticipation.
        #[arg(long, default_value_t = 0)]
        pub seed: u64,
    }
}

define_args! {
    /// `folo omni rollout`.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image", "dataset"])))]
    pub struct OmniRolloutArgs {
        @omni_model,
        @omni_vae,
        /// Built-in environment name to reset and warm up the context window.
        #[arg(long, value_name = "ENV")]
        pub env: Option<String>,
        /// Single RGB image file to seed the context window (repeated across `context_len`).
        #[arg(long, value_name = "PATH")]
        pub image: Option<PathBuf>,
        /// World dataset folder or `world.yaml` path to seed the context window from an episode.
        #[arg(long, visible_alias = "data", value_name = "DIR")]
        pub dataset: Option<PathBuf>,
        /// With `--dataset`: dataset split to read the seed episode from (`val`, `train`, or `test`) [default: val].
        #[arg(long, value_enum, requires = "dataset", conflicts_with_all = ["env", "image"])]
        pub split: Option<SplitArg>,
        /// With `--dataset`: 0-based episode index inside the chosen split [default: 0].
        #[arg(long, requires = "dataset", conflicts_with_all = ["env", "image"])]
        pub episode: Option<usize>,
        /// With `--env` and no `--actions`: scripted policy generating rollout actions [default: mixed].
        #[arg(long, value_enum, requires = "env", conflicts_with_all = ["image", "dataset"])]
        pub policy: Option<WorldPolicyArg>,
        /// Action sequence: comma-separated discrete indices (`1,2,3`), action names (`up,right,down`),
        /// or JSON list (`[0,1,2]` or `[[0.5,0.2],[-0.5,0.2]]`).
        #[arg(long, value_name = "SPEC", allow_hyphen_values = true)]
        pub actions: Option<String>,
        /// Number of rollout steps [>= 1] [default: length of `--actions`, or 8 when `--actions` is omitted].
        #[arg(long, visible_alias = "steps", value_name = "N")]
        pub horizon: Option<usize>,
        /// Optional directory to save predicted PNG frames (`step_0001.png`, ...).
        #[arg(long, visible_alias = "out", value_name = "DIR")]
        pub out_dir: Option<PathBuf>,
        @omni_ode,
        /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
        #[arg(long, default_value_t = 1.0)]
        pub cfg: f32,
        /// Use previous-frame colors to suppress small RGB fluctuations (pixel models only).
        #[arg(long, conflicts_with = "vae")]
        pub color_feedback: bool,
        /// Correct RGB forecasts from local motion and texture in up to two prior frames (pixel models only).
        #[arg(long, conflicts_with_all = ["color_feedback", "vae"])]
        pub motion_feedback: bool,
        /// Flow initialization. Antithetic uses two solves per step for a single averaged forecast.
        #[arg(long, value_enum, default_value = "gaussian")]
        pub forecast_noise: ForecastNoiseArg,
        /// Use earlier forecasts to smooth sizes, widen uncertain boxes and discount later
        /// scores. Applies --conf before and after refinement. Only affects anticipated
        /// detections, starting at the second step.
        #[arg(long)]
        pub refine_forecast_boxes: bool,
        /// Confidence threshold for decoding anticipated future detections [0..=1].
        #[arg(long, default_value_t = 0.25)]
        pub conf: f32,
        /// NMS IoU threshold for decoding anticipated future detections [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        @device,
        @omni_tc,
        /// Deterministic rollout seed.
        #[arg(long, default_value_t = 0)]
        pub seed: u64,
    }
}

define_args! {
    /// `folo omni plan`.
    #[command(allow_negative_numbers = true)]
    #[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image"])))]
    pub struct OmniPlanArgs {
        @omni_model,
        @omni_vae,
        /// Built-in environment name for closed-loop object-aware MPC.
        #[arg(long, value_name = "ENV")]
        pub env: Option<String>,
        /// Single RGB image file to seed imagined object-aware MPC planning.
        #[arg(long, value_name = "PATH")]
        pub image: Option<PathBuf>,
        /// MPC search strategy (`exhaustive`, `beam`, `cem`, or `mppi`) [default: `beam` for discrete, `cem` for continuous].
        #[arg(long, value_enum)]
        pub strategy: Option<OmniStrategyArg>,
        /// Planning lookahead horizon in steps [>= 1].
        #[arg(long, default_value_t = 4)]
        pub horizon: usize,
        /// Candidate trajectory / sample budget (`num_samples` for `cem`/`mppi`, `max_branches` for `exhaustive`,
        /// or `beam` branch budget) [>= 1].
        #[arg(long, value_name = "N")]
        pub samples: Option<usize>,
        /// Surviving beams kept per step for `--strategy beam` [>= 1] [default: 4].
        #[arg(long, value_name = "K")]
        pub beam_width: Option<usize>,
        /// Optimization rounds for `cem` [default: 3] and `mppi` [default: 1] [>= 1].
        #[arg(long, value_name = "I")]
        pub iterations: Option<usize>,
        /// Top elite trajectories refitted per round for `cem` [>= 1].
        #[arg(long, value_name = "E")]
        pub elites: Option<usize>,
        /// Planning objective spec (repeatable): `neural-reward[:weight]`, `approach:<actor>:<target>[:weight]`,
        /// `avoid:<actor>:<target>[:weight|<min_dist>:<penalty>]`, `align-axis:<actor>:<target>:<x|y>[:weight]`,
        /// `keep-visible:<class>[:bonus]`, `survive[:weight]` [default: `neural-reward`].
        #[arg(long = "objective", value_name = "SPEC")]
        pub objectives: Vec<String>,
        /// Number of closed-loop / imagined control decisions to execute [>= 1].
        #[arg(long, default_value_t = 1)]
        pub steps: usize,
        @discount_term,
        @omni_ode,
        /// Optional trained `OmniActorCritic` `.folo` policy (`folo.task = "omni-rl"`) for TD-MPC2 Policy-Guided MPC
        /// trajectory proposals, BeamSearch prior bonus, and ensemble critic terminal bootstrapping.
        #[arg(long, value_name = "PATH")]
        pub policy: Option<PathBuf>,
        /// With `--policy`: fraction of `cem`/`mppi` trajectories seeded by the Actor policy [0..=1].
        #[arg(long, default_value_t = 0.25)]
        pub policy_prior_fraction: f32,
        /// With `--policy`: prior log-probability weight (`w * log_pi(a|s)`) for `beam` ranking [>= 0].
        #[arg(long, default_value_t = 0.15)]
        pub policy_prior_weight: f32,
        /// Reuse each imagined step's V-JEPA-aligned `FuturePyramid` directly as the next step's Vision->World
        /// prior (`BatchedPriorMode::FuturePyramidReuse`), skipping encoder+neck re-encoding on steps `h >= 1`.
        #[arg(long)]
        pub fast_future_prior: bool,
        /// Extract Actor and terminal Critic RL features directly from `FuturePyramid` on rollout steps `h >= 1`
        /// (`fast_future_rl_features = true`), skipping encoder+neck re-encoding during Policy-Guided MPC.
        #[arg(long)]
        pub fast_future_rl: bool,
        /// Detection confidence threshold used when scoring imagined object detections [0..=1].
        #[arg(long, default_value_t = 0.25)]
        pub conf: f32,
        /// Detection NMS IoU threshold used when scoring imagined object detections [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        @device,
        @omni_tc,
        /// Deterministic master RNG seed.
        #[arg(long, default_value_t = 0)]
        pub seed: u64,
    }
}

define_args! {
    /// `folo omni bench`.
    pub struct OmniBenchArgs {
        @omni_model,
        @omni_vae,
        /// Built-in environment name to benchmark on [default: inferred from the model's classes and action space].
        #[arg(long, value_name = "ENV")]
        pub env: Option<String>,
        /// Number of ground-truth evaluation episodes [>= 1].
        #[arg(long, default_value_t = 4)]
        pub episodes: usize,
        /// Autoregressive rollout and live stress horizon in steps [>= 1].
        #[arg(long, default_value_t = 8)]
        pub horizon: usize,
        /// Stress conditions evaluated on Axis 2 (repeatable or comma-separated `name[:severity]`, e.g.
        /// `occlusion:3,sustained_occlusion:3,noise:3,low_light:3`, `motion_blur:2`, or `none`) [default: `occlusion:3,noise:3,low_light:3`].
        #[arg(long, value_name = "SPEC", value_delimiter = ',')]
        pub stress: Vec<String>,
        /// Head-to-head baseline comparison mode (`none`, `tracker`, or `copy-last`).
        #[arg(long, value_enum, default_value_t = OmniBenchBaselineArg::None)]
        pub baseline: OmniBenchBaselineArg,
        /// Optional standalone vision `.folo` detector for `--baseline tracker` [default: the omni model's own static detector].
        #[arg(long, value_name = "PATH")]
        pub detector: Option<PathBuf>,
        /// Number of counterfactual ACS branch pairs (`0` skips ACS) [default: min(episodes, 4)].
        #[arg(long, value_name = "N")]
        pub counterfactual_pairs: Option<usize>,
        /// Optional closed-loop MPC evaluation episodes for Axis 6 (`0` skips Axis 6).
        #[arg(long, default_value_t = 0)]
        pub mpc_episodes: usize,
        /// Evaluate unprivileged action-free autonomous rollouts (`Axis 3b`) without future ground-truth actions.
        #[arg(long)]
        pub eval_autonomous: bool,
        /// Evaluate passive (action-free) stress detection (`Axis 2b`), passing `prev_action = None` to temporal detection.
        #[arg(long)]
        pub eval_passive_stress: bool,
        @omni_ode,
        /// Detection confidence threshold for mAP scoring [0..=1].
        #[arg(long, default_value_t = 0.001)]
        pub conf: f32,
        /// NMS IoU threshold for detection decoding [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        @device,
        /// Optional JSON file path to save the structured `OmniEvalReport` atomically (must not already exist).
        #[arg(long, visible_alias = "output", value_name = "PATH")]
        pub out: Option<PathBuf>,
        /// Deterministic benchmark seed.
        #[arg(long, default_value_t = 0)]
        pub seed: u64,
    }
}

/// Built-in reference baseline evaluated by `folo omni readiness --baseline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OmniReadinessBaselineArg {
    /// Exact ground-truth simulator upper-bound oracle (`OmniOracleEntry`).
    Oracle,
    /// Naive copy-last-frame lower-bound baseline (`CopyLastOmniEntry`).
    #[value(name = "copy-last", alias = "copy_last")]
    CopyLast,
    /// Single-frame stateless oracle detector (`StatelessOracleVisionEntry`).
    #[value(name = "stateless", alias = "stateless-vision", alias = "stateless_vision")]
    Stateless,
    /// Constant-velocity Kalman + greedy IoU detector+tracker baseline (`DetectorKalmanTrackerEntry`).
    #[value(name = "tracker", alias = "tracker-baseline", alias = "tracker_baseline")]
    Tracker,
}

define_args! {
    /// `folo omni readiness`.
    #[command(group(clap::ArgGroup::new("contestant").required(true).args(["baseline", "weights"])))]
    pub struct OmniReadinessArgs {
        /// Built-in reference baseline to grade (`oracle`, `copy-last`, `stateless`, or `tracker`).
        #[arg(long, value_enum)]
        pub baseline: Option<OmniReadinessBaselineArg>,
        /// Path to a saved `.folo` (`folo.task = "omni"`) weights or checkpoint file to grade.
        #[arg(long, visible_alias = "model", value_name = "PATH")]
        pub weights: Option<PathBuf>,
        /// Built-in environment name [default: `arena` for baselines, or inferred from `--weights`].
        #[arg(long, value_name = "ENV")]
        pub env: Option<String>,
        /// Number of unseen evaluation episodes per readiness probe [>= 1].
        #[arg(long, default_value_t = 2)]
        pub episodes: usize,
        /// Deterministic master RNG seed.
        #[arg(long, default_value_t = 0)]
        pub seed: u64,
        @omni_ode,
        /// Detection confidence threshold for `--weights` mAP scoring [0..=1].
        #[arg(long, default_value_t = 0.001)]
        pub conf: f32,
        /// NMS IoU threshold for `--weights` detection decoding [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        @device,
        /// Optional JSON file path to save the structured `OmniRealWorldScorecard` atomically (must not already exist).
        #[arg(long, visible_alias = "output", value_name = "PATH")]
        pub out: Option<PathBuf>,
    }
}

define_args! {
    /// `folo omni diagnose`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniDiagnoseArgs {
        @omni_model,
        @omni_vae,
        /// Box-annotated world dataset (`world.yaml` + `<split>_boxes.json`) or static vision dataset (YOLO/COCO/VOC).
        #[arg(long, value_name = "DIR")]
        pub dataset: PathBuf,
        /// Dataset split to diagnose (`train`, `val`, or `test`).
        #[arg(long, value_enum, default_value_t = SplitArg::Val)]
        pub split: SplitArg,
        /// Operating confidence threshold for center hits, FP, bucket recalls, and pre-NMS pass rates [0..=1].
        #[arg(long, default_value_t = 0.25)]
        pub conf: f32,
        /// Low confidence floor passed to NMS/top-k decoding so AP curves cover full recall [0..=1].
        #[arg(long, default_value_t = 0.001)]
        pub nms_conf: f32,
        /// NMS IoU threshold for detection decoding [0..=1].
        #[arg(long, default_value_t = 0.7)]
        pub iou: f32,
        /// Maximum detections kept per image after decoding [>= 1].
        #[arg(long, default_value_t = 300)]
        pub max_det: usize,
        /// Euclidean center-distance hit radius in model-input pixels [>= 0].
        #[arg(long, default_value_t = 8.0)]
        pub center_radius: f32,
        /// NWD Gaussian scale constant `C` in model-input pixels (> 0).
        #[arg(long, default_value_t = 12.8)]
        pub nwd_scale: f32,
        /// Override `iou_head` score fusion exponent [0..=1] [default: 0.5 when iou_head is enabled, else 0.0].
        #[arg(long)]
        pub iou_alpha: Option<f32>,
        /// Counterfactual STAL small-target threshold in model-input pixels (`0` = disabled) [>= 0].
        #[arg(long, default_value_t = 0.0)]
        pub stal_min_px: f32,
        /// TAL candidate box widening floor in model-input pixels [>= 0].
        #[arg(long, default_value_t = 16.0)]
        pub min_box_size: f32,
        /// TAL scale-adaptive NWD similarity weight [0..=1].
        #[arg(long, default_value_t = 0.5)]
        pub nwd_weight: f32,
        /// Evaluation batch size [>= 1].
        #[arg(long, default_value_t = 8)]
        pub batch: usize,
        /// Optional cap on evaluated images or frames [>= 1] [default: all images in the split].
        #[arg(long, value_name = "N")]
        pub max_images: Option<usize>,
        @device,
        /// Optional JSON file path to save the structured `OmniDiagnoseReport` atomically (must not already exist).
        #[arg(long, visible_alias = "output", value_name = "PATH")]
        pub out: Option<PathBuf>,
    }
}

define_args! {
    /// `folo omni export`.
    pub struct OmniExportArgs {
        @omni_model,
        /// Target floating-point precision (`f16` or `f32`) when exporting to `--output`.
        #[arg(long, value_enum, default_value_t = OmniExportDtypeArg::F16)]
        pub dtype: OmniExportDtypeArg,
        /// Output `.folo` file path (must not already exist; omitting `--output` inspects header metadata).
        #[arg(long, visible_alias = "out", value_name = "PATH", conflicts_with = "info")]
        pub output: Option<PathBuf>,
        /// Inspect `.folo` omni header metadata without exporting weights.
        #[arg(long, conflicts_with = "output")]
        pub info: bool,
    }
}
