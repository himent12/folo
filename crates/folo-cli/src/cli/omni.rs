//! `folo omni` subcommands and value enums (`synth`, `train`, `rl-train`, `detect`, `rollout`,
//! `plan`, `bench`, `export`).

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

use super::{SplitArg, WorldPolicyArg, WorldSolverArg};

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
    /// Run single-image detection (`--image`) or streaming temporal predictive detection (`--frames` / `--dataset`)
    /// with optional multi-step box anticipation (`--anticipate`).
    Detect(OmniDetectArgs),
    /// Run an action-conditioned unified rollout via `OmniRolloutEngine` from an image, built-in environment,
    /// or dataset episode, emitting predicted frames, anticipated detections, rewards, and done flags.
    Rollout(OmniRolloutArgs),
    /// Run Object-Aware MPC planning (`exhaustive`, `beam`, `cem`, or `mppi`) via `OmniPlanner` over
    /// repeatable `--objective` specs.
    Plan(OmniPlanArgs),
    /// Evaluate a `.folo` omni checkpoint across the 6-axis `folo-bench::omni` benchmark suite.
    Bench(OmniBenchArgs),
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

impl OmniScaleArg {
    /// Convert to `folo_omni::OmniScale`.
    pub const fn to_omni_scale(self) -> folo_omni::OmniScale {
        match self {
            Self::TinyTest => folo_omni::OmniScale::TinyTest,
            Self::Nano => folo_omni::OmniScale::Nano,
            Self::Small => folo_omni::OmniScale::Small,
            Self::Medium => folo_omni::OmniScale::Medium,
        }
    }
}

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

impl OmniTrainModeArg {
    /// Convert to `folo_api::OmniTrainMode`.
    pub const fn to_api_mode(self) -> folo_api::OmniTrainMode {
        match self {
            Self::Joint => folo_api::OmniTrainMode::Joint,
            Self::VisionOnly => folo_api::OmniTrainMode::VisionOnly,
            Self::WorldSelfSupervised => folo_api::OmniTrainMode::WorldSelfSupervised,
        }
    }
}

/// Explicit `on` / `off` toggle (used by `folo omni detect --predictive-fusion`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniToggleArg {
    /// Enable World → Vision `PredictiveFusionGate` blending.
    #[default]
    On,
    /// Disable World → Vision `PredictiveFusionGate` blending (for clean A/B comparison).
    Off,
}

impl OmniToggleArg {
    /// Whether this toggle is enabled.
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
}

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

impl OmniStrategyArg {
    /// Convert to `folo_world::PlannerKind`.
    pub const fn to_planner_kind(self) -> folo_world::PlannerKind {
        match self {
            Self::Exhaustive => folo_world::PlannerKind::Exhaustive,
            Self::Beam => folo_world::PlannerKind::BeamSearch,
            Self::Cem => folo_world::PlannerKind::Cem,
            Self::Mppi => folo_world::PlannerKind::Mppi,
        }
    }

    /// Canonical lowercase CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exhaustive => "exhaustive",
            Self::Beam => "beam",
            Self::Cem => "cem",
            Self::Mppi => "mppi",
        }
    }
}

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

impl OmniBestMetricArg {
    /// Convert to `folo_omni::OmniBestMetric`.
    pub const fn to_omni_best_metric(self) -> folo_omni::OmniBestMetric {
        match self {
            Self::ValPsnr => folo_omni::OmniBestMetric::ValPsnr,
            Self::ValDetLoss => folo_omni::OmniBestMetric::ValDetLoss,
            Self::ValMap50 => {
                folo_omni::OmniBestMetric::JointComposite { psnr_weight: 0.0, map50_weight: 1.0 }
            }
            Self::JointComposite => folo_omni::OmniBestMetric::joint_balanced(),
        }
    }

    /// Canonical lowercase CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ValPsnr => "val-psnr",
            Self::ValDetLoss => "val-det-loss",
            Self::ValMap50 => "val-map50",
            Self::JointComposite => "joint-composite",
        }
    }
}

/// RL feature pooling layout for `folo omni rl-train`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OmniRlFeatureModeArg {
    /// Legacy global average/max pooling (`v1` `.folo` compatible).
    #[value(name = "legacy", alias = "legacy-pool", alias = "legacy_pool")]
    Legacy,
    /// Coordinate-moment, motion-dipole, quadrant, and pairwise relational pooling (`GeoSpatial`).
    #[value(name = "geospatial", alias = "geo", alias = "geo-spatial", alias = "geo_spatial")]
    Geospatial,
}

impl OmniRlFeatureModeArg {
    /// Convert to `folo_omni::OmniRlFeatureMode`.
    pub const fn to_feature_mode(self) -> folo_omni::OmniRlFeatureMode {
        match self {
            Self::Legacy => folo_omni::OmniRlFeatureMode::LegacyPool,
            Self::Geospatial => folo_omni::OmniRlFeatureMode::GeoSpatial,
        }
    }

    /// Canonical lowercase CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Geospatial => "geospatial",
        }
    }
}

/// Target precision of `folo omni export`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OmniExportDtypeArg {
    /// Half-precision (`F16`) unfused `.folo` weights.
    #[default]
    F16,
    /// Single-precision (`F32`) unfused `.folo` weights.
    F32,
}

/// `folo omni synth`.
#[derive(Debug, Args)]
pub struct OmniSynthArgs {
    /// Built-in environment name (`arena`, `breakout`, `drive`, `pong`, `snake`, `shooter`, `pacman`,
    /// `fps3d`, `flight3d`, `racer3d`).
    #[arg(long, value_name = "ENV")]
    pub env: String,
    /// Output dataset folder (staged atomically; must not exist or be empty).
    #[arg(long, visible_alias = "output", value_name = "DIR")]
    pub out: PathBuf,
    /// Total episodes to generate across `train` and `val` [>= 1].
    #[arg(long, default_value_t = 32)]
    pub episodes: usize,
    /// Maximum rollout steps per episode [>= 1].
    #[arg(long, default_value_t = 32)]
    pub steps: u32,
    /// Frame resolution as square `N` or `WxH` (`32..=1024` per side; multiples of 32 match `FoloOmniModel` directly).
    #[arg(long, value_name = "WxH", default_value = "64")]
    pub size: String,
    /// Scripted policy driving episode rollouts.
    #[arg(long, value_enum, default_value_t = WorldPolicyArg::Mixed)]
    pub policy: WorldPolicyArg,
    /// Fraction of episodes assigned to the `val` split [0..=1].
    #[arg(long, default_value_t = 0.2)]
    pub val_fraction: f32,
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Force continuous action space instead of the environment's default (supported by `arena`, `breakout`,
    /// `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`; rejected on discrete-only envs).
    #[arg(long)]
    pub continuous: bool,
}

/// `folo omni train`.
#[derive(Debug, Args)]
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
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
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
    /// Frame resolution as square `N` or `WxH` (`32..=1024`, multiple of 32 per side) [default: dataset resolution, or `64` in `vision-only`].
    #[arg(long, value_name = "WxH")]
    pub size: Option<String>,
    /// Number of past context frames concatenated along channels [1..=64].
    #[arg(long, default_value_t = 4)]
    pub context: usize,
    /// Recurrent spatial bottleneck memory channels (`0` disables memory, or multiple of scale groups in `4..=512`).
    #[arg(long, default_value_t = 0)]
    pub memory_channels: usize,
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
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Enable mixed-precision training (`f16` autocast + `GradScaler`; requires GPU tensor cores).
    #[arg(long)]
    pub amp: bool,
    /// Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend.
    #[arg(long)]
    pub tensor_cores: bool,
    /// Arguments given explicitly on the command line (populated by `main` for `--resume` compatibility checks).
    #[arg(skip)]
    pub explicit: Vec<String>,
}

/// `folo omni rl-train`.
#[derive(Debug, Args)]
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
    /// ODE denoising steps per imagined frame [>= 1].
    #[arg(long, default_value_t = 1)]
    pub steps: usize,
    /// ODE solver for imagination rollouts (`euler`, `midpoint`, or `heun`).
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
    /// RL state feature pooling layout (`legacy` or `geospatial`).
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
    /// Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend.
    #[arg(long)]
    pub tensor_cores: bool,
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Arguments given explicitly on the command line (populated by `main` for `--sota` LR precedence).
    #[arg(skip)]
    pub explicit: Vec<String>,
}

/// `folo omni detect`.
#[derive(Debug, Args)]
#[command(allow_negative_numbers = true)]
#[command(group(clap::ArgGroup::new("input").required(true).args(["image", "frames", "dataset"])))]
pub struct OmniDetectArgs {
    /// Path to a `.folo` (`folo.task = "omni"`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Single RGB image file (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) for single-image detection.
    #[arg(long, value_name = "PATH")]
    pub image: Option<PathBuf>,
    /// Directory of ordered RGB image frames for streaming temporal detection via `TemporalDetectEngine`.
    #[arg(long, value_name = "DIR")]
    pub frames: Option<PathBuf>,
    /// World dataset folder or `world.yaml` path to stream an episode through `TemporalDetectEngine`.
    #[arg(long, visible_alias = "data", value_name = "DIR")]
    pub dataset: Option<PathBuf>,
    /// With `--dataset`: dataset split to read the episode from (`val`, `train`, or `test`) [default: val].
    #[arg(long, value_enum, requires = "dataset", conflicts_with_all = ["image", "frames"])]
    pub split: Option<SplitArg>,
    /// With `--dataset`: 0-based episode index inside the chosen split [default: 0].
    #[arg(long, requires = "dataset", conflicts_with_all = ["image", "frames"])]
    pub episode: Option<usize>,
    /// Maximum number of frames to process from `--frames` or `--dataset` [>= 1].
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
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend.
    #[arg(long)]
    pub tensor_cores: bool,
    /// Deterministic RNG seed for temporal priors and anticipation.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo omni rollout`.
#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image", "dataset"])))]
pub struct OmniRolloutArgs {
    /// Path to a `.folo` (`folo.task = "omni"`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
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
    /// ODE solver override (`euler`, `midpoint`, or `heun`) [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long, value_name = "K")]
    pub denoise_steps: Option<usize>,
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// Confidence threshold for decoding anticipated future detections [0..=1].
    #[arg(long, default_value_t = 0.25)]
    pub conf: f32,
    /// NMS IoU threshold for decoding anticipated future detections [0..=1].
    #[arg(long, default_value_t = 0.7)]
    pub iou: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend.
    #[arg(long)]
    pub tensor_cores: bool,
    /// Deterministic rollout seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo omni plan`.
#[derive(Debug, Args)]
#[command(allow_negative_numbers = true)]
#[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image"])))]
pub struct OmniPlanArgs {
    /// Path to a `.folo` (`folo.task = "omni"`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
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
    /// Per-step reward discount factor in (0, 1].
    #[arg(long, default_value_t = 0.99)]
    pub discount: f64,
    /// Non-negative penalty subtracted proportionally to predicted termination probability [>= 0].
    #[arg(long, default_value_t = 0.0)]
    pub terminal_penalty: f64,
    /// ODE solver override (`euler`, `midpoint`, or `heun`) [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long, value_name = "K")]
    pub denoise_steps: Option<usize>,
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
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Request hardware GPU cooperative-matrix tensor cores before initializing the GPU backend.
    #[arg(long)]
    pub tensor_cores: bool,
    /// Deterministic master RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo omni bench`.
#[derive(Debug, Args)]
pub struct OmniBenchArgs {
    /// Path to a `.folo` (`folo.task = "omni"`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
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
    /// `occlusion:3,noise:3,low_light:3`, `motion_blur:2`, or `none`) [default: `occlusion:3,noise:3,low_light:3`].
    #[arg(long, value_name = "SPEC", value_delimiter = ',')]
    pub stress: Vec<String>,
    /// Number of counterfactual ACS branch pairs (`0` skips ACS) [default: min(episodes, 4)].
    #[arg(long, value_name = "N")]
    pub counterfactual_pairs: Option<usize>,
    /// Optional closed-loop MPC evaluation episodes for Axis 6 (`0` skips Axis 6).
    #[arg(long, default_value_t = 0)]
    pub mpc_episodes: usize,
    /// ODE solver override (`euler`, `midpoint`, or `heun`) [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long, value_name = "K")]
    pub denoise_steps: Option<usize>,
    /// Detection confidence threshold for mAP scoring [0..=1].
    #[arg(long, default_value_t = 0.001)]
    pub conf: f32,
    /// NMS IoU threshold for detection decoding [0..=1].
    #[arg(long, default_value_t = 0.7)]
    pub iou: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Optional JSON file path to save the structured `OmniEvalReport` atomically (must not already exist).
    #[arg(long, visible_alias = "output", value_name = "PATH")]
    pub out: Option<PathBuf>,
    /// Deterministic benchmark seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo omni export`.
#[derive(Debug, Args)]
pub struct OmniExportArgs {
    /// Path to a `.folo` (`folo.task = "omni"`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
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
