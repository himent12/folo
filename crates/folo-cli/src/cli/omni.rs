//! `folo omni` subcommands and value enums (`synth`, `train`, `rl-train`, `detect`, `diagnose`,
//! `rollout`, `plan`, `bench`, `readiness`, `export`).

use std::path::PathBuf;

use super::bounds::{define_args, define_subcommands, define_value_enums, impl_enum_map};
use super::{SplitArg, WorldPolicyArg, WorldSolverArg};

define_args! {
    /// `folo omni`: unified Vision + World Model (`FoloOmniModel`) workflows — box-annotated synthetic
    /// datasets, joint/vision-only/self-supervised training, single-frame & temporal predictive
    /// detection, action-conditioned rollouts, object-aware MPC planning, 6-axis benchmarking, and
    /// weight export / inspection.
    pub struct OmniArgs { #[command(subcommand)] pub command: OmniCommand, }
}

define_subcommands! {
    /// Subcommands of `folo omni`.
    #[allow(clippy::large_enum_variant)]
    pub enum OmniCommand {
        Synth(OmniSynthArgs) => "Generate a deterministic box-annotated synthetic world dataset (`<split>_boxes.json` + `.fep` shards)\nfrom any built-in environment.",
        Train(OmniTrainArgs) => "Train or resume a unified `FoloOmniModel` (`joint`, `vision-only`, or `world-self-supervised`).",
        #[command(name = "rl-train")] RlTrain(OmniRlTrainArgs) => "Train or resume a native DreamerV3/TD-MPC2 `OmniActorCritic` policy inside a frozen `FoloOmniModel`\n(or latent `LatentOmniModel` with `--vae`).",
        #[command(name = "rl-fit")] RlFit(OmniRlFitArgs) => "Fit a greedy actor from recorded rewards, actions and detected object motion in replay.",
        Detect(OmniDetectArgs) => "Detect objects in an image, frame directory, RGB24 stdin stream or dataset episode,\nwith optional multi-step box anticipation (`--anticipate`).",
        Diagnose(OmniDiagnoseArgs) => "Diagnose tiny-object detection quality, task-aligned assignment positives, DFL geometry\nceilings, IoU targets, and pre-NMS scores on a box-annotated world or static vision dataset.",
        Rollout(OmniRolloutArgs) => "Run an action-conditioned unified rollout via `OmniRolloutEngine` from an image, built-in environment,\nor dataset episode, emitting predicted frames, anticipated detections, rewards, and done flags.",
        Plan(OmniPlanArgs) => "Run Object-Aware MPC planning (`exhaustive`, `beam`, `cem`, or `mppi`) via `OmniPlanner` over\nrepeatable `--objective` specs.",
        Bench(OmniBenchArgs) => "Evaluate a `.folo` omni checkpoint across the 6-axis `folo-bench::omni` benchmark suite.",
        Readiness(OmniReadinessArgs) => "Grade a `.folo` omni checkpoint or built-in baseline across the 8-capability real-world readiness suite.",
        Export(OmniExportArgs) => "Export `.folo` omni weights to `f16` or `f32`, or inspect `.folo` header metadata (`--info` / no `--output`).",
    }
}

define_value_enums! {
    /// Capacity scale preset of `folo omni train`.
    pub enum OmniScaleArg [Default] {
        #[value(name = "tiny-test", alias = "tiny", alias = "folo-omni-tiny")] TinyTest => "Compact deterministic scale for fast CPU tests and smoke checks (`folo-omni-tiny`).",
        #[default] #[value(name = "nano", alias = "n", alias = "folo-omni-n")] Nano => "Nano unified Vision-World model (`folo-omni-n`).",
        #[value(name = "small", alias = "s", alias = "folo-omni-s")] Small => "Small unified Vision-World model (`folo-omni-s`).",
        #[value(name = "medium", alias = "m", alias = "folo-omni-m")] Medium => "Medium unified Vision-World model (`folo-omni-m`).",
    }
    /// Training objective mode of `folo omni train`.
    pub enum OmniTrainModeArg [Default] {
        #[default] Joint => "Train detection and world-model objectives jointly on a box-annotated world dataset.",
        #[value(name = "vision-only", alias = "vision_only")] VisionOnly => "Train only the vision detection pathway on a YOLO, COCO, or Pascal VOC dataset.",
        #[value(name = "world-self-supervised", alias = "world_self_supervised")] WorldSelfSupervised => "Train only the self-supervised world-model pathway on a world dataset (no box sidecar required).",
    }
    /// Explicit `on` / `off` toggle (used by `folo omni detect --predictive-fusion`).
    pub enum OmniToggleArg [Default] {
        #[default] On => "Enable World → Vision `PredictiveFusionGate` blending.",
        Off => "Disable World → Vision `PredictiveFusionGate` blending (for clean A/B comparison).",
    }
    /// MPC planning strategy of `folo omni plan`.
    pub enum OmniStrategyArg {
        Exhaustive => "Exact exhaustive tree search over all `A^H` discrete action sequences (bounded by `--samples`).",
        #[value(name = "beam", alias = "beam-search", alias = "beam_search")] Beam => "Batched beam search with on-device branch pruning (`beam` or `beam-search`).",
        Cem => "Cross-Entropy Method over discrete categorical or continuous diagonal Gaussian trajectories.",
        Mppi => "Model Predictive Path Integral with softmax importance-weighted trajectory updates.",
    }
    /// Classification loss kind for `folo omni train --cls-loss`.
    pub enum OmniClsLossArg {
        Bce => "Standard binary cross-entropy (with optional `--mal-gamma` focal weighting).",
        Vfl => "Varifocal Loss (IoU-weighted positives, asymmetric focal negatives; requires `--mal-gamma 0`).",
        Qfl => "Quality Focal Loss (continuous IoU quality targets; requires `--mal-gamma 0`).",
    }
    /// Best-checkpoint selection criterion for `folo omni train`.
    pub enum OmniBestMetricArg [Default] {
        #[default] #[value(name = "val-psnr", alias = "val_psnr")] ValPsnr => "Select `weights/best.folo` by 1-step validation PSNR (`val-psnr`; or `-val_det_loss` in `vision-only`).",
        #[value(name = "val-det-loss", alias = "val_det_loss")] ValDetLoss => "Select `weights/best.folo` by lowest validation detection loss (`-val_det_loss`).",
        #[value(name = "val-map50", alias = "val_map50")] ValMap50 => "Select `weights/best.folo` by highest validation `mAP@0.50`.",
        #[value(name = "joint-composite", alias = "joint_composite")] JointComposite => "Select `weights/best.folo` by balanced joint composite (`1.0 * val_psnr_1step + 20.0 * val_map50`).",
    }
    /// RL feature pooling layout for `folo omni rl-train`.
    pub enum OmniRlFeatureModeArg {
        #[value(name = "legacy", alias = "legacy-pool", alias = "legacy_pool")] Legacy => "Legacy global average/max pooling (`v1` `.folo` compatible).",
        #[value(name = "geospatial", alias = "geo", alias = "geo-spatial", alias = "geo_spatial")] Geospatial => "Coordinate-moment, motion-dipole, quadrant, and pairwise relational pooling (`GeoSpatial`).",
        Relations => "Compact class geometry with proximity-weighted object relations.",
    }
    /// Target precision of `folo omni export`.
    pub enum OmniExportDtypeArg [Default] {
        #[default] F16 => "Half-precision (`F16`) unfused `.folo` weights.",
        F32 => "Single-precision (`F32`) unfused `.folo` weights.",
    }
    /// Baseline comparator for `folo omni bench`.
    pub enum OmniBenchBaselineArg [Default] {
        #[default] None => "Evaluate only the omni model (default).",
        Tracker => "Compare head-to-head against a Detector + ByteTracker baseline (`DetectorTrackerOmniEntry`).",
        #[value(name = "copy-last", alias = "copy_last")] CopyLast => "Compare head-to-head against a naive copy-last-frame baseline (`CopyLastOmniEntry`).",
    }
    /// Built-in reference baseline evaluated by `folo omni readiness --baseline`.
    pub enum OmniReadinessBaselineArg {
        Oracle => "Exact ground-truth simulator upper-bound oracle (`OmniOracleEntry`).",
        #[value(name = "copy-last", alias = "copy_last")] CopyLast => "Naive copy-last-frame lower-bound baseline (`CopyLastOmniEntry`).",
        #[value(name = "stateless", alias = "stateless-vision", alias = "stateless_vision")] Stateless => "Single-frame stateless oracle detector (`StatelessOracleVisionEntry`).",
        #[value(name = "tracker", alias = "tracker-baseline", alias = "tracker_baseline")] Tracker => "Constant-velocity Kalman + greedy IoU detector+tracker baseline (`DetectorKalmanTrackerEntry`).",
    }
}
impl_enum_map!(OmniScaleArg, "Convert to `folo_omni::OmniScale`.", to_omni_scale -> folo_omni::OmniScale {
    TinyTest => folo_omni::OmniScale::TinyTest, Nano => folo_omni::OmniScale::Nano,
    Small => folo_omni::OmniScale::Small, Medium => folo_omni::OmniScale::Medium,
});
impl_enum_map!(OmniTrainModeArg, "Convert to `folo_api::OmniTrainMode`.", to_api_mode -> folo_api::OmniTrainMode {
    Joint => folo_api::OmniTrainMode::Joint, VisionOnly => folo_api::OmniTrainMode::VisionOnly,
    WorldSelfSupervised => folo_api::OmniTrainMode::WorldSelfSupervised,
});
impl_enum_map!(OmniToggleArg, "Whether this toggle is enabled.", is_on -> bool { On => true, Off => false });
impl_enum_map!(OmniStrategyArg, "Convert to `folo_world::PlannerKind`.", to_planner_kind -> folo_world::PlannerKind {
    Exhaustive => folo_world::PlannerKind::Exhaustive, Beam => folo_world::PlannerKind::BeamSearch,
    Cem => folo_world::PlannerKind::Cem, Mppi => folo_world::PlannerKind::Mppi,
});
impl_enum_map!(OmniStrategyArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Exhaustive => "exhaustive", Beam => "beam", Cem => "cem", Mppi => "mppi",
});
impl_enum_map!(OmniClsLossArg, "Convert to `folo_vision::loss::ClsLossKind`.", to_cls_loss_kind -> folo_vision::loss::ClsLossKind {
    Bce => folo_vision::loss::ClsLossKind::Bce, Vfl => folo_vision::loss::ClsLossKind::Vfl, Qfl => folo_vision::loss::ClsLossKind::Qfl,
});
impl_enum_map!(OmniClsLossArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Bce => "bce", Vfl => "vfl", Qfl => "qfl",
});
impl_enum_map!(OmniBestMetricArg, "Convert to `folo_omni::OmniBestMetric`.", to_omni_best_metric -> folo_omni::OmniBestMetric {
    ValPsnr => folo_omni::OmniBestMetric::ValPsnr, ValDetLoss => folo_omni::OmniBestMetric::ValDetLoss,
    ValMap50 => folo_omni::OmniBestMetric::JointComposite { psnr_weight: 0.0, map50_weight: 1.0 },
    JointComposite => folo_omni::OmniBestMetric::joint_balanced(),
});
impl_enum_map!(OmniBestMetricArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    ValPsnr => "val-psnr", ValDetLoss => "val-det-loss", ValMap50 => "val-map50", JointComposite => "joint-composite",
});
impl_enum_map!(OmniRlFeatureModeArg, "Convert to `folo_omni::OmniRlFeatureMode`.", to_feature_mode -> folo_omni::OmniRlFeatureMode {
    Legacy => folo_omni::OmniRlFeatureMode::LegacyPool, Geospatial => folo_omni::OmniRlFeatureMode::GeoSpatial,
    Relations => folo_omni::OmniRlFeatureMode::ObjectRelations,
});
impl_enum_map!(OmniRlFeatureModeArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Legacy => "legacy", Geospatial => "geospatial", Relations => "relations",
});

define_args! {
    /// `folo omni synth`.
    pub struct OmniSynthArgs {
        @arg(env: String, [long, value_name = "ENV"], "Built-in environment name (`arena`, `breakout`, `drive`, `pong`, `snake`, `shooter`, `pacman`,\n`fps3d`, `flight3d`, `racer3d`)."),
        @arg(out: PathBuf, [long, visible_alias = "output", value_name = "DIR"], "Output dataset folder (staged atomically; must not exist or be empty)."),
        @synth_counts,
        @arg(size: String, [long, value_name = "WxH", default_value = "64"], "Frame resolution as square `N` or `WxH` (`32..=1024` per side; multiples of 32 match `FoloOmniModel` directly)."),
        @synth_policy,
        @val_fraction,
        @seed,
        @flag(continuous, "Force continuous action space instead of the environment's default (supported by `arena`, `breakout`,\n`drive`, `pong`, `fps3d`, `flight3d`, `racer3d`; rejected on discrete-only envs)."),
    }
    /// `folo omni train`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniTrainArgs {
        @arg(dataset: PathBuf, [long, visible_alias = "data", value_name = "DIR"], "Dataset folder or manifest (`world.yaml` / folder for `joint` & `world-self-supervised`;\nYOLO/COCO/VOC dataset for `vision-only`)."),
        @arg(output: Option<PathBuf>, [long, visible_alias = "out", value_name = "DIR"], "Optional output run directory for saving `weights/best.folo` and `weights/last.folo`."),
        @enum_def(scale: OmniScaleArg = OmniScaleArg::Nano, "Model capacity preset (`tiny-test`, `nano`, `small`, `medium`)."),
        @enum_def(mode: OmniTrainModeArg = OmniTrainModeArg::Joint, "Training objective mode (`joint`, `vision-only`, or `world-self-supervised`)."),
        @device,
        @opt_vn(epochs: u32, "N", "Total training epochs [1..=10000] [default: 50 when `--steps` is omitted]."),
        @opt_vn(steps: u64, "N", "Maximum attempted optimizer step windows to execute [>= 1] (overrides full-epoch budget for step-limited runs)."),
        @def(batch: usize = 16, "Training minibatch size [>= 1]."),
        @def(lr: f64 = 3e-4, "Peak learning rate in (0, 10)."),
        @opt_vn(size: String, "WxH", "Frame resolution as square `N` or `WxH` (`32..=2048`, multiple of 32 per side) [default: dataset resolution, or `64` in `vision-only`]."),
        @def(context: usize = 4, "Number of past context frames concatenated along channels [1..=64]."),
        @def(memory_channels: usize = 0, "Recurrent spatial bottleneck memory channels (`0` disables memory, or multiple of scale groups in `4..=512`)."),
        @arg(dfl_margin: u32, [long, value_name = "PX", default_value_t = 0], "Symmetric DFL box-boundary margin in pixels [0..=4] (`0` disables; expands GT boxes during detection\ntraining and shrinks predicted boxes on decode for tiny/sub-stride objects)."),
        @flag(p2_head, "Enable the opt-in stride-4 (`P2`) high-resolution detection branch (`[4, 8, 16, 32]` strides) for small objects."),
        @arg(rare_class_oversample: usize, [long, value_name = "N", default_value_t = 1], "Maximum repeat factor for windows containing minority-class entity boxes in `joint` mode [1..=16] (`1` disables)."),
        @arg(sota: bool, [long, conflicts_with = "sota_v2"], "Enable the curated SOTA accuracy objective preset (`OmniObjectiveConfig::sota()`: motion-aware flow,\nV-JEPA cosine + EMA teacher target, 2-frame context blackout corruption, EMA self-perceptual sharpening)\nbefore applying explicit overrides."),
        @arg(sota_v2: bool, [long, conflicts_with = "sota"], "Enable the curated SOTA v2 accuracy objective preset (`OmniObjectiveConfig::sota_v2()`: extends `--sota`\nwith 2-octave Laplacian pyramid flow loss, two-point Straight-Flow trajectory rectification, Vision->World\nsoft prior gradient scaling, and small-entity knockout occlusion training) before applying explicit overrides."),
        @flag(adaptive_task_balance, "Enable deterministic EMA running-scale balancing between flow and detection losses in `joint` mode."),
        @opt_f32(subcell_weight, "W", "Location loss for current-frame classes with boxes smaller than one finest detection cell (P3 stride 8 by default, or P2 stride 4 with `--p2-head`; default 0)."),
        @opt_f32(stal_min_px, "PX", "STAL minimum GT scale in pixels for tiny-object TAL assignment [>= 0] (`0` disables; applies when the geometric mean of the `dfl_margin`-expanded GT width and height is below the threshold)."),
        @opt_f32(min_box_size, "PX", "Candidate selection widens GT sides shorter than this in pixels about their center [>= 0] (`0` disables; default `16`)."),
        @enum_opt(cls_loss: OmniClsLossArg, "Detection classification loss kind (`bce`, `vfl`, or `qfl`; `vfl`/`qfl` require `--mal-gamma 0`)."),
        @opt_f32(mal_gamma, "G", "MAL focal exponent `gamma` for `bce` classification loss [0..=5] (`0` disables; incompatible with `vfl`/`qfl`)."),
        @opt_f32(vfl_alpha, "A", "Varifocal Loss negative weighting factor `alpha` [> 0] (active when `--cls-loss vfl`)."),
        @opt_f32(vfl_gamma, "G", "Varifocal Loss focusing exponent `gamma` [>= 0] (active when `--cls-loss vfl`)."),
        @opt_f32(qfl_beta, "B", "Quality Focal Loss focusing exponent `beta` (`0` disables, or `>= 1.0`; active when `--cls-loss qfl`)."),
        @opt_f32(box_nwd_weight, "W", "Normalized Wasserstein Distance weight blended into the box regression loss [0..=1]."),
        @opt_f32(tal_nwd_weight, "W", "Normalized Wasserstein Distance weight blended into TAL assignment IoU [0..=1]."),
        @opt_f32(iou_loss_weight, "W", "Weight applied to the separate geometric IoU localization-quality head loss [>= 0]."),
        @opt_f32(motion_flow_weight, "W", "Motion-aware Rectified Flow salience boost `lambda_motion` [>= 0] (`0` disables)."),
        @opt_f32(laplacian_flow_weight, "W", "2-octave spectral Laplacian pyramid `x1`-space flow loss weight [>= 0] (`0` disables)."),
        @opt_f32(flow_straightness_weight, "W", "Two-point Straight-Flow trajectory rectification MSE loss weight [>= 0] (`0` disables)."),
        @opt_f32(prior_grad_scale, "SCALE", "Straight-through soft gradient scale `alpha` in [0..=1] on Vision->World perception priors (`1.0` = unscaled)."),
        @opt_f32(small_entity_knockout_prob, "P", "Probability of 100%-coverage small/minority entity knockout on corrupted boxed frames [0..=1] (`0` disables)."),
        @opt_f32(jepa_cosine_weight, "W", "V-JEPA directional channel cosine distance weight inside `future_feat` loss [>= 0] (`0` disables)."),
        @arg(jepa_use_ema_target: bool, [long, conflicts_with = "no_jepa_use_ema_target"], "Use the frozen EMA shadow teacher encoder+neck as the V-JEPA `future_feat` target network."),
        @arg(no_jepa_use_ema_target: bool, [long, conflicts_with = "jepa_use_ema_target"], "Disable the frozen EMA shadow teacher V-JEPA target network (overrides `--sota` / `--sota-v2`)."),
        @opt_f32(context_corrupt_prob, "P", "Probability of also corrupting `c_last` alongside corrupted `x1` for 2-frame blackout recovery [0..=1]."),
        @arg(freeze_encoder_epochs: u32, [long, value_name = "N", default_value_t = 0], "Number of initial epochs (`0..N`) during which `encoder.*` and `neck.*` stay frozen [>= 0]."),
        @arg(encoder_lr_scale: f64, [long, value_name = "SCALE", default_value_t = 1.0], "Differential learning-rate multiplier for `encoder.*` and `neck.*` parameters [> 0]."),
        @arg(dynamics_lr_scale: f64, [long, value_name = "SCALE", default_value_t = 1.0], "Differential learning-rate multiplier for `dynamics.*`, `future_adapter.*`, and `object_prior.*` [> 0]."),
        @enum_def(best_metric: OmniBestMetricArg = OmniBestMetricArg::ValPsnr, "Checkpoint selection metric for `weights/best.folo` (`val-psnr`, `val-det-loss`, `val-map50`, `joint-composite`)."),
        @opt_vn(aux_vision: PathBuf, "DIR", "Optional static-image YOLO/COCO/VOC dataset for interleaved Vision + World co-training (`joint` or `world-self-supervised`)."),
        @arg(aux_vision_every: Option<usize>, [long, value_name = "N", requires = "aux_vision"], "With `--aux-vision`: interleave one static-image vision batch every N world optimizer steps [>= 1] [default: 4]."),
        @arg(aux_vision_weight: Option<f32>, [long, value_name = "W", requires = "aux_vision"], "With `--aux-vision`: loss weight multiplying the interleaved vision detection loss [> 0] [default: 1.0]."),
        @opt_vn(vae: PathBuf, "PATH", "Optional frozen `WorldVae` `.folo` file for first-class latent-space `FoloOmniModel` training/resuming."),
        @flag(no_ema, "Disable `PC-PEMA` exponential moving average shadow weights."),
        @flag(no_val, "Disable in-loop validation even when a validation split is present."),
        @def(val_every: u32 = 5, "Run validation every N epochs (`0` disables in-loop validation)."),
        @arg(resume: Option<PathBuf>, [long, value_name = "CKPT", conflicts_with = "transfer_from"], "Resume bit-exactly from a run folder, or from a saved `.folo` (`folo.task = \"omni\"`) training checkpoint in it (`weights/last.folo`)."),
        @arg(transfer_from: Option<PathBuf>, [long, value_name = "PATH", conflicts_with = "resume"], "Warm-start shape-compatible weights from a standalone `folo-vision`, `folo-world`, or `folo-omni` `.folo` file."),
        @seed,
        @amp,
        @omni_tc,
        @arg(explicit: Vec<String>, [skip], "Arguments given explicitly on the command line (populated by `main` for `--resume` compatibility checks)."),
    }
    /// `folo omni rl-train`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniRlTrainArgs {
        @omni_rl_io(
            "Path to a frozen `.folo` (`folo.task = \"omni\"`) world model weights or checkpoint file.",
            "Optional frozen `WorldVae` `.folo` file (required when `--weights` is a latent-space omni model; rejected for pixel models).",
            "World dataset folder or `world.yaml` providing real seed trajectories (and optional offline rewards/actions).",
            "Output `.folo` (`folo.task = \"omni-rl\"`) path for saving the trained `OmniActorCritic` policy."
        ),
        @opt_vn(resume: PathBuf, "PATH", "Optional existing `omni-rl` `.folo` policy file to warm-start `OmniActorCritic` from."),
        @arg(objectives: Vec<String>, [long = "objective", value_name = "SPEC"], "Imagination reward objective spec (repeatable): `neural-reward[:weight]`, `approach:<actor>:<target>[:weight]`,\n`avoid:<actor>:<target>[:weight|<min_dist>:<penalty>]`, `align-axis:<actor>:<target>:<x|y>[:weight]`,\n`keep-visible:<class>[:bonus]` [default: `neural-reward`]."),
        @def(iterations: usize = 100, "Total imagination Actor-Critic update iterations [>= 1]."),
        @def(batch_size: usize = 16, "Parallel imagination rollout batch size `B` per iteration [>= 1]."),
        @def(horizon: usize = 8, "Imagination rollout horizon `H` in steps [>= 1]."),
        @def(gamma: f32 = 0.99, "TD(lambda) discount factor `gamma` [0..=1]."),
        @def(lambda: f32 = 0.95, "TD(lambda) trace parameter `lambda` [0..=1]."),
        @def(actor_lr: f64 = 3e-4, "AdamW learning rate for the Actor network in (0, 10)."),
        @def(critic_lr: f64 = 3e-4, "AdamW learning rate for the Critic ensemble in (0, 10)."),
        @def(offline_critic_weight: f32 = 0.25, "Weight on offline real-dataset TD(lambda) critic grounding loss [>= 0]."),
        @def(bc_weight: f32 = 0.0, "Weight on offline behavior-cloning NLL anchor loss [>= 0] (`0` disables)."),
        @def(relation_weight: f32 = 0.0, "Guide actions using object motion and returns in replay. Requires\n`--ranked` or `--feature-mode relations` and at least two classes. Zero disables it."),
        @def(steps: usize = 1, "ODE denoising steps per imagined frame [>= 1]."),
        @enum_def(solver: WorldSolverArg = WorldSolverArg::Euler, "ODE solver for imagination rollouts (`euler`, `midpoint`, `heun`, or `unipc2`)."),
        @opt_vn(hidden_dim: usize, "N", "Hidden width of Actor and Critic LayerNorm + SiLU MLPs [>= 1] [default: 256]."),
        @opt_vn(critics: usize, "K", "Number of independent distributional critics in the ensemble [1..=16] [default: 2]."),
        @flag(sota, "Enable the curated SOTA RL preset (`OmniActorCriticConfig::sota_for_model` + `OmniRlTrainConfig::sota()`:\nGeoSpatial pooling, SimNorm-8, 65-bin SymlogTwoHot, discrete Q-critic + Exact Expected-Q, PPO-3,\nepistemic curiosity, prioritized replay, FuturePyramid imagination, and fast critic/actor LRs)\nbefore applying explicit overrides."),
        @arg(ranked: bool, [long, conflicts_with = "sota"], "Compare actions from shared replay states using object relations. Defaults to 48\nbranches and two imagined steps. Use a batch divisible by three for discrete Q\npolicies, or by two for binary actions and mirrored continuous pairs."),
        @enum_opt(feature_mode: OmniRlFeatureModeArg, "RL state feature pooling layout (`legacy`, `geospatial` or `relations`)."),
        @arg(q_critic: bool, [long, conflicts_with = "no_q_critic"], "Enable discrete action-value distributional `Q(s, a)` critics with Exact Expected-Q soft policy gradients."),
        @arg(no_q_critic: bool, [long, conflicts_with = "q_critic"], "Disable discrete `Q(s, a)` critics (overrides `--sota` back to state-value `V(s)` critics)."),
        @opt_vn(simnorm_groups: usize, "N", "TD-MPC2 SimNorm simplex group count on penultimate MLP hidden layers [>= 0] (`0` disables; must divide `hidden_dim`)."),
        @arg(amp: bool, [long, conflicts_with = "no_amp"], "Enable mixed-precision (`f16` autocast + `GradScaler`) for Critic trunk updates (requires GPU tensor cores)."),
        @arg(no_amp: bool, [long, conflicts_with = "amp"], "Explicitly disable mixed-precision training."),
        @omni_tc,
        @seed,
        @device,
        @arg(explicit: Vec<String>, [skip], "Arguments given explicitly on the command line. Explicit values override preset defaults."),
    }
    /// `folo omni rl-fit`.
    pub struct OmniRlFitArgs {
        @omni_rl_io(
            "Frozen Omni world with a trained detector and at least two classes.",
            "Matching frozen WorldVae file, required for latent worlds only.",
            "World dataset folder or world.yaml with rewards and varied actions in its training split.",
            "Greedy .folo policy with an untrained critic. Save outside loose replay splits."
        ),
        @omni_tc,
        @device,
    }
    /// `folo omni detect`.
    #[command(allow_negative_numbers = true)]
    #[command(group(clap::ArgGroup::new("input").required(true).args(["image", "frames", "stdin_rgb24", "dataset"])))]
    pub struct OmniDetectArgs {
        @omni_io,
        @opt_vn(image: PathBuf, "PATH", "Single RGB image file (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) for single-image detection."),
        @opt_vn(frames: PathBuf, "DIR", "Directory of ordered RGB image frames for streaming temporal detection via `TemporalDetectEngine`."),
        @arg(stdin_rgb24: Option<[u32; 2]>, [long, value_name = "WxH", value_parser = super::bounds::rgb24_size], "Read tightly packed RGB24 frames from stdin until EOF (1..=8192 per side).\nWith `--json`, flush one frame record per input."),
        @arg(reset_tags: bool, [long, requires = "stdin_rgb24", conflicts_with_all = ["image", "frames", "dataset"]], "With `--stdin-rgb24`, prefix each frame with a byte (0 = continue, 1 = reset before this frame)."),
        @arg(dataset: Option<PathBuf>, [long, visible_alias = "data", value_name = "DIR"], "World dataset folder or `world.yaml` path to stream an episode through `TemporalDetectEngine`."),
        @omni_split_ep(
            "With `--dataset`: dataset split to read the episode from (`val`, `train`, or `test`) [default: val].",
            "With `--dataset`: 0-based episode index inside the chosen split [default: 0].",
            ["image", "frames", "stdin_rgb24"]
        ),
        @opt_vn(max_frames: usize, "N", "Maximum number of frames to process from `--frames`, `--stdin-rgb24` or `--dataset` [>= 1]."),
        @enum_def(predictive_fusion: OmniToggleArg = OmniToggleArg::On, "Toggle World → Vision `PredictiveFusionGate` temporal fusion (`on` or `off`)."),
        @arg(anticipate: usize, [long, value_name = "H", default_value_t = 0], "Anticipate future object detections for `H` steps via `TemporalDetectEngine::anticipate` (`0` disables)."),
        @flag(no_anticipate, "Disable speculative null-action next-frame anticipation during streaming temporal detection\n(`TemporalDetectEngine::set_emit_anticipated(false)`); conflicts with `--anticipate > 0`."),
        @flag(no_reward_done, "Skip reward/done head and 4-level UNet decoder upsampling during speculative next-frame anticipation\n(`TemporalDetectEngine::with_emit_reward_done(false)`) for faster pure-detection streaming."),
        @arg(actions: Option<String>, [long, value_name = "SPEC", allow_hyphen_values = true], "Optional action sequence for `--anticipate`: comma-separated discrete indices/names or JSON list\n[default: next logged actions for `--dataset`, else action `0` / zeros]."),
        @omni_conf_iou("Detection confidence threshold [0..=1].", 0.25, "NMS IoU threshold [0..=1]."),
        @def(max_det: usize = 300, "Maximum detections kept per frame [>= 1]."),
        @flag(temporal_confidence, "Enable strictly causal temporal confidence accumulation (`TemporalConfidenceFilter`) on streaming detections\nto boost weak moving targets and suppress recurring small stationary false positives."),
        @flag(track, "Enable world-prior-guided multi-object tracking (`OmniTracker`) on streaming inputs (`--frames`, `--stdin-rgb24`, `--dataset`)."),
        @arg(track_buffer: Option<u32>, [long, requires = "track", value_name = "N"], "With `--track`: maximum consecutive missed frames a coasting track stays in the recovery buffer [default: 30]."),
        @arg(adaptive_crops: usize, [long, value_name = "K", default_value_t = 0], "Enable motion-guided adaptive high-resolution crops [0..=16] (`0` disables, `1..=16` bounds crops per frame)."),
        @opt_vn(crop_size: String, "WxH", "With `--adaptive-crops`: crop window size in original-frame pixels as square `N` or `WxH` (`16..=4096` per side) [default: 480]."),
        @opt_vn(crop_model: PathBuf, "PATH", "With `--adaptive-crops`: optional dedicated `.folo` (`folo.task = \"omni\"`) detector for crops [default: reuse `--model`]."),
        @opt_vn(crop_vae: PathBuf, "PATH", "With `--crop-model`: optional `.folo` (`folo.task = \"world-vae\"`) VAE for a latent `--crop-model` (allows pairing a pixel overview with a latent crop model or distinct VAEs)."),
        @opt_vn(crop_classes: String, "CSV", "With `--adaptive-crops`: comma-separated primary class names or numeric IDs kept from crop detections (e.g. `ball` or `1`)."),
        @opt_f32(crop_conf, "F", "With `--adaptive-crops`: confidence threshold [0..=1] for crop detections [default: `--conf`]."),
        @opt_vn(crop_track_crops: usize, "N", "With `--adaptive-crops`: maximum track-prior crops per frame [0..=K] (`0` disables track priors) [default: `min(1, K)`]."),
        @opt_vn(overview_roi: String, "X1,Y1,X2,Y2", "Optional source-pixel overview ROI (`x1,y1,x2,y2`) cropped for the primary model and reprojected into full source coordinates (decoupled from `--adaptive-crops`, which still searches the full source frame)."),
        @omni_dev_tc,
        @omni_seed("Deterministic RNG seed for temporal priors and anticipation."),
    }
    /// `folo omni rollout`.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image", "dataset"])))]
    pub struct OmniRolloutArgs {
        @omni_io,
        @opt_env("Built-in environment name to reset and warm up the context window."),
        @opt_vn(image: PathBuf, "PATH", "Single RGB image file to seed the context window (repeated across `context_len`)."),
        @arg(dataset: Option<PathBuf>, [long, visible_alias = "data", value_name = "DIR"], "World dataset folder or `world.yaml` path to seed the context window from an episode."),
        @omni_split_ep(
            "With `--dataset`: dataset split to read the seed episode from (`val`, `train`, or `test`) [default: val].",
            "With `--dataset`: 0-based episode index inside the chosen split [default: 0].",
            ["env", "image"]
        ),
        @arg(policy: Option<WorldPolicyArg>, [long, value_enum, requires = "env", conflicts_with_all = ["image", "dataset"]], "With `--env` and no `--actions`: scripted policy generating rollout actions [default: mixed]."),
        @arg(actions: Option<String>, [long, value_name = "SPEC", allow_hyphen_values = true], "Action sequence: comma-separated discrete indices (`1,2,3`), action names (`up,right,down`),\nor JSON list (`[0,1,2]` or `[[0.5,0.2],[-0.5,0.2]]`)."),
        @arg(horizon: Option<usize>, [long, visible_alias = "steps", value_name = "N"], "Number of rollout steps [>= 1] [default: length of `--actions`, or 8 when `--actions` is omitted]."),
        @arg(out_dir: Option<PathBuf>, [long, visible_alias = "out", value_name = "DIR"], "Optional directory to save predicted PNG frames (`step_0001.png`, ...)."),
        @omni_ode,
        @cfg_f32,
        @forecast_feedback,
        @flag(refine_forecast_boxes, "Use earlier forecasts to smooth sizes, widen uncertain boxes and discount later\nscores. Applies --conf before and after refinement. Only affects anticipated\ndetections, starting at the second step."),
        @omni_conf_iou(
            "Confidence threshold for decoding anticipated future detections [0..=1].",
            0.25,
            "NMS IoU threshold for decoding anticipated future detections [0..=1]."
        ),
        @omni_dev_tc,
        @omni_seed("Deterministic rollout seed."),
    }
    /// `folo omni plan`.
    #[command(allow_negative_numbers = true)]
    #[command(group(clap::ArgGroup::new("source").required(true).args(["env", "image"])))]
    pub struct OmniPlanArgs {
        @omni_io,
        @opt_env("Built-in environment name for closed-loop object-aware MPC."),
        @opt_vn(image: PathBuf, "PATH", "Single RGB image file to seed imagined object-aware MPC planning."),
        @enum_opt(strategy: OmniStrategyArg, "MPC search strategy (`exhaustive`, `beam`, `cem`, or `mppi`) [default: `beam` for discrete, `cem` for continuous]."),
        @def(horizon: usize = 4, "Planning lookahead horizon in steps [>= 1]."),
        @opt_vn(samples: usize, "N", "Candidate trajectory / sample budget (`num_samples` for `cem`/`mppi`, `max_branches` for `exhaustive`,\nor `beam` branch budget) [>= 1]."),
        @opt_vn(beam_width: usize, "K", "Surviving beams kept per step for `--strategy beam` [>= 1] [default: 4]."),
        @opt_vn(iterations: usize, "I", "Optimization rounds for `cem` [default: 3] and `mppi` [default: 1] [>= 1]."),
        @opt_vn(elites: usize, "E", "Top elite trajectories refitted per round for `cem` [>= 1]."),
        @arg(objectives: Vec<String>, [long = "objective", value_name = "SPEC"], "Planning objective spec (repeatable): `neural-reward[:weight]`, `approach:<actor>:<target>[:weight]`,\n`avoid:<actor>:<target>[:weight|<min_dist>:<penalty>]`, `align-axis:<actor>:<target>:<x|y>[:weight]`,\n`keep-visible:<class>[:bonus]`, `survive[:weight]` [default: `neural-reward`]."),
        @def(steps: usize = 1, "Number of closed-loop / imagined control decisions to execute [>= 1]."),
        @discount_term,
        @omni_ode,
        @opt_vn(policy: PathBuf, "PATH", "Optional trained `OmniActorCritic` `.folo` policy (`folo.task = \"omni-rl\"`) for TD-MPC2 Policy-Guided MPC\ntrajectory proposals, BeamSearch prior bonus, and ensemble critic terminal bootstrapping."),
        @def(policy_prior_fraction: f32 = 0.25, "With `--policy`: fraction of `cem`/`mppi` trajectories seeded by the Actor policy [0..=1]."),
        @def(policy_prior_weight: f32 = 0.15, "With `--policy`: prior log-probability weight (`w * log_pi(a|s)`) for `beam` ranking [>= 0]."),
        @flag(fast_future_prior, "Reuse each imagined step's V-JEPA-aligned `FuturePyramid` directly as the next step's Vision->World\nprior (`BatchedPriorMode::FuturePyramidReuse`), skipping encoder+neck re-encoding on steps `h >= 1`."),
        @flag(fast_future_rl, "Extract Actor and terminal Critic RL features directly from `FuturePyramid` on rollout steps `h >= 1`\n(`fast_future_rl_features = true`), skipping encoder+neck re-encoding during Policy-Guided MPC."),
        @omni_conf_iou(
            "Detection confidence threshold used when scoring imagined object detections [0..=1].",
            0.25,
            "Detection NMS IoU threshold used when scoring imagined object detections [0..=1]."
        ),
        @omni_dev_tc,
        @omni_seed("Deterministic master RNG seed."),
    }
    /// `folo omni bench`.
    pub struct OmniBenchArgs {
        @omni_io,
        @opt_env("Built-in environment name to benchmark on [default: inferred from the model's classes and action space]."),
        @def(episodes: usize = 4, "Number of ground-truth evaluation episodes [>= 1]."),
        @def(horizon: usize = 8, "Autoregressive rollout and live stress horizon in steps [>= 1]."),
        @arg(stress: Vec<String>, [long, value_name = "SPEC", value_delimiter = ','], "Stress conditions evaluated on Axis 2 (repeatable or comma-separated `name[:severity]`, e.g.\n`occlusion:3,sustained_occlusion:3,noise:3,low_light:3`, `motion_blur:2`, or `none`) [default: `occlusion:3,noise:3,low_light:3`]."),
        @enum_def(baseline: OmniBenchBaselineArg = OmniBenchBaselineArg::None, "Head-to-head baseline comparison mode (`none`, `tracker`, or `copy-last`)."),
        @opt_vn(detector: PathBuf, "PATH", "Optional standalone vision `.folo` detector for `--baseline tracker` [default: the omni model's own static detector]."),
        @opt_vn(counterfactual_pairs: usize, "N", "Number of counterfactual ACS branch pairs (`0` skips ACS) [default: min(episodes, 4)]."),
        @def(mpc_episodes: usize = 0, "Optional closed-loop MPC evaluation episodes for Axis 6 (`0` skips Axis 6)."),
        @flag(eval_autonomous, "Evaluate unprivileged action-free autonomous rollouts (`Axis 3b`) without future ground-truth actions."),
        @flag(eval_passive_stress, "Evaluate passive (action-free) stress detection (`Axis 2b`), passing `prev_action = None` to temporal detection."),
        @omni_ode,
        @omni_conf_iou(
            "Detection confidence threshold for mAP scoring [0..=1].",
            0.001,
            "NMS IoU threshold for detection decoding [0..=1]."
        ),
        @device,
        @omni_out("Optional JSON file path to save the structured `OmniEvalReport` atomically (must not already exist)."),
        @omni_seed("Deterministic benchmark seed."),
    }
    /// `folo omni readiness`.
    #[command(group(clap::ArgGroup::new("contestant").required(true).args(["baseline", "weights"])))]
    pub struct OmniReadinessArgs {
        @enum_opt(baseline: OmniReadinessBaselineArg, "Built-in reference baseline to grade (`oracle`, `copy-last`, `stateless`, or `tracker`)."),
        @arg(weights: Option<PathBuf>, [long, visible_alias = "model", value_name = "PATH"], "Path to a saved `.folo` (`folo.task = \"omni\"`) weights or checkpoint file to grade."),
        @opt_env("Built-in environment name [default: `arena` for baselines, or inferred from `--weights`]."),
        @def(episodes: usize = 2, "Number of unseen evaluation episodes per readiness probe [>= 1]."),
        @omni_seed("Deterministic master RNG seed."),
        @omni_ode,
        @omni_conf_iou(
            "Detection confidence threshold for `--weights` mAP scoring [0..=1].",
            0.001,
            "NMS IoU threshold for `--weights` detection decoding [0..=1]."
        ),
        @device,
        @omni_out("Optional JSON file path to save the structured `OmniRealWorldScorecard` atomically (must not already exist)."),
    }
    /// `folo omni diagnose`.
    #[command(allow_negative_numbers = true)]
    pub struct OmniDiagnoseArgs {
        @omni_io,
        @arg(dataset: PathBuf, [long, value_name = "DIR"], "Box-annotated world dataset (`world.yaml` + `<split>_boxes.json`) or static vision dataset (YOLO/COCO/VOC)."),
        @enum_def(split: SplitArg = SplitArg::Val, "Dataset split to diagnose (`train`, `val`, or `test`)."),
        @def(conf: f32 = 0.25, "Operating confidence threshold for center hits, FP, bucket recalls, and pre-NMS pass rates [0..=1]."),
        @def(nms_conf: f32 = 0.001, "Low confidence floor passed to NMS/top-k decoding so AP curves cover full recall [0..=1]."),
        @def(iou: f32 = 0.7, "NMS IoU threshold for detection decoding [0..=1]."),
        @def(max_det: usize = 300, "Maximum detections kept per image after decoding [>= 1]."),
        @def(center_radius: f32 = 8.0, "Euclidean center-distance hit radius in model-input pixels [>= 0]."),
        @def(nwd_scale: f32 = 12.8, "NWD Gaussian scale constant `C` in model-input pixels (> 0)."),
        @opt(iou_alpha: f32, "Override `iou_head` score fusion exponent [0..=1] [default: 0.5 when iou_head is enabled, else 0.0]."),
        @def(stal_min_px: f32 = 0.0, "Counterfactual STAL small-target threshold in model-input pixels (`0` = disabled) [>= 0]."),
        @def(min_box_size: f32 = 16.0, "TAL candidate box widening floor in model-input pixels [>= 0]."),
        @def(nwd_weight: f32 = 0.5, "TAL scale-adaptive NWD similarity weight [0..=1]."),
        @def(batch: usize = 8, "Evaluation batch size [>= 1]."),
        @opt_vn(max_images: usize, "N", "Optional cap on evaluated images or frames [>= 1] [default: all images in the split]."),
        @device,
        @omni_out("Optional JSON file path to save the structured `OmniDiagnoseReport` atomically (must not already exist)."),
    }
    /// `folo omni export`.
    pub struct OmniExportArgs {
        @omni_model,
        @enum_def(dtype: OmniExportDtypeArg = OmniExportDtypeArg::F16, "Target floating-point precision (`f16` or `f32`) when exporting to `--output`."),
        @arg(output: Option<PathBuf>, [long, visible_alias = "out", value_name = "PATH", conflicts_with = "info"], "Output `.folo` file path (must not already exist; omitting `--output` inspects header metadata)."),
        @arg(info: bool, [long, conflicts_with = "output"], "Inspect `.folo` omni header metadata without exporting weights."),
    }
}
