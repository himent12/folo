//! Stage 2 (`train`): train `FoloOmniModel` (`OmniTrainer`, `Joint` mode with Wave-3 `sota_v2`
//! objective & adaptive task balancing), native DreamerV3 / TD-MPC2 `OmniActorCritic`
//! (`OmniRlTrainer` with `GeoSpatial + SimNorm + 65-bin Distributional Q(s,a)` Expected-Q PPO),
//! and optional TD(λ) `WorldValueHead` on either real PoE2 gameplay (`dataset/`) or the PoE2 Boss
//! Arena Simulator (`--from-sim`).

use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::Split;
use folo_data::world::{FlipActionMap, SequenceAugmentConfig, WorldDataset, open_world};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCriticConfig, OmniBestMetric, OmniModelConfig, OmniObjectiveConfig,
    OmniRlTrainConfig, OmniRlTrainer, OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta,
    load_omni_weights, save_omni_actor_critic, save_omni_weights, transfer_from_world_or_vision,
};
use folo_vision::nms::NmsConfig;
use folo_world::{
    OdeSolver, SampleConfig, ValueHeadTrainConfig, ValueHeadTrainer, WorldActionConfig, WorldOptimizerChoice,
    WorldValueHeadConfig,
};

use crate::{
    CLASS_NAMES, CONTEXT_LEN, NUM_CLASSES, action_space, format_vram_stats, gpu_tensor_cores_active,
    has_flag, init_device, parse_arg, parse_arg_str, poe2_objectives, validate_known_flags,
    validate_subdir_name, work_dir_from_args,
};

const TRAIN_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--device",
    "--dataset-subdir",
    "--out-subdir",
    "--epochs",
    "--batch",
    "--grad-accum",
    "--lr",
    "--head-lr-scale",
    "--bptt",
    "--memory-channels",
    "--sf",
    "--sf-steps",
    "--rare-oversample",
    "--perceptual",
    "--det-weight",
    "--fdet-weight",
    "--ffeat-weight",
    "--obj-flow",
    "--laplacian-flow",
    "--straight-flow",
    "--prior-grad-scale",
    "--occlusion-prob",
    "--warm-start",
    "--scale",
    "--flip-lr",
    "--rl-iters",
    "--rl-batch",
    "--rl-horizon",
    "--rl-hidden",
    "--rl-actor-lr",
    "--rl-critic-lr",
    "--vh-epochs",
    "--workers",
];

const TRAIN_BOOL_FLAGS: &[&str] = &[
    "--amp",
    "--tensor-cores",
    "--from-sim",
    "--legacy-objective",
    "--no-adaptive-balance",
    "--legacy-rl",
    "--skip-world",
];

fn parse_opt_arg<T: FromStr>(args: &[String], flag: &str) -> Result<Option<T>, Box<dyn std::error::Error>>
where
    T::Err: std::fmt::Display,
{
    match parse_arg_str(args, flag)? {
        Some(raw) => {
            Ok(Some(raw.parse::<T>().map_err(|e| format!("invalid value `{raw}` for `{flag}`: {e}"))?))
        }
        None => Ok(None),
    }
}

pub(crate) fn validate_train_flags(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    validate_known_flags(args, TRAIN_VALUE_FLAGS, TRAIN_BOOL_FLAGS)
}

/// Upfront validation of Stage 2B RL CLI arguments before Stage 2A world-model training begins.
pub(crate) fn validate_rl_train_args(
    rl_iters: usize,
    rl_batch: usize,
    rl_horizon: usize,
    rl_hidden: usize,
    legacy_rl: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if rl_iters == 0 {
        return Ok(());
    }
    if rl_batch == 0 {
        return Err("--rl-batch must be >= 1 when --rl-iters > 0".into());
    }
    if rl_horizon == 0 {
        return Err("--rl-horizon must be >= 1 when --rl-iters > 0".into());
    }
    if !legacy_rl {
        if !rl_hidden.is_multiple_of(8) || rl_hidden < 16 {
            return Err(format!(
                "--rl-hidden must be >= 16 and divisible by 8 for SOTA SimNorm(8) RL (got {rl_hidden}); pass --legacy-rl to disable SimNorm"
            )
            .into());
        }
    } else if rl_hidden == 0 {
        return Err("--rl-hidden must be >= 1 when --rl-iters > 0".into());
    }
    Ok(())
}

/// Build the PoE2 Stage 2A `OmniObjectiveConfig` and `adaptive_task_balance` flag from CLI args:
/// defaults to `OmniObjectiveConfig::sota_v2()` + `adaptive_task_balance = true`, with
/// `--legacy-objective`, `--no-adaptive-balance`, and per-term float overrides.
pub(crate) fn build_poe2_objective_from_args(
    args: &[String],
) -> Result<(OmniObjectiveConfig, bool), Box<dyn std::error::Error>> {
    let legacy_objective = has_flag(args, "--legacy-objective");
    let no_adaptive_balance = has_flag(args, "--no-adaptive-balance");
    let perceptual_loss_weight: f32 = parse_arg(args, "--perceptual", 0.08)?;
    let det_loss_weight: f32 = parse_arg(args, "--det-weight", 0.32)?;
    let future_det_weight: f32 = parse_arg(args, "--fdet-weight", 0.18)?;
    let future_feat_weight: f32 = parse_arg(args, "--ffeat-weight", 0.12)?;
    let obj_flow_weight: f32 = parse_arg(args, "--obj-flow", 3.5)?;
    let laplacian_override: Option<f32> = parse_opt_arg(args, "--laplacian-flow")?;
    let straight_override: Option<f32> = parse_opt_arg(args, "--straight-flow")?;
    let prior_grad_override: Option<f32> = parse_opt_arg(args, "--prior-grad-scale")?;
    let occlusion_override: Option<f32> = parse_opt_arg(args, "--occlusion-prob")?;

    let base = if legacy_objective { OmniObjectiveConfig::default() } else { OmniObjectiveConfig::sota_v2() };
    let mut objective = OmniObjectiveConfig {
        t_zero_prob: 0.25,
        logit_mean: -0.55,
        logit_std: 0.85,
        context_noise_prob: 0.18,
        max_context_noise: 0.07,
        cfg_drop_prob: 0.05,
        x1_loss_weighting: true,
        l1_loss_weight: 0.18,
        edge_loss_weight: 0.30,
        perceptual_loss_weight,
        reward_loss_weight: 0.25,
        done_loss_weight: 0.12,
        done_pos_weight: 3.0,
        det_loss_weight,
        iou_loss_weight: 0.30,
        obj_flow_weight,
        obj_mask_feather_px: 2.5,
        future_feat_weight,
        future_det_weight,
        temporal_corrupt_prob: 0.40,
        temporal_det_weight: 0.12,
        ..base
    };
    if let Some(w) = laplacian_override {
        objective.laplacian_flow_weight = w;
    }
    if let Some(w) = straight_override {
        objective.flow_straightness_weight = w;
    }
    if let Some(s) = prior_grad_override {
        objective.prior_grad_scale = s;
    }
    if let Some(p) = occlusion_override {
        objective.small_entity_knockout_prob = p;
    }
    objective.validate()?;
    let adaptive_task_balance = !legacy_objective && !no_adaptive_balance;
    Ok((objective, adaptive_task_balance))
}

#[derive(Clone, Copy)]
pub(crate) struct RlBuildOpts {
    pub iterations: usize,
    pub batch_size: usize,
    pub horizon: usize,
    pub hidden_dim: usize,
    pub amp: bool,
    pub device: Device,
}

/// Build Stage 2B `OmniActorCriticConfig` + `OmniRlTrainConfig` from CLI args:
/// defaults to `OmniActorCriticConfig::sota_for_model` (`GeoSpatial + SimNorm + 65-bin Q-Critic`)
/// paired with `OmniRlTrainConfig::sota()` (Exact Expected-Q PPO, curiosity, global PER,
/// `use_future_pyramid_features = true`, `actor_lr = 5e-4`, `critic_lr = 2e-3`), with `--legacy-rl`
/// and `--rl-actor-lr` / `--rl-critic-lr` overrides.
pub(crate) fn build_poe2_rl_configs_from_args(
    args: &[String],
    model_cfg: &OmniModelConfig,
    opts: RlBuildOpts,
) -> Result<(OmniActorCriticConfig, OmniRlTrainConfig), Box<dyn std::error::Error>> {
    let legacy_rl = has_flag(args, "--legacy-rl");
    let rl_actor_lr: Option<f64> = parse_opt_arg(args, "--rl-actor-lr")?;
    let rl_critic_lr: Option<f64> = parse_opt_arg(args, "--rl-critic-lr")?;

    let ac_cfg = if legacy_rl {
        OmniActorCriticConfig::for_model(model_cfg).with_hidden_dim(opts.hidden_dim).with_num_critics(2)
    } else {
        OmniActorCriticConfig::sota_for_model(model_cfg).with_hidden_dim(opts.hidden_dim).with_num_critics(2)
    };
    ac_cfg.validate()?;

    let mut rl_cfg = if legacy_rl {
        OmniRlTrainConfig {
            iterations: opts.iterations,
            batch_size: opts.batch_size,
            imagination_horizon: opts.horizon,
            gamma: 0.95,
            lambda: 0.95,
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            offline_critic_weight: 0.30,
            bc_weight: 0.12,
            objectives: poe2_objectives(),
            sample: SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true),
            nms: NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() },
            amp: opts.amp,
            seed: 42 ^ 0x504F_4532,
            device: opts.device,
            ..OmniRlTrainConfig::default()
        }
    } else {
        OmniRlTrainConfig {
            iterations: opts.iterations,
            batch_size: opts.batch_size,
            imagination_horizon: opts.horizon,
            gamma: 0.95,
            lambda: 0.95,
            offline_critic_weight: 0.30,
            bc_weight: 0.12,
            objectives: poe2_objectives(),
            sample: SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true),
            nms: NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() },
            amp: opts.amp,
            seed: 42 ^ 0x504F_4532,
            device: opts.device,
            ..OmniRlTrainConfig::sota()
        }
    };
    if let Some(lr) = rl_actor_lr {
        rl_cfg.actor_lr = lr;
    }
    if let Some(lr) = rl_critic_lr {
        rl_cfg.critic_lr = lr;
    }
    rl_cfg.validate()?;
    Ok((ac_cfg, rl_cfg))
}

/// Validate that a `--skip-world` checkpoint's [`OmniModelConfig`] matches the PoE2 dataset & schema.
pub(crate) fn validate_skip_world_config(
    model_path: &Path,
    mcfg: &OmniModelConfig,
    expected_res: [u32; 2],
    expected_action: &WorldActionConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let [mw, mh] = mcfg.image_size;
    if [mw, mh] != [expected_res[0] as usize, expected_res[1] as usize] {
        return Err(format!(
            "--skip-world checkpoint `{}` has image_size {}x{}, which does not match dataset resolution {}x{}",
            model_path.display(),
            mw,
            mh,
            expected_res[0],
            expected_res[1]
        )
        .into());
    }
    if &mcfg.action != expected_action {
        return Err(format!(
            "--skip-world checkpoint `{}` has action {:?}, expected {:?}",
            model_path.display(),
            mcfg.action,
            expected_action
        )
        .into());
    }
    if mcfg.context_len != CONTEXT_LEN {
        return Err(format!(
            "--skip-world checkpoint `{}` has context_len {}, expected {CONTEXT_LEN}",
            model_path.display(),
            mcfg.context_len
        )
        .into());
    }
    if mcfg.num_classes != NUM_CLASSES {
        return Err(format!(
            "--skip-world checkpoint `{}` has num_classes {}, expected {NUM_CLASSES}",
            model_path.display(),
            mcfg.num_classes
        )
        .into());
    }
    let expected_classes: Vec<&str> = CLASS_NAMES.to_vec();
    let actual_classes: Vec<&str> = mcfg.class_names.iter().map(String::as_str).collect();
    if actual_classes != expected_classes {
        return Err(format!(
            "--skip-world checkpoint `{}` has class_names {actual_classes:?}, expected {expected_classes:?}",
            model_path.display()
        )
        .into());
    }
    if !mcfg.predict_reward_done {
        return Err(format!(
            "--skip-world checkpoint `{}` has predict_reward_done=false (PoE2 RL requires reward/done head)",
            model_path.display()
        )
        .into());
    }
    if mcfg.latent_space {
        return Err(format!(
            "--skip-world checkpoint `{}` has latent_space=true (PoE2 expects a pixel-space model)",
            model_path.display()
        )
        .into());
    }
    Ok(())
}

/// Load an existing `out_dir/omni_poe2.folo` checkpoint for `--skip-world` Stage 2B/2C retraining.
pub(crate) fn load_skip_world_model(
    model_path: &Path,
    expected_res: [u32; 2],
    expected_action: &WorldActionConfig,
    device: Device,
) -> Result<FoloOmniModel, Box<dyn std::error::Error>> {
    if !model_path.is_file() {
        return Err(format!(
            "--skip-world requires an existing world model checkpoint at `{}`",
            model_path.display()
        )
        .into());
    }
    let (mut model, _) = load_omni_weights(model_path)?;
    validate_skip_world_config(model_path, model.config(), expected_res, expected_action)?;
    if !device.is_cpu() {
        model.to_device(device)?;
    }
    model.eval();
    Ok(model)
}

pub fn run_train(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_train_flags(args)?;

    let root = work_dir_from_args(args)?;
    let from_sim = has_flag(args, "--from-sim");
    let skip_world = has_flag(args, "--skip-world");
    let tensor_cores = has_flag(args, "--tensor-cores");
    let legacy_objective = has_flag(args, "--legacy-objective");
    let legacy_rl = has_flag(args, "--legacy-rl");

    let dataset_subdir = validate_subdir_name(
        "--dataset-subdir",
        &parse_arg_str(args, "--dataset-subdir")?
            .unwrap_or_else(|| if from_sim { "sim_dataset".to_string() } else { "dataset".to_string() }),
    )?;
    let ds_root = root.join(&dataset_subdir);
    let out_subdir = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?
            .unwrap_or_else(|| if from_sim { "out_sim".to_string() } else { "out".to_string() }),
    )?;
    let out_dir = root.join(&out_subdir);
    let model_path = out_dir.join("omni_poe2.folo");

    let epochs: u32 = parse_arg(args, "--epochs", 16)?;
    let batch_size: usize = parse_arg(args, "--batch", 16)?;
    let grad_accum_steps: usize = parse_arg(args, "--grad-accum", 1)?;
    let lr0: f64 = parse_arg(args, "--lr", 3.2e-4)?;
    let head_lr_scale: f64 = parse_arg(args, "--head-lr-scale", 3.5)?;
    let bptt_steps: usize = parse_arg(args, "--bptt", 1)?;
    let memory_channels: usize = parse_arg(args, "--memory-channels", 0)?;
    let sf_prob: f32 = parse_arg(args, "--sf", 0.35)?;
    let sf_steps: usize = parse_arg(args, "--sf-steps", 2)?;
    let rare_class_oversample: usize = parse_arg(args, "--rare-oversample", 2)?;
    let warm_start = parse_arg_str(args, "--warm-start")?;
    let amp = has_flag(args, "--amp");
    // PoE2 HUD is horizontally asymmetric (crimson Life Orb bottom-left, sapphire Mana Orb bottom-right),
    // so horizontal flipping defaults to 0.0 unless explicitly opted in.
    let flip_lr: f32 = parse_arg(args, "--flip-lr", 0.0)?;
    let rl_iters: usize = parse_arg(args, "--rl-iters", 200)?;
    let rl_horizon: usize = parse_arg(args, "--rl-horizon", 6)?;
    let rl_hidden: usize = parse_arg(args, "--rl-hidden", 192)?;
    let vh_epochs: usize = parse_arg(args, "--vh-epochs", 25)?;

    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    if device_str != "gpu" && device_str != "cpu" {
        return Err(format!("invalid --device `{device_str}` (expected `gpu` or `cpu`)").into());
    }
    let rl_batch: usize = parse_arg(args, "--rl-batch", if device_str == "cpu" { 8 } else { 16 })?;
    let loader_workers: usize = parse_arg(args, "--workers", if device_str == "cpu" { 0 } else { 4 })?;

    // Validate objective and all Stage 2B RL args BEFORE initializing GPU or creating directories.
    let (objective, adaptive_task_balance) = build_poe2_objective_from_args(args)?;
    validate_rl_train_args(rl_iters, rl_batch, rl_horizon, rl_hidden, legacy_rl)?;
    for flag in ["--rl-actor-lr", "--rl-critic-lr"] {
        if let Some(lr) = parse_opt_arg::<f64>(args, flag)?
            && (!lr.is_finite() || lr <= 0.0)
        {
            return Err(format!("{flag} must be finite and > 0.0, got {lr}").into());
        }
    }

    let scale_str = parse_arg_str(args, "--scale")?.unwrap_or_else(|| "n".to_string());
    let scale = match scale_str.as_str() {
        "m" => OmniScale::Medium,
        "s" => OmniScale::Small,
        "n" => OmniScale::Nano,
        "tiny" => OmniScale::TinyTest,
        other => return Err(format!("invalid --scale `{other}` (expected `tiny`, `n`, `s`, or `m`)").into()),
    };

    if skip_world && !model_path.is_file() {
        return Err(format!(
            "--skip-world requires an existing world model checkpoint at `{}`",
            model_path.display()
        )
        .into());
    }

    let loaded = open_world(&ds_root)?;
    let [res_w, res_h] = loaded.manifest.resolution;
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Val).clone());
    let expected_action_space = action_space();
    if train_ds.action_space() != &expected_action_space {
        return Err(format!(
            "dataset `{}` action_space {:?} does not match expected PoE2 action_space {:?}",
            ds_root.display(),
            train_ds.action_space(),
            expected_action_space
        )
        .into());
    }
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())?;
    let classes: Vec<String> = CLASS_NAMES.iter().map(|s| (*s).to_string()).collect();

    let device = init_device(&device_str, tensor_cores)?;
    let tc_active = gpu_tensor_cores_active(device);
    if tensor_cores && !device.is_cpu() && !tc_active {
        let status = folo_gpu::context_for(device)
            .map(|c| c.tensor_cores_status())
            .unwrap_or_else(|| "unavailable".to_string());
        eprintln!(
            "  [WARN] --tensor-cores requested on {device:?}, but GPU tensor cores are not active ({status})."
        );
    }

    let best_model = if skip_world {
        let loaded_model = load_skip_world_model(&model_path, [res_w, res_h], &action_cfg, device)?;
        println!(
            "=== Stage 2A: Skipped (--skip-world); loaded FoloOmniModel ({:?}, {:.2}M params @ {}x{}, tc={tc_active}) from {} ===",
            loaded_model.config().scale,
            loaded_model.num_parameters() as f64 / 1e6,
            res_w,
            res_h,
            model_path.display()
        );
        loaded_model
    } else {
        fs::create_dir_all(&out_dir)?;
        let mut mcfg = OmniModelConfig::new(
            scale,
            [res_w as usize, res_h as usize],
            NUM_CLASSES,
            CONTEXT_LEN,
            action_cfg,
        )
        .with_class_names(classes)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
        if memory_channels > 0 {
            mcfg = mcfg.with_memory_channels(memory_channels);
        }

        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(42))?;
        if let Some(ref ws_path) = warm_start {
            let rep = transfer_from_world_or_vision(&model, ws_path)?;
            println!(
                "  [WARM-START] Loaded {} tensors from `{}` (source_task={}, skipped={})",
                rep.loaded,
                ws_path,
                rep.source_task,
                rep.skipped_names.len()
            );
            if let Some(ref warn) = rep.low_coverage_warning {
                eprintln!("  [WARM-START WARNING] {warn}");
            }
        }
        let n_params = model.num_parameters();
        let obj_tag = if legacy_objective { "legacy" } else { "sota_v2" };
        println!(
            "=== Stage 2A: Training FoloOmniModel ({:?}, {:.2}M params) @ {}x{}, L={}, epochs={}, bs={}x{}, lr={:.1e}, amp={}, tc={}, obj={} (lap={:.2}, sf_rect={:.2}, pg={:.2}, occ={:.2}, adapt_bal={}), bptt={}, mem_ch={}, sf={:.2}x{}, flip_lr={:.2} ===",
            scale,
            n_params as f64 / 1e6,
            res_w,
            res_h,
            CONTEXT_LEN,
            epochs,
            batch_size,
            grad_accum_steps,
            lr0,
            amp,
            tc_active,
            obj_tag,
            objective.laplacian_flow_weight,
            objective.flow_straightness_weight,
            objective.prior_grad_scale,
            objective.small_entity_knockout_prob,
            adaptive_task_balance,
            bptt_steps,
            memory_channels,
            sf_prob,
            sf_steps,
            flip_lr
        );

        let flip_action_map = (flip_lr > 0.0).then(|| {
            // Swap West (3) <-> East (4), leaving Hold/N/S/Dodge/Burst/Flask unchanged.
            FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 5, 6, 7] }
        });
        let augment = if from_sim {
            SequenceAugmentConfig { hsv: [0.0, 0.0, 0.0], flip_lr, flip_action_map }
        } else {
            SequenceAugmentConfig { hsv: [0.012, 0.18, 0.18], flip_lr, flip_action_map }
        };

        let train_cfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs,
            batch_size,
            grad_accum_steps,
            optimizer: WorldOptimizerChoice::AdamW,
            lr0,
            head_lr_scale,
            weight_decay: 1e-3,
            warmup_epochs: (epochs as f32 * 0.08).clamp(0.5, 1.5),
            lr_min_ratio: 0.05,
            wsd_decay_fraction: 0.25,
            grad_clip: 5.0,
            use_ema: true,
            amp,
            bptt_steps,
            self_forcing_prob: sf_prob,
            self_forcing_steps: sf_steps,
            self_forcing_ramp_epochs: (epochs / 5).max(1),
            context_noise_std: 0.03,
            terminal_oversample: 4,
            rare_class_oversample,
            adaptive_task_balance,
            best_metric: OmniBestMetric::joint_balanced(),
            cache_ram: true,
            augment,
            objective,
            sample: SampleConfig::new(OdeSolver::Euler, 4),
            val_every: (epochs / 5).max(1),
            val_episodes: 4,
            val_horizon: 4,
            loader_workers,
            seed: 42,
            device,
            ..OmniTrainConfig::default()
        };

        let mut trainer = OmniTrainer::new_world(
            model,
            train_ds.clone(),
            Some(val_ds.clone()),
            train_cfg,
            Some(out_dir.clone()),
        )?;
        let mut cb = |rep: &folo_omni::OmniEpochReport| {
            let l = rep.train_loss;
            println!(
                "  ep {:02}/{:02} | tot={:.4} flow={:.4} perc={:.4} det={:.4} ffeat={:.4} fdet={:.4} rew={:.4} done={:.4} | val_psnr={:?} val_map50={:?} | lr={:.2e} ({:.1}s)",
                rep.epoch,
                epochs,
                l.total,
                l.flow,
                l.perceptual,
                l.det,
                l.future_feat,
                l.future_det,
                l.reward,
                l.done,
                rep.val_psnr_1step.map(|v| format!("{v:.2}dB")),
                rep.val_map50.map(|v| format!("{v:.3}")),
                rep.lr,
                rep.duration_s
            );
        };
        let summary = trainer.run(None, Some(&mut cb))?;
        let best = trainer.into_best_model()?;
        let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, Some(action_space()))?;
        save_omni_weights(&model_path, &best, &meta, None)?;
        println!(
            "Saved best FoloOmniModel -> {} (best_epoch={:?}, best_val_psnr={:?}, best_val_map50={:?}, total={:.1}s)",
            model_path.display(),
            summary.best_epoch,
            summary.best_val_psnr,
            summary.best_val_map50,
            t0.elapsed().as_secs_f64()
        );
        if let Some(vram) = format_vram_stats(device) {
            println!("  [Stage 2A GPU] {vram}");
        }
        best
    };

    if rl_iters > 0 {
        let trl0 = Instant::now();
        let (ac_cfg, rl_cfg) = build_poe2_rl_configs_from_args(
            args,
            best_model.config(),
            RlBuildOpts {
                iterations: rl_iters,
                batch_size: rl_batch,
                horizon: rl_horizon,
                hidden_dim: rl_hidden,
                amp,
                device,
            },
        )?;
        let rl_tag = if legacy_rl { "legacy" } else { "sota" };
        println!(
            "\n=== Stage 2B: Training OmniActorCritic ({rl_tag}: {:?}, simnorm={}, q_critic={}, {}b | {rl_iters} iters, B={rl_batch}, H={rl_horizon}, hidden={rl_hidden}, actor_lr={:.1e}, critic_lr={:.1e}, ppo={}x{:.2}, fp_feats={}) ===",
            ac_cfg.feature_mode,
            ac_cfg.simnorm_groups,
            ac_cfg.use_q_critic,
            ac_cfg.twohot.num_bins,
            rl_cfg.actor_lr,
            rl_cfg.critic_lr,
            rl_cfg.ppo_epochs,
            rl_cfg.ppo_clip_eps,
            rl_cfg.use_future_pyramid_features
        );
        let mut rl_trainer =
            OmniRlTrainer::new(best_model.clone_weights()?, ac_cfg, rl_cfg, train_ds.as_ref())?;
        let rl_rep = rl_trainer.train()?;
        let ac = rl_trainer.into_actor_critic();
        let ac_path = out_dir.join("omni_actor_critic_poe2.folo");
        save_omni_actor_critic(&ac_path, &ac, &action_space(), None)?;
        println!(
            "Saved OmniActorCritic -> {} (iters={}, critic_loss={:.4}, actor_loss={:.4}, imagined_ret={:+.3}, {:.1}s)",
            ac_path.display(),
            rl_rep.iterations_completed,
            rl_rep.final_critic_loss,
            rl_rep.final_actor_loss,
            rl_rep.final_imagined_return,
            trl0.elapsed().as_secs_f64()
        );
        if let Some(vram) = format_vram_stats(device) {
            println!("  [Stage 2B GPU] {vram}");
        }
    }

    if vh_epochs > 0 {
        let tv0 = Instant::now();
        println!("\n=== Stage 2C: Training TD(lambda) WorldValueHead ({vh_epochs} epochs) ===");
        let vh_mcfg = WorldValueHeadConfig::new(3 * CONTEXT_LEN);
        let mut vcfg = ValueHeadTrainConfig::new(vh_mcfg, [res_w, res_h])
            .with_device(device)
            .with_epochs(vh_epochs)
            .with_batch_size(32)
            .with_td_lambda(0.95, 0.90);
        vcfg.context_len = CONTEXT_LEN;
        vcfg.lr = 6e-4;
        vcfg.seed = 101;
        let mut vh_trainer = ValueHeadTrainer::new(vcfg, train_ds.as_ref(), None)?;
        let vh_rep = vh_trainer.train()?;
        let vh_model = vh_trainer.into_model();
        let vh_path = out_dir.join("value_head_poe2.folo");
        vh_model.save_folo(&vh_path)?;
        println!(
            "Saved TD(lambda) WorldValueHead -> {} (steps={}, twohot_ce={:.4}, mae={:.4}, {:.1}s)",
            vh_path.display(),
            vh_rep.steps_completed,
            vh_rep.final_twohot_ce,
            vh_rep.final_mae,
            tv0.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_omni::OmniRlFeatureMode;

    fn tiny_model_cfg() -> OmniModelConfig {
        let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
        OmniModelConfig::new(OmniScale::TinyTest, [64, 64], NUM_CLASSES, CONTEXT_LEN, action_cfg)
            .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
            .with_reward_done(true)
            .with_iou_head(true)
            .with_object_prior(true)
            .with_predictive_fusion(true)
    }

    #[test]
    fn train_flag_validation_accepts_wave3_flags_and_rejects_bad_args() {
        let ok: Vec<String> = [
            "--tensor-cores",
            "--dataset-subdir",
            "dataset_v2",
            "--skip-world",
            "--legacy-objective",
            "--no-adaptive-balance",
            "--laplacian-flow",
            "0.30",
            "--straight-flow",
            "0.20",
            "--prior-grad-scale",
            "0.25",
            "--occlusion-prob",
            "0.40",
            "--legacy-rl",
            "--rl-actor-lr",
            "4e-4",
            "--rl-critic-lr",
            "1.5e-3",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_train_flags(&ok).is_ok());

        let unknown = vec!["--not-a-real-flag".to_string()];
        assert!(validate_train_flags(&unknown).is_err());

        let missing_val = vec!["--laplacian-flow".to_string()];
        assert!(validate_train_flags(&missing_val).is_err());
    }

    #[test]
    fn objective_builder_defaults_to_sota_v2_and_honors_legacy_and_overrides() {
        let (obj, adapt) = build_poe2_objective_from_args(&[]).unwrap();
        assert!(adapt, "adaptive_task_balance must default to true");
        assert!((obj.laplacian_flow_weight - 0.25).abs() < 1e-6);
        assert!((obj.flow_straightness_weight - 0.15).abs() < 1e-6);
        assert!((obj.prior_grad_scale - 0.25).abs() < 1e-6);
        assert!((obj.small_entity_knockout_prob - 0.35).abs() < 1e-6);
        assert!((obj.context_corrupt_prob - 0.25).abs() < 1e-6);
        assert!((obj.motion_flow_weight - 2.0).abs() < 1e-6);
        assert!(obj.jepa_use_ema_target);

        let no_adapt_args = vec!["--no-adaptive-balance".to_string()];
        let (_, adapt_off) = build_poe2_objective_from_args(&no_adapt_args).unwrap();
        assert!(!adapt_off);

        let legacy_args = vec!["--legacy-objective".to_string()];
        let (leg, leg_adapt) = build_poe2_objective_from_args(&legacy_args).unwrap();
        assert!(!leg_adapt);
        assert_eq!(leg.laplacian_flow_weight, 0.0);
        assert_eq!(leg.flow_straightness_weight, 0.0);
        assert_eq!(leg.prior_grad_scale, 1.0);
        assert_eq!(leg.small_entity_knockout_prob, 0.0);

        let ov_args: Vec<String> = [
            "--laplacian-flow",
            "0.40",
            "--straight-flow",
            "0.05",
            "--prior-grad-scale",
            "0.50",
            "--occlusion-prob",
            "0.60",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let (ov, ov_adapt) = build_poe2_objective_from_args(&ov_args).unwrap();
        assert!(ov_adapt);
        assert!((ov.laplacian_flow_weight - 0.40).abs() < 1e-6);
        assert!((ov.flow_straightness_weight - 0.05).abs() < 1e-6);
        assert!((ov.prior_grad_scale - 0.50).abs() < 1e-6);
        assert!((ov.small_entity_knockout_prob - 0.60).abs() < 1e-6);

        let bad_scale = vec!["--prior-grad-scale".to_string(), "1.5".to_string()];
        assert!(build_poe2_objective_from_args(&bad_scale).is_err());
        let bad_occ = vec!["--occlusion-prob".to_string(), "-0.1".to_string()];
        assert!(build_poe2_objective_from_args(&bad_occ).is_err());
    }

    #[test]
    fn rl_config_builder_defaults_to_sota_geospatial_q_critic_and_honors_legacy_and_lrs() {
        let mcfg = tiny_model_cfg();
        let opts = RlBuildOpts {
            iterations: 100,
            batch_size: 8,
            horizon: 6,
            hidden_dim: 192,
            amp: false,
            device: Device::Cpu,
        };
        let (ac_sota, rl_sota) = build_poe2_rl_configs_from_args(&[], &mcfg, opts).unwrap();
        assert_eq!(ac_sota.feature_mode, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(ac_sota.simnorm_groups, 8);
        assert!(ac_sota.use_q_critic);
        assert_eq!(ac_sota.twohot.num_bins, 65);
        assert!((rl_sota.actor_lr - 5e-4).abs() < 1e-12);
        assert!((rl_sota.critic_lr - 2e-3).abs() < 1e-12);
        assert!(rl_sota.use_future_pyramid_features);
        assert_eq!(rl_sota.ppo_epochs, 3);
        assert!((rl_sota.ppo_clip_eps - 0.2).abs() < 1e-6);
        assert!((rl_sota.curiosity_beta - 0.05).abs() < 1e-6);
        assert!((rl_sota.prioritized_replay_alpha - 0.6).abs() < 1e-6);

        let legacy_args = vec!["--legacy-rl".to_string()];
        let (ac_leg, rl_leg) = build_poe2_rl_configs_from_args(&legacy_args, &mcfg, opts).unwrap();
        assert_eq!(ac_leg.feature_mode, OmniRlFeatureMode::LegacyPool);
        assert_eq!(ac_leg.simnorm_groups, 0);
        assert!(!ac_leg.use_q_critic);
        assert_eq!(ac_leg.twohot.num_bins, 255);
        assert!((rl_leg.actor_lr - 3e-4).abs() < 1e-12);
        assert!((rl_leg.critic_lr - 3e-4).abs() < 1e-12);
        assert!(!rl_leg.use_future_pyramid_features);

        let lr_args: Vec<String> = ["--rl-actor-lr", "7.5e-4", "--rl-critic-lr", "1.2e-3"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let (_, rl_ov) = build_poe2_rl_configs_from_args(&lr_args, &mcfg, opts).unwrap();
        assert!((rl_ov.actor_lr - 7.5e-4).abs() < 1e-12);
        assert!((rl_ov.critic_lr - 1.2e-3).abs() < 1e-12);

        let bad_lr = vec!["--rl-critic-lr".to_string(), "0.0".to_string()];
        assert!(build_poe2_rl_configs_from_args(&bad_lr, &mcfg, opts).is_err());
    }

    #[test]
    fn rl_train_args_validation_enforces_simnorm_and_positive_bounds() {
        assert!(validate_rl_train_args(0, 0, 0, 0, false).is_ok());
        assert!(validate_rl_train_args(10, 8, 6, 192, false).is_ok());
        assert!(validate_rl_train_args(10, 8, 6, 16, false).is_ok());
        assert!(validate_rl_train_args(10, 8, 6, 12, false).is_err(), "not divisible by 8");
        assert!(validate_rl_train_args(10, 8, 6, 8, false).is_err(), "simplex width < 2");
        assert!(validate_rl_train_args(10, 0, 6, 192, false).is_err(), "rl_batch == 0");
        assert!(validate_rl_train_args(10, 8, 0, 192, false).is_err(), "rl_horizon == 0");

        assert!(validate_rl_train_args(10, 8, 6, 1, true).is_ok());
        assert!(validate_rl_train_args(10, 8, 6, 10, true).is_ok());
        assert!(validate_rl_train_args(10, 8, 6, 0, true).is_err());
    }

    #[test]
    fn skip_world_loads_existing_tiny_checkpoint_and_validates_all_invariants() {
        let td = folo_test_support::TestDir::new("poe2-skip-world");
        let missing = td.path().join("omni_poe2.folo");
        let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
        assert!(load_skip_world_model(&missing, [64, 64], &action_cfg, Device::Cpu).is_err());

        // Preflight inside run_train must fail before creating an empty out_subdir.
        let typo_out = td.path().join("out_typo");
        let preflight_args: Vec<String> = [
            "--work-dir",
            &td.path().display().to_string(),
            "--out-subdir",
            "out_typo",
            "--skip-world",
            "--device",
            "cpu",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(run_train(&preflight_args).is_err());
        assert!(!typo_out.exists(), "--skip-world preflight must not create empty out_dir");

        let mcfg = tiny_model_cfg();
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(7)).unwrap();
        let meta = OmniWeightsMeta::new(mcfg.clone(), OdeSolver::Euler, 4, Some(action_space())).unwrap();
        save_omni_weights(&missing, &model, &meta, None).unwrap();

        let loaded = load_skip_world_model(&missing, [64, 64], &action_cfg, Device::Cpu).unwrap();
        assert_eq!(loaded.config().scale, OmniScale::TinyTest);
        assert_eq!(loaded.config().image_size, [64, 64]);

        assert!(load_skip_world_model(&missing, [96, 96], &action_cfg, Device::Cpu).is_err());

        // Validate every remaining mcfg invariant directly.
        assert!(validate_skip_world_config(&missing, &mcfg, [64, 64], &action_cfg).is_ok());

        let mut bad_action = mcfg.clone();
        bad_action.action = WorldActionConfig::Discrete { num_actions: 4 };
        assert!(validate_skip_world_config(&missing, &bad_action, [64, 64], &action_cfg).is_err());

        let mut bad_ctx = mcfg.clone();
        bad_ctx.context_len = 2;
        assert!(validate_skip_world_config(&missing, &bad_ctx, [64, 64], &action_cfg).is_err());

        let mut bad_nc = mcfg.clone();
        bad_nc.num_classes = 3;
        assert!(validate_skip_world_config(&missing, &bad_nc, [64, 64], &action_cfg).is_err());

        let mut bad_names = mcfg.clone();
        bad_names.class_names = vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()];
        assert!(validate_skip_world_config(&missing, &bad_names, [64, 64], &action_cfg).is_err());

        let mut bad_rd = mcfg.clone();
        bad_rd.predict_reward_done = false;
        assert!(validate_skip_world_config(&missing, &bad_rd, [64, 64], &action_cfg).is_err());

        let mut bad_lat = mcfg;
        bad_lat.latent_space = true;
        assert!(validate_skip_world_config(&missing, &bad_lat, [64, 64], &action_cfg).is_err());
    }
}
