//! Configuration building, argument validation, `--resume` compatibility checks, and step-budget
//! estimation for `folo omni train`.

use std::path::Path;
use std::sync::Arc;

use folo_api::{OmniTrainMode, json};
use folo_core::Device;
use folo_data::world::{
    FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling, WorldDataset,
};
use folo_nn::io::FoloFile;
use folo_omni::{
    OmniError, OmniModelConfig, OmniObjectiveConfig, OmniTrainConfig, OmniWeightsMeta,
    inspect_omni_checkpoint,
};

use crate::bench::not_found_err;
use crate::cli::{OmniClsLossArg, OmniTrainArgs, bounds};
use crate::output::CliError;
use crate::world::rollout::{check_non_neg_all, check_opt_paths, check_unit_all};
use crate::world::train::TrainFlags;
use crate::world::{
    check_bound_f64, check_bound_u64, check_non_empty_path, check_non_neg_f32, check_pos, invalid_config,
    parse_size,
};

use super::super::omni_weights_error;

pub(super) const DEFAULT_EPOCHS: u32 = 50;
pub(super) const DEFAULT_AUX_VISION_EVERY: usize = 4;
pub(super) const MAX_OMNI_TRAIN_SIZE: u32 = 2048;

pub(super) fn validate_train_args(args: &OmniTrainArgs) -> Result<(), CliError> {
    check_non_empty_path("--dataset", &args.dataset)?;
    check_opt_paths(&[
        ("--output", args.output.as_deref()),
        ("--aux-vision", args.aux_vision.as_deref()),
        ("--vae", args.vae.as_deref()),
    ])?;
    check_bound_u64("--epochs", args.epochs.map(u64::from), bounds::TRAIN_EPOCHS, "in 1..=10000")?;
    check_pos("--steps", args.steps)?;
    check_pos("--batch", args.batch as u64)?;
    check_bound_f64("--lr", args.lr, bounds::TRAIN_LR0, "in (0, 10)")?;
    check_bound_u64("--context", args.context as u64, bounds::OMNI_CONTEXT_LEN, "in 1..=64")?;
    check_bound_u64(
        "--memory-channels",
        args.memory_channels as u64,
        bounds::WORLD_MEMORY_CHANNELS,
        "0 or in 4..=512",
    )?;
    check_bound_u64("--dfl-margin", u64::from(args.dfl_margin), bounds::OMNI_DFL_MARGIN, "in 0..=4")?;
    check_bound_u64(
        "--rare-class-oversample",
        args.rare_class_oversample as u64,
        bounds::OMNI_RARE_CLASS_OVERSAMPLE,
        "in 1..=16",
    )?;
    check_non_neg_all(&[
        ("--subcell-weight", args.subcell_weight),
        ("--stal-min-px", args.stal_min_px),
        ("--min-box-size", args.min_box_size),
        ("--vfl-gamma", args.vfl_gamma),
        ("--iou-loss-weight", args.iou_loss_weight),
        ("--motion-flow-weight", args.motion_flow_weight),
        ("--laplacian-flow-weight", args.laplacian_flow_weight),
        ("--flow-straightness-weight", args.flow_straightness_weight),
        ("--jepa-cosine-weight", args.jepa_cosine_weight),
    ])?;
    check_unit_all(&[
        ("--box-nwd-weight", args.box_nwd_weight),
        ("--tal-nwd-weight", args.tal_nwd_weight),
        ("--prior-grad-scale", args.prior_grad_scale),
        ("--small-entity-knockout-prob", args.small_entity_knockout_prob),
        ("--context-corrupt-prob", args.context_corrupt_prob),
    ])?;
    check_bound_f64("--mal-gamma", args.mal_gamma.map(f64::from), bounds::OMNI_MAL_GAMMA, "in 0..=5")?;
    check_bound_f64("--vfl-alpha", args.vfl_alpha.map(f64::from), bounds::POSITIVE_FLOAT, "and > 0")?;
    if let Some(b) = args.qfl_beta {
        check_non_neg_f32("--qfl-beta", b)?;
        invalid_if!(b > 0.0 && b < 1.0, "`--qfl-beta` must be 0 or >= 1.0, got {b}");
    }
    if let (Some(cls), Some(mal)) = (args.cls_loss, args.mal_gamma)
        && cls != OmniClsLossArg::Bce
        && mal > 0.0
    {
        return Err(invalid_config(format!(
            "`--cls-loss {}` cannot be combined with `--mal-gamma {mal}` > 0 (set `--mal-gamma 0` or `--cls-loss bce`)",
            cls.as_str()
        )));
    }
    check_bound_f64("--encoder-lr-scale", args.encoder_lr_scale, bounds::POSITIVE_FLOAT, "and > 0")?;
    check_bound_f64("--dynamics-lr-scale", args.dynamics_lr_scale, bounds::POSITIVE_FLOAT, "and > 0")?;
    check_pos("--aux-vision-every", args.aux_vision_every.map(|v| v as u64))?;
    check_bound_f64(
        "--aux-vision-weight",
        args.aux_vision_weight.map(f64::from),
        bounds::POSITIVE_FLOAT,
        "and > 0",
    )?;
    if let Some(ref sz) = args.size {
        let _ = parse_size(sz, 32, MAX_OMNI_TRAIN_SIZE, 32)?;
    }
    Ok(())
}

pub(super) struct ResumeCheckpointInfo {
    pub(super) meta: OmniWeightsMeta,
    pub(super) train_cfg: OmniTrainConfig,
    pub(super) used_aux_vision: bool,
}

pub(super) fn read_resume_checkpoint(path: &Path) -> Result<ResumeCheckpointInfo, CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a `.folo` omni checkpoint (`weights/last.folo`) written by `folo omni train`"));
    }
    let (meta, train_cfg) = inspect_omni_checkpoint(path).map_err(|e| omni_weights_error(path, e))?;
    let file = FoloFile::open(path).map_err(|e| omni_weights_error(path, e.into()))?;
    let used_aux_vision =
        match file.as_custom_metadata().and_then(|cm| cm.extra.get("folo.omni.aux_vision_state")) {
            Some(raw) => {
                let val: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                    omni_weights_error(
                        path,
                        OmniError::Invalid(format!("invalid folo.omni.aux_vision_state metadata value: {e}")),
                    )
                })?;
                val.get("used_aux_vision").and_then(serde_json::Value::as_bool).ok_or_else(|| {
                    omni_weights_error(
                        path,
                        OmniError::Invalid(
                            "folo.omni.aux_vision_state metadata is missing boolean `used_aux_vision`".into(),
                        ),
                    )
                })?
            }
            None => false,
        };
    Ok(ResumeCheckpointInfo { meta, train_cfg, used_aux_vision })
}

pub(super) fn is_sota_objective(obj: &OmniObjectiveConfig) -> bool {
    obj.perceptual_loss_weight > 0.0
        || (obj.motion_flow_weight > 0.0
            && obj.jepa_cosine_weight > 0.0
            && obj.jepa_use_ema_target
            && obj.context_corrupt_prob > 0.0)
}

pub(super) fn is_sota_v2_objective(obj: &OmniObjectiveConfig) -> bool {
    is_sota_objective(obj)
        && (obj.laplacian_flow_weight > 0.0
            || obj.flow_straightness_weight > 0.0
            || obj.prior_grad_scale < 1.0
            || obj.small_entity_knockout_prob > 0.0)
}

fn apply_objective_overrides(args: &OmniTrainArgs, obj: &mut OmniObjectiveConfig) {
    let loss = &mut obj.loss_cfg;
    for (target, value) in [
        (&mut obj.subcell_weight, args.subcell_weight),
        (&mut loss.tal.stal_min_px, args.stal_min_px),
        (&mut loss.tal.min_box_size, args.min_box_size),
        (&mut loss.mal_gamma, args.mal_gamma),
        (&mut loss.vfl_alpha, args.vfl_alpha),
        (&mut loss.vfl_gamma, args.vfl_gamma),
        (&mut loss.qfl_beta, args.qfl_beta),
        (&mut loss.nwd_weight, args.box_nwd_weight),
        (&mut loss.tal.nwd_weight, args.tal_nwd_weight),
        (&mut obj.iou_loss_weight, args.iou_loss_weight),
        (&mut obj.motion_flow_weight, args.motion_flow_weight),
        (&mut obj.laplacian_flow_weight, args.laplacian_flow_weight),
        (&mut obj.flow_straightness_weight, args.flow_straightness_weight),
        (&mut obj.prior_grad_scale, args.prior_grad_scale),
        (&mut obj.small_entity_knockout_prob, args.small_entity_knockout_prob),
        (&mut obj.jepa_cosine_weight, args.jepa_cosine_weight),
        (&mut obj.context_corrupt_prob, args.context_corrupt_prob),
    ] {
        if let Some(v) = value {
            *target = v;
        }
    }
    if let Some(cls) = args.cls_loss {
        loss.cls_loss = cls.to_cls_loss_kind();
    }
    if args.jepa_use_ema_target || args.no_jepa_use_ema_target {
        obj.jepa_use_ema_target = args.jepa_use_ema_target;
    }
}

pub(super) fn build_fresh_train_config(
    args: &OmniTrainArgs,
    mode: OmniTrainMode,
    device: Device,
) -> OmniTrainConfig {
    let mut cfg = OmniTrainConfig {
        mode,
        epochs: if args.steps.is_some() { 1 } else { DEFAULT_EPOCHS },
        encoder_lr_scale: args.encoder_lr_scale,
        dynamics_lr_scale: args.dynamics_lr_scale,
        freeze_encoder_epochs: args.freeze_encoder_epochs,
        rare_class_oversample: args.rare_class_oversample,
        aux_vision_every: if args.aux_vision.is_some() {
            args.aux_vision_every.unwrap_or(DEFAULT_AUX_VISION_EVERY)
        } else {
            0
        },
        aux_vision_weight: args.aux_vision_weight.unwrap_or(1.0),
        best_metric: args.best_metric.to_omni_best_metric(),
        device,
        ..OmniTrainConfig::default()
    };
    apply_training_flags(args, &mut cfg, TrainFlags::All);
    if args.steps.is_some() {
        cfg.val_every = 0;
    }
    cfg
}

fn apply_training_flags(args: &OmniTrainArgs, cfg: &mut OmniTrainConfig, flags: TrainFlags<'_>) {
    if args.sota_v2 {
        cfg.objective = OmniObjectiveConfig::sota_v2();
    } else if args.sota {
        cfg.objective = OmniObjectiveConfig::sota();
    }
    apply_objective_overrides(args, &mut cfg.objective);
    cfg.epochs = args.epochs.unwrap_or(cfg.epochs);
    flags.set("adaptive_task_balance", &mut cfg.adaptive_task_balance, args.adaptive_task_balance);
    flags.set("batch", &mut cfg.batch_size, args.batch);
    flags.set("lr", &mut cfg.lr0, args.lr);
    flags.set("no_ema", &mut cfg.use_ema, !args.no_ema);
    flags.set("amp", &mut cfg.amp, args.amp);
    flags.set("seed", &mut cfg.seed, args.seed);
    if args.no_val {
        cfg.val_every = 0;
    } else {
        flags.set("val_every", &mut cfg.val_every, args.val_every);
    }
}

fn check_fixed<T: PartialEq + std::fmt::Display>(
    flags: &TrainFlags<'_>,
    id: &str,
    ctx: &str,
    requested: T,
    saved: T,
) -> Result<(), CliError> {
    if flags.includes(id) && requested != saved {
        return Err(invalid_config(format!(
            "cannot change `--{}` ({requested}) when resuming a {ctx}={saved}",
            id.replace('_', "-")
        )));
    }
    Ok(())
}

pub(super) fn apply_resume_overrides(
    args: &OmniTrainArgs,
    mut saved: OmniTrainConfig,
    saved_model: &OmniModelConfig,
    device: Device,
) -> Result<OmniTrainConfig, CliError> {
    let flags = TrainFlags::Explicit(&args.explicit);
    let reject = |flag: &str, got: String, ctx: String| {
        Err(invalid_config(format!("cannot change `{flag}` ({got}) when resuming a {ctx}")))
    };
    if flags.includes("scale") && args.scale.to_omni_scale() != saved_model.scale {
        return reject(
            "--scale",
            args.scale.to_omni_scale().as_str().into(),
            format!("`{}` checkpoint", saved_model.scale.as_str()),
        );
    }
    if flags.includes("size")
        && let Some(ref sz) = args.size
    {
        let p = parse_size(sz, 32, MAX_OMNI_TRAIN_SIZE, 32)?;
        if [p[0] as usize, p[1] as usize] != saved_model.image_size {
            return reject(
                "--size",
                format!("{}x{}", p[0], p[1]),
                format!("{}x{} checkpoint", saved_model.image_size[0], saved_model.image_size[1]),
            );
        }
    }
    // Compare in CLI validation order, before any mutable overrides are applied.
    macro_rules! fixed {
        ($(($id:literal, $ctx:literal, $req:expr, $sav:expr)),* $(,)?) => {
            $(check_fixed(&flags, $id, $ctx, $req, $sav)?;)*
        };
    }
    fixed!(
        ("context", "checkpoint with context_len", args.context, saved_model.context_len),
        (
            "memory_channels",
            "checkpoint with memory_channels",
            args.memory_channels,
            saved_model.memory_channels
        ),
        ("dfl_margin", "checkpoint with dfl_margin", args.dfl_margin, saved_model.dfl_margin),
        ("p2_head", "checkpoint with p2_head", args.p2_head, saved_model.p2_head),
        (
            "rare_class_oversample",
            "checkpoint trained with rare_class_oversample",
            args.rare_class_oversample,
            saved.rare_class_oversample
        ),
        (
            "freeze_encoder_epochs",
            "checkpoint trained with freeze_encoder_epochs",
            args.freeze_encoder_epochs,
            saved.freeze_encoder_epochs
        ),
        (
            "encoder_lr_scale",
            "checkpoint trained with encoder_lr_scale",
            args.encoder_lr_scale,
            saved.encoder_lr_scale
        ),
        (
            "dynamics_lr_scale",
            "checkpoint trained with dynamics_lr_scale",
            args.dynamics_lr_scale,
            saved.dynamics_lr_scale
        ),
    );
    if flags.includes("best_metric") && args.best_metric.to_omni_best_metric() != saved.best_metric {
        return reject(
            "--best-metric",
            args.best_metric.as_str().into(),
            format!("checkpoint trained with best_metric={:?}", saved.best_metric),
        );
    }
    if let Some(n) = args.aux_vision_every
        && n != saved.aux_vision_every
    {
        return reject(
            "--aux-vision-every",
            n.to_string(),
            format!("checkpoint trained with aux_vision_every={}", saved.aux_vision_every),
        );
    }
    if let Some(w) = args.aux_vision_weight
        && w.to_bits() != saved.aux_vision_weight.to_bits()
    {
        return reject(
            "--aux-vision-weight",
            w.to_string(),
            format!("checkpoint trained with aux_vision_weight={}", saved.aux_vision_weight),
        );
    }
    apply_training_flags(args, &mut saved, flags);
    saved.device = device;
    Ok(saved)
}

pub(super) fn check_val_episode_lengths(
    val_ds: &dyn WorldDataset,
    context_len: usize,
    val_horizon: usize,
) -> Result<(), CliError> {
    let needed = context_len.saturating_add(val_horizon);
    let longest = (0..val_ds.len()).map(|i| val_ds.episode_len(i)).max().unwrap_or(0);
    if longest < needed {
        return Err(invalid_config(format!(
            "validation split longest episode has {longest} frames, but context ({context_len}) + val_horizon ({val_horizon}) requires at least {needed}"
        ))
        .hint("pass `--no-val` or `--val-every 0`, lower `--context`, or generate longer episodes"));
    }
    Ok(())
}

pub(super) fn derive_step_budget_epochs(max_steps: u64, steps_per_epoch: u64) -> u32 {
    max_steps.div_ceil(steps_per_epoch.max(1)).clamp(1, u64::from(u32::MAX)) as u32
}

pub(super) fn estimate_world_steps_per_epoch(
    train_ds: Arc<dyn WorldDataset>,
    mcfg: &OmniModelConfig,
    tcfg: &OmniTrainConfig,
    dataset_path: &Path,
) -> Result<u64, CliError> {
    let effective_oversample =
        if mcfg.predict_reward_done && train_ds.has_dones() { tcfg.terminal_oversample } else { 1 };
    let effective_rare_oversample =
        if tcfg.mode == OmniTrainMode::Joint { tcfg.rare_class_oversample } else { 1 };
    let prefix_offset =
        if tcfg.bptt_steps == 1 && tcfg.self_forcing_prob > 0.0 { tcfg.self_forcing_steps } else { 0 };
    let loader_context_len = mcfg.context_len.checked_add(prefix_offset).ok_or_else(|| {
        invalid_config(format!(
            "context_len ({}) + self_forcing_steps ({prefix_offset}) overflows usize",
            mcfg.context_len
        ))
    })?;
    let loader = SequenceLoader::new(
        train_ds,
        SequenceLoaderConfig {
            batch_size: tcfg.batch_size,
            context_len: loader_context_len,
            rollout_len: tcfg.bptt_steps,
            frame_stride: 1,
            size: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            augment: None,
            u8_frames: false,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: true,
            drop_last: false,
            seed: tcfg.seed,
            terminal_oversample: effective_oversample,
            rare_class_oversample: effective_rare_oversample,
            load_boxes: tcfg.mode == OmniTrainMode::Joint && effective_rare_oversample > 1,
            cache: folo_data::CacheMode::None,
            ..SequenceLoaderConfig::default()
        },
    )
    .map_err(|e| crate::world::world_data_error(e, dataset_path))?;
    Ok(loader.batches_per_epoch().div_ceil(tcfg.grad_accum_steps).max(1) as u64)
}

#[test]
fn batch_is_validated_before_context() {
    use crate::cli::{Cli, Command, OmniArgs, OmniCommand};
    use clap::Parser;
    let cli =
        Cli::try_parse_from(["folo", "omni", "train", "--dataset", "ds", "--batch", "0", "--context", "0"])
            .unwrap();
    let Command::Omni(OmniArgs { command: OmniCommand::Train(args) }) = cli.command else { unreachable!() };
    let err = validate_train_args(&args).unwrap_err();
    assert!(err.message.contains("--batch"), "{}", err.message);
}
