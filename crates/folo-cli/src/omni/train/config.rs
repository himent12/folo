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
use crate::world::{
    check_bound_f64, check_bound_u64, check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32,
    invalid_config, parse_size,
};

use super::super::omni_weights_error;

pub(super) const DEFAULT_EPOCHS: u32 = 50;
pub(super) const DEFAULT_AUX_VISION_EVERY: usize = 4;
pub(super) const MAX_OMNI_TRAIN_SIZE: u32 = 2048;

pub(super) fn validate_train_args(args: &OmniTrainArgs) -> Result<(), CliError> {
    check_non_empty_path("--dataset", &args.dataset)?;
    for (flag, opt) in [("--output", &args.output), ("--aux-vision", &args.aux_vision), ("--vae", &args.vae)]
    {
        if let Some(p) = opt {
            check_non_empty_path(flag, p)?;
        }
    }
    if let Some(ep) = args.epochs {
        check_bound_u64("--epochs", u64::from(ep), bounds::TRAIN_EPOCHS, "in 1..=10000")?;
    }
    if let Some(st) = args.steps {
        check_pos("--steps", st)?;
    }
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
    for (flag, opt) in [
        ("--subcell-weight", args.subcell_weight),
        ("--stal-min-px", args.stal_min_px),
        ("--min-box-size", args.min_box_size),
        ("--vfl-gamma", args.vfl_gamma),
        ("--iou-loss-weight", args.iou_loss_weight),
        ("--motion-flow-weight", args.motion_flow_weight),
        ("--laplacian-flow-weight", args.laplacian_flow_weight),
        ("--flow-straightness-weight", args.flow_straightness_weight),
        ("--jepa-cosine-weight", args.jepa_cosine_weight),
    ] {
        if let Some(w) = opt {
            check_non_neg_f32(flag, w)?;
        }
    }
    for (flag, opt) in [
        ("--box-nwd-weight", args.box_nwd_weight),
        ("--tal-nwd-weight", args.tal_nwd_weight),
        ("--prior-grad-scale", args.prior_grad_scale),
        ("--small-entity-knockout-prob", args.small_entity_knockout_prob),
        ("--context-corrupt-prob", args.context_corrupt_prob),
    ] {
        if let Some(v) = opt {
            check_unit_f32(flag, v)?;
        }
    }
    if let Some(g) = args.mal_gamma {
        check_bound_f64("--mal-gamma", f64::from(g), bounds::OMNI_MAL_GAMMA, "in 0..=5")?;
    }
    if let Some(a) = args.vfl_alpha {
        check_bound_f64("--vfl-alpha", f64::from(a), bounds::POSITIVE_FLOAT, "and > 0")?;
    }
    if let Some(b) = args.qfl_beta {
        check_non_neg_f32("--qfl-beta", b)?;
        if b > 0.0 && b < 1.0 {
            return Err(invalid_config(format!("`--qfl-beta` must be 0 or >= 1.0, got {b}")));
        }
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
    if let Some(n) = args.aux_vision_every {
        check_pos("--aux-vision-every", n as u64)?;
    }
    if let Some(w) = args.aux_vision_weight {
        check_bound_f64("--aux-vision-weight", f64::from(w), bounds::POSITIVE_FLOAT, "and > 0")?;
    }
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
    if let Some(w) = args.subcell_weight {
        obj.subcell_weight = w;
    }
    if let Some(px) = args.stal_min_px {
        obj.loss_cfg.tal.stal_min_px = px;
    }
    if let Some(px) = args.min_box_size {
        obj.loss_cfg.tal.min_box_size = px;
    }
    if let Some(cls) = args.cls_loss {
        obj.loss_cfg.cls_loss = cls.to_cls_loss_kind();
    }
    if let Some(g) = args.mal_gamma {
        obj.loss_cfg.mal_gamma = g;
    }
    if let Some(a) = args.vfl_alpha {
        obj.loss_cfg.vfl_alpha = a;
    }
    if let Some(g) = args.vfl_gamma {
        obj.loss_cfg.vfl_gamma = g;
    }
    if let Some(b) = args.qfl_beta {
        obj.loss_cfg.qfl_beta = b;
    }
    if let Some(w) = args.box_nwd_weight {
        obj.loss_cfg.nwd_weight = w;
    }
    if let Some(w) = args.tal_nwd_weight {
        obj.loss_cfg.tal.nwd_weight = w;
    }
    if let Some(w) = args.iou_loss_weight {
        obj.iou_loss_weight = w;
    }
    if let Some(w) = args.motion_flow_weight {
        obj.motion_flow_weight = w;
    }
    if let Some(w) = args.laplacian_flow_weight {
        obj.laplacian_flow_weight = w;
    }
    if let Some(w) = args.flow_straightness_weight {
        obj.flow_straightness_weight = w;
    }
    if let Some(s) = args.prior_grad_scale {
        obj.prior_grad_scale = s;
    }
    if let Some(p) = args.small_entity_knockout_prob {
        obj.small_entity_knockout_prob = p;
    }
    if let Some(w) = args.jepa_cosine_weight {
        obj.jepa_cosine_weight = w;
    }
    if args.jepa_use_ema_target {
        obj.jepa_use_ema_target = true;
    } else if args.no_jepa_use_ema_target {
        obj.jepa_use_ema_target = false;
    }
    if let Some(p) = args.context_corrupt_prob {
        obj.context_corrupt_prob = p;
    }
}

pub(super) fn build_fresh_train_config(
    args: &OmniTrainArgs,
    mode: OmniTrainMode,
    device: Device,
) -> OmniTrainConfig {
    let epochs = args.epochs.unwrap_or(if args.steps.is_some() { 1 } else { DEFAULT_EPOCHS });
    let val_every = if args.no_val || args.steps.is_some() { 0 } else { args.val_every };
    let mut objective = if args.sota_v2 {
        OmniObjectiveConfig::sota_v2()
    } else if args.sota {
        OmniObjectiveConfig::sota()
    } else {
        OmniObjectiveConfig::default()
    };
    apply_objective_overrides(args, &mut objective);
    let aux_vision_every =
        if args.aux_vision.is_some() { args.aux_vision_every.unwrap_or(DEFAULT_AUX_VISION_EVERY) } else { 0 };
    let aux_vision_weight = args.aux_vision_weight.unwrap_or(1.0);

    OmniTrainConfig {
        mode,
        epochs,
        batch_size: args.batch,
        lr0: args.lr,
        encoder_lr_scale: args.encoder_lr_scale,
        dynamics_lr_scale: args.dynamics_lr_scale,
        freeze_encoder_epochs: args.freeze_encoder_epochs,
        use_ema: !args.no_ema,
        amp: args.amp,
        val_every,
        seed: args.seed,
        rare_class_oversample: args.rare_class_oversample,
        aux_vision_every,
        aux_vision_weight,
        adaptive_task_balance: args.adaptive_task_balance,
        best_metric: args.best_metric.to_omni_best_metric(),
        objective,
        device,
        ..OmniTrainConfig::default()
    }
}

pub(super) fn apply_resume_overrides(
    args: &OmniTrainArgs,
    mut saved: OmniTrainConfig,
    saved_model: &OmniModelConfig,
    device: Device,
) -> Result<OmniTrainConfig, CliError> {
    let is_explicit = |id: &str| args.explicit.iter().any(|k| k == id);
    let reject = |flag: &str, got: String, ctx: String| {
        Err(invalid_config(format!("cannot change `{flag}` ({got}) when resuming a {ctx}")))
    };
    if is_explicit("scale") && args.scale.to_omni_scale() != saved_model.scale {
        return reject(
            "--scale",
            args.scale.to_omni_scale().as_str().into(),
            format!("`{}` checkpoint", saved_model.scale.as_str()),
        );
    }
    if is_explicit("size")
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
    if is_explicit("context") && args.context != saved_model.context_len {
        return reject(
            "--context",
            args.context.to_string(),
            format!("checkpoint with context_len={}", saved_model.context_len),
        );
    }
    if is_explicit("memory_channels") && args.memory_channels != saved_model.memory_channels {
        return reject(
            "--memory-channels",
            args.memory_channels.to_string(),
            format!("checkpoint with memory_channels={}", saved_model.memory_channels),
        );
    }
    if is_explicit("dfl_margin") && args.dfl_margin != saved_model.dfl_margin {
        return reject(
            "--dfl-margin",
            args.dfl_margin.to_string(),
            format!("checkpoint with dfl_margin={}", saved_model.dfl_margin),
        );
    }
    if is_explicit("p2_head") && args.p2_head != saved_model.p2_head {
        return reject(
            "--p2-head",
            args.p2_head.to_string(),
            format!("checkpoint with p2_head={}", saved_model.p2_head),
        );
    }
    if is_explicit("rare_class_oversample") && args.rare_class_oversample != saved.rare_class_oversample {
        return reject(
            "--rare-class-oversample",
            args.rare_class_oversample.to_string(),
            format!("checkpoint trained with rare_class_oversample={}", saved.rare_class_oversample),
        );
    }
    if is_explicit("freeze_encoder_epochs") && args.freeze_encoder_epochs != saved.freeze_encoder_epochs {
        return reject(
            "--freeze-encoder-epochs",
            args.freeze_encoder_epochs.to_string(),
            format!("checkpoint trained with freeze_encoder_epochs={}", saved.freeze_encoder_epochs),
        );
    }
    if is_explicit("encoder_lr_scale") && args.encoder_lr_scale != saved.encoder_lr_scale {
        return reject(
            "--encoder-lr-scale",
            args.encoder_lr_scale.to_string(),
            format!("checkpoint trained with encoder_lr_scale={}", saved.encoder_lr_scale),
        );
    }
    if is_explicit("dynamics_lr_scale") && args.dynamics_lr_scale != saved.dynamics_lr_scale {
        return reject(
            "--dynamics-lr-scale",
            args.dynamics_lr_scale.to_string(),
            format!("checkpoint trained with dynamics_lr_scale={}", saved.dynamics_lr_scale),
        );
    }
    if is_explicit("best_metric") && args.best_metric.to_omni_best_metric() != saved.best_metric {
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
    if is_explicit("sota_v2") {
        saved.objective = OmniObjectiveConfig::sota_v2();
    } else if is_explicit("sota") {
        saved.objective = OmniObjectiveConfig::sota();
    }
    if is_explicit("adaptive_task_balance") {
        saved.adaptive_task_balance = args.adaptive_task_balance;
    }
    apply_objective_overrides(args, &mut saved.objective);
    if let Some(ep) = args.epochs {
        saved.epochs = ep;
    }
    if is_explicit("batch") {
        saved.batch_size = args.batch;
    }
    if is_explicit("lr") {
        saved.lr0 = args.lr;
    }
    if is_explicit("no_ema") {
        saved.use_ema = !args.no_ema;
    }
    if is_explicit("amp") {
        saved.amp = args.amp;
    }
    if is_explicit("seed") {
        saved.seed = args.seed;
    }
    if is_explicit("no_val") && args.no_val {
        saved.val_every = 0;
    } else if is_explicit("val_every") {
        saved.val_every = args.val_every;
    }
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
