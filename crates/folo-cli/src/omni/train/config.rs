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

use crate::bench::{not_found_err, usage_err};
use crate::cli::{OmniTrainArgs, bounds};
use crate::output::CliError;
use crate::world::{invalid_config, parse_size};

use super::super::omni_weights_error;

pub(super) const DEFAULT_EPOCHS: u32 = 50;
pub(super) const DEFAULT_AUX_VISION_EVERY: usize = 4;

pub(super) fn validate_train_args(args: &OmniTrainArgs) -> Result<(), CliError> {
    if args.dataset.as_os_str().is_empty() {
        return Err(usage_err("--dataset path must not be empty"));
    }
    if let Some(ref out_dir) = args.output
        && out_dir.as_os_str().is_empty()
    {
        return Err(usage_err("--output path must not be empty"));
    }
    if let Some(ref aux) = args.aux_vision
        && aux.as_os_str().is_empty()
    {
        return Err(usage_err("--aux-vision path must not be empty"));
    }
    if let Some(ref vae) = args.vae
        && vae.as_os_str().is_empty()
    {
        return Err(usage_err("--vae path must not be empty"));
    }
    if let Some(ep) = args.epochs
        && !bounds::TRAIN_EPOCHS.contains_u64(u64::from(ep))
    {
        return Err(invalid_config(format!("--epochs must be in 1..=10000, got {ep}")));
    }
    if let Some(st) = args.steps
        && !bounds::POSITIVE_INT.contains_u64(st)
    {
        return Err(invalid_config("--steps must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.batch as u64) {
        return Err(invalid_config("--batch must be at least 1"));
    }
    if !bounds::TRAIN_LR0.contains_f64(args.lr) {
        return Err(invalid_config(format!("--lr must be finite in (0, 10), got {}", args.lr)));
    }
    if !bounds::OMNI_CONTEXT_LEN.contains_u64(args.context as u64) {
        return Err(invalid_config(format!("--context must be in 1..=64, got {}", args.context)));
    }
    if !bounds::WORLD_MEMORY_CHANNELS.contains_u64(args.memory_channels as u64) {
        return Err(invalid_config(format!(
            "--memory-channels must be 0 or in 4..=512, got {}",
            args.memory_channels
        )));
    }
    if !bounds::OMNI_RARE_CLASS_OVERSAMPLE.contains_u64(args.rare_class_oversample as u64) {
        return Err(invalid_config(format!(
            "--rare-class-oversample must be in 1..=16, got {}",
            args.rare_class_oversample
        )));
    }
    if let Some(w) = args.motion_flow_weight
        && !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(w))
    {
        return Err(invalid_config(format!("--motion-flow-weight must be finite and >= 0, got {w}")));
    }
    if let Some(w) = args.laplacian_flow_weight
        && !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(w))
    {
        return Err(invalid_config(format!("--laplacian-flow-weight must be finite and >= 0, got {w}")));
    }
    if let Some(w) = args.flow_straightness_weight
        && !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(w))
    {
        return Err(invalid_config(format!("--flow-straightness-weight must be finite and >= 0, got {w}")));
    }
    if let Some(s) = args.prior_grad_scale
        && !bounds::UNIT_INTERVAL.contains_f64(f64::from(s))
    {
        return Err(invalid_config(format!("--prior-grad-scale must be finite in 0..=1, got {s}")));
    }
    if let Some(p) = args.small_entity_knockout_prob
        && !bounds::UNIT_INTERVAL.contains_f64(f64::from(p))
    {
        return Err(invalid_config(format!("--small-entity-knockout-prob must be finite in 0..=1, got {p}")));
    }
    if let Some(w) = args.jepa_cosine_weight
        && !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(w))
    {
        return Err(invalid_config(format!("--jepa-cosine-weight must be finite and >= 0, got {w}")));
    }
    if let Some(p) = args.context_corrupt_prob
        && !bounds::UNIT_INTERVAL.contains_f64(f64::from(p))
    {
        return Err(invalid_config(format!("--context-corrupt-prob must be finite in 0..=1, got {p}")));
    }
    if !bounds::POSITIVE_FLOAT.contains_f64(args.encoder_lr_scale) {
        return Err(invalid_config(format!(
            "--encoder-lr-scale must be finite and > 0, got {}",
            args.encoder_lr_scale
        )));
    }
    if !bounds::POSITIVE_FLOAT.contains_f64(args.dynamics_lr_scale) {
        return Err(invalid_config(format!(
            "--dynamics-lr-scale must be finite and > 0, got {}",
            args.dynamics_lr_scale
        )));
    }
    if let Some(n) = args.aux_vision_every
        && !bounds::POSITIVE_INT.contains_u64(n as u64)
    {
        return Err(invalid_config("--aux-vision-every must be at least 1"));
    }
    if let Some(w) = args.aux_vision_weight
        && !bounds::POSITIVE_FLOAT.contains_f64(f64::from(w))
    {
        return Err(invalid_config(format!("--aux-vision-weight must be finite and > 0, got {w}")));
    }
    if let Some(ref sz) = args.size {
        let _ = parse_size(sz, 32, 1024, 32)?;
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
    if let Some(w) = args.motion_flow_weight {
        objective.motion_flow_weight = w;
    }
    if let Some(w) = args.laplacian_flow_weight {
        objective.laplacian_flow_weight = w;
    }
    if let Some(w) = args.flow_straightness_weight {
        objective.flow_straightness_weight = w;
    }
    if let Some(s) = args.prior_grad_scale {
        objective.prior_grad_scale = s;
    }
    if let Some(p) = args.small_entity_knockout_prob {
        objective.small_entity_knockout_prob = p;
    }
    if let Some(w) = args.jepa_cosine_weight {
        objective.jepa_cosine_weight = w;
    }
    if args.jepa_use_ema_target {
        objective.jepa_use_ema_target = true;
    } else if args.no_jepa_use_ema_target {
        objective.jepa_use_ema_target = false;
    }
    if let Some(p) = args.context_corrupt_prob {
        objective.context_corrupt_prob = p;
    }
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
    if is_explicit("scale") && args.scale.to_omni_scale() != saved_model.scale {
        return Err(invalid_config(format!(
            "cannot change `--scale` ({}) when resuming a `{}` checkpoint",
            args.scale.to_omni_scale().as_str(),
            saved_model.scale.as_str(),
        )));
    }
    if is_explicit("size")
        && let Some(ref sz) = args.size
    {
        let parsed = parse_size(sz, 32, 1024, 32)?;
        if [parsed[0] as usize, parsed[1] as usize] != saved_model.image_size {
            return Err(invalid_config(format!(
                "cannot change `--size` ({}x{}) when resuming a {}x{} checkpoint",
                parsed[0], parsed[1], saved_model.image_size[0], saved_model.image_size[1]
            )));
        }
    }
    if is_explicit("context") && args.context != saved_model.context_len {
        return Err(invalid_config(format!(
            "cannot change `--context` ({}) when resuming a checkpoint with context_len={}",
            args.context, saved_model.context_len
        )));
    }
    if is_explicit("memory_channels") && args.memory_channels != saved_model.memory_channels {
        return Err(invalid_config(format!(
            "cannot change `--memory-channels` ({}) when resuming a checkpoint with memory_channels={}",
            args.memory_channels, saved_model.memory_channels
        )));
    }
    if is_explicit("rare_class_oversample") && args.rare_class_oversample != saved.rare_class_oversample {
        return Err(invalid_config(format!(
            "cannot change `--rare-class-oversample` ({}) when resuming a checkpoint trained with rare_class_oversample={}",
            args.rare_class_oversample, saved.rare_class_oversample
        )));
    }
    if is_explicit("freeze_encoder_epochs") && args.freeze_encoder_epochs != saved.freeze_encoder_epochs {
        return Err(invalid_config(format!(
            "cannot change `--freeze-encoder-epochs` ({}) when resuming a checkpoint trained with freeze_encoder_epochs={}",
            args.freeze_encoder_epochs, saved.freeze_encoder_epochs
        )));
    }
    if is_explicit("encoder_lr_scale") && args.encoder_lr_scale != saved.encoder_lr_scale {
        return Err(invalid_config(format!(
            "cannot change `--encoder-lr-scale` ({}) when resuming a checkpoint trained with encoder_lr_scale={}",
            args.encoder_lr_scale, saved.encoder_lr_scale
        )));
    }
    if is_explicit("dynamics_lr_scale") && args.dynamics_lr_scale != saved.dynamics_lr_scale {
        return Err(invalid_config(format!(
            "cannot change `--dynamics-lr-scale` ({}) when resuming a checkpoint trained with dynamics_lr_scale={}",
            args.dynamics_lr_scale, saved.dynamics_lr_scale
        )));
    }
    if is_explicit("best_metric") && args.best_metric.to_omni_best_metric() != saved.best_metric {
        return Err(invalid_config(format!(
            "cannot change `--best-metric` ({}) when resuming a checkpoint trained with best_metric={:?}",
            args.best_metric.as_str(),
            saved.best_metric
        )));
    }
    if let Some(n) = args.aux_vision_every
        && n != saved.aux_vision_every
    {
        return Err(invalid_config(format!(
            "cannot change `--aux-vision-every` ({n}) when resuming a checkpoint trained with aux_vision_every={}",
            saved.aux_vision_every
        )));
    }
    if let Some(w) = args.aux_vision_weight
        && w.to_bits() != saved.aux_vision_weight.to_bits()
    {
        return Err(invalid_config(format!(
            "cannot change `--aux-vision-weight` ({w}) when resuming a checkpoint trained with aux_vision_weight={}",
            saved.aux_vision_weight
        )));
    }
    if is_explicit("sota_v2") {
        saved.objective = OmniObjectiveConfig::sota_v2();
    } else if is_explicit("sota") {
        saved.objective = OmniObjectiveConfig::sota();
    }
    if is_explicit("adaptive_task_balance") {
        saved.adaptive_task_balance = args.adaptive_task_balance;
    }
    if let Some(w) = args.motion_flow_weight {
        saved.objective.motion_flow_weight = w;
    }
    if let Some(w) = args.laplacian_flow_weight {
        saved.objective.laplacian_flow_weight = w;
    }
    if let Some(w) = args.flow_straightness_weight {
        saved.objective.flow_straightness_weight = w;
    }
    if let Some(s) = args.prior_grad_scale {
        saved.objective.prior_grad_scale = s;
    }
    if let Some(p) = args.small_entity_knockout_prob {
        saved.objective.small_entity_knockout_prob = p;
    }
    if let Some(w) = args.jepa_cosine_weight {
        saved.objective.jepa_cosine_weight = w;
    }
    if args.jepa_use_ema_target {
        saved.objective.jepa_use_ema_target = true;
    } else if args.no_jepa_use_ema_target {
        saved.objective.jepa_use_ema_target = false;
    }
    if let Some(p) = args.context_corrupt_prob {
        saved.objective.context_corrupt_prob = p;
    }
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
