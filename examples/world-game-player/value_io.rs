//! DreamerV3 `WorldValueHead` training, persistence, loading, and MPC compatibility checks for
//! `world-game-player`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_core::Device;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_world::{
    BranchScorer, PlannerConfig, Result, SpatialCodec, ValueBootstrappedScorer, ValueHeadLrSchedule,
    ValueHeadTrainConfig, ValueHeadTrainReport, ValueHeadTrainer, WorldError, WorldModel, WorldVae,
    WorldValueHead, WorldValueHeadConfig,
};

use crate::args::{ModelMode, ModelSize, TrainArgs};
use crate::model_io::LoadedModelInfo;

/// Trained `WorldValueHead` plus summary metrics held in memory before publishing to disk.
pub struct TrainedValueHead {
    pub model: WorldValueHead,
    pub parameters: usize,
    pub report: ValueHeadTrainReport,
    pub gamma: f32,
    pub lambda: f32,
}

/// Persisted `WorldValueHead` artifact path and final training metrics.
#[derive(Debug, Clone)]
pub struct SavedValueHeadSummary {
    pub path: PathBuf,
    pub parameters: usize,
    pub final_loss: f32,
    pub final_mse: f32,
    pub final_mae: f32,
}

/// Validate `--value-weight` (`finite` and `>= 0.0`, matching [`ValueBootstrappedScorer`]).
pub fn validate_value_weight(weight: f32) -> Result<()> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(WorldError::Invalid(format!("--value-weight must be finite and >= 0.0, got {weight}")));
    }
    Ok(())
}

/// Validate `--value-epochs`, `--value-gamma`, `--value-lambda`, and `--value-lr` up front.
pub fn validate_value_train_flags(args: &TrainArgs) -> Result<()> {
    if args.value_epochs == 0 {
        return Err(WorldError::Invalid("--value-epochs must be >= 1".into()));
    }
    if !args.value_gamma.is_finite() || args.value_gamma <= 0.0 || args.value_gamma > 1.0 {
        return Err(WorldError::Invalid(format!(
            "--value-gamma must be finite and in (0.0, 1.0] (matching planner --discount), got {}",
            args.value_gamma
        )));
    }
    if !args.value_lambda.is_finite() || !(0.0..=1.0).contains(&args.value_lambda) {
        return Err(WorldError::Invalid(format!(
            "--value-lambda must be finite and in [0.0, 1.0], got {}",
            args.value_lambda
        )));
    }
    let lr_f32 = args.value_lr as f32;
    if !args.value_lr.is_finite() || args.value_lr <= 0.0 || !lr_f32.is_finite() || lr_f32 <= 0.0 {
        return Err(WorldError::Invalid(format!(
            "--value-lr must be finite and > 0.0 (representable in f32), got {}",
            args.value_lr
        )));
    }
    Ok(())
}

/// Build and validate [`ValueHeadTrainConfig`] matching the world model's spatial space and context.
pub fn build_value_head_train_config(
    args: &TrainArgs,
    resolution: [u32; 2],
    latent_channels: usize,
    device: Device,
) -> Result<ValueHeadTrainConfig> {
    validate_value_train_flags(args)?;
    let in_channels = latent_channels.checked_mul(args.context_len).ok_or_else(|| {
        WorldError::Invalid("value head in_channels overflow (latent_channels * context_len)".into())
    })?;
    let vh_cfg = match args.size {
        ModelSize::Tiny => WorldValueHeadConfig::new(in_channels)
            .with_channels(vec![16, 32])
            .with_hidden_dim(64)
            .with_groups(8),
        _ => WorldValueHeadConfig::new(in_channels),
    };
    let cfg = ValueHeadTrainConfig::new(vh_cfg, resolution)
        .with_device(device)
        .with_epochs(args.value_epochs)
        .with_batch_size(args.batch_size)
        .with_td_lambda(args.value_gamma, args.value_lambda)
        .with_lr(args.value_lr as f32, ValueHeadLrSchedule::Cosine)
        .with_amp(args.amp)
        .with_seed(args.seed ^ 0x5641_4C55)
        .with_context_len(args.context_len);
    cfg.validate()?;
    Ok(cfg)
}

/// Train a DreamerV3 [`WorldValueHead`] via [`ValueHeadTrainer`] on the collected training episodes
/// (pixel space or pre-encoded latent space via `vae`).
pub fn train_value_head(
    cfg: ValueHeadTrainConfig,
    train_ds: &dyn WorldDataset,
    vae: Option<&WorldVae>,
) -> Result<TrainedValueHead> {
    let t0 = Instant::now();
    let gamma = cfg.gamma;
    let lambda = cfg.lambda;
    let in_channels = cfg.model.in_channels;
    let epochs = cfg.epochs;
    let codec: Option<&dyn SpatialCodec> = vae.map(|v| v as &dyn SpatialCodec);
    let mut trainer = ValueHeadTrainer::new(cfg, train_ds, codec)?;
    let parameters = trainer.model().num_parameters();
    println!(
        "4. Training DreamerV3 WorldValueHead (TD(lambda), symlog two-hot, {parameters} params, in_ch={in_channels}, epochs={epochs}, gamma={gamma:.3}, lambda={lambda:.3})..."
    );
    let report = trainer.train()?;
    let model = trainer.into_model();
    let duration_s = t0.elapsed().as_secs_f64();
    println!(
        "   [value] trained (ce={:.4}, mse={:.4}, mae={:.4}, mean_v={:+.2}, mean_tgt={:+.2}, {:.2}s)",
        report.final_twohot_ce,
        report.final_mse,
        report.final_mae,
        report.mean_predicted_value,
        report.mean_target_value,
        duration_s
    );
    Ok(TrainedValueHead { model, parameters, report, gamma, lambda })
}

/// Save a trained [`WorldValueHead`] atomically to `<out_dir>/value_head.folo` with provenance metrics.
pub fn save_trained_value_head(
    trained: &TrainedValueHead,
    out_dir: &Path,
    game_name: &str,
    mode: ModelMode,
    vae_fingerprint: Option<&str>,
) -> Result<SavedValueHeadSummary> {
    let path = out_dir.join("value_head.folo");
    let metrics = serde_json::json!({
        "game": game_name,
        "mode": mode.as_str(),
        "vae_fingerprint": vae_fingerprint,
        "gamma": trained.gamma,
        "lambda": trained.lambda,
        "final_twohot_ce": trained.report.final_twohot_ce,
        "final_mse": trained.report.final_mse,
        "final_mae": trained.report.final_mae,
    });
    trained.model.save_folo_with_metrics(&path, Some(metrics))?;
    Ok(SavedValueHeadSummary {
        path,
        parameters: trained.parameters,
        final_loss: trained.report.final_twohot_ce,
        final_mse: trained.report.final_mse,
        final_mae: trained.report.final_mae,
    })
}

/// Load a [`WorldValueHead`] onto `device` from a single atomic snapshot and verify provenance
/// (`game`, `mode`, `gamma`, and latent `vae_fingerprint` against the actual loaded rollout VAE)
/// plus channel/device/discount compatibility with `model` and `planner_cfg`.
pub fn load_and_validate_value_head(
    path: &Path,
    device: Device,
    game_name: &str,
    model: &impl WorldModel,
    model_info: &LoadedModelInfo,
    planner_cfg: &PlannerConfig,
    value_weight: f32,
) -> Result<WorldValueHead> {
    validate_value_weight(value_weight)?;
    let bytes = std::fs::read(path)?;
    let file = FoloFile::from_bytes(bytes.clone())?;
    let cm = file.as_custom_metadata().ok_or_else(|| {
        WorldError::Invalid(format!(
            "value head `{}` is missing CustomMetadata provenance (retrain with `world-game-player train --value-head`)",
            path.display()
        ))
    })?;
    let metrics = cm.metrics.as_ref().ok_or_else(|| {
        WorldError::Invalid(format!(
            "value head `{}` is missing provenance metrics (`game`, `mode`, `gamma`, and latent `vae_fingerprint`)",
            path.display()
        ))
    })?;

    let trained_game =
        metrics.get("game").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()).ok_or_else(|| {
            WorldError::Invalid(format!(
                "value head `{}` is missing valid `game` provenance metadata",
                path.display()
            ))
        })?;
    if !trained_game.eq_ignore_ascii_case(game_name) {
        return Err(WorldError::Invalid(format!(
            "value head `{}` was trained on game `{trained_game}`, not `{game_name}`",
            path.display()
        )));
    }

    let trained_mode =
        metrics.get("mode").and_then(|v| v.as_str()).and_then(|s| ModelMode::parse(s).ok()).ok_or_else(
            || {
                WorldError::Invalid(format!(
                    "value head `{}` is missing valid `mode` provenance metadata (expected pixel or latent)",
                    path.display()
                ))
            },
        )?;
    if trained_mode != model_info.mode {
        return Err(WorldError::Invalid(format!(
            "value head `{}` was trained in `{}` mode, incompatible with `{}` world model",
            path.display(),
            trained_mode.as_str(),
            model_info.mode.as_str()
        )));
    }

    let saved_gamma_f64 = metrics.get("gamma").and_then(|v| v.as_f64()).ok_or_else(|| {
        WorldError::Invalid(format!(
            "value head `{}` is missing valid numeric `gamma` provenance metadata",
            path.display()
        ))
    })?;
    let saved_gamma = saved_gamma_f64 as f32;
    if !saved_gamma.is_finite() || saved_gamma <= 0.0 || saved_gamma > 1.0 {
        return Err(WorldError::Invalid(format!(
            "value head `{}` has invalid gamma={saved_gamma} (must be finite and in (0.0, 1.0])",
            path.display()
        )));
    }
    if (saved_gamma - planner_cfg.discount).abs() > 1e-6 {
        return Err(WorldError::Invalid(format!(
            "value head `{}` was trained with gamma={saved_gamma}, which does not match planner --discount {} (pass --discount {saved_gamma} or retrain with matching --value-gamma)",
            path.display(),
            planner_cfg.discount
        )));
    }

    let raw_fp = metrics.get("vae_fingerprint");
    match model_info.mode {
        ModelMode::Latent => {
            let model_fp = model_info.vae_fingerprint.as_deref().ok_or_else(|| {
                WorldError::Invalid("latent world model is missing loaded WorldVae fingerprint".into())
            })?;
            let vh_fp =
                raw_fp.and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()).ok_or_else(|| {
                    WorldError::Invalid(format!(
                        "latent value head `{}` is missing required `vae_fingerprint` provenance metadata",
                        path.display()
                    ))
                })?;
            if vh_fp != model_fp {
                return Err(WorldError::Invalid(format!(
                    "value head `{}` VAE fingerprint `{vh_fp}` does not match loaded rollout WorldVae fingerprint `{model_fp}`",
                    path.display()
                )));
            }
        }
        ModelMode::Pixel => {
            if let Some(val) = raw_fp
                && !val.is_null()
            {
                return Err(WorldError::Invalid(format!(
                    "pixel value head `{}` carries unexpected `vae_fingerprint` value `{val}` (must be absent or null)",
                    path.display()
                )));
            }
        }
    }

    let head = WorldValueHead::from_bytes(bytes, device)?;
    {
        let scorer = ValueBootstrappedScorer::from_planner_config(&head, planner_cfg)?
            .with_value_weight(value_weight)?;
        let mcfg = model.config();
        scorer.validate_for_rollout(mcfg.latent_channels, mcfg.context_len, model.device(), planner_cfg)?;
    }
    Ok(head)
}
