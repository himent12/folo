//! End-to-end training pipeline for all 9 2D & 3D games:
//! 1. Early validation of all resolution, VAE, backbone, and training hyperparameters.
//! 2. Deterministic mixed oracle+exploration trajectory synthesis.
//! 3. Optional SOTA `WorldVae` training (PixelShuffle + SSIM/Laplacian + AMP/EMA/KL warmup).
//! 4. `FlowWorldModel` (UNet) or `DiTWorldModel` training with ConvGRU memory + RewardDoneHead.
//! 5. Held-out validation evaluation (when `--val-episodes > 0`), paired `.folo` publishing, and
//!    `summary.json` export.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use folo_api::WorldEvent;
use folo_data::{Split, world::WorldDataset};
use folo_nn::Module;
use folo_world::{
    DiTWorldConfig, FlowObjectiveConfig, LatentDiTWorldModel, LatentFlowWorldModel, OdeSolver, Result,
    RolloutEngine, SampleConfig, VaeLossConfig, WorldActionConfig, WorldError, WorldEvalConfig,
    WorldEvaluator, WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldTrainConfig, WorldTrainer,
    WorldVae, WorldVaeConfig, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, WorldWeightsMeta,
    save_world_vae, save_world_weights, vae::VaeUpsample,
};
use serde::{Deserialize, Serialize};

use crate::args::{Backbone, ModelMode, TrainArgs};
use crate::dit_train::{DitTrainParams, train_dit_world_model};
use crate::games::{collect_dataset, find_game};
use crate::model_io::{DiTWeightsMeta, compute_vae_fingerprint, resolve_device, save_dit_weights};
use crate::value_io::{
    build_value_head_train_config, save_trained_value_head, train_value_head, validate_value_train_flags,
};

/// Structured JSON summary written to `<out>/summary.json` after `train`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummaryReport {
    pub game: String,
    pub category: String,
    pub mode: ModelMode,
    pub backbone: Backbone,
    pub size: String,
    pub resolution: [u32; 2],
    pub continuous_actions: bool,
    pub train_episodes: usize,
    pub val_episodes: usize,
    pub episode_len: usize,
    pub context_len: usize,
    pub memory_channels: usize,
    pub bptt_steps: usize,
    pub self_forcing_prob: f32,
    pub self_forcing_steps: usize,
    pub self_forcing_warmup_epochs: u32,
    pub shortcut_weight: f32,
    pub shortcut_dt: f32,
    pub shortcut_fraction: f32,
    pub context_noise_std: f32,
    pub context_noise_prob: f32,
    pub amp: bool,
    pub device: String,
    pub model_path: PathBuf,
    pub vae_path: Option<PathBuf>,
    pub vae_fingerprint: Option<String>,
    pub vae_final_psnr: Option<f32>,
    pub vae_latent_scale: Option<f32>,
    pub value_head_path: Option<PathBuf>,
    pub value_head_parameters: Option<usize>,
    pub value_final_loss: Option<f32>,
    pub value_final_mse: Option<f32>,
    pub value_final_mae: Option<f32>,
    pub val_psnr_1step: Option<f32>,
    pub model_parameters: usize,
    pub epochs_completed: u32,
    pub steps_completed: u64,
    pub final_flow_loss: f32,
    pub final_reward_loss: f32,
    pub final_done_loss: f32,
    pub final_total_loss: f32,
    pub duration_s: f64,
}

pub(crate) fn choose_vae_downsample(resolution: [u32; 2], backbone: Backbone) -> Result<usize> {
    let [w, h] = resolution;
    let min_dim = w.min(h) as usize;
    let ds = if min_dim >= 128 && (w as usize).is_multiple_of(64) && (h as usize).is_multiple_of(64) {
        8
    } else {
        4
    };
    if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
        return Err(WorldError::Invalid(format!(
            "latent mode requires resolution {w}x{h} divisible by VAE downsample {ds}"
        )));
    }
    let (lw, lh) = ((w as usize) / ds, (h as usize) / ds);
    if backbone == Backbone::Unet && (lw < 8 || lh < 8 || !lw.is_multiple_of(8) || !lh.is_multiple_of(8)) {
        return Err(WorldError::Invalid(format!(
            "latent UNet requires latent grid {lw}x{lh} (from {w}x{h} / {ds}) >= 8 and divisible by 8 (use width/height >= 32 and divisible by 32)"
        )));
    }
    Ok(ds)
}

/// Choose a valid DiT spatial patch size dividing **both** operating width and height.
pub(crate) fn choose_dit_patch_size(
    resolution: [u32; 2],
    mode: ModelMode,
    vae_ds: usize,
    explicit: Option<usize>,
) -> usize {
    if let Some(p) = explicit {
        return p;
    }
    let (w, h) = match mode {
        ModelMode::Latent => {
            ((resolution[0] as usize) / vae_ds.max(1), (resolution[1] as usize) / vae_ds.max(1))
        }
        ModelMode::Pixel => (resolution[0] as usize, resolution[1] as usize),
    };
    match mode {
        ModelMode::Latent => {
            if w >= 2 && h >= 2 && w.is_multiple_of(2) && h.is_multiple_of(2) {
                2
            } else {
                1
            }
        }
        ModelMode::Pixel => {
            if w >= 64 && h >= 64 && w.is_multiple_of(4) && h.is_multiple_of(4) {
                4
            } else if w >= 2 && h >= 2 && w.is_multiple_of(2) && h.is_multiple_of(2) {
                2
            } else {
                1
            }
        }
    }
}

fn validate_dit_operating_grid(dit_cfg: &DiTWorldConfig, vae_ds: usize) -> Result<()> {
    dit_cfg.validate()?;
    if dit_cfg.base.latent_space {
        let [w, h] = dit_cfg.base.image_size;
        let (lw, lh) = ((w as usize) / vae_ds, (h as usize) / vae_ds);
        let p = dit_cfg.patch_size;
        if lw < p || lh < p || !lw.is_multiple_of(p) || !lh.is_multiple_of(p) {
            return Err(WorldError::Invalid(format!(
                "latent DiT grid {lw}x{lh} (from {w}x{h} / {vae_ds}) must be >= patch_size ({p}) and divisible by {p}"
            )));
        }
    }
    Ok(())
}

fn evaluate_val_psnr<W: WorldModel>(
    model: W,
    val_ds: &dyn WorldDataset,
    sample_cfg: SampleConfig,
    max_episodes: usize,
    seed: u64,
) -> Result<Option<f32>> {
    let min_frames = model.config().context_len + 1;
    let has_eligible = (0..val_ds.len()).any(|i| val_ds.episode_len(i) >= min_frames);
    if !has_eligible {
        return Ok(None);
    }
    let mut engine = RolloutEngine::new(model, sample_cfg, seed ^ 0xE7A1)?;
    let res = WorldEvaluator::evaluate_dataset(
        &mut engine,
        val_ds,
        &WorldEvalConfig {
            sample: sample_cfg,
            horizon: 1,
            max_episodes: max_episodes.clamp(1, 4),
            counterfactual_pairs: 1,
            counterfactual_horizon: 1,
            entity_color_tol: 36,
            seed: seed ^ 0xE7A2,
            ..WorldEvalConfig::default()
        },
    )?;
    Ok(res.report.psnr_1step)
}

/// Execute the full `train` pipeline and return the written [`TrainSummaryReport`].
pub fn run_train(args: &TrainArgs) -> Result<TrainSummaryReport> {
    let t0 = Instant::now();
    let spec = find_game(&args.game)?;
    let device = resolve_device(args.device)?;
    let resolution =
        [args.width.unwrap_or(spec.default_resolution[0]), args.height.unwrap_or(spec.default_resolution[1])];
    let episode_len = args.episode_len.unwrap_or(spec.default_episode_len);

    // Pre-validate every configuration invariant BEFORE collecting data or training a VAE so
    // an invalid flag never wastes compute or overwrites artifacts in `--out`.
    if args.episodes == 0 || episode_len == 0 || args.epochs == 0 || args.batch_size == 0 || args.bptt == 0 {
        return Err(WorldError::Invalid(
            "train requires episodes, episode_len, epochs, batch_size, and bptt all >= 1".into(),
        ));
    }
    if args.bptt > episode_len {
        return Err(WorldError::Invalid(format!(
            "train requires --bptt ({}) <= --episode-len ({episode_len})",
            args.bptt
        )));
    }
    if args.mode == ModelMode::Latent && args.vae_epochs == 0 {
        return Err(WorldError::Invalid("latent mode requires --vae-epochs >= 1".into()));
    }
    let probe_env = spec.make_env(Some(resolution), episode_len, args.continuous)?;
    let action_space = probe_env.action_space();
    let action_cfg = WorldActionConfig::from_action_space(&action_space)?;

    let vae_ds =
        if args.mode == ModelMode::Latent { choose_vae_downsample(resolution, args.backbone)? } else { 1 };
    let vae_cfg_opt = if args.mode == ModelMode::Latent {
        let base_channels = match args.size {
            crate::args::ModelSize::Tiny => 16,
            _ => 32,
        };
        let vcfg = WorldVaeConfig::new(8, vae_ds)
            .with_base_channels(base_channels)
            .with_groups(8.min(base_channels))
            .with_upsample(VaeUpsample::PixelShuffle);
        vcfg.validate()?;
        Some(vcfg)
    } else {
        None
    };

    let flow_cfg = FlowObjectiveConfig {
        logit_normal_mean: -0.55,
        logit_normal_std: 0.9,
        context_noise_prob: args.context_noise_prob,
        max_context_noise: 0.10,
        cfg_drop_prob: 0.10,
        reward_loss_weight: 0.25,
        done_loss_weight: 0.15,
        ..FlowObjectiveConfig::default()
    }
    .with_shortcut_consistency(args.shortcut_weight, args.shortcut_dt, args.shortcut_fraction);
    flow_cfg.validate()?;
    validate_value_train_flags(args)?;
    let value_latent_channels = vae_cfg_opt.as_ref().map_or(3, |vc| vc.latent_channels);
    let prebuilt_value_cfg = if args.value_head {
        Some(build_value_head_train_config(args, resolution, value_latent_channels, device)?)
    } else {
        None
    };
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);

    let prebuilt_unet_cfg = if args.backbone == Backbone::Unet {
        let mut mc = WorldModelConfig::new(
            args.size.to_world_scale(),
            resolution,
            args.context_len,
            action_cfg.clone(),
        )
        .with_reward_done(true)
        .with_memory_channels(args.memory_channels);
        if let Some(ref vc) = vae_cfg_opt {
            mc = mc.with_latent_channels(vc.latent_channels);
        }
        let tc = WorldTrainConfig {
            model: mc.clone(),
            flow: flow_cfg.clone(),
            sample: sample_cfg,
            optimizer: WorldOptimizerChoice::AdamW,
            epochs: args.epochs,
            batch_size: args.batch_size,
            lr0: args.lr,
            lrf: 0.05,
            weight_decay: 1e-4,
            warmup_iters: 16,
            bptt_steps: args.bptt,
            self_forcing_prob: args.self_forcing,
            self_forcing_steps: args.self_forcing_steps,
            self_forcing_ramp_epochs: args.self_forcing_warmup_epochs,
            context_noise_std: args.context_noise,
            use_ema: true,
            amp: args.amp,
            seed: args.seed,
            device,
            eval_every: 0,
            loader_workers: 0,
            save_dir: None,
            ..WorldTrainConfig::default()
        };
        tc.validate()?;
        Some(tc)
    } else {
        None
    };

    let prebuilt_dit_params = if args.backbone == Backbone::Dit {
        let patch_size = choose_dit_patch_size(resolution, args.mode, vae_ds, args.patch_size);
        let mut dc = DiTWorldConfig::from_scale(
            args.size.to_dit_scale(),
            resolution,
            args.context_len,
            action_cfg.clone(),
        )
        .with_patch_size(patch_size)
        .with_reward_done(true)
        .with_memory_channels(args.memory_channels);
        if let Some(ref vc) = vae_cfg_opt {
            dc = dc.with_latent_channels(vc.latent_channels);
        }
        validate_dit_operating_grid(&dc, vae_ds)?;
        let dp = DitTrainParams {
            config: dc,
            flow: flow_cfg.clone(),
            epochs: args.epochs,
            batch_size: args.batch_size,
            lr0: args.lr,
            lrf: 0.05,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            bptt_steps: args.bptt,
            self_forcing_prob: args.self_forcing,
            self_forcing_steps: args.self_forcing_steps,
            self_forcing_ramp_epochs: args.self_forcing_warmup_epochs,
            context_noise_std: args.context_noise,
            amp: args.amp,
            use_ema: true,
            seed: args.seed,
            device,
        };
        dp.validate()?;
        Some(dp)
    } else {
        None
    };

    println!(
        "=== FOLO World Game Player: TRAIN ===\n  game={} ({}) | mode={} | backbone={} | size={} | res={}x{} | device={:?}",
        spec.name,
        spec.category.label(),
        args.mode.as_str(),
        args.backbone.as_str(),
        args.size.as_str(),
        resolution[0],
        resolution[1],
        device
    );
    println!(
        "1. Collecting mixed oracle+exploration dataset ({} train, {} val, max {} steps/ep)...",
        args.episodes, args.val_episodes, episode_len
    );
    let train_ds = collect_dataset(
        spec,
        Split::Train,
        resolution,
        args.continuous,
        args.episodes,
        episode_len,
        args.seed,
    )?;
    if !train_ds.episodes.iter().any(|ep| ep.frames.len() > args.bptt) {
        return Err(WorldError::Invalid(format!(
            "no collected training episode exceeded --bptt {} steps (increase --episode-len or reduce --bptt)",
            args.bptt
        )));
    }
    let val_ds = if args.val_episodes > 0 {
        Some(collect_dataset(
            spec,
            Split::Val,
            resolution,
            args.continuous,
            args.val_episodes,
            episode_len,
            args.seed.wrapping_add(10_000),
        )?)
    } else {
        None
    };

    // Train optional WorldVae in memory (deferring `vae.folo` write until world-model training also
    // succeeds so a failed retrain can never desynchronize an existing `model.folo` + `vae.folo`).
    let mut trained_vae: Option<WorldVae> = None;
    let mut vae_final_psnr = None;
    let mut vae_latent_scale = None;
    let mut vae_fingerprint = None;

    if let Some(vae_cfg) = vae_cfg_opt {
        let kl_warmup = if args.vae_epochs > 1 { (args.vae_epochs / 3).max(1) } else { 0 };
        let vae_train_cfg = WorldVaeTrainConfig {
            vae: vae_cfg,
            loss: VaeLossConfig::default(),
            image_size: resolution,
            epochs: args.vae_epochs,
            batch_size: args.batch_size,
            lr0: args.lr,
            lrf: 0.05,
            use_ema: true,
            amp: args.amp,
            kl_warmup_epochs: kl_warmup,
            seed: args.seed ^ 0x5641_4577,
            device,
            eval_every: if val_ds.is_some() { args.vae_epochs } else { 0 },
            save_dir: None,
            ..WorldVaeTrainConfig::default()
        };
        println!(
            "2. Training SOTA WorldVae (PixelShuffle, SSIM+Laplacian, KL warmup={}, amp={}, epochs={})...",
            kl_warmup, args.amp, vae_train_cfg.epochs
        );
        let total_vae_epochs = vae_train_cfg.epochs;
        let mut vae_trainer = WorldVaeTrainer::new(
            vae_train_cfg,
            train_ds.clone(),
            val_ds.clone().map(|d| d as Arc<dyn WorldDataset>),
        )?
        .with_event_callback(move |ev| {
            if ev.epoch == 1 || ev.epoch % 5 == 0 || ev.epoch == total_vae_epochs {
                println!(
                    "   [vae] epoch {:3}/{}: loss={:?} psnr={:?} dB val_psnr={:?} ({:.2}s)",
                    ev.epoch, ev.epochs, ev.train_loss, ev.train_psnr, ev.val_psnr, ev.duration_s
                );
            }
        });
        let vae_sum = vae_trainer.train()?;
        let best_vae = vae_trainer.into_best_model();
        let actual_scale = best_vae.config().latent_scale;
        let fp = compute_vae_fingerprint(&best_vae)?;
        println!(
            "   [vae] trained (psnr={:.2} dB, latent_scale={:.3}, fp={fp})",
            vae_sum.final_train_psnr, actual_scale
        );
        vae_final_psnr = Some(vae_sum.final_train_psnr);
        vae_latent_scale = Some(actual_scale);
        vae_fingerprint = Some(fp);
        trained_vae = Some(best_vae);
    }

    let vae_filename = vae_fingerprint.as_ref().map(|fp| format!("vae-{fp}.folo"));
    let model_metrics = serde_json::json!({
        "game": spec.name,
        "vae_fingerprint": vae_fingerprint,
        "vae_file": vae_filename,
    });
    let model_path = args.out.join("model.folo");
    let vae_versioned_path = vae_filename.as_ref().map(|name| args.out.join(name));
    let vae_alias_path = trained_vae.as_ref().map(|_| args.out.join("vae.folo"));

    let (
        model_params,
        epochs_completed,
        steps_completed,
        final_flow,
        final_rew,
        final_done,
        final_tot,
        val_psnr_1step,
        saved_value,
    ) = match args.backbone {
        Backbone::Unet => {
            let train_cfg = prebuilt_unet_cfg.expect("validated UNet config");
            let total_epochs = train_cfg.epochs;
            let trainer_vae = trained_vae.as_ref().map(WorldVae::clone_weights).transpose()?;
            let mut trainer = if let Some(v) = trainer_vae {
                WorldTrainer::new_latent(
                    train_cfg.clone(),
                    v,
                    train_ds.clone(),
                    val_ds.clone().map(|d| d as Arc<dyn WorldDataset>),
                )?
            } else {
                WorldTrainer::new(
                    train_cfg.clone(),
                    train_ds.clone(),
                    val_ds.clone().map(|d| d as Arc<dyn WorldDataset>),
                )?
            }
            .with_event_callback(move |ev| {
                if let WorldEvent::Epoch(ep) = ev
                    && (ep.epoch == 1 || ep.epoch % 5 == 0 || ep.epoch == total_epochs)
                {
                    println!(
                        "   [unet] epoch {:3}/{}: flow={:.4} reward={:.4} done={:.4} ({:.2}s)",
                        ep.epoch,
                        total_epochs,
                        ep.train_loss.flow,
                        ep.train_loss.reward,
                        ep.train_loss.done,
                        ep.duration_s
                    );
                }
            });
            let n_params = trainer.model().num_parameters();
            println!(
                "3. Training FlowWorldModel ({}, {} params, mem={}, bptt={}, sf={:.2}x{}[ramp={}], sc={:.2}, df_noise={:.2}, amp={})...",
                train_cfg.model.scale,
                n_params,
                args.memory_channels,
                args.bptt,
                args.self_forcing,
                args.self_forcing_steps,
                args.self_forcing_warmup_epochs,
                args.shortcut_weight,
                args.context_noise,
                args.amp
            );
            let summary = trainer.train()?;
            let best_model = trainer.into_best_model();
            let trained_value = match prebuilt_value_cfg {
                Some(vcfg) => Some(train_value_head(vcfg, train_ds.as_ref(), trained_vae.as_ref())?),
                None => None,
            };

            std::fs::create_dir_all(&args.out)?;
            if let (Some(v), Some(vp)) = (&trained_vae, &vae_versioned_path) {
                save_world_vae(vp, v, &WorldVaeMeta::from_model(v)?, None)?;
            }
            let meta = WorldWeightsMeta::new(
                best_model.config().clone(),
                sample_cfg.solver,
                sample_cfg.num_steps,
                Some(action_space.clone()),
            )?;
            save_world_weights(&model_path, &best_model, &meta, Some(model_metrics))?;
            if let (Some(v), Some(vp)) = (&trained_vae, &vae_alias_path) {
                save_world_vae(vp, v, &WorldVaeMeta::from_model(v)?, None)?;
            }
            let saved_value = match trained_value.as_ref() {
                Some(tv) => Some(save_trained_value_head(
                    tv,
                    &args.out,
                    spec.name,
                    args.mode,
                    vae_fingerprint.as_deref(),
                )?),
                None => None,
            };

            let val_psnr = if let Some(ref vds) = val_ds {
                if let Some(ref v) = trained_vae {
                    let lv = LatentFlowWorldModel::new(best_model, v.clone_weights()?)?;
                    evaluate_val_psnr(lv, vds.as_ref(), sample_cfg, args.val_episodes, args.seed)?
                } else {
                    evaluate_val_psnr(best_model, vds.as_ref(), sample_cfg, args.val_episodes, args.seed)?
                }
            } else {
                None
            };

            (
                n_params,
                summary.epochs_completed,
                summary.steps_completed,
                summary.final_train_loss.flow,
                summary.final_train_loss.reward,
                summary.final_train_loss.done,
                summary.final_train_loss.total,
                val_psnr,
                saved_value,
            )
        }
        Backbone::Dit => {
            let params = prebuilt_dit_params.expect("validated DiT params");
            println!(
                "3. Training DiTWorldModel ({}, patch={}, mem={}, bptt={}, sf={:.2}x{}[ramp={}], sc={:.2}, df_noise={:.2}, amp={})...",
                params.config.scale,
                params.config.patch_size,
                args.memory_channels,
                args.bptt,
                args.self_forcing,
                args.self_forcing_steps,
                args.self_forcing_warmup_epochs,
                args.shortcut_weight,
                args.context_noise,
                args.amp
            );
            let res = train_dit_world_model(&params, train_ds.clone(), trained_vae.as_ref())?;
            let n_params = res.model.num_parameters();
            let trained_value = match prebuilt_value_cfg {
                Some(vcfg) => Some(train_value_head(vcfg, train_ds.as_ref(), trained_vae.as_ref())?),
                None => None,
            };

            std::fs::create_dir_all(&args.out)?;
            if let (Some(v), Some(vp)) = (&trained_vae, &vae_versioned_path) {
                save_world_vae(vp, v, &WorldVaeMeta::from_model(v)?, None)?;
            }
            let meta = DiTWeightsMeta::new(
                res.model.dit_config().clone(),
                sample_cfg.solver,
                sample_cfg.num_steps,
                Some(action_space.clone()),
            )?;
            save_dit_weights(&model_path, &res.model, &meta, Some(model_metrics))?;
            if let (Some(v), Some(vp)) = (&trained_vae, &vae_alias_path) {
                save_world_vae(vp, v, &WorldVaeMeta::from_model(v)?, None)?;
            }
            let saved_value = match trained_value.as_ref() {
                Some(tv) => Some(save_trained_value_head(
                    tv,
                    &args.out,
                    spec.name,
                    args.mode,
                    vae_fingerprint.as_deref(),
                )?),
                None => None,
            };

            let val_psnr = if let Some(ref vds) = val_ds {
                if let Some(ref v) = trained_vae {
                    let ld = LatentDiTWorldModel::new(res.model, v.clone_weights()?)?;
                    evaluate_val_psnr(ld, vds.as_ref(), sample_cfg, args.val_episodes, args.seed)?
                } else {
                    evaluate_val_psnr(res.model, vds.as_ref(), sample_cfg, args.val_episodes, args.seed)?
                }
            } else {
                None
            };

            (
                n_params,
                res.epochs_completed,
                res.steps_completed,
                res.final_flow_loss,
                res.final_reward_loss,
                res.final_done_loss,
                res.final_total_loss,
                val_psnr,
                saved_value,
            )
        }
    };

    let report = TrainSummaryReport {
        game: spec.name.into(),
        category: spec.category.label().into(),
        mode: args.mode,
        backbone: args.backbone,
        size: args.size.as_str().into(),
        resolution,
        continuous_actions: action_space.is_continuous(),
        train_episodes: args.episodes,
        val_episodes: args.val_episodes,
        episode_len,
        context_len: args.context_len,
        memory_channels: args.memory_channels,
        bptt_steps: args.bptt,
        self_forcing_prob: args.self_forcing,
        self_forcing_steps: args.self_forcing_steps,
        self_forcing_warmup_epochs: args.self_forcing_warmup_epochs,
        shortcut_weight: args.shortcut_weight,
        shortcut_dt: args.shortcut_dt,
        shortcut_fraction: args.shortcut_fraction,
        context_noise_std: args.context_noise,
        context_noise_prob: args.context_noise_prob,
        amp: args.amp,
        device: format!("{device:?}"),
        model_path: model_path.clone(),
        vae_path: vae_versioned_path,
        vae_fingerprint,
        vae_final_psnr,
        vae_latent_scale,
        value_head_path: saved_value.as_ref().map(|v| v.path.clone()),
        value_head_parameters: saved_value.as_ref().map(|v| v.parameters),
        value_final_loss: saved_value.as_ref().map(|v| v.final_loss),
        value_final_mse: saved_value.as_ref().map(|v| v.final_mse),
        value_final_mae: saved_value.as_ref().map(|v| v.final_mae),
        val_psnr_1step,
        model_parameters: model_params,
        epochs_completed,
        steps_completed,
        final_flow_loss: final_flow,
        final_reward_loss: final_rew,
        final_done_loss: final_done,
        final_total_loss: final_tot,
        duration_s: t0.elapsed().as_secs_f64(),
    };

    let summary_path = args.out.join("summary.json");
    let summary_json =
        serde_json::to_string_pretty(&report).map_err(|e| WorldError::Invalid(e.to_string()))?;
    std::fs::write(&summary_path, summary_json)?;
    let vh_note = match &report.value_head_path {
        Some(p) => format!(" | value_head -> {}", p.display()),
        None => String::new(),
    };
    println!(
        "   Saved model -> {}{} | val_psnr_1step={:?} | summary -> {} ({:.2}s)",
        model_path.display(),
        vh_note,
        val_psnr_1step,
        summary_path.display(),
        report.duration_s
    );
    Ok(report)
}
