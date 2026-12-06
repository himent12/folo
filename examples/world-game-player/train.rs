//! End-to-end training pipeline for all 9 2D & 3D games:
//! 1. Deterministic mixed oracle+exploration trajectory synthesis.
//! 2. Optional SOTA `WorldVae` training (PixelShuffle + SSIM/Laplacian + AMP/EMA/KL warmup).
//! 3. `FlowWorldModel` (UNet) or `DiTWorldModel` training with ConvGRU memory + RewardDoneHead.
//! 4. `.folo` weights export + structured `summary.json`.

use std::path::PathBuf;
use std::time::Instant;

use folo_api::WorldEvent;
use folo_data::Split;
use folo_nn::Module;
use folo_world::{
    DiTWorldConfig, FlowObjectiveConfig, OdeSolver, Result, SampleConfig, VaeLossConfig, WorldActionConfig,
    WorldError, WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldTrainConfig, WorldTrainer,
    WorldVaeConfig, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer, WorldWeightsMeta, save_world_vae,
    save_world_weights, vae::VaeUpsample,
};
use serde::{Deserialize, Serialize};

use crate::args::{Backbone, ModelMode, TrainArgs};
use crate::dit_train::{DitTrainParams, train_dit_world_model};
use crate::games::{collect_dataset, find_game};
use crate::model_io::{DiTWeightsMeta, resolve_device, save_dit_weights};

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
    pub amp: bool,
    pub device: String,
    pub model_path: PathBuf,
    pub vae_path: Option<PathBuf>,
    pub vae_final_psnr: Option<f32>,
    pub vae_latent_scale: Option<f32>,
    pub model_parameters: usize,
    pub epochs_completed: u32,
    pub steps_completed: u64,
    pub final_flow_loss: f32,
    pub final_reward_loss: f32,
    pub final_done_loss: f32,
    pub final_total_loss: f32,
    pub duration_s: f64,
}

fn choose_vae_downsample(resolution: [u32; 2], backbone: Backbone) -> Result<usize> {
    let [w, h] = resolution;
    let min_dim = w.min(h) as usize;
    // Prefer 8x downsample at >= 128px (e.g. 128->16, 256->32) and 4x at 32-64px (32->8, 64->16).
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

fn choose_dit_patch_size(
    resolution: [u32; 2],
    mode: ModelMode,
    vae_ds: usize,
    explicit: Option<usize>,
) -> usize {
    if let Some(p) = explicit {
        return p;
    }
    match mode {
        ModelMode::Latent => {
            let min_l = (resolution[0].min(resolution[1]) as usize) / vae_ds.max(1);
            if min_l >= 2 && min_l.is_multiple_of(2) { 2 } else { 1 }
        }
        ModelMode::Pixel => {
            let min_px = resolution[0].min(resolution[1]) as usize;
            if min_px >= 64 && min_px.is_multiple_of(4) {
                4
            } else if min_px.is_multiple_of(2) {
                2
            } else {
                1
            }
        }
    }
}

/// Execute the full `train` pipeline and return the written [`TrainSummaryReport`].
pub fn run_train(args: &TrainArgs) -> Result<TrainSummaryReport> {
    let t0 = Instant::now();
    let spec = find_game(&args.game)?;
    let device = resolve_device(args.device)?;
    let resolution =
        [args.width.unwrap_or(spec.default_resolution[0]), args.height.unwrap_or(spec.default_resolution[1])];
    let episode_len = args.episode_len.unwrap_or(spec.default_episode_len);
    std::fs::create_dir_all(&args.out)?;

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
    let action_space = train_ds.action_space.clone();
    let action_cfg = WorldActionConfig::from_action_space(&action_space)?;

    let mut vae_model = None;
    let mut vae_path = None;
    let mut vae_final_psnr = None;
    let mut vae_latent_scale = None;
    let mut vae_ds = 1usize;

    if args.mode == ModelMode::Latent {
        vae_ds = choose_vae_downsample(resolution, args.backbone)?;
        let base_channels = match args.size {
            crate::args::ModelSize::Tiny => 16,
            _ => 32,
        };
        let vae_cfg = WorldVaeConfig::new(8, vae_ds)
            .with_base_channels(base_channels)
            .with_groups(8.min(base_channels))
            .with_upsample(VaeUpsample::PixelShuffle);
        let kl_warmup = if args.vae_epochs > 1 { (args.vae_epochs / 3).max(1) } else { 0 };
        let vae_train_cfg = WorldVaeTrainConfig {
            vae: vae_cfg,
            loss: VaeLossConfig::default(),
            image_size: resolution,
            epochs: args.vae_epochs.max(1),
            batch_size: args.batch_size,
            lr0: args.lr,
            lrf: 0.05,
            use_ema: true,
            amp: args.amp,
            kl_warmup_epochs: kl_warmup,
            seed: args.seed ^ 0x5641_4577,
            device,
            eval_every: if val_ds.is_some() { args.vae_epochs.max(1) } else { 0 },
            save_dir: Some(args.out.clone()),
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
            val_ds.clone().map(|d| d as std::sync::Arc<dyn folo_data::world::WorldDataset>),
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
        let vp = args.out.join("vae.folo");
        let vae_meta = WorldVaeMeta::from_model(&best_vae)?;
        save_world_vae(&vp, &best_vae, &vae_meta, None)?;
        println!(
            "   [vae] saved {} (psnr={:.2} dB, latent_scale={:.3})",
            vp.display(),
            vae_sum.final_train_psnr,
            vae_sum.latent_scale
        );
        vae_final_psnr = Some(vae_sum.final_train_psnr);
        vae_latent_scale = Some(vae_sum.latent_scale);
        vae_path = Some(vp);
        vae_model = Some(best_vae);
    }

    let model_path = args.out.join("model.folo");
    let flow_cfg = FlowObjectiveConfig {
        logit_normal_mean: -0.55,
        logit_normal_std: 0.9,
        context_noise_prob: 0.15,
        max_context_noise: 0.10,
        cfg_drop_prob: 0.10,
        reward_loss_weight: 0.25,
        done_loss_weight: 0.15,
        ..FlowObjectiveConfig::default()
    };
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);

    let (model_params, epochs_completed, steps_completed, final_flow, final_rew, final_done, final_tot) =
        match args.backbone {
            Backbone::Unet => {
                let mut model_cfg = WorldModelConfig::new(
                    args.size.to_world_scale(),
                    resolution,
                    args.context_len,
                    action_cfg,
                )
                .with_reward_done(true)
                .with_memory_channels(args.memory_channels);
                if let Some(ref v) = vae_model {
                    model_cfg = model_cfg.with_latent_channels(v.config().latent_channels);
                }
                let train_cfg = WorldTrainConfig {
                    model: model_cfg.clone(),
                    flow: flow_cfg,
                    sample: sample_cfg,
                    optimizer: WorldOptimizerChoice::AdamW,
                    epochs: args.epochs.max(1),
                    batch_size: args.batch_size,
                    lr0: args.lr,
                    lrf: 0.05,
                    weight_decay: 1e-4,
                    warmup_iters: 16,
                    bptt_steps: args.bptt.max(1),
                    self_forcing_prob: args.self_forcing,
                    use_ema: true,
                    amp: args.amp,
                    seed: args.seed,
                    device,
                    eval_every: 0,
                    loader_workers: 0,
                    save_dir: Some(args.out.clone()),
                    ..WorldTrainConfig::default()
                };
                let total_epochs = train_cfg.epochs;
                let mut trainer = if let Some(v) = vae_model {
                    WorldTrainer::new_latent(
                        train_cfg,
                        v,
                        train_ds.clone(),
                        val_ds.clone().map(|d| d as std::sync::Arc<dyn folo_data::world::WorldDataset>),
                    )?
                } else {
                    WorldTrainer::new(
                        train_cfg,
                        train_ds.clone(),
                        val_ds.clone().map(|d| d as std::sync::Arc<dyn folo_data::world::WorldDataset>),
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
                    "3. Training FlowWorldModel ({}, {} params, mem={}, bptt={}, sf={:.2}, amp={})...",
                    model_cfg.scale, n_params, args.memory_channels, args.bptt, args.self_forcing, args.amp
                );
                let summary = trainer.train()?;
                let best_model = trainer.into_best_model();
                let meta = WorldWeightsMeta::new(
                    best_model.config().clone(),
                    sample_cfg.solver,
                    sample_cfg.num_steps,
                    Some(action_space.clone()),
                )?;
                save_world_weights(&model_path, &best_model, &meta, None)?;
                (
                    n_params,
                    summary.epochs_completed,
                    summary.steps_completed,
                    summary.final_train_loss.flow,
                    summary.final_train_loss.reward,
                    summary.final_train_loss.done,
                    summary.final_train_loss.total,
                )
            }
            Backbone::Dit => {
                let patch_size = choose_dit_patch_size(resolution, args.mode, vae_ds, args.patch_size);
                let mut dit_cfg = DiTWorldConfig::from_scale(
                    args.size.to_dit_scale(),
                    resolution,
                    args.context_len,
                    action_cfg,
                )
                .with_patch_size(patch_size)
                .with_reward_done(true)
                .with_memory_channels(args.memory_channels);
                if let Some(ref v) = vae_model {
                    dit_cfg = dit_cfg.with_latent_channels(v.config().latent_channels);
                }
                let params = DitTrainParams {
                    config: dit_cfg.clone(),
                    flow: flow_cfg,
                    epochs: args.epochs.max(1),
                    batch_size: args.batch_size,
                    lr0: args.lr,
                    lrf: 0.05,
                    weight_decay: 1e-4,
                    grad_clip: 1.0,
                    bptt_steps: args.bptt.max(1),
                    self_forcing_prob: args.self_forcing,
                    amp: args.amp,
                    use_ema: true,
                    seed: args.seed,
                    device,
                };
                println!(
                    "3. Training DiTWorldModel ({}, patch={}, mem={}, bptt={}, sf={:.2}, amp={})...",
                    dit_cfg.scale, patch_size, args.memory_channels, args.bptt, args.self_forcing, args.amp
                );
                let res = train_dit_world_model(&params, train_ds.clone(), vae_model.as_ref())?;
                let n_params = res.model.num_parameters();
                let meta = DiTWeightsMeta::new(
                    res.model.dit_config().clone(),
                    sample_cfg.solver,
                    sample_cfg.num_steps,
                    Some(action_space.clone()),
                )?;
                save_dit_weights(&model_path, &res.model, &meta, None)?;
                (
                    n_params,
                    res.epochs_completed,
                    res.steps_completed,
                    res.final_flow_loss,
                    res.final_reward_loss,
                    res.final_done_loss,
                    res.final_total_loss,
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
        bptt_steps: args.bptt.max(1),
        self_forcing_prob: args.self_forcing,
        amp: args.amp,
        device: format!("{device:?}"),
        model_path: model_path.clone(),
        vae_path,
        vae_final_psnr,
        vae_latent_scale,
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
    println!(
        "   Saved model -> {} | summary -> {} ({:.2}s)",
        model_path.display(),
        summary_path.display(),
        report.duration_s
    );
    Ok(report)
}
