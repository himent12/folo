use std::fs;
use std::sync::Arc;
use std::time::Instant;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::Split;
use folo_data::world::{FlipActionMap, SequenceAugmentConfig, WorldDataset, open_world};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer,
    OmniWeightsMeta, save_omni_weights, transfer_from_world_or_vision,
};
use folo_world::{
    OdeSolver, SampleConfig, ValueHeadTrainConfig, ValueHeadTrainer, WorldActionConfig, WorldOptimizerChoice,
    WorldValueHeadConfig,
};

use crate::{
    CLASS_NAMES, CONTEXT_LEN, IMG_SIZE, NUM_CLASSES, action_space, has_flag, parse_arg, parse_arg_str,
    validate_known_flags, work_dir_from_args,
};

pub fn run_train(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(
        args,
        &[
            "--work-dir",
            "--device",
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
            "--warm-start",
            "--scale",
            "--vh-epochs",
        ],
        &["--amp"],
    )?;
    let root = work_dir_from_args(args)?;
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = match device_str.as_str() {
        "cpu" => Device::Cpu,
        "gpu" => {
            folo_gpu::init()?;
            Device::Gpu(0)
        }
        other => return Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    };

    let ds_root = root.join("dataset");
    let out_subdir = parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".to_string());
    let out_dir = root.join(&out_subdir);
    fs::create_dir_all(&out_dir)?;

    let epochs: u32 = parse_arg(args, "--epochs", 20)?;
    let batch_size: usize = parse_arg(args, "--batch", 24)?;
    let grad_accum_steps: usize = parse_arg(args, "--grad-accum", 1)?;
    let lr0: f64 = parse_arg(args, "--lr", 3.2e-4)?;
    let head_lr_scale: f64 = parse_arg(args, "--head-lr-scale", 3.5)?;
    let bptt_steps: usize = parse_arg(args, "--bptt", 1)?;
    let memory_channels: usize = parse_arg(args, "--memory-channels", 0)?;
    let sf_prob: f32 = parse_arg(args, "--sf", 0.40)?;
    let sf_steps: usize = parse_arg(args, "--sf-steps", 2)?;
    let rare_class_oversample: usize = parse_arg(args, "--rare-oversample", 1)?;
    let perceptual_loss_weight: f32 = parse_arg(args, "--perceptual", 0.08)?;
    let det_loss_weight: f32 = parse_arg(args, "--det-weight", 0.30)?;
    let future_det_weight: f32 = parse_arg(args, "--fdet-weight", 0.18)?;
    let future_feat_weight: f32 = parse_arg(args, "--ffeat-weight", 0.12)?;
    let obj_flow_weight: f32 = parse_arg(args, "--obj-flow", 3.5)?;
    let warm_start = parse_arg_str(args, "--warm-start")?;
    let amp = has_flag(args, "--amp");
    let scale_str = parse_arg_str(args, "--scale")?.unwrap_or_else(|| "s".to_string());
    let scale = match scale_str.as_str() {
        "m" => OmniScale::Medium,
        "s" => OmniScale::Small,
        "n" => OmniScale::Nano,
        "tiny" => OmniScale::TinyTest,
        other => {
            return Err(format!("invalid --scale `{other}` (expected `tiny`, `n`, `s`, or `m`)").into());
        }
    };
    let vh_epochs: usize = parse_arg(args, "--vh-epochs", 50)?;

    let loaded = open_world(&ds_root)?;
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Val).clone());
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())?;
    let classes: Vec<String> = CLASS_NAMES.iter().map(|s| (*s).to_string()).collect();

    let mut mcfg = OmniModelConfig::new(
        scale,
        [IMG_SIZE as usize, IMG_SIZE as usize],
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
    }
    let n_params = model.num_parameters();
    println!(
        "=== Stage 2A: Training FoloOmniModel ({:?}, {:.2}M params) @ {}x{}, L={}, epochs={}, bs={}x{}, lr={:.1e}, amp={}, bptt={}, mem_ch={}, sf={:.2}x{}, rare_os={}, perc={:.3} ===",
        scale,
        n_params as f64 / 1e6,
        IMG_SIZE,
        IMG_SIZE,
        CONTEXT_LEN,
        epochs,
        batch_size,
        grad_accum_steps,
        lr0,
        amp,
        bptt_steps,
        memory_channels,
        sf_prob,
        sf_steps,
        rare_class_oversample,
        perceptual_loss_weight
    );

    let train_cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size,
        grad_accum_steps,
        optimizer: WorldOptimizerChoice::AdamW,
        lr0,
        head_lr_scale,
        weight_decay: 1e-3,
        warmup_epochs: 1.5,
        lr_min_ratio: 0.05,
        wsd_decay_fraction: 0.25,
        grad_clip: 5.0,
        use_ema: true,
        amp,
        bptt_steps,
        self_forcing_prob: sf_prob,
        self_forcing_steps: sf_steps,
        self_forcing_ramp_epochs: 3,
        context_noise_std: 0.03,
        terminal_oversample: 4,
        rare_class_oversample,
        cache_ram: true,
        augment: SequenceAugmentConfig {
            hsv: [0.015, 0.22, 0.22],
            flip_lr: 0.5,
            flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3] }),
        },
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.25,
            logit_mean: -0.55,
            logit_std: 0.85,
            context_noise_prob: 0.20,
            max_context_noise: 0.07,
            cfg_drop_prob: 0.05,
            x1_loss_weighting: true,
            l1_loss_weight: 0.18,
            edge_loss_weight: 0.30,
            perceptual_loss_weight,
            reward_loss_weight: 0.25,
            done_loss_weight: 0.10,
            done_pos_weight: 3.0,
            det_loss_weight,
            iou_loss_weight: 0.30,
            obj_flow_weight,
            obj_mask_feather_px: 2.5,
            future_feat_weight,
            future_det_weight,
            temporal_corrupt_prob: 0.40,
            temporal_det_weight: 0.10,
            ..OmniObjectiveConfig::default()
        },
        sample: SampleConfig::new(OdeSolver::Euler, 4),
        val_every: 2,
        val_episodes: 4,
        val_horizon: 4,
        loader_workers: 4,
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
            "  ep {:02}/{:02} | tot={:.4} flow={:.4} perc={:.4} det={:.4} ffeat={:.4} fdet={:.4} rew={:.4} done={:.4} | val_psnr={:?} val_det={:?} | lr={:.2e} ({:.1}s)",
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
            rep.val_det_loss.map(|v| format!("{v:.3}")),
            rep.lr,
            rep.duration_s
        );
    };
    let summary = trainer.run(None, Some(&mut cb))?;
    // PR #1002 ensures `into_best_model()` restores the peak-validation checkpoint automatically.
    let best_model = trainer.into_best_model()?;
    let model_path = out_dir.join("omni_real_dashcam.folo");
    let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, Some(action_space()))?;
    save_omni_weights(&model_path, &best_model, &meta, None)?;
    println!(
        "Saved best FoloOmniModel -> {} (best_epoch={:?}, best_val_psnr={:?}, total={:.1}s)",
        model_path.display(),
        summary.best_epoch,
        summary.best_val_psnr,
        t0.elapsed().as_secs_f64()
    );

    if vh_epochs > 0 {
        let tv0 = Instant::now();
        println!("\n=== Stage 2B: Training DreamerV3 TD(lambda) WorldValueHead ({vh_epochs} epochs) ===");
        let vh_mcfg = WorldValueHeadConfig::new(3 * CONTEXT_LEN);
        let mut vcfg = ValueHeadTrainConfig::new(vh_mcfg, [IMG_SIZE, IMG_SIZE])
            .with_device(device)
            .with_epochs(vh_epochs)
            .with_batch_size(48)
            .with_td_lambda(0.95, 0.90);
        vcfg.context_len = CONTEXT_LEN;
        vcfg.lr = 6e-4;
        vcfg.seed = 101;
        let mut vh_trainer = ValueHeadTrainer::new(vcfg, train_ds.as_ref(), None)?;
        let vh_rep = vh_trainer.train()?;
        let vh_model = vh_trainer.into_model();
        let vh_path = out_dir.join("value_head_real_dashcam.folo");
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
