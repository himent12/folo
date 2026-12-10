//! Stage 2 (`train`): train `FoloOmniModel` (`OmniTrainer`, `Joint` mode), native DreamerV3 /
//! TD-MPC2 `OmniActorCritic` (`OmniRlTrainer`), and optional TD(λ) `WorldValueHead` on either
//! real PoE2 gameplay (`dataset/`) or the PoE2 Boss Arena Simulator (`--from-sim`).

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
    FoloOmniModel, OmniActorCriticConfig, OmniBestMetric, OmniModelConfig, OmniObjectiveConfig,
    OmniRlTrainConfig, OmniRlTrainer, OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta,
    save_omni_actor_critic, save_omni_weights, transfer_from_world_or_vision,
};
use folo_vision::nms::NmsConfig;
use folo_world::{
    OdeSolver, SampleConfig, ValueHeadTrainConfig, ValueHeadTrainer, WorldActionConfig, WorldOptimizerChoice,
    WorldValueHeadConfig,
};

use crate::{
    CLASS_NAMES, CONTEXT_LEN, NUM_CLASSES, action_space, has_flag, parse_arg, parse_arg_str, poe2_objectives,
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
            "--flip-lr",
            "--rl-iters",
            "--rl-batch",
            "--rl-horizon",
            "--rl-hidden",
            "--vh-epochs",
            "--workers",
        ],
        &["--amp", "--from-sim"],
    )?;

    let root = work_dir_from_args(args)?;
    let from_sim = has_flag(args, "--from-sim");
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let device = match device_str.as_str() {
        "cpu" => Device::Cpu,
        "gpu" => {
            folo_gpu::init()?;
            Device::Gpu(0)
        }
        other => return Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    };

    let ds_root = root.join(if from_sim { "sim_dataset" } else { "dataset" });
    let out_subdir = parse_arg_str(args, "--out-subdir")?
        .unwrap_or_else(|| if from_sim { "out_sim".to_string() } else { "out".to_string() });
    let out_dir = root.join(&out_subdir);
    fs::create_dir_all(&out_dir)?;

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
    let perceptual_loss_weight: f32 = parse_arg(args, "--perceptual", 0.08)?;
    let det_loss_weight: f32 = parse_arg(args, "--det-weight", 0.32)?;
    let future_det_weight: f32 = parse_arg(args, "--fdet-weight", 0.18)?;
    let future_feat_weight: f32 = parse_arg(args, "--ffeat-weight", 0.12)?;
    let obj_flow_weight: f32 = parse_arg(args, "--obj-flow", 3.5)?;
    let warm_start = parse_arg_str(args, "--warm-start")?;
    let amp = has_flag(args, "--amp");
    // PoE2 HUD is horizontally asymmetric (crimson Life Orb bottom-left, sapphire Mana Orb bottom-right),
    // so horizontal flipping defaults to 0.0 unless explicitly opted in.
    let flip_lr: f32 = parse_arg(args, "--flip-lr", 0.0)?;
    let rl_iters: usize = parse_arg(args, "--rl-iters", 200)?;
    let rl_batch: usize = parse_arg(args, "--rl-batch", if device.is_cpu() { 8 } else { 16 })?;
    let rl_horizon: usize = parse_arg(args, "--rl-horizon", 6)?;
    let rl_hidden: usize = parse_arg(args, "--rl-hidden", 192)?;
    let vh_epochs: usize = parse_arg(args, "--vh-epochs", 25)?;
    let loader_workers: usize = parse_arg(args, "--workers", if device.is_cpu() { 0 } else { 4 })?;

    let scale_str = parse_arg_str(args, "--scale")?.unwrap_or_else(|| "n".to_string());
    let scale = match scale_str.as_str() {
        "m" => OmniScale::Medium,
        "s" => OmniScale::Small,
        "n" => OmniScale::Nano,
        "tiny" => OmniScale::TinyTest,
        other => return Err(format!("invalid --scale `{other}` (expected `tiny`, `n`, `s`, or `m`)").into()),
    };

    let loaded = open_world(&ds_root)?;
    let [res_w, res_h] = loaded.manifest.resolution;
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Val).clone());
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())?;
    let classes: Vec<String> = CLASS_NAMES.iter().map(|s| (*s).to_string()).collect();

    let mut mcfg =
        OmniModelConfig::new(scale, [res_h as usize, res_w as usize], NUM_CLASSES, CONTEXT_LEN, action_cfg)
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
        "=== Stage 2A: Training FoloOmniModel ({:?}, {:.2}M params) @ {}x{}, L={}, epochs={}, bs={}x{}, lr={:.1e}, amp={}, bptt={}, mem_ch={}, sf={:.2}x{}, flip_lr={:.2} ===",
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
        best_metric: OmniBestMetric::joint_balanced(),
        cache_ram: true,
        augment,
        objective: OmniObjectiveConfig {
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
            ..OmniObjectiveConfig::default()
        },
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
    let best_model = trainer.into_best_model()?;
    let model_path = out_dir.join("omni_poe2.folo");
    let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, Some(action_space()))?;
    save_omni_weights(&model_path, &best_model, &meta, None)?;
    println!(
        "Saved best FoloOmniModel -> {} (best_epoch={:?}, best_val_psnr={:?}, best_val_map50={:?}, total={:.1}s)",
        model_path.display(),
        summary.best_epoch,
        summary.best_val_psnr,
        summary.best_val_map50,
        t0.elapsed().as_secs_f64()
    );

    if rl_iters > 0 {
        let trl0 = Instant::now();
        println!(
            "\n=== Stage 2B: Training DreamerV3/TD-MPC2 OmniActorCritic ({rl_iters} iters, B={rl_batch}, H={rl_horizon}, hidden={rl_hidden}) ==="
        );
        let ac_cfg = OmniActorCriticConfig::for_model(best_model.config())
            .with_hidden_dim(rl_hidden)
            .with_num_critics(2);
        let rl_cfg = OmniRlTrainConfig {
            iterations: rl_iters,
            batch_size: rl_batch,
            imagination_horizon: rl_horizon,
            gamma: 0.95,
            lambda: 0.95,
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            offline_critic_weight: 0.30,
            bc_weight: 0.12,
            objectives: poe2_objectives(),
            sample: SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true),
            nms: NmsConfig { conf: 0.25, iou: 0.50, max_det: 24, ..NmsConfig::default() },
            amp,
            seed: 42 ^ 0x504F_4532,
            device,
            ..OmniRlTrainConfig::default()
        };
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
