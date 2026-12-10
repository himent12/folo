//! Matched training routines for all 3 Nano contestants on the exact same dataset:
//! 1. `FoloOmniModel` (`folo-omni-n`) via `OmniTrainer` (`Joint`)
//! 2. Standalone `FlowWorldModel` (`folo-world-n`) via `WorldTrainer`
//! 3. Standalone `FoloV2Model` (`folo2-n`) via `folo_vision::Trainer` on YOLO-exported frames

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use folo_api::{OmniTrainMode, WorldEvent};
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{WorldDataset, open_world};
use folo_data::{AugmentConfig, CacheMode, Split, open as open_vision_ds};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniBestMetric, OmniModelConfig,
    OmniObjectiveConfig, OmniRlTrainConfig, OmniRlTrainer, OmniScale, OmniTrainConfig, OmniTrainer,
};
use folo_vision::nms::NmsConfig;
use folo_vision::train::{LrScheduleKind, OptimizerChoice};
use folo_vision::{PredictConfig, Predictor, TrainConfig, TrainData, TrainOptions, Trainer};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig, WorldModelConfig,
    WorldOptimizerChoice, WorldTrainConfig, WorldTrainer,
};

use crate::entries::omni_objectives_for_env;

/// Shared training budget and architecture parameters across all 3 models.
#[derive(Clone, Debug)]
pub struct ShowdownTrainParams {
    pub env_name: String,
    pub scale: OmniScale,
    pub size: u32,
    pub context_len: usize,
    pub omni_epochs: u32,
    pub world_epochs: u32,
    pub vision_epochs: u32,
    pub rl_iters: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub amp: bool,
    pub seed: u64,
    pub device: Device,
    pub device_str: String,
}

/// Trained models + training wall-clock metadata.
pub struct TrainedShowdown {
    pub omni: FoloOmniModel,
    pub actor_critic: OmniActorCritic,
    pub world: FlowWorldModel,
    pub vision: Predictor,
    pub v2_arch: &'static str,
    pub omni_train_s: f64,
    pub omni_steps: u64,
    pub rl_train_s: f64,
    pub rl_iters: usize,
    pub world_train_s: f64,
    pub world_steps: u64,
    pub vision_train_s: f64,
}

/// Train all 3 matched models on the exact same `world_dir` + `yolo_dir` datasets.
pub fn train_all_three(
    params: &ShowdownTrainParams,
    world_dir: &Path,
    yolo_dir: &Path,
    classes: &[String],
) -> TrainedShowdown {
    let loaded = open_world(world_dir).expect("open_world");
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn WorldDataset> = Arc::new(loaded.split(Split::Val).clone());
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space()).expect("action_cfg");
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 3);

    // -------------------------------------------------------------------------
    // 1. Train FoloOmniModel (folo-omni-n) via OmniTrainer (Joint)
    // -------------------------------------------------------------------------
    println!(
        "\n[Train 1/3] FoloOmniModel ({}, {}x{}, {} epochs, bs={}, amp={}) on {:?}...",
        params.scale,
        params.size,
        params.size,
        params.omni_epochs,
        params.batch_size,
        params.amp,
        params.device
    );
    let omni_mcfg = OmniModelConfig::new(
        params.scale,
        [params.size as usize, params.size as usize],
        classes.len(),
        params.context_len,
        action_cfg.clone(),
    )
    .with_class_names(classes.to_vec())
    .with_reward_done(true)
    .with_iou_head(true)
    .with_object_prior(true)
    .with_predictive_fusion(true);
    let omni_init = FoloOmniModel::new(omni_mcfg, &mut Rng::seed(params.seed)).expect("FoloOmniModel::new");
    println!("   params: {}", omni_init.num_parameters());

    let omni_tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: params.omni_epochs,
        batch_size: params.batch_size,
        optimizer: WorldOptimizerChoice::AdamW,
        lr0: params.lr,
        weight_decay: 1e-4,
        warmup_epochs: (params.omni_epochs as f32 * 0.08).clamp(1.0, 2.0),
        lr_min_ratio: 0.05,
        wsd_decay_fraction: 0.25,
        grad_clip: 5.0,
        use_ema: true,
        amp: params.amp,
        self_forcing_prob: 0.25,
        self_forcing_steps: 1,
        self_forcing_ramp_epochs: (params.omni_epochs / 5).max(1),
        terminal_oversample: 4,
        adaptive_task_balance: true,
        best_metric: OmniBestMetric::joint_balanced(),
        cache_ram: true,
        val_every: (params.omni_epochs / 4).max(1),
        loader_workers: 0,
        seed: params.seed,
        device: params.device,
        sample: sample_cfg,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.25,
            logit_mean: -0.55,
            logit_std: 0.85,
            context_noise_prob: 0.15,
            max_context_noise: 0.10,
            cfg_drop_prob: 0.05,
            x1_loss_weighting: true,
            l1_loss_weight: 0.15,
            edge_loss_weight: 0.25,
            reward_loss_weight: 0.20,
            done_loss_weight: 0.05,
            done_pos_weight: 2.0,
            det_loss_weight: 0.12,
            iou_loss_weight: 0.25,
            obj_flow_weight: 2.0,
            obj_mask_feather_px: 2.0,
            future_feat_weight: 0.05,
            future_det_weight: 0.03,
            temporal_corrupt_prob: 0.50,
            temporal_det_weight: 0.05,
            ..OmniObjectiveConfig::sota_v2()
        },
        ..OmniTrainConfig::default()
    };

    let t_omni = Instant::now();
    let mut omni_trainer =
        OmniTrainer::new_world(omni_init, train_ds.clone(), Some(val_ds.clone()), omni_tcfg, None)
            .expect("OmniTrainer::new_world");
    let total_omni_ep = params.omni_epochs;
    let mut log_cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 1 || rep.epoch.is_multiple_of(5) || rep.epoch == total_omni_ep {
            let l = rep.train_loss;
            println!(
                "   [omni ep {:2}/{total_omni_ep}] steps={:<4} flow={:.4} det={:.4} f_feat={:.4} f_det={:.4} t_det={:.4} rew={:.4} ({:.1}s)",
                rep.epoch,
                rep.steps_completed,
                l.flow,
                l.det,
                l.future_feat,
                l.future_det,
                l.temporal_det,
                l.reward,
                rep.duration_s
            );
        }
    };
    let omni_summary = omni_trainer.run(None, Some(&mut log_cb)).expect("omni training");
    let omni_train_s = t_omni.elapsed().as_secs_f64();
    let omni_steps = omni_summary.steps_completed;
    let omni = omni_trainer.into_best_model().expect("into_best_model");
    println!(
        "   done in {omni_train_s:.1}s ({omni_steps} steps, best_psnr={:?}, best_map50={:?})",
        omni_summary.best_val_psnr, omni_summary.best_val_map50
    );

    // -------------------------------------------------------------------------
    // 1b. Train SOTA GeoSpatial + SimNorm + 65-bin Q-Critic OmniActorCritic inside frozen FoloOmniModel
    // -------------------------------------------------------------------------
    let rl_batch = if params.device.is_cpu() { 8 } else { 16 };
    let eff_rl_iters = params.rl_iters.max(1);
    let ac_cfg =
        OmniActorCriticConfig::sota_for_model(omni.config()).with_hidden_dim(128).with_num_critics(2);
    println!(
        "\n[Train 1b/3] SOTA OmniActorCritic Imagination RL ({eff_rl_iters} iters, B={rl_batch}, H=6, features={:?}, simnorm={}, q_critic={}, bins={}, amp={}) on {:?}...",
        ac_cfg.feature_mode,
        ac_cfg.simnorm_groups,
        ac_cfg.use_q_critic,
        ac_cfg.twohot.num_bins,
        params.amp,
        params.device
    );
    let rl_cfg = OmniRlTrainConfig {
        iterations: eff_rl_iters,
        batch_size: rl_batch,
        imagination_horizon: 6,
        gamma: 0.95,
        lambda: 0.95,
        offline_critic_weight: 0.25,
        bc_weight: 0.10,
        objectives: omni_objectives_for_env(&params.env_name),
        sample: SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
        nms: NmsConfig { conf: 0.25, iou: 0.50, ..NmsConfig::default() },
        amp: params.amp,
        seed: params.seed ^ 0x524C_0001,
        device: params.device,
        ..OmniRlTrainConfig::sota()
    };
    let t_rl = Instant::now();
    let mut rl_trainer = OmniRlTrainer::new(
        omni.clone_weights().expect("clone omni for rl"),
        ac_cfg,
        rl_cfg,
        train_ds.as_ref(),
    )
    .expect("OmniRlTrainer::new");
    let rl_report = rl_trainer.train().expect("OmniRlTrainer::train");
    let rl_train_s = t_rl.elapsed().as_secs_f64();
    let rl_iters = rl_report.iterations_completed;
    let actor_critic = rl_trainer.into_actor_critic();
    println!(
        "   done in {rl_train_s:.1}s ({rl_iters} iters, critic_loss={:.4}, actor_loss={:.4}, imagined_ret={:+.3})",
        rl_report.final_critic_loss, rl_report.final_actor_loss, rl_report.final_imagined_return
    );

    // -------------------------------------------------------------------------
    // 2. Train standalone FlowWorldModel (folo-world-n) via WorldTrainer
    // -------------------------------------------------------------------------
    let world_scale = params.scale.to_world_scale();
    println!(
        "\n[Train 2/3] Standalone FlowWorldModel ({world_scale}, {}x{}, {} epochs, bs={}, amp={}) on {:?}...",
        params.size, params.size, params.world_epochs, params.batch_size, params.amp, params.device
    );
    let world_mcfg =
        WorldModelConfig::new(world_scale, [params.size, params.size], params.context_len, action_cfg)
            .with_reward_done(true);
    let total_transitions: usize =
        (0..train_ds.len()).map(|ep| train_ds.episode_len(ep).saturating_sub(1)).sum();
    let steps_per_ep_est = (total_transitions.div_ceil(params.batch_size)).max(1) as u64;
    let warmup_iters =
        (((params.world_epochs as f64) * 0.08).clamp(1.0, 2.0) * (steps_per_ep_est as f64)).round() as u64;
    let world_tcfg = WorldTrainConfig {
        model: world_mcfg,
        flow: FlowObjectiveConfig {
            logit_normal_mean: -0.55,
            logit_normal_std: 0.85,
            t_zero_prob: 0.25,
            x1_loss_weighting: true,
            l1_loss_weight: 0.15,
            edge_loss_weight: 0.25,
            context_noise_prob: 0.15,
            max_context_noise: 0.10,
            cfg_drop_prob: 0.05,
            reward_loss_weight: 0.10,
            done_loss_weight: 0.05,
            done_pos_weight: 2.0,
            aux_low_t_weighting: true,
            ..FlowObjectiveConfig::default()
        },
        sample: sample_cfg,
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: params.world_epochs,
        batch_size: params.batch_size,
        lr0: params.lr,
        lrf: 0.05,
        weight_decay: 1e-4,
        warmup_iters,
        wsd_decay_fraction: 0.25,
        grad_clip: 2.0,
        use_ema: true,
        amp: params.amp,
        self_forcing_prob: 0.25,
        self_forcing_steps: 1,
        self_forcing_ramp_epochs: (params.world_epochs / 5).max(1),
        terminal_oversample: 4,
        cache_ram: true,
        eval_every: 0,
        loader_workers: 0,
        seed: params.seed,
        device: params.device,
        ..WorldTrainConfig::default()
    };

    let t_world = Instant::now();
    let total_world_ep = params.world_epochs;
    let mut world_trainer = WorldTrainer::new(world_tcfg, train_ds, Some(val_ds))
        .expect("WorldTrainer::new")
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && (ep.epoch == 1 || ep.epoch.is_multiple_of(5) || ep.epoch == total_world_ep)
            {
                println!(
                    "   [world ep {:2}/{total_world_ep}] flow={:.4} rew={:.4} done={:.4} ({:.1}s)",
                    ep.epoch, ep.train_loss.flow, ep.train_loss.reward, ep.train_loss.done, ep.duration_s
                );
            }
        });
    println!("   params: {}", world_trainer.model().num_parameters());
    let world_summary = world_trainer.train().expect("world training");
    let world_train_s = t_world.elapsed().as_secs_f64();
    let world_steps = world_summary.steps_completed;
    let world = world_trainer.into_best_model();
    println!("   done in {world_train_s:.1}s ({world_steps} steps)");

    // -------------------------------------------------------------------------
    // 3. Train standalone FoloV2Model (folo2-n) via folo_vision::Trainer
    // -------------------------------------------------------------------------
    let v2_arch = match params.scale {
        OmniScale::TinyTest | OmniScale::Nano => "folo2-n",
        OmniScale::Small => "folo2-s",
        OmniScale::Medium => "folo2-m",
    };
    println!(
        "\n[Train 3/3] Standalone FoloV2Model ({v2_arch}, {}x{}, {} epochs, bs={}, amp={}) on {}...",
        params.size, params.size, params.vision_epochs, params.batch_size, params.amp, params.device_str
    );
    let loaded_yolo = open_vision_ds(yolo_dir).expect("open YOLO exported dataset");
    let vis_data = TrainData {
        train: Arc::new(loaded_yolo.split(Split::Train).clone()),
        val: Arc::new(loaded_yolo.split(Split::Val).clone()),
        classes: loaded_yolo.classes.clone(),
    };
    let mut vis_cfg = TrainConfig::for_arch(v2_arch);
    vis_cfg.epochs = params.vision_epochs;
    vis_cfg.batch = params.batch_size;
    vis_cfg.nbs = params.batch_size; // No artificial grad accumulation mismatch on 64x64 frames
    vis_cfg.imgsz = params.size.max(64);
    vis_cfg.device = params.device_str.clone();
    vis_cfg.optimizer = OptimizerChoice::Adamw;
    vis_cfg.cautious_wd = false;
    vis_cfg.decoupled_wd = false;
    vis_cfg.lr0 = params.lr.max(1e-3);
    vis_cfg.lrf = 0.05;
    vis_cfg.lr_schedule = LrScheduleKind::Wsd;
    vis_cfg.warmup_epochs = (params.vision_epochs as f64 * 0.1).clamp(1.0, 2.0);
    vis_cfg.weight_decay = 1e-4;
    vis_cfg.amp = params.amp;
    vis_cfg.v2_iou_head = Some(true);
    vis_cfg.ema = true;
    vis_cfg.patience = 0;
    vis_cfg.seed = params.seed;
    vis_cfg.workers = 0;
    vis_cfg.augment = AugmentConfig::none();
    let vis_opts = TrainOptions { cache: CacheMode::Ram, ..TrainOptions::default() };

    let t_vis = Instant::now();
    let mut vis_trainer = Trainer::new(vis_cfg, vis_data, vis_opts).expect("folo_vision::Trainer::new");
    println!("   params: {}", vis_trainer.detector().num_parameters());
    let vis_summary = vis_trainer.run().expect("vision training");
    let vision_train_s = t_vis.elapsed().as_secs_f64();
    if let Some(m) = &vis_summary.best_metrics {
        println!(
            "   done in {vision_train_s:.1}s ({} epochs, best val mAP@0.5={:.4}, mAP@0.5:0.95={:.4})",
            vis_summary.epochs_completed, m.map50, m.map50_95
        );
    } else {
        println!("   done in {vision_train_s:.1}s ({} epochs)", vis_summary.epochs_completed);
    }

    let det_v2 = vis_trainer
        .ema_model_v2()
        .or_else(|| vis_trainer.model_v2())
        .expect("folo2-* model")
        .fused_eval_clone()
        .expect("fused_eval_clone");
    let pred_cfg = PredictConfig {
        imgsz: params.size.max(64),
        conf: 0.001,
        iou: 0.65,
        rect: false,
        ..PredictConfig::default()
    };
    let vision = Predictor::new_v2(det_v2, pred_cfg).expect("Predictor::new_v2");

    TrainedShowdown {
        omni,
        actor_critic,
        world,
        vision,
        v2_arch,
        omni_train_s,
        omni_steps,
        rl_train_s,
        rl_iters,
        world_train_s,
        world_steps,
        vision_train_s,
    }
}
