//! Integration tests for BPTT Self-Forcing (`bptt_steps > 1 && self_forcing_prob > 0.0`):
//! warmup gating, pixel (F32 & AMP) + latent bit-exact resume, legacy pre-PR checkpoint compat,
//! and GPU F16 AMP smoke tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::WorldEvent;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig, WorldCheckpointParts,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, resume_world_checkpoint, save_world_checkpoint,
};

use super::common::gpu;
use super::state_bits;

fn build_synthetic_episodes(size: u32) -> Arc<InMemoryWorldDataset> {
    let episodes = (0..2usize)
        .map(|ep| InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames: (0..8usize)
                .map(|f| {
                    Image::new(
                        size,
                        size,
                        [
                            ((ep * 90 + f * 25 + 20) % 255) as u8,
                            ((ep * 40 + f * 35 + 50) % 255) as u8,
                            (220usize.saturating_sub(f * 20) % 255) as u8,
                        ],
                    )
                })
                .collect(),
            transitions: EpisodeTransitions {
                actions_discrete: vec![0, 1, 2, 1, 0, 2, 1],
                actions_continuous: Vec::new(),
                rewards: Some(vec![0.0, 0.2, 0.0, -1.0, 0.1, 0.0, 1.0]),
                dones: Some(vec![
                    DoneFlag::Running,
                    DoneFlag::Running,
                    DoneFlag::Running,
                    if ep == 0 { DoneFlag::Terminated } else { DoneFlag::Truncated },
                    DoneFlag::Running,
                    DoneFlag::Running,
                    DoneFlag::Terminated,
                ]),
            },
            meta_json: None,
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn stop_after_epoch(tr: WorldTrainer, target: u32) -> folo_world::WorldTrainSummary {
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    tr.with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == target
            {
                scb.store(true, Ordering::Release);
            }
        })
        .train()
        .unwrap()
}

#[test]
fn bptt_self_forcing_warmup_gate_pixel_and_latent_bit_exact_resume() {
    let dir = TestDir::new("world-bptt-sf");
    let ds16 = build_synthetic_episodes(16);
    let m16 = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);

    // 1. Warmup gate: inactive when step_count < warmup_iters.
    let w_off = WorldTrainConfig {
        model: m16.clone(),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 1,
        batch_size: 4,
        lr0: 1e-3,
        warmup_iters: 100,
        bptt_steps: 3,
        self_forcing_prob: 0.0,
        use_ema: true,
        seed: 71,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    };
    let (mut tw0, mut tw1) = (
        WorldTrainer::new(w_off.clone(), ds16.clone(), None).unwrap(),
        WorldTrainer::new(WorldTrainConfig { self_forcing_prob: 0.75, ..w_off }, ds16.clone(), None).unwrap(),
    );
    assert_eq!(
        (tw1.train().unwrap().final_train_loss.total.to_bits(), state_bits(tw1.model())),
        (tw0.train().unwrap().final_train_loss.total.to_bits(), state_bits(tw0.model()))
    );

    // 2. Pixel (F32 + AMP) & Latent BPTT Self-Forcing activation + bit-exact resume.
    let ds32 = build_synthetic_episodes(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(31),
    )
    .unwrap();
    vae.eval();

    for (tag, latent, amp) in [("px_f32", false, false), ("px_amp", false, true), ("lat_f32", true, false)] {
        let (ds, mcfg) = if latent {
            (
                ds32.clone(),
                WorldModelConfig::new(
                    WorldScale::TinyTest,
                    [32, 32],
                    2,
                    WorldActionConfig::Discrete { num_actions: 3 },
                )
                .with_latent_channels(4)
                .with_memory_channels(8)
                .with_reward_done(true),
            )
        } else {
            (ds16.clone(), m16.clone())
        };
        let cfg_off = WorldTrainConfig {
            model: mcfg,
            flow: FlowObjectiveConfig { context_noise_prob: 0.15, cfg_drop_prob: 0.1, ..Default::default() },
            sample: SampleConfig::new(OdeSolver::Euler, 1),
            optimizer: WorldOptimizerChoice::AdamW,
            epochs: 2,
            batch_size: 4,
            lr0: 2e-3,
            lrf: 0.1,
            warmup_iters: 1,
            bptt_steps: 3,
            self_forcing_prob: 0.0,
            amp,
            use_ema: true,
            seed: 73,
            device: Device::Cpu,
            eval_every: 0,
            loader_workers: 0,
            ..Default::default()
        };
        let mk = |cfg: WorldTrainConfig| {
            if latent {
                WorldTrainer::new_latent(cfg, vae.clone_weights().unwrap(), ds.clone(), None).unwrap()
            } else {
                WorldTrainer::new(cfg, ds.clone(), None).unwrap()
            }
        };
        let cfg_sf = WorldTrainConfig { self_forcing_prob: 0.75, ..cfg_off.clone() };
        let mut full = mk(cfg_sf.clone());
        let sf = full.train().unwrap();
        assert!(sf.final_train_loss.total.is_finite(), "{tag}");
        let (fl, fe) = (state_bits(full.model()), state_bits(full.ema_model().unwrap()));
        if !amp {
            let mut off = mk(cfg_off);
            off.train().unwrap();
            assert_ne!(fl, state_bits(off.model()), "{tag}");
        }
        let rdir = dir.join(tag);
        let s1 = stop_after_epoch(mk(WorldTrainConfig { save_dir: Some(rdir.clone()), ..cfg_sf.clone() }), 1);
        assert!(s1.epochs_completed == 1 && s1.stopped);
        let ckpt = rdir.join("weights/last.folo");
        let mut res = if latent {
            WorldTrainer::resume_latent(&ckpt, cfg_sf, vae.clone_weights().unwrap(), ds, None).unwrap()
        } else {
            WorldTrainer::resume(&ckpt, cfg_sf, ds, None).unwrap()
        };
        let sr = res.train().unwrap();
        assert_eq!(
            (
                sr.steps_completed,
                sr.final_train_loss.total.to_bits(),
                state_bits(res.model()),
                state_bits(res.ema_model().unwrap())
            ),
            (sf.steps_completed, sf.final_train_loss.total.to_bits(), fl, fe),
            "{tag}"
        );
    }
}

#[test]
fn legacy_pre_pr_bptt_checkpoint_and_gpu_f16_amp_smoke() {
    let dir = TestDir::new("world-bptt-sf-legacy");
    let ds = build_synthetic_episodes(16);
    let tf_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_memory_channels(8)
        .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.15, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 3,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 0,
        bptt_steps: 3,
        self_forcing_prob: 0.0,
        use_ema: true,
        seed: 55,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    };
    let mut ref_tf = WorldTrainer::new(tf_cfg.clone(), ds.clone(), None).unwrap();
    let stf = ref_tf.train().unwrap();
    let (wl, we) = (state_bits(ref_tf.model()), state_bits(ref_tf.ema_model().unwrap()));

    let ep1_dir = dir.join("ep1");
    assert_eq!(
        stop_after_epoch(
            WorldTrainer::new(
                WorldTrainConfig { save_dir: Some(ep1_dir.clone()), ..tf_cfg.clone() },
                ds.clone(),
                None
            )
            .unwrap(),
            1
        )
        .epochs_completed,
        1
    );

    let leg_ckpt = dir.join("legacy.folo");
    let tm = FlowWorldModel::new(tf_cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut to = tf_cfg.build_optimizer(&tm).unwrap();
    let mut te =
        folo_nn::ModelEma::with_power(tm.clone_structure(2).unwrap(), &tm, tf_cfg.ema_power).unwrap();
    let res =
        resume_world_checkpoint(ep1_dir.join("weights/last.folo"), &tm, to.as_mut(), Some(&mut te)).unwrap();
    let mut lj = res.resumed.train_config.clone();
    lj.as_object_mut().unwrap().remove("bptt_self_forcing");
    lj.as_object_mut().unwrap().insert("self_forcing_prob".into(), serde_json::Value::from(0.75f32));
    save_world_checkpoint(
        &leg_ckpt,
        &WorldCheckpointParts {
            model: &tm,
            meta: &res.meta,
            ema: Some(&te),
            optimizer: to.as_ref(),
            schedule: &res.resumed.schedule,
            scaler: res.scaler.as_ref(),
            rng: &res.resumed.rng,
            epoch: res.resumed.epoch,
            best: res.resumed.best,
            best_from_val: res.best_from_val.unwrap_or(false),
            train_config: &lj,
            metrics: None,
        },
    )
    .unwrap();

    let ep2_dir = dir.join("ep2");
    let lcfg = WorldTrainConfig { self_forcing_prob: 0.75, ..tf_cfg };
    assert_eq!(
        stop_after_epoch(
            WorldTrainer::resume(
                &leg_ckpt,
                WorldTrainConfig { save_dir: Some(ep2_dir.clone()), ..lcfg.clone() },
                ds.clone(),
                None
            )
            .unwrap(),
            2
        )
        .epochs_completed,
        2
    );
    let mut p3 = WorldTrainer::resume(ep2_dir.join("weights/last.folo"), lcfg, ds, None).unwrap();
    assert_eq!(
        (
            p3.train().unwrap().final_train_loss.total.to_bits(),
            state_bits(p3.model()),
            state_bits(p3.ema_model().unwrap())
        ),
        (stf.final_train_loss.total.to_bits(), wl, we)
    );

    // GPU F16 AMP BPTT Self-Forcing pixel (p=0.5) & latent (p=1.0) smoke.
    let Some(dev) = gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
    else {
        return;
    };
    for (latent, sf_p, seed) in [(false, 0.5f32, 101u64), (true, 1.0, 103)] {
        let size = if latent { 32 } else { 16 };
        let mut mcfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [size, size],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_memory_channels(8)
        .with_reward_done(true);
        if latent {
            mcfg = mcfg.with_latent_channels(4);
        }
        let cfg = WorldTrainConfig {
            model: mcfg,
            epochs: 1,
            batch_size: 4,
            lr0: 1e-3,
            warmup_iters: 0,
            bptt_steps: 3,
            self_forcing_prob: sf_p,
            amp: true,
            use_ema: false,
            seed,
            device: dev,
            eval_every: 0,
            loader_workers: 0,
            ..Default::default()
        };
        let ds_g = build_synthetic_episodes(size);
        let mut tr = if latent {
            let vae = WorldVae::new(
                WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
                &mut Rng::seed(37),
            )
            .unwrap();
            vae.eval();
            WorldTrainer::new_latent(cfg, vae, ds_g, None).unwrap()
        } else {
            WorldTrainer::new(cfg, ds_g, None).unwrap()
        };
        let before = state_bits(tr.model());
        assert!(tr.train().unwrap().final_train_loss.total.is_finite() && state_bits(tr.model()) != before);
    }
}
