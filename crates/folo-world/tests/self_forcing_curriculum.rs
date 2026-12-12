//! Integration tests for ramped and multi-step chained Self-Forcing curriculum in `WorldTrainer`:
//! config validation, legacy JSON/checkpoint compat, warmup gating, multi-step chaining (pixel &
//! latent, discrete & continuous), BPTT ramp, extended epochs, AMP, and GPU F16 AMP smoke tests.

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::{bits, gpu};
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

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

fn synthetic_discrete_dataset(size: u32) -> Arc<InMemoryWorldDataset> {
    let episodes = [(0usize, 3usize), (1, 8), (2, 7)]
        .into_iter()
        .map(|(ep, len)| {
            let steps = len - 1;
            let mut dones = vec![DoneFlag::Running; steps];
            if steps >= 5 {
                dones[3] = if ep == 1 { DoneFlag::Terminated } else { DoneFlag::Truncated };
            }
            dones[steps - 1] = DoneFlag::Terminated;
            InMemoryEpisode {
                id: format!("disc_ep_{ep}"),
                frames: (0..len)
                    .map(|f| {
                        Image::new(
                            size,
                            size,
                            [
                                ((ep * 70 + f * 29 + 15) % 255) as u8,
                                ((ep * 45 + f * 31 + 40) % 255) as u8,
                                (230usize.saturating_sub(f * 23 + ep * 17) % 255) as u8,
                            ],
                        )
                    })
                    .collect(),
                transitions: EpisodeTransitions {
                    actions_discrete: (0..steps).map(|s| ((ep + s) % 3) as u32).collect(),
                    actions_continuous: Vec::new(),
                    rewards: Some((0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect()),
                    dones: Some(dones),
                },
                meta_json: None,
            }
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn synthetic_continuous_dataset(size: u32, dim: usize) -> Arc<InMemoryWorldDataset> {
    let episodes = [(0usize, 3usize), (1, 7)]
        .into_iter()
        .map(|(ep, len)| {
            let steps = len - 1;
            let mut dones = vec![DoneFlag::Running; steps];
            dones[steps - 1] = DoneFlag::Terminated;
            InMemoryEpisode {
                id: format!("cont_ep_{ep}"),
                frames: (0..len)
                    .map(|f| {
                        Image::new(
                            size,
                            size,
                            [
                                ((ep * 80 + f * 33 + 25) % 255) as u8,
                                ((ep * 35 + f * 27 + 60) % 255) as u8,
                                (210usize.saturating_sub(f * 19) % 255) as u8,
                            ],
                        )
                    })
                    .collect(),
                transitions: EpisodeTransitions {
                    actions_discrete: Vec::new(),
                    actions_continuous: (0..steps)
                        .flat_map(|s| {
                            (0..dim).map(move |d| (((ep + s + d) as f32 * 0.25) - 0.5).clamp(-1.0, 1.0))
                        })
                        .collect(),
                    rewards: Some(vec![0.0; steps]),
                    dones: Some(dones),
                },
                meta_json: None,
            }
        })
        .collect();
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|d| format!("axis_{d}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn base_pixel_cfg(context_len: usize, action: WorldActionConfig) -> WorldTrainConfig {
    WorldTrainConfig {
        model: WorldModelConfig::new(WorldScale::TinyTest, [16, 16], context_len, action)
            .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 3,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.8,
        use_ema: true,
        seed: 41,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    }
}

fn stop_after_ep1(tr: WorldTrainer) {
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    assert_eq!(
        tr.with_stop_flag(stop)
            .with_event_callback(move |ev| {
                if let WorldEvent::Epoch(ep) = ev
                    && ep.epoch == 1
                {
                    scb.store(true, Ordering::Release);
                }
            })
            .train()
            .unwrap()
            .epochs_completed,
        1
    );
}

fn verify_bit_exact_resume(
    dir: &std::path::Path,
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> Vec<(String, Vec<u32>)> {
    let mk = |c: WorldTrainConfig| match vae {
        Some(v) => WorldTrainer::new_latent(c, v.clone_weights().unwrap(), ds.clone(), None).unwrap(),
        None => WorldTrainer::new(c, ds.clone(), None).unwrap(),
    };
    let mut full = mk(cfg.clone());
    let sf = full.train().unwrap();
    assert!(sf.final_train_loss.total.is_finite());
    let (fl, fe) = (state_bits(full.model()), state_bits(full.ema_model().unwrap()));
    stop_after_ep1(mk(WorldTrainConfig { save_dir: Some(dir.to_path_buf()), ..cfg.clone() }));
    let ckpt = dir.join("weights/last.folo");
    let mut res = match vae {
        Some(v) => WorldTrainer::resume_latent(&ckpt, cfg, v.clone_weights().unwrap(), ds, None).unwrap(),
        None => WorldTrainer::resume(&ckpt, cfg, ds, None).unwrap(),
    };
    let sr = res.train().unwrap();
    assert_eq!(
        (
            sr.steps_completed,
            sr.final_train_loss.total.to_bits(),
            state_bits(res.model()),
            state_bits(res.ema_model().unwrap())
        ),
        (sf.steps_completed, sf.final_train_loss.total.to_bits(), fl.clone(), fe)
    );
    fl
}

#[test]
fn config_validation_warmup_gate_and_legacy_checkpoint_compat() {
    let def = WorldTrainConfig::default();
    assert!((def.self_forcing_ramp_epochs, def.self_forcing_steps) == (0, 1) && def.validate().is_ok());
    let built = WorldTrainConfig::default().with_self_forcing_ramp_epochs(4).with_self_forcing_steps(2);
    assert!((built.self_forcing_ramp_epochs, built.self_forcing_steps) == (4, 2) && built.validate().is_ok());
    assert!(WorldTrainConfig::default().with_self_forcing_steps(0).validate().is_err());
    assert!(
        WorldTrainConfig::default().with_self_forcing_steps(def.model.context_len + 1).validate().is_err()
    );
    assert!(WorldTrainConfig::default().with_self_forcing_steps(def.model.context_len).validate().is_ok());
    let leg: WorldTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!((leg.self_forcing_ramp_epochs, leg.self_forcing_steps, leg.self_forcing_prob), (0, 1, 0.0));

    // Warmup gate + legacy checkpoint without new fields.
    let dir = TestDir::new("world-sf-curriculum-compat");
    let ds = synthetic_discrete_dataset(16);
    let w_off = WorldTrainConfig {
        epochs: 1,
        warmup_iters: 100,
        self_forcing_prob: 0.0,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let w_on = WorldTrainConfig { self_forcing_prob: 1.0, ..w_off.clone() }
        .with_self_forcing_ramp_epochs(2)
        .with_self_forcing_steps(3);
    let (mut t0, mut t1) = (
        WorldTrainer::new(w_off, ds.clone(), None).unwrap(),
        WorldTrainer::new(w_on, ds.clone(), None).unwrap(),
    );
    assert_eq!(
        (t1.train().unwrap().final_train_loss.total.to_bits(), state_bits(t1.model())),
        (t0.train().unwrap().final_train_loss.total.to_bits(), state_bits(t0.model()))
    );

    let ref_cfg = WorldTrainConfig {
        epochs: 2,
        warmup_iters: 1,
        self_forcing_prob: 0.5,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut full = WorldTrainer::new(ref_cfg.clone(), ds.clone(), None).unwrap();
    let sfull = full.train().unwrap();
    let (fl, fe) = (state_bits(full.model()), state_bits(full.ema_model().unwrap()));

    let ep1 = dir.join("ep1");
    stop_after_ep1(
        WorldTrainer::new(
            WorldTrainConfig { save_dir: Some(ep1.clone()), ..ref_cfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap(),
    );
    let leg_ckpt = dir.join("legacy.folo");
    let tm = FlowWorldModel::new(ref_cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut to = ref_cfg.build_optimizer(&tm).unwrap();
    let mut te =
        folo_nn::ModelEma::with_power(tm.clone_structure(2).unwrap(), &tm, ref_cfg.ema_power).unwrap();
    let raw =
        resume_world_checkpoint(ep1.join("weights/last.folo"), &tm, to.as_mut(), Some(&mut te)).unwrap();
    let mut lj = raw.resumed.train_config.clone();
    lj.as_object_mut().unwrap().remove("self_forcing_ramp_epochs");
    lj.as_object_mut().unwrap().remove("self_forcing_steps");
    save_world_checkpoint(
        &leg_ckpt,
        &WorldCheckpointParts {
            model: &tm,
            meta: &raw.meta,
            ema: Some(&te),
            optimizer: to.as_ref(),
            schedule: &raw.resumed.schedule,
            scaler: raw.scaler.as_ref(),
            rng: &raw.resumed.rng,
            epoch: raw.resumed.epoch,
            best: raw.resumed.best,
            best_from_val: raw.best_from_val.unwrap_or(false),
            train_config: &lj,
            metrics: None,
        },
    )
    .unwrap();
    assert!(
        WorldTrainer::resume(&leg_ckpt, ref_cfg.clone().with_self_forcing_ramp_epochs(2), ds.clone(), None)
            .is_err()
    );
    assert!(
        WorldTrainer::resume(&leg_ckpt, ref_cfg.clone().with_self_forcing_steps(2), ds.clone(), None)
            .is_err()
    );
    let mut res = WorldTrainer::resume(&leg_ckpt, ref_cfg, ds, None).unwrap();
    assert_eq!(
        (
            res.train().unwrap().final_train_loss.total.to_bits(),
            state_bits(res.model()),
            state_bits(res.ema_model().unwrap())
        ),
        (sfull.final_train_loss.total.to_bits(), fl, fe)
    );
}

#[test]
fn multistep_ramped_pixel_latent_bptt_extended_amp_and_gpu_smoke() {
    let dir = TestDir::new("world-sf-curriculum");
    let disc = synthetic_discrete_dataset(16);
    let base_s1 = base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 });

    let mut t_off =
        WorldTrainer::new(WorldTrainConfig { self_forcing_prob: 0.0, ..base_s1.clone() }, disc.clone(), None)
            .unwrap();
    t_off.train().unwrap();
    let mut t_imm = WorldTrainer::new(base_s1.clone(), disc.clone(), None).unwrap();
    t_imm.train().unwrap();
    let mut t_ramp =
        WorldTrainer::new(base_s1.clone().with_self_forcing_ramp_epochs(2), disc.clone(), None).unwrap();
    t_ramp.train().unwrap();
    let (b_off, b_imm, b_ramp) =
        (state_bits(t_off.model()), state_bits(t_imm.model()), state_bits(t_ramp.model()));
    assert!(b_imm != b_off && b_ramp != b_off && b_ramp != b_imm);

    // Pixel 2-step ramped resume, 3-step discrete & continuous, extended epochs, CPU AMP 2-step resume.
    let s2_live = verify_bit_exact_resume(
        &dir.join("px-s2"),
        base_s1.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        disc.clone(),
        None,
    );
    assert_ne!(s2_live, b_ramp);
    let mut t_s3 = WorldTrainer::new(
        base_s1.clone().with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3),
        disc.clone(),
        None,
    )
    .unwrap();
    assert!(t_s3.train().unwrap().final_train_loss.total.is_finite() && state_bits(t_s3.model()) != s2_live);
    let cont_s = WorldTrainer::new(
        base_pixel_cfg(3, WorldActionConfig::Continuous { dim: 2 })
            .with_self_forcing_ramp_epochs(1)
            .with_self_forcing_steps(3),
        synthetic_continuous_dataset(16, 2),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(cont_s.final_train_loss.total.is_finite());

    let ext_base = WorldTrainConfig { epochs: 2, ..base_s1.clone() }
        .with_self_forcing_ramp_epochs(2)
        .with_self_forcing_steps(2);
    let ep2_dir = dir.join("ep2");
    let s1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(ep2_dir.clone()), ..ext_base.clone() },
        disc.clone(),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    let ext_cfg = WorldTrainConfig { epochs: 3, ..ext_base };
    let (mut ea, mut eb) = (
        WorldTrainer::resume(ep2_dir.join("weights/last.folo"), ext_cfg.clone(), disc.clone(), None).unwrap(),
        WorldTrainer::resume(ep2_dir.join("weights/last.folo"), ext_cfg, disc.clone(), None).unwrap(),
    );
    let (sa, sb) = (ea.train().unwrap(), eb.train().unwrap());
    assert!(
        sa.epochs_completed == 3
            && sa.steps_completed > s1.steps_completed
            && sa.final_train_loss.total.to_bits() == sb.final_train_loss.total.to_bits()
            && state_bits(ea.model()) == state_bits(eb.model())
    );
    verify_bit_exact_resume(
        &dir.join("px-amp"),
        WorldTrainConfig { epochs: 2, amp: true, ..base_s1 }
            .with_self_forcing_ramp_epochs(1)
            .with_self_forcing_steps(2),
        disc.clone(),
        None,
    );

    // BPTT ramped SF resume.
    let bptt_imm = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_memory_channels(8)
        .with_reward_done(true),
        bptt_steps: 3,
        self_forcing_prob: 0.9,
        seed: 79,
        ..base_pixel_cfg(2, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut tb_imm = WorldTrainer::new(bptt_imm.clone(), disc.clone(), None).unwrap();
    tb_imm.train().unwrap();
    let bptt_live = verify_bit_exact_resume(
        &dir.join("bptt-r"),
        bptt_imm.with_self_forcing_ramp_epochs(2),
        disc.clone(),
        None,
    );
    assert_ne!(bptt_live, state_bits(tb_imm.model()));

    // Latent 1/2/3-step ramped SF + bit-exact resume.
    let ds32 = synthetic_discrete_dataset(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(23),
    )
    .unwrap();
    vae.eval();
    let base_lat = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            3,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_latent_channels(4)
        .with_reward_done(true),
        self_forcing_prob: 0.85,
        seed: 61,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut tl1 = WorldTrainer::new_latent(
        base_lat.clone().with_self_forcing_ramp_epochs(2),
        vae.clone_weights().unwrap(),
        ds32.clone(),
        None,
    )
    .unwrap();
    tl1.train().unwrap();
    let lat_s2 = verify_bit_exact_resume(
        &dir.join("lat-s2"),
        base_lat.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        ds32.clone(),
        Some(&vae),
    );
    assert_ne!(lat_s2, state_bits(tl1.model()));
    let mut tl3 = WorldTrainer::new_latent(
        base_lat.with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3),
        vae.clone_weights().unwrap(),
        ds32.clone(),
        None,
    )
    .unwrap();
    assert!(tl3.train().unwrap().final_train_loss.total.is_finite() && state_bits(tl3.model()) != lat_s2);

    // GPU F16 AMP 2-step pixel & latent smoke.
    let Some(dev) = gpu().filter(|_| folo_gpu::GpuContext::shared().is_ok_and(|c| c.caps().shader_f16))
    else {
        return;
    };
    for (latent, seed) in [(false, 131u64), (true, 139)] {
        let mut cfg = WorldTrainConfig {
            epochs: 1,
            warmup_iters: 0,
            self_forcing_prob: 1.0,
            amp: true,
            use_ema: false,
            device: dev,
            seed,
            ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
        }
        .with_self_forcing_steps(2);
        let mut tr = if latent {
            cfg.model = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                3,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_latent_channels(4)
            .with_reward_done(true);
            WorldTrainer::new_latent(cfg, vae.clone_weights().unwrap(), ds32.clone(), None).unwrap()
        } else {
            WorldTrainer::new(cfg, disc.clone(), None).unwrap()
        };
        let before = state_bits(tr.model());
        assert!(tr.train().unwrap().final_train_loss.total.is_finite() && state_bits(tr.model()) != before);
    }
}
