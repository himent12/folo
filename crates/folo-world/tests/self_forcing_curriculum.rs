//! Integration tests for ramped and multi-step chained Self-Forcing curriculum in `WorldTrainer`:
//! config validation, legacy JSON/checkpoint backward compatibility, warmup gating, multi-step
//! chaining (`steps = 2` & `steps = 3`, pixel & latent, discrete & continuous, boundary/padded
//! lanes), BPTT ramp support, and bit-exact checkpoint resume.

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

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| {
            let t = if nt.tensor.device().is_cpu() {
                nt.tensor
            } else {
                nt.tensor.to_device(Device::Cpu).unwrap()
            };
            (nt.name, t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect())
        })
        .collect()
}

fn synthetic_discrete_dataset(size: u32) -> Arc<InMemoryWorldDataset> {
    let mut episodes = Vec::new();
    // Mix a very short episode (3 frames, exercises left-padding on every step) with longer ones
    // containing both interior and terminal DoneFlags.
    for (ep, len) in [(0usize, 3usize), (1, 8), (2, 7)] {
        let mut frames = Vec::with_capacity(len);
        for f in 0..len {
            let r = ((ep * 70 + f * 29 + 15) % 255) as u8;
            let g = ((ep * 45 + f * 31 + 40) % 255) as u8;
            let b = ((230usize.saturating_sub(f * 23 + ep * 17)) % 255) as u8;
            frames.push(Image::new(size, size, [r, g, b]));
        }
        let steps = len - 1;
        let actions_discrete: Vec<u32> = (0..steps).map(|s| ((ep + s) % 3) as u32).collect();
        let rewards: Vec<f32> = (0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect();
        let mut dones = vec![DoneFlag::Running; steps];
        if steps >= 5 {
            dones[3] = if ep == 1 { DoneFlag::Terminated } else { DoneFlag::Truncated };
        }
        dones[steps - 1] = DoneFlag::Terminated;
        episodes.push(InMemoryEpisode {
            id: format!("disc_ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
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
    let mut episodes = Vec::new();
    for (ep, len) in [(0usize, 3usize), (1, 7)] {
        let mut frames = Vec::with_capacity(len);
        for f in 0..len {
            let r = ((ep * 80 + f * 33 + 25) % 255) as u8;
            let g = ((ep * 35 + f * 27 + 60) % 255) as u8;
            let b = ((210usize.saturating_sub(f * 19)) % 255) as u8;
            frames.push(Image::new(size, size, [r, g, b]));
        }
        let steps = len - 1;
        let mut actions_continuous = Vec::with_capacity(steps * dim);
        for s in 0..steps {
            for d in 0..dim {
                let v = ((ep + s + d) as f32 * 0.25) - 0.5;
                actions_continuous.push(v.clamp(-1.0, 1.0));
            }
        }
        let mut dones = vec![DoneFlag::Running; steps];
        dones[steps - 1] = DoneFlag::Terminated;
        episodes.push(InMemoryEpisode {
            id: format!("cont_ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: Vec::new(),
                actions_continuous,
                rewards: Some(vec![0.0; steps]),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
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
        ..WorldTrainConfig::default()
    }
}

#[test]
fn config_validation_builders_and_legacy_serde_defaults() {
    let default_cfg = WorldTrainConfig::default();
    assert_eq!(default_cfg.self_forcing_ramp_epochs, 0);
    assert_eq!(default_cfg.self_forcing_steps, 1);
    assert!(default_cfg.validate().is_ok());

    let built = WorldTrainConfig::default().with_self_forcing_ramp_epochs(4).with_self_forcing_steps(2);
    assert_eq!(built.self_forcing_ramp_epochs, 4);
    assert_eq!(built.self_forcing_steps, 2);
    assert!(built.validate().is_ok());

    // `self_forcing_steps == 0` must be rejected.
    let zero_steps = WorldTrainConfig::default().with_self_forcing_steps(0);
    assert!(zero_steps.validate().is_err(), "self_forcing_steps == 0 must fail validation");

    // `self_forcing_steps > model.context_len` must be rejected.
    let ctx_len = default_cfg.model.context_len;
    let too_many = WorldTrainConfig::default().with_self_forcing_steps(ctx_len + 1);
    assert!(too_many.validate().is_err(), "self_forcing_steps > context_len must fail validation");

    // Boundary `self_forcing_steps == model.context_len` must succeed.
    let exact_max = WorldTrainConfig::default().with_self_forcing_steps(ctx_len);
    assert!(exact_max.validate().is_ok());

    // Legacy JSON omitting both new fields must deserialize to `ramp = 0`, `steps = 1`, `prob = 0.0`.
    let legacy: WorldTrainConfig = serde_json::from_str("{}").expect("empty legacy JSON deserializes");
    assert_eq!(legacy.self_forcing_ramp_epochs, 0);
    assert_eq!(legacy.self_forcing_steps, 1);
    assert_eq!(legacy.self_forcing_prob, 0.0);
}

#[test]
fn warmup_gate_and_legacy_checkpoint_resume_compatibility() {
    let dir = TestDir::new("world-sf-curriculum-compat");
    let ds = synthetic_discrete_dataset(16);

    // 1. During warmup (`warmup_iters` larger than epoch steps), `prob = 1.0`, `steps = 3`, `ramp = 2`
    //    must be bit-exact identical to `prob = 0.0` (zero extra forwards or RNG draws).
    let warmup_off = WorldTrainConfig {
        epochs: 1,
        warmup_iters: 100,
        self_forcing_prob: 0.0,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let warmup_on = WorldTrainConfig { self_forcing_prob: 1.0, ..warmup_off.clone() }
        .with_self_forcing_ramp_epochs(2)
        .with_self_forcing_steps(3);
    let mut tr_off = WorldTrainer::new(warmup_off, ds.clone(), None).unwrap();
    let sum_off = tr_off.train().unwrap();
    let mut tr_on = WorldTrainer::new(warmup_on, ds.clone(), None).unwrap();
    let sum_on = tr_on.train().unwrap();
    assert_eq!(sum_on.final_train_loss.total.to_bits(), sum_off.final_train_loss.total.to_bits());
    assert_eq!(state_bits(tr_on.model()), state_bits(tr_off.model()));

    // 2. Strip `self_forcing_ramp_epochs` and `self_forcing_steps` from a saved checkpoint to mimic
    //    a legacy pre-PR checkpoint: resuming with default `ramp = 0, steps = 1` must match bit-exact,
    //    while resuming with mismatched `ramp` or `steps` must be rejected.
    let ref_cfg = WorldTrainConfig {
        epochs: 2,
        warmup_iters: 1,
        self_forcing_prob: 0.5,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut full = WorldTrainer::new(ref_cfg.clone(), ds.clone(), None).unwrap();
    let full_sum = full.train().unwrap();
    let full_live = state_bits(full.model());
    let full_ema = state_bits(full.ema_model().unwrap());

    let ep1_dir = dir.join("ep1");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut part1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(ep1_dir.clone()), ..ref_cfg.clone() },
        ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(part1.train().unwrap().epochs_completed, 1);

    // Rewrite `folo.train` without the two new keys.
    let src_ckpt = ep1_dir.join("weights/last.folo");
    let legacy_ckpt = dir.join("legacy.folo");
    let tmp_model = FlowWorldModel::new(ref_cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut tmp_opt = ref_cfg.build_optimizer(&tmp_model).unwrap();
    let mut tmp_ema =
        folo_nn::ModelEma::with_power(tmp_model.clone_structure(2).unwrap(), &tmp_model, ref_cfg.ema_power)
            .unwrap();
    let resumed_raw =
        resume_world_checkpoint(&src_ckpt, &tmp_model, tmp_opt.as_mut(), Some(&mut tmp_ema)).unwrap();
    let mut legacy_json = resumed_raw.resumed.train_config.clone();
    let obj = legacy_json.as_object_mut().expect("train_config object");
    obj.remove("self_forcing_ramp_epochs");
    obj.remove("self_forcing_steps");
    save_world_checkpoint(
        &legacy_ckpt,
        &WorldCheckpointParts {
            model: &tmp_model,
            meta: &resumed_raw.meta,
            ema: Some(&tmp_ema),
            optimizer: tmp_opt.as_ref(),
            schedule: &resumed_raw.resumed.schedule,
            scaler: resumed_raw.scaler.as_ref(),
            rng: &resumed_raw.resumed.rng,
            epoch: resumed_raw.resumed.epoch,
            best: resumed_raw.resumed.best,
            best_from_val: resumed_raw.best_from_val.unwrap_or(false),
            train_config: &legacy_json,
            metrics: None,
        },
    )
    .unwrap();

    // Mismatched ramp or steps on resume must fail.
    assert!(
        WorldTrainer::resume(
            &legacy_ckpt,
            ref_cfg.clone().with_self_forcing_ramp_epochs(2),
            ds.clone(),
            None,
        )
        .is_err()
    );
    assert!(
        WorldTrainer::resume(&legacy_ckpt, ref_cfg.clone().with_self_forcing_steps(2), ds.clone(), None)
            .is_err()
    );

    // Matching default (`ramp = 0, steps = 1`) resumes bit-exactly!
    let mut resumed = WorldTrainer::resume(&legacy_ckpt, ref_cfg, ds, None).unwrap();
    let res_sum = resumed.train().unwrap();
    assert_eq!(res_sum.final_train_loss.total.to_bits(), full_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(resumed.model()), full_live);
    assert_eq!(state_bits(resumed.ema_model().unwrap()), full_ema);
}

#[test]
fn multistep_and_ramped_pixel_discrete_continuous_and_bit_exact_resume() {
    let dir = TestDir::new("world-sf-curriculum-pixel");
    let disc_ds = synthetic_discrete_dataset(16);

    let cfg_off = WorldTrainConfig {
        self_forcing_prob: 0.0,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut tr_off = WorldTrainer::new(cfg_off, disc_ds.clone(), None).unwrap();
    tr_off.train().unwrap();
    let off_bits = state_bits(tr_off.model());

    // Immediate 1-step vs ramped 1-step vs ramped 2-step vs 3-step (K == L).
    let cfg_s1_imm = base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 });
    let mut tr_s1_imm = WorldTrainer::new(cfg_s1_imm.clone(), disc_ds.clone(), None).unwrap();
    tr_s1_imm.train().unwrap();
    let s1_imm_bits = state_bits(tr_s1_imm.model());
    assert_ne!(s1_imm_bits, off_bits);

    let cfg_s1_ramp = cfg_s1_imm.clone().with_self_forcing_ramp_epochs(2);
    let mut tr_s1_ramp = WorldTrainer::new(cfg_s1_ramp, disc_ds.clone(), None).unwrap();
    tr_s1_ramp.train().unwrap();
    let s1_ramp_bits = state_bits(tr_s1_ramp.model());
    assert_ne!(s1_ramp_bits, off_bits, "ramped SF must activate after warmup");
    assert_ne!(s1_ramp_bits, s1_imm_bits, "ramped SF must follow a distinct schedule from ramp=0");

    // 2-step chained + ramped (`ramp = 2, steps = 2`) with bit-exact checkpoint resume after epoch 1.
    let cfg_s2_ramp = cfg_s1_imm.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2);
    let mut full_s2 = WorldTrainer::new(cfg_s2_ramp.clone(), disc_ds.clone(), None).unwrap();
    let sum_s2 = full_s2.train().unwrap();
    assert!(sum_s2.final_train_loss.total.is_finite());
    let s2_live = state_bits(full_s2.model());
    let s2_ema = state_bits(full_s2.ema_model().unwrap());
    assert_ne!(s2_live, s1_ramp_bits, "2-step chained SF must alter weights vs 1-step SF");

    let run_dir = dir.join("pixel-s2-ramp");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut p1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(run_dir.clone()), ..cfg_s2_ramp.clone() },
        disc_ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(p1.train().unwrap().epochs_completed, 1);

    let mut resumed =
        WorldTrainer::resume(run_dir.join("weights/last.folo"), cfg_s2_ramp, disc_ds.clone(), None).unwrap();
    let res_sum = resumed.train().unwrap();
    assert_eq!(res_sum.steps_completed, sum_s2.steps_completed);
    assert_eq!(res_sum.final_train_loss.total.to_bits(), sum_s2.final_train_loss.total.to_bits());
    assert_eq!(state_bits(resumed.model()), s2_live);
    assert_eq!(state_bits(resumed.ema_model().unwrap()), s2_ema);

    // 3-step chained (`steps == context_len == 3`) on both discrete and continuous action spaces.
    let cfg_s3 = cfg_s1_imm.with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3);
    let mut tr_s3 = WorldTrainer::new(cfg_s3, disc_ds, None).unwrap();
    let sum_s3 = tr_s3.train().unwrap();
    assert!(sum_s3.final_train_loss.total.is_finite());
    assert_ne!(state_bits(tr_s3.model()), s2_live);

    let cont_ds = synthetic_continuous_dataset(16, 2);
    let cfg_cont = base_pixel_cfg(3, WorldActionConfig::Continuous { dim: 2 })
        .with_self_forcing_ramp_epochs(1)
        .with_self_forcing_steps(3);
    let mut tr_cont = WorldTrainer::new(cfg_cont, cont_ds, None).unwrap();
    let sum_cont = tr_cont.train().unwrap();
    assert!(sum_cont.final_train_loss.total.is_finite());
}

#[test]
fn multistep_ramped_self_forcing_latent_space_and_resume() {
    let dir = TestDir::new("world-sf-curriculum-latent");
    let ds = synthetic_discrete_dataset(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(23),
    )
    .unwrap();
    vae.eval();

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        3,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);

    let base_lat = WorldTrainConfig {
        model: model_cfg,
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 3,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.85,
        use_ema: true,
        seed: 61,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };

    let mut tr_s1 = WorldTrainer::new_latent(
        base_lat.clone().with_self_forcing_ramp_epochs(2),
        vae.clone_weights().unwrap(),
        ds.clone(),
        None,
    )
    .unwrap();
    tr_s1.train().unwrap();
    let s1_bits = state_bits(tr_s1.model());

    // 2-step chained + ramped latent Self-Forcing with bit-exact resume.
    let cfg_s2 = base_lat.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2);
    let mut full =
        WorldTrainer::new_latent(cfg_s2.clone(), vae.clone_weights().unwrap(), ds.clone(), None).unwrap();
    let sum_full = full.train().unwrap();
    assert!(sum_full.final_train_loss.total.is_finite());
    let full_live = state_bits(full.model());
    let full_ema = state_bits(full.ema_model().unwrap());
    assert_ne!(full_live, s1_bits, "latent 2-step SF must alter weights vs 1-step SF");

    let run_dir = dir.join("latent-s2-ramp");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut p1 = WorldTrainer::new_latent(
        WorldTrainConfig { save_dir: Some(run_dir.clone()), ..cfg_s2.clone() },
        vae.clone_weights().unwrap(),
        ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(p1.train().unwrap().epochs_completed, 1);

    let mut resumed = WorldTrainer::resume_latent(
        run_dir.join("weights/last.folo"),
        cfg_s2,
        vae.clone_weights().unwrap(),
        ds.clone(),
        None,
    )
    .unwrap();
    let sum_res = resumed.train().unwrap();
    assert_eq!(sum_res.steps_completed, sum_full.steps_completed);
    assert_eq!(sum_res.final_train_loss.total.to_bits(), sum_full.final_train_loss.total.to_bits());
    assert_eq!(state_bits(resumed.model()), full_live);
    assert_eq!(state_bits(resumed.ema_model().unwrap()), full_ema);

    // 3-step chained latent Self-Forcing (`steps == context_len == 3`).
    let cfg_s3 = base_lat.with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3);
    let mut tr_s3 = WorldTrainer::new_latent(cfg_s3, vae, ds, None).unwrap();
    let sum_s3 = tr_s3.train().unwrap();
    assert!(sum_s3.final_train_loss.total.is_finite());
    assert_ne!(state_bits(tr_s3.model()), full_live);
}

#[test]
fn bptt_ramped_self_forcing_ramps_smoothly_and_resumes_bit_exact() {
    let dir = TestDir::new("world-sf-curriculum-bptt");
    let ds = synthetic_discrete_dataset(16);

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);

    let cfg_imm = WorldTrainConfig {
        model: model_cfg,
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 3,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 3,
        self_forcing_prob: 0.9,
        use_ema: true,
        seed: 79,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };
    let mut tr_imm = WorldTrainer::new(cfg_imm.clone(), ds.clone(), None).unwrap();
    tr_imm.train().unwrap();
    let imm_bits = state_bits(tr_imm.model());

    let cfg_ramp = cfg_imm.with_self_forcing_ramp_epochs(2);
    let mut full = WorldTrainer::new(cfg_ramp.clone(), ds.clone(), None).unwrap();
    let sum_full = full.train().unwrap();
    assert!(sum_full.final_train_loss.total.is_finite());
    let full_live = state_bits(full.model());
    let full_ema = state_bits(full.ema_model().unwrap());
    assert_ne!(full_live, imm_bits, "ramped BPTT SF must follow a distinct schedule from ramp=0");

    let run_dir = dir.join("bptt-ramp");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut p1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(run_dir.clone()), ..cfg_ramp.clone() },
        ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(p1.train().unwrap().epochs_completed, 1);

    let mut resumed = WorldTrainer::resume(run_dir.join("weights/last.folo"), cfg_ramp, ds, None).unwrap();
    let sum_res = resumed.train().unwrap();
    assert_eq!(sum_res.steps_completed, sum_full.steps_completed);
    assert_eq!(sum_res.final_train_loss.total.to_bits(), sum_full.final_train_loss.total.to_bits());
    assert_eq!(state_bits(resumed.model()), full_live);
    assert_eq!(state_bits(resumed.ema_model().unwrap()), full_ema);
}

#[test]
fn extended_epochs_resume_and_amp_multistep_chaining_work_cleanly() {
    let dir = TestDir::new("world-sf-curriculum-ext-amp");
    let ds = synthetic_discrete_dataset(16);

    // 1. Extended `epochs` on resume: save a 2-epoch run with `ramp = 2, steps = 2` at epoch 2,
    //    then extend to `epochs = 3` and verify deterministic continuation (same resumed checkpoint
    //    replayed twice produces bit-exact weights and completes all 3 epochs' steps).
    let base_cfg = WorldTrainConfig {
        epochs: 2,
        warmup_iters: 1,
        self_forcing_prob: 0.8,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    }
    .with_self_forcing_ramp_epochs(2)
    .with_self_forcing_steps(2);
    let ep2_dir = dir.join("ep2");
    let mut part1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(ep2_dir.clone()), ..base_cfg.clone() },
        ds.clone(),
        None,
    )
    .unwrap();
    let s1 = part1.train().unwrap();
    assert_eq!(s1.epochs_completed, 2);

    let ckpt = ep2_dir.join("weights/last.folo");
    let ext_cfg = WorldTrainConfig { epochs: 3, ..base_cfg };
    let mut ext_a = WorldTrainer::resume(&ckpt, ext_cfg.clone(), ds.clone(), None).unwrap();
    let sum_a = ext_a.train().unwrap();
    assert_eq!(sum_a.epochs_completed, 3);
    assert!(sum_a.steps_completed > s1.steps_completed);
    assert!(sum_a.final_train_loss.total.is_finite());

    let mut ext_b = WorldTrainer::resume(&ckpt, ext_cfg, ds.clone(), None).unwrap();
    let sum_b = ext_b.train().unwrap();
    assert_eq!(sum_a.steps_completed, sum_b.steps_completed);
    assert_eq!(sum_a.final_train_loss.total.to_bits(), sum_b.final_train_loss.total.to_bits());
    assert_eq!(state_bits(ext_a.model()), state_bits(ext_b.model()));

    // 2. CPU AMP (`amp: true`) with 2-step chained ramped Self-Forcing + bit-exact checkpoint resume.
    let amp_cfg = WorldTrainConfig {
        epochs: 2,
        amp: true,
        warmup_iters: 1,
        self_forcing_prob: 0.8,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    }
    .with_self_forcing_ramp_epochs(1)
    .with_self_forcing_steps(2);
    let mut amp_full = WorldTrainer::new(amp_cfg.clone(), ds.clone(), None).unwrap();
    let amp_sum = amp_full.train().unwrap();
    assert!(amp_sum.final_train_loss.total.is_finite());
    let amp_live = state_bits(amp_full.model());
    let amp_ema = state_bits(amp_full.ema_model().unwrap());

    let amp_dir = dir.join("amp-s2");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut amp_p1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(amp_dir.clone()), ..amp_cfg.clone() },
        ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(amp_p1.train().unwrap().epochs_completed, 1);

    let mut amp_res = WorldTrainer::resume(amp_dir.join("weights/last.folo"), amp_cfg, ds, None).unwrap();
    let amp_res_sum = amp_res.train().unwrap();
    assert_eq!(amp_res_sum.steps_completed, amp_sum.steps_completed);
    assert_eq!(amp_res_sum.final_train_loss.total.to_bits(), amp_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(amp_res.model()), amp_live);
    assert_eq!(state_bits(amp_res.ema_model().unwrap()), amp_ema);
}

fn gpu_f16_device() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    if !ctx.caps().shader_f16 {
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn gpu_f16_amp_multistep_self_forcing_pixel_and_latent_smoke() {
    let Some(dev) = gpu_f16_device() else {
        eprintln!("note: skipping GPU F16 AMP multi-step Self-Forcing smoke test (no F16 GPU adapter)");
        return;
    };

    // `synthetic_discrete_dataset` mixes a 3-frame episode with 7- and 8-frame interior-done
    // episodes so `self_forcing_steps = 2` exercises device-side F16->F32 velocity conversion,
    // compacted lane gathers, lane merges, and `RepeatFirst` boundary resets on GPU.
    let ds_px = synthetic_discrete_dataset(16);
    let px_cfg = WorldTrainConfig {
        epochs: 1,
        warmup_iters: 0,
        self_forcing_prob: 1.0,
        amp: true,
        use_ema: false,
        device: dev,
        seed: 131,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    }
    .with_self_forcing_steps(2);
    let mut px_tr = WorldTrainer::new(px_cfg, ds_px, None).unwrap();
    let px_before = state_bits(px_tr.model());
    let px_sum = px_tr.train().unwrap();
    assert!(px_sum.final_train_loss.total.is_finite(), "GPU F16 pixel 2-step SF loss must be finite");
    assert_ne!(state_bits(px_tr.model()), px_before, "GPU F16 pixel 2-step SF must update weights");

    let ds_lat = synthetic_discrete_dataset(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(137),
    )
    .unwrap();
    vae.eval();
    let lat_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            3,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_latent_channels(4)
        .with_reward_done(true),
        epochs: 1,
        batch_size: 4,
        lr0: 2e-3,
        warmup_iters: 0,
        bptt_steps: 1,
        self_forcing_prob: 1.0,
        amp: true,
        use_ema: false,
        seed: 139,
        device: dev,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    }
    .with_self_forcing_steps(2);
    let mut lat_tr = WorldTrainer::new_latent(lat_cfg, vae, ds_lat, None).unwrap();
    let lat_before = state_bits(lat_tr.model());
    let lat_sum = lat_tr.train().unwrap();
    assert!(lat_sum.final_train_loss.total.is_finite(), "GPU F16 latent 2-step SF loss must be finite");
    assert_ne!(state_bits(lat_tr.model()), lat_before, "GPU F16 latent 2-step SF must update weights");
}
