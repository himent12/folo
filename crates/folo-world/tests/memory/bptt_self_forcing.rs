//! Integration tests for BPTT Self-Forcing (`bptt_steps > 1 && self_forcing_prob > 0.0`):
//! warmup gating, trajectory divergence vs purely teacher-forced BPTT, and bit-exact CPU checkpoint
//! resume across pixel-space (F32 & AMP) and latent-space recurrent runs.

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
    FlowObjectiveConfig, OdeSolver, SampleConfig, WorldActionConfig, WorldModelConfig, WorldOptimizerChoice,
    WorldScale, WorldTrainConfig, WorldTrainer, WorldVae, WorldVaeConfig,
};

use super::bits;

fn model_state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

fn build_synthetic_episodes(size: u32) -> Arc<InMemoryWorldDataset> {
    let mut eps = Vec::new();
    for ep in 0..2usize {
        let mut frames = Vec::with_capacity(8);
        for f in 0..8usize {
            let r = ((ep * 90 + f * 25 + 20) % 255) as u8;
            let g = ((ep * 40 + f * 35 + 50) % 255) as u8;
            let b = ((220usize.saturating_sub(f * 20)) % 255) as u8;
            frames.push(Image::new(size, size, [r, g, b]));
        }
        let dones = vec![
            DoneFlag::Running,
            DoneFlag::Running,
            DoneFlag::Running,
            if ep == 0 { DoneFlag::Terminated } else { DoneFlag::Truncated },
            DoneFlag::Running,
            DoneFlag::Running,
            DoneFlag::Terminated,
        ];
        let rewards = vec![0.0, 0.2, 0.0, -1.0, 0.1, 0.0, 1.0];
        eps.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: vec![0, 1, 2, 1, 0, 2, 1],
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    })
}

#[test]
fn bptt_self_forcing_warmup_gate_activation_and_bit_exact_pixel_resume() {
    let dir = TestDir::new("world-bptt-sf-pixel");
    let ds = build_synthetic_episodes(16);

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);

    // 1. During warmup (`step_count < warmup_iters`), `self_forcing_prob > 0` must be bit-exact
    //    identical to `self_forcing_prob == 0.0` (zero extra RNG draws or forward passes).
    let warmup_off = WorldTrainConfig {
        model: model_cfg.clone(),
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
        ..WorldTrainConfig::default()
    };
    let warmup_on = WorldTrainConfig { self_forcing_prob: 0.75, ..warmup_off.clone() };
    let mut tr_w_off = WorldTrainer::new(warmup_off, ds.clone(), None).unwrap();
    let sum_w_off = tr_w_off.train().unwrap();
    let mut tr_w_on = WorldTrainer::new(warmup_on, ds.clone(), None).unwrap();
    let sum_w_on = tr_w_on.train().unwrap();
    assert_eq!(sum_w_on.final_train_loss.total.to_bits(), sum_w_off.final_train_loss.total.to_bits());
    assert_eq!(
        model_state_bits(tr_w_on.model()),
        model_state_bits(tr_w_off.model()),
        "BPTT Self-Forcing must be completely inactive during warmup"
    );

    // 2. After warmup (`warmup_iters = 1`, 2 epochs), `self_forcing_prob = 0.75` must actively
    //    change the BPTT training trajectory vs `self_forcing_prob = 0.0`, and resume bit-exactly
    //    under both F32 and AMP.
    let active_off = WorldTrainConfig {
        model: model_cfg,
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
        amp: false,
        use_ema: true,
        seed: 73,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };
    let mut tr_off = WorldTrainer::new(active_off.clone(), ds.clone(), None).unwrap();
    tr_off.train().unwrap();
    let off_bits = model_state_bits(tr_off.model());

    for (tag, amp) in [("f32", false), ("amp", true)] {
        let cfg_sf = WorldTrainConfig { self_forcing_prob: 0.75, amp, ..active_off.clone() };
        let mut full = WorldTrainer::new(cfg_sf.clone(), ds.clone(), None).unwrap();
        let sum_full = full.train().unwrap();
        assert!(sum_full.final_train_loss.total.is_finite(), "{tag}: BPTT SF loss must be finite");
        let full_live = model_state_bits(full.model());
        let full_ema = model_state_bits(full.ema_model().unwrap());
        if !amp {
            assert_ne!(
                full_live, off_bits,
                "active BPTT Self-Forcing (prob=0.75) must alter weights vs prob=0.0"
            );
        }

        let run_dir = dir.join(format!("resume-{tag}"));
        let part1_cfg = WorldTrainConfig { save_dir: Some(run_dir.clone()), ..cfg_sf.clone() };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_cb = stop.clone();
        let mut part1 = WorldTrainer::new(part1_cfg, ds.clone(), None)
            .unwrap()
            .with_stop_flag(stop)
            .with_event_callback(move |ev| {
                if let WorldEvent::Epoch(ep) = ev
                    && ep.epoch == 1
                {
                    stop_cb.store(true, Ordering::Release);
                }
            });
        let s1 = part1.train().unwrap();
        assert_eq!(s1.epochs_completed, 1);
        assert!(s1.stopped);

        let ckpt = run_dir.join("weights/last.folo");
        let mut resumed = WorldTrainer::resume(&ckpt, cfg_sf, ds.clone(), None).unwrap();
        let sum_resumed = resumed.train().unwrap();
        assert_eq!(sum_resumed.steps_completed, sum_full.steps_completed);
        assert_eq!(
            sum_resumed.final_train_loss.total.to_bits(),
            sum_full.final_train_loss.total.to_bits(),
            "{tag}: resumed BPTT SF loss must match bit-exactly"
        );
        assert_eq!(
            model_state_bits(resumed.model()),
            full_live,
            "{tag}: resumed BPTT SF live weights must be bit-exact"
        );
        assert_eq!(
            model_state_bits(resumed.ema_model().unwrap()),
            full_ema,
            "{tag}: resumed BPTT SF EMA weights must be bit-exact"
        );
    }
}

#[test]
fn bptt_self_forcing_activates_in_latent_space_and_resumes_bit_exact() {
    let dir = TestDir::new("world-bptt-sf-latent");
    let ds = build_synthetic_episodes(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(31),
    )
    .unwrap();
    vae.eval();

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_memory_channels(8)
    .with_reward_done(true);

    let cfg_off = WorldTrainConfig {
        model: model_cfg,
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
        amp: false,
        use_ema: true,
        seed: 89,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };
    let mut tr_off =
        WorldTrainer::new_latent(cfg_off.clone(), vae.clone_weights().unwrap(), ds.clone(), None).unwrap();
    tr_off.train().unwrap();
    let off_bits = model_state_bits(tr_off.model());

    let cfg_sf = WorldTrainConfig { self_forcing_prob: 0.75, ..cfg_off };
    let mut full =
        WorldTrainer::new_latent(cfg_sf.clone(), vae.clone_weights().unwrap(), ds.clone(), None).unwrap();
    let sum_full = full.train().unwrap();
    assert!(sum_full.final_train_loss.total.is_finite());
    let full_live = model_state_bits(full.model());
    let full_ema = model_state_bits(full.ema_model().unwrap());
    assert_ne!(full_live, off_bits, "latent BPTT Self-Forcing must alter weights vs prob=0.0");

    let run_dir = dir.join("latent-bptt-sf-resume");
    let part1_cfg = WorldTrainConfig { save_dir: Some(run_dir.clone()), ..cfg_sf.clone() };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut part1 = WorldTrainer::new_latent(part1_cfg, vae.clone_weights().unwrap(), ds.clone(), None)
        .unwrap()
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == 1
            {
                stop_cb.store(true, Ordering::Release);
            }
        });
    let s1 = part1.train().unwrap();
    assert_eq!(s1.epochs_completed, 1);
    assert!(s1.stopped);

    let ckpt = run_dir.join("weights/last.folo");
    let mut resumed =
        WorldTrainer::resume_latent(&ckpt, cfg_sf, vae.clone_weights().unwrap(), ds, None).unwrap();
    let sum_resumed = resumed.train().unwrap();
    assert_eq!(sum_resumed.steps_completed, sum_full.steps_completed);
    assert_eq!(sum_resumed.final_train_loss.total.to_bits(), sum_full.final_train_loss.total.to_bits());
    assert_eq!(model_state_bits(resumed.model()), full_live);
    assert_eq!(model_state_bits(resumed.ema_model().unwrap()), full_ema);
}
