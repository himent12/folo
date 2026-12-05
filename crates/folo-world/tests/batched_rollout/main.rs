//! Comprehensive CPU & GPU tests for [`BatchedRolloutEngine`], [`BatchedRolloutState`], and
//! [`BatchedRolloutStep`]: exact parity against `B` independent [`RolloutEngine`] streams across
//! discrete/continuous actions, stateless/recurrent memory, pixel/latent codecs, latents-only MPC
//! lookahead, O(1) fork/restore & branch resampling, error/schema validation, and GPU
//! `ForwardPlans::run_many` replay.

mod gpu;

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutStep, FlowWorldModel, LatentFlowWorldModel,
    OdeSolver, RolloutEngine, SampleConfig, VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig,
};

pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

pub(crate) fn randomize_zero_init_layers(model: &impl Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.contains("reward_head.")
            || name.contains("done_head.")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
        }
    }
}

pub(crate) fn clone_flow_model(src: &FlowWorldModel) -> FlowWorldModel {
    let dst = FlowWorldModel::new(src.config().clone(), &mut Rng::seed(999)).unwrap();
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor).unwrap();
    }
    dst
}

pub(crate) fn clone_latent_model(src: &LatentFlowWorldModel) -> LatentFlowWorldModel {
    let flow = clone_flow_model(src.flow());
    let vae = src.vae().clone_weights().unwrap();
    LatentFlowWorldModel::new(flow, vae).unwrap()
}

pub(crate) fn synth_image(w: u32, h: u32, salt: u8) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            data[idx] = ((x * 7 + y * 3 + salt as usize * 19) & 0xFF) as u8;
            data[idx + 1] = ((x * 5 + y * 11 + salt as usize * 31) & 0xFF) as u8;
            data[idx + 2] = ((x * 13 + y * 2 + salt as usize * 47) & 0xFF) as u8;
        }
    }
    Image { width: w, height: h, data }
}

fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous(), "{label}: expected contiguous");
    assert_eq!(t.layout().offset(), 0, "{label}: expected zero offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

fn run_discrete_parity_case(memory_channels: usize) {
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true)
    .with_memory_channels(memory_channels);

    let base_model = FlowWorldModel::new(cfg, &mut Rng::seed(11)).unwrap();
    randomize_zero_init_layers(&base_model, 101);

    let batch = 4usize;
    let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
    let seed = 777u64;

    let frames = vec![synth_image(16, 16, 1), synth_image(16, 16, 2)];
    let init_actions = vec![Action::Discrete(3)];

    let mut batched =
        BatchedRolloutEngine::new(clone_flow_model(&base_model), sample_cfg, batch, seed).unwrap();
    batched.reset_broadcast(&frames, &init_actions, Some(seed)).unwrap();

    let mut singles: Vec<RolloutEngine<FlowWorldModel>> = (0..batch)
        .map(|_| {
            let mut eng = RolloutEngine::new(clone_flow_model(&base_model), sample_cfg, seed).unwrap();
            eng.reset_frames_with_actions(&frames, &init_actions, Some(seed)).unwrap();
            eng
        })
        .collect();

    let action_schedule = [
        vec![Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(4)],
        vec![Action::Discrete(4), Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
        vec![Action::Discrete(2), Action::Discrete(2), Action::Discrete(0), Action::Discrete(3)],
    ];

    for (t, step_actions) in action_schedule.iter().enumerate() {
        let b_step = batched.step_batch(step_actions).unwrap();
        assert_eq!(b_step.step, (t + 1) as u64);
        assert_eq!(b_step.batch_size(), batch);

        let b_rewards = b_step.rewards().unwrap().expect("rewards present");
        let b_probs = b_step.done_probs().unwrap().expect("done_probs present");
        let b_dones = b_step.dones().unwrap().expect("dones present");
        let b_images = b_step.frame_images().unwrap();
        assert_eq!(b_images.len(), batch);

        for b in 0..batch {
            let s_step = singles[b].step(&step_actions[b]).unwrap();
            let b_frame = b_step.frames.as_ref().unwrap().narrow(0, b, 1).unwrap();
            let b_raw = b_step.raw_latents.narrow(0, b, 1).unwrap();
            assert_close(
                &b_frame,
                &s_step.frame,
                1e-4,
                1e-4,
                &format!("mem={memory_channels} t={t} b={b} frame"),
            );
            assert_close(
                &b_raw,
                &s_step.raw_latent,
                1e-4,
                1e-4,
                &format!("mem={memory_channels} t={t} b={b} raw"),
            );

            let s_rew = s_step.reward().unwrap().unwrap();
            assert!(
                (b_rewards[b] - s_rew).abs() < 1e-4,
                "reward mismatch mem={memory_channels} t={t} b={b}: {} vs {s_rew}",
                b_rewards[b]
            );
            assert!((0.0..=1.0).contains(&b_probs[b]) && b_probs[b].is_finite());
            assert_eq!(b_dones[b], s_step.done().unwrap().unwrap());
            assert_eq!(b_step.frame_image(b).unwrap(), b_images[b]);
            assert_eq!(b_step.frame_image(b).unwrap(), s_step.frame_image().unwrap());
            assert_eq!(b_step.frame_image_checked(b).unwrap(), Some(b_images[b].clone()));
        }
    }

    // Verify `branch_state(b)` produces tight zero-offset tensors, restores cleanly into a single
    // RolloutEngine, and matches on the next step.
    let winning = 2usize;
    let extracted = batched.state().branch_state(winning).unwrap();
    assert_tight_dense(&extracted.context, "branch_state context");
    assert_tight_dense(&extracted.action_history, "branch_state action_history");
    if let Some(ref m) = extracted.memory {
        assert_tight_dense(m, "branch_state memory");
    }
    let mut continued_single = RolloutEngine::new(clone_flow_model(&base_model), sample_cfg, 1).unwrap();
    continued_single.restore_state(extracted).unwrap();
    let s_next = continued_single.step(&Action::Discrete(1)).unwrap();
    let b_next = batched
        .step_batch(&[Action::Discrete(0), Action::Discrete(3), Action::Discrete(1), Action::Discrete(4)])
        .unwrap();
    assert_close(
        &b_next.frames.as_ref().unwrap().narrow(0, winning, 1).unwrap(),
        &s_next.frame,
        1e-4,
        1e-4,
        "branch_state continuation parity",
    );

    // Verify `reset_from_rollout_state` preserves non-zero step/rng_counter/action_history/memory!
    let root_state = singles[1].fork_state();
    assert!(root_state.step > 0 && root_state.rng_counter > 0);
    batched.reset_from_rollout_state(&root_state).unwrap();
    assert_eq!(batched.state().step, root_state.step);
    assert_eq!(batched.state().rng_counter, root_state.rng_counter);
    assert_eq!(batched.state().seed, root_state.seed);
    let follow_single = singles[1].step(&Action::Discrete(4)).unwrap();
    let follow_batch = batched
        .step_batch(&[Action::Discrete(4), Action::Discrete(0), Action::Discrete(4), Action::Discrete(2)])
        .unwrap();
    assert_close(
        &follow_batch.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap(),
        &follow_single.frame,
        1e-4,
        1e-4,
        "reset_from_rollout_state branch 0 parity",
    );
    assert_close(
        &follow_batch.frames.as_ref().unwrap().narrow(0, 2, 1).unwrap(),
        &follow_single.frame,
        1e-4,
        1e-4,
        "reset_from_rollout_state branch 2 parity",
    );
}

#[test]
fn batched_parity_discrete_pixel_stateless_and_memory() {
    run_discrete_parity_case(0);
    run_discrete_parity_case(8);
}

#[test]
fn batched_parity_continuous_actions_and_context_len_1() {
    for (context_len, clamp_output) in [(2usize, true), (1usize, true), (1usize, false)] {
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            context_len,
            WorldActionConfig::Continuous { dim: 3 },
        )
        .with_reward_done(true);
        let base_model = FlowWorldModel::new(cfg, &mut Rng::seed(23 + context_len as u64)).unwrap();
        randomize_zero_init_layers(&base_model, 202 + context_len as u64);

        let batch = 3usize;
        let mut sample_cfg = SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.4);
        sample_cfg.clamp_output = clamp_output;

        let frames = if context_len == 1 {
            vec![synth_image(16, 16, 5)]
        } else {
            vec![synth_image(16, 16, 5), synth_image(16, 16, 6)]
        };
        let init_actions =
            if context_len == 1 { vec![] } else { vec![Action::Continuous(vec![0.25, -0.5, 0.75])] };

        let mut batched =
            BatchedRolloutEngine::new(clone_flow_model(&base_model), sample_cfg, batch, 314).unwrap();
        batched.reset_broadcast(&frames, &init_actions, Some(314)).unwrap();

        let mut singles: Vec<RolloutEngine<FlowWorldModel>> = (0..batch)
            .map(|_| {
                let mut eng = RolloutEngine::new(clone_flow_model(&base_model), sample_cfg, 314).unwrap();
                eng.reset_frames_with_actions(&frames, &init_actions, Some(314)).unwrap();
                eng
            })
            .collect();

        let steps = [
            vec![
                Action::Continuous(vec![0.0, 0.0, 0.0]),
                Action::Continuous(vec![1.0, -0.5, 0.25]),
                Action::Continuous(vec![-0.75, 0.5, -1.0]),
            ],
            vec![
                Action::Continuous(vec![0.3, -0.2, 0.8]),
                Action::Continuous(vec![-0.1, 0.9, -0.4]),
                Action::Continuous(vec![0.5, 0.5, 0.5]),
            ],
        ];

        for (t, step_actions) in steps.iter().enumerate() {
            let b_step = batched.step_batch(step_actions).unwrap();
            let b_rew = b_step.rewards().unwrap().unwrap();
            for b in 0..batch {
                let s_step = singles[b].step(&step_actions[b]).unwrap();
                assert_close(
                    &b_step.frames.as_ref().unwrap().narrow(0, b, 1).unwrap(),
                    &s_step.frame,
                    1e-4,
                    1e-4,
                    &format!("cont L={context_len} clamp={clamp_output} t={t} b={b} frame"),
                );
                assert_close(
                    &b_step.raw_latents.narrow(0, b, 1).unwrap(),
                    &s_step.raw_latent,
                    1e-4,
                    1e-4,
                    &format!("cont L={context_len} clamp={clamp_output} t={t} b={b} raw"),
                );
                assert!((b_rew[b] - s_step.reward().unwrap().unwrap()).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn batched_parity_latent_flow_and_latents_only_planning() {
    for context_len in [2usize, 1usize] {
        let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
        let fcfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            context_len,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent_channels(4)
        .with_memory_channels(8)
        .with_reward_done(true);

        let vae = WorldVae::new(vcfg, &mut Rng::seed(31)).unwrap();
        let flow = FlowWorldModel::new(fcfg, &mut Rng::seed(32)).unwrap();
        randomize_zero_init_layers(&flow, 303);
        let base_model = LatentFlowWorldModel::new(flow, vae).unwrap();

        let batch = 3usize;
        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
        let frames = if context_len == 1 {
            vec![synth_image(32, 32, 9)]
        } else {
            vec![synth_image(32, 32, 9), synth_image(32, 32, 10)]
        };
        let init_actions = if context_len == 1 { vec![] } else { vec![Action::Discrete(1)] };

        let mut batched_decoded =
            BatchedRolloutEngine::new(clone_latent_model(&base_model), sample_cfg, batch, 888).unwrap();
        batched_decoded.reset_broadcast(&frames, &init_actions, Some(888)).unwrap();

        let mut batched_latents =
            BatchedRolloutEngine::new(clone_latent_model(&base_model), sample_cfg, batch, 888).unwrap();
        batched_latents.reset_broadcast(&frames, &init_actions, Some(888)).unwrap();

        let mut singles: Vec<RolloutEngine<LatentFlowWorldModel>> = (0..batch)
            .map(|_| {
                let mut eng = RolloutEngine::new(clone_latent_model(&base_model), sample_cfg, 888).unwrap();
                eng.reset_frames_with_actions(&frames, &init_actions, Some(888)).unwrap();
                eng
            })
            .collect();

        let schedule = [
            vec![Action::Discrete(0), Action::Discrete(2), Action::Discrete(3)],
            vec![Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
        ];

        for (t, actions) in schedule.iter().enumerate() {
            let dec_step = batched_decoded.step_batch(actions).unwrap();
            let lat_step = batched_latents.step_batch_latents(actions).unwrap();

            assert!(dec_step.frames.is_some());
            assert!(lat_step.frames.is_none());
            assert!(lat_step.frame_image(0).is_err());

            assert_close(
                &lat_step.raw_latents,
                &dec_step.raw_latents,
                1e-6,
                1e-6,
                &format!("latent L={context_len} t={t} latents_only raw_latents"),
            );
            assert_close(
                &batched_latents.state().context,
                &batched_decoded.state().context,
                1e-6,
                1e-6,
                &format!("latent L={context_len} t={t} latents_only context"),
            );
            assert_close(
                batched_latents.state().memory.as_ref().unwrap(),
                batched_decoded.state().memory.as_ref().unwrap(),
                1e-6,
                1e-6,
                &format!("latent L={context_len} t={t} latents_only memory"),
            );
            assert_eq!(lat_step.rewards().unwrap(), dec_step.rewards().unwrap());
            assert_eq!(lat_step.done_probs().unwrap(), dec_step.done_probs().unwrap());
            assert_eq!(lat_step.dones().unwrap(), dec_step.dones().unwrap());

            let on_demand = batched_latents.decode_latents(&lat_step.raw_latents).unwrap();
            assert_close(
                &on_demand,
                dec_step.frames.as_ref().unwrap(),
                1e-5,
                1e-5,
                &format!("latent L={context_len} t={t} decode_latents"),
            );

            for b in 0..batch {
                let s_step = singles[b].step(&actions[b]).unwrap();
                assert_close(
                    &dec_step.frames.as_ref().unwrap().narrow(0, b, 1).unwrap(),
                    &s_step.frame,
                    1e-4,
                    1e-4,
                    &format!("latent L={context_len} t={t} b={b} frame"),
                );
                assert_close(
                    &dec_step.raw_latents.narrow(0, b, 1).unwrap(),
                    &s_step.raw_latent,
                    1e-4,
                    1e-4,
                    &format!("latent L={context_len} t={t} b={b} raw"),
                );
            }
        }
    }
}

#[test]
fn batched_fork_restore_select_branches_and_noise_modes() {
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8);
    let model = FlowWorldModel::new(cfg, &mut Rng::seed(51)).unwrap();
    randomize_zero_init_layers(&model, 505);

    let batch = 4usize;
    let mut engine =
        BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), batch, 42).unwrap();
    let frames = vec![synth_image(16, 16, 3), synth_image(16, 16, 4)];
    engine.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();

    // Shared noise mode: identical actions across all B branches produce identical outputs.
    assert_eq!(engine.noise_mode(), BatchedNoiseMode::Shared);
    let same = vec![Action::Discrete(2); batch];
    let s0 = engine.step_batch(&same).unwrap();
    let f0 = s0.frames.as_ref().unwrap();
    for b in 1..batch {
        assert_close(&f0.narrow(0, b, 1).unwrap(), &f0.narrow(0, 0, 1).unwrap(), 1e-6, 1e-6, "shared noise");
    }

    // O(1) fork_state / restore_state counterfactual divergence and deterministic replay.
    let fork = engine.fork_state();
    let actions_a = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let actions_b = [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)];

    let out_a1 = engine.step_batch(&actions_a).unwrap();
    engine.restore_state(fork.clone()).unwrap();
    let out_b = engine.step_batch(&actions_b).unwrap();

    let a0 = out_a1.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap().to_vec::<f32>().unwrap();
    let b0 = out_b.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap().to_vec::<f32>().unwrap();
    let max_diff = a0.iter().zip(&b0).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(max_diff > 1e-4, "expected counterfactual divergence across forked actions, got {max_diff}");

    engine.restore_state(fork).unwrap();
    let out_a2 = engine.step_batch(&actions_a).unwrap();
    assert_close(
        out_a2.frames.as_ref().unwrap(),
        out_a1.frames.as_ref().unwrap(),
        0.0,
        0.0,
        "deterministic fork replay",
    );

    // Beam resampling via select_branches: duplicate branch 3 into slots 0..2 and keep 0, 1.
    let pre_ctx = engine.state().context.clone();
    let pre_mem = engine.state().memory.clone().unwrap();
    engine.select_branches(&[3, 3, 0, 1]).unwrap();
    assert_close(
        &engine.state().context.narrow(0, 0, 1).unwrap(),
        &pre_ctx.narrow(0, 3, 1).unwrap(),
        0.0,
        0.0,
        "sel ctx 0",
    );
    assert_close(
        &engine.state().context.narrow(0, 1, 1).unwrap(),
        &pre_ctx.narrow(0, 3, 1).unwrap(),
        0.0,
        0.0,
        "sel ctx 1",
    );
    assert_close(
        &engine.state().context.narrow(0, 2, 1).unwrap(),
        &pre_ctx.narrow(0, 0, 1).unwrap(),
        0.0,
        0.0,
        "sel ctx 2",
    );
    assert_close(
        &engine.state().context.narrow(0, 3, 1).unwrap(),
        &pre_ctx.narrow(0, 1, 1).unwrap(),
        0.0,
        0.0,
        "sel ctx 3",
    );
    assert_close(
        &engine.state().memory.as_ref().unwrap().narrow(0, 0, 1).unwrap(),
        &pre_mem.narrow(0, 3, 1).unwrap(),
        0.0,
        0.0,
        "sel mem 0",
    );

    // Independent noise mode: identical actions from identical root produce distinct stochastic samples.
    engine.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    engine.set_noise_mode(BatchedNoiseMode::Independent);
    let indep = engine.step_batch(&same).unwrap();
    let i0 = indep.raw_latents.narrow(0, 0, 1).unwrap().to_vec::<f32>().unwrap();
    let i1 = indep.raw_latents.narrow(0, 1, 1).unwrap().to_vec::<f32>().unwrap();
    let indep_diff = i0.iter().zip(&i1).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(indep_diff > 1e-3, "expected independent noise branches to differ, got {indep_diff}");
}

#[test]
fn batched_step_helpers_and_error_validation() {
    // 1. Numerically stable 2-class softmax done_probs & dones at extreme finite logits.
    let step = BatchedRolloutStep {
        frames: Some(Tensor::zeros([4, 3, 4, 4])),
        raw_latents: Tensor::zeros([4, 3, 4, 4]),
        reward_tensor: Some(Tensor::from_slice(&[0.0f32, 1.0, -1.0, 2.0], [4, 1]).unwrap()),
        done_logits: Some(
            Tensor::from_slice(&[0.0f32, 0.0, 1e38, -1e38, -1e38, 1e38, 1000.0, 1001.0], [4, 2]).unwrap(),
        ),
        step: 1,
    };
    let rewards = step.rewards().unwrap().unwrap();
    assert_eq!(rewards.len(), 4);
    assert!((rewards[0] - 0.0).abs() < 1e-6);
    assert!((rewards[1] - 1.0f32.exp_m1()).abs() < 1e-5);
    assert!((rewards[2] + 1.0f32.exp_m1()).abs() < 1e-5);

    let probs = step.done_probs().unwrap().unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-6);
    assert_eq!(probs[1], 0.0);
    assert_eq!(probs[2], 1.0);
    let want_p3 = (1.0f64 / (1.0 + (-1.0f64).exp())) as f32;
    assert!((probs[3] - want_p3).abs() < 1e-6);

    let dones = step.dones().unwrap().unwrap();
    assert_eq!(dones, vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated, DoneFlag::Terminated]);
    assert!(step.frame_image(4).is_err());

    // 2. Non-finite symlog reward & symexp overflow rejected cleanly by rewards().
    for bad_rew in [vec![0.0f32, f32::NAN], vec![0.0f32, f32::INFINITY], vec![0.0f32, 100.0]] {
        let bad_step = BatchedRolloutStep {
            frames: None,
            raw_latents: Tensor::zeros([2, 3, 4, 4]),
            reward_tensor: Some(Tensor::from_vec(bad_rew, [2, 1]).unwrap()),
            done_logits: None,
            step: 1,
        };
        assert!(bad_step.rewards().is_err(), "expected non-finite/overflowing reward to error");
    }

    // 3. Non-finite done logits rejected cleanly by both done_probs() and dones().
    for bad in [
        vec![f32::NAN, 0.0, 0.0, 1.0],
        vec![0.0, f32::INFINITY, 0.0, 1.0],
        vec![f32::NEG_INFINITY, 0.0, 0.0, 1.0],
    ] {
        let bad_step = BatchedRolloutStep {
            frames: None,
            raw_latents: Tensor::zeros([2, 3, 4, 4]),
            reward_tensor: None,
            done_logits: Some(Tensor::from_vec(bad, [2, 2]).unwrap()),
            step: 1,
        };
        assert!(bad_step.done_probs().is_err(), "expected non-finite done_probs to error");
        assert!(bad_step.dones().is_err(), "expected non-finite dones to error");
    }

    // 4. Zero spatial dims in frames rejected cleanly by frame_images() (no chunks_exact(0) panic).
    let zero_hw_step = BatchedRolloutStep {
        frames: Some(Tensor::zeros([1, 3, 0, 4])),
        raw_latents: Tensor::zeros([1, 3, 4, 4]),
        reward_tensor: None,
        done_logits: None,
        step: 1,
    };
    assert!(zero_hw_step.frame_images().is_err(), "expected zero-height frame_images to error");

    // 5. frame_image_checked catches non-finite pre-clamp raw_latents even when frames is finite.
    let mut raw_bad = vec![0.0f32; 2 * 3 * 4 * 4];
    raw_bad[3 * 4 * 4 + 5] = f32::NAN;
    let checked_step = BatchedRolloutStep {
        frames: Some(Tensor::zeros([2, 3, 4, 4])),
        raw_latents: Tensor::from_vec(raw_bad, [2, 3, 4, 4]).unwrap(),
        reward_tensor: None,
        done_logits: None,
        step: 1,
    };
    assert!(checked_step.frame_image_checked(0).unwrap().is_some());
    assert!(checked_step.frame_image_checked(1).unwrap().is_none());

    // 6. Engine construction, overflow checks, decode_latents_with_config, & runtime validation errors.
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_memory_channels(4);
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(7)).unwrap();
    assert!(BatchedRolloutEngine::new(clone_flow_model(&model), SampleConfig::default(), 0, 1).is_err());
    assert!(
        BatchedRolloutEngine::new(clone_flow_model(&model), SampleConfig::default(), usize::MAX, 1).is_err(),
        "expected overflowing batch_size to error"
    );

    let mut engine = BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 2, 1).unwrap();
    assert!(engine.step_batch(&[Action::Discrete(0)]).is_err(), "wrong action count");
    assert!(
        engine.step_batch(&[Action::Discrete(0), Action::Discrete(3)]).is_err(),
        "out-of-range discrete action"
    );
    assert!(
        engine.step_batch(&[Action::Discrete(0), Action::Continuous(vec![0.0])]).is_err(),
        "mismatched action kind"
    );
    assert!(engine.select_branches(&[0]).is_err(), "wrong select_branches len");
    assert!(engine.select_branches(&[0, 2]).is_err(), "out-of-range select_branches idx");
    assert!(engine.state().branch_state(2).is_err(), "out-of-range branch_state");

    // decode_latents_with_config respects explicit clamp_output = false even when engine default is true.
    let unclamped_z = Tensor::full_with([1, 3, 16, 16], 2.5, DType::F32, Device::Cpu).unwrap();
    let clamped_out = engine.decode_latents(&unclamped_z).unwrap().to_vec::<f32>().unwrap();
    assert!((clamped_out[0] - 1.0).abs() < 1e-6);
    let mut cfg_unclamped = SampleConfig::new(OdeSolver::Euler, 1);
    cfg_unclamped.clamp_output = false;
    let unclamped_out =
        engine.decode_latents_with_config(&unclamped_z, &cfg_unclamped).unwrap().to_vec::<f32>().unwrap();
    assert!((unclamped_out[0] - 2.5).abs() < 1e-6);

    // branch_state rejects inconsistent action_history or memory batch dims.
    let mut bad_ah_state = engine.fork_state();
    bad_ah_state.action_history = Tensor::zeros_with([1, 2], DType::U32, Device::Cpu).unwrap();
    assert!(bad_ah_state.branch_state(0).is_err());

    let mut bad_mem_state = engine.fork_state();
    bad_mem_state.memory = Some(Tensor::zeros([1, 4, 2, 2]));
    assert!(bad_mem_state.branch_state(0).is_err());

    let mut bad_state = engine.fork_state();
    bad_state.batch_size = 3;
    assert!(engine.restore_state(bad_state).is_err(), "mismatched batch_size on restore");

    let mut missing_mem = engine.fork_state();
    missing_mem.memory = None;
    assert!(engine.restore_state(missing_mem).is_err(), "missing memory on stateful model");

    // Zero-dim memory shape (h < 8 on stateful model) rejected cleanly by restore_state.
    let mut tiny_hw_state = engine.fork_state();
    tiny_hw_state.context = Tensor::zeros([2, 6, 4, 4]);
    tiny_hw_state.memory = Some(Tensor::zeros([2, 4, 0, 0]));
    assert!(engine.restore_state(tiny_hw_state).is_err(), "zero-dim memory_shape on restore");

    // Continuous non-finite action rejected.
    let cont_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 2, WorldActionConfig::Continuous { dim: 2 });
    let cont_model = FlowWorldModel::new(cont_cfg, &mut Rng::seed(8)).unwrap();
    let mut cont_engine =
        BatchedRolloutEngine::new(cont_model, SampleConfig::new(OdeSolver::Euler, 1), 2, 1).unwrap();
    assert!(
        cont_engine
            .step_batch(&[Action::Continuous(vec![0.0, f32::NAN]), Action::Continuous(vec![0.0, 0.0])])
            .is_err(),
        "non-finite continuous action"
    );
    assert!(
        cont_engine.step_batch(&[Action::Continuous(vec![0.0]), Action::Continuous(vec![0.0, 0.0])]).is_err(),
        "wrong continuous dim"
    );
}

/// Mock model that flips its optional `reward` output presence on demand to verify that
/// `BatchedRolloutEngine` rejects mid-stream schema changes without corrupting cached slot masks
/// or poisoning GPU `ForwardPlans`.
pub(crate) struct SchemaFlipWorldModel {
    pub(crate) cfg: WorldModelConfig,
    pub(crate) dev: Device,
    pub(crate) emit_reward: AtomicBool,
}

impl Module for SchemaFlipWorldModel {
    fn visit_children(&self, _f: &mut dyn FnMut(&str, &dyn Module)) {}
}

impl WorldModel for SchemaFlipWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }

    fn device(&self) -> Device {
        self.dev
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        _context: &Tensor,
        _t: &Tensor,
        _tau: &Tensor,
        _action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        let (b, _, _, _) = x_t.dims4()?;
        let reward = if self.emit_reward.load(Ordering::Relaxed) {
            Some(Tensor::zeros_with([b, 1], x_t.dtype(), x_t.device())?)
        } else {
            None
        };
        let done_logits = Some(Tensor::zeros_with([b, 2], x_t.dtype(), x_t.device())?);
        Ok(VelocityOutput { velocity: Tensor::zeros_like(x_t)?, reward, done_logits, memory_out: None })
    }
}

#[test]
fn batched_engine_rejects_inconsistent_output_schema() {
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(true);
    let model = SchemaFlipWorldModel { cfg, dev: Device::Cpu, emit_reward: AtomicBool::new(true) };
    let mut engine = BatchedRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 2, 1).unwrap();
    let acts = [Action::Discrete(0), Action::Discrete(1)];

    let s1 = engine.step_batch(&acts).unwrap();
    assert!(s1.reward_tensor.is_some());
    assert!(s1.done_logits.is_some());
    assert_eq!(engine.state().step, 1);

    // Flip reward presence mid-stream -> must error without advancing state or corrupting slot_masks.
    engine.model().emit_reward.store(false, Ordering::Relaxed);
    assert!(engine.step_batch(&acts).is_err(), "expected schema flip to be rejected");
    assert_eq!(engine.state().step, 1, "failed schema flip must not mutate engine step");

    // Flipping back to the original schema continues cleanly.
    engine.model().emit_reward.store(true, Ordering::Relaxed);
    let s2 = engine.step_batch(&acts).unwrap();
    assert!(s2.reward_tensor.is_some());
    assert_eq!(s2.step, 2);
}
