//! Unit and GPU integration tests for batched [`WorldEvaluator`] rollouts (`eval_batch_size > 1`),
//! covering parity against single-stream [`RolloutEngine`] (`eval_batch_size == 1`), mixed
//! early/late-terminating dataset windows, non-finite isolation, determinism, recurrent
//! [`folo_world::SpatialMemoryCell`], [`LatentFlowWorldModel`], and GPU `ForwardPlans` execution.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    DEFAULT_EVAL_BATCH_SIZE, FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    TimeSchedule, VelocityOutput, WorldActionConfig, WorldEvalConfig, WorldEvalResult, WorldEvaluator,
    WorldModel, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, symlog_f32,
};

fn randomize_zero_init_layers(model: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for nt in model.named_parameters() {
        let vals = nt.1.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        if vals.iter().all(|&v| v == 0.0) {
            let init = Tensor::randn(nt.1.dims(), 0.0, 0.15, &mut rng)
                .to_dtype(nt.1.dtype())
                .unwrap()
                .to_device(nt.1.device())
                .unwrap();
            nt.1.copy_from(&init).unwrap();
        }
    }
}

fn make_flow_model(cfg: WorldModelConfig, seed: u64, dev: Device) -> FlowWorldModel {
    let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    randomize_zero_init_layers(&model, seed ^ 0xA5A5);
    if !dev.is_cpu() {
        model.to_device(dev).unwrap();
    }
    model.eval();
    model
}

fn make_latent_model(
    fcfg: WorldModelConfig,
    vcfg: WorldVaeConfig,
    seed: u64,
    dev: Device,
) -> LatentFlowWorldModel {
    let flow = FlowWorldModel::new(fcfg, &mut Rng::seed(seed)).unwrap();
    randomize_zero_init_layers(&flow, seed ^ 0xA5A5);
    let vae = WorldVae::new(vcfg, &mut Rng::seed(seed ^ 0x5A5A)).unwrap();
    randomize_zero_init_layers(&vae, seed ^ 0xC3C3);
    let mut model = LatentFlowWorldModel::new(flow, vae).unwrap();
    if !dev.is_cpu() {
        model.to_device(dev).unwrap();
    }
    model.eval();
    model
}

fn assert_opt_close(label: &str, a: Option<f32>, b: Option<f32>, tol: f32) {
    match (a, b) {
        (Some(va), Some(vb)) => {
            assert!(
                (va - vb).abs() <= tol,
                "{label} mismatch: single={va} vs batched={vb} (diff={}, tol={tol})",
                (va - vb).abs()
            );
        }
        (None, None) => {}
        _ => panic!("{label} presence mismatch: single={a:?} vs batched={b:?}"),
    }
}

fn assert_eval_close(label: &str, single: &WorldEvalResult, batched: &WorldEvalResult, tol: f32) {
    assert_eq!(single.episodes_evaluated, batched.episodes_evaluated, "{label}: episodes_evaluated mismatch");
    assert_opt_close(
        &format!("{label}.psnr_1step"),
        single.report.psnr_1step,
        batched.report.psnr_1step,
        tol,
    );
    assert!(
        (single.report.ssim_1step - batched.report.ssim_1step).abs() <= tol,
        "{label}.ssim_1step: {} vs {}",
        single.report.ssim_1step,
        batched.report.ssim_1step
    );
    assert_opt_close(
        &format!("{label}.copy_last_delta_psnr"),
        single.report.copy_last_delta_psnr,
        batched.report.copy_last_delta_psnr,
        tol,
    );
    assert!(
        (single.report.acs_acc - batched.report.acs_acc).abs() <= tol,
        "{label}.acs_acc: {} vs {}",
        single.report.acs_acc,
        batched.report.acs_acc
    );
    assert!(
        (single.report.acs_div - batched.report.acs_div).abs() <= tol,
        "{label}.acs_div: {} vs {}",
        single.report.acs_div,
        batched.report.acs_div
    );
    assert_opt_close(
        &format!("{label}.reward_mae"),
        single.report.reward_mae,
        batched.report.reward_mae,
        tol,
    );
    assert_opt_close(&format!("{label}.done_f1"), single.report.done_f1, batched.report.done_f1, tol);
    assert_opt_close(
        &format!("{label}.mean_centroid_err_px"),
        single.mean_centroid_err_px,
        batched.mean_centroid_err_px,
        tol,
    );
    assert_opt_close(
        &format!("{label}.entity_presence_recall"),
        single.entity_presence_recall,
        batched.entity_presence_recall,
        tol,
    );
    assert!(
        (single.mean_motion_delta_error - batched.mean_motion_delta_error).abs() <= tol,
        "{label}.mean_motion_delta_error: {} vs {}",
        single.mean_motion_delta_error,
        batched.mean_motion_delta_error
    );
    assert_eq!(single.report.rollout.len(), batched.report.rollout.len(), "{label}: horizon len mismatch");
    for (h_idx, (hs, hb)) in single.report.rollout.iter().zip(batched.report.rollout.iter()).enumerate() {
        assert_eq!(hs.horizon, hb.horizon);
        assert_opt_close(&format!("{label}.h{h_idx}.psnr"), hs.psnr, hb.psnr, tol);
        assert!((hs.ssim - hb.ssim).abs() <= tol, "{label}.h{h_idx}.ssim: {} vs {}", hs.ssim, hb.ssim);
        assert!((hs.mse - hb.mse).abs() <= tol, "{label}.h{h_idx}.mse: {} vs {}", hs.mse, hb.mse);
        assert!(
            (hs.delta_l1 - hb.delta_l1).abs() <= tol,
            "{label}.h{h_idx}.delta_l1: {} vs {}",
            hs.delta_l1,
            hb.delta_l1
        );
    }
}

fn synth_frame(size: u32, ep: usize, step: usize) -> Image {
    let (w, h) = (size as usize, size as usize);
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            data[i] = ((x * 7 + step * 19 + ep * 31) % 256) as u8;
            data[i + 1] = ((y * 11 + step * 13 + ep * 17) % 256) as u8;
            data[i + 2] = (((x + y) * 5 + step * 23 + ep * 41) % 256) as u8;
        }
    }
    Image { width: size, height: size, data }
}

/// Build a mixed-termination dataset with:
/// - ep0: early termination inside initial window (`term_t = 2`)
/// - ep1: too short (skipped by evaluator)
/// - ep2: never terminates
/// - ep3: late termination past initial window (`term_t = 9`, disjoint terminal probe)
/// - ep4: late termination with overlap (`term_t = 5`, probe `3..=5` overlapping `t = 3`)
/// - ep5: terminated during context prefix (`term_t = 0`)
/// - ep6: extra episode past `max_episodes = 5` (must never be evaluated)
fn make_mixed_dataset(size: u32) -> InMemoryWorldDataset {
    let mk_ep = |id: &str, ep_seed: usize, n_frames: usize, term_at: Option<usize>| -> InMemoryEpisode {
        let n_trans = n_frames - 1;
        let frames: Vec<Image> = (0..n_frames).map(|k| synth_frame(size, ep_seed, k)).collect();
        let actions_discrete: Vec<u32> = (0..n_trans).map(|t| ((ep_seed + t) % 9) as u32).collect();
        let mut rewards: Vec<f32> = (0..n_trans).map(|t| ((t as f32) * 0.25) - 0.5).collect();
        let mut dones = vec![DoneFlag::Running; n_trans];
        if let Some(t) = term_at {
            dones[t] = DoneFlag::Terminated;
            rewards[t] = 4.0;
        }
        InMemoryEpisode {
            id: id.into(),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        }
    };

    InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes: vec![
            mk_ep("ep0_early_term", 0, 8, Some(2)),
            mk_ep("ep1_too_short", 1, 3, None),
            mk_ep("ep2_running", 2, 10, None),
            mk_ep("ep3_late_disjoint", 3, 12, Some(9)),
            mk_ep("ep4_late_overlap", 4, 8, Some(5)),
            mk_ep("ep5_ctx_term", 5, 7, Some(0)),
            // Invalid short transitions on ep6 verify `max_episodes = 5` stops before touching ep6.
            InMemoryEpisode {
                id: "ep6_beyond_max".into(),
                frames: (0..8).map(|k| synth_frame(size, 6, k)).collect(),
                transitions: EpisodeTransitions {
                    actions_discrete: vec![0; 1],
                    actions_continuous: Vec::new(),
                    rewards: Some(vec![0.0; 1]),
                    dones: Some(vec![DoneFlag::Running; 1]),
                },
                meta_json: None,
            },
        ],
    }
}

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn eval_config_validation_and_legacy_serde() {
    let def = WorldEvalConfig::default();
    assert_eq!(def.eval_batch_size, DEFAULT_EVAL_BATCH_SIZE);
    assert!(def.validate().is_ok());

    let zero_err = def.clone().with_eval_batch_size(0).validate().unwrap_err();
    assert!(
        zero_err.to_string().contains("eval_batch_size"),
        "expected eval_batch_size validation error, got: {zero_err}"
    );
    assert!(def.clone().with_eval_batch_size(1).validate().is_ok());
    assert!(def.clone().with_eval_batch_size(8).validate().is_ok());

    // Legacy JSON without `eval_batch_size` deserializes cleanly to `DEFAULT_EVAL_BATCH_SIZE`.
    let legacy_json = r#"{
        "horizon": 6,
        "max_episodes": 3,
        "counterfactual_pairs": 2,
        "counterfactual_horizon": 2,
        "entity_color_tol": 30,
        "seed": 99
    }"#;
    let parsed: WorldEvalConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.eval_batch_size, DEFAULT_EVAL_BATCH_SIZE);
    assert_eq!(parsed.horizon, 6);
    assert_eq!(parsed.seed, 99);
    assert!(parsed.validate().is_ok());

    let explicit_json = r#"{"eval_batch_size": 2, "horizon": 4}"#;
    let parsed2: WorldEvalConfig = serde_json::from_str(explicit_json).unwrap();
    assert_eq!(parsed2.eval_batch_size, 2);
    assert!(parsed2.validate().is_ok());

    let bad_json = r#"{"eval_batch_size": 0}"#;
    let parsed_bad: WorldEvalConfig = serde_json::from_str(bad_json).unwrap();
    assert!(parsed_bad.validate().is_err());
}

#[test]
fn evaluate_env_batched_matches_single_stream_pixel_memory_and_determinism() {
    // 1. Discrete `arena` 32x32 with RewardDoneHead + CFG + cfg_rescale + Shifted schedule.
    let sample = SampleConfig::new(OdeSolver::Euler, 2)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.5)
        .with_schedule(TimeSchedule::Shifted(2.0));
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(true);
    let model = make_flow_model(cfg, 101, Device::Cpu);
    let mut engine = RolloutEngine::new(model, sample, 7).unwrap();

    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let base_eval = WorldEvalConfig {
        sample,
        horizon: 3,
        max_episodes: 5,         // Partial tail chunk for batch 4 (4 + 1) and batch 3 (3 + 2).
        counterfactual_pairs: 3, // Partial tail chunk for pairs_per_chunk=2 (2 + 1).
        counterfactual_horizon: 2,
        entity_color_tol: 36,
        seed: 77,
        eval_batch_size: 1,
    };

    let res_b1 = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg.clone(), &base_eval).unwrap();
    let res_b4 = WorldEvaluator::evaluate_env(
        &mut engine,
        "arena",
        env_cfg.clone(),
        &base_eval.clone().with_eval_batch_size(4),
    )
    .unwrap();
    let res_b3 = WorldEvaluator::evaluate_env(
        &mut engine,
        "arena",
        env_cfg.clone(),
        &base_eval.clone().with_eval_batch_size(3),
    )
    .unwrap();
    let res_b4_again = WorldEvaluator::evaluate_env(
        &mut engine,
        "arena",
        env_cfg,
        &base_eval.clone().with_eval_batch_size(4),
    )
    .unwrap();

    assert_eval_close("arena_b1_vs_b4", &res_b1, &res_b4, 1e-3);
    assert_eval_close("arena_b1_vs_b3", &res_b1, &res_b3, 1e-3);
    // Determinism: identical seed produces bit-exact metrics.
    assert_eval_close("arena_b4_determinism", &res_b4, &res_b4_again, 0.0);
    assert!(res_b4.report.fps > 0.0 && res_b4.report.step_ms > 0.0);

    // 2. Continuous `drive` 32x32 with recurrent `SpatialMemoryCell`, both stochastic and deterministic_init.
    let mem_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, WorldActionConfig::Continuous { dim: 2 })
            .with_memory_channels(8)
            .with_reward_done(true);
    let mem_sample = SampleConfig::new(OdeSolver::Euler, 1);
    let mem_model = make_flow_model(mem_cfg, 202, Device::Cpu);
    let mut mem_engine = RolloutEngine::new(mem_model, mem_sample, 9).unwrap();
    let drive_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(true) };

    for det_init in [false, true] {
        let ev = WorldEvalConfig {
            sample: mem_sample.with_deterministic_init(det_init),
            horizon: 3,
            max_episodes: 4,
            counterfactual_pairs: 2,
            counterfactual_horizon: 2,
            entity_color_tol: 36,
            seed: 55,
            eval_batch_size: 1,
        };
        let r1 = WorldEvaluator::evaluate_env(&mut mem_engine, "drive", drive_cfg.clone(), &ev).unwrap();
        let r4 = WorldEvaluator::evaluate_env(
            &mut mem_engine,
            "drive",
            drive_cfg.clone(),
            &ev.with_eval_batch_size(4),
        )
        .unwrap();
        assert_eval_close(&format!("drive_mem_det_{det_init}"), &r1, &r4, 1e-3);
    }
}

#[test]
fn evaluate_dataset_batched_matches_single_stream_mixed_terminations_and_windows() {
    let ds = make_mixed_dataset(32);
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let eval_b1 = WorldEvalConfig {
        sample,
        horizon: 3,
        max_episodes: 5, // 5 qualifying episodes (skips ep1, stops before ep6).
        counterfactual_pairs: 3,
        counterfactual_horizon: 1,
        entity_color_tol: 36,
        seed: 123,
        eval_batch_size: 1,
    };
    let eval_b4 = eval_b1.clone().with_eval_batch_size(4);

    // 1. Stateless with RewardDoneHead (exercises early-term, ctx-term, disjoint & overlapping terminal probes).
    let cfg_rd = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(true);
    let mut eng_rd = RolloutEngine::new(make_flow_model(cfg_rd, 301, Device::Cpu), sample, 1).unwrap();
    let r1 = WorldEvaluator::evaluate_dataset(&mut eng_rd, &ds, &eval_b1).unwrap();
    let r4 = WorldEvaluator::evaluate_dataset(&mut eng_rd, &ds, &eval_b4).unwrap();
    assert_eq!(r4.episodes_evaluated, 5);
    assert!(r4.report.reward_mae.is_some());
    assert!(r4.report.done_f1.is_some());
    assert_eval_close("dataset_stateless_rd", &r1, &r4, 1e-3);

    // 2. Recurrent SpatialMemoryCell with RewardDoneHead.
    let cfg_mem = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);
    let mut eng_mem = RolloutEngine::new(make_flow_model(cfg_mem, 302, Device::Cpu), sample, 1).unwrap();
    let rm1 = WorldEvaluator::evaluate_dataset(&mut eng_mem, &ds, &eval_b1).unwrap();
    let rm4 = WorldEvaluator::evaluate_dataset(&mut eng_mem, &ds, &eval_b4).unwrap();
    assert_eval_close("dataset_memory_rd", &rm1, &rm4, 1e-3);

    // 3. Plain model without RewardDoneHead (terminal probes skipped).
    let cfg_plain = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    let mut eng_plain = RolloutEngine::new(make_flow_model(cfg_plain, 303, Device::Cpu), sample, 1).unwrap();
    let rp1 = WorldEvaluator::evaluate_dataset(&mut eng_plain, &ds, &eval_b1).unwrap();
    let rp4 = WorldEvaluator::evaluate_dataset(&mut eng_plain, &ds, &eval_b4).unwrap();
    assert_eq!(rp4.report.reward_mae, None);
    assert_eq!(rp4.report.done_f1, None);
    assert_eval_close("dataset_plain", &rp1, &rp4, 1e-3);
}

#[test]
fn evaluate_batched_isolates_non_finite_branch_like_single_stream() {
    /// Batch-capable synthetic model that injects non-finite outputs on branch slots whose context
    /// encodes a specific red channel tag, verifying non-finite isolation matches `eval_batch_size = 1`.
    struct SelectiveNonFiniteModel {
        cfg: WorldModelConfig,
        bad_frame_tag: u8,
        bad_done_tag: u8,
    }
    impl Module for SelectiveNonFiniteModel {}
    impl WorldModel for SelectiveNonFiniteModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let (b, _, h, w) = x_t.dims4()?;
            let c_last = context.narrow(1, 3 * (self.cfg.context_len - 1), 3)?.to_vec::<f32>()?;
            let act = action.to_vec::<u32>()?;
            let stride = 3 * h * w;
            let mut vel = vec![0.0f32; b * stride];
            let mut rew = vec![0.0f32; b];
            let mut done = vec![0.0f32; b * 2];
            for slot in 0..b {
                let r_neg1 = c_last[slot * stride];
                let tag = ((r_neg1 + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                let a = act[slot];
                if tag == self.bad_frame_tag {
                    for v in &mut vel[slot * stride..(slot + 1) * stride] {
                        *v = f32::NAN;
                    }
                    rew[slot] = f32::NAN;
                } else {
                    let target = if a == 0 { -0.25f32 } else { 0.5f32 };
                    for v in &mut vel[slot * stride..(slot + 1) * stride] {
                        *v = target;
                    }
                    rew[slot] = symlog_f32(1.0);
                }
                if tag == self.bad_done_tag {
                    done[slot * 2] = 0.0;
                    done[slot * 2 + 1] = f32::NAN;
                } else {
                    done[slot * 2] = 2.0;
                    done[slot * 2 + 1] = -2.0;
                }
            }
            let velocity = Tensor::from_vec(vel, [b, 3, h, w])?.sub(x_t)?;
            let reward = Some(Tensor::from_vec(rew, [b, 1])?);
            let done_logits = Some(Tensor::from_vec(done, [b, 2])?);
            Ok(VelocityOutput { velocity, reward, done_logits, memory_out: None })
        }
    }

    let make_tag_ep = |id: &str, tag: u8| InMemoryEpisode {
        id: id.into(),
        frames: vec![Image::new(16, 16, [tag, 0, 0]); 6],
        transitions: EpisodeTransitions {
            actions_discrete: vec![0, 1, 0, 1, 0],
            actions_continuous: Vec::new(),
            rewards: Some(vec![1.0; 5]),
            dones: Some(vec![
                DoneFlag::Running,
                DoneFlag::Running,
                DoneFlag::Running,
                DoneFlag::Running,
                DoneFlag::Terminated,
            ]),
        },
        meta_json: None,
    };
    let ds = InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: vec![
            make_tag_ep("ok0", 10),
            make_tag_ep("bad_frame", 20),
            make_tag_ep("ok2", 30),
            make_tag_ep("bad_done", 40),
        ],
    };
    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(true);
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let mut eng = RolloutEngine::new(
        SelectiveNonFiniteModel { cfg: mcfg, bad_frame_tag: 20, bad_done_tag: 40 },
        sample,
        5,
    )
    .unwrap();
    let ev = WorldEvalConfig {
        sample,
        horizon: 2,
        max_episodes: 4,
        counterfactual_pairs: 4,
        counterfactual_horizon: 1,
        entity_color_tol: 36,
        seed: 13,
        eval_batch_size: 1,
    };
    let r1 = WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev).unwrap();
    let r4 = WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev.with_eval_batch_size(4)).unwrap();
    assert_eq!(r4.report.psnr_1step, None);
    assert_eq!(r4.report.reward_mae, None);
    assert_eq!(r4.report.done_f1, None);
    assert_eval_close("non_finite_mixed_batch", &r1, &r4, 1e-5);
}

#[test]
fn evaluate_latent_world_model_batched_matches_single_stream() {
    // 32x32 RGB -> 8x8x4 latent via WorldVae(d4, c4).
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let model = make_latent_model(fcfg, vcfg, 404, Device::Cpu);
    let mut engine = RolloutEngine::new(model, sample, 11).unwrap();

    // 1. Built-in environment `arena`.
    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 20, continuous: Some(false) };
    let ev = WorldEvalConfig {
        sample,
        horizon: 2,
        max_episodes: 4,
        counterfactual_pairs: 2,
        counterfactual_horizon: 2,
        entity_color_tol: 36,
        seed: 88,
        eval_batch_size: 1,
    };
    let e1 = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg.clone(), &ev).unwrap();
    let e4 = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg, &ev.clone().with_eval_batch_size(4))
        .unwrap();
    assert_eval_close("latent_env_arena", &e1, &e4, 1e-3);

    // 2. Mixed dataset (including latent-only terminal-aligned probes).
    let ds = make_mixed_dataset(32);
    let d1 = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev).unwrap();
    let d4 = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev.with_eval_batch_size(4)).unwrap();
    assert_eval_close("latent_dataset_mixed", &d1, &d4, 1e-3);
}

#[test]
fn evaluate_gpu_batched_parity_pixel_latent_and_memory() {
    let Some(dev) = gpu() else { return };

    // 1. GPU pixel-space FlowWorldModel with recurrent SpatialMemoryCell + RewardDoneHead.
    let sample =
        SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.25).with_schedule(TimeSchedule::Shifted(1.5));
    let fcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);
    let model = make_flow_model(fcfg, 505, dev);
    let mut engine = RolloutEngine::new(model, sample, 3).unwrap();

    let env_cfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = WorldEvalConfig {
        sample,
        horizon: 3,
        max_episodes: 5, // Exercises GPU tail-chunk padding (4 + 1 padded to 4) & plan reuse!
        counterfactual_pairs: 3, // Exercises GPU CF tail-chunk padding (2 + 1 pairs padded to 4 branches)!
        counterfactual_horizon: 2,
        entity_color_tol: 36,
        seed: 42,
        eval_batch_size: 1,
    };
    let g_env_1 = WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg.clone(), &ev).unwrap();
    let g_env_4 =
        WorldEvaluator::evaluate_env(&mut engine, "arena", env_cfg, &ev.clone().with_eval_batch_size(4))
            .unwrap();
    assert_eval_close("gpu_pixel_mem_env", &g_env_1, &g_env_4, 1e-2);
    assert!(g_env_4.report.fps > 0.0 && g_env_4.report.step_ms > 0.0);

    let ds = make_mixed_dataset(32);
    let g_ds_1 = WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev).unwrap();
    let g_ds_4 =
        WorldEvaluator::evaluate_dataset(&mut engine, &ds, &ev.clone().with_eval_batch_size(4)).unwrap();
    assert_eval_close("gpu_pixel_mem_dataset", &g_ds_1, &g_ds_4, 1e-2);

    // 2. GPU LatentFlowWorldModel (`evaluate_env` + `evaluate_dataset` with latent-only terminal probes).
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4);
    let lcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let lsample = SampleConfig::new(OdeSolver::Euler, 1);
    let lmodel = make_latent_model(lcfg, vcfg, 606, dev);
    let mut lengine = RolloutEngine::new(lmodel, lsample, 5).unwrap();
    let lev = WorldEvalConfig {
        sample: lsample,
        horizon: 2,
        max_episodes: 5,
        counterfactual_pairs: 2,
        counterfactual_horizon: 2,
        entity_color_tol: 36,
        seed: 71,
        eval_batch_size: 1,
    };
    let env_cfg2 = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 20, continuous: Some(false) };
    let lg_env_1 = WorldEvaluator::evaluate_env(&mut lengine, "arena", env_cfg2.clone(), &lev).unwrap();
    let lg_env_4 =
        WorldEvaluator::evaluate_env(&mut lengine, "arena", env_cfg2, &lev.clone().with_eval_batch_size(4))
            .unwrap();
    assert_eval_close("gpu_latent_env", &lg_env_1, &lg_env_4, 1e-2);

    let lg_ds_1 = WorldEvaluator::evaluate_dataset(&mut lengine, &ds, &lev).unwrap();
    let lg_ds_4 =
        WorldEvaluator::evaluate_dataset(&mut lengine, &ds, &lev.clone().with_eval_batch_size(4)).unwrap();
    assert_eval_close("gpu_latent_dataset", &lg_ds_1, &lg_ds_4, 1e-2);

    // 3. Ambient `with_autocast(true, ...)` parity + same-batch-size (`B = 4`) decode-mode switching
    //    between decoded initial rollouts (`decode_frames = true`) and latent-only terminal probes
    //    (`decode_frames = false`) on GPU.
    let all_late_ds = InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [32, 32],
        has_rewards: true,
        has_dones: true,
        episodes: (0..4)
            .map(|ep| {
                let n_frames = 10;
                let n_trans = n_frames - 1;
                let mut dones = vec![DoneFlag::Running; n_trans];
                dones[n_trans - 1] = DoneFlag::Terminated;
                InMemoryEpisode {
                    id: format!("late_{ep}"),
                    frames: (0..n_frames).map(|k| synth_frame(32, ep + 10, k)).collect(),
                    transitions: EpisodeTransitions {
                        actions_discrete: (0..n_trans).map(|t| ((ep + t) % 9) as u32).collect(),
                        actions_continuous: Vec::new(),
                        rewards: Some(vec![0.5; n_trans]),
                        dones: Some(dones),
                    },
                    meta_json: None,
                }
            })
            .collect(),
    };
    let late_ev = WorldEvalConfig { max_episodes: 4, counterfactual_pairs: 2, ..lev };
    let (ac_1, ac_4) = with_autocast(true, || {
        let r1 = WorldEvaluator::evaluate_dataset(&mut lengine, &all_late_ds, &late_ev).unwrap();
        let r4 = WorldEvaluator::evaluate_dataset(
            &mut lengine,
            &all_late_ds,
            &late_ev.clone().with_eval_batch_size(4),
        )
        .unwrap();
        (r1, r4)
    });
    assert_eval_close("gpu_latent_autocast_same_batch_decode_switch", &ac_1, &ac_4, 1e-2);

    // 4. GPU padded tail chunk (`5` episodes with `eval_batch_size = 4` -> chunk 2 has 1 active slot
    //    and 3 GPU padding slots feeding dummy `Discrete(0)`): verify `NaN` frame/reward/done outputs
    //    on inactive GPU padding slots neither abort evaluation nor poison metrics.
    struct DummySlotNanGpuModel {
        cfg: WorldModelConfig,
        anchor: Tensor,
    }
    impl Module for DummySlotNanGpuModel {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
            f("anchor", &self.anchor, folo_nn::TensorKind::Buffer);
        }
    }
    impl WorldModel for DummySlotNanGpuModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let (b, _, h, w) = x_t.dims4()?;
            let dev = x_t.device();
            let act_vals = action.to_vec::<u32>()?;
            let stride = 3 * h * w;
            let mut vel = vec![0.0f32; b * stride];
            let mut rew = vec![0.0f32; b];
            let mut done = vec![0.0f32; b * 2];
            for slot in 0..b {
                if act_vals[slot] == 0 {
                    // Inactive GPU dummy padding slot -> inject NaN everywhere.
                    for v in &mut vel[slot * stride..(slot + 1) * stride] {
                        *v = f32::NAN;
                    }
                    rew[slot] = f32::NAN;
                    done[slot * 2] = f32::NAN;
                    done[slot * 2 + 1] = f32::NAN;
                } else {
                    for v in &mut vel[slot * stride..(slot + 1) * stride] {
                        *v = 0.25;
                    }
                    rew[slot] = symlog_f32(1.0);
                    done[slot * 2] = -2.0;
                    done[slot * 2 + 1] = 2.0;
                }
            }
            let x1 = Tensor::from_vec(vel, [b, 3, h, w])?.to_device(dev)?;
            let velocity = x1.sub(x_t)?;
            let reward = Some(Tensor::from_vec(rew, [b, 1])?.to_device(dev)?);
            let done_logits = Some(Tensor::from_vec(done, [b, 2])?.to_device(dev)?);
            Ok(VelocityOutput { velocity, reward, done_logits, memory_out: None })
        }
    }

    let pad_ds = InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: vec!["dummy".into(), "active".into()] },
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: (0..5)
            .map(|ep| InMemoryEpisode {
                id: format!("pad_{ep}"),
                frames: (0..6).map(|k| synth_frame(16, ep, k)).collect(),
                transitions: EpisodeTransitions {
                    // Active episodes always take action 1; GPU padding slots take dummy action 0.
                    actions_discrete: vec![1; 5],
                    actions_continuous: Vec::new(),
                    rewards: Some(vec![1.0; 5]),
                    dones: Some(vec![
                        DoneFlag::Running,
                        DoneFlag::Running,
                        DoneFlag::Running,
                        DoneFlag::Running,
                        DoneFlag::Terminated,
                    ]),
                },
                meta_json: None,
            })
            .collect(),
    };
    let pad_mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(true);
    let pad_sample = SampleConfig::new(OdeSolver::Euler, 1);
    let mut pad_eng = RolloutEngine::new(
        DummySlotNanGpuModel { cfg: pad_mcfg, anchor: Tensor::zeros_with([1], DType::F32, dev).unwrap() },
        pad_sample,
        17,
    )
    .unwrap();
    let pad_ev = WorldEvalConfig {
        sample: pad_sample,
        horizon: 2,
        max_episodes: 5,
        counterfactual_pairs: 0,
        counterfactual_horizon: 1,
        entity_color_tol: 36,
        seed: 29,
        eval_batch_size: 1,
    };
    let pad_1 = WorldEvaluator::evaluate_dataset(&mut pad_eng, &pad_ds, &pad_ev).unwrap();
    let pad_4 =
        WorldEvaluator::evaluate_dataset(&mut pad_eng, &pad_ds, &pad_ev.with_eval_batch_size(4)).unwrap();
    assert!(pad_4.report.psnr_1step.is_some(), "GPU dummy NaN slots must not invalidate psnr_1step");
    assert!(pad_4.report.reward_mae.is_some(), "GPU dummy NaN slots must not invalidate reward_mae");
    assert!(pad_4.report.done_f1.is_some(), "GPU dummy NaN slots must not invalidate done_f1");
    assert_eval_close("gpu_padded_dummy_nan_isolation", &pad_1, &pad_4, 1e-4);
}
