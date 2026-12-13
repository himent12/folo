//! CPU & GPU parity tests for batched [`WorldEvaluator`] (`eval_batch_size > 1`) vs single-stream
//! [`RolloutEngine`] (`eval_batch_size == 1`), covering built-in envs, mixed-termination datasets,
//! non-finite isolation, recurrent memory, latent models, and GPU padding/autocast safety.

#[path = "common/mod.rs"]
mod common;

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::{DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    DEFAULT_EVAL_BATCH_SIZE, OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, VelocityOutput,
    WorldActionConfig, WorldEvalConfig, WorldEvalResult, WorldEvaluator, WorldModel, WorldModelConfig,
    WorldScale, symlog_f32,
};

use common::{discrete_space, gpu, make_flow, make_latent, synth_image, test_eval_cfg, tiny_cfg};

fn assert_opt_close(label: &str, a: Option<f32>, b: Option<f32>, tol: f32) {
    match (a, b) {
        (Some(va), Some(vb)) => assert!((va - vb).abs() <= tol, "{label}: {va} vs {vb} (tol={tol})"),
        (None, None) => {}
        _ => panic!("{label}: {a:?} vs {b:?}"),
    }
}

fn assert_eval_close(label: &str, s: &WorldEvalResult, b: &WorldEvalResult, tol: f32) {
    assert_eq!(s.episodes_evaluated, b.episodes_evaluated, "{label}");
    for (k, oa, ob) in [
        ("psnr", s.report.psnr_1step, b.report.psnr_1step),
        ("delta_psnr", s.report.copy_last_delta_psnr, b.report.copy_last_delta_psnr),
        ("rew_mae", s.report.reward_mae, b.report.reward_mae),
        ("done_f1", s.report.done_f1, b.report.done_f1),
        ("ent_err", s.mean_centroid_err_px, b.mean_centroid_err_px),
        ("ent_vis", s.entity_presence_recall, b.entity_presence_recall),
    ] {
        assert_opt_close(&format!("{label}.{k}"), oa, ob, tol);
    }
    assert!(
        (s.report.ssim_1step - b.report.ssim_1step).abs() <= tol
            && (s.report.acs_acc - b.report.acs_acc).abs() <= tol
            && (s.report.acs_div - b.report.acs_div).abs() <= tol
            && (s.mean_motion_delta_error - b.mean_motion_delta_error).abs() <= tol
            && s.report.rollout.len() == b.report.rollout.len()
    );
    for (hs, hb) in s.report.rollout.iter().zip(&b.report.rollout) {
        assert_opt_close(&format!("{label}.h{}.psnr", hs.horizon), hs.psnr, hb.psnr, tol);
        assert!(
            (hs.ssim - hb.ssim).abs() <= tol
                && (hs.mse - hb.mse).abs() <= tol
                && (hs.delta_l1 - hb.delta_l1).abs() <= tol
        );
    }
}

fn make_mixed_dataset(size: u32) -> InMemoryWorldDataset {
    let mk_ep = |id: &str, ep_seed: usize, n_frames: usize, term_at: Option<usize>| {
        let n_trans = n_frames - 1;
        let mut rews: Vec<f32> = (0..n_trans).map(|t| t as f32 * 0.25 - 0.5).collect();
        let mut dones = vec![DoneFlag::Running; n_trans];
        if let Some(t) = term_at {
            dones[t] = DoneFlag::Terminated;
            rews[t] = 4.0;
        }
        InMemoryEpisode {
            id: id.into(),
            frames: (0..n_frames).map(|k| synth_image(size, size, (ep_seed * 17 + k) as u8)).collect(),
            transitions: EpisodeTransitions {
                actions_discrete: (0..n_trans).map(|t| ((ep_seed + t) % 9) as u32).collect(),
                actions_continuous: Vec::new(),
                rewards: Some(rews),
                dones: Some(dones),
            },
            meta_json: None,
        }
    };
    let mut bad_ep6 = mk_ep("ep6_beyond_max", 6, 8, None);
    bad_ep6.transitions.actions_discrete.truncate(1);
    InMemoryWorldDataset {
        split: Split::Val,
        action_space: discrete_space(9),
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes: vec![
            mk_ep("ep0_early", 0, 8, Some(2)),
            mk_ep("ep1_short", 1, 3, None),
            mk_ep("ep2_run", 2, 10, None),
            mk_ep("ep3_late_disjoint", 3, 12, Some(9)),
            mk_ep("ep4_late_overlap", 4, 8, Some(5)),
            mk_ep("ep5_ctx_term", 5, 7, Some(0)),
            bad_ep6,
        ],
    }
}

#[test]
fn eval_config_validation_and_cpu_batched_parity() {
    let def = WorldEvalConfig::default();
    assert!(
        def.eval_batch_size == DEFAULT_EVAL_BATCH_SIZE && def.with_eval_batch_size(0).validate().is_err()
    );
    let legacy: WorldEvalConfig =
        serde_json::from_str(r#"{"horizon":6,"max_episodes":3,"seed":99}"#).unwrap();
    assert_eq!((legacy.eval_batch_size, legacy.horizon, legacy.seed), (DEFAULT_EVAL_BATCH_SIZE, 6, 99));

    // Built-in env parity (discrete arena + CFG/rescale/shifted + determinism, continuous drive + memory + det_init).
    let sc = SampleConfig::new(OdeSolver::Euler, 2)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.5)
        .with_schedule(TimeSchedule::Shifted(2.0));
    let mut eng =
        RolloutEngine::new(make_flow(tiny_cfg(32, 2, 9).with_reward_done(true), 101, Device::Cpu), sc, 7)
            .unwrap();
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 77);
    let r1 = WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev).unwrap();
    let r4 =
        WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev.clone().with_eval_batch_size(4))
            .unwrap();
    let r3 =
        WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev.clone().with_eval_batch_size(3))
            .unwrap();
    let r4b =
        WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg, &ev.clone().with_eval_batch_size(4)).unwrap();
    assert_eval_close("arena b4", &r1, &r4, 1e-3);
    assert_eval_close("arena b3", &r1, &r3, 1e-3);
    assert_eval_close("arena det", &r4, &r4b, 0.0);

    let m_cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, WorldActionConfig::Continuous { dim: 2 })
            .with_memory_channels(8)
            .with_reward_done(true);
    let mut mem_eng =
        RolloutEngine::new(make_flow(m_cfg, 202, Device::Cpu), SampleConfig::new(OdeSolver::Euler, 1), 9)
            .unwrap();
    let dcfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(true) };
    for det in [false, true] {
        let e = test_eval_cfg(
            SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(det),
            3,
            4,
            2,
            2,
            55,
        );
        assert_eval_close(
            &format!("drive det={det}"),
            &WorldEvaluator::evaluate_env(&mut mem_eng, "drive", dcfg.clone(), &e).unwrap(),
            &WorldEvaluator::evaluate_env(&mut mem_eng, "drive", dcfg.clone(), &e.with_eval_batch_size(4))
                .unwrap(),
            1e-3,
        );
    }

    // Mixed dataset parity across stateless+rd, memory+rd, plain, and LatentFlowWorldModel.
    let ds = make_mixed_dataset(32);
    let ds_ev = test_eval_cfg(SampleConfig::new(OdeSolver::Euler, 1), 3, 5, 3, 1, 123);
    for (tag, cfg) in [
        ("stateless_rd", tiny_cfg(32, 2, 9).with_reward_done(true)),
        ("memory_rd", tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true)),
        ("plain", tiny_cfg(32, 2, 9)),
    ] {
        let mut e = RolloutEngine::new(make_flow(cfg, 301, Device::Cpu), ds_ev.sample, 1).unwrap();
        let a = WorldEvaluator::evaluate_dataset(&mut e, &ds, &ds_ev).unwrap();
        let b =
            WorldEvaluator::evaluate_dataset(&mut e, &ds, &ds_ev.clone().with_eval_batch_size(4)).unwrap();
        assert_eq!(b.episodes_evaluated, 5);
        assert_eval_close(tag, &a, &b, 1e-3);
    }

    let mut l_eng = RolloutEngine::new(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 404, Device::Cpu),
        ds_ev.sample,
        11,
    )
    .unwrap();
    let lev = test_eval_cfg(ds_ev.sample, 2, 4, 2, 2, 88);
    let ecfg2 = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 20, continuous: Some(false) };
    assert_eval_close(
        "latent env",
        &WorldEvaluator::evaluate_env(&mut l_eng, "arena", ecfg2.clone(), &lev).unwrap(),
        &WorldEvaluator::evaluate_env(&mut l_eng, "arena", ecfg2, &lev.clone().with_eval_batch_size(4))
            .unwrap(),
        1e-3,
    );
    assert_eval_close(
        "latent ds",
        &WorldEvaluator::evaluate_dataset(&mut l_eng, &ds, &lev).unwrap(),
        &WorldEvaluator::evaluate_dataset(&mut l_eng, &ds, &lev.with_eval_batch_size(4)).unwrap(),
        1e-3,
    );
}

#[test]
fn evaluate_batched_isolates_non_finite_branches() {
    struct SelectiveNanModel {
        cfg: WorldModelConfig,
        bad_frame: u8,
        bad_done: u8,
    }
    impl Module for SelectiveNanModel {}
    impl WorldModel for SelectiveNanModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            ctx: &Tensor,
            _: &Tensor,
            _: &Tensor,
            act: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let (b, _, h, w) = x.dims4()?;
            let c_last = ctx.narrow(1, 3 * (self.cfg.context_len - 1), 3)?.to_vec::<f32>()?;
            let (acts, stride) = (act.to_vec::<u32>()?, 3 * h * w);
            let (mut vel, mut rew, mut done) =
                (vec![0.0f32; b * stride], vec![0.0f32; b], vec![0.0f32; b * 2]);
            for s in 0..b {
                let tag = ((c_last[s * stride] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                if tag == self.bad_frame {
                    vel[s * stride..(s + 1) * stride].fill(f32::NAN);
                    rew[s] = f32::NAN;
                } else {
                    vel[s * stride..(s + 1) * stride].fill(if acts[s] == 0 { -0.25 } else { 0.5 });
                    rew[s] = symlog_f32(1.0);
                }
                if tag == self.bad_done {
                    done[s * 2 + 1] = f32::NAN;
                } else {
                    done[s * 2] = 2.0;
                    done[s * 2 + 1] = -2.0;
                }
            }
            Ok(VelocityOutput {
                velocity: Tensor::from_vec(vel, [b, 3, h, w])?.sub(x)?,
                reward: Some(Tensor::from_vec(rew, [b, 1])?),
                done_logits: Some(Tensor::from_vec(done, [b, 2])?),
                memory_out: None,
            })
        }
    }
    let mk_ep = |id: &str, tag: u8| InMemoryEpisode {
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
        action_space: discrete_space(2),
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: vec![mk_ep("ok0", 10), mk_ep("bad_f", 20), mk_ep("ok2", 30), mk_ep("bad_d", 40)],
    };
    let sc = SampleConfig::new(OdeSolver::Euler, 1);
    let mut eng = RolloutEngine::new(
        SelectiveNanModel { cfg: tiny_cfg(16, 2, 2).with_reward_done(true), bad_frame: 20, bad_done: 40 },
        sc,
        5,
    )
    .unwrap();
    let ev = test_eval_cfg(sc, 2, 4, 4, 1, 13);
    let (r1, r4) = (
        WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev).unwrap(),
        WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev.with_eval_batch_size(4)).unwrap(),
    );
    assert!(r4.report.psnr_1step.is_none() && r4.report.reward_mae.is_none() && r4.report.done_f1.is_none());
    assert_eval_close("non_finite", &r1, &r4, 1e-5);
}

#[test]
fn evaluate_gpu_batched_parity_pixel_latent_autocast_and_padding() {
    let Some(dev) = gpu() else { return };
    let ds = make_mixed_dataset(32);

    let sc =
        SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.25).with_schedule(TimeSchedule::Shifted(1.5));
    let mut eng = RolloutEngine::new(
        make_flow(tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true), 505, dev),
        sc,
        3,
    )
    .unwrap();
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 42);
    assert_eval_close(
        "gpu env",
        &WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev).unwrap(),
        &WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg, &ev.clone().with_eval_batch_size(4)).unwrap(),
        1e-2,
    );
    assert_eval_close(
        "gpu ds",
        &WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev).unwrap(),
        &WorldEvaluator::evaluate_dataset(&mut eng, &ds, &ev.with_eval_batch_size(4)).unwrap(),
        1e-2,
    );

    // GPU LatentFlowWorldModel + ambient with_autocast(true).
    let lsc = SampleConfig::new(OdeSolver::Euler, 1);
    let mut leng = RolloutEngine::new(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 606, dev),
        lsc,
        5,
    )
    .unwrap();
    let lev = test_eval_cfg(lsc, 2, 4, 2, 2, 71);
    let (ac1, ac4) = with_autocast(true, || {
        (
            WorldEvaluator::evaluate_dataset(&mut leng, &ds, &lev).unwrap(),
            WorldEvaluator::evaluate_dataset(&mut leng, &ds, &lev.clone().with_eval_batch_size(4)).unwrap(),
        )
    });
    assert_eval_close("gpu latent autocast", &ac1, &ac4, 1e-2);

    // GPU dummy padding slots emitting NaN must not poison active episodes in tail chunk (5 eps, B=4).
    struct DummyNanGpu {
        cfg: WorldModelConfig,
        anchor: Tensor,
    }
    impl Module for DummyNanGpu {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
            f("anchor", &self.anchor, folo_nn::TensorKind::Buffer);
        }
    }
    impl WorldModel for DummyNanGpu {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            act: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let (b, _, h, w) = x.dims4()?;
            let (dev, acts, stride) = (x.device(), act.to_vec::<u32>()?, 3 * h * w);
            let (mut vel, mut rew, mut done) =
                (vec![0.25f32; b * stride], vec![symlog_f32(1.0); b], vec![0.0f32; b * 2]);
            for s in 0..b {
                if acts[s] == 0 {
                    vel[s * stride..(s + 1) * stride].fill(f32::NAN);
                    rew[s] = f32::NAN;
                    done[s * 2] = f32::NAN;
                    done[s * 2 + 1] = f32::NAN;
                } else {
                    done[s * 2] = -2.0;
                    done[s * 2 + 1] = 2.0;
                }
            }
            Ok(VelocityOutput {
                velocity: Tensor::from_vec(vel, [b, 3, h, w])?.to_device(dev)?.sub(x)?,
                reward: Some(Tensor::from_vec(rew, [b, 1])?.to_device(dev)?),
                done_logits: Some(Tensor::from_vec(done, [b, 2])?.to_device(dev)?),
                memory_out: None,
            })
        }
    }
    let pad_ds = InMemoryWorldDataset {
        split: Split::Val,
        action_space: discrete_space(2),
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: (0..5)
            .map(|ep| InMemoryEpisode {
                id: format!("pad_{ep}"),
                frames: (0..6).map(|k| synth_image(16, 16, (ep * 7 + k) as u8)).collect(),
                transitions: EpisodeTransitions {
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
    let mut peng = RolloutEngine::new(
        DummyNanGpu {
            cfg: tiny_cfg(16, 2, 2).with_reward_done(true),
            anchor: Tensor::zeros_with([1], DType::F32, dev).unwrap(),
        },
        lsc,
        17,
    )
    .unwrap();
    let pev = test_eval_cfg(lsc, 2, 5, 0, 1, 29);
    let (p1, p4) = (
        WorldEvaluator::evaluate_dataset(&mut peng, &pad_ds, &pev).unwrap(),
        WorldEvaluator::evaluate_dataset(&mut peng, &pad_ds, &pev.with_eval_batch_size(4)).unwrap(),
    );
    assert!(p4.report.psnr_1step.is_some() && p4.report.reward_mae.is_some() && p4.report.done_f1.is_some());
    assert_eval_close("gpu pad nan isolation", &p1, &p4, 1e-4);
}
