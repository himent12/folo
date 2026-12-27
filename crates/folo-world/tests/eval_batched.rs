//! CPU & GPU parity tests for batched [`WorldEvaluator`] (`eval_batch_size > 1`) vs single-stream
//! [`RolloutEngine`] (`eval_batch_size == 1`), covering built-in envs, mixed-termination datasets,
//! non-finite isolation, recurrent memory, latent models, and GPU padding/autocast safety.

#[path = "common/mod.rs"]
mod common;

use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::{DoneFlag, EnvConfig, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    DEFAULT_EVAL_BATCH_SIZE, OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, VelocityOutput,
    WorldEvalConfig, WorldEvalResult, WorldEvaluator, WorldModel, WorldModelConfig, symlog_f32,
};

use common::{
    FnWorldModel, build_dataset, build_episode, discrete_space, gpu, make_flow, make_latent, rollout_e,
    synth_image, test_eval_cfg, tiny_cfg, tiny_cont_cfg,
};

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

#[track_caller]
fn check_env_pair<W: WorldModel>(
    label: &str,
    eng: &mut RolloutEngine<W>,
    env: &str,
    ecfg: &EnvConfig,
    ev: &WorldEvalConfig,
    tol: f32,
) {
    let a = WorldEvaluator::evaluate_env(eng, env, ecfg.clone(), ev).unwrap();
    let b =
        WorldEvaluator::evaluate_env(eng, env, ecfg.clone(), &ev.clone().with_eval_batch_size(4)).unwrap();
    assert_eval_close(label, &a, &b, tol);
}

#[track_caller]
fn check_ds_pair<W: WorldModel>(
    label: &str,
    eng: &mut RolloutEngine<W>,
    ds: &InMemoryWorldDataset,
    ev: &WorldEvalConfig,
    tol: f32,
) -> (WorldEvalResult, WorldEvalResult) {
    let a = WorldEvaluator::evaluate_dataset(eng, ds, ev).unwrap();
    let b = WorldEvaluator::evaluate_dataset(eng, ds, &ev.clone().with_eval_batch_size(4)).unwrap();
    assert_eval_close(label, &a, &b, tol);
    (a, b)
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
        build_episode(
            id,
            (0..n_frames).map(|k| synth_image(size, size, (ep_seed * 17 + k) as u8)).collect(),
            (0..n_trans).map(|t| ((ep_seed + t) % 9) as u32).collect(),
            Some(rews),
            Some(dones),
        )
    };
    let mut bad_ep6 = mk_ep("ep6_beyond_max", 6, 8, None);
    bad_ep6.transitions.actions_discrete.truncate(1);
    build_dataset(
        Split::Val,
        discrete_space(9),
        size,
        vec![
            mk_ep("ep0_early", 0, 8, Some(2)),
            mk_ep("ep1_short", 1, 3, None),
            mk_ep("ep2_run", 2, 10, None),
            mk_ep("ep3_late_disjoint", 3, 12, Some(9)),
            mk_ep("ep4_late_overlap", 4, 8, Some(5)),
            mk_ep("ep5_ctx_term", 5, 7, Some(0)),
            bad_ep6,
        ],
    )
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

    let sc = SampleConfig::new(OdeSolver::Euler, 2)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.5)
        .with_schedule(TimeSchedule::Shifted(2.0));
    let mut eng = rollout_e(make_flow(tiny_cfg(32, 2, 9).with_reward_done(true), 101, Device::Cpu), sc, 7);
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 77);
    let r1 = WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev).unwrap();
    assert_eq!((eng.state().step, eng.state().rng_counter), (2, 2));
    let mut eval_b = |bs| {
        WorldEvaluator::evaluate_env(&mut eng, "arena", ecfg.clone(), &ev.clone().with_eval_batch_size(bs))
            .unwrap()
    };
    let (r4, r3, r4b) = (eval_b(4), eval_b(3), eval_b(4));
    assert_eval_close("arena b4", &r1, &r4, 1e-3);
    assert_eval_close("arena b3", &r1, &r3, 1e-3);
    assert_eval_close("arena det", &r4, &r4b, 0.0);

    let m_cfg = tiny_cont_cfg(32, 2, 2).with_memory_channels(8).with_reward_done(true);
    let mut mem_eng =
        rollout_e(make_flow(m_cfg, 202, Device::Cpu), SampleConfig::new(OdeSolver::Euler, 1), 9);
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
        check_env_pair(&format!("drive det={det}"), &mut mem_eng, "drive", &dcfg, &e, 1e-3);
    }

    let ds = make_mixed_dataset(32);
    let ds_ev = test_eval_cfg(SampleConfig::new(OdeSolver::Euler, 1), 3, 5, 3, 1, 123);
    for (tag, cfg) in [
        ("stateless_rd", tiny_cfg(32, 2, 9).with_reward_done(true)),
        ("memory_rd", tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true)),
        ("plain", tiny_cfg(32, 2, 9)),
    ] {
        let mut e = rollout_e(make_flow(cfg, 301, Device::Cpu), ds_ev.sample, 1);
        let (_, b) = check_ds_pair(tag, &mut e, &ds, &ds_ev, 1e-3);
        assert_eq!(b.episodes_evaluated, 5);
    }

    let mut l_eng = rollout_e(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 404, Device::Cpu),
        ds_ev.sample,
        11,
    );
    let lev = test_eval_cfg(ds_ev.sample, 2, 4, 2, 2, 88);
    let ecfg2 = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 20, continuous: Some(false) };
    check_env_pair("latent env", &mut l_eng, "arena", &ecfg2, &lev, 1e-3);
    check_ds_pair("latent ds", &mut l_eng, &ds, &lev, 1e-3);
}

fn iso_ds(eps: Vec<InMemoryEpisode>) -> InMemoryWorldDataset {
    build_dataset(Split::Val, discrete_space(2), 16, eps)
}

fn iso_ep(id: impl Into<String>, frames: Vec<Image>, actions: Vec<u32>) -> InMemoryEpisode {
    let mut dones = vec![DoneFlag::Running; 5];
    dones[4] = DoneFlag::Terminated;
    build_episode(id, frames, actions, Some(vec![1.0; 5]), Some(dones))
}

#[test]
fn evaluate_batched_isolates_non_finite_branches() {
    let (bad_frame, bad_done) = (20, 40);
    let cfg = tiny_cfg(16, 2, 2).with_reward_done(true);
    let context_len = cfg.context_len;
    let model = FnWorldModel::new(cfg, move |x, ctx, _, _, act| {
        let (b, _, h, w) = x.dims4()?;
        let c_last = ctx.narrow(1, 3 * (context_len - 1), 3)?.to_vec::<f32>()?;
        let (acts, stride) = (act.to_vec::<u32>()?, 3 * h * w);
        let (mut vel, mut rew, mut done) = (vec![0.0f32; b * stride], vec![0.0f32; b], vec![0.0f32; b * 2]);
        for s in 0..b {
            let tag = ((c_last[s * stride] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            if tag == bad_frame {
                vel[s * stride..(s + 1) * stride].fill(f32::NAN);
                rew[s] = f32::NAN;
            } else {
                vel[s * stride..(s + 1) * stride].fill(if acts[s] == 0 { -0.25 } else { 0.5 });
                rew[s] = symlog_f32(1.0);
            }
            if tag == bad_done {
                done[s * 2 + 1] = f32::NAN;
            } else {
                (done[s * 2], done[s * 2 + 1]) = (2.0, -2.0);
            }
        }
        Ok(VelocityOutput {
            velocity: Tensor::from_vec(vel, [b, 3, h, w])?.sub(x)?,
            reward: Some(Tensor::from_vec(rew, [b, 1])?),
            done_logits: Some(Tensor::from_vec(done, [b, 2])?),
            memory_out: None,
        })
    });
    let ds = iso_ds(
        [("ok0", 10), ("bad_f", 20), ("ok2", 30), ("bad_d", 40)]
            .into_iter()
            .map(|(id, tag)| iso_ep(id, vec![Image::new(16, 16, [tag, 0, 0]); 6], vec![0, 1, 0, 1, 0]))
            .collect(),
    );
    let sc = SampleConfig::new(OdeSolver::Euler, 1);
    let mut eng = rollout_e(model, sc, 5);
    let (_, r4) = check_ds_pair("non_finite", &mut eng, &ds, &test_eval_cfg(sc, 2, 4, 4, 1, 13), 1e-5);
    assert!(r4.report.psnr_1step.is_none() && r4.report.reward_mae.is_none() && r4.report.done_f1.is_none());
}

#[test]
fn evaluate_gpu_batched_parity_pixel_latent_autocast_and_padding() {
    let Some(dev) = gpu() else { return };
    let ds = make_mixed_dataset(32);

    let sc =
        SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.25).with_schedule(TimeSchedule::Shifted(1.5));
    let mut eng = rollout_e(
        make_flow(tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true), 505, dev),
        sc,
        3,
    );
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 42);
    check_env_pair("gpu env", &mut eng, "arena", &ecfg, &ev, 1e-2);
    check_ds_pair("gpu ds", &mut eng, &ds, &ev, 1e-2);

    let lsc = SampleConfig::new(OdeSolver::Euler, 1);
    let mut leng = rollout_e(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 606, dev),
        lsc,
        5,
    );
    let lev = test_eval_cfg(lsc, 2, 4, 2, 2, 71);
    with_autocast(true, || check_ds_pair("gpu latent autocast", &mut leng, &ds, &lev, 1e-2));

    // GPU dummy padding slots emitting NaN must not poison active episodes in tail chunk (5 eps, B=4).
    struct DummyNanGpu(WorldModelConfig, Tensor);
    impl Module for DummyNanGpu {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, folo_nn::TensorKind)) {
            f("anchor", &self.1, folo_nn::TensorKind::Buffer);
        }
    }
    impl WorldModel for DummyNanGpu {
        fn config(&self) -> &WorldModelConfig {
            &self.0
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
            for (s, &a) in acts.iter().enumerate().take(b) {
                if a == 0 {
                    vel[s * stride..(s + 1) * stride].fill(f32::NAN);
                    (rew[s], done[s * 2], done[s * 2 + 1]) = (f32::NAN, f32::NAN, f32::NAN);
                } else {
                    (done[s * 2], done[s * 2 + 1]) = (-2.0, 2.0);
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
    let pad_ds = iso_ds(
        (0..5)
            .map(|ep| {
                iso_ep(
                    format!("pad_{ep}"),
                    (0..6).map(|k| synth_image(16, 16, (ep * 7 + k) as u8)).collect(),
                    vec![1; 5],
                )
            })
            .collect(),
    );
    let mut peng = rollout_e(
        DummyNanGpu(
            tiny_cfg(16, 2, 2).with_reward_done(true),
            Tensor::zeros_with([1], DType::F32, dev).unwrap(),
        ),
        lsc,
        17,
    );
    let (_, p4) =
        check_ds_pair("gpu pad nan isolation", &mut peng, &pad_ds, &test_eval_cfg(lsc, 2, 5, 0, 1, 29), 1e-4);
    assert!(p4.report.psnr_1step.is_some() && p4.report.reward_mae.is_some() && p4.report.done_f1.is_some());
}
