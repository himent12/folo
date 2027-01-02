//! CPU & GPU parity tests for batched [`WorldEvaluator`] (`eval_batch_size > 1`) vs single-stream
//! [`RolloutEngine`] (`eval_batch_size == 1`), covering built-in envs, mixed-termination datasets,
//! non-finite isolation, recurrent memory, latent models, and GPU padding/autocast safety.

#[path = "common/mod.rs"]
mod common;

use folo_core::{Device, with_autocast};
use folo_data::world::{DoneFlag, EnvConfig, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_world::{
    DEFAULT_EVAL_BATCH_SIZE, RolloutEngine, TimeSchedule, WorldEvalConfig, WorldEvalResult, WorldEvaluator,
    WorldModel, symlog_f32,
};

use common::{
    FnMemWorldModel, FnWorldModel, build_dataset, build_episode, discrete_space, euler, gpu, make_flow,
    make_latent, rollout_e, step_world_velocity, synth_image, test_eval_cfg, tiny_cfg, tiny_cont_cfg,
};

fn assert_opt_close(label: &str, a: Option<f32>, b: Option<f32>, tol: f32) {
    match (a, b) {
        (Some(va), Some(vb)) => assert!((va - vb).abs() <= tol, "{label}: {va} vs {vb}"),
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
    ] {
        assert_opt_close(&format!("{label}.{k}"), oa, ob, tol);
    }
    assert!(
        (s.report.ssim_1step - b.report.ssim_1step).abs() <= tol
            && (s.report.acs_acc - b.report.acs_acc).abs() <= tol
            && (s.mean_motion_delta_error - b.mean_motion_delta_error).abs() <= tol
            && s.report.rollout.len() == b.report.rollout.len()
    );
    for (hs, hb) in s.report.rollout.iter().zip(&b.report.rollout) {
        assert_opt_close(&format!("{label}.h{}", hs.horizon), hs.psnr, hb.psnr, tol);
        assert!((hs.ssim - hb.ssim).abs() <= tol && (hs.mse - hb.mse).abs() <= tol);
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
    assert_eval_close(
        label,
        &WorldEvaluator::evaluate_env(eng, env, ecfg.clone(), ev).unwrap(),
        &WorldEvaluator::evaluate_env(eng, env, ecfg.clone(), &ev.clone().with_eval_batch_size(4)).unwrap(),
        tol,
    );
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
            (dones[t], rews[t]) = (DoneFlag::Terminated, 4.0);
        }
        build_episode(
            id,
            (0..n_frames).map(|k| synth_image(size, size, (ep_seed * 17 + k) as u8)).collect(),
            (0..n_trans).map(|t| ((ep_seed + t) % 9) as u32).collect(),
            Some(rews),
            Some(dones),
        )
    };
    build_dataset(
        Split::Val,
        discrete_space(9),
        size,
        vec![
            mk_ep("ep0_early", 0, 8, Some(2)),
            mk_ep("ep1_short", 1, 3, None),
            mk_ep("ep2_run", 2, 10, None),
            mk_ep("ep3_late", 3, 12, Some(9)),
            mk_ep("ep4_overlap", 4, 8, Some(5)),
            mk_ep("ep5_ctx", 5, 7, Some(0)),
        ],
    )
}

fn iso_ep(id: impl Into<String>, frames: Vec<Image>, actions: Vec<u32>) -> InMemoryEpisode {
    let mut dones = vec![DoneFlag::Running; 5];
    dones[4] = DoneFlag::Terminated;
    build_episode(id, frames, actions, Some(vec![1.0; 5]), Some(dones))
}

#[test]
fn eval_batched_cpu_parity_and_non_finite_isolation() {
    let def = WorldEvalConfig::default();
    assert!(
        def.eval_batch_size == DEFAULT_EVAL_BATCH_SIZE && def.with_eval_batch_size(0).validate().is_err()
    );

    let sc = euler(2).with_cfg_scale(1.5).with_cfg_rescale(0.5).with_schedule(TimeSchedule::Shifted(2.0));
    let mut eng = rollout_e(make_flow(tiny_cfg(32, 2, 9).with_reward_done(true), 101, Device::Cpu), sc, 7);
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 77);
    check_env_pair("arena b4", &mut eng, "arena", &ecfg, &ev, 1e-3);

    let mut mem_eng = rollout_e(
        make_flow(tiny_cont_cfg(32, 2, 2).with_memory_channels(8).with_reward_done(true), 202, Device::Cpu),
        euler(1),
        9,
    );
    let dcfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(true) };
    check_env_pair(
        "drive det",
        &mut mem_eng,
        "drive",
        &dcfg,
        &test_eval_cfg(euler(1).with_deterministic_init(true), 3, 4, 2, 2, 55),
        1e-3,
    );

    let ds = make_mixed_dataset(32);
    let ds_ev = test_eval_cfg(euler(1), 3, 5, 3, 1, 123);
    for (tag, cfg) in [
        ("memory_rd", tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true)),
        ("plain", tiny_cfg(32, 2, 9)),
    ] {
        let mut e = rollout_e(make_flow(cfg, 301, Device::Cpu), ds_ev.sample, 1);
        assert_eq!(check_ds_pair(tag, &mut e, &ds, &ds_ev, 1e-3).1.episodes_evaluated, 5);
    }

    let mut l_eng = rollout_e(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 404, Device::Cpu),
        ds_ev.sample,
        11,
    );
    check_ds_pair("latent ds", &mut l_eng, &ds, &test_eval_cfg(ds_ev.sample, 2, 4, 2, 2, 88), 1e-3);

    // Non-finite branch isolation.
    let model = FnWorldModel::new(tiny_cfg(16, 2, 2).with_reward_done(true), |x, ctx, _, _, act| {
        let (b, _, h, w) = x.dims4()?;
        let (c_last, acts, stride) = (ctx.narrow(1, 3, 3)?.to_vec::<f32>()?, act.to_vec::<u32>()?, 3 * h * w);
        let (mut vel, mut rew, mut done) = (vec![0.0f32; b * stride], vec![0.0f32; b], vec![0.0f32; b * 2]);
        for s in 0..b {
            let tag = ((c_last[s * stride] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            if tag == 20 {
                vel[s * stride..(s + 1) * stride].fill(f32::NAN);
                rew[s] = f32::NAN;
            } else {
                vel[s * stride..(s + 1) * stride].fill(if acts[s] == 0 { -0.25 } else { 0.5 });
                rew[s] = symlog_f32(1.0);
            }
            if tag == 40 {
                done[s * 2 + 1] = f32::NAN;
            } else {
                (done[s * 2], done[s * 2 + 1]) = (2.0, -2.0);
            }
        }
        step_world_velocity(x, [b, 3, h, w], vel, Some(rew), Some(done))
    });
    let iso = build_dataset(
        Split::Val,
        discrete_space(2),
        16,
        [("ok0", 10), ("bad_f", 20), ("ok2", 30), ("bad_d", 40)]
            .into_iter()
            .map(|(id, tag)| iso_ep(id, vec![Image::new(16, 16, [tag, 0, 0]); 6], vec![0, 1, 0, 1, 0]))
            .collect(),
    );
    let (_, r4) = check_ds_pair(
        "non_finite",
        &mut rollout_e(model, euler(1), 5),
        &iso,
        &test_eval_cfg(euler(1), 2, 4, 4, 1, 13),
        1e-5,
    );
    assert!(r4.report.psnr_1step.is_none() && r4.report.reward_mae.is_none() && r4.report.done_f1.is_none());
}

#[test]
fn evaluate_gpu_batched_parity_pixel_latent_autocast_and_padding() {
    let Some(dev) = gpu() else { return };
    let ds = make_mixed_dataset(32);
    let sc = euler(2).with_cfg_scale(1.25).with_schedule(TimeSchedule::Shifted(1.5));
    let mut eng = rollout_e(
        make_flow(tiny_cfg(32, 2, 9).with_memory_channels(8).with_reward_done(true), 505, dev),
        sc,
        3,
    );
    let ecfg = EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 24, continuous: Some(false) };
    let ev = test_eval_cfg(sc, 3, 5, 3, 2, 42);
    check_env_pair("gpu env", &mut eng, "arena", &ecfg, &ev, 1e-2);
    check_ds_pair("gpu ds", &mut eng, &ds, &ev, 1e-2);

    let lsc = euler(1);
    let mut leng = rollout_e(
        make_latent(tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true), 606, dev),
        lsc,
        5,
    );
    with_autocast(true, || {
        check_ds_pair("gpu latent autocast", &mut leng, &ds, &test_eval_cfg(lsc, 2, 4, 2, 2, 71), 1e-2)
    });

    let dummy_nan_gpu =
        FnMemWorldModel::new(tiny_cfg(16, 2, 2).with_reward_done(true), |x, _, _, _, act, _| {
            let (b, _, h, w) = x.dims4()?;
            let (acts, stride) = (act.to_vec::<u32>()?, 3 * h * w);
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
            step_world_velocity(x, [b, 3, h, w], vel, Some(rew), Some(done))
        })
        .with_device(dev);
    let pad_ds = build_dataset(
        Split::Val,
        discrete_space(2),
        16,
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
    let (_, p4) = check_ds_pair(
        "gpu pad nan",
        &mut rollout_e(dummy_nan_gpu, lsc, 17),
        &pad_ds,
        &test_eval_cfg(lsc, 2, 5, 0, 1, 29),
        1e-4,
    );
    assert!(p4.report.psnr_1step.is_some() && p4.report.reward_mae.is_some() && p4.report.done_f1.is_some());
}
