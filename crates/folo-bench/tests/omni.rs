//! Integration, separation, determinism, stress-recovery, fork-parity, MPC, and JSON round-trip tests
//! for the 6-axis unified Vision-World benchmark suite (`folo_bench::omni`).

mod common;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use common::{
    WrapOmni, assert_close_f64, assert_json_roundtrip, assert_omni_config_err, assert_omni_entry_err,
    assert_thread_deterministic, fnv64, in_pool,
};
use folo_bench::omni::{
    CopyLastOmniEntry, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig, OmniEntry, OmniOracleEntry,
    OmniStressCondition, SUPPORTED_STRESS_CONDITIONS, StatelessOracleVisionEntry, apply_stress,
    evaluate_omni_entry,
};
use folo_bench::world::{MAX_PSNR_DB, WorldRolloutContext};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag, EnvConfig, PolicyKind, create_env};
use folo_vision::{Detection, Xyxy};

fn fast_config(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [64, 64],
        episodes: 2,
        context_len: 4,
        horizon: 8,
        forecast_horizons: vec![1, 2, 4, 8],
        stress_conditions: SUPPORTED_STRESS_CONDITIONS.iter().map(|&c| (c.into(), 3)).collect(),
        counterfactual_pairs: 4,
        seed: 7,
        ..OmniBenchConfig::default()
    }
}

fn tiny_config(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 2,
        forecast_horizons: vec![1],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::Expert,
        seed: 5,
        ..OmniBenchConfig::default()
    }
}

#[test]
fn mpc_context_is_the_trailing_window_of_the_full_replay() {
    for context_len in [1, 4] {
        let cfg = OmniBenchConfig { context_len, eval_mpc_episodes: 1, ..tiny_config("arena") };
        let plans = Rc::new(RefCell::new(Vec::<WorldRolloutContext>::new()));
        let plans_cb = plans.clone();
        let mut entry = WrapOmni::new(OmniOracleEntry::new()).on_plan(move |inner, ctx, env_name| {
            plans_cb.borrow_mut().push(ctx.clone());
            inner.plan_action(ctx, env_name)
        });
        evaluate_omni_entry(&cfg, &mut entry).unwrap();
        let plans = plans.borrow();
        assert!(plans.len() > context_len);
        for (step, ctx) in plans.iter().enumerate() {
            assert_eq!(ctx.prefix_actions.len(), context_len - 1 + step);
            assert_eq!(ctx.context_actions, ctx.prefix_actions[step..]);
            let mut env = create_env(&ctx.env_name, ctx.env_config.clone()).unwrap();
            let mut frames = vec![env.reset(ctx.episode_seed).frame];
            frames.extend(ctx.prefix_actions.iter().map(|a| env.step(a).frame));
            assert_eq!(ctx.context_frames, frames[step..]);
        }
    }
}

#[test]
fn oracle_copy_last_and_stateless_separation() {
    for env_name in ["arena", "breakout", "drive"] {
        let cfg = fast_config(env_name);
        let r = evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
        assert_eq!(
            (r.engine_version, r.entry_name.as_str(), r.env_name.as_str(), r.fingerprint.len()),
            (OMNI_BENCH_ENGINE_VERSION, "omni-oracle", env_name, 32)
        );
        assert_eq!(r.detection.num_frames, (cfg.episodes * (cfg.context_len + cfg.horizon)) as u64);
        assert_eq!(
            (
                r.detection.map50,
                r.detection.map50_95,
                r.detection.precision,
                r.detection.recall,
                r.detection.f1
            ),
            (1.0, 1.0, 1.0, 1.0, 1.0)
        );
        assert_eq!(r.stress_detection.len(), 4);
        assert!(
            r.stress_detection
                .iter()
                .all(|s| (s.temporal_map50, s.temporal_map50_95, s.recall) == (1.0, 1.0, 1.0))
        );
        let occ = r.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
        assert!(occ.stateless_map50.unwrap() < 1.0 && occ.recovery_delta_map50.unwrap() > 0.0);
        assert_eq!(r.forecast.iter().map(|f| f.horizon).collect::<Vec<_>>(), [1, 2, 4, 8]);
        assert!(r.forecast.iter().all(|f| (f.map50, f.map50_95, f.recall) == (1.0, 1.0, 1.0)));
        assert_eq!(
            (
                r.world.psnr_1,
                r.world.psnr_mean,
                r.world.ssim_1,
                r.world.ssim_mean,
                r.world.acs_accuracy,
                r.world.object_acs_accuracy,
                r.world.entity_centroid_err,
                r.world.entity_f1,
                r.world.reward_mae
            ),
            (
                Some(MAX_PSNR_DB),
                Some(MAX_PSNR_DB),
                1.0,
                1.0,
                Some(1.0),
                Some(1.0),
                Some(0.0),
                Some(1.0),
                Some(0.0)
            )
        );
        assert!(r.world.copy_last_delta_psnr.unwrap() > 0.0 && r.world.acs_divergence > 0.0);
        assert!(r.speed.detect_ms > 0.0 && r.speed.rollout_step_ms > 0.0 && r.speed.rollout_fps > 0.0);
        assert_eq!((r.speed.plan_hz, r.mpc_episode_return), (None, None));
    }

    let cfg = fast_config("arena");
    let copy = evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap();
    assert_eq!((copy.detection.map50, copy.detection.map50_95), (0.0, 0.0));
    assert!(copy.stress_detection.iter().all(|s| (
        s.temporal_map50,
        s.stateless_map50,
        s.recovery_delta_map50
    ) == (0.0, Some(0.0), Some(0.0))));
    assert!(copy.forecast.iter().all(|f| (f.map50, f.map50_95, f.recall) == (0.0, 0.0, 0.0)));
    assert_close_f64(copy.world.copy_last_delta_psnr.unwrap(), 0.0, 1e-9, "copy_last_delta_psnr");
    assert_eq!(
        (copy.world.acs_divergence, copy.world.acs_accuracy, copy.world.object_acs_accuracy),
        (0.0, Some(0.0), Some(0.0))
    );

    let sl = evaluate_omni_entry(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap();
    assert_eq!((sl.detection.map50, sl.detection.map50_95), (1.0, 1.0));
    let s_occ = sl.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    assert!(
        s_occ.stateless_map50.unwrap() < 1.0
            && s_occ.temporal_map50 == s_occ.stateless_map50.unwrap()
            && s_occ.recovery_delta_map50 == Some(0.0)
    );
    assert!(
        !sl.forecast.is_empty()
            && sl.forecast.iter().all(|f| (f.map50, f.map50_95, f.recall) == (0.0, 0.0, 0.0))
    );
    assert_eq!(
        (
            sl.world.psnr_1,
            sl.world.psnr_mean,
            sl.world.copy_last_delta_psnr,
            sl.world.acs_divergence,
            sl.world.object_acs_accuracy,
            sl.speed.rollout_step_ms,
            sl.speed.rollout_fps
        ),
        (None, None, None, 0.0, Some(0.0), 0.0, 0.0)
    );
}

#[test]
fn determinism_fingerprint_thread_independence_and_serde_roundtrip() {
    for env_name in ["arena", "breakout", "drive"] {
        let cfg = fast_config(env_name);
        let r1 = assert_thread_deterministic(&[1, 4], &|| {
            evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap()
        });
        assert_json_roundtrip(&r1);
    }

    let cfg = fast_config("arena");
    let fast = evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
    let mut slow_entry = WrapOmni::new(OmniOracleEntry::new()).with_detect_ms(9.5).with_step_ms(12.5);
    let slow = evaluate_omni_entry(&cfg, &mut slow_entry).unwrap();
    assert_eq!((fast.fingerprint, slow.speed.rollout_fps), (slow.fingerprint, 80.0));
    assert_ne!(fast.speed.rollout_step_ms, slow.speed.rollout_step_ms);
}

#[test]
fn config_validation_fork_parity_mpc_extended_env_and_continuous() {
    let base = fast_config("arena");
    let bad_configs = [
        OmniBenchConfig { env_name: "unknown_world".into(), ..base.clone() },
        OmniBenchConfig { resolution: [16, 64], ..base.clone() },
        OmniBenchConfig { episodes: 0, ..base.clone() },
        OmniBenchConfig { context_len: 0, ..base.clone() },
        OmniBenchConfig { horizon: 0, ..base.clone() },
        OmniBenchConfig { forecast_horizons: vec![0, 1], ..base.clone() },
        OmniBenchConfig { stress_conditions: vec![("fog_unknown".into(), 3)], ..base.clone() },
        OmniBenchConfig { stress_conditions: vec![("occlusion".into(), 0)], ..base.clone() },
        OmniBenchConfig { stress_conditions: vec![("noise".into(), 6)], ..base.clone() },
        OmniBenchConfig { policy: PolicyKind::Random { sticky_prob: 1.5 }, ..base.clone() },
    ];
    let mut oracle = OmniOracleEntry::new();
    for bad in bad_configs {
        assert_omni_config_err(evaluate_omni_entry(&bad, &mut oracle), &format!("{bad:?}"));
    }

    let short = evaluate_omni_entry(
        &OmniBenchConfig { horizon: 3, forecast_horizons: vec![1, 2, 4, 8], ..base.clone() },
        &mut oracle,
    )
    .unwrap();
    assert_eq!(short.forecast.iter().map(|f| f.horizon).collect::<Vec<_>>(), [1, 2]);

    // Fork vs reset parity.
    let mut no_fork = WrapOmni::new(OmniOracleEntry::new()).without_fork();
    assert_eq!(
        evaluate_omni_entry(&base, &mut OmniOracleEntry::new()).unwrap(),
        evaluate_omni_entry(&base, &mut no_fork).unwrap()
    );

    // Axis 6 MPC + extended env (`pong`) + continuous mode.
    let mpc_cfg = OmniBenchConfig {
        episodes: 1,
        horizon: 4,
        counterfactual_pairs: 2,
        stress_conditions: vec![("occlusion".into(), 3)],
        eval_mpc_episodes: 2,
        ..base.clone()
    };
    let o_mpc = evaluate_omni_entry(&mpc_cfg, &mut OmniOracleEntry::new()).unwrap();
    assert!(o_mpc.mpc_episode_return.is_some() && o_mpc.speed.plan_hz.unwrap() > 0.0);
    let c_mpc = evaluate_omni_entry(&mpc_cfg, &mut CopyLastOmniEntry::new()).unwrap();
    assert_eq!((c_mpc.mpc_episode_return, c_mpc.speed.plan_hz), (None, None));

    let pong = evaluate_omni_entry(
        &OmniBenchConfig { env_name: "pong".into(), eval_mpc_episodes: 0, ..mpc_cfg },
        &mut OmniOracleEntry::new(),
    )
    .unwrap();
    assert_eq!(
        (pong.detection.map50, pong.world.psnr_1, pong.world.object_acs_accuracy),
        (1.0, Some(MAX_PSNR_DB), Some(1.0))
    );

    let cont = OmniBenchConfig {
        horizon: 4,
        forecast_horizons: vec![1, 4],
        stress_conditions: vec![("occlusion".into(), 2)],
        counterfactual_pairs: 2,
        policy: PolicyKind::default(),
        seed: 7,
        eval_mpc_episodes: 1,
        continuous: true,
        ..tiny_config("arena")
    };
    let rep_c = evaluate_omni_entry(&cont, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!((rep_c.detection.map50, rep_c.world.acs_accuracy), (1.0, Some(1.0)));
    assert!(rep_c.mpc_episode_return.is_some());
    assert_ne!(
        rep_c.fingerprint,
        evaluate_omni_entry(
            &OmniBenchConfig { continuous: false, ..cont.clone() },
            &mut OmniOracleEntry::new()
        )
        .unwrap()
        .fingerprint
    );
    assert_omni_config_err(
        evaluate_omni_entry(
            &OmniBenchConfig { env_name: "snake".into(), ..cont },
            &mut OmniOracleEntry::new(),
        ),
        "continuous snake",
    );
}

#[test]
fn stress_entry_validation_mpc_guards_and_isolation() {
    // 1. All 4 stress generators deterministic, modify pixels, reject out-of-range severities.
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let (frame, boxes) = (env.reset(123).frame, env.render_boxes());
    assert_eq!(SUPPORTED_STRESS_CONDITIONS.len(), 4);
    for name in SUPPORTED_STRESS_CONDITIONS {
        let cond = OmniStressCondition::parse(name).unwrap();
        let a = apply_stress(&frame, &boxes, cond, 3, 0, 99).unwrap();
        assert_eq!(a, apply_stress(&frame, &boxes, cond, 3, 0, 99).unwrap());
        assert_ne!(a.data, frame.data);
        assert_omni_config_err(apply_stress(&frame, &boxes, cond, 0, 0, 99), name);
        assert_omni_config_err(apply_stress(&frame, &boxes, cond, 6, 0, 99), name);
    }

    // 2. Entry validation (bad frame, NaN reward, negative latency) & malformed box sanitization.
    let tiny = tiny_config("arena");
    let with_mode = |mode: u8| {
        WrapOmni::new(OmniOracleEntry::new()).on_rollout(move |inner, action| {
            let mut out = inner.step_rollout(action)?;
            match mode {
                1 => out.frame = Some(Image::new(16, 16, [0; 3])),
                2 => (out.frame, out.reward) = (None, Some(f32::NAN)),
                3 => (out.frame, out.reward, out.done) = (None, None, Some(DoneFlag::Running)),
                _ => {}
            }
            Ok(out)
        })
    };
    for (mode, neg_lat) in [(1, false), (2, false), (3, true)] {
        let mut bad = with_mode(mode);
        if neg_lat {
            bad = bad.on_detect(|_, _| Ok((vec![], -1.0)));
        }
        assert_omni_entry_err(evaluate_omni_entry(&tiny, &mut bad), &format!("mode={mode}"));
    }
    let bad_dets = vec![
        Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: f32::NAN, class: 0 },
        Detection { bbox: Xyxy::new(20.0, 10.0, 10.0, 20.0), score: 0.9, class: 0 },
        Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: 0.9, class: 999 },
    ];
    let mut malformed = with_mode(3).on_detect(move |_, _| Ok((bad_dets.clone(), 0.1)));
    assert_eq!(evaluate_omni_entry(&tiny, &mut malformed).unwrap().detection.map50, 0.0);

    // 3. Natural Breakout termination separates Oracle (done_f1 == 1.0) from CopyLast (0.0).
    let brk = OmniBenchConfig {
        horizon: 80,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        seed: 1,
        ..tiny_config("breakout")
    };
    assert_eq!(evaluate_omni_entry(&brk, &mut OmniOracleEntry::new()).unwrap().world.done_f1, Some(1.0));
    assert_eq!(evaluate_omni_entry(&brk, &mut CopyLastOmniEntry::new()).unwrap().world.done_f1, Some(0.0));

    // 4. Invalid MPC actions rejected & warmup termination yields None.
    let drive_mpc = OmniBenchConfig { eval_mpc_episodes: 1, seed: 3, ..tiny_config("drive") };
    let bad_mpc = |act: Action| {
        WrapOmni::new(OmniOracleEntry::new()).on_plan(move |_, _, _| Ok(Some((act.clone(), 0.2))))
    };
    for bad_action in [
        Action::Continuous(vec![f32::NAN, 0.0]),
        Action::Continuous(vec![f32::INFINITY, 0.0]),
        Action::Continuous(vec![0.0]),
        Action::Discrete(0),
    ] {
        assert_omni_entry_err(evaluate_omni_entry(&drive_mpc, &mut bad_mpc(bad_action)), "bad drive mpc");
    }
    assert_omni_entry_err(
        evaluate_omni_entry(
            &OmniBenchConfig { env_name: "arena".into(), ..drive_mpc },
            &mut bad_mpc(Action::Discrete(999)),
        ),
        "bad arena mpc",
    );
    let warmup_term = OmniBenchConfig {
        context_len: 48,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        seed: 1,
        eval_mpc_episodes: 2,
        ..tiny_config("snake")
    };
    let wt = evaluate_omni_entry(&warmup_term, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!((wt.mpc_episode_return, wt.speed.plan_hz), (None, None));

    // 5. Counterfactual frame consistency & anti-gaming Object ACS.
    let cf_cfg = OmniBenchConfig {
        horizon: 4,
        forecast_horizons: vec![1, 4],
        counterfactual_pairs: 2,
        seed: 11,
        ..tiny_config("arena")
    };
    for start_reset in [0usize, 1] {
        let resets = Rc::new(Cell::new(start_reset));
        let (r_rst, r_step) = (resets.clone(), resets.clone());
        let mut drop_frames = WrapOmni::new(OmniOracleEntry::new())
            .on_reset(move |inner, ctx| {
                r_rst.set(r_rst.get() + 1);
                inner.reset(ctx)
            })
            .on_rollout(move |inner, action| {
                let mut out = inner.step_rollout(action)?;
                if r_step.get() >= 3 {
                    out.frame = None;
                }
                Ok(out)
            });
        assert_omni_entry_err(evaluate_omni_entry(&cf_cfg, &mut drop_frames), "drop_frames");
    }
    for dets in
        [vec![], vec![Detection { bbox: Xyxy::new(100.0, 100.0, 120.0, 120.0), score: 0.99, class: 0 }]]
    {
        let step = Rc::new(Cell::new(0usize));
        let (s_rst, s_step) = (step.clone(), step.clone());
        let mut sup = WrapOmni::new(OmniOracleEntry::new())
            .without_fork()
            .on_reset(move |inner, ctx| {
                s_rst.set(0);
                inner.reset(ctx)
            })
            .on_rollout(move |inner, action| {
                let mut out = inner.step_rollout(action)?;
                if s_step.get() >= 1 {
                    out.anticipated_detections = dets.clone();
                }
                s_step.set(s_step.get() + 1);
                Ok(out)
            });
        assert_eq!(evaluate_omni_entry(&cf_cfg, &mut sup).unwrap().world.object_acs_accuracy, Some(0.0));
    }

    // 6. Uninitialized rollout rejection & detect_static isolation from stale last_observed.
    let mut stateless = StatelessOracleVisionEntry::new();
    assert_omni_entry_err(stateless.step_rollout(&Action::Discrete(0)), "uninitialized rollout");
    let iso_cfg = OmniBenchConfig { stress_conditions: vec![("occlusion".into(), 3)], seed: 9, ..tiny };
    let unrelated = Image::new(32, 32, [12, 34, 56]);
    let mut oracle = OmniOracleEntry::new();
    for entry in [&mut oracle as &mut dyn OmniEntry, &mut stateless as &mut dyn OmniEntry] {
        let _ = evaluate_omni_entry(&iso_cfg, entry).unwrap();
        assert!(entry.detect_static(&unrelated).unwrap().0.is_empty());
    }
}

#[test]
fn golden_omni_fingerprint_and_stress_pixel_digests() {
    const RE_BLESS: &str = "omni benchmark output changed: if intended, bump \
                            folo_bench::omni::OMNI_BENCH_ENGINE_VERSION and re-bless tests/omni.rs";
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1, "{RE_BLESS}");

    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let (frame, boxes) = (env.reset(123).frame, env.render_boxes());
    let got_stress: Vec<u64> = SUPPORTED_STRESS_CONDITIONS
        .iter()
        .map(|name| {
            fnv64(
                &apply_stress(&frame, &boxes, OmniStressCondition::parse(name).unwrap(), 3, 0, 99)
                    .unwrap()
                    .data,
            )
        })
        .collect();
    const GOLDEN_STRESS_DIGESTS: [u64; 4] =
        [0x5fda544c76746e13, 0x916a6c5ae00145de, 0x29ad2c2d20585d56, 0x48a05d072cf43e15];
    assert_eq!(got_stress, GOLDEN_STRESS_DIGESTS, "{RE_BLESS}: {got_stress:x?}");

    let cfg = OmniBenchConfig { eval_mpc_episodes: 1, ..fast_config("arena") };
    let oracle_fp =
        in_pool(1, &|| evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap().fingerprint);
    let copy_fp =
        in_pool(4, &|| evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap().fingerprint);
    let stateless_fp = in_pool(2, &|| {
        evaluate_omni_entry(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap().fingerprint
    });

    const GOLDEN_ORACLE_FP: &str = "9b671deabd362bcb51c5658b9d19ca98";
    const GOLDEN_COPY_FP: &str = "c2e096ec2941f1e9f39c1f0e32775e6c";
    const GOLDEN_STATELESS_FP: &str = "14700320ba0adf9efba14623f4415843";
    assert_eq!(oracle_fp, GOLDEN_ORACLE_FP, "{RE_BLESS}: oracle={oracle_fp:?}");
    assert_eq!(copy_fp, GOLDEN_COPY_FP, "{RE_BLESS}: copy={copy_fp:?}");
    assert_eq!(stateless_fp, GOLDEN_STATELESS_FP, "{RE_BLESS}: stateless={stateless_fp:?}");
}
