//! Integration, separation, determinism, stress-recovery, fork-parity, MPC, and JSON round-trip tests
//! for the 6-axis unified Vision-World benchmark suite (`folo_bench::omni`).

use folo_api::OmniEvalReport;
use folo_bench::omni::{
    CopyLastOmniEntry, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig, OmniBenchError, OmniEntry,
    OmniOracleEntry, OmniStepOut, OmniStressCondition, SUPPORTED_STRESS_CONDITIONS,
    StatelessOracleVisionEntry, apply_stress, evaluate_omni_entry,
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
        stress_conditions: vec![
            ("occlusion".into(), 3),
            ("noise".into(), 3),
            ("low_light".into(), 3),
            ("motion_blur".into(), 3),
        ],
        counterfactual_pairs: 4,
        policy: PolicyKind::default(),
        seed: 7,
        eval_mpc_episodes: 0,
        continuous: false,
    }
}

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

#[test]
fn omni_oracle_achieves_upper_bound_across_all_axes() {
    for env_name in ["arena", "breakout", "drive"] {
        let cfg = fast_config(env_name);
        let mut oracle = OmniOracleEntry::new();
        let report = evaluate_omni_entry(&cfg, &mut oracle).unwrap();

        assert_eq!(report.engine_version, OMNI_BENCH_ENGINE_VERSION);
        assert_eq!(report.entry_name, "omni-oracle");
        assert_eq!(report.env_name, env_name);
        assert_eq!(report.fingerprint.len(), 32);

        // Axis 1: Clean detection
        assert_eq!(report.detection.num_frames, (cfg.episodes * (cfg.context_len + cfg.horizon)) as u64);
        assert_eq!(report.detection.map50, 1.0, "{env_name} clean map50");
        assert_eq!(report.detection.map50_95, 1.0, "{env_name} clean map50_95");
        assert_eq!(report.detection.precision, 1.0, "{env_name} clean precision");
        assert_eq!(report.detection.recall, 1.0, "{env_name} clean recall");
        assert_eq!(report.detection.f1, 1.0, "{env_name} clean f1");

        // Axis 2: Temporal stress & occlusion recovery
        assert_eq!(report.stress_detection.len(), 4);
        for s in &report.stress_detection {
            assert_eq!(s.temporal_map50, 1.0, "{env_name} stress {} temporal_map50", s.condition);
            assert_eq!(s.temporal_map50_95, 1.0, "{env_name} stress {} temporal_map50_95", s.condition);
            assert_eq!(s.recall, 1.0, "{env_name} stress {} recall", s.condition);
        }
        let occ = report.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
        let stateless_occ = occ.stateless_map50.expect("stateless_map50 present");
        let delta_occ = occ.recovery_delta_map50.expect("recovery_delta_map50 present");
        assert!(stateless_occ < 1.0, "{env_name} occlusion must drop stateless_map50, got {stateless_occ}");
        assert!(
            delta_occ > 0.0,
            "{env_name} oracle must achieve positive occlusion recovery, got {delta_occ}"
        );

        // Axis 3: Anticipatory future detection
        let horizons: Vec<u32> = report.forecast.iter().map(|f| f.horizon).collect();
        assert_eq!(horizons, vec![1, 2, 4, 8], "{env_name} forecast horizons");
        for f in &report.forecast {
            assert_eq!(f.map50, 1.0, "{env_name} forecast h={} map50", f.horizon);
            assert_eq!(f.map50_95, 1.0, "{env_name} forecast h={} map50_95", f.horizon);
            assert_eq!(f.recall, 1.0, "{env_name} forecast h={} recall", f.horizon);
        }

        // Axis 4: World fidelity, Pixel & Object ACS, entity tracking, reward
        assert_eq!(report.world.psnr_1, Some(MAX_PSNR_DB), "{env_name} psnr_1");
        assert_eq!(report.world.psnr_mean, Some(MAX_PSNR_DB), "{env_name} psnr_mean");
        assert_eq!(report.world.ssim_1, 1.0, "{env_name} ssim_1");
        assert_eq!(report.world.ssim_mean, 1.0, "{env_name} ssim_mean");
        assert!(
            report.world.copy_last_delta_psnr.unwrap() > 0.0,
            "{env_name} oracle must beat copy-last PSNR"
        );
        assert_eq!(report.world.acs_accuracy, Some(1.0), "{env_name} pixel acs_accuracy");
        assert!(report.world.acs_divergence > 0.0, "{env_name} acs_divergence");
        assert_eq!(report.world.object_acs_accuracy, Some(1.0), "{env_name} object_acs_accuracy");
        assert_eq!(report.world.entity_centroid_err, Some(0.0), "{env_name} entity_centroid_err");
        assert_eq!(report.world.entity_f1, Some(1.0), "{env_name} entity_f1");
        assert_eq!(report.world.reward_mae, Some(0.0), "{env_name} reward_mae");

        // Axis 5 & 6
        assert!(report.speed.detect_ms > 0.0 && report.speed.detect_ms.is_finite());
        assert!(report.speed.rollout_step_ms > 0.0 && report.speed.rollout_step_ms.is_finite());
        assert!(report.speed.rollout_fps > 0.0 && report.speed.rollout_fps.is_finite());
        assert_eq!(report.speed.plan_hz, None);
        assert_eq!(report.mpc_episode_return, None);
    }
}

#[test]
fn copy_last_omni_baseline_invariants() {
    let cfg = fast_config("arena");
    let mut copy = CopyLastOmniEntry::new();
    let report = evaluate_omni_entry(&cfg, &mut copy).unwrap();

    assert_eq!(report.detection.map50, 0.0);
    assert_eq!(report.detection.map50_95, 0.0);
    for s in &report.stress_detection {
        assert_eq!(s.temporal_map50, 0.0);
        assert_eq!(s.stateless_map50, Some(0.0));
        assert_eq!(s.recovery_delta_map50, Some(0.0));
    }
    for f in &report.forecast {
        assert_eq!(f.map50, 0.0);
        assert_eq!(f.map50_95, 0.0);
        assert_eq!(f.recall, 0.0);
    }
    let delta = report.world.copy_last_delta_psnr.expect("copy_last_delta_psnr present");
    assert!(delta.abs() < 1e-9, "copy_last_delta_psnr must be 0.0, got {delta}");
    assert_eq!(report.world.acs_divergence, 0.0);
    assert_eq!(report.world.acs_accuracy, Some(0.0));
    assert_eq!(report.world.object_acs_accuracy, Some(0.0));
}

#[test]
fn stateless_oracle_drops_under_occlusion_and_cannot_forecast() {
    let cfg = fast_config("arena");
    let mut stateless = StatelessOracleVisionEntry::new();
    let stateless_rep = evaluate_omni_entry(&cfg, &mut stateless).unwrap();

    let mut oracle = OmniOracleEntry::new();
    let oracle_rep = evaluate_omni_entry(&cfg, &mut oracle).unwrap();

    // Clean detection: StatelessOracleVisionEntry is perfect (map50 == 1.0).
    assert_eq!(stateless_rep.detection.map50, 1.0);
    assert_eq!(stateless_rep.detection.map50_95, 1.0);

    // Axis 2 occlusion: StatelessOracleVisionEntry drops mAP with zero temporal recovery,
    // while OmniOracleEntry achieves temporal_map50 == 1.0 and positive recovery_delta_map50.
    let s_occ = stateless_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    let o_occ = oracle_rep.stress_detection.iter().find(|s| s.condition == "occlusion").unwrap();
    assert!(s_occ.stateless_map50.unwrap() < 1.0, "stateless occlusion map50 must drop");
    assert_eq!(s_occ.temporal_map50, s_occ.stateless_map50.unwrap());
    assert_eq!(s_occ.recovery_delta_map50, Some(0.0));
    assert_eq!(o_occ.temporal_map50, 1.0);
    assert!(o_occ.recovery_delta_map50.unwrap() > 0.0);

    // Axis 3 forecast: stateless detector cannot forecast future boxes.
    assert!(!stateless_rep.forecast.is_empty());
    for f in &stateless_rep.forecast {
        assert_eq!(f.map50, 0.0);
        assert_eq!(f.map50_95, 0.0);
        assert_eq!(f.recall, 0.0);
    }

    // Axis 4 & 5: no imagined frames and zero step_ms never produces Inf FPS.
    assert_eq!(stateless_rep.world.psnr_1, None);
    assert_eq!(stateless_rep.world.psnr_mean, None);
    assert_eq!(stateless_rep.world.copy_last_delta_psnr, None);
    assert_eq!(stateless_rep.world.acs_divergence, 0.0);
    assert_eq!(stateless_rep.world.object_acs_accuracy, Some(0.0));
    assert_eq!(stateless_rep.speed.rollout_step_ms, 0.0);
    assert_eq!(stateless_rep.speed.rollout_fps, 0.0);
}

#[test]
fn determinism_fingerprint_thread_independence_and_serde_roundtrip() {
    for env_name in ["arena", "breakout", "drive"] {
        let cfg = fast_config(env_name);

        let run_oracle = || {
            let mut entry = OmniOracleEntry::new();
            evaluate_omni_entry(&cfg, &mut entry).unwrap()
        };
        let r1 = in_pool(1, &run_oracle);
        let r2 = in_pool(1, &run_oracle);
        let r4 = in_pool(4, &run_oracle);

        assert_eq!(r1.fingerprint, r2.fingerprint, "{env_name} repeated run mismatch");
        assert_eq!(r1.fingerprint, r4.fingerprint, "{env_name} thread-count mismatch");
        assert_eq!(r1, r2);
        assert_eq!(r1, r4);

        // Serde JSON round-trip preserves OmniEvalReport cleanly.
        let json_str = serde_json::to_string(&r1).unwrap();
        let back: OmniEvalReport = serde_json::from_str(&json_str).unwrap();
        assert_eq!(back, r1);
    }

    // Wall-clock timing changes must NOT affect the deterministic fingerprint.
    struct SlowTimingWrapper {
        inner: OmniOracleEntry,
    }
    impl OmniEntry for SlowTimingWrapper {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            let (d, _) = self.inner.detect_static(frame)?;
            Ok((d, 9.5))
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            let mut out = self.inner.step_rollout(action)?;
            out.step_ms = 12.5;
            Ok(out)
        }
        fn fork(&self) -> Option<Box<dyn OmniEntry>> {
            self.inner.fork()
        }
    }

    let cfg = fast_config("arena");
    let fast_rep = evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
    let slow_rep =
        evaluate_omni_entry(&cfg, &mut SlowTimingWrapper { inner: OmniOracleEntry::new() }).unwrap();
    assert_eq!(fast_rep.fingerprint, slow_rep.fingerprint);
    assert_ne!(fast_rep.speed.rollout_step_ms, slow_rep.speed.rollout_step_ms);
    assert_eq!(slow_rep.speed.rollout_fps, 80.0);
}

#[test]
fn config_validation_fork_parity_mpc_and_extended_env() {
    let base = fast_config("arena");

    // Invalid configs fail cleanly with OmniBenchError::Config.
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
        let err = evaluate_omni_entry(&bad, &mut oracle).unwrap_err();
        assert!(matches!(err, OmniBenchError::Config(_)), "expected Config error for {bad:?}, got {err:?}");
    }

    // Forecast horizons are filtered to <= horizon.
    let short_cfg = OmniBenchConfig { horizon: 3, forecast_horizons: vec![1, 2, 4, 8], ..base.clone() };
    let short_rep = evaluate_omni_entry(&short_cfg, &mut oracle).unwrap();
    let hs: Vec<u32> = short_rep.forecast.iter().map(|f| f.horizon).collect();
    assert_eq!(hs, vec![1, 2]);

    // Fork vs reset-fallback parity for counterfactual ACS.
    struct NoForkOmni(OmniOracleEntry);
    impl OmniEntry for NoForkOmni {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.0.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.0.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.0.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.0.step_rollout(action)
        }
        fn fork(&self) -> Option<Box<dyn OmniEntry>> {
            None
        }
    }
    let with_fork = evaluate_omni_entry(&base, &mut OmniOracleEntry::new()).unwrap();
    let without_fork = evaluate_omni_entry(&base, &mut NoForkOmni(OmniOracleEntry::new())).unwrap();
    assert_eq!(with_fork, without_fork);
    assert_eq!(with_fork.fingerprint, without_fork.fingerprint);

    // Axis 6 closed-loop MPC evaluation.
    let mpc_cfg = OmniBenchConfig {
        episodes: 1,
        horizon: 4,
        counterfactual_pairs: 2,
        stress_conditions: vec![("occlusion".into(), 3)],
        eval_mpc_episodes: 2,
        ..base.clone()
    };
    let oracle_mpc = evaluate_omni_entry(&mpc_cfg, &mut OmniOracleEntry::new()).unwrap();
    assert!(oracle_mpc.mpc_episode_return.is_some());
    assert!(oracle_mpc.speed.plan_hz.unwrap() > 0.0);

    let copy_mpc = evaluate_omni_entry(&mpc_cfg, &mut CopyLastOmniEntry::new()).unwrap();
    assert_eq!(copy_mpc.mpc_episode_return, None);
    assert_eq!(copy_mpc.speed.plan_hz, None);

    // Works across extended ALL_ENV_NAMES environments (e.g. pong).
    let pong_cfg = OmniBenchConfig {
        env_name: "pong".into(),
        episodes: 1,
        horizon: 4,
        counterfactual_pairs: 2,
        stress_conditions: vec![("occlusion".into(), 3)],
        ..base
    };
    let pong_rep = evaluate_omni_entry(&pong_cfg, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(pong_rep.detection.map50, 1.0);
    assert_eq!(pong_rep.world.psnr_1, Some(MAX_PSNR_DB));
    assert_eq!(pong_rep.world.object_acs_accuracy, Some(1.0));
}

#[test]
fn stress_generators_entry_errors_sanitization_and_done_f1() {
    // 1. All 4 stress generators are deterministic, modify pixels, and reject invalid severities.
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let frame = env.reset(123).frame;
    let boxes = env.render_boxes();
    assert_eq!(SUPPORTED_STRESS_CONDITIONS.len(), 4);
    for name in SUPPORTED_STRESS_CONDITIONS {
        let cond = OmniStressCondition::parse(name).unwrap();
        let a = apply_stress(&frame, &boxes, cond, 3, 0, 99).unwrap();
        let b = apply_stress(&frame, &boxes, cond, 3, 0, 99).unwrap();
        assert_eq!(a, b, "stress {name} must be deterministic");
        assert_ne!(a.data, frame.data, "stress {name} must alter frame pixels");
        assert!(matches!(apply_stress(&frame, &boxes, cond, 0, 0, 99), Err(OmniBenchError::Config(_))));
        assert!(matches!(apply_stress(&frame, &boxes, cond, 6, 0, 99), Err(OmniBenchError::Config(_))));
    }

    // 2. Entry validation catches bad frame size, NaN reward, and negative latency; malformed boxes are sanitized.
    struct BadOutputEntry {
        mode: u8,
    }
    impl OmniEntry for BadOutputEntry {
        fn name(&self) -> &str {
            "bad-output"
        }
        fn detect_static(&mut self, _frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            if self.mode == 3 {
                return Ok((Vec::new(), -1.0));
            }
            // Out-of-range class, NaN score, inverted box: must sanitize cleanly without panicking.
            Ok((
                vec![
                    Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: f32::NAN, class: 0 },
                    Detection { bbox: Xyxy::new(20.0, 10.0, 10.0, 20.0), score: 0.9, class: 0 },
                    Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: 0.9, class: 999 },
                ],
                0.1,
            ))
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            Ok(())
        }
        fn step_observe(
            &mut self,
            _observed_frame: &Image,
            _prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            Ok(Vec::new())
        }
        fn step_rollout(&mut self, _action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            match self.mode {
                1 => Ok(OmniStepOut {
                    frame: Some(Image::new(16, 16, [0, 0, 0])),
                    detections: Vec::new(),
                    anticipated_detections: Vec::new(),
                    reward: None,
                    done: None,
                    step_ms: 0.1,
                }),
                2 => Ok(OmniStepOut {
                    frame: None,
                    detections: Vec::new(),
                    anticipated_detections: Vec::new(),
                    reward: Some(f32::NAN),
                    done: None,
                    step_ms: 0.1,
                }),
                _ => Ok(OmniStepOut {
                    frame: None,
                    detections: Vec::new(),
                    anticipated_detections: Vec::new(),
                    reward: None,
                    done: Some(DoneFlag::Running),
                    step_ms: 0.1,
                }),
            }
        }
    }

    let tiny = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 2,
        forecast_horizons: vec![1],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::Expert,
        seed: 5,
        eval_mpc_episodes: 0,
        continuous: false,
    };
    assert!(matches!(
        evaluate_omni_entry(&tiny, &mut BadOutputEntry { mode: 1 }),
        Err(OmniBenchError::Entry(_))
    ));
    assert!(matches!(
        evaluate_omni_entry(&tiny, &mut BadOutputEntry { mode: 2 }),
        Err(OmniBenchError::Entry(_))
    ));
    assert!(matches!(
        evaluate_omni_entry(&tiny, &mut BadOutputEntry { mode: 3 }),
        Err(OmniBenchError::Entry(_))
    ));
    let sanitized_rep = evaluate_omni_entry(&tiny, &mut BadOutputEntry { mode: 0 }).unwrap();
    assert_eq!(sanitized_rep.detection.map50, 0.0);

    // 3. Natural Breakout termination separates Oracle (done_f1 == Some(1.0)) from CopyLast (done_f1 == Some(0.0)).
    let breakout_term = OmniBenchConfig {
        env_name: "breakout".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 80,
        forecast_horizons: vec![1],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        seed: 1,
        eval_mpc_episodes: 0,
        continuous: false,
    };
    let o_brk = evaluate_omni_entry(&breakout_term, &mut OmniOracleEntry::new()).unwrap();
    let c_brk = evaluate_omni_entry(&breakout_term, &mut CopyLastOmniEntry::new()).unwrap();
    assert_eq!(o_brk.world.done_f1, Some(1.0));
    assert_eq!(c_brk.world.done_f1, Some(0.0));
}

#[test]
fn mpc_validates_actions_and_handles_warmup_termination() {
    // (a) Invalid MPC actions (NaN, Inf, wrong length, wrong variant, out-of-range discrete) are rejected.
    struct BadMpcActionEntry {
        inner: OmniOracleEntry,
        bad_action: Action,
    }
    impl OmniEntry for BadMpcActionEntry {
        fn name(&self) -> &str {
            "bad-mpc-action"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.inner.step_rollout(action)
        }
        fn plan_action(
            &mut self,
            _ctx: &WorldRolloutContext,
            _env_name: &str,
        ) -> folo_bench::omni::Result<Option<(Action, f64)>> {
            Ok(Some((self.bad_action.clone(), 0.2)))
        }
    }

    let drive_mpc = OmniBenchConfig {
        env_name: "drive".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 2,
        forecast_horizons: vec![1],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::Expert,
        seed: 3,
        eval_mpc_episodes: 1,
        continuous: false,
    };
    let bad_drive_actions = [
        Action::Continuous(vec![f32::NAN, 0.0]),
        Action::Continuous(vec![f32::INFINITY, 0.0]),
        Action::Continuous(vec![0.0]),
        Action::Discrete(0),
    ];
    for bad_action in bad_drive_actions {
        let mut entry = BadMpcActionEntry { inner: OmniOracleEntry::new(), bad_action: bad_action.clone() };
        let err = evaluate_omni_entry(&drive_mpc, &mut entry).unwrap_err();
        assert!(
            matches!(err, OmniBenchError::Entry(_)),
            "expected Entry error for drive action {bad_action:?}, got {err:?}"
        );
    }

    let arena_mpc = OmniBenchConfig { env_name: "arena".into(), ..drive_mpc.clone() };
    let mut bad_discrete =
        BadMpcActionEntry { inner: OmniOracleEntry::new(), bad_action: Action::Discrete(999) };
    assert!(matches!(evaluate_omni_entry(&arena_mpc, &mut bad_discrete), Err(OmniBenchError::Entry(_))));

    // (b) When warmup terminates every MPC episode before planning begins, mpc_episode_return and plan_hz are None.
    let warmup_term_cfg = OmniBenchConfig {
        env_name: "snake".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 48,
        horizon: 2,
        forecast_horizons: vec![1],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        seed: 1,
        eval_mpc_episodes: 2,
        continuous: false,
    };
    let rep = evaluate_omni_entry(&warmup_term_cfg, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(rep.mpc_episode_return, None);
    assert_eq!(rep.speed.plan_hz, None);
}

#[test]
fn counterfactual_frame_capability_and_anti_gaming_object_acs() {
    let cfg = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 4,
        forecast_horizons: vec![1, 4],
        stress_conditions: vec![],
        counterfactual_pairs: 2,
        policy: PolicyKind::Expert,
        seed: 11,
        eval_mpc_episodes: 0,
        continuous: false,
    };

    // (a) Entry that emits frames on rollout + counterfactual pair 0, then drops frames on pair 1 must fail.
    struct DropFramesOnSecondCfPair {
        inner: OmniOracleEntry,
        resets: usize,
    }
    impl OmniEntry for DropFramesOnSecondCfPair {
        fn name(&self) -> &str {
            "drop-frames-cf-pair-1"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.resets += 1;
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            let mut out = self.inner.step_rollout(action)?;
            // Reset #1 = rollout episode 0; Reset #2 = cf pair 0 (forked); Reset #3 = cf pair 1.
            if self.resets >= 3 {
                out.frame = None;
            }
            Ok(out)
        }
        fn fork(&self) -> Option<Box<dyn OmniEntry>> {
            self.inner.fork().map(|inner| {
                Box::new(DropFramesOnSecondCfPairFork { inner, drop_frames: self.resets >= 3 })
                    as Box<dyn OmniEntry>
            })
        }
    }
    struct DropFramesOnSecondCfPairFork {
        inner: Box<dyn OmniEntry>,
        drop_frames: bool,
    }
    impl OmniEntry for DropFramesOnSecondCfPairFork {
        fn name(&self) -> &str {
            "drop-frames-cf-pair-1-fork"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            let mut out = self.inner.step_rollout(action)?;
            if self.drop_frames {
                out.frame = None;
            }
            Ok(out)
        }
    }

    let mut drop_pair_1 = DropFramesOnSecondCfPair { inner: OmniOracleEntry::new(), resets: 0 };
    assert!(matches!(evaluate_omni_entry(&cfg, &mut drop_pair_1), Err(OmniBenchError::Entry(_))));

    // Also reject an entry that emits frames on rollout (reset #1) and drops frames starting at pair 0 (reset #2).
    let mut drop_pair_0 = DropFramesOnSecondCfPair { inner: OmniOracleEntry::new(), resets: 1 };
    assert!(matches!(evaluate_omni_entry(&cfg, &mut drop_pair_0), Err(OmniBenchError::Entry(_))));

    // (b) Entry that emits exact actor detections on step 0 and suppresses detections (or emits off-frame
    //     boxes) on harder later counterfactual steps cannot game Object ACS to 1.0.
    struct SuppressHardStepsEntry {
        inner: OmniOracleEntry,
        step_in_rollout: usize,
        emit_off_frame: bool,
    }
    impl OmniEntry for SuppressHardStepsEntry {
        fn name(&self) -> &str {
            "suppress-hard-steps"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.step_in_rollout = 0;
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            let mut out = self.inner.step_rollout(action)?;
            if self.step_in_rollout >= 1 {
                out.anticipated_detections = if self.emit_off_frame {
                    vec![Detection { bbox: Xyxy::new(100.0, 100.0, 120.0, 120.0), score: 0.99, class: 0 }]
                } else {
                    Vec::new()
                };
            }
            self.step_in_rollout += 1;
            Ok(out)
        }
        fn fork(&self) -> Option<Box<dyn OmniEntry>> {
            None
        }
    }

    let suppressed_rep = evaluate_omni_entry(
        &cfg,
        &mut SuppressHardStepsEntry {
            inner: OmniOracleEntry::new(),
            step_in_rollout: 0,
            emit_off_frame: false,
        },
    )
    .unwrap();
    assert_eq!(suppressed_rep.world.object_acs_accuracy, Some(0.0));

    let off_frame_rep = evaluate_omni_entry(
        &cfg,
        &mut SuppressHardStepsEntry {
            inner: OmniOracleEntry::new(),
            step_in_rollout: 0,
            emit_off_frame: true,
        },
    )
    .unwrap();
    assert_eq!(off_frame_rep.world.object_acs_accuracy, Some(0.0));
}

#[test]
fn oracle_entries_reject_uninitialized_rollout_and_isolate_detect_static() {
    let mut stateless = StatelessOracleVisionEntry::new();
    assert!(matches!(stateless.step_rollout(&Action::Discrete(0)), Err(OmniBenchError::Entry(_))));

    // After observing a stressed frame, detect_static on an unrelated frame must NOT leak last_observed.
    let cfg = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 2,
        forecast_horizons: vec![1],
        stress_conditions: vec![("occlusion".into(), 3)],
        counterfactual_pairs: 0,
        policy: PolicyKind::Expert,
        seed: 9,
        eval_mpc_episodes: 0,
        continuous: false,
    };
    let mut oracle = OmniOracleEntry::new();
    let _ = evaluate_omni_entry(&cfg, &mut oracle).unwrap();
    let unrelated = Image::new(32, 32, [12, 34, 56]);
    let (dets_o, _) = oracle.detect_static(&unrelated).unwrap();
    assert!(dets_o.is_empty(), "OmniOracleEntry must not leak stale last_observed to unrelated images");

    let _ = evaluate_omni_entry(&cfg, &mut stateless).unwrap();
    let (dets_s, _) = stateless.detect_static(&unrelated).unwrap();
    assert!(
        dets_s.is_empty(),
        "StatelessOracleVisionEntry must not leak stale last_observed to unrelated images"
    );
}

#[test]
fn golden_omni_fingerprint_and_stress_pixel_digests() {
    const RE_BLESS: &str = "omni benchmark output changed: if intended, bump \
                            folo_bench::omni::OMNI_BENCH_ENGINE_VERSION and re-bless tests/omni.rs";
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1, "{RE_BLESS}");

    fn fnv64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
    }

    // 1. Pin bit-identical zero-libm stress pixel digests across all 4 stress conditions on a fixed arena frame.
    let mut env = create_env("arena", EnvConfig { resolution: [64, 64], ..EnvConfig::default() }).unwrap();
    let frame = env.reset(123).frame;
    let boxes = env.render_boxes();
    let got_stress: Vec<u64> = SUPPORTED_STRESS_CONDITIONS
        .iter()
        .map(|name| {
            let cond = OmniStressCondition::parse(name).unwrap();
            let corrupted = apply_stress(&frame, &boxes, cond, 3, 0, 99).unwrap();
            fnv64(&corrupted.data)
        })
        .collect();
    const GOLDEN_STRESS_DIGESTS: [u64; 4] =
        [0x5fda544c76746e13, 0x916a6c5ae00145de, 0x29ad2c2d20585d56, 0x48a05d072cf43e15];
    assert_eq!(
        got_stress,
        GOLDEN_STRESS_DIGESTS,
        "{RE_BLESS}: stress=[{}]",
        got_stress.iter().map(|h| format!("0x{h:016x}")).collect::<Vec<_>>().join(", ")
    );

    // 2. Pin bit-identical 128-bit OmniEvalReport fingerprints across Linux and Windows CI.
    let cfg = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [64, 64],
        episodes: 2,
        context_len: 4,
        horizon: 8,
        forecast_horizons: vec![1, 2, 4, 8],
        stress_conditions: vec![
            ("occlusion".into(), 3),
            ("noise".into(), 3),
            ("low_light".into(), 3),
            ("motion_blur".into(), 3),
        ],
        counterfactual_pairs: 4,
        policy: PolicyKind::default(),
        seed: 7,
        eval_mpc_episodes: 1,
        continuous: false,
    };
    let oracle_rep = in_pool(1, &|| evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap());
    let copy_rep = in_pool(4, &|| evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap());
    let stateless_rep =
        in_pool(2, &|| evaluate_omni_entry(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap());

    const GOLDEN_ORACLE_FP: &str = "9b671deabd362bcb51c5658b9d19ca98";
    const GOLDEN_COPY_FP: &str = "c2e096ec2941f1e9f39c1f0e32775e6c";
    const GOLDEN_STATELESS_FP: &str = "14700320ba0adf9efba14623f4415843";
    assert_eq!(oracle_rep.fingerprint, GOLDEN_ORACLE_FP, "{RE_BLESS}: oracle={:?}", oracle_rep.fingerprint);
    assert_eq!(copy_rep.fingerprint, GOLDEN_COPY_FP, "{RE_BLESS}: copy={:?}", copy_rep.fingerprint);
    assert_eq!(
        stateless_rep.fingerprint, GOLDEN_STATELESS_FP,
        "{RE_BLESS}: stateless={:?}",
        stateless_rep.fingerprint
    );
}

#[test]
fn continuous_mode_runs_supported_envs_and_rejects_discrete_only_envs() {
    let cont_arena = OmniBenchConfig {
        env_name: "arena".into(),
        resolution: [32, 32],
        episodes: 1,
        context_len: 2,
        horizon: 4,
        forecast_horizons: vec![1, 4],
        stress_conditions: vec![("occlusion".into(), 2)],
        counterfactual_pairs: 2,
        policy: PolicyKind::default(),
        seed: 7,
        eval_mpc_episodes: 1,
        continuous: true,
    };
    let rep_cont = evaluate_omni_entry(&cont_arena, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(rep_cont.detection.map50, 1.0);
    assert_eq!(rep_cont.world.acs_accuracy, Some(1.0));
    assert!(rep_cont.mpc_episode_return.is_some());

    let disc_arena = OmniBenchConfig { continuous: false, ..cont_arena.clone() };
    let rep_disc = evaluate_omni_entry(&disc_arena, &mut OmniOracleEntry::new()).unwrap();
    assert_ne!(rep_cont.fingerprint, rep_disc.fingerprint);

    let bad_cont = OmniBenchConfig { env_name: "snake".into(), continuous: true, ..cont_arena };
    assert!(matches!(
        evaluate_omni_entry(&bad_cont, &mut OmniOracleEntry::new()),
        Err(OmniBenchError::Config(_))
    ));
}
