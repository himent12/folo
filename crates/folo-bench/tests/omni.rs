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
        eval_autonomous_forecast: false,
        eval_passive_stress: false,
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
        eval_mpc_episodes: 0,
        continuous: false,
        eval_autonomous_forecast: false,
        eval_passive_stress: false,
    }
}

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Configurable wrapper over `OmniOracleEntry` used to test timing isolation, fork fallback,
/// invalid outputs, MPC action validation, and anti-gaming guards without per-test boilerplate.
struct HookOmni {
    inner: Box<dyn OmniEntry>,
    allow_fork: bool,
    resets: usize,
    step_in_rollout: usize,
    detect_override: Option<(Vec<Detection>, f64)>,
    detect_ms: Option<f64>,
    rollout_ms: Option<f64>,
    drop_frames_from_reset: Option<usize>,
    bad_rollout_mode: u8,
    suppress_after_step0: Option<Vec<Detection>>,
    mpc_action: Option<Action>,
    plans: Vec<WorldRolloutContext>,
}

impl HookOmni {
    fn oracle() -> Self {
        Self {
            inner: Box::new(OmniOracleEntry::new()),
            allow_fork: true,
            resets: 0,
            step_in_rollout: 0,
            detect_override: None,
            detect_ms: None,
            rollout_ms: None,
            drop_frames_from_reset: None,
            bad_rollout_mode: 0,
            suppress_after_step0: None,
            mpc_action: None,
            plans: Vec::new(),
        }
    }
}

impl OmniEntry for HookOmni {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
        if let Some(ov) = &self.detect_override {
            return Ok(ov.clone());
        }
        let (d, ms) = self.inner.detect_static(frame)?;
        Ok((d, self.detect_ms.unwrap_or(ms)))
    }
    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
        self.resets += 1;
        self.step_in_rollout = 0;
        self.inner.reset(ctx)
    }
    fn step_observe(
        &mut self,
        frame: &Image,
        prev: Option<&Action>,
    ) -> folo_bench::omni::Result<Vec<Detection>> {
        self.inner.step_observe(frame, prev)
    }
    fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
        let mut out = self.inner.step_rollout(action)?;
        if let Some(ms) = self.rollout_ms {
            out.step_ms = ms;
        }
        if self.drop_frames_from_reset.is_some_and(|n| self.resets >= n) {
            out.frame = None;
        }
        match self.bad_rollout_mode {
            1 => out.frame = Some(Image::new(16, 16, [0; 3])),
            2 => {
                out.frame = None;
                out.reward = Some(f32::NAN);
            }
            3 => {
                out.frame = None;
                out.reward = None;
                out.done = Some(DoneFlag::Running);
            }
            _ => {}
        }
        if self.step_in_rollout >= 1
            && let Some(dets) = &self.suppress_after_step0
        {
            out.anticipated_detections = dets.clone();
        }
        self.step_in_rollout += 1;
        Ok(out)
    }
    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        if !self.allow_fork {
            return None;
        }
        self.inner.fork().map(|inner| {
            Box::new(Self {
                inner,
                allow_fork: self.allow_fork,
                resets: self.resets,
                step_in_rollout: self.step_in_rollout,
                detect_override: self.detect_override.clone(),
                detect_ms: self.detect_ms,
                rollout_ms: self.rollout_ms,
                drop_frames_from_reset: self.drop_frames_from_reset,
                bad_rollout_mode: self.bad_rollout_mode,
                suppress_after_step0: self.suppress_after_step0.clone(),
                mpc_action: self.mpc_action.clone(),
                plans: self.plans.clone(),
            }) as Box<dyn OmniEntry>
        })
    }
    fn plan_action(
        &mut self,
        ctx: &WorldRolloutContext,
        env_name: &str,
    ) -> folo_bench::omni::Result<Option<(Action, f64)>> {
        self.plans.push(ctx.clone());
        if let Some(act) = &self.mpc_action {
            return Ok(Some((act.clone(), 0.2)));
        }
        self.inner.plan_action(ctx, env_name)
    }
}

#[test]
fn mpc_context_is_the_trailing_window_of_the_full_replay() {
    for context_len in [1, 4] {
        let cfg = OmniBenchConfig { context_len, eval_mpc_episodes: 1, ..tiny_config("arena") };
        let mut entry = HookOmni::oracle();
        evaluate_omni_entry(&cfg, &mut entry).unwrap();
        assert!(entry.plans.len() > context_len);
        for (step, ctx) in entry.plans.iter().enumerate() {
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
    assert!(copy.world.copy_last_delta_psnr.unwrap().abs() < 1e-9);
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
        let run = || evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
        let (r1, r2, r4) = (in_pool(1, &run), in_pool(1, &run), in_pool(4, &run));
        assert_eq!((&r1, &r1), (&r2, &r4));
        let back: OmniEvalReport = serde_json::from_str(&serde_json::to_string(&r1).unwrap()).unwrap();
        assert_eq!(back, r1);
    }

    let cfg = fast_config("arena");
    let fast = evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
    let mut slow_entry = HookOmni::oracle();
    (slow_entry.detect_ms, slow_entry.rollout_ms) = (Some(9.5), Some(12.5));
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
        assert!(matches!(evaluate_omni_entry(&bad, &mut oracle), Err(OmniBenchError::Config(_))), "{bad:?}");
    }

    let short = evaluate_omni_entry(
        &OmniBenchConfig { horizon: 3, forecast_horizons: vec![1, 2, 4, 8], ..base.clone() },
        &mut oracle,
    )
    .unwrap();
    assert_eq!(short.forecast.iter().map(|f| f.horizon).collect::<Vec<_>>(), [1, 2]);

    // Fork vs reset parity.
    let mut no_fork = HookOmni::oracle();
    no_fork.allow_fork = false;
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
    assert!(matches!(
        evaluate_omni_entry(
            &OmniBenchConfig { env_name: "snake".into(), ..cont },
            &mut OmniOracleEntry::new()
        ),
        Err(OmniBenchError::Config(_))
    ));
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
        assert!(matches!(apply_stress(&frame, &boxes, cond, 0, 0, 99), Err(OmniBenchError::Config(_))));
        assert!(matches!(apply_stress(&frame, &boxes, cond, 6, 0, 99), Err(OmniBenchError::Config(_))));
    }

    // 2. Entry validation (bad frame, NaN reward, negative latency) & malformed box sanitization.
    let tiny = tiny_config("arena");
    for (mode, neg_lat) in [(1, false), (2, false), (3, true)] {
        let mut bad = HookOmni::oracle();
        bad.bad_rollout_mode = mode;
        if neg_lat {
            bad.detect_override = Some((vec![], -1.0));
        }
        assert!(matches!(evaluate_omni_entry(&tiny, &mut bad), Err(OmniBenchError::Entry(_))));
    }
    let mut malformed = HookOmni::oracle();
    malformed.bad_rollout_mode = 3;
    malformed.detect_override = Some((
        vec![
            Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: f32::NAN, class: 0 },
            Detection { bbox: Xyxy::new(20.0, 10.0, 10.0, 20.0), score: 0.9, class: 0 },
            Detection { bbox: Xyxy::new(10.0, 10.0, 20.0, 20.0), score: 0.9, class: 999 },
        ],
        0.1,
    ));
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
    for bad_action in [
        Action::Continuous(vec![f32::NAN, 0.0]),
        Action::Continuous(vec![f32::INFINITY, 0.0]),
        Action::Continuous(vec![0.0]),
        Action::Discrete(0),
    ] {
        let mut e = HookOmni::oracle();
        e.mpc_action = Some(bad_action);
        assert!(matches!(evaluate_omni_entry(&drive_mpc, &mut e), Err(OmniBenchError::Entry(_))));
    }
    let mut bad_disc = HookOmni::oracle();
    bad_disc.mpc_action = Some(Action::Discrete(999));
    assert!(matches!(
        evaluate_omni_entry(&OmniBenchConfig { env_name: "arena".into(), ..drive_mpc }, &mut bad_disc),
        Err(OmniBenchError::Entry(_))
    ));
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
        let mut drop_frames = HookOmni::oracle();
        drop_frames.resets = start_reset;
        drop_frames.drop_frames_from_reset = Some(3);
        assert!(matches!(evaluate_omni_entry(&cf_cfg, &mut drop_frames), Err(OmniBenchError::Entry(_))));
    }
    for dets in
        [vec![], vec![Detection { bbox: Xyxy::new(100.0, 100.0, 120.0, 120.0), score: 0.99, class: 0 }]]
    {
        let mut sup = HookOmni::oracle();
        sup.allow_fork = false;
        sup.suppress_after_step0 = Some(dets);
        assert_eq!(evaluate_omni_entry(&cf_cfg, &mut sup).unwrap().world.object_acs_accuracy, Some(0.0));
    }

    // 6. Uninitialized rollout rejection & detect_static isolation from stale last_observed.
    let mut stateless = StatelessOracleVisionEntry::new();
    assert!(matches!(stateless.step_rollout(&Action::Discrete(0)), Err(OmniBenchError::Entry(_))));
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

    fn fnv64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
    }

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
