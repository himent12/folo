//! Integration, separation, determinism, golden-fingerprint, JSON-safety, and fork-parity tests for the
//! 4-axis world-model benchmark suite (`folo_bench::world`).

use folo_bench::world::{
    ConstantActionEntry, CopyLastEntry, HORIZON_ANCHORS, MAX_PSNR_DB, NoForkEntry, NoisyOracleEntry,
    OracleEnvEntry, WORLD_BENCH_ENGINE_VERSION, WorldBenchConfig, WorldBenchError, WorldBenchReport,
    WorldEntry, WorldRolloutContext, WorldStepPrediction, evaluate_world_entry, evaluate_world_suite,
};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag, PolicyKind};
use serde_json::Value;

fn fast_suite_config() -> WorldBenchConfig {
    WorldBenchConfig {
        envs: vec!["arena".into(), "breakout".into(), "drive".into()],
        resolution: [64, 64],
        context_len: 4,
        horizon: 16,
        episodes_per_env: 3,
        counterfactual_pairs: 4,
        counterfactual_horizon: 6,
        seed: 2026,
        policy: PolicyKind::default(),
        entity_color_tol: 36,
        continuous: None,
    }
}

fn tiny_env_cfg(env: &str) -> WorldBenchConfig {
    WorldBenchConfig {
        envs: vec![env.into()],
        resolution: [32, 32],
        context_len: 2,
        horizon: 4,
        episodes_per_env: 1,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        seed: 5,
        policy: PolicyKind::Expert,
        entity_color_tol: 36,
        continuous: None,
    }
}

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Checks both JSON values are equal (floats within `1e-12`), finite, and contain zero `null`s.
fn assert_json_close(a: &Value, b: &Value, path: &str) {
    match (a, b) {
        (Value::Null, _) | (_, Value::Null) => panic!("unexpected JSON null at {path}"),
        (Value::Number(x), Value::Number(y)) => {
            let (xf, yf) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!(xf.is_finite() && yf.is_finite() && (xf - yf).abs() <= 1e-12, "{path}: {xf} vs {yf}");
        }
        (Value::Array(xs), Value::Array(ys)) => {
            assert_eq!(xs.len(), ys.len(), "{path}");
            for (i, (x, y)) in xs.iter().zip(ys).enumerate() {
                assert_json_close(x, y, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(xm), Value::Object(ym)) => {
            assert_eq!(xm.len(), ym.len(), "{path}");
            for (k, x) in xm {
                assert_json_close(x, &ym[k], &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

/// Constant-output mock entry for negative / collapsed-output tests.
struct ConstEntry(WorldStepPrediction);
impl WorldEntry for ConstEntry {
    fn name(&self) -> &str {
        "const"
    }
    fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
        Ok(())
    }
    fn step(&mut self, _action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
        Ok(self.0.clone())
    }
}

/// Oracle wrapper with programmable reset and step hooks.
struct MapOracle<R, S> {
    inner: OracleEnvEntry,
    on_reset: R,
    on_step: S,
    allow_fork: bool,
}
impl<R: FnMut(&WorldRolloutContext), S: FnMut(&mut WorldStepPrediction)> MapOracle<R, S> {
    fn new(on_reset: R, on_step: S) -> Self {
        Self { inner: OracleEnvEntry::new(), on_reset, on_step, allow_fork: false }
    }
}
impl<R: FnMut(&WorldRolloutContext), S: FnMut(&mut WorldStepPrediction)> WorldEntry for MapOracle<R, S> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
        (self.on_reset)(ctx);
        self.inner.reset(ctx)
    }
    fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
        let mut pred = self.inner.step(action)?;
        (self.on_step)(&mut pred);
        Ok(pred)
    }
    fn fork(&self) -> Option<Box<dyn WorldEntry>> {
        self.allow_fork.then(|| self.inner.fork()).flatten()
    }
}

#[test]
fn oracle_vs_copy_last_separation() {
    let cfg = fast_suite_config();
    let mut oracle = OracleEnvEntry::new();
    let oracle_report = evaluate_world_suite(&cfg, &mut oracle).unwrap();
    let copy_report = evaluate_world_suite(&cfg, &mut CopyLastEntry::new()).unwrap();

    assert_eq!(oracle_report.engine_version, WORLD_BENCH_ENGINE_VERSION);
    assert_eq!(oracle_report.config_fingerprint(), copy_report.config_fingerprint());
    assert_eq!((oracle_report.envs.len(), copy_report.envs.len()), (3, 3));

    for (o, c) in oracle_report.envs.iter().zip(&copy_report.envs) {
        assert_eq!(o.env, c.env);
        assert_eq!(o.horizon.steps.len(), cfg.horizon as usize);
        assert_eq!(o.horizon.anchors.iter().map(|a| a.step).collect::<Vec<_>>(), [1, 4, 8, 16]);
        assert_eq!(
            (
                o.horizon.mean_psnr,
                o.horizon.mean_ssim,
                o.horizon.mean_l1,
                o.horizon.mean_mse,
                o.horizon.mean_motion_delta_error
            ),
            (MAX_PSNR_DB, 1.0, 0.0, 0.0, 0.0)
        );
        assert!(o.horizon.mean_copy_last_delta_psnr > 0.0);
        assert_eq!(
            (o.counterfactual.eligible_pairs, o.counterfactual.acs_accuracy),
            (cfg.counterfactual_pairs, Some(1.0))
        );
        assert!(
            o.counterfactual.gt_divergence > 0.0 && (o.counterfactual.divergence_ratio - 1.0).abs() < 1e-12
        );
        assert_eq!(
            (o.entity_tracking.mean_centroid_err_px, o.entity_tracking.presence_accuracy),
            (Some(0.0), 1.0)
        );
        assert!(o.entity_tracking.tracked_samples > 0);
        let rd = o.reward_done.as_ref().expect("oracle heads");
        assert_eq!(
            (rd.reward_mae, rd.reward_rmse, rd.done_precision, rd.done_recall, rd.done_f1),
            (Some(0.0), Some(0.0), None, None, None)
        );
        assert!(rd.nonzero_reward_sign_acc.is_none_or(|v| v == 1.0));

        assert!(
            c.horizon.steps.iter().all(|s| s.copy_last_delta_psnr.abs() < 1e-6 && s.motion_delta_l1 == 0.0)
        );
        assert!(c.horizon.mean_copy_last_delta_psnr.abs() < 1e-6);
        assert_eq!(
            (
                c.counterfactual.acs_divergence,
                c.counterfactual.acs_accuracy,
                c.counterfactual.divergence_ratio
            ),
            (0.0, Some(0.0), 0.0)
        );
        assert!(c.horizon.mean_psnr < o.horizon.mean_psnr && c.horizon.mean_ssim < o.horizon.mean_ssim);
        assert!(
            c.horizon.mean_l1 > o.horizon.mean_l1
                && c.horizon.mean_motion_delta_error > o.horizon.mean_motion_delta_error
        );
        assert!(
            c.entity_tracking.mean_centroid_err_px.unwrap() > o.entity_tracking.mean_centroid_err_px.unwrap()
        );
        assert_eq!(c.reward_done.as_ref().unwrap().done_f1, None);
    }

    let (os, cs) = (&oracle_report.summary, &copy_report.summary);
    assert_eq!(
        (
            os.mean_ssim,
            os.mean_l1,
            os.mean_motion_delta_error,
            os.acs_accuracy,
            os.mean_centroid_err_px,
            os.presence_accuracy,
            os.reward_mae,
            os.done_f1
        ),
        (1.0, 0.0, 0.0, Some(1.0), Some(0.0), 1.0, Some(0.0), None)
    );
    assert!(
        cs.mean_copy_last_delta_psnr.abs() < 1e-6
            && cs.mean_psnr < os.mean_psnr
            && cs.mean_ssim < os.mean_ssim
    );
    assert_eq!((cs.acs_divergence, cs.acs_accuracy), (0.0, Some(0.0)));
    assert!(cs.mean_centroid_err_px.unwrap() > os.mean_centroid_err_px.unwrap());

    // Action-blind simulator: sharp physics, yet caught by Axis 2 (ACS = 0).
    let const_report = evaluate_world_suite(&cfg, &mut ConstantActionEntry::new()).unwrap();
    assert_eq!((const_report.summary.acs_divergence, const_report.summary.acs_accuracy), (0.0, Some(0.0)));
    assert!(const_report.summary.mean_psnr > cs.mean_psnr);

    // Horizon 32 populates all 5 standard anchors [1, 4, 8, 16, 32].
    let cfg32 = WorldBenchConfig {
        envs: vec!["arena".into()],
        horizon: 32,
        episodes_per_env: 1,
        counterfactual_pairs: 1,
        counterfactual_horizon: 4,
        ..cfg
    };
    let env32 = evaluate_world_entry("arena", &cfg32, &mut oracle).unwrap();
    assert_eq!(env32.horizon.anchors.iter().map(|a| a.step).collect::<Vec<_>>(), HORIZON_ANCHORS);
}

#[test]
fn determinism_and_golden_fingerprint() {
    assert_eq!(WORLD_BENCH_ENGINE_VERSION, 1);
    let cfg = fast_suite_config();
    let run_oracle = || evaluate_world_suite(&cfg, &mut OracleEnvEntry::new()).unwrap();
    let run_copy = || evaluate_world_suite(&cfg, &mut CopyLastEntry::new()).unwrap();

    let (oracle_t1, copy_t1) = (in_pool(1, &run_oracle), in_pool(1, &run_copy));
    let (oracle_json, copy_json) =
        (serde_json::to_string(&oracle_t1).unwrap(), serde_json::to_string(&copy_t1).unwrap());
    let (oracle_fp, copy_fp) = (oracle_t1.fingerprint(), copy_t1.fingerprint());

    for threads in [1, 2, 3, 8] {
        let (o, c) = (in_pool(threads, &run_oracle), in_pool(threads, &run_copy));
        assert_eq!(
            (o.fingerprint(), serde_json::to_string(&o).unwrap()),
            (oracle_fp.clone(), oracle_json.clone())
        );
        assert_eq!(
            (c.fingerprint(), serde_json::to_string(&c).unwrap()),
            (copy_fp.clone(), copy_json.clone())
        );
    }

    const RE_BLESS: &str = "world benchmark output changed: if intended, bump \
                            folo_bench::world::WORLD_BENCH_ENGINE_VERSION and re-bless tests/world_bench.rs";
    const GOLDEN_ORACLE_FP: &str = "ef96530847006a52fb84510c0c66784b";
    const GOLDEN_COPY_FP: &str = "18524df8b1530b1ed9c10dcc133cfe4e";
    const GOLDEN_COPY_PSNR_BITS: u64 = 0x4034671abe7960bb; // 20.402751831658616
    const GOLDEN_COPY_SSIM_BITS: u64 = 0x3feb6389f061363d; // 0.8559007353703191
    const GOLDEN_COPY_CENTROID_BITS: u64 = 0x4014f941d07e521d; // 5.24341512461663

    assert_eq!(oracle_fp, GOLDEN_ORACLE_FP, "{RE_BLESS}: oracle={oracle_fp:?}");
    assert_eq!(copy_fp, GOLDEN_COPY_FP, "{RE_BLESS}: copy={copy_fp:?}");
    let centroid = copy_t1.summary.mean_centroid_err_px.unwrap();
    assert_eq!(copy_t1.summary.mean_psnr.to_bits(), GOLDEN_COPY_PSNR_BITS, "{RE_BLESS}");
    assert_eq!(copy_t1.summary.mean_ssim.to_bits(), GOLDEN_COPY_SSIM_BITS, "{RE_BLESS}");
    assert_eq!(centroid.to_bits(), GOLDEN_COPY_CENTROID_BITS, "{RE_BLESS}");
}

#[test]
fn config_validation_and_static_json_safety() {
    let base = fast_suite_config();
    assert_eq!(
        serde_json::from_str::<WorldBenchConfig>(&serde_json::to_string(&base).unwrap()).unwrap(),
        base
    );

    let invalid = [
        WorldBenchConfig { envs: vec![], ..base.clone() },
        WorldBenchConfig { envs: vec!["pong".into()], ..base.clone() },
        WorldBenchConfig { envs: vec!["arena".into(), "Arena".into()], ..base.clone() },
        WorldBenchConfig { resolution: [31, 64], ..base.clone() },
        WorldBenchConfig { resolution: [64, 16], ..base.clone() },
        WorldBenchConfig { resolution: [1025, 64], ..base.clone() },
        WorldBenchConfig { resolution: [1024, 1024], episodes_per_env: 50, horizon: 100, ..base.clone() },
        WorldBenchConfig {
            resolution: [1024, 1024],
            context_len: 1,
            horizon: 1,
            episodes_per_env: 1,
            counterfactual_pairs: 1,
            counterfactual_horizon: 80,
            ..base.clone()
        },
        WorldBenchConfig { context_len: 0, ..base.clone() },
        WorldBenchConfig { horizon: 0, ..base.clone() },
        WorldBenchConfig { episodes_per_env: 0, ..base.clone() },
        WorldBenchConfig { counterfactual_pairs: 2, counterfactual_horizon: 0, ..base.clone() },
        WorldBenchConfig { policy: PolicyKind::Random { sticky_prob: -0.1 }, ..base.clone() },
        WorldBenchConfig { policy: PolicyKind::Random { sticky_prob: f32::NAN }, ..base.clone() },
        WorldBenchConfig {
            policy: PolicyKind::Mixed { expert_prob: 1.5, sticky_prob: 0.5, edge_probe_prob: 0.1 },
            ..base.clone()
        },
    ];
    let mut oracle = OracleEnvEntry::new();
    for bad in invalid {
        assert!(
            matches!(evaluate_world_suite(&bad, &mut oracle), Err(WorldBenchError::Config(_))),
            "{bad:?}"
        );
    }

    let tiny = WorldBenchConfig {
        envs: vec!["arena".into()],
        horizon: 2,
        episodes_per_env: 1,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        ..base.clone()
    };
    for mut bad_entry in [
        ConstEntry(WorldStepPrediction { frame: Image::new(16, 16, [0; 3]), reward: None, done: None }),
        ConstEntry(WorldStepPrediction {
            frame: Image::new(64, 64, [0; 3]),
            reward: Some(f32::NAN),
            done: None,
        }),
    ] {
        assert!(matches!(evaluate_world_suite(&tiny, &mut bad_entry), Err(WorldBenchError::Entry(_))));
    }

    // Exact static frames (Breakout post-miss) cap PSNR cleanly without Inf - Inf.
    let static_cfg = WorldBenchConfig {
        context_len: 120,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 0.99 },
        ..tiny_env_cfg("breakout")
    };
    let static_rep = evaluate_world_suite(&static_cfg, &mut oracle).unwrap();
    assert_eq!(
        (
            static_rep.envs[0].horizon.mean_copy_last_psnr,
            static_rep.envs[0].horizon.mean_copy_last_delta_psnr
        ),
        (MAX_PSNR_DB, 0.0)
    );

    let mut entries: Vec<Box<dyn WorldEntry>> = vec![
        Box::new(OracleEnvEntry::new()),
        Box::new(CopyLastEntry::new()),
        Box::new(NoisyOracleEntry::new(9, 4).with_heads(false, false)),
    ];
    for entry in &mut entries {
        for cfg in [&base, &static_cfg] {
            let report = evaluate_world_suite(cfg, entry.as_mut()).unwrap();
            assert!(report.is_finite());
            let json = serde_json::to_string(&report).unwrap();
            let val: Value = serde_json::from_str(&json).unwrap();
            assert_json_close(&val, &val, entry.name());
            let back: WorldBenchReport = serde_json::from_str(&json).unwrap();
            assert_eq!(back.config_fingerprint(), report.config_fingerprint());
            assert_json_close(
                &serde_json::to_value(&back).unwrap(),
                &serde_json::to_value(&report).unwrap(),
                entry.name(),
            );
        }
    }
}

#[test]
fn counterfactual_fork_vs_reset_parity() {
    let cfg = fast_suite_config();
    for (mut a, mut b) in [
        (
            Box::new(OracleEnvEntry::new()) as Box<dyn WorldEntry>,
            Box::new(NoForkEntry(OracleEnvEntry::new())) as Box<dyn WorldEntry>,
        ),
        (Box::new(NoisyOracleEntry::new(77, 12)), Box::new(NoForkEntry(NoisyOracleEntry::new(77, 12)))),
    ] {
        let (ra, rb) = (
            evaluate_world_suite(&cfg, a.as_mut()).unwrap(),
            evaluate_world_suite(&cfg, b.as_mut()).unwrap(),
        );
        assert_eq!((ra.fingerprint(), &ra), (rb.fingerprint(), &rb));
    }

    let one_env = WorldBenchConfig {
        envs: vec!["arena".into()],
        episodes_per_env: 2,
        counterfactual_pairs: 4,
        counterfactual_horizon: 4,
        horizon: 4,
        ..cfg
    };
    let (mut fork_resets, mut reset_resets) = (0usize, 0usize);
    let mut c_fork = MapOracle {
        inner: OracleEnvEntry::new(),
        on_reset: |_: &WorldRolloutContext| fork_resets += 1,
        on_step: |_: &mut WorldStepPrediction| {},
        allow_fork: true,
    };
    let mut c_reset = MapOracle {
        inner: OracleEnvEntry::new(),
        on_reset: |_: &WorldRolloutContext| reset_resets += 1,
        on_step: |_: &mut WorldStepPrediction| {},
        allow_fork: false,
    };
    assert_eq!(
        evaluate_world_entry("arena", &one_env, &mut c_fork).unwrap(),
        evaluate_world_entry("arena", &one_env, &mut c_reset).unwrap()
    );
    assert_eq!((fork_resets, reset_resets), (2 + 4, 2 + 4 * 2));
}

#[test]
fn benchmark_edge_cases_and_regression_guards() {
    let mut oracle = OracleEnvEntry::new();

    // 1. Uninformative terminal counterfactual pairs excluded from ACS accuracy.
    let term_cf = WorldBenchConfig {
        context_len: 120,
        counterfactual_pairs: 2,
        counterfactual_horizon: 4,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        ..tiny_env_cfg("breakout")
    };
    let term_rep = evaluate_world_suite(&term_cf, &mut oracle).unwrap();
    assert_eq!(
        (
            term_rep.envs[0].counterfactual.pairs,
            term_rep.envs[0].counterfactual.eligible_pairs,
            term_rep.envs[0].counterfactual.acs_accuracy,
            term_rep.summary.acs_accuracy
        ),
        (2, 0, None, None)
    );
    let term_val = serde_json::to_value(&term_rep).unwrap();
    assert_json_close(&term_val, &term_val, "terminal_cf");

    // 2. Arena HUD isolation: erasing playfield stars reduces recall despite gold HUD bar; painting HUD doesn't affect tracking even at tol 150.
    let arena_hud_cfg = WorldBenchConfig {
        resolution: [64, 64],
        context_len: 40,
        horizon: 8,
        episodes_per_env: 2,
        seed: 7,
        ..tiny_env_cfg("arena")
    };
    let mut eraser = MapOracle::new(
        |_| {},
        |pred| {
            let (w, h) = (pred.frame.width as usize, pred.frame.height as usize);
            let top_y = ((h as f32 * 0.09).max((w.min(h) as f32 * 0.04).max(3.0) + 4.0) as usize).min(h);
            for px in pred.frame.data[top_y * w * 3..].chunks_exact_mut(3) {
                if px[0].abs_diff(250) <= 45 && px[1].abs_diff(210) <= 45 && px[2].abs_diff(35) <= 45 {
                    px.copy_from_slice(&[28, 33, 43]);
                }
            }
        },
    );
    assert!(
        evaluate_world_entry("arena", &arena_hud_cfg, &mut eraser).unwrap().entity_tracking.presence_recall
            < 1.0
    );

    let tiny_arena = tiny_env_cfg("arena");
    let mut hud_paint = MapOracle::new(
        |_| {},
        |pred| {
            let (w, h) = (pred.frame.width as usize, pred.frame.height as usize);
            let top_y = ((h as f32 * 0.09).max((w.min(h) as f32 * 0.04).max(3.0) + 4.0) as usize).min(h);
            for px in pred.frame.data[..top_y * w * 3].chunks_exact_mut(3) {
                px.copy_from_slice(&[115, 130, 150]);
            }
        },
    );
    let hud_rep = evaluate_world_entry(
        "arena",
        &WorldBenchConfig { entity_color_tol: 150, ..tiny_arena.clone() },
        &mut hud_paint,
    )
    .unwrap();
    assert_eq!(
        (hud_rep.entity_tracking.mean_centroid_err_px, hud_rep.entity_tracking.presence_accuracy),
        (Some(0.0), 1.0)
    );

    // 3. Breakout natural termination separation + post-terminal tail (one-shot F1 == 1.0 vs 1-step-late F1 == 0.0).
    let brk_term = WorldBenchConfig {
        horizon: 80,
        episodes_per_env: 2,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        ..tiny_env_cfg("breakout")
    };
    let o_rd = evaluate_world_entry("breakout", &brk_term, &mut oracle).unwrap().reward_done.unwrap();
    let c_rd =
        evaluate_world_entry("breakout", &brk_term, &mut CopyLastEntry::new()).unwrap().reward_done.unwrap();
    assert_eq!((o_rd.done_precision, o_rd.done_recall, o_rd.done_f1), (Some(1.0), Some(1.0), Some(1.0)));
    assert_eq!((c_rd.done_precision, c_rd.done_recall, c_rd.done_f1), (Some(0.0), Some(0.0), Some(0.0)));

    for (delay, want) in [(false, Some(1.0)), (true, Some(0.0))] {
        let state = std::cell::Cell::new((false, false));
        let mut entry = MapOracle::new(
            |_| state.set((false, false)),
            |pred| {
                let (seen, prev) = state.get();
                let is_term = matches!(pred.done, Some(DoneFlag::Terminated));
                let emitted = if delay {
                    if prev { DoneFlag::Terminated } else { DoneFlag::Running }
                } else if is_term && !seen {
                    DoneFlag::Terminated
                } else {
                    DoneFlag::Running
                };
                state.set((seen || is_term, is_term));
                pred.done = Some(emitted);
            },
        );
        assert_eq!(
            evaluate_world_entry("breakout", &brk_term, &mut entry).unwrap().reward_done.unwrap().done_f1,
            want
        );
    }

    // 4. Hallucinated Done + blank frame Axis 3 collapse.
    let mut always_term = ConstEntry(WorldStepPrediction {
        frame: Image::new(32, 32, [0; 3]),
        reward: None,
        done: Some(DoneFlag::Terminated),
    });
    let hall = evaluate_world_entry("arena", &tiny_arena, &mut always_term).unwrap();
    assert_eq!(
        (
            hall.entity_tracking.matched_samples,
            hall.entity_tracking.presence_accuracy,
            hall.entity_tracking.mean_centroid_err_px
        ),
        (0, 0.0, None)
    );
    let h_rd = hall.reward_done.unwrap();
    assert_eq!((h_rd.done_precision, h_rd.done_recall, h_rd.done_f1), (Some(0.0), None, Some(0.0)));

    // 5. Selective per-step and cross-env head omission rejected; `check_finite` catches NaN policy.
    for toggle_done in [false, true] {
        let step = std::cell::Cell::new(0usize);
        let mut sel = MapOracle::new(
            |_| step.set(0),
            |pred| {
                let emit = step.get().is_multiple_of(2);
                step.set(step.get() + 1);
                pred.reward = (!toggle_done && emit).then_some(0.0);
                pred.done = (toggle_done && emit).then_some(DoneFlag::Running);
            },
        );
        assert!(matches!(
            evaluate_world_entry("arena", &tiny_arena, &mut sel),
            Err(WorldBenchError::Entry(_))
        ));
    }
    let emit_heads = std::cell::Cell::new(true);
    let mut env_sel = MapOracle::new(
        |ctx| emit_heads.set(ctx.env_name == "arena"),
        |pred| {
            if !emit_heads.get() {
                (pred.reward, pred.done) = (None, None);
            }
        },
    );
    let two_env =
        WorldBenchConfig { envs: vec!["arena".into(), "breakout".into()], horizon: 2, ..tiny_arena.clone() };
    assert!(matches!(evaluate_world_suite(&two_env, &mut env_sel), Err(WorldBenchError::Entry(_))));

    let mut polluted = evaluate_world_suite(&tiny_arena, &mut oracle).unwrap();
    assert!(polluted.check_finite().is_ok());
    polluted.config.policy = PolicyKind::Random { sticky_prob: f32::NAN };
    assert!(!polluted.is_finite() && polluted.check_finite().is_err());
}
