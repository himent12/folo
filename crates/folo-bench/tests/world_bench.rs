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

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

fn assert_no_json_nulls(val: &Value, path: &str) {
    match val {
        Value::Null => panic!("unexpected JSON null at {path}"),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                assert_no_json_nulls(item, &format!("{path}[{i}]"));
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                assert_no_json_nulls(v, &format!("{path}.{k}"));
            }
        }
        Value::Number(n) => {
            let f = n.as_f64().expect("JSON number should parse as f64");
            assert!(f.is_finite(), "non-finite JSON number at {path}: {n}");
        }
        Value::Bool(_) | Value::String(_) => {}
    }
}

fn assert_close(a: f64, b: f64, label: &str) {
    assert!((a - b).abs() <= 1e-12, "{label}: {a} vs {b} (diff {})", (a - b).abs());
}

fn assert_opt_close(a: Option<f64>, b: Option<f64>, label: &str) {
    match (a, b) {
        (Some(x), Some(y)) => assert_close(x, y, label),
        (None, None) => {}
        _ => panic!("{label}: {a:?} vs {b:?}"),
    }
}

fn assert_report_roundtrip_eq(got: &WorldBenchReport, want: &WorldBenchReport) {
    assert_eq!(got.engine_version, want.engine_version);
    assert_eq!(got.entry_name, want.entry_name);
    assert_eq!(got.config, want.config);
    assert_eq!(got.config_fingerprint(), want.config_fingerprint());
    assert_eq!(got.envs.len(), want.envs.len());
    for (g, w) in got.envs.iter().zip(&want.envs) {
        assert_eq!(g.env, w.env);
        assert_eq!(g.entry_name, w.entry_name);
        assert_eq!(g.resolution, w.resolution);
        assert_eq!(g.episodes, w.episodes);
        assert_eq!(g.horizon.steps.len(), w.horizon.steps.len());
        assert_eq!(g.horizon.anchors.len(), w.horizon.anchors.len());
        for (gs, ws) in g.horizon.steps.iter().zip(&w.horizon.steps) {
            assert_eq!(gs.step, ws.step);
            assert_close(gs.psnr, ws.psnr, "step.psnr");
            assert_close(gs.ssim, ws.ssim, "step.ssim");
            assert_close(gs.l1, ws.l1, "step.l1");
            assert_close(gs.mse, ws.mse, "step.mse");
            assert_close(gs.motion_delta_l1, ws.motion_delta_l1, "step.motion_delta_l1");
            assert_close(gs.motion_delta_error, ws.motion_delta_error, "step.motion_delta_error");
            assert_close(gs.copy_last_psnr, ws.copy_last_psnr, "step.copy_last_psnr");
            assert_close(gs.copy_last_delta_psnr, ws.copy_last_delta_psnr, "step.copy_last_delta_psnr");
        }
        assert_eq!(g.counterfactual.pairs, w.counterfactual.pairs);
        assert_eq!(g.counterfactual.eligible_pairs, w.counterfactual.eligible_pairs);
        assert_eq!(g.counterfactual.horizon, w.counterfactual.horizon);
        assert_opt_close(g.counterfactual.acs_accuracy, w.counterfactual.acs_accuracy, "acs_accuracy");
        assert_close(g.counterfactual.acs_divergence, w.counterfactual.acs_divergence, "acs_divergence");
        assert_close(g.counterfactual.gt_divergence, w.counterfactual.gt_divergence, "gt_divergence");
        assert_close(
            g.counterfactual.divergence_ratio,
            w.counterfactual.divergence_ratio,
            "divergence_ratio",
        );
        assert_eq!(g.entity_tracking.tracked_samples, w.entity_tracking.tracked_samples);
        assert_eq!(g.entity_tracking.matched_samples, w.entity_tracking.matched_samples);
        assert_opt_close(
            g.entity_tracking.mean_centroid_err_px,
            w.entity_tracking.mean_centroid_err_px,
            "mean_centroid_err_px",
        );
        assert_close(
            g.entity_tracking.presence_accuracy,
            w.entity_tracking.presence_accuracy,
            "presence_accuracy",
        );
        assert_eq!(g.reward_done.is_some(), w.reward_done.is_some());
        if let (Some(gr), Some(wr)) = (&g.reward_done, &w.reward_done) {
            assert_eq!(gr.reward_samples, wr.reward_samples);
            assert_eq!(gr.nonzero_reward_samples, wr.nonzero_reward_samples);
            assert_eq!(gr.done_samples, wr.done_samples);
            assert_opt_close(gr.reward_mae, wr.reward_mae, "reward_mae");
            assert_opt_close(gr.reward_rmse, wr.reward_rmse, "reward_rmse");
            assert_opt_close(
                gr.nonzero_reward_sign_acc,
                wr.nonzero_reward_sign_acc,
                "nonzero_reward_sign_acc",
            );
            assert_opt_close(gr.done_precision, wr.done_precision, "done_precision");
            assert_opt_close(gr.done_recall, wr.done_recall, "done_recall");
            assert_opt_close(gr.done_f1, wr.done_f1, "done_f1");
        }
    }
    assert_close(got.summary.mean_psnr, want.summary.mean_psnr, "summary.mean_psnr");
    assert_close(got.summary.mean_ssim, want.summary.mean_ssim, "summary.mean_ssim");
    assert_close(got.summary.mean_l1, want.summary.mean_l1, "summary.mean_l1");
    assert_opt_close(got.summary.acs_accuracy, want.summary.acs_accuracy, "summary.acs_accuracy");
    assert_opt_close(
        got.summary.mean_centroid_err_px,
        want.summary.mean_centroid_err_px,
        "summary.mean_centroid_err_px",
    );
    assert_eq!(got.summary.tracked_samples, want.summary.tracked_samples);
}

#[test]
fn oracle_vs_copy_last_separation() {
    let cfg = fast_suite_config();

    let mut oracle = OracleEnvEntry::new();
    let oracle_report = evaluate_world_suite(&cfg, &mut oracle).unwrap();

    let mut copy_last = CopyLastEntry::new();
    let copy_report = evaluate_world_suite(&cfg, &mut copy_last).unwrap();

    assert_eq!(oracle_report.engine_version, WORLD_BENCH_ENGINE_VERSION);
    assert_eq!(oracle_report.config_fingerprint(), copy_report.config_fingerprint());
    assert_eq!(oracle_report.envs.len(), 3);
    assert_eq!(copy_report.envs.len(), 3);

    // Oracle upper-bound invariants on every environment and the aggregate summary.
    for env in &oracle_report.envs {
        assert_eq!(env.horizon.steps.len(), cfg.horizon as usize);
        let anchor_steps: Vec<u32> = env.horizon.anchors.iter().map(|a| a.step).collect();
        assert_eq!(anchor_steps, vec![1, 4, 8, 16], "env {}", env.env);

        assert_eq!(env.horizon.mean_psnr, MAX_PSNR_DB, "env {}", env.env);
        assert_eq!(env.horizon.mean_ssim, 1.0, "env {}", env.env);
        assert_eq!(env.horizon.mean_l1, 0.0, "env {}", env.env);
        assert_eq!(env.horizon.mean_mse, 0.0, "env {}", env.env);
        assert_eq!(env.horizon.mean_motion_delta_error, 0.0, "env {}", env.env);
        assert!(env.horizon.mean_copy_last_delta_psnr > 0.0, "env {}", env.env);

        assert_eq!(env.counterfactual.eligible_pairs, cfg.counterfactual_pairs, "env {}", env.env);
        assert_eq!(env.counterfactual.acs_accuracy, Some(1.0), "env {}", env.env);
        assert!(env.counterfactual.gt_divergence > 0.0, "env {}", env.env);
        assert!(
            (env.counterfactual.divergence_ratio - 1.0).abs() < 1e-12,
            "env {} divergence_ratio={}",
            env.env,
            env.counterfactual.divergence_ratio
        );

        assert_eq!(env.entity_tracking.mean_centroid_err_px, Some(0.0), "env {}", env.env);
        assert_eq!(env.entity_tracking.presence_accuracy, 1.0, "env {}", env.env);
        assert!(env.entity_tracking.tracked_samples > 0, "env {}", env.env);

        let rd = env.reward_done.as_ref().expect("oracle emits rewards and dones");
        assert_eq!(rd.reward_mae, Some(0.0), "env {}", env.env);
        assert_eq!(rd.reward_rmse, Some(0.0), "env {}", env.env);
        if let Some(sign) = rd.nonzero_reward_sign_acc {
            assert_eq!(sign, 1.0, "env {}", env.env);
        }
        // Short 16-step rollouts do not trigger natural `DoneFlag::Terminated` (nor artificial truncation).
        assert_eq!(rd.done_precision, None, "env {}", env.env);
        assert_eq!(rd.done_recall, None, "env {}", env.env);
        assert_eq!(rd.done_f1, None, "env {}", env.env);
    }

    let os = &oracle_report.summary;
    assert_eq!(os.mean_ssim, 1.0);
    assert_eq!(os.mean_l1, 0.0);
    assert_eq!(os.mean_motion_delta_error, 0.0);
    assert_eq!(os.acs_accuracy, Some(1.0));
    assert_eq!(os.mean_centroid_err_px, Some(0.0));
    assert_eq!(os.presence_accuracy, 1.0);
    assert_eq!(os.reward_mae, Some(0.0));
    assert_eq!(os.done_f1, None);

    // CopyLast baseline invariants and strict separation from Oracle.
    for (o_env, c_env) in oracle_report.envs.iter().zip(&copy_report.envs) {
        assert_eq!(o_env.env, c_env.env);
        for s in &c_env.horizon.steps {
            assert!(
                s.copy_last_delta_psnr.abs() < 1e-6,
                "env {} step {} copy_last_delta_psnr={}",
                c_env.env,
                s.step,
                s.copy_last_delta_psnr
            );
            assert_eq!(s.motion_delta_l1, 0.0);
        }
        assert!(c_env.horizon.mean_copy_last_delta_psnr.abs() < 1e-6);
        assert_eq!(c_env.counterfactual.acs_divergence, 0.0, "env {}", c_env.env);
        assert_eq!(c_env.counterfactual.acs_accuracy, Some(0.0), "env {}", c_env.env);
        assert_eq!(c_env.counterfactual.divergence_ratio, 0.0, "env {}", c_env.env);

        assert!(c_env.horizon.mean_psnr < o_env.horizon.mean_psnr, "env {}", c_env.env);
        assert!(c_env.horizon.mean_ssim < o_env.horizon.mean_ssim, "env {}", c_env.env);
        assert!(c_env.horizon.mean_l1 > o_env.horizon.mean_l1, "env {}", c_env.env);
        assert!(
            c_env.horizon.mean_motion_delta_error > o_env.horizon.mean_motion_delta_error,
            "env {}",
            c_env.env
        );
        assert!(
            c_env.entity_tracking.mean_centroid_err_px.unwrap()
                > o_env.entity_tracking.mean_centroid_err_px.unwrap(),
            "env {}",
            c_env.env
        );
        let rd = c_env.reward_done.as_ref().expect("copy-last emits 0 reward and Running");
        assert_eq!(rd.done_f1, None, "env {}", c_env.env);
    }

    let cs = &copy_report.summary;
    assert!(cs.mean_copy_last_delta_psnr.abs() < 1e-6);
    assert_eq!(cs.acs_divergence, 0.0);
    assert_eq!(cs.acs_accuracy, Some(0.0));
    assert!(cs.mean_psnr < os.mean_psnr);
    assert!(cs.mean_ssim < os.mean_ssim);
    assert!(cs.mean_centroid_err_px.unwrap() > os.mean_centroid_err_px.unwrap());

    // Action-blind simulator: sharp physics, yet caught decisively by Axis 2 (ACS = 0).
    let mut const_act = ConstantActionEntry::new();
    let const_report = evaluate_world_suite(&cfg, &mut const_act).unwrap();
    assert_eq!(const_report.summary.acs_divergence, 0.0);
    assert_eq!(const_report.summary.acs_accuracy, Some(0.0));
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
    let anchors32: Vec<u32> = env32.horizon.anchors.iter().map(|a| a.step).collect();
    assert_eq!(anchors32, HORIZON_ANCHORS.to_vec());
}

#[test]
fn determinism_and_golden_fingerprint() {
    assert_eq!(WORLD_BENCH_ENGINE_VERSION, 1);

    let cfg = fast_suite_config();

    let run_oracle = || {
        let mut entry = OracleEnvEntry::new();
        evaluate_world_suite(&cfg, &mut entry).unwrap()
    };
    let run_copy = || {
        let mut entry = CopyLastEntry::new();
        evaluate_world_suite(&cfg, &mut entry).unwrap()
    };

    let oracle_t1 = in_pool(1, &run_oracle);
    let oracle_json_t1 = serde_json::to_string(&oracle_t1).unwrap();
    let oracle_fp_t1 = oracle_t1.fingerprint();

    let copy_t1 = in_pool(1, &run_copy);
    let copy_json_t1 = serde_json::to_string(&copy_t1).unwrap();
    let copy_fp_t1 = copy_t1.fingerprint();

    // Identical across repeated runs and rayon thread counts (1, 2, 3, 8).
    for threads in [1, 2, 3, 8] {
        let o = in_pool(threads, &run_oracle);
        assert_eq!(o.fingerprint(), oracle_fp_t1, "oracle fingerprint differs at {threads} threads");
        assert_eq!(
            serde_json::to_string(&o).unwrap(),
            oracle_json_t1,
            "oracle JSON differs at {threads} threads"
        );

        let c = in_pool(threads, &run_copy);
        assert_eq!(c.fingerprint(), copy_fp_t1, "copy-last fingerprint differs at {threads} threads");
        assert_eq!(
            serde_json::to_string(&c).unwrap(),
            copy_json_t1,
            "copy-last JSON differs at {threads} threads"
        );
    }

    const RE_BLESS: &str = "world benchmark output changed: if intended, bump \
                            folo_bench::world::WORLD_BENCH_ENGINE_VERSION and re-bless tests/world_bench.rs";
    const GOLDEN_ORACLE_FP: &str = "ef96530847006a52fb84510c0c66784b";
    const GOLDEN_COPY_FP: &str = "18524df8b1530b1ed9c10dcc133cfe4e";
    const GOLDEN_COPY_PSNR_BITS: u64 = 0x4034671abe7960bb; // 20.402751831658616
    const GOLDEN_COPY_SSIM_BITS: u64 = 0x3feb6389f061363d; // 0.8559007353703191
    const GOLDEN_COPY_CENTROID_BITS: u64 = 0x4014f941d07e521d; // 5.24341512461663

    assert_eq!(oracle_fp_t1, GOLDEN_ORACLE_FP, "{RE_BLESS}: oracle={oracle_fp_t1:?}");
    assert_eq!(copy_fp_t1, GOLDEN_COPY_FP, "{RE_BLESS}: copy={copy_fp_t1:?}");
    assert_eq!(
        copy_t1.summary.mean_psnr.to_bits(),
        GOLDEN_COPY_PSNR_BITS,
        "{RE_BLESS}: psnr=0x{:016x} ({})",
        copy_t1.summary.mean_psnr.to_bits(),
        copy_t1.summary.mean_psnr
    );
    assert_eq!(
        copy_t1.summary.mean_ssim.to_bits(),
        GOLDEN_COPY_SSIM_BITS,
        "{RE_BLESS}: ssim=0x{:016x} ({})",
        copy_t1.summary.mean_ssim.to_bits(),
        copy_t1.summary.mean_ssim
    );
    let centroid = copy_t1.summary.mean_centroid_err_px.expect("copy-last matches visible entities");
    assert_eq!(
        centroid.to_bits(),
        GOLDEN_COPY_CENTROID_BITS,
        "{RE_BLESS}: centroid=0x{:016x} ({})",
        centroid.to_bits(),
        centroid
    );
}

#[test]
fn config_validation_and_static_json_safety() {
    let base = fast_suite_config();

    // Config JSON round-trip.
    let cfg_json = serde_json::to_string(&base).unwrap();
    let cfg_back: WorldBenchConfig = serde_json::from_str(&cfg_json).unwrap();
    assert_eq!(cfg_back, base);

    // Invalid configs must fail cleanly with `WorldBenchError::Config`.
    let invalid_configs = [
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
    for bad in invalid_configs {
        let err = evaluate_world_suite(&bad, &mut oracle).unwrap_err();
        assert!(matches!(err, WorldBenchError::Config(_)), "expected Config error for {bad:?}, got {err:?}");
    }

    // Invalid entry outputs (wrong frame size or NaN reward) fail cleanly with `WorldBenchError::Entry`.
    struct BadFrameEntry;
    impl WorldEntry for BadFrameEntry {
        fn name(&self) -> &str {
            "bad-frame"
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            Ok(())
        }
        fn step(&mut self, _action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            Ok(WorldStepPrediction { frame: Image::new(16, 16, [0, 0, 0]), reward: None, done: None })
        }
    }
    struct NanRewardEntry;
    impl WorldEntry for NanRewardEntry {
        fn name(&self) -> &str {
            "nan-reward"
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            Ok(())
        }
        fn step(&mut self, _action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            Ok(WorldStepPrediction {
                frame: Image::new(64, 64, [0, 0, 0]),
                reward: Some(f32::NAN),
                done: None,
            })
        }
    }
    let tiny = WorldBenchConfig {
        envs: vec!["arena".into()],
        horizon: 2,
        episodes_per_env: 1,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        ..base.clone()
    };
    assert!(matches!(
        evaluate_world_suite(&tiny, &mut BadFrameEntry).unwrap_err(),
        WorldBenchError::Entry(_)
    ));
    assert!(matches!(
        evaluate_world_suite(&tiny, &mut NanRewardEntry).unwrap_err(),
        WorldBenchError::Entry(_)
    ));

    // Exact/static frames: breakout with long warmup after miss produces completely static identical frames,
    // exercising finite PSNR capping on both `psnr` and `copy_last_psnr` (`Inf - Inf` never occurs).
    let static_cfg = WorldBenchConfig {
        envs: vec!["breakout".into()],
        resolution: [32, 32],
        context_len: 120,
        horizon: 4,
        episodes_per_env: 1,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 0.99 },
        entity_color_tol: 36,
        continuous: None,
    };

    // Confirm `static_cfg` actually exercises exact static frames (`copy_last_psnr == MAX_PSNR_DB`).
    let mut static_oracle = OracleEnvEntry::new();
    let static_rep = evaluate_world_suite(&static_cfg, &mut static_oracle).unwrap();
    assert_eq!(static_rep.envs[0].horizon.mean_copy_last_psnr, MAX_PSNR_DB);
    assert_eq!(static_rep.envs[0].horizon.mean_copy_last_delta_psnr, 0.0);

    // Check Oracle (exact frames), CopyLast, and frame-only entry (no reward/done heads).
    let mut entries: Vec<Box<dyn WorldEntry>> = vec![
        Box::new(OracleEnvEntry::new()),
        Box::new(CopyLastEntry::new()),
        Box::new(NoisyOracleEntry::new(9, 4).with_heads(false, false)),
    ];
    for entry in &mut entries {
        for cfg in [&base, &static_cfg] {
            let report = evaluate_world_suite(cfg, entry.as_mut()).unwrap();
            assert!(report.is_finite());
            let json_str = serde_json::to_string(&report).unwrap();
            let val: Value = serde_json::from_str(&json_str).unwrap();
            assert_no_json_nulls(&val, entry.name());

            let roundtrip: WorldBenchReport = serde_json::from_str(&json_str).unwrap();
            assert_report_roundtrip_eq(&roundtrip, &report);
        }
    }
}

#[test]
fn counterfactual_fork_vs_reset_parity() {
    let cfg = fast_suite_config();

    // 1. OracleEnvEntry with `fork() -> Some(...)` vs `NoForkEntry` (`fork() -> None`).
    let mut with_fork = OracleEnvEntry::new();
    let mut without_fork = NoForkEntry(OracleEnvEntry::new());
    let rep_fork = evaluate_world_suite(&cfg, &mut with_fork).unwrap();
    let rep_reset = evaluate_world_suite(&cfg, &mut without_fork).unwrap();
    assert_eq!(rep_fork, rep_reset);
    assert_eq!(rep_fork.fingerprint(), rep_reset.fingerprint());

    // 2. Stateful noisy entry with internal RNG: `fork() -> Some(...)` vs `fork() -> None`.
    let mut noisy_fork = NoisyOracleEntry::new(77, 12);
    let mut noisy_reset = NoForkEntry(NoisyOracleEntry::new(77, 12));
    let n_fork = evaluate_world_suite(&cfg, &mut noisy_fork).unwrap();
    let n_reset = evaluate_world_suite(&cfg, &mut noisy_reset).unwrap();
    for (a, b) in n_fork.envs.iter().zip(&n_reset.envs) {
        assert_eq!(a.counterfactual, b.counterfactual, "env {}", a.env);
    }
    assert_eq!(n_fork, n_reset);
    assert_eq!(n_fork.fingerprint(), n_reset.fingerprint());

    // 3. Verify `fork()` actually avoids the second `reset` call per counterfactual pair.
    struct CountingEntry<E> {
        inner: E,
        resets: usize,
        allow_fork: bool,
    }
    impl<E: WorldEntry> WorldEntry for CountingEntry<E> {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.resets += 1;
            self.inner.reset(ctx)
        }
        fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            self.inner.step(action)
        }
        fn fork(&self) -> Option<Box<dyn WorldEntry>> {
            if self.allow_fork { self.inner.fork() } else { None }
        }
    }

    let one_env = WorldBenchConfig {
        envs: vec!["arena".into()],
        episodes_per_env: 2,
        counterfactual_pairs: 4,
        counterfactual_horizon: 4,
        horizon: 4,
        ..cfg
    };
    let mut c_fork = CountingEntry { inner: OracleEnvEntry::new(), resets: 0, allow_fork: true };
    let mut c_reset = CountingEntry { inner: OracleEnvEntry::new(), resets: 0, allow_fork: false };
    let r1 = evaluate_world_entry("arena", &one_env, &mut c_fork).unwrap();
    let r2 = evaluate_world_entry("arena", &one_env, &mut c_reset).unwrap();
    assert_eq!(r1, r2);
    // 2 episode rollouts + 4 counterfactual pairs: 1 reset/pair with fork (6), 2 resets/pair without fork (10).
    assert_eq!(c_fork.resets, 2 + 4);
    assert_eq!(c_reset.resets, 2 + 4 * 2);
}

#[test]
fn benchmark_edge_cases_and_regression_guards() {
    // 1. Uninformative terminal counterfactual pairs must be excluded from ACS accuracy (`eligible_pairs == 0`,
    //    `acs_accuracy == None`) rather than penalizing an exact oracle on frozen terminal states.
    let terminal_cf_cfg = WorldBenchConfig {
        envs: vec!["breakout".into()],
        resolution: [32, 32],
        context_len: 120,
        horizon: 4,
        episodes_per_env: 1,
        counterfactual_pairs: 2,
        counterfactual_horizon: 4,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        entity_color_tol: 36,
        continuous: None,
    };
    let mut oracle = OracleEnvEntry::new();
    let term_cf_rep = evaluate_world_suite(&terminal_cf_cfg, &mut oracle).unwrap();
    assert_eq!(term_cf_rep.envs[0].counterfactual.pairs, 2);
    assert_eq!(term_cf_rep.envs[0].counterfactual.eligible_pairs, 0);
    assert_eq!(term_cf_rep.envs[0].counterfactual.acs_accuracy, None);
    assert_eq!(term_cf_rep.summary.acs_accuracy, None);
    let term_json: Value = serde_json::to_value(&term_cf_rep).unwrap();
    assert_no_json_nulls(&term_json, "terminal_cf");

    // 2. Arena's top HUD score bar (which uses exact star RGB) must NOT mask a vanished star in the playfield.
    struct StarErasingOracle {
        inner: OracleEnvEntry,
    }
    impl WorldEntry for StarErasingOracle {
        fn name(&self) -> &str {
            "star-erasing-oracle"
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.inner.reset(ctx)
        }
        fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            let mut pred = self.inner.step(action)?;
            let (w, h) = (pred.frame.width as usize, pred.frame.height as usize);
            let margin = ((w.min(h) as f32) * 0.04).max(3.0);
            let top_y = ((h as f32 * 0.09).max(margin + 4.0) as usize).min(h);
            // Leave rows `0..top_y` (the gold HUD score bar) intact, and erase gold star pixels in the playfield.
            for y in top_y..h {
                for x in 0..w {
                    let idx = (y * w + x) * 3;
                    let (r, g, b) =
                        (pred.frame.data[idx], pred.frame.data[idx + 1], pred.frame.data[idx + 2]);
                    if r.abs_diff(250) <= 45 && g.abs_diff(210) <= 45 && b.abs_diff(35) <= 45 {
                        pred.frame.data[idx] = 28;
                        pred.frame.data[idx + 1] = 33;
                        pred.frame.data[idx + 2] = 43;
                    }
                }
            }
            Ok(pred)
        }
    }
    // Use Expert policy with long warmup so the player collects stars and populates Arena's gold HUD bar.
    let arena_hud_cfg = WorldBenchConfig {
        envs: vec!["arena".into()],
        resolution: [64, 64],
        context_len: 40,
        horizon: 8,
        episodes_per_env: 2,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        seed: 7,
        policy: PolicyKind::Expert,
        entity_color_tol: 36,
        continuous: None,
    };
    let mut eraser = StarErasingOracle { inner: OracleEnvEntry::new() };
    let erase_rep = evaluate_world_entry("arena", &arena_hud_cfg, &mut eraser).unwrap();
    assert!(
        erase_rep.entity_tracking.presence_recall < 1.0,
        "vanished playfield stars must reduce presence_recall even when HUD score bar is gold; got {}",
        erase_rep.entity_tracking.presence_recall
    );

    // 3. Natural `DoneFlag::Terminated` separation on Breakout (ball miss inside the rollout window):
    //    Oracle achieves `done_f1 == Some(1.0)` while CopyLast gets `done_f1 == Some(0.0)`.
    let breakout_term_cfg = WorldBenchConfig {
        envs: vec!["breakout".into()],
        resolution: [32, 32],
        context_len: 2,
        horizon: 80,
        episodes_per_env: 2,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        seed: 1,
        policy: PolicyKind::Random { sticky_prob: 1.0 },
        entity_color_tol: 36,
        continuous: None,
    };
    let oracle_brk = evaluate_world_entry("breakout", &breakout_term_cfg, &mut oracle).unwrap();
    let mut copy_last = CopyLastEntry::new();
    let copy_brk = evaluate_world_entry("breakout", &breakout_term_cfg, &mut copy_last).unwrap();
    let o_rd = oracle_brk.reward_done.as_ref().expect("oracle reward/done");
    let c_rd = copy_brk.reward_done.as_ref().expect("copy-last reward/done");
    assert_eq!(o_rd.done_precision, Some(1.0));
    assert_eq!(o_rd.done_recall, Some(1.0));
    assert_eq!(o_rd.done_f1, Some(1.0));
    assert_eq!(c_rd.done_precision, Some(0.0));
    assert_eq!(c_rd.done_recall, Some(0.0));
    assert_eq!(c_rd.done_f1, Some(0.0));

    // 4. Hallucinated `DoneFlag::Terminated` on a non-terminating environment must be penalized (`done_f1 = 0.0`).
    struct AlwaysTerminatedEntry;
    impl WorldEntry for AlwaysTerminatedEntry {
        fn name(&self) -> &str {
            "always-terminated"
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            Ok(())
        }
        fn step(&mut self, _action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            Ok(WorldStepPrediction {
                frame: Image::new(32, 32, [0, 0, 0]),
                reward: None,
                done: Some(DoneFlag::Terminated),
            })
        }
    }
    let tiny_arena = WorldBenchConfig {
        envs: vec!["arena".into()],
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
    };
    let hall_rep = evaluate_world_entry("arena", &tiny_arena, &mut AlwaysTerminatedEntry).unwrap();
    // Blank frame also tests collapsed Axis 3 (`presence_accuracy == 0.0`, `mean_centroid_err_px == None`).
    assert_eq!(hall_rep.entity_tracking.matched_samples, 0);
    assert_eq!(hall_rep.entity_tracking.presence_accuracy, 0.0);
    assert_eq!(hall_rep.entity_tracking.mean_centroid_err_px, None);
    let h_rd = hall_rep.reward_done.as_ref().expect("done head present");
    assert_eq!(h_rd.done_precision, Some(0.0));
    assert_eq!(h_rd.done_recall, None);
    assert_eq!(h_rd.done_f1, Some(0.0));

    // 5. Selective per-step reward/done omission must be rejected with `WorldBenchError::Entry`.
    struct SelectiveHeadEntry {
        step_idx: usize,
        toggle_done: bool,
    }
    impl WorldEntry for SelectiveHeadEntry {
        fn name(&self) -> &str {
            "selective-head"
        }
        fn reset(&mut self, _ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.step_idx = 0;
            Ok(())
        }
        fn step(&mut self, _action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            let emit = self.step_idx.is_multiple_of(2);
            self.step_idx += 1;
            Ok(WorldStepPrediction {
                frame: Image::new(32, 32, [0, 0, 0]),
                reward: (!self.toggle_done && emit).then_some(0.0),
                done: (self.toggle_done && emit).then_some(DoneFlag::Running),
            })
        }
    }
    assert!(matches!(
        evaluate_world_entry(
            "arena",
            &tiny_arena,
            &mut SelectiveHeadEntry { step_idx: 0, toggle_done: false }
        ),
        Err(WorldBenchError::Entry(_))
    ));
    assert!(matches!(
        evaluate_world_entry(
            "arena",
            &tiny_arena,
            &mut SelectiveHeadEntry { step_idx: 0, toggle_done: true }
        ),
        Err(WorldBenchError::Entry(_))
    ));

    // 6. `WorldBenchReport::check_finite()` must catch non-finite floats inside `config.policy`.
    let mut polluted = evaluate_world_suite(&tiny_arena, &mut oracle).unwrap();
    assert!(polluted.check_finite().is_ok());
    polluted.config.policy = PolicyKind::Random { sticky_prob: f32::NAN };
    assert!(!polluted.is_finite());
    assert!(polluted.check_finite().is_err());

    // 7. Frozen Breakout post-terminal tail must be excluded from Axis 4 `done` scoring so a model that
    //    flags the exact termination transition once gets F1 == 1.0, while a 1-step-late model gets F1 == 0.0.
    struct OneShotOrLateDoneOracle {
        inner: OracleEnvEntry,
        seen_term: bool,
        delay_one_step: bool,
        prev_was_term: bool,
    }
    impl WorldEntry for OneShotOrLateDoneOracle {
        fn name(&self) -> &str {
            if self.delay_one_step { "late-done-oracle" } else { "exact-transition-oracle" }
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.seen_term = false;
            self.prev_was_term = false;
            self.inner.reset(ctx)
        }
        fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            let mut pred = self.inner.step(action)?;
            let is_term = matches!(pred.done, Some(DoneFlag::Terminated));
            let emitted = if self.delay_one_step {
                if self.prev_was_term { DoneFlag::Terminated } else { DoneFlag::Running }
            } else if is_term && !self.seen_term {
                self.seen_term = true;
                DoneFlag::Terminated
            } else {
                DoneFlag::Running
            };
            self.prev_was_term = is_term;
            pred.done = Some(emitted);
            Ok(pred)
        }
    }
    let mut one_shot = OneShotOrLateDoneOracle {
        inner: OracleEnvEntry::new(),
        seen_term: false,
        delay_one_step: false,
        prev_was_term: false,
    };
    let mut late_done = OneShotOrLateDoneOracle {
        inner: OracleEnvEntry::new(),
        seen_term: false,
        delay_one_step: true,
        prev_was_term: false,
    };
    let one_shot_rep = evaluate_world_entry("breakout", &breakout_term_cfg, &mut one_shot).unwrap();
    let late_done_rep = evaluate_world_entry("breakout", &breakout_term_cfg, &mut late_done).unwrap();
    assert_eq!(one_shot_rep.reward_done.as_ref().unwrap().done_f1, Some(1.0));
    assert_eq!(late_done_rep.reward_done.as_ref().unwrap().done_f1, Some(0.0));

    // 8. Cross-environment reward/done omission must be rejected by `evaluate_world_suite`.
    struct EnvSelectiveHeadEntry {
        inner: OracleEnvEntry,
        emit_heads: bool,
    }
    impl WorldEntry for EnvSelectiveHeadEntry {
        fn name(&self) -> &str {
            "env-selective-head"
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.emit_heads = ctx.env_name == "arena";
            self.inner.reset(ctx)
        }
        fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            let mut pred = self.inner.step(action)?;
            if !self.emit_heads {
                pred.reward = None;
                pred.done = None;
            }
            Ok(pred)
        }
    }
    let two_env_cfg = WorldBenchConfig {
        envs: vec!["arena".into(), "breakout".into()],
        resolution: [32, 32],
        context_len: 2,
        horizon: 2,
        episodes_per_env: 1,
        counterfactual_pairs: 0,
        counterfactual_horizon: 0,
        seed: 5,
        policy: PolicyKind::Expert,
        entity_color_tol: 36,
        continuous: None,
    };
    assert!(matches!(
        evaluate_world_suite(
            &two_env_cfg,
            &mut EnvSelectiveHeadEntry { inner: OracleEnvEntry::new(), emit_heads: true }
        ),
        Err(WorldBenchError::Entry(_))
    ));

    // 9. Cropped Arena HUD rows must never enter entity probes even at high colour tolerance (`150`) where
    //    black `[0, 0, 0]` would match Arena obstacle colour `[115, 130, 150]`.
    struct HudPaintOracle {
        inner: OracleEnvEntry,
    }
    impl WorldEntry for HudPaintOracle {
        fn name(&self) -> &str {
            "hud-paint-oracle"
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
            self.inner.reset(ctx)
        }
        fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
            let mut pred = self.inner.step(action)?;
            let (w, h) = (pred.frame.width as usize, pred.frame.height as usize);
            let margin = ((w.min(h) as f32) * 0.04).max(3.0);
            let top_y = ((h as f32 * 0.09).max(margin + 4.0) as usize).min(h);
            // Corrupt only the HUD strip with obstacle RGB; playfield is untouched so tracking must be exact.
            for y in 0..top_y {
                for x in 0..w {
                    let idx = (y * w + x) * 3;
                    pred.frame.data[idx] = 115;
                    pred.frame.data[idx + 1] = 130;
                    pred.frame.data[idx + 2] = 150;
                }
            }
            Ok(pred)
        }
    }
    let high_tol_arena = WorldBenchConfig { entity_color_tol: 150, ..tiny_arena };
    let mut hud_paint = HudPaintOracle { inner: OracleEnvEntry::new() };
    let hud_rep = evaluate_world_entry("arena", &high_tol_arena, &mut hud_paint).unwrap();
    assert_eq!(hud_rep.entity_tracking.mean_centroid_err_px, Some(0.0));
    assert_eq!(hud_rep.entity_tracking.presence_accuracy, 1.0);
}
