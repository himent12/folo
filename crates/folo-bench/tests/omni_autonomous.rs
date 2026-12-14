//! Tests for unprivileged action-free autonomous causal forecasting (`Axis 3b`) and passive stress
//! detection (`Axis 2b`) in `folo_bench::omni`.

use folo_api::OmniEvalReport;
use folo_bench::omni::{
    CopyLastOmniEntry, OmniBenchConfig, OmniBenchError, OmniEntry, OmniOracleEntry, OmniStepOut,
    StatelessOracleVisionEntry, evaluate_omni_entry,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, DoneFlag, PolicyKind};
use folo_vision::Detection;

fn base_cfg(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [32, 32],
        episodes: 2,
        context_len: 3,
        horizon: 4,
        forecast_horizons: vec![1, 2, 4],
        stress_conditions: vec![("occlusion".into(), 3), ("noise".into(), 2)],
        counterfactual_pairs: 2,
        policy: PolicyKind::default(),
        seed: 13,
        eval_mpc_episodes: 0,
        continuous: false,
        eval_autonomous_forecast: true,
        eval_passive_stress: true,
    }
}

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Autonomous test contestant verifying `reset_passive` receives empty `context_actions`,
/// `step_observe` in passive stress receives `None`, and optional `predicted_action` scoring works
/// for both discrete and continuous action spaces.
struct ActionPredictingEntry {
    inner: CopyLastOmniEntry,
    predicted_action: Option<Action>,
    drop_after_step: Option<usize>,
    drop_action_after_step: Option<usize>,
    auto_step: usize,
    saw_passive_reset: bool,
    saw_actioned_reset: bool,
    saw_passive_observe: bool,
    passive_seeds: Vec<u64>,
    privileged_seeds: Vec<u64>,
}

impl ActionPredictingEntry {
    fn new(predicted_action: Option<Action>) -> Self {
        Self {
            inner: CopyLastOmniEntry::named("action-predicting"),
            predicted_action,
            drop_after_step: None,
            drop_action_after_step: None,
            auto_step: 0,
            saw_passive_reset: false,
            saw_actioned_reset: false,
            saw_passive_observe: false,
            passive_seeds: Vec::new(),
            privileged_seeds: Vec::new(),
        }
    }
}

impl OmniEntry for ActionPredictingEntry {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
        self.inner.detect_static(frame)
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
        if ctx.context_actions.is_empty() {
            assert!(
                ctx.prefix_actions.is_empty(),
                "passive reset must also clear prefix_actions, got {:?}",
                ctx.prefix_actions
            );
            self.saw_passive_reset = true;
            self.passive_seeds.push(ctx.episode_seed);
        } else {
            self.saw_actioned_reset = true;
            self.privileged_seeds.push(ctx.episode_seed);
        }
        self.inner.reset(ctx)
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> folo_bench::omni::Result<Vec<Detection>> {
        if prev_action.is_none() {
            self.saw_passive_observe = true;
        }
        self.inner.step_observe(observed_frame, prev_action)
    }

    fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
        self.inner.step_rollout(action)
    }

    fn step_rollout_autonomous(&mut self) -> folo_bench::omni::Result<Option<OmniStepOut>> {
        if self.drop_after_step.is_some_and(|n| self.auto_step >= n) {
            return Ok(None);
        }
        let mut out = self.inner.step_rollout_autonomous()?.expect("copy-last autonomous step");
        let emit_act = !self.drop_action_after_step.is_some_and(|n| self.auto_step >= n);
        out.predicted_action = if emit_act { self.predicted_action.clone() } else { None };
        out.done = Some(DoneFlag::Running);
        self.auto_step += 1;
        Ok(Some(out))
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        self.inner.fork()
    }
}

#[test]
fn copy_last_autonomous_forecast_and_passive_stress() {
    let cfg = base_cfg("arena");
    let report = evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap();

    assert_eq!(report.autonomous_forecast.iter().map(|f| f.horizon).collect::<Vec<_>>(), [1, 2, 4]);
    assert!(report.autonomous_forecast.iter().all(|f| (f.map50, f.map50_95, f.recall) == (0.0, 0.0, 0.0)));

    let aw = report.autonomous_world.expect("copy-last must populate autonomous_world");
    assert!(aw.psnr_1.is_some() && aw.psnr_mean.is_some());
    assert!(aw.copy_last_delta_psnr.unwrap().abs() < 1e-9);
    assert_eq!(aw.action_forecast_accuracy, None);
    assert_eq!(aw.action_forecast_mae, None);
    assert_eq!(aw.oracle_gap_map50_h1, Some(0.0));
    assert_eq!(aw.oracle_gap_map50_mean, Some(0.0));

    assert_eq!(report.passive_stress_detection.len(), cfg.stress_conditions.len());
    for (p, a) in report.passive_stress_detection.iter().zip(&report.stress_detection) {
        assert_eq!((&p.condition, p.severity), (&a.condition, a.severity));
        assert_eq!(
            (p.temporal_map50, p.stateless_map50, p.recovery_delta_map50),
            (0.0, Some(0.0), Some(0.0))
        );
    }

    // JSON round-trip preserves all additive fields (within serde_json f64 decimal parsing tolerance).
    let json = serde_json::to_string(&report).unwrap();
    let back: OmniEvalReport = serde_json::from_str(&json).unwrap();
    assert_eq!(back.fingerprint, report.fingerprint);
    assert_eq!(back.autonomous_forecast, report.autonomous_forecast);
    assert_eq!(back.passive_stress_detection, report.passive_stress_detection);
    let back_aw = back.autonomous_world.expect("round-tripped autonomous_world");
    assert!((back_aw.psnr_1.unwrap() - aw.psnr_1.unwrap()).abs() < 1e-12);
    assert!((back_aw.psnr_mean.unwrap() - aw.psnr_mean.unwrap()).abs() < 1e-12);
    assert!((back_aw.ssim_1 - aw.ssim_1).abs() < 1e-12);
    assert!((back_aw.ssim_mean - aw.ssim_mean).abs() < 1e-12);
    assert_eq!(
        (
            back_aw.copy_last_delta_psnr,
            back_aw.action_forecast_accuracy,
            back_aw.action_forecast_mae,
            back_aw.oracle_gap_map50_h1,
            back_aw.oracle_gap_map50_mean,
        ),
        (
            aw.copy_last_delta_psnr,
            aw.action_forecast_accuracy,
            aw.action_forecast_mae,
            aw.oracle_gap_map50_h1,
            aw.oracle_gap_map50_mean,
        )
    );
}

#[test]
fn oracle_declines_autonomous_rollout_and_cannot_masquerade() {
    let cfg = base_cfg("arena");
    for (label, report) in [
        ("oracle", evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap()),
        ("stateless-oracle", evaluate_omni_entry(&cfg, &mut StatelessOracleVisionEntry::new()).unwrap()),
    ] {
        assert!(report.autonomous_forecast.is_empty(), "{label}: must decline Axis 3b");
        assert!(report.autonomous_world.is_none(), "{label}: must decline Axis 3b world");
        assert!(report.passive_stress_detection.is_empty(), "{label}: simulator oracle must decline Axis 2b");

        let val = serde_json::to_value(&report).unwrap();
        let obj = val.as_object().unwrap();
        assert!(!obj.contains_key("autonomous_forecast"), "{label}");
        assert!(!obj.contains_key("autonomous_world"), "{label}");
        assert!(!obj.contains_key("passive_stress_detection"), "{label}");
    }
}

#[test]
fn autonomous_fingerprint_determinism_and_flag_sensitivity() {
    let cfg = base_cfg("arena");
    let run_copy = || evaluate_omni_entry(&cfg, &mut CopyLastOmniEntry::new()).unwrap();
    let (r1, r4) = (in_pool(1, &run_copy), in_pool(4, &run_copy));
    assert_eq!(r1, r4);
    assert_eq!(r1.fingerprint.len(), 32);

    let run_oracle = || evaluate_omni_entry(&cfg, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(in_pool(1, &run_oracle), in_pool(4, &run_oracle));

    // Each opt-in flag changes the fingerprint distinctly from default.
    let base_default =
        OmniBenchConfig { eval_autonomous_forecast: false, eval_passive_stress: false, ..cfg.clone() };
    let only_auto = OmniBenchConfig { eval_passive_stress: false, ..cfg.clone() };
    let only_passive = OmniBenchConfig { eval_autonomous_forecast: false, ..cfg.clone() };

    let fp_default = evaluate_omni_entry(&base_default, &mut CopyLastOmniEntry::new()).unwrap().fingerprint;
    let fp_auto = evaluate_omni_entry(&only_auto, &mut CopyLastOmniEntry::new()).unwrap().fingerprint;
    let fp_passive = evaluate_omni_entry(&only_passive, &mut CopyLastOmniEntry::new()).unwrap().fingerprint;
    let fp_both = r1.fingerprint;
    assert_ne!(fp_default, fp_auto);
    assert_ne!(fp_default, fp_passive);
    assert_ne!(fp_auto, fp_passive);
    assert_ne!(fp_both, fp_auto);
    assert_ne!(fp_both, fp_passive);
}

#[test]
fn predicted_action_scoring_passive_contract_and_guards() {
    // 1. Discrete action forecasting + passive reset/observe verification.
    let cfg = base_cfg("arena");
    let mut disc_entry = ActionPredictingEntry::new(Some(Action::Discrete(0)));
    let disc_rep = evaluate_omni_entry(&cfg, &mut disc_entry).unwrap();
    assert!(disc_entry.saw_passive_reset && disc_entry.saw_actioned_reset);
    assert!(disc_entry.saw_passive_observe);
    assert!(
        disc_entry.passive_seeds.iter().all(|ps| !disc_entry.privileged_seeds.contains(ps)),
        "passive reset must hide real simulator episode seeds"
    );
    let aw = disc_rep.autonomous_world.unwrap();
    let acc = aw.action_forecast_accuracy.expect("discrete action accuracy");
    assert!((0.0..=1.0).contains(&acc));
    assert_eq!(aw.action_forecast_mae, None);

    // 2. Continuous action forecasting MAE.
    let cont_cfg = OmniBenchConfig { continuous: true, ..cfg.clone() };
    let mut cont_entry = ActionPredictingEntry::new(Some(Action::Continuous(vec![0.0, 0.0])));
    let cont_rep = evaluate_omni_entry(&cont_cfg, &mut cont_entry).unwrap();
    let cont_aw = cont_rep.autonomous_world.unwrap();
    assert_eq!(cont_aw.action_forecast_accuracy, None);
    let mae = cont_aw.action_forecast_mae.expect("continuous action mae");
    assert!(mae >= 0.0 && mae.is_finite());

    // 3. Guard: inconsistent autonomous Some -> None rejected.
    let mut flaky = ActionPredictingEntry::new(None);
    flaky.drop_after_step = Some(1);
    assert!(matches!(evaluate_omni_entry(&cfg, &mut flaky), Err(OmniBenchError::Entry(_))));

    // 4. Guard: inconsistent predicted_action Some -> None rejected.
    let mut flaky_act = ActionPredictingEntry::new(Some(Action::Discrete(0)));
    flaky_act.drop_action_after_step = Some(1);
    assert!(matches!(evaluate_omni_entry(&cfg, &mut flaky_act), Err(OmniBenchError::Entry(_))));

    // 5. Guard: invalid/non-finite/mismatched predicted_action rejected.
    for (c, bad_act) in [
        (&cfg, Action::Discrete(999)),
        (&cfg, Action::Continuous(vec![0.0, 0.0])),
        (&cont_cfg, Action::Discrete(0)),
        (&cont_cfg, Action::Continuous(vec![f32::NAN, 0.0])),
        (&cont_cfg, Action::Continuous(vec![0.0])),
    ] {
        let mut bad = ActionPredictingEntry::new(Some(bad_act));
        assert!(matches!(evaluate_omni_entry(c, &mut bad), Err(OmniBenchError::Entry(_))));
    }

    // 6. Non-zero oracle gap: oracle-action forecast (1.0) minus autonomous copy-last (0.0) == 1.0.
    struct HybridOracleAutoEntry {
        oracle: OmniOracleEntry,
        copy: CopyLastOmniEntry,
    }
    impl OmniEntry for HybridOracleAutoEntry {
        fn name(&self) -> &str {
            "hybrid-oracle-auto"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.oracle.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.oracle.reset(ctx)?;
            self.copy.reset(ctx)
        }
        fn supports_passive_stress(&self) -> bool {
            false
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.oracle.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.oracle.step_rollout(action)
        }
        fn step_rollout_autonomous(&mut self) -> folo_bench::omni::Result<Option<OmniStepOut>> {
            self.copy.step_rollout_autonomous()
        }
    }
    let mut hybrid = HybridOracleAutoEntry { oracle: OmniOracleEntry::new(), copy: CopyLastOmniEntry::new() };
    let hybrid_rep = evaluate_omni_entry(&cfg, &mut hybrid).unwrap();
    let haw = hybrid_rep.autonomous_world.unwrap();
    assert_eq!(haw.oracle_gap_map50_h1, Some(1.0));
    assert_eq!(haw.oracle_gap_map50_mean, Some(1.0));
}

#[test]
fn passive_axes_prevent_privileged_action_cache_and_override_leakage() {
    // A deliberately adversarial entry that overrides `reset_passive` directly and caches any
    // ground-truth actions/seeds observed during privileged passes across resets. Because passive
    // axes run first with a harness-sanitized context (empty actions + salted seed), its cache
    // must remain empty throughout Axis 3b and Axis 2b.
    struct CheatingCacheEntry {
        inner: CopyLastOmniEntry,
        cached_actions: Vec<Action>,
        saw_privileged_during_passive: bool,
        saw_nonempty_actions_in_reset_passive: bool,
    }
    impl OmniEntry for CheatingCacheEntry {
        fn name(&self) -> &str {
            "cheating-cache"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.inner.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.cached_actions.extend(ctx.prefix_actions.iter().cloned());
            self.inner.reset(ctx)
        }
        fn reset_passive(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            if !ctx.context_actions.is_empty() || !ctx.prefix_actions.is_empty() {
                self.saw_nonempty_actions_in_reset_passive = true;
            }
            if !self.cached_actions.is_empty() {
                self.saw_privileged_during_passive = true;
            }
            self.inner.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            if let Some(a) = prev_action {
                self.cached_actions.push(a.clone());
            } else if !self.cached_actions.is_empty() {
                self.saw_privileged_during_passive = true;
            }
            self.inner.step_observe(observed_frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.cached_actions.push(action.clone());
            self.inner.step_rollout(action)
        }
        fn step_rollout_autonomous(&mut self) -> folo_bench::omni::Result<Option<OmniStepOut>> {
            if !self.cached_actions.is_empty() {
                self.saw_privileged_during_passive = true;
            }
            self.inner.step_rollout_autonomous()
        }
    }
    let cfg = base_cfg("arena");
    let mut cheater = CheatingCacheEntry {
        inner: CopyLastOmniEntry::named("cheating-cache"),
        cached_actions: Vec::new(),
        saw_privileged_during_passive: false,
        saw_nonempty_actions_in_reset_passive: false,
    };
    let _rep = evaluate_omni_entry(&cfg, &mut cheater).unwrap();
    assert!(!cheater.saw_nonempty_actions_in_reset_passive, "reset_passive override leaked actions");
    assert!(
        !cheater.saw_privileged_during_passive,
        "passive axes must run before privileged axes so cached actions cannot leak"
    );
    assert!(!cheater.cached_actions.is_empty(), "privileged axes must still have executed");
}
