//! Analytical, determinism, thread-independence, OOD/prior-mismatch probe, and golden-preservation
//! tests for `folo_bench::omni` calibration & selective-prediction metrics.

use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_CALIBRATION_BINS, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig, OmniBenchError,
    OmniCalibrationReport, OmniEntry, OmniOracleEntry, OmniStepOut, compute_aurc, compute_auroc,
    compute_ece_brier, evaluate_omni_calibration,
};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, PolicyKind};
use folo_vision::{Detection, Xyxy};

fn fast_cal_config(env_name: &str) -> OmniBenchConfig {
    OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [64, 64],
        episodes: 2,
        context_len: 3,
        horizon: 4,
        forecast_horizons: vec![1, 2, 4],
        stress_conditions: vec![],
        counterfactual_pairs: 0,
        policy: PolicyKind::default(),
        seed: 13,
        eval_mpc_episodes: 0,
        continuous: false,
        ..OmniBenchConfig::default()
    }
}

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

#[test]
fn analytical_ece_brier_aurc_and_auroc() {
    // 1. compute_ece_brier: empty, perfectly calibrated, overconfident, and non-finite filtering.
    assert_eq!(compute_ece_brier(&[], DEFAULT_CALIBRATION_BINS), (0.0, 0.0));
    assert_eq!(compute_ece_brier(&[(1.0, true); 8], DEFAULT_CALIBRATION_BINS), (0.0, 0.0));

    // 10 samples at p = 0.8 (8 right, 2 wrong) + 10 samples at p = 0.2 (2 right, 8 wrong):
    // Exact calibration => ECE == 0.0, Brier = (8*0.04 + 2*0.64 + 2*0.64 + 8*0.04) / 20 = 3.2 / 20 = 0.16.
    let mut calibrated = Vec::new();
    for i in 0..10 {
        calibrated.push((0.8, i < 8));
        calibrated.push((0.2, i < 2));
    }
    let (ece_cal, brier_cal) = compute_ece_brier(&calibrated, DEFAULT_CALIBRATION_BINS);
    assert!(ece_cal.abs() < 1e-12, "calibrated ECE={ece_cal}");
    assert!((brier_cal - 0.16).abs() < 1e-12, "calibrated Brier={brier_cal}");

    // Overconfident: p = 0.9 on all false positives => ECE == 0.9, Brier == 0.81.
    let (ece_over, brier_over) = compute_ece_brier(&[(0.9, false); 10], DEFAULT_CALIBRATION_BINS);
    assert!((ece_over - 0.9).abs() < 1e-12, "overconfident ECE={ece_over}");
    assert!((brier_over - 0.81).abs() < 1e-12, "overconfident Brier={brier_over}");

    // Non-finite samples ignored cleanly, out-of-range clamped.
    let (ece_clean, brier_clean) =
        compute_ece_brier(&[(f64::NAN, false), (f64::INFINITY, true), (1.5, true)], 15);
    assert_eq!((ece_clean, brier_clean), (0.0, 0.0));

    // 2. compute_aurc: empty, all-right, all-wrong, perfect vs constant vs inverted ranker, tie invariance.
    assert_eq!(compute_aurc(&[]), 0.0);
    assert_eq!(compute_aurc(&[(0.9, true), (0.4, true)]), 0.0);
    assert_eq!(compute_aurc(&[(0.9, false), (0.4, false)]), 1.0);

    let perfect = [(0.9, true), (0.8, true), (0.2, false), (0.1, false)];
    let constant_a = [(0.5, true), (0.5, false), (0.5, true), (0.5, false)];
    let constant_b = [(0.5, false), (0.5, false), (0.5, true), (0.5, true)];
    let inverted = [(0.9, false), (0.8, false), (0.2, true), (0.1, true)];

    let aurc_perf = compute_aurc(&perfect);
    let aurc_const_a = compute_aurc(&constant_a);
    let aurc_const_b = compute_aurc(&constant_b);
    let aurc_inv = compute_aurc(&inverted);

    assert!((aurc_perf - 5.0 / 24.0).abs() < 1e-12, "aurc_perf={aurc_perf}");
    assert!((aurc_const_a - 0.5).abs() < 1e-12, "aurc_const_a={aurc_const_a}");
    assert_eq!(aurc_const_a, aurc_const_b, "tied scores must be permutation-invariant");
    assert!((aurc_inv - 19.0 / 24.0).abs() < 1e-12, "aurc_inv={aurc_inv}");
    assert!(aurc_perf < aurc_const_a && aurc_const_a < aurc_inv);

    // 3. compute_auroc: empty -> None, disjoint -> 1.0, tied -> 0.5, inverted -> 0.0, mixed exact check.
    assert_eq!(compute_auroc(&[], &[1.0]), None);
    assert_eq!(compute_auroc(&[0.1], &[]), None);
    assert_eq!(compute_auroc(&[f64::NAN], &[0.5]), None);
    assert_eq!(compute_auroc(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9]), Some(1.0));
    assert_eq!(compute_auroc(&[0.5, 0.5], &[0.5, 0.5]), Some(0.5));
    assert_eq!(compute_auroc(&[0.7, 0.8, 0.9], &[0.1, 0.2, 0.3]), Some(0.0));

    // Hand-checked mixed ties: id = [0.2, 0.5], ood = [0.5, 0.9]:
    // pairs (id, ood): (0.2,0.5)->1, (0.2,0.9)->1, (0.5,0.5)->0.5, (0.5,0.9)->1 => 3.5 / 4 = 0.875.
    assert_eq!(compute_auroc(&[0.2, 0.5], &[0.5, 0.9]), Some(0.875));
}

#[test]
fn evaluate_omni_calibration_determinism_threads_and_serde() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1);

    for env_name in ["arena", "breakout"] {
        let cfg = fast_cal_config(env_name);
        let run = || evaluate_omni_calibration(&cfg, &mut OmniOracleEntry::new()).unwrap();
        let (r1, r4) = (in_pool(1, &run), in_pool(4, &run));
        assert_eq!(r1, r4, "calibration report must be bit-identical across 1 vs 4 rayon threads");
        assert_eq!(r1.fingerprint.len(), 32);
        assert_eq!(r1.engine_version, OMNI_BENCH_ENGINE_VERSION);
        assert_eq!(r1.num_bins, DEFAULT_CALIBRATION_BINS);
        assert_eq!((r1.detect_ece, r1.detect_brier, r1.detect_aurc), (0.0, 0.0, 0.0));
        assert!(r1.detect_samples > 0 && r1.forecast_samples > 0);
        assert_eq!((r1.forecast_ece_mean, r1.forecast_brier_mean), (Some(0.0), Some(0.0)));
        assert_eq!(r1.ood_auroc, None);

        let roundtrip: OmniCalibrationReport =
            serde_json::from_str(&serde_json::to_string(&r1).unwrap()).unwrap();
        assert_eq!(roundtrip, r1);
    }

    let cfg = fast_cal_config("arena");
    let copy_1 = in_pool(1, &|| evaluate_omni_calibration(&cfg, &mut CopyLastOmniEntry::new()).unwrap());
    let copy_4 = in_pool(4, &|| evaluate_omni_calibration(&cfg, &mut CopyLastOmniEntry::new()).unwrap());
    assert_eq!(copy_1, copy_4);
    assert_eq!((copy_1.detect_samples, copy_1.forecast_samples, copy_1.ood_auroc), (0, 0, None));
    assert_eq!((copy_1.forecast_ece_mean, copy_1.forecast_brier_mean), (None, None));
    assert_eq!(copy_1.forecast_horizon_coverage, 0.0);

    // Unbounded rank-order scores in compute_aurc must NOT be clamped to [0, 1].
    let unbounded_good = [(10.0, true), (5.0, true), (-2.0, false), (-8.0, false)];
    let unbounded_bad = [(10.0, false), (5.0, false), (-2.0, true), (-8.0, true)];
    assert!(compute_aurc(&unbounded_good) < compute_aurc(&unbounded_bad));

    // Single-episode fallback donor and empty forecast_horizons work cleanly.
    let mut cfg_1ep = fast_cal_config("arena");
    cfg_1ep.episodes = 1;
    cfg_1ep.forecast_horizons = Vec::new();
    let rep_1ep = evaluate_omni_calibration(&cfg_1ep, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(
        (rep_1ep.forecast_ece_mean, rep_1ep.forecast_brier_mean, rep_1ep.forecast_samples),
        (None, None, 0)
    );
    assert_eq!(rep_1ep.forecast_horizon_coverage, 0.0);
}

/// Test wrapper over `OmniOracleEntry` that simulates either:
/// - `abstain_on_mismatch = true`: detects scene-cut mismatches against its primed temporal
///   expectation, spikes `last_uncertainty()`, and abstains to clean stateless detection;
/// - `abstain_on_mismatch = false`: overconfidently injects false positives and trusts stale priors
///   on scene cuts.
struct UncertaintyProbeEntry {
    oracle: OmniOracleEntry,
    abstain_on_mismatch: bool,
    emit_nan_uncertainty: bool,
    last_unc: Option<f64>,
}

impl UncertaintyProbeEntry {
    fn new(abstain_on_mismatch: bool) -> Self {
        Self {
            oracle: OmniOracleEntry::named(if abstain_on_mismatch {
                "abstaining-omni"
            } else {
                "overconf-omni"
            }),
            abstain_on_mismatch,
            emit_nan_uncertainty: false,
            last_unc: None,
        }
    }
}

impl OmniEntry for UncertaintyProbeEntry {
    fn name(&self) -> &str {
        self.oracle.name()
    }

    fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
        let (mut dets, ms) = self.oracle.detect_static(frame)?;
        if !self.abstain_on_mismatch {
            // Add an overconfident false positive in the corner to raise ECE/Brier/AURC.
            dets.push(Detection { bbox: Xyxy::new(0.0, 0.0, 2.0, 2.0), score: 0.95, class: 0 });
        }
        Ok((dets, ms))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
        self.last_unc = None;
        self.oracle.reset(ctx)
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> folo_bench::omni::Result<Vec<Detection>> {
        // Expected temporal detections from the primed episode vs stateless detections of the actual frame.
        let prior_dets = self.oracle.step_observe(observed_frame, prev_action)?;
        let (stateless_dets, _) = self.oracle.detect_static(observed_frame)?;
        let mismatch = prior_dets != stateless_dets;
        self.last_unc = if self.emit_nan_uncertainty {
            Some(f64::NAN)
        } else if self.abstain_on_mismatch {
            Some(if mismatch { 0.95 } else { 0.05 })
        } else {
            Some(0.5)
        };
        if self.abstain_on_mismatch && mismatch { Ok(stateless_dets) } else { Ok(prior_dets) }
    }

    fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
        self.oracle.step_rollout(action)
    }

    fn last_uncertainty(&self) -> Option<f64> {
        self.last_unc
    }
}

#[test]
fn prior_mismatch_ood_probe_abstention_and_validation() {
    let cfg = fast_cal_config("arena");

    // 1. Uncertainty-aware abstaining entry: perfect OOD separation + zero harm on scene cut!
    let mut abstaining = UncertaintyProbeEntry::new(true);
    let rep_good = evaluate_omni_calibration(&cfg, &mut abstaining).unwrap();
    assert_eq!(rep_good.detect_ece, 0.0);
    assert_eq!(rep_good.detect_brier, 0.0);
    assert_eq!(rep_good.ood_auroc, Some(1.0));
    assert_eq!(rep_good.prior_mismatch_temporal_map50, 1.0);
    assert_eq!(rep_good.prior_mismatch_stateless_map50, 1.0);
    assert_eq!(rep_good.prior_mismatch_delta_map50, 0.0);

    // 2. Overconfident / blindly prior-trusting entry: non-zero ECE/Brier/AURC, chance OOD AUROC,
    //    and negative prior_mismatch_delta_map50 (stale prior hurts clean scene-cut frame!).
    let mut overconf = UncertaintyProbeEntry::new(false);
    let rep_bad = evaluate_omni_calibration(&cfg, &mut overconf).unwrap();
    assert!(rep_bad.detect_ece > 0.0 && rep_bad.detect_brier > 0.0 && rep_bad.detect_aurc > 0.0);
    assert_eq!(rep_bad.ood_auroc, Some(0.5));
    assert!(
        rep_bad.prior_mismatch_delta_map50 < 0.0,
        "stale prior should hurt scene-cut mAP50: delta={}",
        rep_bad.prior_mismatch_delta_map50
    );

    // 3. Non-finite last_uncertainty() is rejected cleanly with OmniBenchError::Entry.
    let mut bad_unc = UncertaintyProbeEntry::new(true);
    bad_unc.emit_nan_uncertainty = true;
    assert!(matches!(evaluate_omni_calibration(&cfg, &mut bad_unc), Err(OmniBenchError::Entry(_))));

    // 4. Entry that spikes uncertainty ONLY on the immediate scene-cut frame (step 0) and
    //    recovers to low ID uncertainty on subsequent frames must still achieve ood_auroc == 1.0.
    struct OneFrameRecoveryEntry {
        oracle: OmniOracleEntry,
        steps_since_reset: usize,
        last_unc: Option<f64>,
    }
    impl OmniEntry for OneFrameRecoveryEntry {
        fn name(&self) -> &str {
            "one-frame-recovery"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.oracle.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.steps_since_reset = 0;
            self.last_unc = None;
            self.oracle.reset(ctx)
        }
        fn step_observe(
            &mut self,
            observed_frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            let prior_dets = self.oracle.step_observe(observed_frame, prev_action)?;
            let (stateless_dets, _) = self.oracle.detect_static(observed_frame)?;
            let mismatch = prior_dets != stateless_dets;
            self.last_unc = Some(if self.steps_since_reset == 0 && mismatch { 0.95 } else { 0.05 });
            self.steps_since_reset += 1;
            Ok(stateless_dets)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.oracle.step_rollout(action)
        }
        fn last_uncertainty(&self) -> Option<f64> {
            self.last_unc
        }
    }
    let mut rec =
        OneFrameRecoveryEntry { oracle: OmniOracleEntry::new(), steps_since_reset: 0, last_unc: None };
    let rep_rec = evaluate_omni_calibration(&cfg, &mut rec).unwrap();
    assert_eq!(rep_rec.ood_auroc, Some(1.0), "1-frame scene-cut recovery must score AUROC == 1.0");

    // 5. Partial forecast horizon emissions (e.g. only h=1 populated, h=2,4 empty) must average
    //    only populated horizons and report forecast_horizon_coverage == 1/3.
    struct SparseForecastEntry {
        oracle: OmniOracleEntry,
        h: usize,
    }
    impl OmniEntry for SparseForecastEntry {
        fn name(&self) -> &str {
            "sparse-forecast"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            self.oracle.detect_static(frame)
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.h = 0;
            self.oracle.reset(ctx)
        }
        fn step_observe(
            &mut self,
            frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.oracle.step_observe(frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.h += 1;
            let mut out = self.oracle.step_rollout(action)?;
            if self.h == 1 {
                // Inject single false positive with conf 0.6 alongside exact GT to get nonzero ECE.
                out.anticipated_detections =
                    vec![Detection { bbox: Xyxy::new(0.0, 0.0, 1.0, 1.0), score: 0.6, class: 0 }];
            } else {
                out.anticipated_detections.clear();
            }
            Ok(out)
        }
    }
    let mut sparse = SparseForecastEntry { oracle: OmniOracleEntry::new(), h: 0 };
    let rep_sparse = evaluate_omni_calibration(&cfg, &mut sparse).unwrap();
    assert!((rep_sparse.forecast_horizon_coverage - 1.0 / 3.0).abs() < 1e-12);
    assert!(
        (rep_sparse.forecast_ece_mean.unwrap() - f64::from(0.6f32)).abs() < 1e-6,
        "empty horizons must not dilute forecast_ece_mean, got {:?}",
        rep_sparse.forecast_ece_mean
    );

    // 6. Tied equal-confidence detections in reversed order must yield identical ECE/Brier/AURC.
    struct PermutedTiedEntry {
        oracle: OmniOracleEntry,
        reverse: bool,
    }
    impl OmniEntry for PermutedTiedEntry {
        fn name(&self) -> &str {
            "permuted-tied"
        }
        fn detect_static(&mut self, frame: &Image) -> folo_bench::omni::Result<(Vec<Detection>, f64)> {
            let (base, ms) = self.oracle.detect_static(frame)?;
            let mut dets = Vec::new();
            if let Some(d0) = base.first() {
                dets.push(Detection { bbox: d0.bbox, score: 0.7, class: d0.class });
                let shifted = Xyxy::new(
                    (d0.bbox.x1 + 1.0).min(62.0),
                    d0.bbox.y1,
                    (d0.bbox.x2 + 1.0).min(64.0),
                    d0.bbox.y2,
                );
                dets.push(Detection { bbox: shifted, score: 0.7, class: d0.class });
            }
            if self.reverse {
                dets.reverse();
            }
            Ok((dets, ms))
        }
        fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::omni::Result<()> {
            self.oracle.reset(ctx)
        }
        fn step_observe(
            &mut self,
            frame: &Image,
            prev_action: Option<&Action>,
        ) -> folo_bench::omni::Result<Vec<Detection>> {
            self.oracle.step_observe(frame, prev_action)
        }
        fn step_rollout(&mut self, action: &Action) -> folo_bench::omni::Result<OmniStepOut> {
            self.oracle.step_rollout(action)
        }
    }
    let r_fwd = evaluate_omni_calibration(
        &cfg,
        &mut PermutedTiedEntry { oracle: OmniOracleEntry::new(), reverse: false },
    )
    .unwrap();
    let r_rev = evaluate_omni_calibration(
        &cfg,
        &mut PermutedTiedEntry { oracle: OmniOracleEntry::new(), reverse: true },
    )
    .unwrap();
    assert_eq!(r_fwd, r_rev, "equal-confidence detection permutation must not alter calibration metrics");
}
