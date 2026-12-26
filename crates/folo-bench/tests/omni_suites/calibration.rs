//! Analytical, determinism, thread-independence, OOD/prior-mismatch probe, and golden-preservation
//! tests for `folo_bench::omni` calibration & selective-prediction metrics.

use std::cell::Cell;
use std::rc::Rc;

use super::common::{
    WrapOmni, assert_close_f64, assert_json_roundtrip, assert_omni_entry_err, assert_thread_deterministic,
};
use folo_bench::omni::{
    CopyLastOmniEntry, DEFAULT_CALIBRATION_BINS, OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig, OmniOracleEntry,
    compute_aurc, compute_auroc, compute_ece_brier, evaluate_omni_calibration,
};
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
        seed: 13,
        ..OmniBenchConfig::default()
    }
}

fn uncertainty_probe_entry(abstain_on_mismatch: bool, emit_nan_uncertainty: bool) -> WrapOmni {
    let unc = Rc::new(Cell::new(None::<f64>));
    let (u_rst, u_obs) = (unc.clone(), unc.clone());
    let name = if abstain_on_mismatch { "abstaining-omni" } else { "overconf-omni" };
    WrapOmni::new(OmniOracleEntry::named(name))
        .without_fork()
        .with_uncertainty(unc)
        .on_detect(move |inner, frame| {
            let (mut dets, ms) = inner.detect_static(frame)?;
            if !abstain_on_mismatch {
                dets.push(Detection { bbox: Xyxy::new(0.0, 0.0, 2.0, 2.0), score: 0.95, class: 0 });
            }
            Ok((dets, ms))
        })
        .on_reset(move |inner, ctx| {
            u_rst.set(None);
            inner.reset(ctx)
        })
        .on_observe(move |inner, frame, prev| {
            let prior_dets = inner.step_observe(frame, prev)?;
            let (stateless_dets, _) = inner.detect_static(frame)?;
            let mismatch = prior_dets != stateless_dets;
            u_obs.set(if emit_nan_uncertainty {
                Some(f64::NAN)
            } else if abstain_on_mismatch {
                Some(if mismatch { 0.95 } else { 0.05 })
            } else {
                Some(0.5)
            });
            Ok(if abstain_on_mismatch && mismatch { stateless_dets } else { prior_dets })
        })
}

#[test]
fn analytical_ece_brier_aurc_and_auroc() {
    // 1. compute_ece_brier: empty, perfectly calibrated, overconfident, and non-finite filtering.
    assert_eq!(compute_ece_brier(&[], DEFAULT_CALIBRATION_BINS), (0.0, 0.0));
    assert_eq!(compute_ece_brier(&[(1.0, true); 8], DEFAULT_CALIBRATION_BINS), (0.0, 0.0));

    // 10 samples at p = 0.8 (8 right, 2 wrong) + 10 samples at p = 0.2 (2 right, 8 wrong):
    // Exact calibration => ECE == 0.0, Brier = (8*0.04 + 2*0.64 + 2*0.64 + 8*0.04) / 20 = 3.2 / 20 = 0.16.
    let calibrated: Vec<_> = (0..10).flat_map(|i| [(0.8, i < 8), (0.2, i < 2)]).collect();
    let (ece_cal, brier_cal) = compute_ece_brier(&calibrated, DEFAULT_CALIBRATION_BINS);
    assert_close_f64(ece_cal, 0.0, 1e-12, "calibrated ECE");
    assert_close_f64(brier_cal, 0.16, 1e-12, "calibrated Brier");

    // Overconfident: p = 0.9 on all false positives => ECE == 0.9, Brier == 0.81.
    let (ece_over, brier_over) = compute_ece_brier(&[(0.9, false); 10], DEFAULT_CALIBRATION_BINS);
    assert_close_f64(ece_over, 0.9, 1e-12, "overconfident ECE");
    assert_close_f64(brier_over, 0.81, 1e-12, "overconfident Brier");

    // Non-finite samples ignored cleanly, out-of-range clamped.
    assert_eq!(compute_ece_brier(&[(f64::NAN, false), (f64::INFINITY, true), (1.5, true)], 15), (0.0, 0.0));

    // 2. compute_aurc: empty, all-right, all-wrong, perfect vs constant vs inverted ranker, tie invariance.
    assert_eq!(compute_aurc(&[]), 0.0);
    assert_eq!(compute_aurc(&[(0.9, true), (0.4, true)]), 0.0);
    assert_eq!(compute_aurc(&[(0.9, false), (0.4, false)]), 1.0);

    let aurc_perf = compute_aurc(&[(0.9, true), (0.8, true), (0.2, false), (0.1, false)]);
    let aurc_const_a = compute_aurc(&[(0.5, true), (0.5, false), (0.5, true), (0.5, false)]);
    let aurc_const_b = compute_aurc(&[(0.5, false), (0.5, false), (0.5, true), (0.5, true)]);
    let aurc_inv = compute_aurc(&[(0.9, false), (0.8, false), (0.2, true), (0.1, true)]);

    assert_close_f64(aurc_perf, 5.0 / 24.0, 1e-12, "aurc_perf");
    assert_close_f64(aurc_const_a, 0.5, 1e-12, "aurc_const_a");
    assert_eq!(aurc_const_a, aurc_const_b, "tied scores must be permutation-invariant");
    assert_close_f64(aurc_inv, 19.0 / 24.0, 1e-12, "aurc_inv");
    assert!(aurc_perf < aurc_const_a && aurc_const_a < aurc_inv);

    // 3. compute_auroc: empty -> None, disjoint -> 1.0, tied -> 0.5, inverted -> 0.0, mixed exact check.
    assert_eq!(compute_auroc(&[], &[1.0]), None);
    assert_eq!(compute_auroc(&[0.1], &[]), None);
    assert_eq!(compute_auroc(&[f64::NAN], &[0.5]), None);
    assert_eq!(compute_auroc(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9]), Some(1.0));
    assert_eq!(compute_auroc(&[0.5, 0.5], &[0.5, 0.5]), Some(0.5));
    assert_eq!(compute_auroc(&[0.7, 0.8, 0.9], &[0.1, 0.2, 0.3]), Some(0.0));
    // Hand-checked mixed ties: id = [0.2, 0.5], ood = [0.5, 0.9] => 3.5 / 4 = 0.875.
    assert_eq!(compute_auroc(&[0.2, 0.5], &[0.5, 0.9]), Some(0.875));
}

#[test]
fn evaluate_omni_calibration_determinism_threads_and_serde() {
    assert_eq!(OMNI_BENCH_ENGINE_VERSION, 1);

    for env_name in ["arena", "breakout"] {
        let cfg = fast_cal_config(env_name);
        let r1 = assert_thread_deterministic(&[4], &|| {
            evaluate_omni_calibration(&cfg, &mut OmniOracleEntry::new()).unwrap()
        });
        assert_eq!(
            (r1.fingerprint.len(), r1.engine_version, r1.num_bins, r1.ood_auroc),
            (32, OMNI_BENCH_ENGINE_VERSION, DEFAULT_CALIBRATION_BINS, None)
        );
        assert_eq!((r1.detect_ece, r1.detect_brier, r1.detect_aurc), (0.0, 0.0, 0.0));
        assert!(r1.detect_samples > 0 && r1.forecast_samples > 0);
        assert_eq!((r1.forecast_ece_mean, r1.forecast_brier_mean), (Some(0.0), Some(0.0)));
        assert_json_roundtrip(&r1);
    }

    let cfg = fast_cal_config("arena");
    let copy_1 = assert_thread_deterministic(&[4], &|| {
        evaluate_omni_calibration(&cfg, &mut CopyLastOmniEntry::new()).unwrap()
    });
    assert_eq!(
        (
            copy_1.detect_samples,
            copy_1.forecast_samples,
            copy_1.ood_auroc,
            copy_1.forecast_ece_mean,
            copy_1.forecast_brier_mean,
            copy_1.forecast_horizon_coverage,
        ),
        (0, 0, None, None, None, 0.0)
    );

    // Unbounded rank-order scores in compute_aurc must NOT be clamped to [0, 1].
    assert!(
        compute_aurc(&[(10.0, true), (5.0, true), (-2.0, false), (-8.0, false)])
            < compute_aurc(&[(10.0, false), (5.0, false), (-2.0, true), (-8.0, true)])
    );

    // Single-episode fallback donor and empty forecast_horizons work cleanly.
    let cfg_1ep = OmniBenchConfig { episodes: 1, forecast_horizons: Vec::new(), ..fast_cal_config("arena") };
    let rep_1ep = evaluate_omni_calibration(&cfg_1ep, &mut OmniOracleEntry::new()).unwrap();
    assert_eq!(
        (
            rep_1ep.forecast_ece_mean,
            rep_1ep.forecast_brier_mean,
            rep_1ep.forecast_samples,
            rep_1ep.forecast_horizon_coverage,
        ),
        (None, None, 0, 0.0)
    );
}

#[test]
fn prior_mismatch_ood_probe_abstention_and_validation() {
    let cfg = fast_cal_config("arena");

    // 1. Uncertainty-aware abstaining entry: perfect OOD separation + zero harm on scene cut.
    let rep_good = evaluate_omni_calibration(&cfg, &mut uncertainty_probe_entry(true, false)).unwrap();
    assert_eq!(
        (
            rep_good.detect_ece,
            rep_good.detect_brier,
            rep_good.ood_auroc,
            rep_good.prior_mismatch_temporal_map50,
            rep_good.prior_mismatch_stateless_map50,
            rep_good.prior_mismatch_delta_map50,
        ),
        (0.0, 0.0, Some(1.0), 1.0, 1.0, 0.0)
    );

    // 2. Overconfident / blindly prior-trusting entry: non-zero ECE/Brier/AURC, chance AUROC, negative delta.
    let rep_bad = evaluate_omni_calibration(&cfg, &mut uncertainty_probe_entry(false, false)).unwrap();
    assert!(rep_bad.detect_ece > 0.0 && rep_bad.detect_brier > 0.0 && rep_bad.detect_aurc > 0.0);
    assert_eq!(rep_bad.ood_auroc, Some(0.5));
    assert!(
        rep_bad.prior_mismatch_delta_map50 < 0.0,
        "stale prior should hurt scene-cut mAP50: delta={}",
        rep_bad.prior_mismatch_delta_map50
    );

    // 3. Non-finite last_uncertainty() is rejected cleanly with OmniBenchError::Entry.
    assert_omni_entry_err(
        evaluate_omni_calibration(&cfg, &mut uncertainty_probe_entry(true, true)),
        "NaN uncertainty",
    );

    // 4. Entry spiking uncertainty ONLY on step 0 scene-cut frame still achieves ood_auroc == 1.0.
    let unc = Rc::new(Cell::new(None::<f64>));
    let steps = Rc::new(Cell::new(0usize));
    let (u_rst, u_obs, s_rst, s_obs) = (unc.clone(), unc.clone(), steps.clone(), steps.clone());
    let mut rec = WrapOmni::new(OmniOracleEntry::new())
        .with_name("one-frame-recovery")
        .without_fork()
        .with_uncertainty(unc)
        .on_reset(move |inner, ctx| {
            s_rst.set(0);
            u_rst.set(None);
            inner.reset(ctx)
        })
        .on_observe(move |inner, frame, prev| {
            let prior_dets = inner.step_observe(frame, prev)?;
            let (stateless_dets, _) = inner.detect_static(frame)?;
            u_obs.set(Some(if s_obs.get() == 0 && prior_dets != stateless_dets { 0.95 } else { 0.05 }));
            s_obs.set(s_obs.get() + 1);
            Ok(stateless_dets)
        });
    assert_eq!(
        evaluate_omni_calibration(&cfg, &mut rec).unwrap().ood_auroc,
        Some(1.0),
        "1-frame scene-cut recovery must score AUROC == 1.0"
    );

    // 5. Partial forecast horizon emissions (only h=1 populated) average populated horizons only.
    let h = Rc::new(Cell::new(0usize));
    let (h_rst, h_step) = (h.clone(), h.clone());
    let mut sparse = WrapOmni::new(OmniOracleEntry::new())
        .with_name("sparse-forecast")
        .without_fork()
        .on_reset(move |inner, ctx| {
            h_rst.set(0);
            inner.reset(ctx)
        })
        .on_rollout(move |inner, action| {
            h_step.set(h_step.get() + 1);
            let mut out = inner.step_rollout(action)?;
            if h_step.get() == 1 {
                out.anticipated_detections =
                    vec![Detection { bbox: Xyxy::new(0.0, 0.0, 1.0, 1.0), score: 0.6, class: 0 }];
            } else {
                out.anticipated_detections.clear();
            }
            Ok(out)
        });
    let rep_sparse = evaluate_omni_calibration(&cfg, &mut sparse).unwrap();
    assert_close_f64(rep_sparse.forecast_horizon_coverage, 1.0 / 3.0, 1e-12, "coverage");
    assert_close_f64(rep_sparse.forecast_ece_mean.unwrap(), f64::from(0.6f32), 1e-6, "sparse forecast ECE");

    // 6. Tied equal-confidence detections in reversed order must yield identical ECE/Brier/AURC.
    let permuted = |reverse: bool| {
        WrapOmni::new(OmniOracleEntry::new()).with_name("permuted-tied").without_fork().on_detect(
            move |inner, frame| {
                let (base, ms) = inner.detect_static(frame)?;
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
                if reverse {
                    dets.reverse();
                }
                Ok((dets, ms))
            },
        )
    };
    let r_fwd = evaluate_omni_calibration(&cfg, &mut permuted(false)).unwrap();
    let r_rev = evaluate_omni_calibration(&cfg, &mut permuted(true)).unwrap();
    assert_eq!(r_fwd, r_rev, "equal-confidence detection permutation must not alter calibration metrics");
}
