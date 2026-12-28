//! Strictly zero-`libm` IEEE 754 `f64` calibration, selective-prediction, and OOD / prior-mismatch
//! evaluation metrics for `folo-bench::omni`.
//!
//! Answers real-world uncertainty reliability (Q4: *"Does FOLO-Omni know when its predictions are
//! unreliable?"*) without touching [`super::evaluate_omni_entry`] or [`OMNI_BENCH_ENGINE_VERSION`]:
//!
//! - [`compute_ece_brier`]: equal-width binned Expected Calibration Error (ECE) and Brier score.
//! - [`compute_aurc`]: tie-invariant Area Under the Risk-Coverage curve (AURC) for selective
//!   prediction.
//! - [`compute_auroc`]: exact `u128` Mann-Whitney U rank-sum AUROC with exact tie handling.
//! - [`evaluate_omni_calibration`]: end-to-end deterministic evaluator returning
//!   [`OmniCalibrationReport`] with a 128-bit FNV-1a fingerprint, including a **prior-mismatch /
//!   scene-cut OOD probe** that feeds clean frames from a swapped episode after priming temporal
//!   memory, measuring both OOD separation (`ood_auroc`) and no-harm abstention
//!   (`prior_mismatch_delta_map50 = temporal_map50 - stateless_map50`).

use folo_vision::{Detection, Evaluator, Truth};

use super::fingerprint::write_omni_cfg_prefix;
use super::{Suite, eval_map50, sanitize_detections, validate_latency, validate_step_out};
use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::{OmniBenchError, OmniEntry, Result};
use crate::score::match_image_canonical;
use crate::world::report::{Digest128, clean_f64, digest_write, is_finite_all};

/// Default number of equal-width confidence bins used for ECE in [`evaluate_omni_calibration`].
pub const DEFAULT_CALIBRATION_BINS: usize = 15;

crate::bench_structs! {
    /// Deterministic calibration, selective-prediction, and OOD / prior-mismatch report produced by
    /// [`evaluate_omni_calibration`].
    OmniCalibrationReport {
        pub entry_name: String => "Name of the evaluated entry ([`OmniEntry::name`]).", pub env_name: String => "Canonical environment name (`\"arena\"`, `\"breakout\"`, `\"drive\"`, ...).",
        pub engine_version: u32 => "Benchmark engine version ([`OMNI_BENCH_ENGINE_VERSION`]).", pub fingerprint: String => "Deterministic 128-bit lowercase hexadecimal fingerprint covering config and all metrics.",
        pub num_bins: usize => "Number of equal-width confidence bins used for ECE ([`DEFAULT_CALIBRATION_BINS`]).", pub detect_ece: f64 => "Clean single-frame detection Expected Calibration Error in `[0.0, 1.0]` (lower is better).",
        pub detect_brier: f64 => "Clean single-frame detection Brier score in `[0.0, 1.0]` (lower is better).", pub detect_aurc: f64 => "Clean single-frame detection Area Under Risk-Coverage curve in `[0.0, 1.0]` (lower is better).",
        pub detect_samples: u64 => "Total clean single-frame detections scored in `detect_*`.",
        @opt pub forecast_ece_mean: Option<f64> => "Mean anticipatory future-detection ECE across populated `forecast_horizons` (`None` when no forecast detections were emitted).",
        @opt pub forecast_brier_mean: Option<f64> => "Mean anticipatory future-detection Brier score across populated `forecast_horizons` (`None` when no forecast detections were emitted).",
        @def pub forecast_horizon_coverage: f64 => "Fraction of active `forecast_horizons` that received at least one scored detection in `[0.0, 1.0]`.", pub forecast_samples: u64 => "Total anticipatory future detections scored across active `forecast_horizons`.",
        @opt pub ood_auroc: Option<f64> => "Area Under ROC curve separating in-distribution frames vs prior-mismatch / scene-cut OOD frames using [`OmniEntry::last_uncertainty`] (`None` when the entry does not emit uncertainty scores on both sets).",
        pub prior_mismatch_temporal_map50: f64 => "Temporal `step_observe` `mAP@0.50` on clean frames immediately after a sudden scene cut (episode swap / prior mismatch).",
        pub prior_mismatch_stateless_map50: f64 => "Stateless `detect_static` `mAP@0.50` on the exact same clean scene-cut frames.",
        pub prior_mismatch_delta_map50: f64 => "`prior_mismatch_temporal_map50 - prior_mismatch_stateless_map50`, verifying no-harm abstention when the temporal prior disagrees with a clean observation.",
    }
}

/// Computes `(ece, brier)` in strictly zero-`libm` IEEE 754 `f64` over `(confidence, correct)` pairs.
///
/// - Non-finite scores are ignored; finite scores are clamped to `[0.0, 1.0]`.
/// - Returns `(0.0, 0.0)` when no finite samples are provided.
/// - `num_bins == 0` is clamped to `1`.
pub fn compute_ece_brier(scores_and_correct: &[(f64, bool)], num_bins: usize) -> (f64, f64) {
    let bins = num_bins.max(1);
    let (mut bin_conf, mut bin_acc, mut brier_sum, mut count) =
        (vec![0.0f64; bins], vec![0.0f64; bins], 0.0f64, 0u64);

    for &(raw_score, correct) in scores_and_correct {
        if !raw_score.is_finite() {
            continue;
        }
        let (p, y) = (clean_f64(raw_score.clamp(0.0, 1.0)), f64::from(u8::from(correct)));
        let diff = p - y;
        brier_sum += diff * diff;
        let idx = ((p * bins as f64) as usize).min(bins - 1);
        (bin_conf[idx], bin_acc[idx], count) = (bin_conf[idx] + p, bin_acc[idx] + y, count + 1);
    }

    if count == 0 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / (count as f64);
    let ece_num: f64 = bin_acc.iter().zip(&bin_conf).map(|(a, c)| (a - c).abs()).sum();
    (clean_f64(ece_num * inv_n), clean_f64(brier_sum * inv_n))
}

/// Computes the deterministic, tie-invariant Area Under the Risk-Coverage curve (AURC) in strictly
/// zero-`libm` IEEE 754 `f64`.
///
/// Predictions are sorted descending by confidence; tied confidences receive their tie-group's
/// exact mean error rate so AURC is invariant to input permutation among tied scores. Lower AURC
/// indicates better selective-prediction ranking (`0.0` when all predictions are correct, `1.0`
/// when all predictions are wrong, `0.0` on empty input).
pub fn compute_aurc(scores_and_correct: &[(f64, bool)]) -> f64 {
    let mut items: Vec<(f64, bool)> =
        scores_and_correct.iter().filter(|&&(s, _)| s.is_finite()).map(|&(s, c)| (clean_f64(s), c)).collect();
    if items.is_empty() {
        return 0.0;
    }
    items.sort_by(|a, b| b.0.total_cmp(&a.0));

    let (n, mut cum_err, mut risk_sum, mut k, mut start) = (items.len(), 0.0f64, 0.0f64, 0usize, 0usize);
    while start < n {
        let (score_bits, mut end, mut group_err) =
            (items[start].0.to_bits(), start + 1, u64::from(!items[start].1));
        while end < n && items[end].0.to_bits() == score_bits {
            group_err += u64::from(!items[end].1);
            end += 1;
        }
        let avg_err = group_err as f64 / (end - start) as f64;
        for _ in start..end {
            k += 1;
            cum_err += avg_err;
            risk_sum += cum_err / k as f64;
        }
        start = end;
    }
    clean_f64(risk_sum / n as f64)
}

/// Computes the exact Area Under the ROC Curve (AUROC) separating in-distribution uncertainties
/// (`id_uncertainty`) from out-of-distribution uncertainties (`ood_uncertainty`), where higher
/// scores indicate OOD.
///
/// Uses an exact `u128` Mann-Whitney U rank-sum with mid-rank tie handling (zero `libm`, zero
/// floating-point cancellation across ties). Returns `None` if either slice has no finite entries.
pub fn compute_auroc(id_uncertainty: &[f64], ood_uncertainty: &[f64]) -> Option<f64> {
    let mut samples: Vec<(f64, bool)> = id_uncertainty
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (clean_f64(v), false))
        .chain(ood_uncertainty.iter().copied().filter(|v| v.is_finite()).map(|v| (clean_f64(v), true)))
        .collect();
    let n_ood = samples.iter().filter(|s| s.1).count() as u64;
    let n_id = samples.len() as u64 - n_ood;
    if n_id == 0 || n_ood == 0 {
        return None;
    }

    samples.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (mut two_u, mut id_less, mut start) = (0u128, 0u64, 0usize);
    while start < samples.len() {
        let val_bits = samples[start].0.to_bits();
        let (mut end, mut group_id, mut group_ood) = (start, 0u64, 0u64);
        while end < samples.len() && samples[end].0.to_bits() == val_bits {
            if samples[end].1 {
                group_ood += 1
            } else {
                group_id += 1
            }
            end += 1;
        }
        two_u += (group_ood as u128) * (2u128 * (id_less as u128) + (group_id as u128));
        id_less += group_id;
        start = end;
    }

    Some(clean_f64((two_u as f64) / (2.0 * (n_id as f64) * (n_ood as f64))))
}

/// Evaluates `entry`'s confidence calibration (ECE, Brier), selective-prediction quality (AURC),
/// multi-horizon forecast calibration, OOD uncertainty separation (`ood_auroc`), and prior-mismatch
/// scene-cut abstention (`prior_mismatch_delta_map50`), returning a 128-bit fingerprinted
/// [`OmniCalibrationReport`].
pub fn evaluate_omni_calibration<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    entry: &mut E,
) -> Result<OmniCalibrationReport> {
    let suite = Suite::new(cfg)?;
    let env_name = suite.env_name.as_str();
    let num_classes = suite.classes.len();
    let active_horizons = &suite.active_horizons;
    let gt_episodes = suite.episodes()?;
    let fallback_donor = if gt_episodes.len() == 1 { Some(suite.episode(1)?) } else { None };

    // 1. Forecast calibration pass (also primes simulator-backed reference caches).
    let mut forecast_pairs: Vec<Vec<(f64, bool)>> = vec![Vec::new(); active_horizons.len()];
    let mut forecast_samples = 0u64;
    for ep in &gt_episodes {
        entry.reset(&ep.ctx)?;
        for (h, (action, gt_boxes)) in ep.actions.iter().zip(&ep.step_boxes).enumerate() {
            let step = entry.step_rollout(action)?;
            validate_step_out("step_rollout", &step, cfg.resolution)?;
            if let Ok(idx) = active_horizons.binary_search(&((h + 1) as u32)) {
                let clean = sanitize_detections(&step.anticipated_detections, num_classes, cfg.resolution);
                let truths = frame_boxes_to_truths(gt_boxes, cfg.resolution);
                let before = forecast_pairs[idx].len();
                match_detections_into_pairs(&clean, &truths, &mut forecast_pairs[idx]);
                forecast_samples += (forecast_pairs[idx].len() - before) as u64;
            }
        }
    }

    // 2. Clean single-frame detection calibration & selective prediction pass.
    let mut detect_pairs: Vec<(f64, bool)> = Vec::new();
    super::visit_clean(entry, &gt_episodes, num_classes, cfg.resolution, |clean, truths, _| {
        match_detections_into_pairs(clean, truths, &mut detect_pairs);
    })?;
    let (detect_ece, detect_brier) = compute_ece_brier(&detect_pairs, DEFAULT_CALIBRATION_BINS);
    let detect_aurc = compute_aurc(&detect_pairs);
    let detect_samples = detect_pairs.len() as u64;

    let (mut populated_horizons, mut ece_sum, mut brier_sum) = (0usize, 0.0f64, 0.0f64);
    for pairs in forecast_pairs.iter().filter(|p| !p.is_empty()) {
        let (ece, brier) = compute_ece_brier(pairs, DEFAULT_CALIBRATION_BINS);
        (ece_sum, brier_sum, populated_horizons) = (ece_sum + ece, brier_sum + brier, populated_horizons + 1);
    }
    let forecast_horizon_coverage = if active_horizons.is_empty() {
        0.0
    } else {
        clean_f64(populated_horizons as f64 / active_horizons.len() as f64)
    };
    let (forecast_ece_mean, forecast_brier_mean) = if populated_horizons == 0 {
        (None, None)
    } else {
        let inv_h = 1.0 / populated_horizons as f64;
        (Some(clean_f64(ece_sum * inv_h)), Some(clean_f64(brier_sum * inv_h)))
    };

    // 3. In-distribution vs immediate prior-mismatch / scene-cut OOD probe:
    //    Compare the EXACT same first donor frame `donor.steps[0].frame` and donor action
    //    `donor.actions[0]` under matched prior (`donor.ctx`) vs mismatched prior (`ep.ctx`), so
    //    an entry that spikes on the scene cut and cleanly recovers on later frames is never
    //    penalized by post-recovery steps or mismatched source actions.
    let (mut id_uncertainties, mut ood_uncertainties) = (Vec::new(), Vec::new());
    let (mut mismatch_temporal_eval, mut mismatch_stateless_eval) =
        (Evaluator::new(num_classes), Evaluator::new(num_classes));

    for (ep_idx, ep) in gt_episodes.iter().enumerate() {
        let donor = if gt_episodes.len() >= 2 {
            &gt_episodes[(ep_idx + 1) % gt_episodes.len()]
        } else {
            fallback_donor.as_ref().expect("fallback donor created when episodes == 1")
        };
        let (cut_frame, cut_action) = (&donor.steps[0].frame, &donor.actions[0]);

        // 3a. Matched-prior (in-distribution) observation on the donor's first horizon frame.
        entry.reset(&donor.ctx)?;
        let _ = entry.step_observe(cut_frame, Some(cut_action))?;
        record_uncertainty(entry.last_uncertainty(), "in-distribution", &mut id_uncertainties)?;

        // 3b. Mismatched-prior (immediate scene-cut OOD) observation on the identical donor frame
        //     and donor action after priming temporal memory on `ep.ctx`.
        entry.reset(&ep.ctx)?;
        let temporal_dets = entry.step_observe(cut_frame, Some(cut_action))?;
        record_uncertainty(entry.last_uncertainty(), "prior-mismatch OOD", &mut ood_uncertainties)?;
        let (stateless_dets, ms) = entry.detect_static(cut_frame)?;
        validate_latency("detect_static", ms)?;

        let truths = frame_boxes_to_truths(&donor.step_boxes[0], cfg.resolution);
        for (ev, dets) in
            [(&mut mismatch_temporal_eval, &temporal_dets), (&mut mismatch_stateless_eval, &stateless_dets)]
        {
            ev.add_image(&sanitize_detections(dets, num_classes, cfg.resolution), &truths);
        }
    }

    let ood_auroc = compute_auroc(&id_uncertainties, &ood_uncertainties);
    let prior_mismatch_temporal_map50 = eval_map50(&mismatch_temporal_eval);
    let prior_mismatch_stateless_map50 = eval_map50(&mismatch_stateless_eval);
    let prior_mismatch_delta_map50 =
        clean_f64(prior_mismatch_temporal_map50 - prior_mismatch_stateless_map50);

    let mut report = OmniCalibrationReport {
        entry_name: entry.name().to_string(),
        env_name: env_name.to_owned(),
        engine_version: OMNI_BENCH_ENGINE_VERSION,
        fingerprint: String::new(),
        num_bins: DEFAULT_CALIBRATION_BINS,
        detect_ece,
        detect_brier,
        detect_aurc,
        detect_samples,
        forecast_ece_mean,
        forecast_brier_mean,
        forecast_horizon_coverage,
        forecast_samples,
        ood_auroc,
        prior_mismatch_temporal_map50,
        prior_mismatch_stateless_map50,
        prior_mismatch_delta_map50,
    };
    report.fingerprint = compute_calibration_fingerprint(cfg, active_horizons, &report);
    check_calibration_report_finite(&report)?;
    Ok(report)
}

fn record_uncertainty(unc: Option<f64>, context: &str, out: &mut Vec<f64>) -> Result<()> {
    if let Some(u) = unc {
        crate::ensure!(
            u.is_finite(),
            OmniBenchError::Entry(format!(
                "last_uncertainty returned non-finite value ({u}) during {context} probe"
            )),
        );
        out.push(clean_f64(u));
    }
    Ok(())
}

/// Greedy class-aware IoU >= 0.50 matching in descending confidence order (matching
/// `folo_vision::Evaluator` and `folo_bench::score`), appending `(confidence, is_tp)` pairs.
fn match_detections_into_pairs(dets: &[Detection], truths: &[Truth], out: &mut Vec<(f64, bool)>) {
    if dets.is_empty() {
        return;
    }
    let matched = match_image_canonical(dets, truths);
    out.extend(
        dets.iter().zip(matched).map(|(d, iou)| (clean_f64((d.score as f64).clamp(0.0, 1.0)), iou.is_some())),
    );
}

fn check_calibration_report_finite(r: &OmniCalibrationReport) -> Result<()> {
    crate::ensure!(
        is_finite_all!(
            r.detect_ece, r.detect_brier, r.detect_aurc, r.forecast_horizon_coverage, r.prior_mismatch_temporal_map50, r.prior_mismatch_stateless_map50, r.prior_mismatch_delta_map50;
            r.forecast_ece_mean, r.forecast_brier_mean, r.ood_auroc
        ),
        OmniBenchError::Entry("omni calibration report contains a non-finite floating-point value".into()),
    );
    Ok(())
}

fn compute_calibration_fingerprint(
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
    r: &OmniCalibrationReport,
) -> String {
    let mut h = Digest128::new(0x0A1C_A11B_5017_0001);
    write_omni_cfg_prefix(&mut h, r.engine_version, &r.env_name, cfg, active_horizons);
    digest_write!(h; policy: &cfg.policy, u64: cfg.seed);
    if cfg.continuous {
        h.write_u8(1);
    }
    digest_write!(h;
        str: &r.entry_name, u64: r.num_bins as u64,
        f64s: &[r.detect_ece, r.detect_brier, r.detect_aurc], u64: r.detect_samples,
        opt_f64s: &[r.forecast_ece_mean, r.forecast_brier_mean], f64: r.forecast_horizon_coverage,
        u64: r.forecast_samples, opt_f64: r.ood_auroc,
        f64s: &[r.prior_mismatch_temporal_map50, r.prior_mismatch_stateless_map50, r.prior_mismatch_delta_map50]
    );
    h.finish_hex()
}
