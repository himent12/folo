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

use folo_data::world::env_entity_classes;
use folo_vision::{Detection, Evaluator, Truth, Xyxy};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{generate_gt_episode, sanitize_detections, validate_latency, validate_step_out};
use crate::omni::config::{OMNI_BENCH_ENGINE_VERSION, OmniBenchConfig};
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::{OmniBenchError, OmniEntry, Result};
use crate::world::eval::env_domain_tag;
use crate::world::report::{Digest128, clean_f64};

/// Default number of equal-width confidence bins used for ECE in [`evaluate_omni_calibration`].
pub const DEFAULT_CALIBRATION_BINS: usize = 15;

/// IoU threshold (`0.50`) used to classify detections as true/false positives for calibration.
const CALIBRATION_MATCH_IOU: f64 = 0.5;

/// Deterministic calibration, selective-prediction, and OOD / prior-mismatch report produced by
/// [`evaluate_omni_calibration`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniCalibrationReport {
    /// Name of the evaluated entry ([`OmniEntry::name`]).
    pub entry_name: String,
    /// Canonical environment name (`"arena"`, `"breakout"`, `"drive"`, ...).
    pub env_name: String,
    /// Benchmark engine version ([`OMNI_BENCH_ENGINE_VERSION`]).
    pub engine_version: u32,
    /// Deterministic 128-bit lowercase hexadecimal fingerprint covering config and all metrics.
    pub fingerprint: String,
    /// Number of equal-width confidence bins used for ECE ([`DEFAULT_CALIBRATION_BINS`]).
    pub num_bins: usize,
    /// Clean single-frame detection Expected Calibration Error in `[0.0, 1.0]` (lower is better).
    pub detect_ece: f64,
    /// Clean single-frame detection Brier score in `[0.0, 1.0]` (lower is better).
    pub detect_brier: f64,
    /// Clean single-frame detection Area Under Risk-Coverage curve in `[0.0, 1.0]` (lower is better).
    pub detect_aurc: f64,
    /// Total clean single-frame detections scored in `detect_*`.
    pub detect_samples: u64,
    /// Mean anticipatory future-detection ECE across populated `forecast_horizons` (`None` when
    /// no forecast detections were emitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast_ece_mean: Option<f64>,
    /// Mean anticipatory future-detection Brier score across populated `forecast_horizons` (`None`
    /// when no forecast detections were emitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast_brier_mean: Option<f64>,
    /// Fraction of active `forecast_horizons` that received at least one scored detection in `[0.0, 1.0]`.
    #[serde(default)]
    pub forecast_horizon_coverage: f64,
    /// Total anticipatory future detections scored across active `forecast_horizons`.
    pub forecast_samples: u64,
    /// Area Under ROC curve separating in-distribution frames vs prior-mismatch / scene-cut OOD
    /// frames using [`OmniEntry::last_uncertainty`] (`None` when the entry does not emit
    /// uncertainty scores on both sets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_auroc: Option<f64>,
    /// Temporal `step_observe` `mAP@0.50` on clean frames immediately after a sudden scene cut
    /// (episode swap / prior mismatch).
    pub prior_mismatch_temporal_map50: f64,
    /// Stateless `detect_static` `mAP@0.50` on the exact same clean scene-cut frames.
    pub prior_mismatch_stateless_map50: f64,
    /// `prior_mismatch_temporal_map50 - prior_mismatch_stateless_map50`, verifying no-harm
    /// abstention when the temporal prior disagrees with a clean observation.
    pub prior_mismatch_delta_map50: f64,
}

/// Computes `(ece, brier)` in strictly zero-`libm` IEEE 754 `f64` over `(confidence, correct)` pairs.
///
/// - Non-finite scores are ignored; finite scores are clamped to `[0.0, 1.0]`.
/// - Returns `(0.0, 0.0)` when no finite samples are provided.
/// - `num_bins == 0` is clamped to `1`.
pub fn compute_ece_brier(scores_and_correct: &[(f64, bool)], num_bins: usize) -> (f64, f64) {
    let bins = num_bins.max(1);
    let bins_f64 = bins as f64;
    let mut bin_conf_sum = vec![0.0f64; bins];
    let mut bin_acc_sum = vec![0.0f64; bins];
    let mut brier_sum = 0.0f64;
    let mut count = 0u64;

    for &(raw_score, correct) in scores_and_correct {
        if !raw_score.is_finite() {
            continue;
        }
        let p = clean_f64(raw_score.clamp(0.0, 1.0));
        let y = if correct { 1.0 } else { 0.0 };
        let diff = p - y;
        brier_sum += diff * diff;
        let idx = ((p * bins_f64) as usize).min(bins - 1);
        bin_conf_sum[idx] += p;
        bin_acc_sum[idx] += y;
        count += 1;
    }

    if count == 0 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / (count as f64);
    let mut ece_num = 0.0f64;
    for b in 0..bins {
        ece_num += (bin_acc_sum[b] - bin_conf_sum[b]).abs();
    }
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

    let n = items.len();
    let mut cum_err = 0.0f64;
    let mut risk_sum = 0.0f64;
    let mut k = 0usize;
    let mut start = 0usize;
    while start < n {
        let score = items[start].0;
        let mut end = start + 1;
        let mut group_err = u64::from(!items[start].1);
        while end < n && items[end].0.to_bits() == score.to_bits() {
            group_err += u64::from(!items[end].1);
            end += 1;
        }
        let group_len = end - start;
        let avg_err = (group_err as f64) / (group_len as f64);
        for _ in 0..group_len {
            k += 1;
            cum_err += avg_err;
            risk_sum += cum_err / (k as f64);
        }
        start = end;
    }
    clean_f64(risk_sum / (n as f64))
}

/// Computes the exact Area Under the ROC Curve (AUROC) separating in-distribution uncertainties
/// (`id_uncertainty`) from out-of-distribution uncertainties (`ood_uncertainty`), where higher
/// scores indicate OOD.
///
/// Uses an exact `u128` Mann-Whitney U rank-sum with mid-rank tie handling (zero `libm`, zero
/// floating-point cancellation across ties). Returns `None` if either slice has no finite entries.
pub fn compute_auroc(id_uncertainty: &[f64], ood_uncertainty: &[f64]) -> Option<f64> {
    let mut samples: Vec<(f64, bool)> = Vec::with_capacity(id_uncertainty.len() + ood_uncertainty.len());
    let mut n_id = 0u64;
    let mut n_ood = 0u64;

    for &v in id_uncertainty {
        if v.is_finite() {
            samples.push((clean_f64(v), false));
            n_id += 1;
        }
    }
    for &v in ood_uncertainty {
        if v.is_finite() {
            samples.push((clean_f64(v), true));
            n_ood += 1;
        }
    }
    if n_id == 0 || n_ood == 0 {
        return None;
    }

    samples.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut two_u: u128 = 0;
    let mut id_less: u64 = 0;
    let mut start = 0usize;
    while start < samples.len() {
        let val_bits = samples[start].0.to_bits();
        let mut end = start;
        let mut group_id = 0u64;
        let mut group_ood = 0u64;
        while end < samples.len() && samples[end].0.to_bits() == val_bits {
            if samples[end].1 {
                group_ood += 1;
            } else {
                group_id += 1;
            }
            end += 1;
        }
        two_u += (group_ood as u128) * (2u128 * (id_less as u128) + (group_id as u128));
        id_less += group_id;
        start = end;
    }

    let denom = 2.0 * (n_id as f64) * (n_ood as f64);
    Some(clean_f64((two_u as f64) / denom))
}

/// Evaluates `entry`'s confidence calibration (ECE, Brier), selective-prediction quality (AURC),
/// multi-horizon forecast calibration, OOD uncertainty separation (`ood_auroc`), and prior-mismatch
/// scene-cut abstention (`prior_mismatch_delta_map50`), returning a 128-bit fingerprinted
/// [`OmniCalibrationReport`].
pub fn evaluate_omni_calibration<E: OmniEntry + ?Sized>(
    cfg: &OmniBenchConfig,
    entry: &mut E,
) -> Result<OmniCalibrationReport> {
    cfg.validate()?;
    let env_name = cfg.canonical_env_name()?;
    let classes = env_entity_classes(&env_name)
        .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
    let num_classes = classes.len();
    let env_tag = env_domain_tag(&env_name);
    let active_horizons = cfg.active_forecast_horizons();

    let gt_episodes = (0..cfg.episodes)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(&env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    let fallback_donor =
        if gt_episodes.len() == 1 { Some(generate_gt_episode(&env_name, env_tag, 1, cfg)?) } else { None };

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
    for ep in &gt_episodes {
        let frames = ep
            .ctx
            .context_frames
            .iter()
            .zip(&ep.context_boxes)
            .chain(ep.steps.iter().map(|s| &s.frame).zip(&ep.step_boxes));
        for (frame, boxes) in frames {
            let (dets, ms) = entry.detect_static(frame)?;
            validate_latency("detect_static", ms)?;
            let clean = sanitize_detections(&dets, num_classes, cfg.resolution);
            let truths = frame_boxes_to_truths(boxes, cfg.resolution);
            match_detections_into_pairs(&clean, &truths, &mut detect_pairs);
        }
    }
    let (detect_ece, detect_brier) = compute_ece_brier(&detect_pairs, DEFAULT_CALIBRATION_BINS);
    let detect_aurc = compute_aurc(&detect_pairs);
    let detect_samples = detect_pairs.len() as u64;

    let mut populated_horizons = 0usize;
    let mut ece_sum = 0.0f64;
    let mut brier_sum = 0.0f64;
    for pairs in &forecast_pairs {
        if pairs.is_empty() {
            continue;
        }
        let (ece, brier) = compute_ece_brier(pairs, DEFAULT_CALIBRATION_BINS);
        ece_sum += ece;
        brier_sum += brier;
        populated_horizons += 1;
    }
    let forecast_horizon_coverage = if active_horizons.is_empty() {
        0.0
    } else {
        clean_f64((populated_horizons as f64) / (active_horizons.len() as f64))
    };
    let (forecast_ece_mean, forecast_brier_mean) = if populated_horizons == 0 {
        (None, None)
    } else {
        let inv_h = 1.0 / (populated_horizons as f64);
        (Some(clean_f64(ece_sum * inv_h)), Some(clean_f64(brier_sum * inv_h)))
    };

    // 3. In-distribution vs immediate prior-mismatch / scene-cut OOD probe:
    //    Compare the EXACT same first donor frame `donor.steps[0].frame` and donor action
    //    `donor.actions[0]` under matched prior (`donor.ctx`) vs mismatched prior (`ep.ctx`), so
    //    an entry that spikes on the scene cut and cleanly recovers on later frames is never
    //    penalized by post-recovery steps or mismatched source actions.
    let mut id_uncertainties: Vec<f64> = Vec::new();
    let mut ood_uncertainties: Vec<f64> = Vec::new();
    let mut mismatch_temporal_eval = Evaluator::new(num_classes);
    let mut mismatch_stateless_eval = Evaluator::new(num_classes);

    for (ep_idx, ep) in gt_episodes.iter().enumerate() {
        let donor = if gt_episodes.len() >= 2 {
            &gt_episodes[(ep_idx + 1) % gt_episodes.len()]
        } else {
            fallback_donor.as_ref().expect("fallback donor created when episodes == 1")
        };
        let cut_frame = &donor.steps[0].frame;
        let cut_action = &donor.actions[0];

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
        mismatch_temporal_eval
            .add_image(&sanitize_detections(&temporal_dets, num_classes, cfg.resolution), &truths);
        mismatch_stateless_eval
            .add_image(&sanitize_detections(&stateless_dets, num_classes, cfg.resolution), &truths);
    }

    let ood_auroc = compute_auroc(&id_uncertainties, &ood_uncertainties);
    let prior_mismatch_temporal_map50 = clean_f64(mismatch_temporal_eval.compute().map50 as f64);
    let prior_mismatch_stateless_map50 = clean_f64(mismatch_stateless_eval.compute().map50 as f64);
    let prior_mismatch_delta_map50 =
        clean_f64(prior_mismatch_temporal_map50 - prior_mismatch_stateless_map50);

    let mut report = OmniCalibrationReport {
        entry_name: entry.name().to_string(),
        env_name,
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
    report.fingerprint = compute_calibration_fingerprint(cfg, &active_horizons, &report);
    check_calibration_report_finite(&report)?;
    Ok(report)
}

fn record_uncertainty(unc: Option<f64>, context: &str, out: &mut Vec<f64>) -> Result<()> {
    if let Some(u) = unc {
        if !u.is_finite() {
            return Err(OmniBenchError::Entry(format!(
                "last_uncertainty returned non-finite value ({u}) during {context} probe"
            )));
        }
        out.push(clean_f64(u));
    }
    Ok(())
}

#[inline]
fn box_area_f64(b: &Xyxy) -> f64 {
    (b.x2 as f64 - b.x1 as f64) * (b.y2 as f64 - b.y1 as f64)
}

#[inline]
fn iou_f64(a: &Xyxy, a_area: f64, b: &Xyxy, b_area: f64) -> f64 {
    let w = (a.x2 as f64).min(b.x2 as f64) - (a.x1 as f64).max(b.x1 as f64);
    if w <= 0.0 {
        return 0.0;
    }
    let h = (a.y2 as f64).min(b.y2 as f64) - (a.y1 as f64).max(b.y1 as f64);
    if h <= 0.0 {
        return 0.0;
    }
    let inter = w * h;
    let union = a_area + b_area - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Greedy class-aware IoU >= 0.50 matching in descending confidence order (matching
/// `folo_vision::Evaluator` and `folo_bench::score`), appending `(confidence, is_tp)` pairs.
fn match_detections_into_pairs(dets: &[Detection], truths: &[Truth], out: &mut Vec<(f64, bool)>) {
    if dets.is_empty() {
        return;
    }
    if truths.is_empty() {
        out.extend(dets.iter().map(|d| (clean_f64((d.score as f64).clamp(0.0, 1.0)), false)));
        return;
    }

    let mut det_order: Vec<usize> = (0..dets.len()).collect();
    det_order.sort_by(|&a, &b| {
        let da = &dets[a];
        let db = &dets[b];
        da.class
            .cmp(&db.class)
            .then_with(|| db.score.total_cmp(&da.score))
            .then_with(|| da.bbox.x1.total_cmp(&db.bbox.x1))
            .then_with(|| da.bbox.y1.total_cmp(&db.bbox.y1))
            .then_with(|| da.bbox.x2.total_cmp(&db.bbox.x2))
            .then_with(|| da.bbox.y2.total_cmp(&db.bbox.y2))
    });
    let mut gt_order: Vec<usize> = (0..truths.len()).collect();
    gt_order.sort_by(|&a, &b| {
        let ta = &truths[a];
        let tb = &truths[b];
        ta.class
            .cmp(&tb.class)
            .then_with(|| ta.bbox.x1.total_cmp(&tb.bbox.x1))
            .then_with(|| ta.bbox.y1.total_cmp(&tb.bbox.y1))
            .then_with(|| ta.bbox.x2.total_cmp(&tb.bbox.x2))
            .then_with(|| ta.bbox.y2.total_cmp(&tb.bbox.y2))
    });

    let mut matched = vec![false; dets.len()];
    let (mut di, mut gi) = (0usize, 0usize);
    while di < det_order.len() {
        let class = dets[det_order[di]].class;
        let d_end = di + det_order[di..].partition_point(|&i| dets[i].class == class);
        while gi < gt_order.len() && truths[gt_order[gi]].class < class {
            gi += 1;
        }
        let g_end = gi + gt_order[gi..].partition_point(|&i| truths[i].class == class);
        let ng = g_end - gi;
        if ng > 0 {
            let mut taken = vec![false; ng];
            let gt_areas: Vec<f64> =
                gt_order[gi..g_end].iter().map(|&g| box_area_f64(&truths[g].bbox)).collect();
            for &d in &det_order[di..d_end] {
                let db = &dets[d].bbox;
                let d_area = box_area_f64(db);
                let (mut best, mut best_g) = (CALIBRATION_MATCH_IOU, None);
                for local_g in 0..ng {
                    if taken[local_g] {
                        continue;
                    }
                    let v = iou_f64(db, d_area, &truths[gt_order[gi + local_g]].bbox, gt_areas[local_g]);
                    if v >= best {
                        best = v;
                        best_g = Some(local_g);
                    }
                }
                if let Some(local_g) = best_g {
                    taken[local_g] = true;
                    matched[d] = true;
                }
            }
        }
        di = d_end;
        gi = g_end;
    }

    out.reserve(dets.len());
    for (idx, d) in dets.iter().enumerate() {
        out.push((clean_f64((d.score as f64).clamp(0.0, 1.0)), matched[idx]));
    }
}

fn check_calibration_report_finite(r: &OmniCalibrationReport) -> Result<()> {
    let ok = [
        r.detect_ece,
        r.detect_brier,
        r.detect_aurc,
        r.forecast_horizon_coverage,
        r.prior_mismatch_temporal_map50,
        r.prior_mismatch_stateless_map50,
        r.prior_mismatch_delta_map50,
    ]
    .into_iter()
    .all(f64::is_finite)
        && [r.forecast_ece_mean, r.forecast_brier_mean, r.ood_auroc]
            .into_iter()
            .flatten()
            .all(f64::is_finite);
    if !ok {
        return Err(OmniBenchError::Entry(
            "omni calibration report contains a non-finite floating-point value".into(),
        ));
    }
    Ok(())
}

fn compute_calibration_fingerprint(
    cfg: &OmniBenchConfig,
    active_horizons: &[u32],
    r: &OmniCalibrationReport,
) -> String {
    let mut h = Digest128::new(0x0A1C_A11B_5017_0001);
    h.write_u32(r.engine_version);
    h.write_str(&r.env_name);
    h.write_u32s(&cfg.resolution);
    h.write_u64s(&[
        cfg.episodes as u64,
        cfg.context_len as u64,
        cfg.horizon as u64,
        active_horizons.len() as u64,
    ]);
    h.write_u32s(active_horizons);
    h.write_policy(&cfg.policy);
    h.write_u64(cfg.seed);
    if cfg.continuous {
        h.write_u8(1);
    }
    h.write_str(&r.entry_name);
    h.write_u64(r.num_bins as u64);
    h.write_f64s(&[r.detect_ece, r.detect_brier, r.detect_aurc]);
    h.write_u64(r.detect_samples);
    h.write_opt_f64s(&[r.forecast_ece_mean, r.forecast_brier_mean]);
    h.write_f64(r.forecast_horizon_coverage);
    h.write_u64(r.forecast_samples);
    h.write_opt_f64(r.ood_auroc);
    h.write_f64s(&[
        r.prior_mismatch_temporal_map50,
        r.prior_mismatch_stateless_map50,
        r.prior_mismatch_delta_map50,
    ]);
    h.finish_hex()
}
