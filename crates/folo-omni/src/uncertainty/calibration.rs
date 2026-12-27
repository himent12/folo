//! Pure-Rust (`wasm32`-clean) post-hoc confidence calibration, horizon reliability decay fitting,
//! finite-sample split-conformal quantiles, and 4-side DFL localization uncertainty.

use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::Detection;

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::engine::to_cpu_f32_vec;
use crate::engine::tta::cmp_detection_desc;
use crate::error::{Result, bail_omni, check_ge1, check_nonneg_f32, check_pos_f32, ensure_omni};

use super::{CalibratedDetection, OmniCalibration};

const LOG_TEMP_MIN: f64 = -4.0;
const LOG_TEMP_MAX: f64 = 4.0;
const PROB_CLAMP_EPS: f64 = 1e-7;

/// Binary Shannon entropy `H(p) = -(p ln p + (1 - p) ln(1 - p))` in nats (`>= 0.0`).
#[inline]
pub(crate) fn binary_entropy_f64(p: f64) -> f64 {
    let pc = p.clamp(0.0, 1.0);
    let mut h = 0.0;
    if pc > 0.0 {
        h -= pc * pc.ln();
    }
    let q = 1.0 - pc;
    if q > 0.0 {
        h -= q * q.ln();
    }
    h.max(0.0)
}

/// Binary Shannon entropy `H(p)` in nats (`>= 0.0`) for an `f32` probability.
#[inline]
pub(crate) fn binary_entropy_f32(p: f32) -> f32 {
    binary_entropy_f64(f64::from(p)) as f32
}

#[inline]
pub(crate) fn sigmoid_f64(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

/// Coarse 64-point bracket + 56-step golden-section 1-D minimization on `[lo, hi]`.
fn minimize_1d_grid_golden(lo: f64, hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    const GRID: usize = 64;
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let step = (hi - lo) / GRID as f64;
    let (mut best_i, mut best_val) = (0usize, f64::INFINITY);
    for i in 0..=GRID {
        let v = f(lo + step * i as f64);
        if v < best_val {
            (best_i, best_val) = (i, v);
        }
    }
    let mut a = (lo + best_i.saturating_sub(1) as f64 * step).max(lo);
    let mut b = (lo + (best_i + 1).min(GRID) as f64 * step).min(hi);
    let (mut c, mut d) = (b - (b - a) * INV_PHI, a + (b - a) * INV_PHI);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..56 {
        if fc < fd {
            (b, d, fd) = (d, c, fc);
            c = b - (b - a) * INV_PHI;
            fc = f(c);
        } else {
            (a, c, fc) = (c, d, fd);
            d = a + (b - a) * INV_PHI;
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Apply scalar temperature scaling `sigmoid(logit(p) / temperature)` to a probability `p`.
#[inline]
pub(crate) fn scale_prob_temperature(prob: f32, temperature: f32) -> f32 {
    let p = f64::from(prob).clamp(PROB_CLAMP_EPS, 1.0 - PROB_CLAMP_EPS);
    let scaled = (p / (1.0 - p)).ln() / f64::from(temperature);
    (sigmoid_f64(scaled) as f32).clamp(0.0, 1.0)
}

/// Mean binary negative log-likelihood (cross-entropy) of `logits / temperature` against binary `labels`.
pub fn binary_nll_at_temperature(logits: &[f32], labels: &[bool], temperature: f32) -> Result<f64> {
    ensure_omni!(
        !logits.is_empty() && logits.len() == labels.len(),
        "binary_nll_at_temperature: logits ({}) and labels ({}) must be non-empty and equal length",
        logits.len(),
        labels.len()
    );
    check_pos_f32("binary_nll_at_temperature", "temperature", temperature)?;
    let inv_t = 1.0 / f64::from(temperature);
    let mut sum = 0.0f64;
    for (&z, &y) in logits.iter().zip(labels) {
        ensure_omni!(z.is_finite(), "binary_nll_at_temperature: non-finite logit {z}");
        let u = f64::from(z) * inv_t;
        let y_f = if y { 1.0 } else { 0.0 };
        sum += u.max(0.0) - u * y_f + (-u.abs()).exp().ln_1p();
    }
    Ok(sum / logits.len() as f64)
}

fn binary_nll_and_derivs_beta(logits: &[f32], labels: &[bool], beta: f64) -> (f64, f64, f64) {
    let n = logits.len() as f64;
    let (mut loss, mut grad, mut hess) = (0.0f64, 0.0f64, 0.0f64);
    for (&z, &y) in logits.iter().zip(labels) {
        let zf = f64::from(z);
        let u = zf * beta;
        let y_f = if y { 1.0 } else { 0.0 };
        loss += u.max(0.0) - u * y_f + (-u.abs()).exp().ln_1p();
        let p = sigmoid_f64(u);
        grad += (p - y_f) * zf;
        hess += p * (1.0 - p) * zf * zf;
    }
    (loss / n, grad / n, hess / n)
}

/// Fit scalar temperature `T > 0` minimizing binary cross-entropy NLL on calibration `(logits, labels)`
/// via bracketed golden-section search + safeguarded Newton refinement in inverse temperature `beta = 1/T`.
pub fn fit_temperature_binary(logits: &[f32], labels: &[bool]) -> Result<f32> {
    ensure_omni!(
        !logits.is_empty() && logits.len() == labels.len(),
        "fit_temperature_binary: logits ({}) and labels ({}) must be non-empty and equal length",
        logits.len(),
        labels.len()
    );
    for &z in logits {
        ensure_omni!(z.is_finite(), "fit_temperature_binary: non-finite logit {z}");
    }
    if logits.iter().all(|&z| z == 0.0) {
        return Ok(1.0);
    }

    let eval_log_t = |log_t: f64| binary_nll_and_derivs_beta(logits, labels, (-log_t).exp()).0;
    let mut best_log_t = minimize_1d_grid_golden(LOG_TEMP_MIN, LOG_TEMP_MAX, eval_log_t);
    let mut best_loss = eval_log_t(best_log_t);

    // Safeguarded Newton polish in beta = 1 / T.
    let beta_min = (-LOG_TEMP_MAX).exp();
    let beta_max = (-LOG_TEMP_MIN).exp();
    let mut beta = (-best_log_t).exp();
    for _ in 0..8 {
        let (_, g, h) = binary_nll_and_derivs_beta(logits, labels, beta);
        if h <= 1e-12 || g.abs() <= 1e-12 {
            break;
        }
        let cand = (beta - g / h).clamp(beta_min, beta_max);
        let cand_loss = binary_nll_and_derivs_beta(logits, labels, cand).0;
        if cand_loss < best_loss {
            beta = cand;
            best_loss = cand_loss;
            best_log_t = -beta.ln();
        } else {
            break;
        }
    }

    Ok(best_log_t.exp() as f32)
}

/// Fit non-negative exponential horizon reliability decay rate `lambda >= 0` in
/// `r(h) = exp(-lambda * (h - 1))` from 1-based rollout `horizons` and observed `accuracies`.
pub fn fit_horizon_decay(horizons: &[usize], accuracies: &[f32]) -> Result<f32> {
    ensure_omni!(
        !horizons.is_empty() && horizons.len() == accuracies.len(),
        "fit_horizon_decay: horizons ({}) and accuracies ({}) must be non-empty and equal length",
        horizons.len(),
        accuracies.len()
    );
    let mut min_h = usize::MAX;
    let mut max_h = 0usize;
    let mut max_acc = 0.0f64;
    for (&h, &acc) in horizons.iter().zip(accuracies) {
        check_ge1("fit_horizon_decay", "horizons", h)?;
        check_nonneg_f32("fit_horizon_decay", "accuracies", acc)?;
        min_h = min_h.min(h);
        max_h = max_h.max(h);
        max_acc = max_acc.max(f64::from(acc));
    }
    if min_h == max_h || max_acc <= 1e-9 {
        return Ok(0.0);
    }

    // Anchor baseline at the earliest observed horizon `min_h` so `target(h) = exp(-lambda * (h - min_h))`.
    let mut base_sum = 0.0f64;
    let mut base_cnt = 0usize;
    for (&h, &acc) in horizons.iter().zip(accuracies) {
        if h == min_h {
            base_sum += f64::from(acc);
            base_cnt += 1;
        }
    }
    let acc_base = (base_sum / base_cnt.max(1) as f64).max(1e-6);

    let eval_lambda = |lam: f64| -> f64 {
        horizons
            .iter()
            .zip(accuracies)
            .map(|(&h, &acc)| {
                let diff = (-lam * (h - min_h) as f64).exp() - (f64::from(acc) / acc_base).clamp(0.0, 1.0);
                diff * diff
            })
            .sum()
    };
    Ok(minimize_1d_grid_golden(0.0, 10.0, eval_lambda).max(0.0) as f32)
}

/// Compute the exact finite-sample split-conformal quantile at miscoverage level `alpha in (0, 1)`:
/// the `ceil((n + 1) * (1 - alpha))`-th smallest value of `nonconformity_scores`.
///
/// Under exchangeability of calibration and test nonconformity scores `s_i`, accepting predictions
/// with `s_test <= q_hat` guarantees marginal coverage `P(s_test <= q_hat) >= 1 - alpha`:
/// - When `ceil((n + 1) * (1 - alpha)) <= n`, returns the exact order statistic `sorted[rank - 1]`.
/// - When `rank == n + 1` (i.e. `alpha < 1 / (n + 1)`): if every calibration score lies in
///   `[0.0, 1.0]` (bounded nonconformity scores such as `1 - prob`), returns the known upper bound
///   `1.0` (which trivially achieves `>= 1 - alpha` coverage); otherwise returns an explicit error
///   because no finite upper bound is known for unbounded scores.
pub fn fit_conformal_threshold(nonconformity_scores: &[f32], alpha: f32) -> Result<f32> {
    ensure_omni!(
        !nonconformity_scores.is_empty(),
        "fit_conformal_threshold: nonconformity_scores must be non-empty"
    );
    ensure_omni!(
        alpha.is_finite() && alpha > 0.0 && alpha < 1.0,
        "fit_conformal_threshold: alpha must be finite in (0.0, 1.0), got {alpha}"
    );
    let mut sorted = Vec::with_capacity(nonconformity_scores.len());
    for &s in nonconformity_scores {
        ensure_omni!(s.is_finite(), "fit_conformal_threshold: non-finite score {s}");
        sorted.push(s);
    }
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    let rank_1based = ((n as f64 + 1.0) * (1.0 - f64::from(alpha))).ceil() as usize;
    if rank_1based > n {
        if sorted.first().is_some_and(|&s| s >= 0.0) && sorted.last().is_some_and(|&s| s <= 1.0) {
            return Ok(1.0);
        }
        bail_omni!(
            "fit_conformal_threshold: n={n} calibration samples cannot guarantee finite-sample coverage 1 - alpha = {} (requires alpha >= 1/(n+1) = {:.6} or [0, 1]-bounded scores)",
            1.0 - f64::from(alpha),
            1.0 / (n as f64 + 1.0)
        );
    }
    let idx = rank_1based.saturating_sub(1);
    Ok(sorted[idx])
}

/// Compute mean 4-side DFL bin entropy (nats) and per-side `[left, top, right, bottom]` pixel
/// standard deviation from `4 * reg_max` contiguous side logits and anchor `stride`.
pub fn dfl_box_uncertainty_from_logits(
    side_logits: &[f32],
    reg_max: usize,
    stride: f32,
) -> Result<(f32, [f32; 4])> {
    ensure_omni!(reg_max >= 2, "dfl_box_uncertainty: reg_max must be >= 2, got {reg_max}");
    ensure_omni!(
        side_logits.len() == 4 * reg_max,
        "dfl_box_uncertainty: expected {} logits (4 * reg_max), got {}",
        4 * reg_max,
        side_logits.len()
    );
    check_pos_f32("dfl_box_uncertainty", "stride", stride)?;

    let mut entropy_sum = 0.0f64;
    let mut std_px = [0.0f32; 4];
    let mut probs = vec![0.0f64; reg_max];

    for (side, out_std) in std_px.iter_mut().enumerate() {
        let slice = &side_logits[side * reg_max..(side + 1) * reg_max];
        let mut max_z = f64::NEG_INFINITY;
        for &z in slice {
            ensure_omni!(z.is_finite(), "dfl_box_uncertainty: non-finite DFL logit {z}");
            max_z = max_z.max(f64::from(z));
        }
        let mut z_sum = 0.0f64;
        for (p, &z) in probs.iter_mut().zip(slice) {
            let e = (f64::from(z) - max_z).exp();
            *p = e;
            z_sum += e;
        }
        let inv_sum = 1.0 / z_sum.max(1e-30);
        let mut mean_bin = 0.0f64;
        let mut side_entropy = 0.0f64;
        for (bin, p) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            let pk = *p;
            if pk > 0.0 {
                side_entropy -= pk * pk.ln();
                mean_bin += pk * bin as f64;
            }
        }
        let mut var_bin = 0.0f64;
        for (bin, &pk) in probs.iter().enumerate() {
            let d = bin as f64 - mean_bin;
            var_bin += pk * d * d;
        }
        entropy_sum += side_entropy.max(0.0);
        *out_std = (var_bin.max(0.0).sqrt() * f64::from(stride)) as f32;
    }

    Ok(((entropy_sum * 0.25) as f32, std_px))
}

fn validate_head_dfl(head: &HeadOutputV2, batch_idx: usize, caller: &str) -> Result<(usize, usize)> {
    let (b, a, rm) = (head.batch(), head.num_anchors(), head.reg_max);
    ensure_omni!(batch_idx < b, "{caller}: batch_idx {batch_idx} out of range (batch={b})");
    ensure_omni!(
        head.box_raw.dims() == [b, 4 * rm, a] && head.anchors.strides.len() == a,
        "{caller}: box_raw {:?} / strides len {} incompatible with {a} anchors and reg_max={rm}",
        head.box_raw.dims(),
        head.anchors.strides.len()
    );
    check_wasm_gpu_readback(head.box_raw.device(), caller)?;
    Ok((a, rm))
}

/// Compute 4-side DFL bin entropy (nats) and per-side pixel standard deviation for every anchor
/// in `head.box_raw` at `batch_idx`.
pub fn dfl_box_uncertainty(head: &HeadOutputV2, batch_idx: usize) -> Result<(Vec<f32>, Vec<[f32; 4]>)> {
    let (a, rm) = validate_head_dfl(head, batch_idx, "dfl_box_uncertainty")?;
    let flat = to_cpu_f32_vec(&head.box_raw.narrow(0, batch_idx, 1)?)?;
    let mut entropies = Vec::with_capacity(a);
    let mut stds = Vec::with_capacity(a);
    let mut buf = vec![0.0f32; 4 * rm];
    for anc in 0..a {
        for c in 0..(4 * rm) {
            buf[c] = flat[c * a + anc];
        }
        let (ent, std_px) = dfl_box_uncertainty_from_logits(&buf, rm, head.anchors.strides[anc])?;
        entropies.push(ent);
        stds.push(std_px);
    }
    Ok((entropies, stds))
}

/// Compute 4-side DFL bin entropy (nats) and per-side pixel standard deviation for a single
/// `(batch_idx, anchor_idx)` in `head.box_raw` without downloading all anchors.
pub fn dfl_box_uncertainty_at(
    head: &HeadOutputV2,
    batch_idx: usize,
    anchor_idx: usize,
) -> Result<(f32, [f32; 4])> {
    let (a, rm) = validate_head_dfl(head, batch_idx, "dfl_box_uncertainty_at")?;
    ensure_omni!(anchor_idx < a, "dfl_box_uncertainty_at: anchor_idx {anchor_idx} out of range (A={a})");
    let col = to_cpu_f32_vec(&head.box_raw.narrow(0, batch_idx, 1)?.narrow(2, anchor_idx, 1)?)?;
    dfl_box_uncertainty_from_logits(&col, rm, head.anchors.strides[anchor_idx])
}

/// Apply [`OmniCalibration`] (classification temperature, horizon decay, and optional conformal
/// score gating) to a slice of decoded [`Detection`]s, optionally attaching DFL localization
/// statistics and ensemble agreement ratios.
pub fn calibrate_detections(
    dets: &[Detection],
    cal: &OmniCalibration,
    horizon: usize,
    dfl_stats: Option<&[(f32, [f32; 4])]>,
    ensemble_agreement: Option<&[f32]>,
) -> Result<Vec<CalibratedDetection>> {
    cal.validate()?;
    if let Some(dfl) = dfl_stats {
        ensure_omni!(
            dfl.len() == dets.len(),
            "calibrate_detections: dfl_stats len ({}) != dets len ({})",
            dfl.len(),
            dets.len()
        );
    }
    if let Some(agree) = ensemble_agreement {
        ensure_omni!(
            agree.len() == dets.len(),
            "calibrate_detections: ensemble_agreement len ({}) != dets len ({})",
            agree.len(),
            dets.len()
        );
    }
    let h_factor = cal.horizon_reliability(horizon);
    let mut out = Vec::with_capacity(dets.len());
    for (i, d) in dets.iter().enumerate() {
        let raw_score = d.score;
        let calibrated_score = (cal.calibrate_cls_prob(raw_score) * h_factor).clamp(0.0, 1.0);
        let reliable = match cal.conformal_score_quantile {
            Some(q_hat) => (1.0 - calibrated_score) <= q_hat,
            None => true,
        };
        let (dfl_entropy, box_std_px) = dfl_stats.map_or((0.0, [0.0; 4]), |s| s[i]);
        let agreement = ensemble_agreement.map(|a| a[i].clamp(0.0, 1.0));
        out.push(CalibratedDetection {
            det: Detection { score: calibrated_score, ..*d },
            raw_score,
            calibrated_score,
            dfl_entropy,
            box_std_px,
            ensemble_agreement: agreement,
            reliable,
        });
    }
    Ok(out)
}

/// Decode and calibrate one rolled-out [`crate::OmniRolloutStep`] at 1-based `horizon`.
pub(crate) fn calibrate_rollout_step(
    step: &crate::engine::OmniRolloutStep,
    omni: &crate::model::FoloOmniModel,
    nms: &folo_vision::nms::NmsConfig,
    iou_alpha: f32,
    cal: &OmniCalibration,
    horizon: usize,
) -> Result<crate::engine::AnticipatedStep> {
    let mut detections = step.anticipated_detections(omni, nms, iou_alpha)?;
    let h_factor = cal.horizon_reliability(horizon);
    for d in &mut detections {
        d.score = (cal.calibrate_cls_prob(d.score) * h_factor).clamp(0.0, 1.0);
    }
    detections.sort_by(cmp_detection_desc);
    let (rv, dv) = crate::engine::download_pair_f32(step.reward_tensor.as_ref(), step.done_logits.as_ref())?;
    let reward = rv.map(|v| folo_world::symexp_f32(v.first().copied().unwrap_or(0.0)));
    let done_prob = match dv {
        Some(v) => {
            ensure_omni!(v.len() == 2, "anticipate_calibrated: done_logits expected 2 values");
            Some(cal.calibrate_done_logits(v[0], v[1])?)
        }
        None => None,
    };
    let uncertainty =
        Some(super::PredictiveUncertainty::from_horizon_decay(horizon, cal.horizon_decay_lambda, done_prob));
    Ok(crate::engine::AnticipatedStep { horizon, detections, reward, done_prob, uncertainty })
}
