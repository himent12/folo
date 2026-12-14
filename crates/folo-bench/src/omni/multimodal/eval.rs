//! Validation, strictly proper CRPS/Best-of-K/mode-coverage/spread-skill scoring, and 128-bit
//! fingerprinting for [`super::evaluate_omni_multimodal`].

use std::cmp::Ordering;

use folo_data::mix_seed;
use folo_data::world::FrameBox;
use folo_vision::{Detection, Evaluator, Truth, Xyxy};
use rayon::prelude::*;

use super::{
    AmbiguousPrefixContext, AmbiguousScenario, MultimodalOmniEntry, MultimodalPrediction,
    NUM_SCENARIO_CLASSES, OMNI_MULTIMODAL_BENCH_VERSION, OmniMultimodalBenchConfig, OmniMultimodalReport,
    ScenarioMultimodalMetrics,
};
use crate::omni::entries::frame_boxes_to_truths;
use crate::omni::{OmniBenchError, Result};
use crate::world::report::{Digest128, clean_f64};

#[inline]
fn opt_point_dist(a: Option<[f64; 2]>, b: Option<[f64; 2]>) -> f64 {
    match (a, b) {
        (Some(pa), Some(pb)) => {
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            (dx * dx + dy * dy).sqrt()
        }
        (None, None) => 0.0,
        _ => 1.0,
    }
}

/// Consistent 3-D Euclidean embedding of an optional normalized 2-D centroid used by both ensemble
/// spread and ensemble-mean RMSE so missing detections receive identical treatment in numerator and
/// denominator (and an exact calibrated distribution always satisfies `E[spread^2] == E[skill^2]`).
#[inline]
fn embed_opt_centroid(c: Option<[f64; 2]>) -> [f64; 3] {
    match c {
        Some([x, y]) => [x, y, 0.0],
        None => [0.5, 0.5, 1.0],
    }
}

#[inline]
fn dist_sq_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn best_class0_centroid(clean_dets: &[Detection], resolution: [u32; 2]) -> Option<[f64; 2]> {
    let inv_w = 1.0 / (resolution[0].max(1) as f64);
    let inv_h = 1.0 / (resolution[1].max(1) as f64);
    let centroid = |d: &Detection| -> [f64; 2] {
        let cx = 0.5 * (d.bbox.x1 as f64 + d.bbox.x2 as f64) * inv_w;
        let cy = 0.5 * (d.bbox.y1 as f64 + d.bbox.y2 as f64) * inv_h;
        [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)]
    };
    clean_dets
        .iter()
        .filter(|d| d.class == 0)
        .max_by(|a, b| {
            a.score.total_cmp(&b.score).then_with(|| {
                let ca = centroid(a);
                let cb = centroid(b);
                cb[0].total_cmp(&ca[0]).then_with(|| cb[1].total_cmp(&ca[1]))
            })
        })
        .map(centroid)
}

fn gt_class0_centroid(boxes: &[FrameBox]) -> Option<[f64; 2]> {
    boxes.iter().find(|b| b.class_id == 0).map(|b| [b.cx as f64, b.cy as f64])
}

fn validate_prediction(
    pred: &MultimodalPrediction,
    num_futures: usize,
    horizon: usize,
    resolution: [u32; 2],
) -> Result<Vec<f64>> {
    if pred.branches.len() != num_futures {
        return Err(OmniBenchError::Entry(format!(
            "forecast_futures returned {} branches, expected {num_futures}",
            pred.branches.len()
        )));
    }
    for (k, branch) in pred.branches.iter().enumerate() {
        if branch.step_detections.len() != horizon {
            return Err(OmniBenchError::Entry(format!(
                "branch {k} returned {} horizon detection steps, expected {horizon}",
                branch.step_detections.len()
            )));
        }
        if let Some(ref frames) = branch.step_frames {
            if frames.len() != horizon {
                return Err(OmniBenchError::Entry(format!(
                    "branch {k} returned {} frames, expected {horizon}",
                    frames.len()
                )));
            }
            for (h, img) in frames.iter().enumerate() {
                if [img.width, img.height] != resolution {
                    return Err(OmniBenchError::Entry(format!(
                        "branch {k} step {h} frame resolution {:?} != expected {resolution:?}",
                        [img.width, img.height]
                    )));
                }
            }
        }
    }
    if let Some(ref ws) = pred.weights {
        if ws.len() != num_futures {
            return Err(OmniBenchError::Entry(format!(
                "weights len {} != num_futures {num_futures}",
                ws.len()
            )));
        }
        let mut sum = 0.0f64;
        for (k, &w) in ws.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(OmniBenchError::Entry(format!(
                    "weights[{k}] must be finite and >= 0.0, got {w}"
                )));
            }
            sum += w;
        }
        if (sum - 1.0).abs() > 1e-6 {
            return Err(OmniBenchError::Entry(format!("weights must sum to 1.0 (within 1e-6), got {sum}")));
        }
        Ok(ws.iter().map(|&w| w / sum).collect())
    } else {
        Ok(vec![1.0 / (num_futures as f64); num_futures])
    }
}

fn sanitize_dets(dets: &[Detection], resolution: [u32; 2]) -> Vec<Detection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    dets.iter()
        .filter_map(|d| {
            if (d.class as usize) >= NUM_SCENARIO_CLASSES
                || !d.score.is_finite()
                || !d.bbox.x1.is_finite()
                || !d.bbox.y1.is_finite()
                || !d.bbox.x2.is_finite()
                || !d.bbox.y2.is_finite()
            {
                return None;
            }
            let x1 = d.bbox.x1.clamp(0.0, wf);
            let y1 = d.bbox.y1.clamp(0.0, hf);
            let x2 = d.bbox.x2.clamp(0.0, wf);
            let y2 = d.bbox.y2.clamp(0.0, hf);
            (x2 > x1 && y2 > y1).then_some(Detection {
                bbox: Xyxy::new(x1, y1, x2, y2),
                score: d.score,
                class: d.class,
            })
        })
        .collect()
}

#[inline]
fn xyxy_iou(a: Xyxy, b: Xyxy) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 }
}

/// Deterministic class-aware IoU@0.50 branch match score `(mean_f1_at_50, mean_matched_iou)` across
/// all horizon steps, used to pick the best box-matching candidate branch for `oracle_k_map50`.
fn branch_box_match_score(branch_dets: &[Vec<Detection>], gt_truths: &[Vec<Truth>]) -> (f64, f64) {
    let h = branch_dets.len().min(gt_truths.len());
    if h == 0 {
        return (0.0, 0.0);
    }
    let mut f1_sum = 0.0f64;
    let mut iou_sum = 0.0f64;
    for step in 0..h {
        let dets = &branch_dets[step];
        let truths = &gt_truths[step];
        if dets.is_empty() && truths.is_empty() {
            f1_sum += 1.0;
            iou_sum += 1.0;
            continue;
        }
        if dets.is_empty() || truths.is_empty() {
            continue;
        }
        let mut order: Vec<usize> = (0..dets.len()).collect();
        order.sort_by(|&a, &b| {
            let da = &dets[a];
            let db = &dets[b];
            db.score
                .total_cmp(&da.score)
                .then_with(|| da.class.cmp(&db.class))
                .then_with(|| da.bbox.x1.total_cmp(&db.bbox.x1))
                .then_with(|| da.bbox.y1.total_cmp(&db.bbox.y1))
                .then_with(|| da.bbox.x2.total_cmp(&db.bbox.x2))
                .then_with(|| da.bbox.y2.total_cmp(&db.bbox.y2))
        });
        let mut used = vec![false; truths.len()];
        let mut tp = 0usize;
        let mut step_iou = 0.0f64;
        for &di in &order {
            let det = &dets[di];
            let mut best_t: Option<(usize, f32)> = None;
            for (ti, tr) in truths.iter().enumerate() {
                if used[ti] || tr.class != det.class {
                    continue;
                }
                let iou = xyxy_iou(det.bbox, tr.bbox);
                if iou >= 0.50 && best_t.is_none_or(|(_, bi)| iou > bi) {
                    best_t = Some((ti, iou));
                }
            }
            if let Some((ti, iou)) = best_t {
                used[ti] = true;
                tp += 1;
                step_iou += iou as f64;
            }
        }
        f1_sum += (2.0 * tp as f64) / ((dets.len() + truths.len()) as f64);
        iou_sum += step_iou / (truths.len() as f64);
    }
    (f1_sum / (h as f64), iou_sum / (h as f64))
}

struct PreparedPrefixCase {
    prefix: AmbiguousPrefixContext,
    sample_seed: u64,
    mode_final_centroids: Vec<Option<[f64; 2]>>,
    /// Box-only future realizations `[realizations_per_prefix][horizon]` (zero wasted RGB RAM).
    realization_boxes: Vec<Vec<Vec<FrameBox>>>,
}

fn prepare_scenario_cases(
    scenario: AmbiguousScenario,
    scenario_idx: usize,
    cfg: &OmniMultimodalBenchConfig,
) -> Result<Vec<PreparedPrefixCase>> {
    (0..cfg.num_prefixes)
        .into_par_iter()
        .map(|p_idx| {
            let prefix_seed =
                mix_seed(&[cfg.seed, scenario.domain_tag(), scenario_idx as u64, 0x5052_4546, p_idx as u64]);
            let sample_seed = mix_seed(&[prefix_seed, 0x5341_4D50]);
            let prefix =
                scenario.prefix_context_with(prefix_seed, cfg.resolution, cfg.context_len, cfg.horizon)?;
            let n_modes = scenario.true_mode_probs().len();
            let mut mode_final_centroids = Vec::with_capacity(n_modes);
            for m in 0..n_modes {
                let mb = scenario.realize_mode_boxes_with(prefix_seed, m, cfg.horizon)?;
                mode_final_centroids.push(gt_class0_centroid(mb.last().expect("horizon >= 1")));
            }
            let mut realization_boxes = Vec::with_capacity(cfg.realizations_per_prefix);
            for r_idx in 0..cfg.realizations_per_prefix {
                let r_seed = mix_seed(&[prefix_seed, 0x5245_414C, r_idx as u64]);
                realization_boxes.push(scenario.sample_ground_truth_boxes_with(
                    prefix_seed,
                    r_seed,
                    cfg.horizon,
                )?);
            }
            Ok(PreparedPrefixCase { prefix, sample_seed, mode_final_centroids, realization_boxes })
        })
        .collect()
}

fn evaluate_single_scenario<E: MultimodalOmniEntry + ?Sized>(
    scenario: AmbiguousScenario,
    scenario_idx: usize,
    cfg: &OmniMultimodalBenchConfig,
    entry: &mut E,
) -> Result<ScenarioMultimodalMetrics> {
    let cases = prepare_scenario_cases(scenario, scenario_idx, cfg)?;
    let true_probs = scenario.true_mode_probs();
    let active_mode_count = true_probs.iter().filter(|&&p| p > 0.0).count().max(1);

    let mut min_ade_sum = 0.0f64;
    let mut min_fde_sum = 0.0f64;
    let mut crps_sum = 0.0f64;
    let mut total_realizations = 0u64;

    let mut coverage_sum = 0.0f64;
    let mut brier_sum = 0.0f64;
    let mut spread_sq_sum = 0.0f64;
    let mut skill_sq_sum = 0.0f64;
    let mut prefix_count = 0u64;

    let mut oracle_eval = Evaluator::new(NUM_SCENARIO_CLASSES);

    for case in &cases {
        let pred = entry.forecast_futures(&case.prefix, cfg.num_futures, case.sample_seed)?;
        let weights = validate_prediction(&pred, cfg.num_futures, cfg.horizon, cfg.resolution)?;
        let k = cfg.num_futures;

        // Sanitize all detections once up front so centroid metrics and AP@0.50 operate on the
        // exact same valid, clamped detections (malformed/NaN boxes can never poison CRPS).
        let clean_dets: Vec<Vec<Vec<Detection>>> = pred
            .branches
            .iter()
            .map(|b| b.step_detections.iter().map(|dets| sanitize_dets(dets, cfg.resolution)).collect())
            .collect();

        // Extract normalized class-0 centroid trajectories `[K][H]`.
        let branch_centroids: Vec<Vec<Option<[f64; 2]>>> = clean_dets
            .iter()
            .map(|steps| steps.iter().map(|dets| best_class0_centroid(dets, cfg.resolution)).collect())
            .collect();
        let final_centroids: Vec<Option<[f64; 2]>> =
            branch_centroids.iter().map(|traj| *traj.last().expect("horizon >= 1")).collect();

        // Pairwise dispersion term for empirical Energy Score (CRPS): 0.5 * sum_{i,j} w_i w_j ||x_i - x_j||.
        let mut pair_term = 0.0f64;
        for i in 0..k {
            for j in 0..k {
                pair_term += weights[i] * weights[j] * opt_point_dist(final_centroids[i], final_centroids[j]);
            }
        }
        let half_pair_term = 0.5 * pair_term;

        // Ensemble mean & spread in consistent 3-D presence embedding (missing branches are weighted
        // identically in both spread and ensemble-mean RMSE).
        let mut ens_phi = [0.0f64; 3];
        for (i, &c) in final_centroids.iter().enumerate() {
            let phi = embed_opt_centroid(c);
            ens_phi[0] += weights[i] * phi[0];
            ens_phi[1] += weights[i] * phi[1];
            ens_phi[2] += weights[i] * phi[2];
        }
        let mut prefix_spread_sq = 0.0f64;
        for (i, &c) in final_centroids.iter().enumerate() {
            prefix_spread_sq += weights[i] * dist_sq_3d(embed_opt_centroid(c), ens_phi);
        }
        spread_sq_sum += prefix_spread_sq;

        // Mode coverage (positive-probability branches only) and multiclass Brier score.
        let mut covered = vec![false; true_probs.len()];
        let mut pred_mode_mass = vec![0.0f64; true_probs.len()];
        let mut off_manifold_mass = 0.0f64;
        for (i, &fc) in final_centroids.iter().enumerate() {
            let mut best_mode: Option<(usize, f64)> = None;
            for (m, &mc) in case.mode_final_centroids.iter().enumerate() {
                if true_probs[m] <= 0.0 {
                    continue;
                }
                let d = opt_point_dist(fc, mc);
                if d <= cfg.mode_match_radius && best_mode.is_none_or(|(_, bd)| d < bd) {
                    best_mode = Some((m, d));
                }
            }
            if let Some((m, _)) = best_mode {
                if weights[i] > 0.0 {
                    covered[m] = true;
                }
                pred_mode_mass[m] += weights[i];
            } else {
                off_manifold_mass += weights[i];
            }
        }
        let covered_active =
            covered.iter().zip(&true_probs).filter(|&(&is_cov, &p)| is_cov && p > 0.0).count();
        coverage_sum += (covered_active as f64) / (active_mode_count as f64);

        let mut brier = off_manifold_mass * off_manifold_mass;
        for (q, p) in pred_mode_mass.iter().zip(&true_probs) {
            let diff = q - p;
            brier += diff * diff;
        }
        brier_sum += brier;

        // Score every stochastic ground-truth realization against the K predicted futures.
        let mut prefix_skill_sq = 0.0f64;
        for gt_boxes in &case.realization_boxes {
            let gt_traj: Vec<Option<[f64; 2]>> = gt_boxes.iter().map(|b| gt_class0_centroid(b)).collect();
            let gt_final = *gt_traj.last().expect("horizon >= 1");
            let gt_truths: Vec<Vec<Truth>> =
                gt_boxes.iter().map(|b| frame_boxes_to_truths(b, cfg.resolution)).collect();

            let mut best_ade = f64::INFINITY;
            let mut best_fde = f64::INFINITY;
            let mut best_map_branch = 0usize;
            let mut best_map_key: Option<(f64, f64, f64)> = None;
            let mut linear_term = 0.0f64;

            for i in 0..k {
                let mut ade = 0.0f64;
                for h in 0..cfg.horizon {
                    ade += opt_point_dist(branch_centroids[i][h], gt_traj[h]);
                }
                ade /= cfg.horizon as f64;
                if ade < best_ade {
                    best_ade = ade;
                }
                let fde = opt_point_dist(final_centroids[i], gt_final);
                if fde < best_fde {
                    best_fde = fde;
                }
                linear_term += weights[i] * fde;

                let (f1_50, avg_iou) = branch_box_match_score(&clean_dets[i], &gt_truths);
                let better_map = match best_map_key {
                    None => true,
                    Some((bf1, biou, bade)) => match f1_50.total_cmp(&bf1) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => match avg_iou.total_cmp(&biou) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => ade < bade,
                        },
                    },
                };
                if better_map {
                    best_map_key = Some((f1_50, avg_iou, ade));
                    best_map_branch = i;
                }
            }

            let raw_crps = linear_term - half_pair_term;
            if !raw_crps.is_finite() {
                return Err(OmniBenchError::Entry(
                    "multimodal omni benchmark encountered non-finite CRPS energy score".into(),
                ));
            }
            min_ade_sum += best_ade;
            min_fde_sum += best_fde;
            crps_sum += raw_crps.max(0.0);

            prefix_skill_sq += dist_sq_3d(ens_phi, embed_opt_centroid(gt_final));

            for h in 0..cfg.horizon {
                oracle_eval.add_image(&clean_dets[best_map_branch][h], &gt_truths[h]);
            }
            total_realizations += 1;
        }
        skill_sq_sum += prefix_skill_sq / (case.realization_boxes.len().max(1) as f64);
        prefix_count += 1;
    }

    let r_denom = total_realizations.max(1) as f64;
    let p_denom = prefix_count.max(1) as f64;
    let rms_spread = (spread_sq_sum / p_denom).max(0.0).sqrt();
    let rms_skill = (skill_sq_sum / p_denom).max(0.0).sqrt();
    // Detection boxes use `f32` pixel coordinates, so an exact forecast on a deterministic scene
    // can retain ~1e-7 normalized round-trip error; treat `rms_skill <= 1e-6` as zero RMSE.
    let spread_skill_ratio = (rms_skill > 1e-6).then(|| clean_f64(rms_spread / rms_skill));
    let oracle_k_map50 = oracle_eval.compute().map50 as f64;

    Ok(ScenarioMultimodalMetrics {
        scenario: scenario.name().to_string(),
        min_ade_k: clean_f64(min_ade_sum / r_denom),
        min_fde_k: clean_f64(min_fde_sum / r_denom),
        oracle_k_map50: clean_f64(oracle_k_map50),
        mode_coverage: clean_f64(coverage_sum / p_denom),
        mode_prob_brier: clean_f64(brier_sum / p_denom),
        crps_centroid: clean_f64(crps_sum / r_denom),
        spread_skill_ratio,
    })
}

fn write_opt_f64(h: &mut Digest128, v: Option<f64>) {
    match v {
        Some(x) => {
            h.write_u32(1);
            h.write_f64(x);
        }
        None => {
            h.write_u32(0);
        }
    }
}

fn compute_multimodal_fingerprint(cfg: &OmniMultimodalBenchConfig, report: &OmniMultimodalReport) -> String {
    let mut h = Digest128::new(0x0A1B_E4C4_5017_0909);
    h.write_u32(OMNI_MULTIMODAL_BENCH_VERSION);
    h.write_str(&report.entry_name);
    h.write_u32s(&cfg.resolution);
    h.write_u64s(&[
        cfg.context_len as u64,
        cfg.horizon as u64,
        cfg.num_prefixes as u64,
        cfg.realizations_per_prefix as u64,
        cfg.num_futures as u64,
        cfg.seed,
    ]);
    h.write_f64(cfg.mode_match_radius);
    h.write_u64(cfg.scenarios.len() as u64);
    for s in &cfg.scenarios {
        h.write_str(s.name());
        h.write_f64s(&s.true_mode_probs());
    }
    h.write_f64s(&[
        report.min_ade_k,
        report.min_fde_k,
        report.oracle_k_map50,
        report.mode_coverage,
        report.mode_prob_brier,
        report.crps_centroid,
    ]);
    write_opt_f64(&mut h, report.spread_skill_ratio);
    for sc in &report.scenarios {
        h.write_str(&sc.scenario);
        h.write_f64s(&[
            sc.min_ade_k,
            sc.min_fde_k,
            sc.oracle_k_map50,
            sc.mode_coverage,
            sc.mode_prob_brier,
            sc.crps_centroid,
        ]);
        write_opt_f64(&mut h, sc.spread_skill_ratio);
    }
    h.finish_hex()
}

/// Evaluate `entry` across all configured [`AmbiguousScenario`]s and return a deterministic,
/// finite-validated, 128-bit fingerprinted [`OmniMultimodalReport`].
pub fn evaluate_omni_multimodal<E: MultimodalOmniEntry + ?Sized>(
    cfg: &OmniMultimodalBenchConfig,
    entry: &mut E,
) -> Result<OmniMultimodalReport> {
    cfg.validate()?;
    let mut scenarios = Vec::with_capacity(cfg.scenarios.len());
    for (idx, &sc) in cfg.scenarios.iter().enumerate() {
        scenarios.push(evaluate_single_scenario(sc, idx, cfg, entry)?);
    }
    let inv_n = 1.0 / (scenarios.len().max(1) as f64);
    let macro_avg =
        |f: fn(&ScenarioMultimodalMetrics) -> f64| clean_f64(scenarios.iter().map(f).sum::<f64>() * inv_n);
    let defined_ss: Vec<f64> = scenarios.iter().filter_map(|s| s.spread_skill_ratio).collect();
    let spread_skill_ratio = (!defined_ss.is_empty())
        .then(|| clean_f64(defined_ss.iter().sum::<f64>() / (defined_ss.len() as f64)));

    let mut report = OmniMultimodalReport {
        engine_version: OMNI_MULTIMODAL_BENCH_VERSION,
        entry_name: entry.name().to_string(),
        num_futures: cfg.num_futures,
        min_ade_k: macro_avg(|s| s.min_ade_k),
        min_fde_k: macro_avg(|s| s.min_fde_k),
        oracle_k_map50: macro_avg(|s| s.oracle_k_map50),
        mode_coverage: macro_avg(|s| s.mode_coverage),
        mode_prob_brier: macro_avg(|s| s.mode_prob_brier),
        crps_centroid: macro_avg(|s| s.crps_centroid),
        spread_skill_ratio,
        scenarios,
        fingerprint: String::new(),
    };
    let all_finite = [
        report.min_ade_k,
        report.min_fde_k,
        report.oracle_k_map50,
        report.mode_coverage,
        report.mode_prob_brier,
        report.crps_centroid,
    ]
    .into_iter()
    .all(f64::is_finite)
        && report.spread_skill_ratio.is_none_or(f64::is_finite)
        && report.scenarios.iter().all(|s| {
            [s.min_ade_k, s.min_fde_k, s.oracle_k_map50, s.mode_coverage, s.mode_prob_brier, s.crps_centroid]
                .into_iter()
                .all(f64::is_finite)
                && s.spread_skill_ratio.is_none_or(f64::is_finite)
        });
    if !all_finite {
        return Err(OmniBenchError::Entry(
            "multimodal omni benchmark report contains a non-finite floating-point value".into(),
        ));
    }
    report.fingerprint = compute_multimodal_fingerprint(cfg, &report);
    Ok(report)
}
