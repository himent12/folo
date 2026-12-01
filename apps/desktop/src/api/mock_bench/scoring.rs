//! Results and scores: synthetic detections, scoring external predictions, and seed entry builders.

use std::collections::HashMap;

use folo_bench::Condition;

use crate::api::time;
use crate::api::*;
use crate::synth::{Rng, hash};

use super::benches::plan_passes;
use super::images::distance_boxes;
use super::{BenchFixture, BenchImgSource, EntryFixture, EntrySkill, apply_result, bad, new_entry};

pub(super) fn missing_classes(bench_classes: &[String], model_classes: &[String]) -> Vec<String> {
    bench_classes
        .iter()
        .filter(|bc| !model_classes.iter().any(|mc| mc.eq_ignore_ascii_case(bc)))
        .cloned()
        .collect()
}

pub(super) fn synth_detections(
    im: &BenchImgSource,
    entry: &BenchEntry,
    skill: EntrySkill,
    floor: f32,
) -> Vec<BenchDetection> {
    let mut rng = Rng::new(hash(&entry.id) ^ im.seed);
    let mut out = Vec::new();
    let (hit_prob, jitter) =
        ((skill.map * 1.18).clamp(0.15, 0.96), (1.0 - skill.iou).clamp(0.02, 0.35) * 0.45);
    for b in &im.boxes {
        if rng.f32() <= hit_prob {
            let (bw, bh) = ((b.x2 - b.x1).max(2.0), (b.y2 - b.y1).max(2.0));
            let (dx1, dy1) = (rng.range(-jitter, jitter) * bw, rng.range(-jitter, jitter) * bh);
            let (dx2, dy2) = (rng.range(-jitter, jitter) * bw, rng.range(-jitter, jitter) * bh);
            out.push(BenchDetection {
                class: b.class,
                score: if entry.scored { rng.range(0.45, 0.97).clamp(floor, 0.99) } else { 1.0 },
                x1: (b.x1 + dx1).max(0.0),
                y1: (b.y1 + dy1).max(0.0),
                x2: (b.x2 + dx2).min(im.width as f32),
                y2: (b.y2 + dy2).min(im.height as f32),
            });
        }
    }
    if rng.f32() < (1.0 - skill.map) * 0.42 {
        let (cx, cy, r) = (
            rng.range(0.15, 0.85) * im.width as f32,
            rng.range(0.15, 0.85) * im.height as f32,
            rng.range(18.0, 52.0),
        );
        let score = if entry.scored { rng.range(floor.max(0.28), 0.72) } else { 1.0 };
        out.push(BenchDetection {
            class: rng.below(im.classes.max(1)),
            score,
            x1: (cx - r).max(0.0),
            y1: (cy - r).max(0.0),
            x2: (cx + r).min(im.width as f32),
            y2: (cy + r).min(im.height as f32),
        });
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

pub(super) fn check_external_boxes(predictions: &[BenchPrediction]) -> ApiResult<()> {
    for (i, p) in predictions.iter().enumerate() {
        for (n, d) in p.boxes.iter().enumerate() {
            let what = format!("Record {} (image {}), box {}", i + 1, p.image, n + 1);
            if ![d.x1, d.y1, d.x2, d.y2].iter().all(|v| v.is_finite()) {
                return Err(bad(format!("{what}: a coordinate is not a finite number")));
            }
            if d.x2 < d.x1 || d.y2 < d.y1 {
                return Err(bad(format!(
                    "{what}: x2 {} or y2 {} is less than x1 {} or y1 {}",
                    d.x2, d.y2, d.x1, d.y1
                )));
            }
        }
    }
    Ok(())
}

fn build_samples(
    images: &[BenchImgSource],
    by_img: &HashMap<&str, &[BenchDetection]>,
    dist_sev: Option<u8>,
) -> Vec<folo_bench::Sample> {
    images
        .iter()
        .map(|im| folo_bench::Sample {
            truths: match dist_sev {
                Some(sev) => distance_boxes(&im.boxes, im.width, im.height, sev),
                None => im.boxes.clone(),
            },
            detections: by_img.get(im.id.as_str()).map(|s| s.to_vec()).unwrap_or_default(),
        })
        .collect()
}

pub(super) fn score_external_entry(
    b: &BenchFixture,
    (eid, name, created, finished): (String, String, String, String),
    scored: bool,
    predictions: &[BenchPrediction],
) -> ApiResult<(BenchEntry, BenchResult)> {
    let nc = b.bench.classes.len();
    let clean: HashMap<&str, &[BenchDetection]> = predictions
        .iter()
        .filter(|p| p.condition.is_none())
        .map(|p| (p.image.as_str(), p.boxes.as_slice()))
        .collect();
    if clean.len() < b.images.len() {
        return Err(bad(format!(
            "Missing unchanged-image predictions: got {} of {} images.",
            clean.len(),
            b.images.len()
        )));
    }
    let eval = folo_bench::score::evaluate(&build_samples(&b.images, &clean, None), nc, scored, b.bench.seed);
    let mut variant_runs = Vec::new();
    for pc in &b.bench.plan.conditions {
        let Some(cond) = Condition::parse(&pc.condition) else { continue };
        for &sev in &pc.severities {
            let recs: Vec<&BenchPrediction> = predictions
                .iter()
                .filter(|p| p.condition.as_deref() == Some(pc.condition.as_str()) && p.severity == Some(sev))
                .collect();
            if recs.len() == b.images.len() {
                let by_img: HashMap<&str, &[BenchDetection]> =
                    recs.into_iter().map(|r| (r.image.as_str(), r.boxes.as_slice())).collect();
                let vsamples =
                    build_samples(&b.images, &by_img, (cond == Condition::Distance).then_some(sev));
                variant_runs.push((cond, sev, folo_bench::score::map(&vsamples, nc, scored)));
            }
        }
    }
    let rob = folo_bench::score::robustness(eval.accuracy.map50_95, &b.bench.plan, &variant_runs);
    let conds_run = rob.as_ref().map_or(0, |r| r.conditions.len() as u32);
    let sc =
        folo_bench::score::score(&eval, rob.as_ref(), conds_run as usize == b.bench.plan.conditions.len());
    let mut entry = new_entry(eid, &b.bench, name, BenchContestant::External, created);
    (entry.status, entry.finished, entry.conditions, entry.scored) =
        (BenchEntryStatus::Done, Some(finished), conds_run > 0, scored);
    (entry.progress.done, entry.progress.total) = (predictions.len() as u64, predictions.len() as u64);
    (entry.score, entry.map50_95, entry.ci95, entry.conditions_run) =
        (Some(sc), Some(eval.accuracy.map50_95), Some(eval.accuracy.ci95), conds_run);
    let res = BenchResult {
        entry: entry.clone(),
        accuracy: eval.accuracy,
        robustness: rob,
        calibration: eval.calibration,
        localization: eval.localization,
        self_labeling: eval.self_labeling,
    };
    Ok((entry, res))
}

fn readiness_for(axis: f32) -> BenchReadiness {
    if axis >= 0.5 {
        BenchReadiness::Ready
    } else if axis >= 0.25 {
        BenchReadiness::Partial
    } else {
        BenchReadiness::NotReady
    }
}

pub(super) fn synthesize_result(
    bench: &Bench,
    images: &[BenchImgSource],
    entry: &BenchEntry,
    skill: EntrySkill,
) -> BenchResult {
    let mut rng = Rng::new(hash(&entry.id) ^ bench.seed);
    let n_imgs = entry.images.max(1) as f32;
    let (half_w, map) = ((0.38 / n_imgs.sqrt()).clamp(0.008, 0.12), skill.map.clamp(0.05, 0.96));
    let (map50, precision, recall) = (
        (map * 1.24 + 0.04 * (1.0 - map)).min(0.985),
        (0.52 + 0.44 * map).min(0.98),
        (0.44 + 0.50 * map).min(0.96),
    );
    let missing_lc: Vec<String> = entry.missing_classes.iter().map(|c| c.to_lowercase()).collect();
    let per_class = bench
        .classes
        .iter()
        .enumerate()
        .filter_map(|(i, cname)| {
            let truths = bench.class_boxes.get(i).copied().unwrap_or(0);
            if truths == 0 {
                return None;
            }
            let unk = missing_lc.contains(&cname.to_lowercase());
            let jitter = 1.0 + 0.08 * rng.normal() - 0.02 * i as f32;
            let cm = if unk { 0.0 } else { (map * jitter).clamp(0.04, 0.98) };
            Some(BenchClassAccuracy {
                class: i as u32,
                truths,
                map50: if unk { 0.0 } else { (cm * 1.22 + 0.04).min(0.99) },
                map50_95: cm,
            })
        })
        .collect();
    let accuracy = BenchAccuracy {
        map50_95: map,
        ci95: [(map - half_w).max(0.0), (map + half_w * 1.04).min(1.0)],
        map50,
        map75: (map * 1.05).min(map50),
        precision,
        recall,
        f1: 2.0 * precision * recall / (precision + recall).max(1e-6),
        best_conf: if entry.scored { ((0.42 - 0.18 * map) * 100.0).round() / 100.0 } else { 1.0 },
        map_small: Some((map * 0.68).clamp(0.02, 0.92)),
        map_medium: Some((map * 1.02).clamp(0.05, 0.96)),
        map_large: Some((map * 1.14).clamp(0.08, 0.98)),
        per_class,
    };

    let robustness = (entry.conditions && !bench.plan.conditions.is_empty()).then(|| {
        let (mut w_sum, mut r_sum) = (0.0f64, 0.0f64);
        let conds = bench
            .plan
            .conditions
            .iter()
            .map(|pc| {
                let base_drop = match pc.condition.as_str() {
                    "occlusion" => 0.115,
                    "low_light" => 0.095,
                    "distance" => 0.105,
                    "motion_blur" => 0.085,
                    "haze" => 0.080,
                    "low_resolution" => 0.075,
                    "defocus" => 0.070,
                    "sensor_noise" => 0.065,
                    "color_cast" => 0.045,
                    "jpeg" => 0.050,
                    "low_contrast" => 0.055,
                    _ => 0.035,
                } * skill.fragility;
                let points: Vec<BenchSeverityPoint> = pc
                    .severities
                    .iter()
                    .map(|&s| {
                        let ret =
                            (1.0 - (base_drop * (s as f32).powf(1.22)).clamp(0.0, 0.88)).clamp(0.08, 1.0);
                        let m = map * ret;
                        BenchSeverityPoint {
                            severity: s,
                            map50_95: m,
                            map50: (m * 1.24).min(0.98),
                            retention: ret,
                        }
                    })
                    .collect();
                let mean_ret =
                    points.iter().map(|p| p.retention as f64).sum::<f64>() / points.len().max(1) as f64;
                w_sum += pc.weight as f64;
                r_sum += pc.weight as f64 * mean_ret;
                BenchConditionResult {
                    condition: pc.condition.clone(),
                    weight: pc.weight,
                    retention: mean_ret as f32,
                    points,
                }
            })
            .collect();
        BenchRobustness {
            retention: if w_sum > 0.0 { (r_sum / w_sum) as f32 } else { 0.0 },
            conditions: conds,
        }
    });

    let total_truths =
        images.iter().take(entry.images as usize).map(|i| i.boxes.len() as u64).sum::<u64>().max(40);
    let calibration = entry.scored.then(|| {
        let dets_total = (total_truths as f64 * 1.15) as u64;
        let (mut ece, mut counted) = (0.0f64, 0u64);
        let bins = [0.0, 0.06, 0.08, 0.09, 0.11, 0.12, 0.14, 0.15, 0.14, 0.11]
            .into_iter()
            .enumerate()
            .map(|(b, sh)| {
                let (lo, hi) = (b as f32 * 0.1, (b + 1) as f32 * 0.1);
                let count = if b == 0 { 0 } else { ((dets_total as f64 * sh).round() as u64).max(2) };
                counted += count;
                if count == 0 {
                    BenchCalibrationBin { lo, hi, count: 0, confidence: None, precision: None }
                } else {
                    let mid = (lo + hi) * 0.5;
                    let prec = (mid - skill.ece * (1.2 - 0.5 * mid)).clamp(0.04, 0.99);
                    ece += count as f64 * (mid - prec).abs() as f64;
                    BenchCalibrationBin { lo, hi, count, confidence: Some(mid), precision: Some(prec) }
                }
            })
            .collect();
        BenchCalibration { ece: (ece / counted.max(1) as f64) as f32, detections: counted, bins }
    });

    let (matches, mean_iou) =
        (((total_truths as f32 * recall).round() as u64).max(12), skill.iou.clamp(0.55, 0.94));
    let peak = ((mean_iou - 0.5) / 0.05).clamp(0.5, 9.0);
    let weights: Vec<f32> = (0..10).map(|k| (-0.45 * (k as f32 - peak).powi(2)).exp()).collect();
    let w_tot = weights.iter().sum::<f32>().max(1e-6);
    let localization = BenchLocalization {
        mean_iou: Some(mean_iou),
        matches,
        histogram: weights.iter().map(|w| (matches as f32 * w / w_tot).round() as u64).collect(),
    };

    let (threshold, sl_prec, axis, labels, curve) = if entry.scored {
        let reaches = skill.self_recall >= 0.05;
        let t_star = reaches.then(|| ((0.76 - 0.34 * skill.self_recall) * 100.0).round() / 100.0);
        let t = t_star.unwrap_or(0.65);
        let curve: Vec<BenchLabelPoint> = (0..=100)
            .map(|k| {
                let c = k as f32 / 100.0;
                let p = if !reaches {
                    (0.28 + 0.58 * c).min(0.88)
                } else if c >= t {
                    (0.90 + 0.09 * ((c - t) / (1.0 - t).max(0.05))).min(0.995)
                } else {
                    (0.42 + 0.48 * (c / t.max(0.05)).powf(0.85)).min(0.899)
                };
                let r = (skill.self_recall * ((1.0 - c) / (1.0 - t).max(0.1)).powf(0.75)).clamp(0.0, 0.96);
                let labels = ((total_truths as f32 * r / p.max(0.2)).round() as u64).max(u64::from(c < 0.92));
                BenchLabelPoint {
                    confidence: c,
                    precision: (labels > 0).then_some(p),
                    recall: if labels > 0 { r } else { 0.0 },
                    labels,
                }
            })
            .collect();
        let pt = curve[t_star.map_or(0, |t| (t * 100.0).round() as usize).min(100)];
        (t_star, pt.precision.unwrap_or(0.0), if reaches { skill.self_recall } else { 0.0 }, pt.labels, curve)
    } else {
        let labels = ((total_truths as f32 * 0.72).round() as u64).max(14);
        let prec = (0.58 + 0.36 * skill.map).clamp(0.4, 0.93);
        let rec = (labels as f32 * prec / total_truths as f32).clamp(0.1, 0.85);
        let axis = if prec >= 0.9 && labels >= 10 { rec } else { 0.0 };
        (
            None,
            prec,
            axis,
            labels,
            vec![BenchLabelPoint { confidence: 0.0, precision: Some(prec), recall: rec, labels }],
        )
    };
    let self_labeling = BenchSelfLabeling {
        target_precision: 0.9,
        threshold,
        precision: sl_prec,
        recall: axis,
        mean_iou: Some(mean_iou),
        labels_per_image: labels as f32 / n_imgs,
        labels,
        readiness: readiness_for(axis),
        curve,
    };

    let complete = entry.images == bench.images
        && (bench.plan.conditions.is_empty()
            || robustness.as_ref().is_some_and(|r| r.conditions.len() == bench.plan.conditions.len()));
    let eval = folo_bench::Evaluation {
        accuracy: accuracy.clone(),
        calibration: calibration.clone(),
        localization: localization.clone(),
        self_labeling: self_labeling.clone(),
    };
    let sc = folo_bench::score::score(&eval, robustness.as_ref(), complete);
    let mut full_entry = entry.clone();
    (full_entry.score, full_entry.map50_95, full_entry.ci95, full_entry.conditions_run) = (
        Some(sc),
        Some(accuracy.map50_95),
        Some(accuracy.ci95),
        robustness.as_ref().map_or(0, |r| r.conditions.len() as u32),
    );
    BenchResult { entry: full_entry, accuracy, robustness, calibration, localization, self_labeling }
}

pub(super) fn done_entry(
    fx: &BenchFixture,
    id: &str,
    name: &str,
    contestant: BenchContestant,
    (created_s, dur_s): (i64, i64),
    skill: [f32; 5],
    edit: impl FnOnce(&mut BenchEntry),
) -> EntryFixture {
    let mut entry = new_entry(id.into(), &fx.bench, name.into(), contestant, time::format(created_s));
    (entry.status, entry.finished) = (BenchEntryStatus::Done, Some(time::format(created_s + dur_s)));
    edit(&mut entry);
    let total = entry.images * (1 + if entry.conditions { plan_passes(&fx.bench.plan) as u64 } else { 0 });
    (entry.progress.done, entry.progress.total) = (total, total);
    let sk = EntrySkill::from_arr(skill);
    let res = synthesize_result(&fx.bench, &fx.images, &entry, sk);
    apply_result(&mut entry, &res);
    EntryFixture { cached_result: Some(res), ..EntryFixture::new(entry, sk) }
}
