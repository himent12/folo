//! Synthetic benchmark detections, external prediction scoring, and seeded demo benchmarks.

use std::collections::HashMap;

use folo_bench::Condition;

use crate::api::mock::{DatasetFixture, MOCK_NOW};
use crate::api::time;
use crate::api::*;
use crate::synth::{Rng, hash};

use super::entries::pass_at;
use super::{
    BenchFixture, BenchImgSource, EntryFixture, EntrySkill, MockBenchData, apply_result, bad, distance_boxes,
    empty_generation, fingerprint_of, make_bench_fixture, new_entry, plan_passes, propose_plan,
    resolve_source, sample_source,
};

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
    // The demo's partial submissions cover the same prefix of the image
    // list used for detection totals. Count only those ground-truth boxes.
    let mut graded = vec![0_u64; bench.classes.len()];
    for truth in images.iter().take(entry.images as usize).flat_map(|image| &image.boxes) {
        if let Some(count) = graded.get_mut(truth.class as usize) {
            *count += 1;
        }
    }
    let per_class = bench
        .classes
        .iter()
        .enumerate()
        .filter_map(|(i, cname)| {
            let truths = graded[i];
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
    let readiness = if axis >= 0.5 {
        BenchReadiness::Ready
    } else if axis >= 0.25 {
        BenchReadiness::Partial
    } else {
        BenchReadiness::NotReady
    };
    let self_labeling = BenchSelfLabeling {
        target_precision: 0.9,
        threshold,
        precision: sl_prec,
        recall: axis,
        mean_iou: Some(mean_iou),
        labels_per_image: labels as f32 / n_imgs,
        labels,
        readiness,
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

fn done_entry(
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

fn h(hours: f64) -> i64 {
    MOCK_NOW - (hours * 3600.0) as i64
}
fn mc(id: &str, arch: &str) -> BenchContestant {
    BenchContestant::Model {
        model_id: id.into(),
        arch: arch.into(),
        params: if arch == "folo-s" { 9_420_000 } else { 2_630_000 },
        imgsz: 640,
    }
}
fn spd(ms: f32) -> Option<BenchSpeed> {
    (ms > 0.0).then(|| BenchSpeed { device: "gpu:0".into(), ms_per_image: ms })
}

fn seed_bench(
    (id, name, desc): (&str, &str, &str),
    (ds, max, hrs): (&str, usize, f64),
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
) -> BenchFixture {
    let src = BenchSource::Dataset { dataset_id: ds.into(), split: Some(Split::Val) };
    let (_, sname, cls, pool) = resolve_source(&src, dss, jobs, Split::Val).unwrap();
    make_bench_fixture(
        (id.into(), name.into(), desc.into(), time::format(h(hrs))),
        (src, sname, cls, sample_source(&pool, 0, max)),
        (folo_bench::default_plan(), 0, None),
    )
}

fn gen_from(
    g: u32,
    ef: &EntryFixture,
    labels: Option<BenchLabels>,
    run: Option<&str>,
    mid: &str,
) -> BenchGeneration {
    BenchGeneration {
        generation: g,
        labels,
        run_id: run.map(Into::into),
        model_id: Some(mid.into()),
        model_name: Some(ef.entry.name.clone()),
        entry_id: Some(ef.entry.id.clone()),
        score: ef.entry.score.as_ref().map(|s| s.total),
        map50_95: ef.entry.map50_95,
        ci95: ef.entry.ci95,
    }
}

fn mk_labels(threshold: f32, images: u64, labeled_images: u64, boxes: u64, ds: &str) -> BenchLabels {
    BenchLabels { threshold, images, labeled_images, boxes, excluded: 0, dataset_id: ds.into() }
}

type LoopHead<'a> = (&'a str, &'a str, &'a str, BenchLoopStatus, Option<BenchLoopPhase>, f64, Option<f64>);
type LoopCfg<'a> = (&'a str, &'a str, u32, (&'a str, u32, u32));

fn mk_loop(
    (id, bench_id, name, status, phase, created_h, finished_h): LoopHead<'_>,
    (teacher, pool_ds, gens, (arch, epochs, imgsz)): LoopCfg<'_>,
    generations: Vec<BenchGeneration>,
    verdict: Option<BenchLoopVerdict>,
    err: Option<(&str, &str)>,
) -> BenchLoop {
    BenchLoop {
        id: id.into(),
        bench_id: bench_id.into(),
        name: name.into(),
        status,
        phase,
        created: time::format(h(created_h)),
        finished: finished_h.map(|fh| time::format(h(fh))),
        config: StartBenchLoop {
            name: Some(name.into()),
            teacher: teacher.into(),
            pool: BenchSource::Dataset { dataset_id: pool_ds.into(), split: Some(Split::Train) },
            generations: Some(gens),
            min_confidence: None,
            student: BenchStudent {
                arch: Some(arch.into()),
                epochs: Some(epochs),
                imgsz: Some(imgsz),
                batch: Some(16),
                device: Some("auto".into()),
                weights: None,
                seed: 0,
            },
        },
        generations,
        verdict,
        error: err.map(|(e, _)| e.into()),
        hint: err.map(|(_, hi)| hi.into()),
    }
}

pub(super) fn seed_data(datasets: &[DatasetFixture], models: &[Model]) -> MockBenchData {
    use {LabelAgentId as Id, LabelEffort as Eff};
    let claude_m = &[("sonnet", "Sonnet", false), ("haiku", "Haiku", false), ("opus", "Opus", false)][..];
    let codex_m = &[("o3", "o3", true), ("codex-mini", "codex-mini", true)][..];
    let agy_m = &[
        ("gemini-4-neon", "Gemini 4 Neon", false),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", false),
        ("gemini-4-carbon", "Gemini 4 Carbon", false),
        ("gemini-4-argon", "Gemini 4 Argon", false),
        ("gemini-3.8-flash", "Gemini 3.8 Flash", false),
    ][..];
    let agents = [
        (Id::Claude, "Claude Code", "2.1.30", claude_m, Some("sonnet"), Eff::Medium, false),
        (Id::Codex, "Codex", "0.42.0", codex_m, Some("o3"), Eff::Medium, true),
        (Id::Antigravity, "Antigravity", "1.5.13", agy_m, None, Eff::Low, false),
    ]
    .into_iter()
    .map(|(id, name, ver, list, def, default_effort, fast)| LabelAgent {
        id,
        name: name.into(),
        available: true,
        version: Some(ver.into()),
        models: list.iter().map(|&(i, l, f)| LabelModel { id: i.into(), label: l.into(), fast: f }).collect(),
        default_model: def.map(Into::into),
        default_effort,
        fast,
        hint: None,
    })
    .collect();

    let mut jobs = vec![LabelJob {
        id: "lb_4f10".into(),
        name: "line-rejects".into(),
        classes: ["circle", "square", "triangle"].into_iter().map(Into::into).collect(),
        instructions: "Shapes on the reject chute under uneven LEDs.".into(),
        created: time::format(h(48.0)),
        status: LabelJobStatus::Idle,
        counts: LabelCounts { images: 140, pending: 20, labeled: 120, failed: 0, boxes: 492 },
        run: None,
        usage: LabelUsage {
            calls: 30,
            input_tokens: 48_000,
            cached_input_tokens: 0,
            output_tokens: 7_200,
            cost_usd: Some(0.084),
        },
        dataset_id: None,
        last_export: None,
    }];
    let (label_images, label_logs) = super::label::seed_default_label_data(&mut jobs);
    let label_img_seq = label_images.iter().map(|(k, v)| (k.clone(), v.len() as u64)).collect();
    let mspec = |mid: &str, arch: &str| match models.iter().find(|m| m.id == mid) {
        Some(m) => BenchContestant::Model {
            model_id: m.id.clone(),
            arch: m.arch.as_str().into(),
            params: m.params,
            imgsz: m.imgsz,
        },
        None => mc(mid, arch),
    };
    let b1 = seed_shapes_hard(datasets, &jobs, &mspec);
    let b2 = seed_shapes(datasets, &jobs, &mspec);
    let d3 = "Sorting tray camera under warm low-wattage LEDs: shadows at the rim and occasional motion blur when the tray indexes.";
    let b3 = seed_bench(("bn_7a04", "Night-shift tray", d3), ("ds_c07a", 60, 1.5), datasets, &jobs);
    MockBenchData {
        seq: 100,
        benches: vec![b3, b1, b2],
        agents,
        jobs,
        label_images,
        label_img_seq,
        label_logs,
    }
}

fn seed_shapes_hard(
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
    m: &dyn Fn(&str, &str) -> BenchContestant,
) -> BenchFixture {
    let desc = "Overhead inspection camera over mixed shapes: clutter, overlapping parts, motion smear on fast belts and dim corners at night shift.";
    let mut fx = seed_bench(("bn_3c90", "Shapes-hard val", desc), ("ds_3b91", 500, 26.0), dss, jobs);
    fx.bench.active = true;
    fx.bench.plan = propose_plan(
        &fx.bench,
        &DesignBench {
            agent: LabelAgentId::Claude,
            model: Some("sonnet".into()),
            effort: Some(LabelEffort::Medium),
            note: "night shift".into(),
        },
    );
    fx.bench.fingerprint = fingerprint_of(fx.bench.seed, &fx.bench.classes, fx.images.len(), &fx.bench.plan);

    let (ext, fs, fn_) = (BenchContestant::External, "folo-s", "folo-n");
    let [e1_lead, e1_onnx, e1_crowd, e1_part] = [
        ("be_3c01", "shapes-hard-s-best", m("m_44c0", fs), (22., 54), [0.624, 0.86, 0.038, 0.81, 0.58], 4.1),
        ("be_3c02", "shapes-hard-s.onnx", ext, (20., 40), [0.622, 0.87, 0.040, 0.81, 0.57], 0.0),
        (
            "be_3c03",
            "shapes-crowded-s-best",
            m("m_7c11", fs),
            (18., 52),
            [0.553, 0.94, 0.052, 0.78, 0.46],
            4.2,
        ),
        ("be_3c04", "shapes-n-best", m("m_31aa", fn_), (15., 28), [0.432, 0.98, 0.061, 0.76, 0.31], 2.3),
    ]
    .map(|(id, n, c, (hrs, dur), sk, ms)| {
        done_entry(&fx, id, n, c, (h(hrs), dur), sk, |e| {
            e.speed = spd(ms);
            if id == "be_3c04" {
                e.missing_classes = vec!["star".into(), "hexagon".into()];
            }
        })
    });
    let agent = |agent, model: &str| BenchContestant::Agent {
        agent,
        model: Some(model.into()),
        effort: LabelEffort::Medium,
    };
    let e1_agent = done_entry(
        &fx,
        "be_3c05",
        "Claude Code (sonnet)",
        agent(LabelAgentId::Claude, "sonnet"),
        (h(12.), 95),
        [0.492, 1., 0., 0.75, 0.34],
        |e| {
            (e.images, e.conditions, e.scored) = (48, false, false);
            e.usage = Some(LabelUsage {
                calls: 12,
                input_tokens: 19_400,
                cached_input_tokens: 0,
                output_tokens: 3_120,
                cost_usd: Some(0.031),
            });
        },
    );

    let mut failed = new_entry(
        "be_3c06".into(),
        &fx.bench,
        "Codex (o3)".into(),
        agent(LabelAgentId::Codex, "o3"),
        time::format(h(6.)),
    );
    (failed.status, failed.finished, failed.images, failed.conditions, failed.scored) =
        (BenchEntryStatus::Failed, Some(time::format(h(5.98))), 48, false, false);
    failed.progress.total = 48;
    failed.error = Some("codex exited with status 1: not signed in.".into());
    failed.hint = Some("Run `codex login` on the server's machine, then add the entry again.".into());
    let e1_failed = EntryFixture::new(failed, EntrySkill::new(0.4, 1.0, 0.0, 0.7, 0.0));

    let run_total = fx.images.len() as u64 * (1 + plan_passes(&fx.bench.plan) as u64);
    let run_done = (run_total as f64 * 0.56) as u64;
    let (r_cond, r_sev) = pass_at(&fx.bench.plan, fx.images.len() as u64, true, run_done);
    let mut running = new_entry(
        "be_3c07".into(),
        &fx.bench,
        "shapes-hard-s-f16".into(),
        mc("m_44c0", fs),
        time::format(h(0.02)),
    );
    running.progress = BenchProgress { done: run_done, total: run_total, condition: r_cond, severity: r_sev };
    running.speed = spd(2.9);
    let e1_running = EntryFixture {
        live: Some((run_done, 0.0)),
        ..EntryFixture::new(running, EntrySkill::new(0.623, 0.86, 0.039, 0.81, 0.58))
    };

    let g1 = BenchGeneration {
        labels: Some(mk_labels(0.56, 3200, 2940, 14_820, "ds_3b91")),
        run_id: Some("run_a19f".into()),
        ..empty_generation(1)
    };
    fx.loops = vec![mk_loop(
        (
            "bl_3c10",
            &fx.bench.id,
            "shapes-hard-s-best loop",
            BenchLoopStatus::Running,
            Some(BenchLoopPhase::Training),
            0.6,
            None,
        ),
        ("m_44c0", "ds_3b91", 2, ("folo-m", 40, 640)),
        vec![gen_from(0, &e1_lead, None, Some("run_52e8"), "m_44c0"), g1],
        None,
        None,
    )];
    fx.entries = vec![e1_lead, e1_onnx, e1_crowd, e1_part, e1_agent, e1_failed, e1_running];
    fx
}

fn seed_shapes(
    dss: &[DatasetFixture],
    jobs: &[LabelJob],
    m: &dyn Fn(&str, &str) -> BenchContestant,
) -> BenchFixture {
    let desc = "Coloured shapes on textured backgrounds: held-out validation split grading clean accuracy, robustness and multi-generation self-labeling.";
    let mut fx = seed_bench(("bn_5e12", "Shapes val", desc), ("ds_8f2c", 200, 160.0), dss, jobs);
    let (fs, fn_) = ("folo-s", "folo-n");
    let row = |id, n: &str, c, t: (f64, i64), sk, ms| {
        done_entry(&fx, id, n, c, (h(t.0), t.1), sk, |e| e.speed = spd(ms))
    };
    let n0 =
        row("be_5a10", "shapes-n-best", m("m_31aa", fn_), (140., 24), [0.781, 0.88, 0.035, 0.83, 0.69], 2.3);
    let lg = |k| format!("shapes-n-best loop gen {k}-best");
    let n1 = row("be_5a11", &lg(1), mc("m_5a11", fs), (138., 32), [0.808, 0.86, 0.033, 0.84, 0.72], 4.1);
    let n2 = row("be_5a12", &lg(2), mc("m_5a12", fs), (136., 32), [0.829, 0.85, 0.031, 0.85, 0.75], 4.1);
    let n3 = row("be_5a13", &lg(3), mc("m_5a13", fs), (134., 32), [0.846, 0.84, 0.030, 0.86, 0.77], 4.1);
    let s0 =
        row("be_5a20", "shapes-n-f16", m("m_31ab", fn_), (100., 19), [0.780, 0.88, 0.036, 0.83, 0.68], 1.7);
    let s1 = row(
        "be_5a21",
        "shapes-n-f16 loop gen 1-best",
        mc("m_5a21", fn_),
        (98., 24),
        [0.786, 0.88, 0.035, 0.83, 0.69],
        2.3,
    );
    let weak = row(
        "be_5a30",
        "shapes-mini-n-last",
        m("m_90d2", fn_),
        (60., 18),
        [0.242, 1.18, 0.14, 0.70, 0.0],
        1.4,
    );

    let lbl = |th, l, b| Some(mk_labels(th, 800, l, b, "ds_8f2c"));
    let bid = &fx.bench.id;
    let weak_err = (
        "shapes-mini-n-last never reaches 90% precision on at least 10 labels on this benchmark, so its entry found no threshold.",
        "Start a loop with a stronger teacher, or set a minimum confidence explicitly.",
    );
    fx.loops = vec![
        mk_loop(
            ("bl_5l01", bid, "shapes-n-best loop", BenchLoopStatus::Done, None, 139.5, Some(133.8)),
            ("m_31aa", "ds_8f2c", 3, (fs, 30, 640)),
            vec![
                gen_from(0, &n0, None, Some("run_7d1e"), "m_31aa"),
                gen_from(1, &n1, lbl(0.53, 756, 2_890), None, "m_5a11"),
                gen_from(2, &n2, lbl(0.51, 772, 3_010), None, "m_5a12"),
                gen_from(3, &n3, lbl(0.50, 781, 3_094), None, "m_5a13"),
            ],
            Some(BenchLoopVerdict::Improved),
            None,
        ),
        mk_loop(
            ("bl_5l02", bid, "shapes-n-f16 loop", BenchLoopStatus::Done, None, 99.5, Some(97.8)),
            ("m_31ab", "ds_8f2c", 1, (fn_, 30, 640)),
            vec![
                gen_from(0, &s0, None, Some("run_7d1e"), "m_31ab"),
                gen_from(1, &s1, lbl(0.53, 752, 2_860), None, "m_5a21"),
            ],
            Some(BenchLoopVerdict::Held),
            None,
        ),
        mk_loop(
            ("bl_5l03", bid, "shapes-mini-n-last loop", BenchLoopStatus::Failed, None, 58.0, Some(57.95)),
            ("m_90d2", "ds_8f2c", 1, (fn_, 30, 320)),
            vec![gen_from(0, &weak, None, Some("run_1a2b"), "m_90d2"), empty_generation(1)],
            None,
            Some(weak_err),
        ),
    ];
    fx.entries = vec![n3, n2, n1, n0, s1, s0, weak];
    fx
}
