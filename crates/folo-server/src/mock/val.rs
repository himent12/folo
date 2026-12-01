//! Mock validation (`POST /api/val`, the MCP `val` tool): deterministic metrics derived from the model's metrics.

use axum::http::StatusCode;
use folo_api::{ClassMetrics, Split, ValMetrics, ValReport, ValRequest, ValTiming};

use super::runs::{arch_spec, r3, r4};
use super::{MockStore, quality_of, r2};
use crate::error::{Error, Result};
use crate::store::{
    ClassThreshold, ImageDiagnostics, OperatingPoint, Store, ThresholdCalibration, ValDiagConfig,
    ValDiagnostics, ValDiagnosticsSummary, ValExtended, check_val_diag_config,
};
use crate::util::{fnv1a, noise};

fn mean_r4(vals: impl ExactSizeIterator<Item = f32>) -> f32 {
    let n = vals.len();
    if n == 0 { 0.0 } else { r4(vals.sum::<f32>() / n as f32) }
}

pub(super) fn val_extended(
    store: &MockStore,
    req: ValRequest,
    diag: Option<ValDiagConfig>,
) -> Result<ValExtended> {
    if let Some(d) = &diag {
        check_val_diag_config(d)?;
    }
    let bad = |m: String| Err(Error::new(StatusCode::BAD_REQUEST, "invalid_body", m));
    if !(0.0..=1.0).contains(&req.conf) || !(0.0..=1.0).contains(&req.iou) {
        return bad("conf and iou must be in 0..=1".into());
    }
    if let Some(s) = req.imgsz
        && (s % 32 != 0 || !(32..=4096).contains(&s))
    {
        return bad(format!("imgsz must be a multiple of 32 in 32..=4096, got {s}"));
    }
    let (model, ds) = (store.get_model(&req.model_id)?, store.dataset(&req.dataset_id)?);
    let meta = ds.meta();
    let images = match req.split {
        Split::Train => meta.splits.train,
        Split::Val => meta.splits.val,
        Split::Test => meta.splits.test,
    };
    if images == 0 {
        let msg = format!("dataset '{}' has no {} images", meta.id, req.split.as_str());
        return Err(Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", msg));
    }
    let (imgsz, base, q) = (req.imgsz.unwrap_or(model.imgsz), model.metrics, quality_of(&model));
    let gain = (if req.split == Split::Train { 1.06 } else { 1.0 })
        * (1.0 - 0.15 * ((imgsz as f32 / model.imgsz as f32).ln().abs()).min(1.0));
    let conf_gain = 1.0 - 0.4 * req.conf.clamp(0.0, 1.0);
    let seed = fnv1a(model.id.as_bytes()) ^ fnv1a(meta.id.as_bytes());
    let per_class: Vec<ClassMetrics> = meta
        .classes
        .iter()
        .enumerate()
        .filter(|(_, name)| model.classes.contains(name))
        .map(|(c, name)| {
            let j = 1.0 + 0.08 * noise(&[seed, fnv1a(name.as_bytes())]);
            let map50 = (q * gain * j).clamp(0.0, 0.995);
            ClassMetrics {
                class: c as u32,
                map50: r4(map50),
                map50_95: r4(map50 * base.map_or(0.75, |m| m.map50_95 / m.map50.max(1e-3))),
                precision: r4((base.map_or(q, |m| m.precision) * gain * j).clamp(0.0, 1.0)),
                recall: r4((base.map_or(q, |m| m.recall) * gain * j * conf_gain).clamp(0.0, 1.0)),
            }
        })
        .collect();
    let val = ValMetrics {
        map50: mean_r4(per_class.iter().map(|c| c.map50)),
        map50_95: mean_r4(per_class.iter().map(|c| c.map50_95)),
        precision: mean_r4(per_class.iter().map(|c| c.precision)),
        recall: mean_r4(per_class.iter().map(|c| c.recall)),
        best_f1_conf: (!per_class.is_empty())
            .then(|| r3(base.and_then(|m| m.best_f1_conf).unwrap_or(0.3).max(req.conf).min(1.0))),
        per_class,
    };
    let per_image_ms = r2(arch_spec(model.arch).3 * (imgsz as f64 / 640.0).powi(2) + 1.1);
    let report = ValReport {
        model_id: model.id,
        dataset_id: meta.id.clone(),
        dataset_name: Some(meta.name.clone()),
        split: req.split,
        imgsz,
        images,
        val,
        timing: ValTiming { total_s: r2(per_image_ms * images as f64 / 1000.0), per_image_ms },
    };
    let diagnostics = diag.map(|cfg| mock_diagnostics(&report, seed, cfg));
    let thresholds = Some(mock_thresholds(&report, seed, req.conf));
    Ok(ValExtended { report, diagnostics, thresholds })
}

fn mock_thresholds(report: &ValReport, seed: u64, min_conf: f32) -> ThresholdCalibration {
    let f1 = |p: f32, r: f32| if p + r > 0.0 { r4(2.0 * p * r / (p + r)) } else { 0.0 };
    let floor = min_conf.clamp(0.0, 1.0);
    let global_conf = report.val.best_f1_conf.unwrap_or(0.0).clamp(floor, 1.0);
    let per_class: Vec<ClassThreshold> = report
        .val
        .per_class
        .iter()
        .map(|c| {
            let best_conf =
                r3((global_conf + 0.08 * noise(&[seed, u64::from(c.class) ^ 0x9e37])).clamp(floor, 1.0));
            let (p, r) = (c.precision.clamp(0.0, 1.0), c.recall.clamp(0.0, 1.0));
            let truths = ((report.images.max(1) * 2) / report.val.per_class.len().max(1) as u64).max(1);
            let preds = ((truths as f32) * (r / p.max(0.05))).round().max(0.0) as u64;
            ClassThreshold {
                class: c.class,
                best_conf,
                best_f1: f1(p, r),
                precision: p,
                recall: r,
                truths,
                preds,
            }
        })
        .collect();
    let macro_f1 = mean_r4(per_class.iter().map(|c| c.best_f1));
    let global = if per_class.is_empty() {
        OperatingPoint::default()
    } else {
        let (p, r) = (report.val.precision.clamp(0.0, 1.0), report.val.recall.clamp(0.0, 1.0));
        OperatingPoint { best_conf: global_conf, best_f1: f1(p, r), precision: p, recall: r }
    };
    ThresholdCalibration { global, per_class, macro_f1 }
}

fn mock_diagnostics(report: &ValReport, seed: u64, cfg: ValDiagConfig) -> ValDiagnostics {
    let (n, split) = (report.images.min(32) as usize, report.split.as_str());
    let diags: Vec<ImageDiagnostics> = (0..n)
        .map(|i| {
            let h = fnv1a(format!("{seed}:{split}:{i}").as_bytes());
            let (tp, fn_count) = (((h & 3) + 1) as u32, ((h >> 2) % 3) as u32);
            let (loc, cls, dup, bg) =
                (((h >> 5) % 2) as u32, ((h >> 7) % 2) as u32, ((h >> 9) % 2) as u32, ((h >> 11) % 2) as u32);
            let fp = loc + cls + dup + bg;
            let denom = 2 * tp + fp + fn_count;
            let f1 = if denom == 0 { 1.0 } else { (2.0 * tp as f32) / denom as f32 };
            let mean_tp_iou = if tp > 0 {
                (cfg.tp_iou + (1.0 - cfg.tp_iou) * (0.4 + 0.4 * ((h >> 13) % 100) as f32 / 100.0)).min(0.99)
            } else {
                0.0
            };
            ImageDiagnostics {
                image_index: i as u64,
                image_id: Some(format!("images/{split}/{split}_{i:04}.jpg")),
                num_truths: tp + fn_count,
                num_preds: tp + fp,
                tp,
                fp,
                fn_count,
                localization_errors: loc,
                class_confusions: cls,
                duplicate_errors: dup,
                background_fp: bg,
                f1,
                mean_tp_iou,
            }
        })
        .collect();
    let sum = |f: fn(&ImageDiagnostics) -> u32| diags.iter().map(|d| u64::from(f(d))).sum::<u64>();
    let tp = sum(|d| d.tp);
    let summary = ValDiagnosticsSummary {
        num_truths: sum(|d| d.num_truths),
        num_preds: sum(|d| d.num_preds),
        tp,
        fp: sum(|d| d.fp),
        fn_count: sum(|d| d.fn_count),
        localization_errors: sum(|d| d.localization_errors),
        class_confusions: sum(|d| d.class_confusions),
        duplicate_errors: sum(|d| d.duplicate_errors),
        background_fp: sum(|d| d.background_fp),
        mean_f1: if diags.is_empty() {
            1.0
        } else {
            (diags.iter().map(|d| f64::from(d.f1)).sum::<f64>() / diags.len() as f64) as f32
        },
        mean_tp_iou: if tp > 0 {
            (diags.iter().map(|d| f64::from(d.mean_tp_iou) * f64::from(d.tp)).sum::<f64>() / tp as f64) as f32
        } else {
            0.0
        },
    };
    ValDiagnostics {
        conf: cfg.conf,
        tp_iou: cfg.tp_iou,
        bg_iou: cfg.bg_iou,
        images_diagnosed: diags.len() as u64,
        failing_images: diags.iter().filter(|d| d.total_errors() > 0).count() as u64,
        summary,
        worst_images: folo_vision::eval::worst_images(&diags, cfg.worst).into_iter().cloned().collect(),
    }
}
