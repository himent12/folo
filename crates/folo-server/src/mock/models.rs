//! Mock models: fake detections, evaluation curves/confusion matrix, validation (`POST /api/val`),
//! prediction (`POST /api/predict`), export, and generated `.folo` / ONNX weights (`MockWeights`).

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Mutex;
use std::time::SystemTime;

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{
    BBox, ClassMetrics, ExportFormat, ExportResult, ExportSpec, Head, InferencePreset,
    InferenceProfileReport, InferenceProfileRequest, InferenceTask, Model, ModelEval, ModelPrecision,
    PrCurve, PredictResponse, ScoredBox, Split, ValMetrics, ValReport, ValRequest, ValTiming,
};
use folo_nn::io::{FloatDType, ModelConfig, ModelFile, Purpose, write_export, write_weights};
use folo_vision::model::HeadMode;
use folo_vision::preset::{
    DEFAULT_GPU_REPEATS, DEFAULT_GPU_WARMUP, DEFAULT_PROBE_SIZE, MultiViewMode, PresetOverrides,
    PresetTimingSamples, ProfileMeta, recommend_profile, resolve_all_presets, resolve_inference,
};
use folo_vision::{FoloModel, FoloV2Config, FoloV2Model};

use crate::engine::engine_error;
use crate::error::{Error, Result};
use crate::models::checkpoint_profile_for_model;
use crate::store::{
    self as st, ClassThreshold, DynamicAxes, ImageDiagnostics, ImageQuery, InferenceSpec, OperatingPoint,
    PredictInput, PredictSource, Store, ThresholdCalibration, ValDiagConfig, ValDiagnostics,
    ValDiagnosticsSummary, ValExtended, Weights, WeightsBody, WeightsFormat, check_inference_spec,
    check_profile_request, check_profile_workload, check_val_diag_config, check_val_inference_spec,
    weights_file_name,
};
use crate::util::{Rng, fnv1a, noise};

use super::curve::{arch_spec_name, r3, r4};
use super::datasets::DatasetEntry;
use super::runs::SimRun;
use super::{MockStore, model_bytes, quality_of, r2};

/// Fake detections: the truth, jittered and occasionally missed or mislabelled, plus a few false positives.
pub(super) fn fake_detections(
    truth: &[BBox],
    w: u32,
    h: u32,
    classes: &[String],
    quality: f32,
    seed: u64,
) -> Vec<ScoredBox> {
    if classes.is_empty() {
        return Vec::new();
    }
    let mut r = Rng::new(seed);
    let (wf, hf) = (w as f32, h as f32);
    let name = |c: u32| classes.get(c as usize).cloned().unwrap_or_else(|| format!("class{c}"));
    let mut out = Vec::new();
    for t in truth {
        if !r.chance(0.35 + 0.63 * quality) {
            continue;
        }
        let ((bw, bh), j) = ((t.x2 - t.x1, t.y2 - t.y1), (1.0 - quality) * 0.22 + 0.015);
        let mut class = t.class;
        if classes.len() > 1 && r.chance((1.0 - quality) * 0.25) {
            class = r.below(classes.len() as u64) as u32;
        }
        let score = (0.35 + 0.6 * quality + 0.25 * (r.f32() - 0.5)).clamp(0.05, 0.99);
        out.push(ScoredBox {
            class,
            name: name(class),
            score,
            x1: (t.x1 + bw * j * (r.f32() * 2.0 - 1.0)).clamp(0.0, wf),
            y1: (t.y1 + bh * j * (r.f32() * 2.0 - 1.0)).clamp(0.0, hf),
            x2: (t.x2 + bw * j * (r.f32() * 2.0 - 1.0)).clamp(0.0, wf),
            y2: (t.y2 + bh * j * (r.f32() * 2.0 - 1.0)).clamp(0.0, hf),
        });
    }
    let fp = (r.f32() * 3.5 * (1.0 - quality)).floor() as u32;
    for _ in 0..fp {
        let (bw, bh) = (r.range(0.04, 0.25) * wf, r.range(0.04, 0.25) * hf);
        let (x, y) = (r.range(0.0, wf - bw), r.range(0.0, hf - bh));
        let class = r.below(classes.len().max(1) as u64) as u32;
        out.push(ScoredBox {
            class,
            name: name(class),
            score: r.range(0.08, 0.45),
            x1: x,
            y1: y,
            x2: x + bw,
            y2: y + bh,
        });
    }
    for b in &mut out {
        if b.x2 < b.x1 {
            std::mem::swap(&mut b.x1, &mut b.x2);
        }
        if b.y2 < b.y1 {
            std::mem::swap(&mut b.y1, &mut b.y2);
        }
        b.score = r3(b.score);
        for v in [&mut b.x1, &mut b.y1, &mut b.x2, &mut b.y2] {
            *v = (*v * 10.0).round() / 10.0;
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

pub(super) struct StaticModel {
    pub(super) model: Model,
    pub(super) basis: EvalBasis,
}

#[derive(Clone)]
pub(super) struct EvalBasis {
    per_class: Vec<ClassMetrics>,
    best_f1_conf: Option<f32>,
    counts: Vec<u64>,
    images: u32,
    seed: u64,
    dataset: (String, String),
    split: Split,
    split_fallback: Option<folo_api::SplitFallback>,
}

impl EvalBasis {
    pub(super) fn new(run: &SimRun, ds: &DatasetEntry) -> EvalBasis {
        let best = run.curve.best(run.epochs_done(&run.snap())).map_or(1, |b| b.epoch);
        let split = if ds.meta().splits.val > 0 { Split::Val } else { Split::Train };
        let page =
            ds.list_images(&ImageQuery { split: Some(split), offset: 0, limit: u64::MAX, class: None });
        let mut counts = vec![0u64; run.classes.len()];
        for b in page.images.iter().flat_map(|im| &im.boxes) {
            if let Some(c) = counts.get_mut(b.class as usize) {
                *c += 1;
            }
        }
        let (val, meta) = (run.curve.val(best), ds.meta());
        EvalBasis {
            best_f1_conf: val.best_f1_conf,
            per_class: val.per_class,
            counts,
            images: page.total as u32,
            seed: fnv1a(run.id.as_bytes()),
            split,
            split_fallback: (split != Split::Val)
                .then(|| folo_api::SplitFallback::empty_split(Split::Val, split, &meta.name, page.total)),
            dataset: (meta.id.clone(), meta.name.clone()),
        }
    }

    pub(super) fn eval(&self) -> ModelEval {
        let n = self.per_class.len();
        let recall: Vec<f32> = (0..=100).map(|i| i as f32 / 100.0).collect();
        let mut per_class = self.per_class.clone();
        let pr = per_class
            .iter_mut()
            .map(|m| {
                let curve = |k: f32| {
                    let mut p: Vec<f32> = recall
                        .iter()
                        .enumerate()
                        .map(|(i, r)| {
                            let wiggle = 1.0 + 0.04 * noise(&[self.seed, m.class as u64, i as u64]);
                            ((1.0 - r.powf(k)) * wiggle).clamp(0.0, 1.0)
                        })
                        .collect();
                    for i in (0..p.len() - 1).rev() {
                        p[i] = p[i].max(p[i + 1]);
                    }
                    p
                };
                let (mut lo, mut hi) = (1e-3f32, 1e3f32);
                for _ in 0..60 {
                    let mid = (lo * hi).sqrt();
                    let p = curve(mid);
                    if p.iter().sum::<f32>() / (p.len() as f32) < m.map50 { lo = mid } else { hi = mid }
                }
                let precision: Vec<f32> = curve((lo * hi).sqrt()).into_iter().map(r4).collect();
                let ap50 = r4(precision.iter().sum::<f32>() / precision.len() as f32);
                m.map50 = ap50;
                PrCurve { class: m.class, recall: recall.clone(), precision, ap50 }
            })
            .collect();
        let mut confusion = vec![vec![0u32; n + 1]; n + 1];
        for (c, m) in self.per_class.iter().enumerate() {
            let total = self.counts.get(c).copied().unwrap_or(0) as f32;
            let tp = (total * m.recall).round();
            let wrong = ((total - tp) * 0.3).round();
            confusion[c][c] = tp as u32;
            if n > 1 && wrong > 0.0 {
                let others: Vec<usize> = (0..n).filter(|&j| j != c).collect();
                let w: Vec<f32> =
                    others.iter().map(|&j| 1.2 + noise(&[self.seed, c as u64, j as u64, 7])).collect();
                let sum: f32 = w.iter().sum();
                let mut left = wrong as u32;
                for (idx, &j) in others.iter().enumerate() {
                    let share = if idx + 1 == others.len() {
                        left
                    } else {
                        ((wrong * w[idx] / sum).round() as u32).min(left)
                    };
                    confusion[c][j] += share;
                    left -= share;
                }
            }
            let assigned: u32 = confusion[c][..n].iter().sum();
            confusion[c][n] = (total as u32).saturating_sub(assigned);
        }
        for (j, m) in self.per_class.iter().enumerate() {
            let tp = confusion[j][j];
            let budget = ((tp as f32 / m.precision.clamp(0.05, 1.0)).round() as u32).saturating_sub(tp);
            let from_others: u32 = (0..n).filter(|&c| c != j).map(|c| confusion[c][j]).sum();
            let mut excess = from_others.saturating_sub(budget);
            for c in (0..n).filter(|&c| c != j) {
                let take = confusion[c][j].min(excess);
                confusion[c][j] -= take;
                confusion[c][n] += take;
                excess -= take;
            }
            confusion[n][j] = budget.saturating_sub(from_others);
        }
        for (c, m) in per_class.iter_mut().enumerate() {
            let (row, col): (u32, u32) = (confusion[c].iter().sum(), (0..=n).map(|r| confusion[r][c]).sum());
            if row > 0 {
                m.recall = r4(confusion[c][c] as f32 / row as f32);
            }
            if col > 0 {
                m.precision = r4(confusion[c][c] as f32 / col as f32);
            }
        }
        let thresholds = folo_vision::EvalConfig::default();
        ModelEval {
            pr,
            confusion,
            per_class,
            images: self.images,
            best_f1_conf: self.best_f1_conf,
            dataset_id: Some(self.dataset.0.clone()),
            dataset_name: Some(self.dataset.1.clone()),
            split: Some(self.split),
            split_fallback: self.split_fallback.clone(),
            confusion_conf: Some(thresholds.confusion_conf),
            confusion_iou: Some(thresholds.confusion_iou),
        }
    }
}

// --- Validation (`POST /api/val`) ---

fn mean_r4(vals: impl ExactSizeIterator<Item = f32>) -> f32 {
    let n = vals.len();
    if n == 0 { 0.0 } else { r4(vals.sum::<f32>() / n as f32) }
}

pub(super) fn val_with_spec(
    store: &MockStore,
    req: ValRequest,
    diag: Option<ValDiagConfig>,
    spec: InferenceSpec,
) -> Result<ValExtended> {
    if let Some(d) = &diag {
        check_val_diag_config(d)?;
    }
    check_val_inference_spec(&spec)?;
    let bad = |m: String| Err(Error::new(StatusCode::BAD_REQUEST, "invalid_body", m));
    let eff_conf = spec.conf.unwrap_or(req.conf);
    let eff_iou = spec.iou.unwrap_or(req.iou);
    if !(0.0..=1.0).contains(&eff_conf) || !(0.0..=1.0).contains(&eff_iou) {
        return bad("conf and iou must be in 0..=1".into());
    }
    if let Some(s) = req.imgsz
        && (s % 32 != 0 || !(32..=4096).contains(&s))
    {
        return bad(format!("imgsz must be a multiple of 32 in 32..=4096, got {s}"));
    }
    let ((model, arch_name), ds) = (store.model_with_arch(&req.model_id)?, store.dataset(&req.dataset_id)?);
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
    let cp = checkpoint_profile_for_model(&model, &arch_name);
    let ov = spec.to_preset_overrides(req.imgsz, MultiViewMode::SinglePass);
    let resolved =
        resolve_inference(&cp, spec.effective_preset(), InferenceTask::Val, &ov).map_err(engine_error)?;
    let (imgsz, base, q) = (resolved.imgsz, model.metrics, quality_of(&model));
    let gain = (if req.split == Split::Train { 1.06 } else { 1.0 })
        * (1.0 - 0.15 * ((imgsz as f32 / model.imgsz as f32).ln().abs()).min(1.0));
    let conf_gain = 1.0 - 0.4 * resolved.conf.clamp(0.0, 1.0);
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
            .then(|| r3(base.and_then(|m| m.best_f1_conf).unwrap_or(0.3).max(resolved.conf).min(1.0))),
        per_class,
    };
    let post_delta = mock_postproc_overhead_ms(&resolved);
    let per_image_ms =
        r2(arch_spec_name(&arch_name, model.arch).3 * (imgsz as f64 / 640.0).powi(2) + 1.1 + post_delta);
    let report = ValReport {
        model_id: model.id,
        dataset_id: meta.id.clone(),
        dataset_name: Some(meta.name.clone()),
        dataset_revision: Some(format!("mock:{}:{}:{}", meta.id, req.split.as_str(), images)),
        split: req.split,
        imgsz,
        images,
        val,
        timing: ValTiming { total_s: r2(per_image_ms * images as f64 / 1000.0), per_image_ms },
        effective: Some(resolved.to_api()),
    };
    let diagnostics = diag.map(|cfg| mock_diagnostics(&report, seed, cfg));
    let thresholds = Some(mock_thresholds(&report, seed, resolved.conf));
    Ok(ValExtended { report, diagnostics, thresholds })
}

fn mock_postproc_overhead_ms(r: &folo_vision::preset::ResolvedInference) -> f64 {
    let mut delta = 0.0;
    if r.fusion != folo_vision::fusion::BoxFusion::None {
        delta += 0.14;
    }
    if r.score != folo_vision::fusion::ScoreRule::None {
        delta += 0.18;
    }
    if r.refine_edges {
        delta += 0.42;
    }
    delta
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
            let bit = |s: u32| ((h >> s) & 1) as u32;
            let (loc, cls, dup, bg) = (bit(5), bit(7), bit(9), bit(11));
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

// --- Generated mock weights (`GET /api/models/{id}/weights`) ---

type WeightsKey = (bool, Vec<String>, u32, Head, WeightsFormat);

pub(super) struct MockWeights {
    born: SystemTime,
    files: Mutex<HashMap<WeightsKey, (Bytes, String)>>,
}

impl MockWeights {
    pub(super) fn new() -> MockWeights {
        MockWeights { born: SystemTime::now(), files: Mutex::default() }
    }

    pub(super) fn get(&self, model: &Model, arch_name: &str, format: WeightsFormat) -> Result<Weights> {
        let file = match format {
            WeightsFormat::Stored if model.precision == Some(ModelPrecision::F16) => WeightsFormat::F16,
            f => f,
        };
        let is_v2 = arch_name.starts_with("folo2-");
        let (bytes, etag) = self.file(is_v2, &model.classes, model.imgsz, model.head, file)?;
        Ok(Weights {
            len: bytes.len() as u64,
            body: WeightsBody::Bytes(bytes),
            modified: self.born,
            etag,
            file_name: weights_file_name(&model.name, format),
        })
    }

    fn file(
        &self,
        is_v2: bool,
        classes: &[String],
        imgsz: u32,
        head: Head,
        format: WeightsFormat,
    ) -> Result<(Bytes, String)> {
        let key = (is_v2, classes.to_vec(), imgsz, head, format);
        if let Some(f) = self.files.lock().unwrap().get(&key) {
            return Ok(f.clone());
        }
        let internal = |e: folo_nn::Error| Error::internal(format!("generating mock weights: {e}"));
        let load_base = || -> Result<ModelFile> {
            let (f32_bytes, _) = self.file(is_v2, classes, imgsz, head, WeightsFormat::Stored)?;
            ModelFile::from_bytes(f32_bytes.to_vec()).map_err(internal)
        };
        let bytes = match format {
            WeightsFormat::Stored => {
                let mut rng = folo_core::rng::Rng::seed(fnv1a(classes.join("\n").as_bytes()));
                let mut out = Vec::new();
                if is_v2 {
                    let head_mode = if head == Head::O2o { HeadMode::O2o } else { HeadMode::O2m };
                    let config =
                        FoloV2Config::new("n", classes.len()).map_err(internal)?.with_head(head_mode);
                    let mut model = FoloV2Model::with_rng(config, &mut rng).map_err(internal)?;
                    model.set_classes(classes.to_vec()).map_err(internal)?;
                    model.set_imgsz(imgsz);
                    write_weights(&mut out, &model.metadata().map_err(internal)?, &model)
                        .map_err(internal)?;
                } else {
                    let mut config = ModelConfig::new("n", classes.len()).map_err(internal)?;
                    config.head = head.as_str().into();
                    let mut model = FoloModel::with_rng(config, &mut rng).map_err(internal)?;
                    model.set_classes(classes.to_vec()).map_err(internal)?;
                    model.set_imgsz(imgsz);
                    write_weights(&mut out, &model.metadata().map_err(internal)?, &model)
                        .map_err(internal)?;
                }
                out
            }
            WeightsFormat::F16 => {
                let file = load_base()?;
                let mut out = Vec::new();
                if is_v2 {
                    let (mut model, _) =
                        FoloV2Model::from_file(&file, Purpose::Inference).map_err(internal)?;
                    model.fuse().map_err(internal)?;
                    let mut meta = file.metadata().clone();
                    meta.fused = true;
                    write_export(&mut out, &meta, model.state(), FloatDType::F16).map_err(internal)?;
                } else {
                    file.export_to(&mut out, FloatDType::F16).map_err(internal)?;
                }
                out
            }
            WeightsFormat::Onnx(switches) => crate::models::onnx_export(&load_base()?, switches)?.bytes,
        };
        let etag = format!("\"{:x}-{:016x}\"", bytes.len(), fnv1a(&bytes));
        let f = (Bytes::from(bytes), etag);
        Ok(self.files.lock().unwrap().entry(key).or_insert(f).clone())
    }
}

// --- MockStore model / predict / export ops ---

impl MockStore {
    pub(super) fn all_models_with_arch(&self) -> Vec<(Model, String)> {
        let mut out: Vec<_> = self
            .models
            .read()
            .unwrap()
            .iter()
            .map(|m| (m.model.clone(), m.model.arch.as_str().to_string()))
            .collect();
        for (run, ds) in self.user_runs() {
            let snap = run.snap();
            if let Some(id) = run.current_model(&snap) {
                out.push(run.build_model(
                    id,
                    format!("{}-best", run.config.name),
                    ds.meta().classes.clone(),
                    &snap,
                ));
            }
        }
        out.sort_by(|(a, _), (b, _)| b.created.cmp(&a.created).then(a.id.cmp(&b.id)));
        out
    }

    pub(super) fn model_with_arch(&self, id: &str) -> Result<(Model, String)> {
        self.all_models_with_arch()
            .into_iter()
            .find(|(m, _)| m.id == id)
            .ok_or_else(|| Error::not_found("model", id))
    }

    pub(super) fn model_eval_impl(&self, id: &str) -> Result<ModelEval> {
        let static_basis =
            self.models.read().unwrap().iter().find(|m| m.model.id == id).map(|m| m.basis.clone());
        if let Some(basis) = static_basis {
            return Ok(basis.eval());
        }
        let user_runs = self.user_runs();
        let (run, ds) = user_runs
            .iter()
            .find(|(r, _)| r.current_model(&r.snap()).as_deref() == Some(id))
            .ok_or_else(|| Error::not_found("model", id))?;
        Ok(EvalBasis::new(run, ds).eval())
    }

    pub(super) fn export_model_impl(
        &self,
        id: &str,
        spec: ExportSpec,
        axes: DynamicAxes,
    ) -> Result<ExportResult> {
        st::check_export_axes(&spec, axes)?;
        let m = self.get_model(id)?;
        let (ext, bytes) = match spec.format {
            ExportFormat::FoloF16 => ("f16.folo", model_bytes(m.params, true)),
            ExportFormat::Onnx if spec.onnx.half => ("f16.onnx", m.params * 2 + 61_440),
            ExportFormat::Onnx => ("onnx", m.params * 4 + 61_440),
        };
        Ok(ExportResult { path: format!("mock://exports/{}.{ext}", m.name), bytes })
    }

    pub(super) fn predict_impl(&self, input: PredictInput, spec: InferenceSpec) -> Result<PredictResponse> {
        st::check_predict_options(&input.options)?;
        check_inference_spec(&spec, &input.options)?;
        if let Some(map) = &input.per_class_conf {
            st::check_per_class_conf(map, None)?;
        }
        let (model, arch_name) = self.model_with_arch(&input.model_id)?;
        if let Some(map) = &input.per_class_conf {
            st::check_per_class_conf(map, Some(model.classes.len()))?;
        }
        st::check_predict_workload(&input.options, model.imgsz, None)?;
        let multi_view = if input.options.tile.is_some() {
            MultiViewMode::Tile
        } else if input.options.tta.is_some() {
            MultiViewMode::Tta
        } else {
            MultiViewMode::SinglePass
        };
        let cp = checkpoint_profile_for_model(&model, &arch_name);
        let ov = spec.to_preset_overrides(None, multi_view);
        let resolved = resolve_inference(&cp, spec.effective_preset(), InferenceTask::Predict, &ov)
            .map_err(engine_error)?;
        let (w, h, truth, seed) = match &input.source {
            PredictSource::Dataset { dataset_id, image_id } => {
                let ds = self.dataset(dataset_id)?;
                let (w, h, truth) = ds.truth(image_id)?;
                let names = &ds.meta().classes;
                let truth: Vec<BBox> = truth
                    .into_iter()
                    .filter_map(|b| {
                        let name = names.get(b.class as usize)?;
                        Some(BBox { class: model.classes.iter().position(|c| c == name)? as u32, ..b })
                    })
                    .collect();
                (w, h, truth, fnv1a(format!("{dataset_id}/{image_id}").as_bytes()))
            }
            PredictSource::Upload(bytes) => {
                let (w, h) = image::ImageReader::new(Cursor::new(bytes))
                    .with_guessed_format()
                    .map_err(|e| Error::internal(e.to_string()))?
                    .into_dimensions()
                    .map_err(|e| {
                        Error::new(StatusCode::UNPROCESSABLE_ENTITY, "image_decode_failed", e.to_string())
                            .hint("send a JPEG, PNG, BMP or WebP file in the `image` field")
                    })?;
                let seed = fnv1a(bytes);
                let mut r = Rng::new(seed);
                let (n, nc) = (1 + r.below(6), model.classes.len().max(1) as u64);
                let truth = (0..n)
                    .map(|_| {
                        let (bw, bh) = (r.range(0.08, 0.4) * w as f32, r.range(0.08, 0.4) * h as f32);
                        let (x, y) = (r.range(0.0, w as f32 - bw), r.range(0.0, h as f32 - bh));
                        BBox { class: r.below(nc) as u32, x1: x, y1: y, x2: x + bw, y2: y + bh }
                    })
                    .collect();
                (w, h, truth, seed)
            }
        };
        st::check_predict_workload(&input.options, model.imgsz, Some((w, h)))?;
        let seed = seed ^ fnv1a(model.id.as_bytes());
        let mut boxes: Vec<ScoredBox> =
            fake_detections(&truth, w, h, &model.classes, quality_of(&model), seed)
                .into_iter()
                .filter(|b| {
                    let thr = input
                        .per_class_conf
                        .as_ref()
                        .and_then(|m| m.get(&b.class).copied())
                        .unwrap_or(resolved.conf);
                    if input.per_class_conf.is_none() || input.conf_inclusive {
                        b.score >= thr
                    } else {
                        b.score > thr
                    }
                })
                .collect();
        let final_max_det = if let Some(tile) = &input.options.tile {
            resolved.max_det.min(tile.max_det)
        } else if let Some(tta) = &input.options.tta {
            tta.max_det.map_or(resolved.max_det, |n| resolved.max_det.min(n))
        } else {
            resolved.max_det
        };
        boxes.truncate(final_max_det);
        let mut r = Rng::new(seed ^ 0x7131);
        let mp = w as f64 * h as f64 / 1e6;
        let pre = r2(0.35 + 0.28 * mp + 0.1 * r.f32() as f64);
        let inf = r2(arch_spec_name(&arch_name, model.arch).3
            * (resolved.imgsz as f64 / 640.0).powi(2)
            * (0.94 + 0.12 * r.f32() as f64));
        let post = r2(0.12
            + 0.015 * boxes.len() as f64
            + 0.05 * r.f32() as f64
            + mock_postproc_overhead_ms(&resolved));
        let mut effective = resolved.to_api();
        effective.max_det = final_max_det as u32;
        Ok(PredictResponse {
            model_id: model.id,
            image: folo_api::ImageSize { width: w, height: h },
            boxes,
            timing: folo_api::Timing {
                preprocess_ms: pre,
                inference_ms: inf,
                postprocess_ms: post,
                total_ms: r2(pre + inf + post),
            },
            device: "gpu:0".into(),
            cold: false,
            effective: Some(Box::new(effective)),
        })
    }

    pub(super) fn profile_model_impl(
        &self,
        id: &str,
        req: InferenceProfileRequest,
    ) -> Result<InferenceProfileReport> {
        check_profile_request(&req)?;
        let (model, arch_name) = self.model_with_arch(id)?;
        check_profile_workload(model.imgsz, true, &req)?;
        if self.active_user_run().is_some() {
            return Err(Error::conflict(
                "run_active",
                "a training run is queued or running; profiling now would measure both slower",
            )
            .hint("wait until it finishes (or stop it), then profile again"));
        }
        let (probe_size, probe_source) = match (&req.dataset_id, &req.image_id) {
            (Some(ds_id), Some(img_id)) => {
                let (w, h, _) = self.dataset(ds_id)?.truth(img_id)?;
                ([w, h], "image".to_string())
            }
            _ => (DEFAULT_PROBE_SIZE, "synthetic".to_string()),
        };
        let task = req.task.unwrap_or(InferenceTask::Predict);
        let cp = checkpoint_profile_for_model(&model, &arch_name);
        let ov = PresetOverrides {
            imgsz: req.imgsz,
            rect: req.rect,
            conf: req.conf,
            max_det: req.max_det.map(|m| m as usize),
            multi_view: MultiViewMode::SinglePass,
            ..PresetOverrides::default()
        };
        let resolved = resolve_all_presets(&cp, task, &ov).map_err(engine_error)?;
        let warmup = req.warmup.map_or(DEFAULT_GPU_WARMUP, |w| w as usize);
        let repeats = req.repeats.map_or(DEFAULT_GPU_REPEATS, |r| r as usize);
        let seed = fnv1a(model.id.as_bytes()) ^ ((probe_size[0] as u64) << 16) ^ probe_size[1] as u64;
        let mp = probe_size[0] as f64 * probe_size[1] as f64 / 1e6;
        let mut samples = [
            PresetTimingSamples::with_capacity(InferencePreset::Fast, repeats),
            PresetTimingSamples::with_capacity(InferencePreset::Balanced, repeats),
            PresetTimingSamples::with_capacity(InferencePreset::Accurate, repeats),
        ];
        for idx in 0..3 {
            if let Some(prev) = (0..idx).find(|&p| resolved[idx].same_execution_as(&resolved[p])) {
                samples[idx] = PresetTimingSamples {
                    preset: samples[idx].preset,
                    total_ms: samples[prev].total_ms.clone(),
                    preprocess_ms: samples[prev].preprocess_ms.clone(),
                    inference_ms: samples[prev].inference_ms.clone(),
                    postprocess_ms: samples[prev].postprocess_ms.clone(),
                    detections: samples[prev].detections.clone(),
                };
                continue;
            }
            let r = &resolved[idx];
            let base_inf = arch_spec_name(&arch_name, model.arch).3 * (r.imgsz as f64 / 640.0).powi(2);
            let rect_scale = if r.rect { 0.85 } else { 1.0 };
            let post_base = 0.16 + mock_postproc_overhead_ms(r);
            let mut rng = Rng::new(seed ^ ((idx as u64 + 1) * 0x9e37));
            for _ in 0..repeats {
                let pre = 0.32 + 0.25 * mp + 0.04 * rng.f32() as f64;
                let inf = base_inf * rect_scale * (0.96 + 0.08 * rng.f32() as f64);
                let post = post_base * (0.94 + 0.12 * rng.f32() as f64);
                samples[idx].push(pre + inf + post, pre, inf, post, 3 + idx);
            }
        }
        let precision = match model.precision {
            Some(ModelPrecision::F16) => "f16",
            _ => "f32",
        };
        let meta = ProfileMeta {
            model_id: Some(model.id),
            arch: arch_name,
            device: "gpu:0".into(),
            precision: precision.into(),
            task,
            probe_size,
            probe_source,
            warmup,
            repeats,
        };
        recommend_profile(meta, &resolved, &samples, req.budget_ms, req.override_preset).map_err(engine_error)
    }
}

#[cfg(test)]
mod eval_tests {
    use super::*;

    fn check(per_class: &[(f32, f32)], counts: &[u64]) {
        let b = EvalBasis {
            per_class: per_class
                .iter()
                .enumerate()
                .map(|(c, &(precision, recall))| ClassMetrics {
                    class: c as u32,
                    map50: 0.7,
                    map50_95: 0.5,
                    precision,
                    recall,
                })
                .collect(),
            best_f1_conf: Some(0.3),
            counts: counts.to_vec(),
            images: 10,
            seed: 1,
            dataset: ("ds_t".into(), "t".into()),
            split: Split::Val,
            split_fallback: None,
        };
        let (ev, n) = (b.eval(), b.per_class.len());
        for c in 0..n {
            assert_eq!(ev.confusion[c].iter().map(|&v| v as u64).sum::<u64>(), b.counts[c], "row {c}");
            let (row, col): (u32, u32) =
                (ev.confusion[c].iter().sum(), (0..=n).map(|r| ev.confusion[r][c]).sum());
            let tp = ev.confusion[c][c] as f32;
            if row > 0 {
                assert!((ev.per_class[c].recall - tp / row as f32).abs() < 1e-3);
            }
            if col > 0 {
                assert!((ev.per_class[c].precision - tp / col as f32).abs() < 1e-3);
            }
        }
        assert_eq!(ev.confusion[n][n], 0);
    }

    #[test]
    fn confusion_is_consistent() {
        check(&[(0.9, 0.85), (0.8, 0.7), (0.7, 0.6)], &[400, 380, 390]);
        check(&[(0.6, 0.4), (0.95, 0.9), (0.5, 0.3)], &[5000, 3, 1200]);
        check(&[(0.9, 0.8), (0.9, 0.8)], &[100, 0]);
        check(&[(0.05, 0.02)], &[50]);
        check(&[(1.0, 1.0), (0.01, 0.01)], &[1, 1]);
    }
}
