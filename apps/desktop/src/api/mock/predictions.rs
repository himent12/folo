//! Model quality on demand: evaluation, predictions for an image, and plausible detections.

use crate::api::*;
use crate::synth::{Rng, hash};

use super::{MockBackend, ensure, err};

fn pr_params(ap: f32) -> (f32, f32) {
    if ap * 7. / 6. <= 1. { (ap * 7. / 6., 6.) } else { (1., ap / (1. - ap).max(1e-3)) }
}

fn pr_at(r1: f32, k: f32, r: f32) -> f32 {
    if r > r1 { 0. } else { 1. - (r / r1).powf(k) }
}

fn scored_box(class: u32, names: &[String], score: f32, [x1, y1, x2, y2]: [f32; 4]) -> ScoredBox {
    ScoredBox { class, name: names.get(class as usize).cloned().unwrap_or_default(), score, x1, y1, x2, y2 }
}

impl MockBackend {
    pub(super) fn eval_for(&self, id: &str) -> ApiResult<ModelEval> {
        self.check()?;
        let m = self.model(id)?;
        let metrics = m.metrics.unwrap_or(ModelMetrics {
            map50: 0.5,
            map50_95: 0.3,
            precision: 0.5,
            recall: 0.5,
            best_f1_conf: None,
        });
        let run_ds = self
            .runs
            .lock()
            .unwrap()
            .iter()
            .find(|f| m.run_id.as_deref() == Some(&*f.run.id))
            .map(|f| f.run.config.dataset_id.clone());
        let ds = run_ds
            .and_then(|id| self.fixture(&id).ok())
            .or_else(|| self.datasets.iter().find(|d| d.ds.classes == m.classes))
            .map(|d| &d.ds);
        let split = if ds.is_some_and(|d| d.splits.val == 0) { Split::Train } else { Split::Val };
        let images =
            ds.map_or(800, |d| if split == Split::Val { d.splits.val } else { d.splits.train }) as u32;
        let split_fallback = (split != Split::Val).then(|| {
            folo_api::SplitFallback::empty_split(
                Split::Val,
                split,
                ds.map_or("?", |d| &d.name),
                images as u64,
            )
        });
        let n = m.classes.len();
        let mut rng = Rng::new(hash(id));
        let spread: Vec<f32> = (0..n).map(|c| 1.0 + 0.07 * rng.normal() - 0.025 * c as f32).collect();
        let mean = (spread.iter().sum::<f32>() / n.max(1) as f32).max(1e-3);
        let per_class: Vec<ClassMetrics> = (0..n as u32)
            .map(|c| {
                let d = spread[c as usize] / mean;
                let ap = (metrics.map50 * d).min(0.995);
                let (r1, k) = pr_params(ap);
                let (recall, precision) = (1..=200)
                    .map(|i| (i as f32 / 200., pr_at(r1, k, i as f32 / 200.)))
                    .max_by(|a, b| {
                        let f1 = |(r, p): &(f32, f32)| 2. * r * p / (r + p).max(1e-6);
                        f1(a).total_cmp(&f1(b))
                    })
                    .unwrap_or((metrics.recall, metrics.precision));
                ClassMetrics {
                    class: c,
                    map50: ap,
                    map50_95: (metrics.map50_95 * d).min(0.99),
                    precision,
                    recall,
                }
            })
            .collect();
        let pr = per_class
            .iter()
            .map(|cm| {
                let (r1, k) = pr_params(cm.map50);
                let mut recall: Vec<f32> =
                    (0..=100).map(|i| i as f32 / 100.).take_while(|&r| r == 0. || r < r1).collect();
                recall.push(r1);
                let precision = recall.iter().map(|&r| if r >= r1 { 0. } else { pr_at(r1, k, r) }).collect();
                PrCurve { class: cm.class, recall, precision, ap50: cm.map50 }
            })
            .collect();
        let mut confusion = vec![vec![0u32; n + 1]; n + 1];
        for t in 0..n {
            let count = 900 + rng.below(500);
            let hit = (count as f32 * per_class[t].recall) as u32;
            confusion[t][t] = hit;
            let mut left = count - hit;
            for (p, cell) in confusion[t].iter_mut().enumerate().take(n) {
                if p != t {
                    let share = (left as f32 * rng.range(0.05, 0.25)) as u32;
                    *cell += share;
                    left -= share;
                }
            }
            confusion[t][n] = left;
            confusion[n][t] = (count as f32 * (1.0 - per_class[t].precision) * 0.6) as u32;
        }
        Ok(ModelEval {
            pr,
            confusion,
            per_class,
            images,
            best_f1_conf: metrics.best_f1_conf,
            dataset_id: ds.map(|d| d.id.clone()),
            dataset_name: ds.map(|d| d.name.clone()),
            split: Some(split),
            split_fallback,
            confusion_conf: Some(0.25),
            confusion_iou: Some(0.45),
        })
    }

    pub(super) fn val_thresholds_for(
        &self,
        model_id: &str,
        dataset_id: &str,
        split: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        self.check()?;
        let ds = self.fixture(dataset_id)?;
        let images = match split {
            Split::Train => ds.ds.splits.train,
            Split::Val => ds.ds.splits.val,
            Split::Test => ds.ds.splits.test,
        };
        ensure!(
            images > 0,
            err("invalid_dataset", format!("Dataset '{}' has no {} images", ds.ds.name, split.as_str()))
        );
        let (m, ev) = (self.model(model_id)?, self.eval_for(model_id)?);
        let r3 = |v: f32| (v * 1000.0).round() / 1000.0;
        let r4 = |v: f32| (v * 10000.0).round() / 10000.0;
        let f1_of = |p: f32, r: f32| if p + r > 0.0 { r4(2.0 * p * r / (p + r)) } else { 0.0 };
        let base_conf = m.metrics.and_then(|mm| mm.best_f1_conf).unwrap_or(0.35).clamp(0.05, 0.95);
        let seed = hash(model_id) ^ hash(dataset_id);
        let per_class: Vec<folo_vision::ClassThreshold> = ev
            .per_class
            .iter()
            .map(|c| {
                let jitter =
                    ((hash(&format!("{seed}:{}:{}", c.class, split.as_str())) % 17) as f32 - 8.0) * 0.015;
                let (precision, recall) = (c.precision.clamp(0.0, 1.0), c.recall.clamp(0.0, 1.0));
                let truths = ((images.max(1) * 2) / ev.per_class.len().max(1) as u64).max(1);
                let preds = ((truths as f32) * (recall / precision.max(0.05))).round().max(0.0) as u64;
                folo_vision::ClassThreshold {
                    class: c.class,
                    best_conf: r3((base_conf + jitter).clamp(0.05, 0.95)),
                    best_f1: f1_of(precision, recall),
                    precision,
                    recall,
                    truths,
                    preds,
                }
            })
            .collect();
        let macro_f1 = if per_class.is_empty() {
            0.0
        } else {
            r4(per_class.iter().map(|c| c.best_f1).sum::<f32>() / per_class.len() as f32)
        };
        let (gp, gr) =
            m.metrics.map_or((0.0, 0.0), |mm| (mm.precision.clamp(0.0, 1.0), mm.recall.clamp(0.0, 1.0)));
        let global = if per_class.is_empty() {
            folo_vision::OperatingPoint::default()
        } else {
            folo_vision::OperatingPoint {
                best_conf: r3(base_conf),
                best_f1: f1_of(gp, gr),
                precision: gp,
                recall: gr,
            }
        };
        Ok(Some(folo_vision::ThresholdCalibration { global, per_class, macro_f1 }))
    }

    pub(super) fn predict_for(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        self.check()?;
        let m = self.model(&req.model_id)?;
        let q = m.metrics.as_ref().map_or(0.5, |m| m.map50_95 / 0.8).clamp(0.1, 1.0);
        let (w, h, raw, seed) = match &req.input {
            PredictInput::Dataset { dataset_id, image_id } => {
                let im = self
                    .fixture(dataset_id)?
                    .images
                    .iter()
                    .find(|im| &im.id == image_id)
                    .ok_or_else(|| err("image_not_found", format!("No image {image_id}")))?;
                let p = fake_predictions(
                    &im.boxes,
                    im.width,
                    im.height,
                    q,
                    &m.classes,
                    hash(image_id) ^ hash(&m.id),
                );
                (im.width, im.height, p, hash(image_id))
            }
            PredictInput::File { name, bytes } => {
                let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes.as_slice()))
                    .with_guessed_format()
                    .ok()
                    .and_then(|r| r.into_dimensions().ok())
                    .ok_or_else(|| {
                        err("unsupported_image", format!("Could not decode {name}"))
                            .with_hint("FOLO reads JPEG and PNG images.")
                    })?;
                let seed = bytes.iter().step_by(97).fold(hash(name), |h, &b| h.rotate_left(5) ^ b as u64);
                let mut rng = Rng::new(seed);
                let (n, s) = (2 + rng.below(4), w.min(h) as f32);
                let p = (0..n)
                    .map(|_| {
                        let bw = rng.range(0.12, 0.32) * s;
                        let bh = bw * rng.range(0.7, 1.4);
                        let (x1, y1) =
                            (rng.range(0.0, w as f32 - bw), rng.range(0.0, (h as f32 - bh).max(1.0)));
                        let class = rng.below(m.classes.len() as u32);
                        scored_box(
                            class,
                            &m.classes,
                            rng.range(0.3, 0.92),
                            [x1, y1, x1 + bw, (y1 + bh).min(h as f32)],
                        )
                    })
                    .collect();
                (w, h, p, seed)
            }
        };
        let mut boxes: Vec<ScoredBox> = raw
            .into_iter()
            .filter(|b| {
                let t =
                    req.per_class_conf.as_ref().and_then(|m| m.get(&b.class).copied()).unwrap_or(req.conf);
                if req.conf_inclusive { b.score >= t } else { b.score > t }
            })
            .collect();
        boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
        boxes.truncate(req.max_det as usize);
        let scale = match m.arch.as_str() {
            "folo-n" => 1.0,
            "folo-s" => 1.7,
            "folo-m" => 3.1,
            _ => 5.4,
        } * (m.imgsz as f32 / 640.0).powi(2);
        let mut rng = Rng::new(seed ^ 0x71);
        let (pre, inf, post) = (
            0.62 + 0.1 * rng.f32(),
            2.9 * scale * (1.0 + 0.05 * rng.normal()),
            0.14 + 0.02 * boxes.len() as f32,
        );
        Ok(PredictResponse {
            model_id: m.id.clone(),
            image: ImageSize { width: w, height: h },
            boxes,
            timing: Timing {
                preprocess_ms: pre as f64,
                inference_ms: inf as f64,
                postprocess_ms: post as f64,
                total_ms: (pre + inf + post) as f64,
            },
            device: "gpu:0".into(),
            cold: false,
        })
    }
}

pub(super) fn fake_predictions(
    truth: &[BBox],
    w: u32,
    h: u32,
    q: f32,
    names: &[String],
    seed: u64,
) -> Vec<ScoredBox> {
    let classes = names.len().max(1) as u32;
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for b in truth {
        if b.class >= classes || rng.f32() > 0.55 + 0.44 * q {
            continue;
        }
        let (bw, bh, j) = (b.x2 - b.x1, b.y2 - b.y1, (1.0 - q) * 0.12 + 0.015);
        let x1 = (b.x1 + rng.normal() * j * bw).clamp(0.0, w as f32);
        let y1 = (b.y1 + rng.normal() * j * bh).clamp(0.0, h as f32);
        let x2 = (b.x2 + rng.normal() * j * bw).clamp(x1 + 1.0, w as f32);
        let y2 = (b.y2 + rng.normal() * j * bh).clamp(y1 + 1.0, h as f32);
        let class = if rng.f32() < (1.0 - q) * 0.18 { rng.below(classes) } else { b.class };
        let score = (0.45 + 0.5 * q * rng.range(0.75, 1.0) + 0.04 * rng.normal()).clamp(0.26, 0.99);
        out.push(scored_box(class, names, score, [x1, y1, x2, y2]));
    }
    let fps = if rng.f32() < (1.0 - q) * 0.9 { 1 + rng.below(2) } else { 0 };
    for _ in 0..fps {
        let s = w.min(h) as f32 * rng.range(0.05, 0.15);
        let (x1, y1, c) = (rng.range(0.0, w as f32 - s), rng.range(0.0, h as f32 - s), rng.below(classes));
        out.push(scored_box(c, names, rng.range(0.26, 0.48), [x1, y1, x1 + s, y1 + s]));
    }
    out
}
