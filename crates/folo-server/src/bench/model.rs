//! Model entries: FIFO worker thread running models with validation's predictor settings (`folo val`), pipelining
//! variant preparation one batch ahead of inference and grading each variant pass as soon as it finishes.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{
    BBox, BenchContestant, BenchDetection, BenchEntry, BenchEntryStatus, BenchEvent, BenchSpeed, Model,
};
use folo_bench::score::{self, Sample};
use folo_bench::{Condition, conditions};
use folo_core::Device;
use folo_vision::{NmsConfig, PredictConfig, Predictor};
use rayon::prelude::*;

use super::results;
use super::state::{BenchFile, ImageOutcome, ResultParts, SERVER_STOPPED_ENTRY, Slot, State, lock};
use crate::engine::{self, engine_error};
use crate::error::{Error, Result};
use crate::util::{rfc3339, unix_now};

/// Images per forward pass (matching `/eval`).
pub const BATCH: usize = crate::models::EVAL_BATCH;
/// Minimum interval between entry progress SSE events.
pub const PROGRESS_EVERY: Duration = Duration::from_millis(500);

/// Marks inference on a device in flight until dropped (GPU idle tracking).
pub type InferenceGuard = Arc<dyn Fn(Device) -> Box<dyn Send> + Send + Sync>;

pub struct Engine {
    device: Mutex<String>,
    guard: Option<InferenceGuard>,
    pub closing: AtomicBool,
    infer: Mutex<()>,
    queue: Mutex<VecDeque<Job>>,
    ready: Condvar,
    pub hold: AtomicBool,
    pub open_timeout_ms: AtomicU64,
    pub sweep_lock: Mutex<u64>,
    pub sweep_wake: Condvar,
}

pub struct Job {
    pub slot: Arc<Slot>,
    pub entry: String,
    pub model: ModelSpec,
    pub images: usize,
    pub conditions: bool,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub path: PathBuf,
    pub map: Vec<Option<u32>>,
}

pub struct Resolved {
    pub spec: ModelSpec,
    pub contestant: BenchContestant,
    pub missing: Vec<String>,
    pub name: String,
}

/// Matches model `m`'s classes to `classes` case-insensitively (`400 bench_class_mismatch` if none matches).
pub fn resolve(m: &Model, classes: &[String]) -> Result<Resolved> {
    crate::models::require_detector(m)?;
    let key = |s: &str| s.trim().to_lowercase();
    let map: Vec<Option<u32>> =
        m.classes.iter().map(|c| classes.iter().position(|b| key(b) == key(c)).map(|i| i as u32)).collect();
    if map.iter().all(Option::is_none) {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "bench_class_mismatch",
            format!(
                "model '{}' knows none of the benchmark's classes: it has {:?}, the benchmark {:?}",
                m.id, m.classes, classes
            ),
        )
        .hint("classes are matched by name without case; pick a model trained on these classes"));
    }
    let missing = classes
        .iter()
        .enumerate()
        .filter(|(i, _)| !map.contains(&Some(*i as u32)))
        .map(|(_, c)| c.clone())
        .collect();
    let path = PathBuf::from(
        m.path.as_deref().ok_or_else(|| Error::internal(format!("model '{}' has no weights file", m.id)))?,
    );
    let arch = folo_nn::io::safetensors::Container::read_header(&path)
        .ok()
        .and_then(|h| h.metadata.and_then(|meta| folo_nn::io::Metadata::from_map(&meta).ok()))
        .map(|meta| format!("{}-{}", if meta.config.is_v2() { "folo2" } else { "folo" }, meta.config.scale))
        .unwrap_or_else(|| m.arch.as_str().to_string());
    Ok(Resolved {
        spec: ModelSpec { path, map },
        contestant: BenchContestant::Model { model_id: m.id.clone(), arch, params: m.params, imgsz: m.imgsz },
        missing,
        name: m.name.clone(),
    })
}

impl Engine {
    pub fn new(device: String, guard: Option<InferenceGuard>) -> Engine {
        Engine {
            device: Mutex::new(device),
            guard,
            closing: AtomicBool::new(false),
            infer: Mutex::new(()),
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            hold: AtomicBool::new(false),
            open_timeout_ms: AtomicU64::new(super::external::OPEN_TIMEOUT.as_millis() as u64),
            sweep_lock: Mutex::new(0),
            sweep_wake: Condvar::new(),
        }
    }

    crate::util::delegate_methods! {
        pub fn set_device(&self, device: String) => *self.device.lock().unwrap() = device;
        pub fn drain(&self) -> Vec<Job> => self.queue.lock().unwrap().drain(..).collect();
        pub fn wake(&self) => { let _q = lock(&self.queue); self.ready.notify_all(); };
        pub fn wake_sweeper(&self) => { let mut e = lock(&self.sweep_lock); *e = e.wrapping_add(1); self.sweep_wake.notify_all(); };
    }

    pub fn push(&self, job: Job) -> std::result::Result<(), Job> {
        let mut q = self.queue.lock().unwrap();
        if self.closing.load(Ordering::SeqCst) {
            return Err(job);
        }
        q.push_back(job);
        self.ready.notify_all();
        Ok(())
    }

    pub fn unqueue(&self, bench: &str, entry: &str) -> Option<Job> {
        let mut q = self.queue.lock().unwrap();
        let pos = q.iter().position(|j| j.slot.id == bench && j.entry == entry)?;
        q.remove(pos)
    }

    fn next(&self) -> Option<Job> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if self.closing.load(Ordering::SeqCst) {
                return None;
            }
            if let Some(job) = q.pop_front() {
                return Some(job);
            }
            q = self.ready.wait(q).unwrap();
        }
    }

    fn with_predictor<T>(
        &self,
        path: &Path,
        cancel: &AtomicBool,
        f: impl FnOnce(&Predictor) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let _one = loop {
            if cancel.load(Ordering::Relaxed) || self.closing.load(Ordering::SeqCst) {
                return Ok(None);
            }
            match self.infer.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        let device = engine::resolve(&self.device.lock().unwrap().clone())?;
        let model = engine::open_model(path, device, folo_vision::Precision::F32)?;
        let nms = NmsConfig::val();
        let cfg = PredictConfig {
            imgsz: model.imgsz(),
            conf: nms.conf,
            iou: nms.iou,
            max_det: nms.max_det,
            rect: false,
            head: None,
            ..Default::default()
        };
        let p = Predictor::from_detector(model, cfg).map_err(engine_error)?;
        let _gpu = self.guard.as_ref().map(|g| g(p.device()));
        f(&p)
    }
}

pub fn work(engine: Arc<Engine>) {
    while let Some(job) = engine.next() {
        let (slot, id) = (job.slot.clone(), job.entry.clone());
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&engine, job))).is_err() {
            slot.update_entry(&id, true, |e| {
                (e.status, e.finished) = (BenchEntryStatus::Failed, Some(rfc3339(unix_now())));
                e.error = Some("the entry stopped on an internal error (see the server log)".into());
            });
        }
    }
}

pub struct Item {
    pub id: String,
    pub path: PathBuf,
    pub boxes: Vec<BBox>,
}

pub(super) fn decode_variant(
    path: &Path,
    id: &str,
    boxes: &[BBox],
    variant: Option<(Condition, u8)>,
    seed: u64,
) -> Result<(folo_data::Image, Vec<BBox>)> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::internal(format!("reading image '{id}' ({}): {e}", path.display())))?;
    let bad = |e: &dyn std::fmt::Display| Error::internal(format!("image '{id}': {e}"));
    match variant {
        None => Ok((folo_data::decode(&bytes).map_err(|e| bad(&e))?, boxes.to_vec())),
        Some((c, s)) => {
            let r = conditions::render(&bytes, c, s, boxes, conditions::variant_seed(seed, id, c, s))
                .map_err(|e| bad(&e))?;
            Ok((folo_data::decode(&r.jpeg).map_err(|e| bad(&e))?, r.boxes))
        }
    }
}

fn predict(p: &Predictor, images: &[folo_data::Image]) -> Result<Vec<Vec<folo_vision::Detection>>> {
    let run = || -> folo_vision::Result<_> {
        let out = p.forward_detector(&p.prepare(images, false)?)?;
        Ok(out.detections(&NmsConfig::val(), folo_vision::DetectorOutput::default_iou_alpha())?)
    };
    let dets =
        if p.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }.map_err(engine_error)?;
    let (s, opts) = (p.config().imgsz, folo_data::LetterboxOptions { stride: None, ..Default::default() });
    Ok(dets
        .into_iter()
        .zip(images)
        .map(|(dets, im)| {
            let lb = folo_data::Letterbox::compute(im.width, im.height, s, s, &opts);
            let ([rx, ry], [px, py]) = (lb.ratio, lb.pad);
            dets.into_iter()
                .map(|d| {
                    let b = d.bbox;
                    folo_vision::Detection {
                        bbox: folo_vision::Xyxy::new(
                            (b.x1 - px) / rx,
                            (b.y1 - py) / ry,
                            (b.x2 - px) / rx,
                            (b.y2 - py) / ry,
                        ),
                        ..d
                    }
                })
                .collect()
        })
        .collect())
}

type Predicted = Vec<(Vec<BBox>, Vec<folo_vision::Detection>)>;

fn predict_pass(
    p: &Predictor,
    items: &[Item],
    variant: Option<(Condition, u8)>,
    seed: u64,
    cancel: &AtomicBool,
    mut each: impl FnMut(usize),
) -> Result<Option<Predicted>> {
    let mut out: Predicted = Vec::with_capacity(items.len());
    let ended = std::thread::scope(|s| -> Result<bool> {
        let (tx, rx) = sync_channel::<Result<Vec<(folo_data::Image, Vec<BBox>)>>>(1);
        s.spawn(move || {
            for chunk in items.chunks(BATCH) {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let prep = chunk
                    .par_iter()
                    .map(|it| decode_variant(&it.path, &it.id, &it.boxes, variant, seed))
                    .collect::<Result<Vec<_>>>();
                let failed = prep.is_err();
                if tx.send(prep).is_err() || failed {
                    return;
                }
            }
        });
        for prep in rx {
            let prep = prep?;
            if cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }
            let (images, truths): (Vec<_>, Vec<_>) = prep.into_iter().unzip();
            out.extend(truths.into_iter().zip(predict(p, &images)?));
            each(out.len());
        }
        Ok(!cancel.load(Ordering::Relaxed))
    })?;
    Ok((ended && out.len() == items.len()).then_some(out))
}

fn to_bench(dets: Vec<folo_vision::Detection>, map: &[Option<u32>]) -> Vec<BenchDetection> {
    dets.into_iter()
        .filter_map(|d| {
            let class = (*map.get(d.class as usize)?)?;
            Some(BenchDetection {
                class,
                score: d.score,
                x1: d.bbox.x1,
                y1: d.bbox.y1,
                x2: d.bbox.x2,
                y2: d.bbox.y2,
            })
        })
        .collect()
}

pub(super) fn set_progress(entry: &mut BenchEntry, done: u64, variant: Option<(Condition, u8)>) {
    entry.progress.done = done;
    (entry.progress.condition, entry.progress.severity) =
        (variant.map(|v| v.0.id().to_string()), variant.map(|v| v.1));
}

fn run(engine: &Engine, job: Job) {
    let Job { slot, entry: id, model, images, conditions, cancel } = job;
    let snapshot = {
        let mut st = slot.lock();
        if st.deleted {
            return;
        }
        let file = st.file.clone();
        let Some(e) = st.entry_mut(&id) else { return };
        match e.entry.status {
            BenchEntryStatus::Queued if !cancel.load(Ordering::SeqCst) => {}
            BenchEntryStatus::Queued | BenchEntryStatus::Stopping => {
                drop(st);
                finish_entry(&slot, &id, engine.closing.load(Ordering::SeqCst), Ok(None));
                return;
            }
            _ => return,
        }
        e.entry.status = BenchEntryStatus::Running;
        let entry = e.entry.clone();
        if let Err(err) = slot.save_entry(&st, &entry, None) {
            tracing::warn!(bench = %slot.id, "{err}");
        }
        slot.emit(BenchEvent::Entry(Box::new(entry)));
        file
    };
    let outcome = run_model(engine, &slot, &id, &snapshot, &model, images, conditions, &cancel);
    finish_entry(&slot, &id, engine.closing.load(Ordering::SeqCst), outcome);
}

pub fn finish_entry(
    slot: &Slot,
    id: &str,
    closing: bool,
    outcome: Result<Option<(results::Graded, Option<BenchSpeed>)>>,
) {
    let now = rfc3339(unix_now());
    let mut state = slot.lock();
    let Ok(e) = state.entry(id) else { return };
    let stopped = closing || e.entry.status == BenchEntryStatus::Stopping || e.cancel.load(Ordering::SeqCst);
    let outcome = match outcome {
        Ok(Some(_)) if stopped => Ok(None),
        other => other,
    };
    let (mut entry, mut parts) = (e.entry.clone(), None);
    match outcome {
        Ok(Some((graded, speed))) => {
            (entry.status, entry.scored, entry.progress.done) =
                (BenchEntryStatus::Done, graded.scored, entry.progress.total);
            (entry.progress.condition, entry.progress.severity) = (None, None);
            graded.apply_to(&mut entry);
            if speed.is_some() {
                entry.speed = speed;
            }
            parts = Some((graded.parts, graded.images));
        }
        Ok(None) if closing && entry.status != BenchEntryStatus::Stopping => {
            (entry.status, entry.error) = (BenchEntryStatus::Failed, Some(SERVER_STOPPED_ENTRY.into()));
            entry.hint = Some("start the entry again once the server runs".into());
        }
        Ok(None) => entry.status = BenchEntryStatus::Stopped,
        Err(err) => {
            (entry.status, entry.error, entry.hint) =
                (BenchEntryStatus::Failed, Some(err.body.message), err.body.hint);
        }
    }
    entry.finished = Some(now);
    let entry = write_closed(slot, &state, entry, parts.as_ref().map(|(r, i)| (r, i.as_slice())));
    if let Some(e) = state.entry_mut(id) {
        e.entry = entry.clone();
    }
    slot.emit(BenchEvent::Entry(Box::new(entry)));
    slot.emit_bench(&state);
}

pub fn write_closed(
    slot: &Slot,
    state: &State,
    mut entry: BenchEntry,
    parts: Option<(&ResultParts, &[ImageOutcome])>,
) -> BenchEntry {
    if let Err(err) = slot.save_entry(state, &entry, parts) {
        tracing::warn!(bench = %slot.id, "{err}");
        if entry.status == BenchEntryStatus::Done {
            entry.status = BenchEntryStatus::Failed;
            (entry.score, entry.map50_95, entry.ci95, entry.conditions_run) = (None, None, None, 0);
            entry.error = Some(format!("the entry's result could not be written: {}", err.body.message));
            entry.hint =
                Some("free disk space or fix the data dir's permissions, then start it again".into());
            let _ = slot.save_entry(state, &entry, None);
        }
    }
    entry
}

pub fn passes(plan: &folo_api::BenchPlan, conditions: bool) -> Vec<Option<(Condition, u8)>> {
    let mut out = vec![None];
    if conditions {
        out.extend(folo_bench::variants(plan).into_iter().map(Some));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_model(
    engine: &Engine,
    slot: &Slot,
    id: &str,
    file: &BenchFile,
    model: &ModelSpec,
    images: usize,
    conditions: bool,
    cancel: &AtomicBool,
) -> Result<Option<(results::Graded, Option<BenchSpeed>)>> {
    let items: Vec<Item> = file.images[..images]
        .iter()
        .map(|im| Item { id: im.id.clone(), path: slot.image_path(im), boxes: im.boxes.clone() })
        .collect();
    engine.with_predictor(&model.path, cancel, |p| {
        let (device, classes, mut last_emit) = (p.device(), file.classes.len(), None::<Instant>);
        let (mut clean, mut runs, mut ms_per_image) = (Vec::new(), Vec::new(), 0.0f64);
        for (k, &variant) in passes(&file.plan, conditions).iter().enumerate() {
            let (base, t0, mut warm) = ((k * items.len()) as u64, Instant::now(), None::<(Instant, usize)>);
            let Some(pass) = predict_pass(p, &items, variant, file.seed, cancel, |n| {
                warm.get_or_insert((Instant::now(), n));
                let mut st = slot.lock();
                if let Some(e) = st.entry_mut(id) {
                    set_progress(&mut e.entry, base + n as u64, variant);
                    if last_emit.is_none_or(|t| t.elapsed() >= PROGRESS_EVERY) {
                        last_emit = Some(Instant::now());
                        slot.emit(BenchEvent::Entry(Box::new(e.entry.clone())));
                    }
                }
            })?
            else {
                return Ok(None);
            };
            let samples: Vec<Sample> = pass
                .into_iter()
                .map(|(truths, dets)| Sample { truths, detections: to_bench(dets, &model.map) })
                .collect();
            match variant {
                None => {
                    ms_per_image = match warm {
                        Some((at, n)) if n < items.len() => {
                            at.elapsed().as_secs_f64() * 1e3 / (items.len() - n) as f64
                        }
                        _ => t0.elapsed().as_secs_f64() * 1e3 / items.len().max(1) as f64,
                    };
                    clean = samples;
                }
                Some((c, s)) => runs.push((c, s, score::map(&samples, classes, true))),
            }
        }
        while engine.hold.load(Ordering::SeqCst) && !engine.closing.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let complete = images == file.images.len() && (conditions || file.plan.conditions.is_empty());
        let graded = results::grade_file(file, images, true, complete, &clean, &runs);
        Ok(Some((graded, Some(BenchSpeed { device: device.to_string(), ms_per_image: ms_per_image as f32 }))))
    })
}

pub fn label_pool(
    engine: &Engine,
    path: &Path,
    classes: usize,
    items: &[Item],
    threshold: f32,
    cancel: &AtomicBool,
    each: impl FnMut(usize),
) -> Result<Option<Vec<Vec<BBox>>>> {
    engine.with_predictor(path, cancel, |p| {
        let map: Vec<_> =
            (0..p.classes().len() as u32).map(|c| ((c as usize) < classes).then_some(c)).collect();
        let Some(pass) = predict_pass(p, items, None, 0, cancel, each)? else { return Ok(None) };
        Ok(Some(
            pass.into_iter()
                .map(|(_, dets)| folo_bench::score::labels(&to_bench(dets, &map), classes, true, threshold))
                .collect(),
        ))
    })
}
