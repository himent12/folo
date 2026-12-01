//! Self-improvement loops (docs/BENCH.md): grades teacher, labels an unlabeled pool, trains student, and repeats.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::http::StatusCode;
use folo_api::{
    BenchEntryStatus, BenchEvent, BenchGeneration, BenchLabels, BenchLoop, BenchLoopPhase, BenchLoopStatus,
    BenchLoopVerdict, BenchSource, BenchStudent, DatasetFormat, Model, RegisterDataset, RunStatus, Split,
    StartBenchLoop, TrainConfig,
};
use rayon::prelude::*;

use super::model::{self, Engine, Item};
use super::source::{self, SourceImage};
use super::state::{LoopState, SERVER_STOPPED_LOOP, Slot, next_created};
use super::{MAX_SEED, invalid, sha256};
use crate::error::{Error, Result};
use crate::label::job::unique_file_name;
use crate::label::{check_name, dataset};
use crate::store::Store;
use crate::util::{claim_dir, fnv1a, rfc3339, slug, unique_id, unix_now};

/// Share of a student's dataset assigned to `val`.
pub const VAL_FRACTION: f32 = 0.1;
/// Most generations of a loop.
pub const MAX_GENERATIONS: u32 = 5;
const PROVENANCE: &str =
    "# made by a FOLO self-improvement loop: the teacher's labels of the pool, no true label";
/// Fewest pool images a teacher must keep a box on for a student to train on them.
pub const MIN_LABELED_IMAGES: usize = 10;
const POLL: Duration = Duration::from_millis(20);

pub struct Checked {
    pub config: StartBenchLoop,
    pub teacher: Model,
    pub pool: Vec<SourceImage>,
    pub excluded: u64,
}

pub struct LoopJob {
    pub slot: Arc<Slot>,
    pub id: String,
    pub engine: Arc<Engine>,
    pub store: Weak<dyn Store>,
    pub cancel: Arc<AtomicBool>,
    pub checked: Checked,
    pub datasets: PathBuf,
}

enum Ended {
    Done(BenchLoopVerdict),
    Stopped,
}

struct Graded {
    model: Model,
    map50_95: f32,
    ci95: [f32; 2],
    threshold: Option<f32>,
}

pub fn run(job: LoopJob) {
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drive(&job)));
    let closing = job.engine.closing.load(Ordering::SeqCst);
    job.slot.update_loop(&job.id, |lp| {
        (lp.phase, lp.finished) = (None, Some(rfc3339(unix_now())));
        let stopped = lp.status == BenchLoopStatus::Stopping || job.cancelled();
        match ran {
            _ if closing && lp.status == BenchLoopStatus::Stopping => lp.status = BenchLoopStatus::Stopped,
            _ if closing => {
                (lp.status, lp.error) = (BenchLoopStatus::Failed, Some(SERVER_STOPPED_LOOP.into()));
                lp.hint = Some("its finished generations are kept; start a new loop to run the rest".into());
            }
            Ok(Ok(Ended::Done(_))) if stopped => lp.status = BenchLoopStatus::Stopped,
            Ok(Ok(Ended::Done(v))) => (lp.status, lp.verdict) = (BenchLoopStatus::Done, Some(v)),
            Ok(Ok(Ended::Stopped)) => lp.status = BenchLoopStatus::Stopped,
            Ok(Err(e)) => {
                (lp.status, lp.error, lp.hint) = (BenchLoopStatus::Failed, Some(e.body.message), e.body.hint);
            }
            Err(_) => {
                lp.status = BenchLoopStatus::Failed;
                lp.error = Some("the loop stopped on an internal error (see the server log)".into());
            }
        }
    });
}

fn failed(message: impl Into<String>) -> Error {
    Error::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", message)
}

pub fn check(store: &dyn Store, slot: &Slot, req: StartBenchLoop) -> Result<Checked> {
    let gens = req.generations.unwrap_or(1);
    if !(1..=MAX_GENERATIONS).contains(&gens) {
        return Err(invalid(format!("generations must be in 1..={MAX_GENERATIONS}")));
    }
    if let Some(c) = req.min_confidence.filter(|c| !(0.0..=1.0).contains(c)) {
        return Err(invalid(format!("min_confidence must be in 0..=1, got {c}")));
    }
    let s = &req.student;
    if s.seed > MAX_SEED {
        return Err(invalid(format!("student.seed must be at most {MAX_SEED} (2^53 - 1), got {}", s.seed)));
    }
    if let Some(a) = s.arch.as_deref().filter(|a| folo_api::Arch::parse(a).is_none()) {
        return Err(invalid(format!("student.arch '{a}' is not an architecture (folo-n, folo-s, ...)")));
    }
    if s.epochs == Some(0) {
        return Err(invalid("student.epochs must be at least 1"));
    }
    if let Some(i) = s.imgsz.filter(|i| !i.is_multiple_of(32) || !(32..=4096).contains(i)) {
        return Err(invalid(format!("student.imgsz must be a multiple of 32 in 32..=4096, got {i}")));
    }
    let teacher = store.get_model(&req.teacher)?;
    let (classes, sizes, hashes) = {
        let f = &slot.live()?.file;
        (
            f.classes.clone(),
            f.images.iter().map(|i| i.bytes).collect::<HashSet<_>>(),
            f.images.iter().map(|i| i.sha256.clone()).collect::<HashSet<_>>(),
        )
    };
    let same = teacher.classes.len() == classes.len()
        && teacher
            .classes
            .iter()
            .zip(&classes)
            .all(|(a, b)| a.trim().to_lowercase() == b.trim().to_lowercase());
    if !same {
        let msg = format!(
            "the teacher's classes {:?} are not the benchmark's {:?} (same names, same order): its labels are written by class index",
            teacher.classes, classes
        );
        return Err(invalid(msg).hint("a loop's teacher is a model trained on the benchmark's classes"));
    }
    let name = match req.name.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => check_name(n)?,
        None => format!("{} loop", teacher.name),
    };
    let student = BenchStudent {
        arch: Some(s.arch.clone().unwrap_or_else(|| teacher.arch.as_str().to_string())),
        epochs: Some(s.epochs.unwrap_or(30)),
        imgsz: Some(s.imgsz.unwrap_or(teacher.imgsz)),
        batch: s.batch,
        device: Some(s.device.clone().unwrap_or_else(|| "auto".into())),
        weights: s.weights.clone(),
        seed: s.seed,
    };
    store.check_run(&student_config(&student, &teacher, "", String::new()))?;
    let pool = source::gather(store, &req.pool, Split::Train, false)?;
    let total = pool.images.len();
    let keep: Vec<bool> = pool
        .images
        .par_iter()
        .map(|im| {
            let len = std::fs::metadata(&im.path).map(|m| m.len()).unwrap_or(u64::MAX);
            !sizes.contains(&len)
                || std::fs::read(&im.path).map(|b| !hashes.contains(&sha256(&b))).unwrap_or(true)
        })
        .collect();
    let images: Vec<_> = pool.images.into_iter().zip(keep).filter_map(|(im, k)| k.then_some(im)).collect();
    let excluded = (total - images.len()) as u64;
    if images.is_empty() {
        let why = if total == 0 {
            format!("the pool ('{}') has no images", pool.name)
        } else {
            format!("every image of the pool ('{}') is in the benchmark", pool.name)
        };
        let hint = "a pool is the images the teacher labels for its student: pick images the benchmark does not have";
        return Err(source::empty(why, hint));
    }
    let pool_source = match req.pool {
        BenchSource::Dataset { dataset_id, .. } => BenchSource::Dataset { dataset_id, split: pool.split },
        other => other,
    };
    let config = StartBenchLoop {
        name: Some(name),
        teacher: teacher.id.clone(),
        pool: pool_source,
        generations: Some(gens),
        min_confidence: req.min_confidence,
        student,
    };
    Ok(Checked { config, teacher, pool: images, excluded })
}

pub fn begin(slot: &Slot, checked: &Checked) -> Result<(BenchLoop, Arc<AtomicBool>)> {
    let cancel = Arc::new(AtomicBool::new(false));
    let mut state = slot.live()?;
    let name = checked.config.name.clone().unwrap_or_default();
    let id = unique_id("bl", fnv1a(name.as_bytes()) ^ unix_now().to_bits(), |l| {
        state.loops.iter().any(|x| x.lp.id == l)
    });
    let created = next_created(state.loops.iter().map(|l| l.lp.created.as_str()));
    let lp = BenchLoop {
        id,
        bench_id: slot.id.clone(),
        name,
        status: BenchLoopStatus::Running,
        phase: Some(BenchLoopPhase::Benchmarking),
        created,
        finished: None,
        config: checked.config.clone(),
        generations: Vec::new(),
        verdict: None,
        error: None,
        hint: None,
    };
    slot.save_loop(&state, &lp)?;
    state.loops.push(LoopState { lp: lp.clone(), cancel: cancel.clone() });
    slot.emit(BenchEvent::Loop(Box::new(lp.clone())));
    slot.emit_bench(&state);
    Ok((lp, cancel))
}

fn student_config(student: &BenchStudent, teacher: &Model, dataset: &str, name: String) -> TrainConfig {
    let mut c: TrainConfig =
        serde_json::from_value(serde_json::json!({ "dataset_id": dataset })).expect("config");
    c.name = name;
    c.arch = student.arch.as_deref().and_then(folo_api::Arch::parse).unwrap_or(teacher.arch);
    c.epochs = student.epochs.unwrap_or(30);
    c.imgsz = student.imgsz.unwrap_or(teacher.imgsz);
    if let Some(b) = student.batch {
        c.batch = b;
    }
    c.device = student.device.clone().unwrap_or_else(|| "auto".into());
    c.weights = student.weights.clone();
    c.seed = student.seed;
    c
}

/// Verdict comparing the last generation's mAP@0.5:0.95 to the first teacher's 95% CI.
pub fn verdict(last: f32, ci: [f32; 2]) -> BenchLoopVerdict {
    if last > ci[1] {
        BenchLoopVerdict::Improved
    } else if last < ci[0] {
        BenchLoopVerdict::Regressed
    } else {
        BenchLoopVerdict::Held
    }
}

/// Confidence threshold used to label the pool (`min_confidence`, else teacher's self-labeling threshold).
pub fn label_threshold(min_confidence: Option<f32>, threshold: Option<f32>, teacher: &str) -> Result<f32> {
    min_confidence.or(threshold).ok_or_else(|| {
        let min = folo_bench::score::MIN_LABELS;
        let msg = format!("'{teacher}' never reaches 90% precision on at least {min} labels on this benchmark, so there is no confidence to label the pool from");
        let hint = "set min_confidence: its entry's self-labeling chart shows what each confidence costs in precision and coverage";
        invalid(msg).hint(hint)
    })
}

impl LoopJob {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    fn store(&self) -> Result<Arc<dyn Store>> {
        self.store.upgrade().ok_or_else(|| failed(SERVER_STOPPED_LOOP))
    }
    fn name(&self) -> &str {
        self.checked.config.name.as_deref().unwrap_or("loop")
    }
    fn phase(&self, p: BenchLoopPhase) {
        self.slot.update_loop(&self.id, |lp| lp.phase = Some(p));
    }

    fn generation(&self, g: u32, change: impl FnOnce(&mut BenchGeneration)) {
        self.slot.update_loop(&self.id, |lp| {
            if let Some(row) = lp.generations.iter_mut().find(|x| x.generation == g) {
                change(row);
            }
        });
    }

    fn start_generation(&self, g: u32, model: Option<&Model>) {
        self.slot.update_loop(&self.id, |lp| {
            lp.generations.push(BenchGeneration {
                generation: g,
                labels: None,
                run_id: None,
                model_id: model.map(|m| m.id.clone()),
                model_name: model.map(|m| m.name.clone()),
                entry_id: None,
                score: None,
                map50_95: None,
                ci95: None,
            });
        });
    }
}

fn poll_until<T>(
    job: &LoopJob,
    mut step: impl FnMut(bool) -> Result<Option<Option<T>>>,
    mut stop: impl FnMut() -> Result<()>,
) -> Result<Option<T>> {
    let mut stopping = false;
    loop {
        if let Some(done) = step(stopping)? {
            return Ok(done);
        }
        if job.cancelled() {
            if !stopping {
                stop()?;
                stopping = true;
            }
            if job.engine.closing.load(Ordering::SeqCst) {
                return Ok(None);
            }
        }
        std::thread::sleep(POLL);
    }
}

fn drive(job: &LoopJob) -> Result<Ended> {
    job.start_generation(0, Some(&job.checked.teacher));
    let Some(mut teacher) = graded(job, 0, &job.checked.teacher)? else { return Ok(Ended::Stopped) };
    let first_ci = teacher.ci95;
    for g in 1..=job.checked.config.generations.unwrap_or(1) {
        job.start_generation(g, None);
        let Some(dataset) = teach(job, g, &teacher)? else { return Ok(Ended::Stopped) };
        let Some(student) = train(job, g, &dataset)? else { return Ok(Ended::Stopped) };
        job.generation(g, |r| {
            (r.model_id, r.model_name) = (Some(student.id.clone()), Some(student.name.clone()));
        });
        let Some(next) = graded(job, g, &student)? else { return Ok(Ended::Stopped) };
        teacher = next;
    }
    Ok(Ended::Done(verdict(teacher.map50_95, first_ci)))
}

fn graded(job: &LoopJob, g: u32, m: &Model) -> Result<Option<Graded>> {
    job.phase(BenchLoopPhase::Benchmarking);
    let reuse = {
        let st = job.slot.lock();
        let (images, planned) = (st.file.images.len() as u64, !st.file.plan.conditions.is_empty());
        st.entries
            .iter()
            .rev()
            .map(|e| &e.entry)
            .find(|e| {
                e.status == BenchEntryStatus::Done
                    && e.fingerprint == st.fingerprint
                    && e.images == images
                    && (e.conditions || !planned)
                    && matches!(&e.contestant, folo_api::BenchContestant::Model { model_id, .. } if *model_id == m.id)
            })
            .map(|e| e.id.clone())
    };
    let entry_id = match reuse {
        Some(id) => id,
        None if job.cancelled() => return Ok(None),
        None => {
            let classes = job.slot.lock().file.classes.clone();
            let resolved = model::resolve(m, &classes)?;
            super::enqueue_model(&job.engine, &job.slot, resolved, None, None, true, None)?.id
        }
    };
    job.generation(g, |r| r.entry_id = Some(entry_id.clone()));
    let poll = |stopping: bool| -> Result<Option<Option<Graded>>> {
        let entry = job
            .slot
            .lock()
            .entry(&entry_id)
            .map(|e| e.entry.clone())
            .map_err(|_| failed(format!("entry '{entry_id}' of the loop was deleted")))?;
        match entry.status {
            BenchEntryStatus::Done => {
                let res = job
                    .slot
                    .read_entry(&entry_id)?
                    .result
                    .ok_or_else(|| failed(format!("entry '{entry_id}' has no result")))?;
                let gr = Graded {
                    model: m.clone(),
                    map50_95: res.accuracy.map50_95,
                    ci95: res.accuracy.ci95,
                    threshold: res.self_labeling.threshold,
                };
                job.generation(g, |r| {
                    (r.score, r.map50_95, r.ci95) =
                        (entry.score.as_ref().map(|s| s.total), Some(gr.map50_95), Some(gr.ci95));
                });
                Ok(Some(Some(gr)))
            }
            BenchEntryStatus::Failed => {
                let msg = format!(
                    "the benchmark entry of model '{}' ({entry_id}) failed: {}",
                    m.id,
                    entry.error.unwrap_or_default()
                );
                Err(failed(msg).hint("see the entry; start a new loop once it can run"))
            }
            BenchEntryStatus::Stopped if stopping || job.cancelled() => Ok(Some(None)),
            BenchEntryStatus::Stopped => {
                Err(failed(format!("the benchmark entry of model '{}' ({entry_id}) was stopped", m.id)))
            }
            _ => Ok(None),
        }
    };
    poll_until(job, poll, || match super::stop_entry_in(&job.engine, &job.slot, &entry_id) {
        Ok(_) => Ok(()),
        Err(e) if e.body.code == "bench_entry_not_active" => Ok(()),
        Err(e) => Err(e),
    })
}

fn teach(job: &LoopJob, g: u32, teacher: &Graded) -> Result<Option<String>> {
    job.phase(BenchLoopPhase::Labeling);
    let threshold =
        label_threshold(job.checked.config.min_confidence, teacher.threshold, &teacher.model.name)?;
    let classes = job.slot.lock().file.classes.clone();
    let path = teacher
        .model
        .path
        .as_deref()
        .ok_or_else(|| failed(format!("model '{}' has no file", teacher.model.id)))?;
    let pool = &job.checked.pool;
    let items: Vec<Item> = pool
        .iter()
        .enumerate()
        .map(|(i, im)| Item { id: format!("pool-{i}"), path: im.path.clone(), boxes: Vec::new() })
        .collect();
    let Some(labels) = model::label_pool(
        &job.engine,
        std::path::Path::new(path),
        classes.len(),
        &items,
        threshold,
        &job.cancel,
        |_| {},
    )?
    else {
        return Ok(None);
    };
    let labels: Vec<_> = labels
        .iter()
        .zip(pool)
        .map(|(l, im)| source::clip_truth(l, classes.len(), (im.width, im.height)))
        .collect();
    let boxes: usize = labels.iter().map(Vec::len).sum();
    let kept: Vec<_> = pool.iter().zip(&labels).filter(|(_, b)| !b.is_empty()).collect();
    if kept.len() < MIN_LABELED_IMAGES {
        let noun = if boxes == 1 { "box" } else { "boxes" };
        let msg = format!(
            "the teacher '{}' kept {boxes} {noun} on {} of the pool's {} images at confidence {threshold}: too few to train a student on (at least {MIN_LABELED_IMAGES} images)",
            teacher.model.name,
            kept.len(),
            items.len()
        );
        let hint = "a lower min_confidence keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more";
        return Err(source::empty(msg, hint));
    }
    let mut taken = HashSet::new();
    let written: Vec<_> = kept
        .iter()
        .map(|(im, b)| dataset::Item {
            source: im.path.clone(),
            file: unique_file_name(&im.file, &mut taken),
            sha256: None,
            width: im.width,
            height: im.height,
            boxes: (*b).clone(),
        })
        .collect();
    let name = format!("{} gen {g}", job.name());
    let dir = claim_dir(&job.datasets, &slug(&name, "loop"))
        .map_err(|e| failed(format!("creating a folder in {}: {e}", job.datasets.display())))?;
    let seed = job.checked.config.student.seed;
    if let Err(e) = dataset::write(&dir, &classes, &written, VAL_FRACTION, seed, PROVENANCE) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(failed(format!("writing the dataset {}: {e}", dir.display())));
    }
    let reg = RegisterDataset {
        name: Some(name),
        path: dir.to_string_lossy().into_owned(),
        format: DatasetFormat::Yolo,
    };
    let ds = job.store()?.register_dataset(reg).inspect_err(|_| {
        let _ = std::fs::remove_dir_all(&dir);
    })?;
    job.generation(g, |r| {
        r.labels = Some(BenchLabels {
            threshold,
            images: labels.len() as u64,
            labeled_images: kept.len() as u64,
            boxes: boxes as u64,
            excluded: job.checked.excluded,
            dataset_id: ds.id.clone(),
        });
    });
    Ok(Some(ds.id))
}

fn train(job: &LoopJob, g: u32, dataset: &str) -> Result<Option<Model>> {
    if job.cancelled() {
        return Ok(None);
    }
    job.phase(BenchLoopPhase::Training);
    let cfg = student_config(
        &job.checked.config.student,
        &job.checked.teacher,
        dataset,
        format!("{} gen {g}", job.name()),
    );
    let run_id = job.store()?.create_run(cfg)?.id;
    job.generation(g, |r| r.run_id = Some(run_id.clone()));
    let poll = |stopping: bool| -> Result<Option<Option<Model>>> {
        let run = job.store()?.get_run(&run_id)?;
        if run.status.is_active() {
            return Ok(None);
        }
        match run.status {
            RunStatus::Completed => {
                let mid = run.model_id.ok_or_else(|| {
                    failed(format!("the training run '{}' finished without weights", run.id))
                })?;
                Ok(Some(Some(job.store()?.get_model(&mid)?)))
            }
            _ if stopping || job.cancelled() => Ok(Some(None)),
            RunStatus::Stopped => {
                let msg =
                    format!("the training run '{}' of generation {g} was stopped before it finished", run.id);
                Err(failed(msg).hint("a loop's student must train to the end; start a new loop"))
            }
            _ => {
                let msg = format!(
                    "the training run '{}' of generation {g} failed: {}",
                    run.id,
                    run.error.unwrap_or_default()
                );
                Err(failed(msg).hint("GET /api/runs/{id}/logs says why"))
            }
        }
    };
    poll_until(job, poll, || {
        let _ = job.store()?.stop_run(&run_id);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_verdict_is_on_the_first_teachers_interval_bounds_included() {
        for (score, ci, want) in [
            (0.41, [0.30, 0.40], BenchLoopVerdict::Improved),
            (0.40, [0.30, 0.40], BenchLoopVerdict::Held),
            (0.35, [0.30, 0.40], BenchLoopVerdict::Held),
            (0.30, [0.30, 0.40], BenchLoopVerdict::Held),
            (0.2999, [0.30, 0.40], BenchLoopVerdict::Regressed),
            (0.0, [0.0, 0.0], BenchLoopVerdict::Held),
        ] {
            assert_eq!(verdict(score, ci), want);
        }
    }

    #[test]
    fn a_loop_labels_from_min_confidence_else_the_teachers_threshold_never_a_guess() {
        assert_eq!(label_threshold(Some(0.2), Some(0.6), "t").unwrap(), 0.2);
        assert_eq!(label_threshold(None, Some(0.6), "t").unwrap(), 0.6);
        let e = label_threshold(None, None, "folo-n pond").unwrap_err();
        assert!(
            e.body.message.starts_with("'folo-n pond' never reaches 90% precision on at least 10 labels")
        );
        assert!(e.body.hint.unwrap().contains("min_confidence"));
    }
}
