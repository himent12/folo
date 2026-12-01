//! An agent run: the images of a job, batch by batch, through an [`Agent`].

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::{LabelEffort, LabelEvent, LabelImageStatus, LabelOutcome, LabelSource, LabelUsage, LogLevel};

use super::agent::{Agent, AgentRequest, BatchError, CALL_TIMEOUT, Event, ask, failure_hint};
use super::dataset::{WriteError, read_verified_image};
use super::job::{Job, State};
use super::prompt::{self, ImageSize, Labels};
use crate::util::{rfc3339, unix_now};

/// Default longest side, in pixels, of an image sent to an agent.
pub const AGENT_IMAGE_SIDE: u32 = 1024;
const JPEG_QUALITY: u8 = 85;
/// Consecutive soft failures (timeouts, unreadable replies, passing faults) before a run stops.
pub const MAX_SOFT_FAILURES: u32 = 3;
/// Pause before retrying a call that failed on a passing fault.
pub const TRANSIENT_BACKOFF: Duration = Duration::from_secs(15);
/// How often a run flushes `job.json` at most.
pub const SAVE_EVERY: Duration = Duration::from_secs(5);
const WATCH: Duration = Duration::from_millis(50);

pub struct Plan {
    pub agent: Arc<dyn Agent>,
    pub model: Option<String>,
    pub effort: LabelEffort,
    pub fast: bool,
    pub note: String,
    pub batches: Vec<Vec<String>>,
    pub parallel: usize,
    pub cancel: Arc<AtomicBool>,
    pub save_every: Duration,
    pub backoff: Duration,
}

enum Outcome {
    Labeled(Labels),
    Failed(String),
    Untouched,
}

#[derive(Default)]
struct Batch {
    ids: Vec<String>,
    sizes: Vec<ImageSize>,
    jpegs: Vec<Vec<u8>>,
}

struct Run<'a> {
    job: &'a Job,
    plan: &'a Plan,
    classes: Vec<String>,
    instructions: String,
    schema: serde_json::Value,
    queue: Mutex<VecDeque<(usize, Vec<String>)>>,
    soft_failures: AtomicU32,
    fatal: Mutex<Option<(String, Option<String>)>>,
    unsaved: AtomicBool,
    noticed: Mutex<Vec<String>>,
}

pub fn run(job: &Job, plan: &Plan) {
    let _closed = CloseOnPanic(job);
    let (classes, instructions) = {
        let s = job.lock();
        (s.file.classes.clone(), s.file.instructions.clone())
    };
    let run = Run {
        job,
        plan,
        schema: prompt::reply_schema(&classes),
        classes,
        instructions,
        queue: Mutex::new(plan.batches.iter().cloned().enumerate().map(|(i, b)| (i + 1, b)).collect()),
        soft_failures: AtomicU32::new(0),
        fatal: Mutex::new(None),
        unsaved: AtomicBool::new(false),
        noticed: Mutex::new(Vec::new()),
    };
    run.notice();
    let workers = plan.parallel.clamp(1, plan.batches.len().max(1));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..workers).map(|_| scope.spawn(|| run.work())).collect();
        let mut saved = Instant::now();
        while workers.iter().any(|w| !w.is_finished()) {
            std::thread::sleep(WATCH);
            if saved.elapsed() >= plan.save_every && run.unsaved.swap(false, Ordering::AcqRel) {
                saved = Instant::now();
                if !run.save(&job.lock()) {
                    run.unsaved.store(true, Ordering::Release);
                }
            }
        }
    });
    run.finish();
}

impl Run<'_> {
    fn agent_name(&self) -> &'static str {
        self.plan.agent.id().display_name()
    }
    fn cancelled(&self) -> bool {
        self.plan.cancel.load(Ordering::Relaxed)
    }

    fn work(&self) {
        while !self.cancelled() {
            let Some((n, ids)) = self.queue.lock().unwrap().pop_front() else { break };
            self.call(n, ids);
        }
    }

    fn notice(&self) {
        let Some(notice) = self.plan.agent.notice() else { return };
        {
            let mut noticed = self.noticed.lock().unwrap();
            if noticed.contains(&notice) {
                return;
            }
            noticed.push(notice.clone());
        }
        let mut state = self.job.lock();
        self.job.log(&mut state, LogLevel::Warn, format!("{}: {notice}", self.agent_name()));
    }

    fn fail(&self, why: String, hint: Option<String>) {
        self.fatal.lock().unwrap().get_or_insert((why, hint));
        self.plan.cancel.store(true, Ordering::Relaxed);
    }

    fn call(&self, n: usize, ids: Vec<String>) {
        let taken: Vec<_> = {
            let mut state = self.job.lock();
            let mut taken = Vec::new();
            for id in ids {
                let Some(active) = state.active.as_mut() else { break };
                if !active.waiting.remove(&id) {
                    continue;
                }
                active.in_call.insert(id.clone());
                let r = state.record(&id).expect("image belongs to run");
                self.job.emit(LabelEvent::Image(state.image(r)));
                taken.push((id, self.job.image_path(r), (r.width, r.height), r.sha256.clone()));
            }
            taken
        };
        if taken.is_empty() {
            return;
        }
        let (mut batch, mut outcomes, side) = (Batch::default(), Vec::new(), self.plan.agent.image_side());
        for (id, path, size, sha256) in taken {
            match agent_jpeg_verified(&path, side, size, sha256.as_deref()) {
                Ok(image) => {
                    batch.ids.push(id);
                    batch.sizes.push(ImageSize { sent: image.size(), file: size });
                    batch.jpegs.push(image.jpeg);
                }
                Err(why) => outcomes.push((id, Outcome::Failed(why))),
            }
        }
        let mut usage = LabelUsage::default();
        if !batch.ids.is_empty() {
            outcomes.extend(self.ask(n, &batch, &mut usage));
        }
        self.settle(n, outcomes, &usage);
    }

    fn ask(&self, n: usize, batch: &Batch, usage: &mut LabelUsage) -> Vec<(String, Outcome)> {
        let untouched = || batch.ids.iter().map(|id| (id.clone(), Outcome::Untouched)).collect();
        let failed =
            |why: &str| batch.ids.iter().map(|id| (id.clone(), Outcome::Failed(why.into()))).collect();
        let scratch = self.job.dir.join("tmp").join(format!("call-{n}"));
        if let Err(e) = std::fs::create_dir_all(&scratch) {
            self.fail(format!("creating {}: {e}", scratch.display()), None);
            return untouched();
        }
        let sent: Vec<(u32, u32)> = batch.sizes.iter().map(|s| s.sent).collect();
        let prompt = prompt::user_prompt(&self.classes, &self.instructions, &self.plan.note, &sent);
        let request = AgentRequest {
            system: prompt::SYSTEM,
            prompt: &prompt,
            images: &batch.jpegs,
            schema: &self.schema,
            model: self.plan.model.as_deref(),
            effort: self.plan.effort,
            fast: self.plan.fast,
            scratch: &scratch,
            cancel: &self.plan.cancel,
        };
        if self.cancelled() {
            let _ = std::fs::remove_dir_all(&scratch);
            return untouched();
        }
        let on = |event: Event<'_>| match event {
            Event::Unreadable(why) => self.soft_failure(why, self.plan.agent.hint(why)),
            Event::Again { why, wait } => {
                let again = wait.map_or_else(
                    || "asking once more".into(),
                    |w| format!("asking again in {} s", w.as_secs()),
                );
                self.job.log(&mut self.job.lock(), LogLevel::Warn, format!("call {n}: {why}; {again}"));
            }
        };
        let answer = ask(
            &*self.plan.agent,
            &request,
            self.plan.backoff,
            usage,
            |t| prompt::parse_reply(t, &self.classes, &batch.sizes),
            on,
        );
        self.notice();
        let outcomes = match answer {
            Ok(labels) => {
                self.soft_failures.store(0, Ordering::Relaxed);
                batch
                    .ids
                    .iter()
                    .zip(labels)
                    .map(|(id, l)| {
                        (id.clone(), prompt::image_answer(l).map_or_else(Outcome::Failed, Outcome::Labeled))
                    })
                    .collect()
            }
            Err(BatchError::Cancelled) => untouched(),
            Err(BatchError::Unreadable(why)) => failed(&why),
            Err(BatchError::Timeout | BatchError::Transient(_)) => {
                let (why, hint) = match answer.unwrap_err() {
                    BatchError::Timeout => {
                        let w = format!(
                            "{} did not answer within {} s",
                            self.agent_name(),
                            CALL_TIMEOUT.as_secs()
                        );
                        let h = self.plan.agent.hint(&w);
                        (w, h)
                    }
                    BatchError::Transient(f) => (f.shown(), failure_hint(&*self.plan.agent, &f)),
                    _ => unreachable!(),
                };
                self.soft_failure(&why, hint);
                failed(&why)
            }
            Err(BatchError::Failed(f)) => {
                self.fail(f.shown(), failure_hint(&*self.plan.agent, &f));
                untouched()
            }
            Err(BatchError::Unavailable(why)) => {
                let hint = self.plan.agent.hint(&why);
                self.fail(why, hint);
                untouched()
            }
        };
        let _ = std::fs::remove_dir_all(&scratch);
        outcomes
    }

    fn soft_failure(&self, why: &str, hint: Option<String>) {
        if self.soft_failures.fetch_add(1, Ordering::Relaxed) + 1 >= MAX_SOFT_FAILURES {
            self.fail(format!("{MAX_SOFT_FAILURES} calls in a row failed; the last one: {why}"), hint);
        }
    }

    fn settle(&self, n: usize, outcomes: Vec<(String, Outcome)>, usage: &LabelUsage) {
        let mut state = self.job.lock();
        let (mut labeled, mut failed, mut boxes, mut dropped, mut failures) =
            (0u64, 0u64, 0usize, 0usize, Vec::new());
        for (id, outcome) in outcomes {
            if let Some(a) = state.active.as_mut() {
                a.in_call.remove(&id);
            }
            let Some(r) = state.record_mut(&id) else { continue };
            match outcome {
                Outcome::Labeled(labels) => {
                    (labeled, boxes, dropped) =
                        (labeled + 1, boxes + labels.boxes.len(), dropped + labels.dropped);
                    (r.boxes, r.status, r.source, r.error, r.reviewed) =
                        (labels.boxes, LabelImageStatus::Labeled, Some(LabelSource::Agent), None, false);
                }
                Outcome::Failed(why) => {
                    failed += 1;
                    if r.status != LabelImageStatus::Labeled {
                        r.status = LabelImageStatus::Failed;
                    }
                    r.error = Some(why.clone());
                    if !failures.contains(&why) {
                        failures.push(why);
                    }
                }
                Outcome::Untouched => {}
            }
            self.job.emit(LabelEvent::Image(
                state.image(state.record(&id).expect("the record was just changed")),
            ));
        }
        state.file.usage.add(usage);
        if let Some(run) = state.file.run.as_mut() {
            run.done += labeled;
            run.failed += failed;
            run.usage.add(usage);
        }
        if usage.calls > 0 {
            self.job.log(
                &mut state,
                LogLevel::Info,
                format!(
                    "call {n}: {labeled} {} labeled, {boxes} {} · {} tokens in, {} out",
                    plural(labeled, "image"),
                    plural(boxes as u64, "box"),
                    usage.input_tokens,
                    usage.output_tokens
                ),
            );
        }
        if dropped > 0 {
            self.job.log(
                &mut state,
                LogLevel::Warn,
                format!(
                    "call {n}: {dropped} {} dropped (a label that is not a class, or a box that is not one)",
                    plural(dropped as u64, "box")
                ),
            );
        }
        for why in failures {
            self.job.log(&mut state, LogLevel::Warn, format!("call {n}: {why}"));
        }
        self.unsaved.store(true, Ordering::Release);
        self.job.emit_job(&state);
    }

    fn save(&self, state: &State) -> bool {
        self.job.save(state).inspect_err(|e| tracing::warn!(job = %self.job.id, "{e}")).is_ok()
    }

    fn finish(&self) {
        let fatal = self.fatal.lock().unwrap().take();
        let _ = std::fs::remove_dir_all(self.job.dir.join("tmp"));
        let mut state = self.job.lock();
        let (error, hint) = fatal.map_or((None, None), |(w, h)| (Some(w), h));
        let outcome = match &error {
            Some(_) => LabelOutcome::Failed,
            None if self.cancelled() => LabelOutcome::Stopped,
            None => LabelOutcome::Completed,
        };
        if let Some((level, msg)) = close_run(&mut state, outcome, error, hint, Some(self.agent_name())) {
            self.job.log(&mut state, level, msg);
            self.save(&state);
            self.job.emit_job(&state);
        }
    }
}

fn close_run(
    state: &mut State,
    outcome: LabelOutcome,
    error: Option<String>,
    hint: Option<String>,
    agent_name: Option<&str>,
) -> Option<(LogLevel, String)> {
    state.active = None;
    let run = state.file.run.as_mut()?;
    if agent_name.is_none() && run.finished.is_some() {
        return None;
    }
    (run.finished, run.outcome, run.error, run.hint) =
        (Some(rfc3339(unix_now())), Some(outcome), error, hint);
    let name = agent_name?;
    let summary = format!(
        "{} of {} {} labeled, {} failed · {} {}, {} tokens in, {} out",
        run.done,
        run.total,
        plural(run.total, "image"),
        run.failed,
        run.usage.calls,
        plural(run.usage.calls, "call"),
        run.usage.input_tokens,
        run.usage.output_tokens
    );
    Some(match (run.outcome, &run.error) {
        (Some(LabelOutcome::Failed), Some(why)) => {
            (LogLevel::Error, format!("{name} stopped: {why} ({summary})"))
        }
        (Some(LabelOutcome::Stopped), _) => (LogLevel::Info, format!("{name} was stopped: {summary}")),
        _ => (LogLevel::Info, format!("{name} is done: {summary}")),
    })
}

struct CloseOnPanic<'a>(&'a Job);

impl Drop for CloseOnPanic<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let mut state = self.0.lock();
        close_run(
            &mut state,
            LabelOutcome::Failed,
            Some("the run stopped on an internal error (see the server log)".into()),
            None,
            None,
        );
        let _ = self.0.save(&state);
        self.0.emit_job(&state);
    }
}

pub(super) fn plural(n: u64, word: &'static str) -> String {
    match (n, word) {
        (1, _) => word.to_string(),
        (_, "box") => "boxes".to_string(),
        _ => format!("{word}s"),
    }
}

/// An image as an agent gets it: the JPEG and its size, which the prompt states and the reply's pixels are of.
pub struct AgentImage {
    /// JPEG-encoded image bytes.
    pub jpeg: Vec<u8>,
    /// Width as sent to the agent.
    pub width: u32,
    /// Height as sent to the agent.
    pub height: u32,
}

impl AgentImage {
    /// `(width, height)` as sent to the agent.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// The image at `path` as an agent gets it: upright, at most `side` pixels on its long side, JPEG.
pub fn agent_jpeg(path: &Path, side: u32) -> Result<AgentImage, String> {
    agent_jpeg_of(folo_data::read_image(path).map_err(|e| e.to_string())?, side)
}

fn agent_jpeg_verified(
    path: &Path,
    side: u32,
    expected_size: (u32, u32),
    expected_sha256: Option<&str>,
) -> Result<AgentImage, String> {
    folo_data::guard::check(path).map_err(|e| e.to_string())?;
    let (_, decoded) =
        read_verified_image(path, "", expected_size, expected_sha256).map_err(|e| match e {
            WriteError::Missing(p) => {
                format!("{}: {}", p.display(), std::io::Error::from(std::io::ErrorKind::NotFound))
            }
            WriteError::Io(e) => format!("{}: {e}", path.display()),
            WriteError::Unreadable { path, reason, .. } => format!("{}: {reason}", path.display()),
            WriteError::DimensionsChanged { path, expected, actual, .. } => {
                format!(
                    "{} changed size on disk: expected {}x{}, found {}x{}",
                    path.display(),
                    expected.0,
                    expected.1,
                    actual.0,
                    actual.1
                )
            }
            WriteError::ContentChanged { path, .. } => {
                format!("{} changed on disk since it was added to the job", path.display())
            }
        })?;
    agent_jpeg_of(decoded, side)
}

/// A decoded image as an agent gets it ([`agent_jpeg`]): at most `side` pixels on its long side, JPEG.
pub fn agent_jpeg_of(image: folo_data::Image, side: u32) -> Result<AgentImage, String> {
    let long = image.width.max(image.height);
    let image = if long > side {
        let scale = f64::from(side) / f64::from(long);
        let s = |v: u32| ((f64::from(v) * scale).round() as u32).max(1);
        folo_data::resize::resize(&image, s(image.width), s(image.height))
    } else {
        image
    };
    let jpeg =
        folo_data::encode(&image, folo_data::ImageFormat::Jpeg(JPEG_QUALITY)).map_err(|e| e.to_string())?;
    Ok(AgentImage { jpeg, width: image.width, height: image.height })
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    #[test]
    fn large_images_are_scaled_down_and_small_ones_kept() {
        let dir = TestDir::new("label-agent-jpeg");
        let (big, small) = (dir.join("big.png"), dir.join("small.png"));
        for (p, w, h) in [(&big, 3000, 1500), (&small, 320, 200)] {
            folo_data::write_image(&folo_data::Image::new(w, h, [9, 9, 9]), p, folo_data::ImageFormat::Png)
                .unwrap();
        }
        let size = |path: &Path, side: u32| {
            let sent = agent_jpeg(path, side).unwrap();
            assert_eq!(&sent.jpeg[..2], &[0xff, 0xd8]);
            let img = folo_data::decode(&sent.jpeg).unwrap();
            assert_eq!((img.width, img.height), sent.size());
            sent.size()
        };
        assert_eq!(
            (size(&big, AGENT_IMAGE_SIDE), size(&big, 768), size(&small, AGENT_IMAGE_SIDE)),
            ((1024, 512), (768, 384), (320, 200))
        );
        assert!(agent_jpeg(&dir.join("missing.png"), AGENT_IMAGE_SIDE).is_err());
    }
}
