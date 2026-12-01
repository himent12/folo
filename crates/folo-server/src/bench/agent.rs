//! Agent entries: runs a coding agent on a benchmark's images in parallel on dedicated threads, scoring with
//! confidences when every detection reports one and falling back to unscored grading otherwise.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::{
    BenchContestant, BenchDetection, BenchEntry, BenchEntryStatus, BenchEvent, LabelAgentId, LabelEffort,
    LabelUsage,
};
use folo_bench::score::{self, Sample};
use folo_bench::{Condition, conditions};

use super::entries::{add_entry, entry_images, new_entry};
use super::model::{PROGRESS_EVERY, finish_entry, passes, set_progress};
use super::results;
use super::state::{BenchFile, Slot};
use super::{AGENT_IMAGES, Benches, invalid};
use crate::error::{Error, Result};
use crate::label::agent::{Agent, AgentRequest, BatchError, CALL_TIMEOUT, Event, ask, failure_hint};
use crate::label::{AgentImage, MAX_SOFT_FAILURES, agent_jpeg, agent_jpeg_of, check_model, prompt};
use crate::store::Store;

/// Maximum concurrent agent calls per entry.
pub const PARALLEL: usize = crate::label::DEFAULT_PARALLEL as usize;

/// Maximum failed image answers allowed before the entry fails (2%, at least 1).
pub fn allowed_failures(total: usize) -> usize {
    (total / 50).max(1)
}

pub(super) type ResolvedAgent = (Arc<dyn Agent>, Duration, Option<String>, LabelEffort);

/// Resolves an agent, its transient backoff, and validated `(model, effort)` for entries and plan design.
pub(super) fn resolve_agent(
    store: &dyn Store,
    agent_id: LabelAgentId,
    model: Option<&str>,
    effort: Option<LabelEffort>,
) -> Result<ResolvedAgent> {
    let labeler = store.labeler()?;
    let (agent, backoff) = (labeler.agent(agent_id)?, labeler.transient_backoff());
    let (model, effort) = agent.resolve_request(check_model(model)?, effort).map_err(invalid)?;
    Ok((agent, backoff, model, effort))
}

/// Starts an agent entry on `slot` and spawns its tracked background thread.
#[allow(clippy::too_many_arguments)]
pub(super) fn start(
    benches: &Benches,
    store: &dyn Store,
    slot: &Arc<Slot>,
    agent_id: LabelAgentId,
    model: Option<String>,
    effort: Option<LabelEffort>,
    name: Option<String>,
    max_images: Option<u32>,
    conditions: bool,
    req_id: Option<String>,
) -> Result<BenchEntry> {
    let (agent, backoff, model, effort) = resolve_agent(store, agent_id, model.as_deref(), effort)?;
    let name = name.unwrap_or_else(|| match &model {
        Some(m) => format!("{} ({m})", agent_id.display_name()),
        None => agent_id.display_name().to_string(),
    });
    let mut state = slot.live()?;
    let images = entry_images(max_images, state.file.images.len(), AGENT_IMAGES as usize)?;
    let total = (images * passes(&state.file.plan, conditions).len()) as u64;
    let contestant = BenchContestant::Agent { agent: agent_id, model: model.clone(), effort };
    let mut entry = new_entry(&state, req_id, name, contestant, BenchEntryStatus::Running, images, total)?;
    (entry.conditions, entry.usage) = (conditions, Some(LabelUsage::default()));
    let cancel = Arc::new(AtomicBool::new(false));
    add_entry(slot, &mut state, entry.clone(), cancel.clone(), None, None)?;
    drop(state);
    let job = AgentJob {
        slot: slot.clone(),
        entry: entry.id.clone(),
        agent,
        model,
        effort,
        images,
        conditions,
        cancel,
        backoff,
    };
    let engine = benches.engine.clone();
    let thread = format!("folo-bench-agent-{}", entry.id);
    if let Err(e) = benches.spawn_tracked(thread, move || run(job, &engine.closing)) {
        let err = Error::internal(format!("could not start the entry's thread: {e}"));
        finish_entry(slot, &entry.id, false, Err(err.clone()));
        return Err(err);
    }
    Ok(entry)
}

struct AgentJob {
    slot: Arc<Slot>,
    entry: String,
    agent: Arc<dyn Agent>,
    model: Option<String>,
    effort: LabelEffort,
    images: usize,
    conditions: bool,
    cancel: Arc<AtomicBool>,
    backoff: Duration,
}

struct Unit {
    n: usize,
    pass: usize,
    images: Vec<usize>,
}

struct Run<'a> {
    job: &'a AgentJob,
    file: &'a BenchFile,
    passes: Vec<Option<(Condition, u8)>>,
    schema: serde_json::Value,
    queue: Mutex<VecDeque<Unit>>,
    answers: Mutex<Vec<Vec<Option<Vec<prompt::ScoredBox>>>>>,
    failed: Mutex<(usize, Option<String>)>,
    soft_failures: AtomicU32,
    fatal: Mutex<Option<(String, Option<String>)>>,
    done: Mutex<(u64, Option<Instant>)>,
}

fn run(job: AgentJob, closing: &AtomicBool) {
    let file = job.slot.lock().file.clone();
    let passes = passes(&file.plan, job.conditions);
    let batch = job.agent.default_batch().max(1);
    let mut units = VecDeque::new();
    for pass in 0..passes.len() {
        for chunk in (0..job.images).collect::<Vec<_>>().chunks(batch) {
            units.push_back(Unit { n: units.len() + 1, pass, images: chunk.to_vec() });
        }
    }
    let workers = PARALLEL.clamp(1, units.len().max(1));
    let run = Run {
        job: &job,
        file: &file,
        schema: prompt::bench_reply_schema(&file.classes),
        answers: Mutex::new(vec![vec![None; job.images]; passes.len()]),
        passes,
        queue: Mutex::new(units),
        failed: Mutex::new((0, None)),
        soft_failures: AtomicU32::new(0),
        fatal: Mutex::new(None),
        done: Mutex::new((0, None)),
    };
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        std::thread::scope(|s| {
            (0..workers).for_each(|_| {
                s.spawn(|| run.work());
            })
        });
        run.outcome()
    }));
    let _ = std::fs::remove_dir_all(job.slot.dir.join("tmp").join(&job.entry));
    let outcome = ran.unwrap_or_else(|_| {
        Err(Error::internal("the entry stopped on an internal error (see the server log)"))
    });
    finish_entry(
        &job.slot,
        &job.entry,
        closing.load(Ordering::SeqCst),
        outcome.map(|o| o.map(|g| (g, None))),
    );
}

impl Run<'_> {
    fn cancelled(&self) -> bool {
        self.job.cancel.load(Ordering::Relaxed)
    }

    fn work(&self) {
        while !self.cancelled() {
            let Some(unit) = self.queue.lock().unwrap().pop_front() else { break };
            self.call(unit);
        }
    }

    fn fail(&self, why: String, hint: Option<String>) {
        self.fatal.lock().unwrap().get_or_insert((why, hint));
        self.job.cancel.store(true, Ordering::Relaxed);
    }

    fn soft_failure(&self, why: &str, hint: Option<String>) {
        if self.soft_failures.fetch_add(1, Ordering::Relaxed) + 1 >= MAX_SOFT_FAILURES {
            self.fail(format!("{MAX_SOFT_FAILURES} calls in a row failed; the last one: {why}"), hint);
        }
    }

    fn jpeg(&self, pass: usize, i: usize) -> std::result::Result<AgentImage, String> {
        let im = &self.file.images[i];
        let (path, side) = (self.job.slot.image_path(im), self.job.agent.image_side());
        match self.passes[pass] {
            None => agent_jpeg(&path, side),
            Some((c, s)) => {
                let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
                let seed = conditions::variant_seed(self.file.seed, &im.id, c, s);
                let r = conditions::render(&bytes, c, s, &im.boxes, seed).map_err(|e| e.to_string())?;
                agent_jpeg_of(folo_data::decode(&r.jpeg).map_err(|e| e.to_string())?, side)
            }
        }
    }

    fn call(&self, unit: Unit) {
        let (mut jpegs, mut sizes) =
            (Vec::with_capacity(unit.images.len()), Vec::with_capacity(unit.images.len()));
        for &i in &unit.images {
            match self.jpeg(unit.pass, i) {
                Ok(img) => {
                    let im = &self.file.images[i];
                    sizes.push(prompt::ImageSize { sent: img.size(), file: (im.width, im.height) });
                    jpegs.push(img.jpeg);
                }
                Err(why) => {
                    self.fail(format!("image '{}': {why}", self.file.images[i].id), None);
                    return;
                }
            }
        }
        let scratch = self.job.slot.dir.join("tmp").join(&self.job.entry).join(format!("call-{}", unit.n));
        if let Err(e) = std::fs::create_dir_all(&scratch) {
            self.fail(format!("creating {}: {e}", scratch.display()), None);
            return;
        }
        let sent: Vec<_> = sizes.iter().map(|s| s.sent).collect();
        let text = prompt::user_prompt(&self.file.classes, &self.file.description, "", &sent);
        let req = AgentRequest {
            system: prompt::BENCH_SYSTEM,
            prompt: &text,
            images: &jpegs,
            schema: &self.schema,
            model: self.job.model.as_deref(),
            effort: self.job.effort,
            fast: false,
            scratch: &scratch,
            cancel: &self.job.cancel,
        };
        let (mut usage, agent) = (LabelUsage::default(), &*self.job.agent);
        let read = |t: &str| prompt::parse_scored_reply(t, &self.file.classes, &sizes);
        let on = |ev: Event<'_>| {
            if let Event::Unreadable(why) = ev {
                self.soft_failure(why, agent.hint(why));
            }
        };
        let result = match ask(agent, &req, self.job.backoff, &mut usage, read, on) {
            Ok(labels) => {
                self.soft_failures.store(0, Ordering::Relaxed);
                Some(Ok(labels))
            }
            Err(BatchError::Cancelled) => None,
            Err(BatchError::Timeout) => {
                let why = format!(
                    "{} did not answer within {} s",
                    agent.id().display_name(),
                    CALL_TIMEOUT.as_secs()
                );
                self.soft_failure(&why, agent.hint(&why));
                Some(Err(why))
            }
            Err(BatchError::Transient(f)) => {
                self.soft_failure(&f.shown(), failure_hint(agent, &f));
                Some(Err(f.shown()))
            }
            Err(BatchError::Unreadable(why)) => Some(Err(why)),
            Err(BatchError::Failed(f)) => {
                self.fail(f.shown(), failure_hint(agent, &f));
                None
            }
            Err(BatchError::Unavailable(why)) => {
                let h = agent.hint(&why);
                self.fail(why, h);
                None
            }
        };
        let _ = std::fs::remove_dir_all(&scratch);
        self.settle(&unit, result, &usage);
    }

    fn settle(
        &self,
        unit: &Unit,
        result: Option<std::result::Result<Vec<Option<prompt::ScoredLabels>>, String>>,
        usage: &LabelUsage,
    ) {
        let mut answered = 0u64;
        match result {
            None => {}
            Some(Err(why)) => {
                let mut f = self.failed.lock().unwrap();
                f.0 += unit.images.len();
                f.1.get_or_insert(why);
                answered = unit.images.len() as u64;
            }
            Some(Ok(labels)) => {
                let mut answers = self.answers.lock().unwrap();
                for (&i, labels) in unit.images.iter().zip(labels) {
                    answered += 1;
                    match prompt::scored_image_answer(labels) {
                        Ok(l) => answers[unit.pass][i] = Some(l.boxes),
                        Err(why) => {
                            let mut f = self.failed.lock().unwrap();
                            f.0 += 1;
                            f.1.get_or_insert(why);
                        }
                    }
                }
            }
        }
        let (total_done, emit) = {
            let mut done = self.done.lock().unwrap();
            done.0 += answered;
            let emit = done.1.is_none_or(|t| t.elapsed() >= PROGRESS_EVERY);
            if emit {
                done.1 = Some(Instant::now());
            }
            (done.0, emit)
        };
        let mut st = self.job.slot.lock();
        let Some(e) = st.entry_mut(&self.job.entry) else { return };
        set_progress(&mut e.entry, total_done, self.passes[unit.pass]);
        e.entry.usage.get_or_insert_with(LabelUsage::default).add(usage);
        if emit {
            self.job.slot.emit(BenchEvent::Entry(Box::new(e.entry.clone())));
        }
    }

    fn outcome(&self) -> Result<Option<results::Graded>> {
        if let Some((why, hint)) = self.fatal.lock().unwrap().take() {
            let e = Error::new(axum::http::StatusCode::BAD_GATEWAY, "agent_failed", why);
            return Err(hint.map_or(e.clone(), |h| e.hint(h)));
        }
        if self.cancelled() {
            return Ok(None);
        }
        let total = self.job.images * self.passes.len();
        let (failed, why) = self.failed.lock().unwrap().clone();
        if failed > allowed_failures(total) {
            let msg = format!(
                "{failed} of {total} images got no usable answer from the agent ({}); scoring them as images \
                 where it found nothing would not be honest",
                why.unwrap_or_default()
            );
            return Err(Error::new(axum::http::StatusCode::BAD_GATEWAY, "agent_failed", msg)
                .hint("start the entry again; a smaller max_images costs less to try"));
        }
        let answers = std::mem::take(&mut *self.answers.lock().unwrap());
        let (scored, classes) = (answers_scored(&answers), self.file.classes.len());
        let (mut clean, mut runs) = (Vec::new(), Vec::new());
        for (pass, pass_answers) in self.passes.iter().zip(answers) {
            let samples: Vec<Sample> = pass_answers
                .into_iter()
                .zip(&self.file.images)
                .map(|(dets, im)| {
                    let truths = match pass {
                        None => im.boxes.clone(),
                        Some((c, s)) => conditions::moved_boxes(*c, *s, im.width, im.height, &im.boxes)
                            .expect("planned severities are valid"),
                    };
                    let detections = dets
                        .unwrap_or_default()
                        .into_iter()
                        .map(|b| BenchDetection {
                            class: b.bbox.class,
                            score: if scored { b.confidence.expect("checked above") } else { 1.0 },
                            x1: b.bbox.x1,
                            y1: b.bbox.y1,
                            x2: b.bbox.x2,
                            y2: b.bbox.y2,
                        })
                        .collect();
                    Sample { truths, detections }
                })
                .collect();
            match pass {
                None => clean = samples,
                Some((c, s)) => runs.push((*c, *s, score::map(&samples, classes, scored))),
            }
        }
        let complete = self.job.images == self.file.images.len()
            && (self.job.conditions || self.file.plan.conditions.is_empty());
        Ok(Some(results::grade_file(self.file, self.job.images, scored, complete, &clean, &runs)))
    }
}

fn answers_scored(answers: &[Vec<Option<Vec<prompt::ScoredBox>>>]) -> bool {
    answers.iter().flat_map(|pass| pass.iter().flatten()).flatten().all(|b| b.confidence.is_some())
}

#[cfg(test)]
mod tests {
    use folo_api::BBox;

    use super::*;

    #[test]
    fn a_few_failures_are_allowed() {
        for (total, want) in [(4, 1), (48, 1), (100, 2), (500, 10)] {
            assert_eq!(allowed_failures(total), want);
        }
    }

    #[test]
    fn answers_scored_requires_confidence_on_every_detection() {
        let bx = |c| prompt::ScoredBox {
            bbox: BBox { class: 0, x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0 },
            confidence: c,
        };
        assert!(answers_scored(&[vec![Some(vec![bx(Some(0.9)), bx(Some(0.4))]), Some(vec![])]]));
        assert!(answers_scored(&[vec![Some(vec![]), None]]));
        assert!(!answers_scored(&[vec![Some(vec![bx(None)])]]));
        assert!(!answers_scored(&[
            vec![Some(vec![bx(Some(0.85))])],
            vec![Some(vec![bx(Some(0.7)), bx(None)])]
        ]));
    }
}
