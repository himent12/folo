//! Agent labeling (docs/API.md, *Agent labeling*): unlabeled images, boxes drawn by a coding-agent CLI, and the
//! YOLO dataset made from them.
//!
//! Files: this one holds [`Labeler`]; `job` (`job.json`, state, events), `images` (upload/folder/query/edit/delete),
//! `labeling` (start/stop a run), `run` (batch execution), [`agent`] (`Agent` trait and child runner), [`claude`],
//! [`codex`], [`antigravity`] (agents), `ask` (per-batch retries), `faults` (passing faults and limits), `tree`
//! (process tree cleanup), [`prompt`] (prompts and reply parsing), `validate` (input checks), `splits`
//! (leakage-safe temporal/clip splitting and perceptual deduplication), `export` and `dataset` (YOLO dataset export).

pub mod agent;
pub mod antigravity;
mod ask;
pub mod claude;
pub mod codex;
pub(crate) mod dataset;
mod export;
mod faults;
mod images;
pub(crate) mod job;
mod labeling;
pub mod prompt;
mod run;
mod splits;
mod tree;
mod validate;

pub(crate) use ask::{BatchState, ScratchDir, TimedAsk, agent_failed, ask_once_timed, resolve_agent};
pub use run::{AGENT_IMAGE_SIDE, AgentImage, TRANSIENT_BACKOFF, agent_jpeg, agent_jpeg_of};

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock, Weak};
use std::time::Duration;

use axum::http::StatusCode;
use folo_api::{
    BBox, CreateLabelJob, LabelAgent, LabelEvent, LabelImageProvenance, LabelJob, LabelSplitSummary, LogLine,
    UpdateLabelJob,
};
use tokio::sync::broadcast;

pub use agent::{Agent, AgentError, AgentReply, AgentRequest};
pub use antigravity::Antigravity;
pub use claude::ClaudeCode;
pub use codex::Codex;
pub use images::LabelImageQuery;

use crate::error::{Error, Result};
use crate::index::absolute;
use crate::store::SseFrame;
use crate::util::{fnv1a, unique_id, unix_now};
use job::{Exporting, Job, JobFile};
use validate::check_classes;
pub(crate) use validate::{check_model, check_name, check_text, clip_box};

/// Most images a job holds.
pub const MAX_IMAGES: usize = 10_000;
/// Most classes a job has.
pub const MAX_CLASSES: usize = 80;
/// Longest class name, in characters.
pub const MAX_CLASS_CHARS: usize = 64;
/// Longest job (and dataset) name, in characters.
pub const MAX_NAME_CHARS: usize = 100;
/// Longest instructions, in characters.
pub const MAX_INSTRUCTION_CHARS: usize = 4000;
/// Longest note of a run, in characters.
pub const MAX_NOTE_CHARS: usize = 2000;
/// Longest model name, in characters.
pub const MAX_MODEL_CHARS: usize = 100;
/// Most images in one agent call.
pub const MAX_BATCH: u32 = 16;
/// Most agent calls in flight at once.
pub const MAX_PARALLEL: u32 = 8;
/// Agent calls in flight at once when a run does not say.
pub const DEFAULT_PARALLEL: u32 = 3;
const BULK_IMAGES: usize = 100;

/// An uploaded file: the name the client gave it, its bytes, and optional model proposals / provenance.
pub struct Upload {
    /// File name (folders in it are dropped).
    pub name: String,
    /// The file.
    pub bytes: Vec<u8>,
    /// Optional model-proposed boxes (`Some([])` records an unreviewed empty-frame proposal).
    pub boxes: Option<Vec<BBox>>,
    /// Optional video/model active-learning provenance.
    pub provenance: Option<LabelImageProvenance>,
}

/// A dataset folder [`Labeler::write_dataset`] wrote, to be registered.
pub struct WrittenDataset {
    /// The dataset's name.
    pub name: String,
    /// Its folder.
    pub path: PathBuf,
    /// Split and leakage-audit summary of this export.
    pub summary: LabelSplitSummary,
    export: Exporting,
}

/// The images of a job as [`Labeler::job_images`] hands them out.
pub struct JobImages {
    /// The job's name.
    pub name: String,
    /// Its classes.
    pub classes: Vec<String>,
    /// The images, in the order they were added.
    pub images: Vec<JobImage>,
}

/// One image of [`JobImages`].
pub struct JobImage {
    /// Its file name in the job (stems unique).
    pub file: String,
    /// Where the file is.
    pub path: PathBuf,
    /// SHA-256 hex digest recorded when the image was added (`None` for older jobs).
    pub sha256: Option<String>,
    /// Width after EXIF orientation.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Its boxes when it is labeled, pixel `xyxy`; empty otherwise.
    pub boxes: Vec<BBox>,
}

/// The labeling jobs of a data dir and the agents that can work on them.
pub struct Labeler {
    root: PathBuf,
    thumbs: PathBuf,
    datasets: PathBuf,
    jobs: RwLock<Vec<Arc<Job>>>,
    agents: Vec<Arc<dyn Agent>>,
    save_every: Duration,
    backoff: Duration,
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_body(message)
}

pub(crate) fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::internal(format!("{what} {}: {e}", path.display()))
}

fn folder_path(raw: &str) -> Result<Option<PathBuf>> {
    let p = raw.trim();
    let p = ['"', '\''].iter().find_map(|q| p.strip_prefix(*q)?.strip_suffix(*q)).unwrap_or(p).trim();
    if p.is_empty() {
        return Ok(None);
    }
    if !Path::new(p).is_absolute() {
        let example = if cfg!(windows) { "C:/data/photos" } else { "/data/photos" };
        return Err(invalid(format!("path must be a full path: {p} is relative")).hint(format!(
            "give the full path of a folder (or an image file) on the machine the server runs on, such as {example}"
        )));
    }
    Ok(Some(absolute(Path::new(p))))
}

fn path_not_found(path: &Path) -> Error {
    Error::new(StatusCode::NOT_FOUND, "path_not_found", format!("{} does not exist", path.display()))
        .hint("give a folder (or an image file) on the machine the server runs on")
}

impl Labeler {
    /// Opens the jobs under `data_dir` with the real agents (Claude Code, Codex and Antigravity).
    pub fn open(data_dir: &Path) -> Labeler {
        let root = data_dir.join("label");
        let folders = crate::util::folders_by_id(&root, "job.json", Job::readable);
        let mut jobs: Vec<Arc<Job>> = crate::util::load_first("labeling job", folders, |dir| {
            Job::load(dir.to_path_buf()).map(|job| {
                job.sweep();
                Arc::new(job)
            })
        });
        jobs.sort_by_cached_key(|j| (j.lock().file.created.clone(), j.id.clone()));
        Labeler {
            root,
            thumbs: data_dir.join("cache").join("thumbs"),
            datasets: data_dir.join("datasets"),
            jobs: RwLock::new(jobs),
            agents: vec![Arc::new(ClaudeCode::new()), Arc::new(Codex::new()), Arc::new(Antigravity::new())],
            save_every: run::SAVE_EVERY,
            backoff: run::TRANSIENT_BACKOFF,
        }
    }

    crate::util::delegate_methods! {
        /// Replaces the agents (tests script their own).
        pub fn set_agents(&mut self, agents: Vec<Arc<dyn Agent>>) => { self.agents = agents; };
        /// Changes how often a run writes `job.json` at most (tests shorten it).
        pub fn set_save_every(&mut self, every: Duration) => { self.save_every = every; };
        /// Changes how long a call that failed on a passing fault waits before it is asked again (tests shorten it).
        pub fn set_transient_backoff(&mut self, backoff: Duration) => { self.backoff = backoff; };
        /// How long a call that failed on a passing fault waits before it is asked again.
        pub fn transient_backoff(&self) -> Duration => self.backoff;
        fn job(&self, id: &str) -> Result<Arc<Job>> => self.jobs.read().unwrap().iter().find(|j| j.id == id).cloned().ok_or_else(|| Error::not_found("label_job", id));
        /// `GET /api/label/agents`.
        pub fn agents(&self) -> Vec<LabelAgent> => self.agents.iter().map(|a| a.info()).collect();
        /// How many jobs an agent is working on.
        pub fn running(&self) -> usize => self.jobs.read().unwrap().iter().filter(|j| j.lock().active.is_some()).count();
        /// `GET /api/label/jobs`: newest first.
        pub fn list(&self) -> Vec<LabelJob> => self.jobs.read().unwrap().iter().rev().map(|j| j.lock().job()).collect();
        /// `GET /api/label/jobs/{id}`.
        pub fn get(&self, id: &str) -> Result<LabelJob> => Ok(self.job(id)?.live()?.job());
        /// `GET /api/label/jobs/{id}/logs`: the last `limit` lines, oldest first.
        pub fn logs(&self, id: &str, limit: usize) -> Result<Vec<LogLine>> => Ok(self.job(id)?.live()?.logs(limit));
    }

    /// `POST /api/label/jobs`.
    pub fn create(&self, req: CreateLabelJob) -> Result<LabelJob> {
        let name = check_name(&req.name)?;
        let classes = check_classes(&req.classes)?;
        let instructions = check_text("instructions", &req.instructions, MAX_INSTRUCTION_CHARS)?;
        let folder = req.path.as_deref().map(folder_path).transpose()?.flatten();
        if let Some(folder) = folder.as_ref().filter(|f| !f.exists()) {
            return Err(path_not_found(folder));
        }
        let job = {
            let mut jobs = self.jobs.write().unwrap();
            let id = unique_id("lb", fnv1a(name.as_bytes()) ^ unix_now().to_bits(), |id| {
                jobs.iter().any(|j| j.id == id) || self.root.join(id).exists()
            });
            let dir = self.root.join(&id);
            std::fs::create_dir_all(&dir).map_err(|e| io_error("creating", &dir, e))?;
            let job = Arc::new(Job::new(dir, JobFile::new(id, name, classes, instructions)));
            job.save(&job.lock())?;
            jobs.push(job.clone());
            job
        };
        match folder {
            Some(folder) => Ok(self.add_folder_to(&job, &folder)?.job),
            None => Ok(job.lock().job()),
        }
    }

    /// `PUT /api/label/jobs/{id}`.
    pub fn update(&self, id: &str, req: UpdateLabelJob) -> Result<LabelJob> {
        let name = req.name.as_deref().map(check_name).transpose()?;
        let classes = req.classes.as_deref().map(check_classes).transpose()?;
        let instructions = req
            .instructions
            .as_deref()
            .map(|t| check_text("instructions", t, MAX_INSTRUCTION_CHARS))
            .transpose()?;
        let job = self.job(id)?;
        let mut state = job.live()?;
        state.check_idle("change the job")?;
        if let Some(expect) = req.expect
            && !expect.matches(&state.file.name, &state.file.classes, &state.file.instructions)
        {
            return Err(Error::conflict(
                "label_job_changed",
                "This field changed on the server. Reopen the job to review the latest value.",
            ));
        }
        if let Some(classes) = classes {
            let has_boxes = state.file.images.iter().any(|r| !r.boxes.is_empty());
            if has_boxes && !folo_api::label_classes_keep_indices(&state.file.classes, &classes) {
                return Err(invalid(format!(
                    "the job's boxes refer to its {} classes by position: classes can be renamed and appended, not removed or reordered",
                    state.file.classes.len()
                )));
            }
            state.file.classes = classes;
        }
        if let Some(name) = name {
            state.file.name = name;
        }
        if let Some(instructions) = instructions {
            state.file.instructions = instructions;
        }
        job.save(&state)?;
        job.emit_job(&state);
        Ok(state.job())
    }

    /// `DELETE /api/label/jobs/{id}`: removes the job folder and thumbnails; never external folder images.
    pub fn delete(&self, id: &str) -> Result<()> {
        let job = self.job(id)?;
        {
            let mut state = job.live()?;
            state.check_idle("delete the job")?;
            let file = job.dir.join("job.json");
            if let Err(e) = std::fs::remove_file(&file)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(io_error("removing", &file, e));
            }
            state.deleted = true;
        }
        self.jobs.write().unwrap().retain(|j| j.id != id);
        let _ = std::fs::remove_dir_all(self.thumbs.join(id));
        if let Err(e) = std::fs::remove_dir_all(&job.dir) {
            tracing::warn!("removing {}: {e}", job.dir.display());
        }
        Ok(())
    }

    /// `GET /api/label/jobs/{id}/events`: the job now, and its events from now on.
    pub fn subscribe(&self, id: &str) -> Result<(LabelJob, broadcast::Receiver<LabelEvent>)> {
        let job = self.job(id)?;
        let state = job.live()?;
        Ok((state.job(), job.subscribe()))
    }

    pub(crate) fn subscribe_sse(
        &self,
        id: &str,
    ) -> Result<(SseFrame, broadcast::Receiver<SseFrame>, Weak<Job>)> {
        let job = self.job(id)?;
        let (initial, rx) = {
            let state = job.live()?;
            (state.job(), job.subscribe_sse())
        };
        Ok((SseFrame::label(&LabelEvent::Job(Box::new(initial))), rx, Arc::downgrade(&job)))
    }

    pub(crate) fn resync_sse(job: &Weak<Job>) -> Option<(SseFrame, broadcast::Receiver<SseFrame>)> {
        let job = job.upgrade()?;
        let state = job.lock();
        (!state.deleted)
            .then(|| (SseFrame::label(&LabelEvent::Job(Box::new(state.job()))), job.subscribe_sse()))
    }

    /// Ends every active run (their agent calls are killed) and waits for them to close.
    pub fn shutdown(&self) {
        let jobs = self.jobs.read().unwrap().clone();
        let threads: Vec<_> = jobs
            .iter()
            .filter_map(|job| {
                let mut state = job.lock();
                let active = state.active.as_mut()?;
                active.stopping = true;
                active.cancel.store(true, Ordering::Relaxed);
                active.thread.take()
            })
            .collect();
        for thread in threads {
            let _ = thread.join();
        }
    }
}
