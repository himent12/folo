//! One labeling job: its file on disk (`job.json`), its state in memory and the events it sends.

use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use folo_api::{
    BBox, LabelCounts, LabelEvent, LabelImage, LabelImageProvenance, LabelImageStatus, LabelJob,
    LabelJobStatus, LabelRun, LabelSource, LabelSplitSummary, LabelUsage, LogLevel, LogLine,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use super::BULK_IMAGES;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::store::SseFrame;
use crate::util::{rfc3339, unix_now};

const VERSION: u32 = 1;
const EVENT_BUFFER: usize = 4096;
const LOG_LINES: usize = 2000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dhash: Option<u64>,
    pub width: u32,
    pub height: u32,
    pub status: LabelImageStatus,
    pub boxes: Vec<BBox>,
    pub source: Option<LabelSource>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reviewed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Box<LabelImageProvenance>>,
    /// Cached `64x36` local mean-luminance grid (persisted in `<job>/sigs/<id>.luma` when present).
    #[serde(skip)]
    pub luma_sig: Option<Arc<[u8; super::splits::LUMA_GRID_LEN]>>,
}

impl Record {
    pub fn pending(
        id: String,
        file: String,
        external: Option<PathBuf>,
        hash: Option<u64>,
        sha256: Option<String>,
        (width, height): (u32, u32),
    ) -> Record {
        Record {
            id,
            file,
            external,
            hash,
            sha256,
            dhash: None,
            width,
            height,
            status: LabelImageStatus::Pending,
            boxes: Vec::new(),
            source: None,
            error: None,
            reviewed: false,
            provenance: None,
            luma_sig: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobFile {
    pub version: u32,
    pub id: String,
    pub name: String,
    pub classes: Vec<String>,
    pub instructions: String,
    pub created: String,
    pub next_image: u64,
    pub images: Vec<Record>,
    pub run: Option<LabelRun>,
    pub usage: LabelUsage,
    pub dataset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_export: Option<LabelSplitSummary>,
}

impl JobFile {
    pub fn new(id: String, name: String, classes: Vec<String>, instructions: String) -> JobFile {
        JobFile {
            version: VERSION,
            id,
            name,
            classes,
            instructions,
            created: rfc3339(unix_now()),
            next_image: 1,
            images: Vec::new(),
            run: None,
            usage: LabelUsage::default(),
            dataset_id: None,
            last_export: None,
        }
    }
}

pub struct Active {
    pub stopping: bool,
    pub cancel: Arc<AtomicBool>,
    pub waiting: HashSet<String>,
    pub in_call: HashSet<String>,
    pub thread: Option<std::thread::JoinHandle<()>>,
}

pub struct State {
    pub file: JobFile,
    pub active: Option<Active>,
    logs: VecDeque<LogLine>,
    pub exporting: bool,
    pub deleted: bool,
}

impl State {
    pub fn job(&self) -> LabelJob {
        let mut counts = LabelCounts { images: self.file.images.len() as u64, ..Default::default() };
        for r in &self.file.images {
            match r.status {
                LabelImageStatus::Labeled => {
                    counts.labeled += 1;
                    counts.boxes += r.boxes.len() as u64;
                }
                LabelImageStatus::Failed => counts.failed += 1,
                _ => counts.pending += 1,
            }
        }
        LabelJob {
            id: self.file.id.clone(),
            name: self.file.name.clone(),
            classes: self.file.classes.clone(),
            instructions: self.file.instructions.clone(),
            created: self.file.created.clone(),
            status: match &self.active {
                None => LabelJobStatus::Idle,
                Some(a) if a.stopping => LabelJobStatus::Stopping,
                Some(_) => LabelJobStatus::Running,
            },
            counts,
            run: self.file.run.clone(),
            usage: self.file.usage,
            dataset_id: self.file.dataset_id.clone(),
            last_export: self.file.last_export.clone(),
        }
    }

    pub fn is_waiting(&self, image_id: &str) -> bool {
        self.active.as_ref().is_some_and(|a| a.waiting.contains(image_id))
    }
    pub fn status(&self, r: &Record) -> LabelImageStatus {
        if self.active.as_ref().is_some_and(|a| a.in_call.contains(&r.id)) {
            LabelImageStatus::Labeling
        } else {
            r.status
        }
    }
    pub fn reviewed(&self, r: &Record) -> bool {
        r.reviewed && self.status(r) == LabelImageStatus::Labeled
    }
    pub fn image(&self, r: &Record) -> LabelImage {
        LabelImage {
            id: r.id.clone(),
            file: r.file.clone(),
            width: r.width,
            height: r.height,
            status: self.status(r),
            boxes: r.boxes.clone(),
            source: r.source,
            error: r.error.clone(),
            reviewed: self.reviewed(r),
            provenance: r.provenance.clone(),
        }
    }
    pub fn record(&self, image_id: &str) -> Result<&Record> {
        self.file.images.iter().find(|r| r.id == image_id).ok_or_else(|| Error::not_found("image", image_id))
    }
    pub fn record_mut(&mut self, image_id: &str) -> Option<&mut Record> {
        self.file.images.iter_mut().find(|r| r.id == image_id)
    }

    fn exporting_err(&self, doing: &str) -> Error {
        Error::conflict(
            "label_job_active",
            format!(
                "a dataset is being made from labeling job '{}'; {doing} once it is written",
                self.file.id
            ),
        )
    }

    pub fn check_idle(&self, doing: &str) -> Result<()> {
        if self.active.is_some() {
            return Err(Error::conflict(
                "label_job_active",
                format!("labeling job '{}' has an agent run in progress; {doing} once it ends", self.file.id),
            )
            .hint("POST /api/label/jobs/{id}/stop ends the run"));
        }
        if self.exporting {
            return Err(self.exporting_err(doing));
        }
        Ok(())
    }

    pub fn check_editable(&self, image_id: &str) -> Result<()> {
        if self.exporting {
            return Err(self.exporting_err("change its images"));
        }
        if self.active.as_ref().is_some_and(|a| a.in_call.contains(image_id)) {
            return Err(Error::conflict(
                "label_job_active",
                format!("image '{image_id}' is with the agent right now; change it once that call is done"),
            )
            .hint("the image is `labeling`; POST /api/label/jobs/{id}/stop ends the run"));
        }
        Ok(())
    }

    pub fn claim(&mut self, image_id: &str) -> Result<()> {
        self.check_editable(image_id)?;
        if let Some(active) = self.active.as_mut()
            && active.waiting.remove(image_id)
            && let Some(run) = self.file.run.as_mut()
        {
            run.total = run.total.saturating_sub(1);
        }
        Ok(())
    }

    pub fn logs(&self, limit: usize) -> Vec<LogLine> {
        self.logs.iter().skip(self.logs.len().saturating_sub(limit)).cloned().collect()
    }
}

pub struct Job {
    pub id: String,
    pub dir: PathBuf,
    state: Mutex<State>,
    events: broadcast::Sender<LabelEvent>,
    sse: broadcast::Sender<SseFrame>,
}

impl Job {
    pub fn new(dir: PathBuf, file: JobFile) -> Job {
        let mut lines: VecDeque<LogLine> = std::fs::read_to_string(dir.join("log.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        lines.drain(..lines.len().saturating_sub(LOG_LINES));
        Job {
            id: file.id.clone(),
            dir,
            state: Mutex::new(State { file, active: None, logs: lines, exporting: false, deleted: false }),
            events: broadcast::channel(EVENT_BUFFER).0,
            sse: broadcast::channel(EVENT_BUFFER).0,
        }
    }

    pub fn readable(bytes: &[u8]) -> bool {
        serde_json::from_slice::<JobFile>(bytes).is_ok_and(|f| f.version == VERSION)
    }

    pub fn load(dir: PathBuf) -> Result<Job> {
        let path = dir.join("job.json");
        let mut file: JobFile = read_json(&path)?;
        if file.version != VERSION {
            return Err(Error::internal(format!(
                "reading {}: version {} is not one this server reads",
                path.display(),
                file.version
            )));
        }
        let interrupted = file.run.as_mut().filter(|r| r.finished.is_none()).map(|run| {
            run.finished = Some(rfc3339(unix_now()));
            run.outcome = Some(folo_api::LabelOutcome::Stopped);
        });
        let job = Job::new(dir, file);
        if interrupted.is_some() {
            let mut state = job.lock();
            job.log(
                &mut state,
                LogLevel::Warn,
                "the server stopped during the agent run; start it again to continue",
            );
            job.save(&state)?;
        }
        Ok(job)
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub fn live(&self) -> Result<MutexGuard<'_, State>> {
        let s = self.lock();
        if s.deleted { Err(Error::not_found("label_job", &self.id)) } else { Ok(s) }
    }

    pub fn sweep(&self) {
        let _ = std::fs::remove_dir_all(self.dir.join("tmp"));
        let state = self.lock();
        let uploads: HashSet<&str> =
            state.file.images.iter().filter(|r| r.external.is_none()).map(|r| r.file.as_str()).collect();
        for entry in std::fs::read_dir(self.images_dir()).into_iter().flatten().flatten() {
            if !uploads.contains(entry.file_name().to_string_lossy().as_ref()) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        let sig_names: HashSet<String> = state.file.images.iter().map(|r| format!("{}.luma", r.id)).collect();
        for entry in std::fs::read_dir(self.sigs_dir()).into_iter().flatten().flatten() {
            if !sig_names.contains(entry.file_name().to_string_lossy().as_ref()) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    pub fn image_path(&self, r: &Record) -> PathBuf {
        r.external.clone().unwrap_or_else(|| self.images_dir().join(&r.file))
    }
    pub fn images_dir(&self) -> PathBuf {
        self.dir.join("images")
    }
    pub fn sigs_dir(&self) -> PathBuf {
        self.dir.join("sigs")
    }
    pub fn luma_sig_path(&self, image_id: &str) -> PathBuf {
        self.sigs_dir().join(format!("{image_id}.luma"))
    }
    pub fn save(&self, state: &State) -> Result<()> {
        if state.deleted { Ok(()) } else { write_json(&self.dir.join("job.json"), &state.file) }
    }

    pub fn emit(&self, event: LabelEvent) {
        if self.sse.receiver_count() > 0 {
            let _ = self.sse.send(SseFrame::label(&event));
        }
        if self.events.receiver_count() > 0 {
            let _ = self.events.send(event);
        }
    }
    pub fn emit_images(&self, images: &[LabelImage]) {
        if images.len() > BULK_IMAGES {
            self.emit(LabelEvent::Reload);
        } else {
            for image in images {
                self.emit(LabelEvent::Image(image.clone()));
            }
        }
    }
    pub fn emit_job(&self, state: &State) {
        if self.sse.receiver_count() > 0 || self.events.receiver_count() > 0 {
            self.emit(LabelEvent::Job(Box::new(state.job())));
        }
    }
    pub fn subscribe(&self) -> broadcast::Receiver<LabelEvent> {
        self.events.subscribe()
    }
    pub fn subscribe_sse(&self) -> broadcast::Receiver<SseFrame> {
        self.sse.subscribe()
    }

    pub fn log(&self, state: &mut State, level: LogLevel, message: impl Into<String>) {
        let line = LogLine { t: rfc3339(unix_now()), level, message: message.into() };
        if !state.deleted {
            let res = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.dir.join("log.jsonl"))
                .and_then(|mut f| {
                    writeln!(f, "{}", serde_json::to_string(&line).expect("log lines serialize"))
                });
            if let Err(e) = res {
                tracing::warn!(job = %self.id, "writing the job log: {e}");
            }
        }
        if state.logs.len() == LOG_LINES {
            state.logs.pop_front();
        }
        state.logs.push_back(line.clone());
        self.emit(LabelEvent::Log(line));
    }
}

pub struct Exporting(pub Arc<Job>);

impl Exporting {
    pub fn begin(job: Arc<Job>) -> Result<Exporting> {
        {
            let mut s = job.live()?;
            s.check_idle("make a dataset")?;
            s.exporting = true;
        }
        Ok(Exporting(job))
    }
}

impl Drop for Exporting {
    fn drop(&mut self) {
        self.0.lock().exporting = false;
    }
}

/// Returns a safe, case-insensitive stem-unique file name (stem <= 100 bytes), inserting its stem into `taken`.
pub fn unique_file_name(name: &str, taken: &mut HashSet<String>) -> String {
    let path = Path::new(name.rsplit(['/', '\\']).next().unwrap_or(name));
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("jpg").to_ascii_lowercase();
    let stem: String = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .chars()
        .map(|c| if c.is_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .scan(0, |bytes, c| {
            *bytes += c.len_utf8();
            (*bytes <= 100).then_some(c)
        })
        .collect();
    let stem = match stem.trim_matches('.') {
        "" => "image",
        s => s,
    };
    let (mut candidate, mut n) = (stem.to_string(), 1);
    while !taken.insert(candidate.to_lowercase()) {
        n += 1;
        candidate = format!("{stem}-{n}");
    }
    format!("{candidate}.{ext}")
}

pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let err = |e: &dyn std::fmt::Display| Error::internal(format!("reading {}: {e}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| err(&e))?;
    serde_json::from_slice(&bytes).map_err(|e| err(&e))
}

pub(crate) fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec(value).expect("JSON files serialize");
    write_atomic(path, &bytes).map_err(|e| Error::internal(format!("writing {}: {e}", path.display())))
}

pub fn stem_key(file: &str) -> String {
    Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or(file).to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_stems_counts_and_labeling_view() {
        let mut taken = HashSet::new();
        for (raw, want) in [
            ("C:\\photos\\Cat 1.JPG", "Cat_1.jpg"),
            ("../../cat_1.png", "cat_1-2.png"),
            ("CAT_1.jpeg", "CAT_1-3.jpeg"),
            ("..jpg", "image.jpg"),
            ("…", "_.jpg"),
            ("päron.webp", "päron.webp"),
        ] {
            assert_eq!(unique_file_name(raw, &mut taken), want);
        }
        assert!(
            stem_key("Cat_1-2.png") == "cat_1-2"
                && ["cat_1", "cat_1-2", "cat_1-3"].iter().all(|s| taken.contains(*s))
        );
        let long = format!("{}.jpg", "猫".repeat(300));
        let (a, b) = (unique_file_name(&long, &mut taken), unique_file_name(&long, &mut taken));
        assert!(
            a.starts_with('猫')
                && a.ends_with(".jpg")
                && a.len() <= 255
                && b.ends_with("-2.jpg")
                && b.len() <= 255
        );

        let mut file = JobFile::new("lb_1".into(), "j".into(), vec!["a".into()], String::new());
        let rec = |id: &str, status, boxes: usize| Record {
            status,
            boxes: vec![BBox { class: 0, x1: 0.0, y1: 0.0, x2: 5.0, y2: 5.0 }; boxes],
            ..Record::pending(id.into(), format!("{id}.jpg"), None, None, None, (10, 10))
        };
        file.images = vec![
            rec("1", LabelImageStatus::Pending, 0),
            rec("2", LabelImageStatus::Labeled, 2),
            rec("3", LabelImageStatus::Failed, 5),
            rec("4", LabelImageStatus::Labeled, 1),
        ];
        file.images[1].reviewed = true;
        let mut state = State { file, active: None, logs: VecDeque::new(), exporting: false, deleted: false };
        assert_eq!(state.job().status, LabelJobStatus::Idle);
        assert_eq!(
            state.job().counts,
            LabelCounts { images: 4, pending: 1, labeled: 2, failed: 1, boxes: 3 }
        );
        assert!(state.check_idle("x").is_ok() && state.claim("2").is_ok());

        state.active = Some(Active {
            stopping: false,
            cancel: Arc::new(AtomicBool::new(false)),
            waiting: HashSet::from(["1".into()]),
            in_call: HashSet::from(["2".into()]),
            thread: None,
        });
        assert_eq!(state.job().status, LabelJobStatus::Running);
        let shown = state.image(&state.file.images[1]);
        assert_eq!((shown.status, shown.boxes.len(), shown.reviewed), (LabelImageStatus::Labeling, 2, false));
        assert!(
            state.file.images[1].reviewed
                && state.job().counts.labeled == 2
                && state.check_idle("x").unwrap_err().body.code == "label_job_active"
        );

        let mut exporting = State {
            file: JobFile::new("lb_2".into(), "j".into(), vec![], String::new()),
            active: None,
            logs: VecDeque::new(),
            exporting: true,
            deleted: false,
        };
        assert_eq!(exporting.check_idle("x").unwrap_err().body.code, "label_job_active");
        assert_eq!(exporting.claim("1").unwrap_err().body.code, "label_job_active");
        assert_eq!(state.claim("2").unwrap_err().body.code, "label_job_active");
        assert!(
            state.claim("4").is_ok()
                && state.claim("1").is_ok()
                && state.active.as_ref().unwrap().waiting.is_empty()
        );
        state.active.as_mut().unwrap().stopping = true;
        assert_eq!(state.job().status, LabelJobStatus::Stopping);
    }
}
