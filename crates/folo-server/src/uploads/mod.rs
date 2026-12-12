//! Upload sessions (`/api/uploads`): chunked streams staged into `<data dir>/uploads/<id>/` with an idle sweeper.
//!
//! Files: `mod.rs`, `fingerprints.rs`, `pipe.rs`, `unpack.rs`, `tests.rs`.

mod fingerprints;
mod pipe;
#[cfg(test)]
mod tests;
mod unpack;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{CreateUpload, DatasetFormat, Upload, UploadKind};

use crate::error::{Error, Result};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use fingerprints::Fingerprints;
pub use fingerprints::Known;
use pipe::{Finish, Unpacker};

/// Largest part a session accepts (`Upload.max_part_bytes`).
pub const MAX_PART_BYTES: usize = 32 * 1024 * 1024;
/// Idle timeout after which a session without a part expires.
pub const UPLOAD_IDLE: Duration = Duration::from_secs(3600);
/// Longest fingerprint accepted.
pub const MAX_FINGERPRINT_CHARS: usize = 128;
const MODEL_FILE: &str = "model.folo";

/// Upload sessions and remembered fingerprints for one data dir.
pub struct Uploads {
    dir: PathBuf,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    idle_ms: AtomicU64,
    known: Fingerprints,
    sweeper: Arc<SweeperGate>,
    sweeper_thread: Mutex<Option<JoinHandle<()>>>,
}

#[derive(Default)]
struct SweeperGate {
    state: Mutex<(bool, u64)>,
    wake: Condvar,
}

impl SweeperGate {
    fn bump(&self, close: bool) {
        let mut st = lock_m(&self.state);
        if close {
            st.0 = true;
        }
        st.1 = st.1.wrapping_add(1);
        self.wake.notify_all();
    }
}

struct DirGuard(Option<PathBuf>);
impl DirGuard {
    fn disarm(mut self) -> PathBuf {
        self.0.take().expect("dir guard already disarmed")
    }
}
impl Drop for DirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            remove_dir(&dir);
        }
    }
}

struct Session {
    id: String,
    kind: UploadKind,
    name: String,
    format: DatasetFormat,
    fingerprint: Option<String>,
    dir: PathBuf,
    state: Mutex<Progress>,
}

struct Progress {
    part: u32,
    received: u64,
    last_len: Option<u64>,
    touched: Instant,
    sink: Option<Sink>,
}

enum Sink {
    Archive(Unpacker),
    File(std::fs::File),
}

/// Completed upload staged on disk for [`crate::RealStore`] to adopt; dropping removes the staging folder.
pub struct Finished {
    session: Arc<Session>,
}

impl Finished {
    /// Upload kind.
    pub fn kind(&self) -> UploadKind {
        self.session.kind
    }
    /// Dataset or model name.
    pub fn name(&self) -> &str {
        &self.session.name
    }
    /// Dataset format (`kind: dataset`).
    pub fn format(&self) -> DatasetFormat {
        self.session.format
    }
    /// Fingerprint the upload started with.
    pub fn fingerprint(&self) -> Option<&str> {
        self.session.fingerprint.as_deref()
    }
    /// Unpacked dataset directory (`kind: dataset`).
    pub fn root(&self) -> &Path {
        &self.session.dir
    }
    /// Uploaded model weights file (`kind: model`).
    pub fn file(&self) -> PathBuf {
        self.session.dir.join(MODEL_FILE)
    }
}

pub(super) fn not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "upload_not_found", format!("upload '{id}' does not exist"))
        .hint("it may have expired (an hour without a part) or been completed; start a new one with POST /api/uploads")
}

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_upload", message).hint(
        "a dataset upload is a tar archive of the dataset's folder: regular files and folders with relative paths, \
         no links or devices",
    )
}

pub(super) fn truncated(message: String) -> Error {
    Error::conflict("upload_conflict", message)
        .hint("send the rest of the stream (GET /api/uploads/{id} names the next part), then complete it")
}

pub(super) fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::io(format!("{what} {}: {e}", path.display()))
}

fn bad_body(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg)
}

fn too_large(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", msg)
}

fn check_field(label: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(bad_body(format!("{label} must not be empty")));
    }
    if value.chars().any(char::is_control) {
        return Err(bad_body(format!("{label} must not contain line breaks or other control characters")));
    }
    Ok(())
}

impl Uploads {
    /// Opens uploads under `data_dir`, cleaning leftover session folders and stale `uploads.json` temp files.
    pub fn open(data_dir: &Path) -> Arc<Uploads> {
        let dir = data_dir.join("uploads");
        if let Err(e) = std::fs::remove_dir_all(&dir)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("removing the leftover uploads in {}: {e}", dir.display());
        }
        let known = Fingerprints::new(data_dir.join("uploads.json"));
        known.cleanup_stale_temps();
        let sweeper = Arc::new(SweeperGate::default());
        let uploads = Arc::new(Uploads {
            dir,
            sessions: Mutex::default(),
            idle_ms: AtomicU64::new(UPLOAD_IDLE.as_millis() as u64),
            known,
            sweeper: sweeper.clone(),
            sweeper_thread: Mutex::default(),
        });
        *uploads.sweeper_thread.lock().unwrap() = spawn_sweeper(Arc::downgrade(&uploads), sweeper);
        uploads
    }

    /// Sets the idle expiry duration (default [`UPLOAD_IDLE`]).
    pub fn set_idle(&self, idle: Duration) {
        self.idle_ms.store(idle.as_millis() as u64, Ordering::Relaxed);
        self.sweeper.bump(false);
    }

    fn idle(&self) -> Duration {
        Duration::from_millis(self.idle_ms.load(Ordering::Relaxed))
    }

    /// Validates `name` and `kind`/`format` (`400 invalid_body`) before checking persisted fingerprints.
    pub fn check_target(req: &CreateUpload) -> Result<()> {
        check_field("name", req.name.trim())?;
        if req.kind != UploadKind::Dataset && req.format != DatasetFormat::Auto {
            return Err(bad_body("format only applies to kind dataset"));
        }
        Ok(())
    }

    /// Validates `req` (`name`, `kind`/`format`, and optional `fingerprint`).
    pub fn check(req: &CreateUpload) -> Result<()> {
        Self::check_target(req)?;
        if let Some(fp) = req.fingerprint.as_deref() {
            check_field("fingerprint", fp)?;
            if fp.chars().count() > MAX_FINGERPRINT_CHARS {
                return Err(bad_body(format!(
                    "fingerprint is longer than {MAX_FINGERPRINT_CHARS} characters"
                )));
            }
        }
        Ok(())
    }

    /// Starts a new upload session for `req`.
    pub fn create(&self, req: &CreateUpload) -> Result<Upload> {
        Uploads::check(req)?;
        std::fs::create_dir_all(&self.dir).map_err(|e| io_error("creating", &self.dir, e))?;
        let mut sessions = lock_m(&self.sessions);
        let seed = fnv1a(req.name.as_bytes()) ^ unix_now().to_bits();
        let id = unique_id("up", seed, |id| sessions.contains_key(id) || self.dir.join(id).exists());
        let dir = self.dir.join(&id);
        std::fs::create_dir(&dir).map_err(|e| io_error("creating", &dir, e))?;
        let guard = DirGuard(Some(dir.clone()));
        let sink = match req.kind {
            UploadKind::Dataset | UploadKind::WorldDataset => Unpacker::start(&id, &dir).map(Sink::Archive),
            UploadKind::Model => {
                let path = dir.join(MODEL_FILE);
                std::fs::File::create(&path).map(Sink::File).map_err(|e| io_error("creating", &path, e))
            }
        }?;
        let session = Arc::new(Session {
            id: id.clone(),
            kind: req.kind,
            name: req.name.trim().to_string(),
            format: req.format,
            fingerprint: req.fingerprint.clone(),
            dir: guard.disarm(),
            state: Mutex::new(Progress {
                part: 0,
                received: 0,
                last_len: None,
                touched: Instant::now(),
                sink: Some(sink),
            }),
        });
        let upload = session.upload(&lock_m(&session.state), self.idle());
        sessions.insert(id, session);
        drop(sessions);
        self.sweeper.bump(false);
        tracing::info!(upload = %upload.id, kind = ?req.kind, name = %upload.name, "upload started");
        Ok(upload)
    }

    /// Returns the API view of session `id`.
    pub fn get(&self, id: &str) -> Result<Upload> {
        self.live(id, |s, st| Ok(s.upload(st, self.idle())))
    }

    /// Receives part `part` (or an idempotent retry of the previous part with matching length).
    pub fn put(&self, id: &str, part: u32, bytes: Bytes) -> Result<Upload> {
        if bytes.len() > MAX_PART_BYTES {
            return Err(too_large(format!(
                "a part holds at most {MAX_PART_BYTES} bytes, this one {}",
                bytes.len()
            ))
            .hint("send the stream in smaller parts: Upload.max_part_bytes is the largest part this server takes"));
        }
        self.live(id, |s, st| {
            let len = bytes.len() as u64;
            if part == st.part {
                let next_part = st
                    .part
                    .checked_add(1)
                    .ok_or_else(|| too_large("upload exceeded the maximum number of parts"))?;
                let next_received = st
                    .received
                    .checked_add(len)
                    .ok_or_else(|| too_large("upload exceeded the maximum total byte count"))?;
                let written = match st.sink.as_mut() {
                    Some(Sink::Archive(u)) => u.pipe().feed(bytes),
                    Some(Sink::File(f)) => {
                        f.write_all(&bytes).map_err(|e| io_error("writing", &s.dir.join(MODEL_FILE), e))
                    }
                    None => Err(not_found(id)),
                };
                if let Err(e) = written {
                    tracing::warn!(upload = %id, "upload dropped at part {part}: {e}");
                    self.drop_session(s, st);
                    return Err(e);
                }
                (st.part, st.received, st.last_len) = (next_part, next_received, Some(len));
            } else if part.checked_add(1) != Some(st.part) || st.last_len != Some(len) {
                return Err(Error::conflict(
                    "upload_conflict",
                    format!("upload '{id}' expects part {}, not part {part} ({len} bytes)", st.part),
                )
                .hint(format!(
                    "send part {} next (GET /api/uploads/{id} says where the stream is)",
                    st.part
                )));
            }
            st.touched = Instant::now();
            Ok(s.upload(st, self.idle()))
        })
    }

    /// Completes session `id` and hands over its staged content.
    pub fn finish(&self, id: &str) -> Result<Finished> {
        self.live(id, |s, st| {
            let ended = match st.sink.as_mut() {
                Some(Sink::Archive(u)) => u.pipe().finish(),
                Some(Sink::File(f)) => match f.sync_all() {
                    Ok(()) => Finish::Done,
                    Err(e) => Finish::Failed(io_error("writing", &s.dir.join(MODEL_FILE), e)),
                },
                None => Finish::Failed(not_found(id)),
            };
            match ended {
                Finish::Done => {
                    st.sink = None;
                    let session = self.forget(s).ok_or_else(|| not_found(id))?;
                    Ok(Finished { session })
                }
                Finish::Incomplete(e) => Err(e),
                Finish::Failed(e) => {
                    self.drop_session(s, st);
                    Err(e)
                }
            }
        })
    }

    /// Aborts session `id` and removes its staging folder.
    pub fn delete(&self, id: &str) -> Result<()> {
        let session = lock_m(&self.sessions).remove(id).ok_or_else(|| not_found(id))?;
        session.close(&mut lock_m(&session.state));
        Ok(())
    }

    /// Stops the sweeper and closes every open session.
    pub fn shutdown(&self) {
        self.stop_sweeper();
        let sessions: Vec<_> = lock_m(&self.sessions).drain().map(|(_, s)| s).collect();
        for s in sessions {
            s.close(&mut lock_m(&s.state));
        }
    }

    fn stop_sweeper(&self) {
        self.sweeper.bump(true);
        let handle = lock_m(&self.sweeper_thread).take();
        if let Some(handle) = handle
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }

    fn expire(&self) {
        let idle = self.idle();
        let sessions: Vec<_> = lock_m(&self.sessions).values().cloned().collect();
        for s in sessions {
            let Ok(mut st) = s.state.try_lock() else { continue };
            if st.sink.is_some() && st.touched.elapsed() >= idle {
                tracing::info!(upload = %s.id, "upload expired");
                self.drop_session(&s, &mut st);
            }
        }
    }

    fn live<T>(&self, id: &str, f: impl FnOnce(&Arc<Session>, &mut Progress) -> Result<T>) -> Result<T> {
        let session = lock_m(&self.sessions).get(id).cloned().ok_or_else(|| not_found(id))?;
        let mut st = lock_m(&session.state);
        if st.sink.is_none() {
            return Err(not_found(id));
        }
        if st.touched.elapsed() >= self.idle() {
            self.drop_session(&session, &mut st);
            return Err(not_found(id));
        }
        f(&session, &mut st)
    }

    fn drop_session(&self, session: &Arc<Session>, st: &mut Progress) {
        session.close(st);
        self.forget(session);
    }

    fn forget(&self, session: &Arc<Session>) -> Option<Arc<Session>> {
        let mut sessions = lock_m(&self.sessions);
        sessions
            .get(&session.id)
            .is_some_and(|s| Arc::ptr_eq(s, session))
            .then(|| sessions.remove(&session.id))?
    }

    /// Looks up a previously finished upload by `(kind, fingerprint)`.
    pub fn known(&self, kind: UploadKind, fingerprint: &str) -> Option<Known> {
        self.known.find(kind, fingerprint)
    }

    /// Persists the adopted id and content validator for `(kind, fingerprint)`.
    pub fn remember(&self, kind: UploadKind, fingerprint: &str, id: &str, content: Option<String>) {
        self.known.write(Known { kind, fingerprint: fingerprint.to_string(), id: id.to_string(), content });
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        self.stop_sweeper();
    }
}

impl Session {
    fn upload(&self, st: &Progress, idle: Duration) -> Upload {
        let left = idle.saturating_sub(st.touched.elapsed());
        Upload {
            id: self.id.clone(),
            kind: self.kind,
            name: self.name.clone(),
            part: st.part,
            received_bytes: st.received,
            max_part_bytes: MAX_PART_BYTES as u64,
            expires: rfc3339(unix_now() + left.as_secs_f64()),
        }
    }

    fn close(&self, st: &mut Progress) {
        st.sink = None;
        remove_dir(&self.dir);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.state.get_mut().unwrap_or_else(|p| p.into_inner()).sink = None;
        remove_dir(&self.dir);
    }
}

fn remove_dir(dir: &Path) {
    if let Err(e) = std::fs::remove_dir_all(dir)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!("removing {}: {e}", dir.display());
    }
}

fn lock_m<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn spawn_sweeper(uploads: Weak<Uploads>, gate: Arc<SweeperGate>) -> Option<JoinHandle<()>> {
    std::thread::Builder::new()
        .name("folo-uploads".into())
        .spawn(move || {
            let mut since = Instant::now();
            let mut st = lock_m(&gate.state);
            loop {
                if st.0 {
                    return;
                }
                let epoch = st.1;
                drop(st);
                let Some(u) = uploads.upgrade() else { return };
                let has_sessions = !lock_m(&u.sessions).is_empty();
                let tick = (u.idle() / 2).clamp(Duration::from_millis(10), Duration::from_secs(60));
                drop(u);

                st = lock_m(&gate.state);
                if st.0 {
                    return;
                }
                if st.1 != epoch {
                    continue;
                }
                if !has_sessions {
                    st = gate.wake.wait(st).unwrap_or_else(|p| p.into_inner());
                    since = Instant::now();
                } else if let Some(left) = tick.checked_sub(since.elapsed()).filter(|d| !d.is_zero()) {
                    st = gate.wake.wait_timeout(st, left).unwrap_or_else(|p| p.into_inner()).0;
                } else {
                    drop(st);
                    let Some(u) = uploads.upgrade() else { return };
                    u.expire();
                    drop(u);
                    since = Instant::now();
                    st = lock_m(&gate.state);
                }
            }
        })
        .map_err(|e| {
            tracing::warn!(
                "could not start the upload sweeper (idle uploads expire when they are next used): {e}"
            );
        })
        .ok()
}
