//! Streaming bridge between HTTP upload part requests and a dataset session's tar unpacking thread.

use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use axum::body::Bytes;

use crate::error::{Error, Result};

use super::unpack::unpack;
use super::{lock_m, truncated};

pub(super) enum Finish {
    Done,
    Incomplete(Error),
    Failed(Error),
}

pub(super) struct UnpackGuard {
    pipe: Arc<Pipe>,
    completed: bool,
}

impl UnpackGuard {
    pub(super) fn new(pipe: Arc<Pipe>) -> UnpackGuard {
        UnpackGuard { pipe, completed: false }
    }

    pub(super) fn complete(mut self, outcome: Result<()>) {
        self.completed = true;
        self.finish(outcome);
    }

    fn finish(&self, outcome: Result<()>) {
        let mut f = self.pipe.lock();
        f.reading = None;
        if f.outcome.is_none() {
            f.outcome = Some(outcome);
        }
        self.pipe.changed.notify_all();
    }
}

impl Drop for UnpackGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.finish(Err(Error::internal("upload unpacking thread aborted unexpectedly")));
        }
    }
}

pub(super) struct Unpacker {
    pipe: Arc<Pipe>,
    thread: Option<JoinHandle<()>>,
}

impl Unpacker {
    pub(super) fn start(id: &str, root: &Path) -> Result<Unpacker> {
        let pipe = Arc::new(Pipe::default());
        let (p, root) = (pipe.clone(), root.to_path_buf());
        let thread = std::thread::Builder::new()
            .name(format!("folo-{id}"))
            .spawn(move || {
                let guard = UnpackGuard::new(p.clone());
                guard.complete(unpack(&p, &root));
            })
            .map_err(|e| Error::internal(format!("starting the unpacking thread: {e}")))?;
        Ok(Unpacker { pipe, thread: Some(thread) })
    }

    pub(super) fn pipe(&self) -> &Arc<Pipe> {
        &self.pipe
    }
}

impl Drop for Unpacker {
    fn drop(&mut self) {
        self.pipe.cancel();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[derive(Default)]
pub(super) struct Pipe {
    flow: Mutex<Flow>,
    changed: Condvar,
}

#[derive(Default)]
struct Flow {
    chunk: Option<Bytes>,
    pos: usize,
    closed: bool,
    cancelled: bool,
    reading: Option<String>,
    last: Option<String>,
    ended: bool,
    outcome: Option<Result<()>>,
}

impl Flow {
    fn terminal_err(&self) -> Option<Error> {
        match &self.outcome {
            Some(Err(e)) => Some(e.clone()),
            _ if self.cancelled => Some(Error::internal("the upload was dropped")),
            _ => None,
        }
    }
}

impl Pipe {
    fn lock(&self) -> MutexGuard<'_, Flow> {
        lock_m(&self.flow)
    }

    pub(super) fn feed(&self, bytes: Bytes) -> Result<()> {
        let mut f = self.lock();
        if let Some(e) = f.terminal_err() {
            return Err(e);
        }
        (f.chunk, f.pos) = (Some(bytes), 0);
        self.changed.notify_all();
        while f.chunk.is_some() && f.outcome.is_none() && !f.cancelled {
            f = self.changed.wait(f).unwrap_or_else(|p| p.into_inner());
        }
        f.terminal_err().map_or(Ok(()), Err)
    }

    pub(super) fn finish(&self) -> Finish {
        let mut f = self.lock();
        if let Some(e) = f.terminal_err() {
            return Finish::Failed(e);
        }
        if !f.ended {
            return Finish::Incomplete(truncated(match (&f.reading, &f.last) {
                (Some(file), _) => format!("the stream ends inside {file}"),
                (None, Some(file)) => format!("the stream ends after {file}, before the end of the archive"),
                (None, None) => "the stream ends before the archive's first file".into(),
            }));
        }
        f.closed = true;
        self.changed.notify_all();
        while f.outcome.is_none() {
            f = self.changed.wait(f).unwrap_or_else(|p| p.into_inner());
        }
        match &f.outcome {
            Some(Err(e)) => Finish::Failed(e.clone()),
            _ => Finish::Done,
        }
    }

    pub(super) fn cancel(&self) {
        self.lock().cancelled = true;
        self.changed.notify_all();
    }

    pub(super) fn reading(&self, name: &str) {
        self.lock().reading = Some(name.to_string());
    }

    pub(super) fn read(&self) {
        let mut f = self.lock();
        f.last = f.reading.take();
    }

    pub(super) fn end(&self) {
        self.lock().ended = true;
    }
}

pub(super) struct PipeReader(pub(super) Arc<Pipe>);

impl Read for PipeReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut f = self.0.lock();
        loop {
            if f.cancelled {
                return Err(std::io::Error::other("the upload was dropped"));
            }
            if let Some(chunk) = &f.chunk {
                if f.pos < chunk.len() {
                    let n = buf.len().min(chunk.len() - f.pos);
                    buf[..n].copy_from_slice(&chunk[f.pos..f.pos + n]);
                    f.pos += n;
                    return Ok(n);
                }
                f.chunk = None;
                self.0.changed.notify_all();
            }
            if f.closed {
                return Ok(0);
            }
            f = self.0.changed.wait(f).unwrap_or_else(|p| p.into_inner());
        }
    }
}
