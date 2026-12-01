//! The epoch's files written off the training thread: `weights/last.folo`, `best.folo`, and validation samples.

use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use folo_api::RunEvent;
use folo_nn::io::FileContents;

use super::Trainer;
use crate::error::{Error, Result};
use crate::val::ValSample;

#[cfg(test)]
mod tests;

pub(super) struct EpochFiles {
    last: PathBuf,
    best: Option<PathBuf>,
    contents: FileContents,
    samples: (PathBuf, String),
    #[cfg(test)]
    gate: Option<std::sync::Arc<tests::Gate>>,
    #[cfg(test)]
    inline: bool,
}

pub(super) struct PendingWrite {
    thread: WriterThread,
    event: RunEvent,
    last: PathBuf,
    epoch: u32,
}

struct WriterThread {
    handle: Option<JoinHandle<Result<()>>>,
    #[cfg(test)]
    gate: Option<std::sync::Arc<tests::Gate>>,
}

impl WriterThread {
    fn finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }
    fn join(&mut self) -> Result<()> {
        self.handle.take().map_or(Ok(()), |h| {
            h.join().unwrap_or_else(|_| Err(Error::Failed("the checkpoint writer panicked".into())))
        })
    }
}

impl Drop for WriterThread {
    fn drop(&mut self) {
        if self.handle.is_none() {
            return;
        }
        #[cfg(test)]
        if let Some(g) = &self.gate {
            g.dropped();
        }
        let _ = self.join();
    }
}

impl EpochFiles {
    fn write(self) -> Result<()> {
        #[cfg(test)]
        tests::wrote(&self);
        folo_nn::io::safetensors::write_file(&self.last, Some(&self.contents.0), &self.contents.1)?;
        if let Some(best) = &self.best {
            promote_best(&self.last, best)?;
        }
        let (p, text) = &self.samples;
        if let Some(sdir) = p.parent() {
            std::fs::create_dir_all(sdir).map_err(|err| Error::io(sdir, err))?;
        }
        write_atomic(p, |f| std::io::Write::write_all(f, text.as_bytes()))
    }
}

fn promote_best(last: &Path, best: &Path) -> Result<()> {
    #[cfg(not(windows))]
    if let Ok(tmp) = try_hardlink_temp(last, best) {
        if folo_nn::io::rename_over_with(&tmp, best, folo_nn::io::RenameRetry::BRIEF).is_ok() {
            return Ok(());
        }
        let _ = std::fs::remove_file(&tmp);
    }
    write_atomic(best, |f| std::fs::File::open(last).and_then(|mut src| std::io::copy(&mut src, f).map(drop)))
}

#[cfg(not(windows))]
fn try_hardlink_temp(src: &Path, dst: &Path) -> std::io::Result<PathBuf> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = dst.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let (name, pid) = (dst.file_name().and_then(|n| n.to_str()).unwrap_or("best.folo"), std::process::id());
    for _ in 0..8 {
        let tmp = dir.join(format!(".{name}.link-{pid}-{}.tmp", SEQ.fetch_add(1, Ordering::Relaxed)));
        match std::fs::hard_link(src, &tmp) {
            Ok(()) => return Ok(tmp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate unique hardlink temp path",
    ))
}

fn write_atomic(path: &Path, fill: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>) -> Result<()> {
    let (tmp, mut f) = folo_nn::io::safetensors::create_temp_beside(path)?;
    #[cfg_attr(target_arch = "wasm32", allow(clippy::drop_non_drop))]
    let written = fill(&mut f).and_then(|_| f.sync_all()).and_then(|_| {
        drop(f);
        folo_nn::io::rename_over(&tmp, path)
    });
    written.map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        Error::io(path, err)
    })
}

impl Trainer {
    pub(super) fn epoch_files(
        &mut self,
        e: u32,
        improved: bool,
        samples: &[ValSample],
    ) -> Result<Option<EpochFiles>> {
        self.settle_write()?;
        let Some(dir) = &self.opts_dir else { return Ok(None) };
        let (weights, body) = (
            dir.join("weights"),
            serde_json::json!({ "epoch": e + 1, "classes": &self.data.classes, "samples": samples }),
        );
        let samples = (
            dir.join("samples").join(format!("epoch_{:03}.json", e + 1)),
            serde_json::to_string(&body).expect("samples"),
        );
        let last = weights.join("last.folo");
        #[cfg(test)]
        let (inline, gate) = tests::knobs(&last, e + 1);
        Ok(Some(EpochFiles {
            last,
            best: improved.then(|| weights.join("best.folo")),
            contents: self.checkpoint_snapshot()?,
            samples,
            #[cfg(test)]
            gate,
            #[cfg(test)]
            inline,
        }))
    }

    pub(super) fn write_epoch_files(&mut self, files: Option<EpochFiles>, event: RunEvent) -> Result<()> {
        let Some(files) = files else {
            self.emitter.emit(event);
            return Ok(());
        };
        let (last, epoch) = (files.last.clone(), self.epoch);
        #[cfg(test)]
        let (inline, gate) = (files.inline, files.gate.clone());
        #[cfg(not(test))]
        let inline = false;
        let files = std::sync::Arc::new(std::sync::Mutex::new(Some(files)));
        let take = files.clone();
        let spawned = if inline {
            Err(std::io::Error::other("inline"))
        } else {
            std::thread::Builder::new()
                .name("folo-checkpoint-writer".into())
                .spawn(move || take.lock().ok().and_then(|mut f| f.take()).map_or(Ok(()), EpochFiles::write))
        };
        match spawned {
            Ok(handle) => {
                self.emitter.hold();
                let thread = WriterThread {
                    handle: Some(handle),
                    #[cfg(test)]
                    gate,
                };
                self.pending_write = Some(PendingWrite { thread, event, last, epoch });
            }
            Err(_) => {
                if let Some(f) = files.lock().ok().and_then(|mut f| f.take()) {
                    f.write()?;
                }
                self.last_saved = Some((last, epoch));
                self.emitter.emit(event);
            }
        }
        Ok(())
    }

    pub(super) fn poll_write(&mut self) -> Result<()> {
        let Some(p) = &self.pending_write else { return Ok(()) };
        if p.thread.finished() {
            return self.settle_write();
        }
        #[cfg(test)]
        if let Some(g) = &p.thread.gate {
            g.polled();
        }
        Ok(())
    }

    pub(super) fn settle_write(&mut self) -> Result<()> {
        let Some(mut p) = self.pending_write.take() else { return Ok(()) };
        match p.thread.join() {
            Ok(()) => {
                self.last_saved = Some((p.last, p.epoch));
                self.emitter.release(Some(p.event));
                Ok(())
            }
            Err(e) => {
                self.emitter.release_dropping();
                Err(e)
            }
        }
    }
}
