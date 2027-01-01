//! The epoch's files written off the training thread: `weights/last.folo`, `best.folo`,
//! optional rolling `epoch_NNN.folo` weight snapshots, and validation samples.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use folo_api::RunEvent;
use folo_nn::io::FileContents;

use super::Trainer;
use crate::error::{Error, Result};
use crate::val::ValSample;

#[cfg(test)]
pub(super) mod tests;

struct EpochSnapshot {
    path: PathBuf,
    meta: BTreeMap<String, String>,
    keep_last_epochs: u32,
}

pub(super) struct EpochFiles {
    last: PathBuf,
    best: Option<PathBuf>,
    snapshot: Option<EpochSnapshot>,
    sidecar: Option<(PathBuf, super::lora::Sidecar)>,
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
        if let Some((path, sidecar)) = &self.sidecar {
            sidecar.write(path, &self.contents)?;
        }
        if let Some(snap) = self.snapshot {
            let tensors = super::checkpoint::filter_weights_snapshot_tensors(self.contents.1);
            folo_nn::io::safetensors::write_file(&snap.path, Some(&snap.meta), &tensors)?;
            prune_epoch_snapshots(&snap.path, snap.keep_last_epochs)?;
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

pub(super) fn write_atomic(
    path: &Path,
    fill: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> Result<()> {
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

fn parse_epoch_snapshot_name(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("epoch_")?.strip_suffix(".folo")?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then(|| digits.parse().ok()).flatten()
}

fn prune_epoch_snapshots(written_path: &Path, keep_last_epochs: u32) -> Result<()> {
    let keep = keep_last_epochs as usize;
    let Some(dir) = (keep > 0).then(|| written_path.parent()).flatten().filter(|p| !p.as_os_str().is_empty())
    else {
        return Ok(());
    };
    let written_name = written_path.file_name();
    let mut entries: Vec<(u32, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| Error::io(dir, e))? {
        let entry = entry.map_err(|e| Error::io(dir, e))?;
        if entry.file_type().is_ok_and(|t| t.is_file())
            && let Some(ep) = entry.file_name().to_str().and_then(parse_epoch_snapshot_name)
        {
            entries.push((ep, entry.path()));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut remaining = entries.len();
    for (_, path) in entries {
        if remaining <= keep {
            break;
        }
        if path.file_name() == written_name {
            continue;
        }
        match std::fs::remove_file(&path) {
            Ok(()) => remaining -= 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => remaining -= 1,
            Err(e) => return Err(Error::io(&path, e)),
        }
    }
    Ok(())
}

impl Trainer {
    pub(super) fn epoch_files(
        &mut self,
        e: u32,
        improved: bool,
        metrics: &folo_api::ValMetrics,
        samples: &[ValSample],
    ) -> Result<Option<EpochFiles>> {
        self.settle_write()?;
        let Some(dir) = &self.opts_dir else { return Ok(None) };
        let weights = dir.join("weights");
        let body = serde_json::json!({ "epoch": e + 1, "classes": &self.data.classes, "samples": samples });
        let samples = (
            dir.join("samples").join(format!("epoch_{:03}.json", e + 1)),
            serde_json::to_string(&body).expect("samples"),
        );
        let last = weights.join("last.folo");
        let snapshot = (self.cfg.keep_last_epochs > 0)
            .then(|| {
                Ok::<_, Error>(EpochSnapshot {
                    path: weights.join(format!("epoch_{:03}.folo", e + 1)),
                    meta: self.epoch_weights_metadata(e, metrics)?,
                    keep_last_epochs: self.cfg.keep_last_epochs,
                })
            })
            .transpose()?;
        let wants_sidecar = improved && self.cfg.lora_save_adapter && self.lora.is_some();
        let meta = wants_sidecar.then(|| self.epoch_weights_metadata(e, metrics)).transpose()?;
        let sidecar = match (&mut self.lora, meta) {
            (Some(lora), Some(meta)) => {
                Some((weights.join("best.lora.folo"), lora.sidecar(&self.model, meta)?))
            }
            _ => None,
        };
        #[cfg(test)]
        let (inline, gate) = tests::knobs(&last, e + 1);
        Ok(Some(EpochFiles {
            last,
            best: improved.then(|| weights.join("best.folo")),
            snapshot,
            sidecar,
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
