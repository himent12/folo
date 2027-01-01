//! Mirroring worker run history, samples, logs, and periodic checkpoints into the local run folder, and
//! collecting final weights on completion.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use folo_api::{
    CloudPhase, Run, RunEvent, RunLogs, RunMetrics, RunSamples, RunStatus, StatusEvent, TransferProgress,
};
use folo_client::transfer::{self, Control, TransferError};
use folo_client::{Client, encode};
use folo_nn::io::safetensors::Container;
use folo_nn::io::{FORMAT_VERSION, FileKind};

use crate::cloud::state::Outcome;
use crate::cloud::worker;
use crate::runs::{best_from_ckpt, run_model_id};
use crate::util::{rfc3339, unix_now};

use super::{
    COPY_RETRY_EVERY, Copying, DAMAGED_COPY_RETRIES, Exec, Halt, LOG_PAGE, SLOW_STEP, failed, staged_copy,
};

impl Exec {
    pub(super) fn mirror(&mut self, client: &Client, run_id: &str) -> folo_client::Result<Option<Run>> {
        let (id, local, mut started) = (encode(run_id), self.entry.id().to_string(), Instant::now());
        let mut step = |what: &str| {
            let took = std::mem::replace(&mut started, Instant::now()).elapsed();
            if took >= SLOW_STEP {
                tracing::info!(run = %local, "mirroring the worker: {what} took {:.1} s", took.as_secs_f64());
            }
        };
        let run: Run = client.get(&format!("/runs/{id}"))?;
        step("its run");
        self.follow_status(&run);
        // A terminal status is authoritative even when the worker's event history
        // is unavailable. Don't lose both checkpoints while retrying telemetry.
        let terminal = !run.status.is_active();
        let bounded = (terminal && self.swarm_size() > 1)
            .then(|| client.until(Instant::now() + Duration::from_secs(5)));
        if let Err(error) =
            self.mirror_history(bounded.as_ref().unwrap_or(client), run_id, &id, !terminal, step)
        {
            if bounded.is_none() {
                return Err(error);
            }
            self.save();
            self.warn(format!("the worker finished but its final metrics or logs were unavailable ({error}); collecting weights"));
        }
        Ok(terminal.then_some(run))
    }

    fn mirror_history(
        &mut self,
        client: &Client,
        run_id: &str,
        id: &str,
        active: bool,
        mut step: impl FnMut(&str),
    ) -> folo_client::Result<()> {
        let history: RunMetrics = client.get(&format!(
            "/runs/{id}/metrics?after_step={}&after_epoch={}",
            self.private.after_step, self.private.after_epoch
        ))?;
        step("its new steps and epochs");
        let (newest, mut epoch_done) = (history.steps.last().map(|s| s.step), false);
        for ev in worker::in_order(history) {
            if let RunEvent::Epoch(e) = &ev
                && let Err(error) = self.copy_samples(client, id, e.epoch)
            {
                if active || self.swarm_size() == 1 {
                    return Err(error);
                }
                // Preserve the metrics already received even if a final preview
                // exceeds the remaining time for fetching worker history.
                self.warn(format!("could not copy samples from epoch {} ({error})", e.epoch));
            }
            crate::runs::append_line(
                &self.entry.metrics_path(),
                &folo_vision::train::event_record(&ev).to_string(),
            );
            match &ev {
                RunEvent::Step(s) => {
                    self.private.after_step = s.step;
                    if Some(s.step) == newest {
                        self.entry.on_event(&ev);
                    }
                }
                RunEvent::Epoch(e) => {
                    self.private.after_epoch = e.epoch;
                    self.entry.on_event(&ev);
                    epoch_done = true;
                }
                _ => {}
            }
        }
        step("the new epochs' samples");
        loop {
            let logs: RunLogs =
                client.get(&format!("/runs/{id}/logs?after={}&limit={LOG_PAGE}", self.private.after_log))?;
            let n = logs.lines.len();
            for line in logs.lines {
                self.entry.on_event(&RunEvent::Log(line));
            }
            self.private.after_log += n as u64;
            if n < LOG_PAGE {
                break;
            }
        }
        self.save();
        step("its new log lines");
        self.reap_copy();
        let every = self.core.tuning.checkpoint_every;
        let due = self.private.synced.is_none_or(|t| unix_now() - t >= every.as_secs_f64())
            && self.copy_failed.is_none_or(|t| t.elapsed() >= retry_after(self.damaged_copies, every));
        if epoch_done && active && due && self.copying.is_none() {
            self.start_copy(client, run_id);
        }
        Ok(())
    }

    fn start_copy(&mut self, client: &Client, run_id: &str) {
        let weights = self.dir.join("weights");
        let staged = staged_copy(&weights);
        let path = format!("/models/{}/weights", encode(&run_model_id(run_id, true)));
        let cancel = Arc::new(AtomicBool::new(false));
        let (client, core, entry, cancelled, dest) =
            (client.clone(), self.core.clone(), self.entry.clone(), cancel.clone(), staged.clone());
        let copy = move || {
            std::fs::create_dir_all(&weights).map_err(TransferError::Io)?;
            let stop = || cancelled.load(Ordering::SeqCst) || core.halt.is_on() || entry.stop_requested();
            let backoff = transfer::FIRST_BACKOFF.min(core.tuning.poll);
            let mut ctl = Control { progress: &mut |_| {}, stop: &stop, backoff };
            let fetched =
                transfer::download(&client, &path, &dest, &mut ctl).and_then(|_| check_copy(&dest, true));
            if cancelled.load(Ordering::SeqCst) {
                let _ = std::fs::remove_file(&dest);
            }
            fetched
        };
        match std::thread::Builder::new().name(format!("folo-cloud-copy-{}", self.entry.id())).spawn(copy) {
            Ok(thread) => self.copying = Some(Copying { thread: Some(thread), cancel, staged }),
            Err(e) => {
                self.copy_failed = Some(Instant::now());
                tracing::warn!(run = %self.entry.id(), "could not start the checkpoint copy's thread: {e}");
            }
        }
    }

    pub(super) fn reap_copy(&mut self) {
        if !self.copying.as_ref().is_some_and(|c| c.thread.as_ref().is_none_or(|t| t.is_finished())) {
            return;
        }
        let Some(mut copying) = self.copying.take() else { return };
        let fetched = match copying.thread.take().map(|t| t.join()) {
            Some(Ok(fetched)) => fetched,
            Some(Err(_)) => {
                self.copy_failed = Some(Instant::now());
                tracing::error!(run = %self.entry.id(), "the checkpoint copy's thread panicked");
                return;
            }
            None => return,
        };
        let placed = fetched.and_then(|()| {
            folo_nn::io::rename_over(&copying.staged, &self.dir.join("weights").join("last.folo"))
                .map_err(TransferError::Io)
        });
        match placed {
            Ok(()) => {
                (self.copy_failed, self.damaged_copies) = (None, 0);
                self.synced_now();
            }
            Err(TransferError::Stopped) => {}
            Err(TransferError::Failed(e)) if e.code() == "model_not_found" => {}
            Err(e) => {
                self.copy_failed = Some(Instant::now());
                let damaged = is_damaged(&e);
                self.damaged_copies += u32::from(damaged);
                if !damaged || self.damaged_copies == 1 {
                    self.warn(format!("copying weights/last.folo (retried later): {e}"));
                }
            }
        }
    }

    fn synced_now(&mut self) {
        let now = unix_now();
        self.private.synced = Some(now);
        self.save();
        self.entry.update_cloud(|c| c.synced = Some(rfc3339(now)));
        self.info("copied weights/last.folo");
    }

    fn follow_status(&mut self, w: &Run) {
        if w.status == RunStatus::Queued {
            if w.queue_position != self.queued_at
                && let Some(p) = w.queue_position
            {
                self.info(format!("waiting in the worker's training queue (position {p})"));
            }
            self.queued_at = w.queue_position;
            return;
        }
        let local = self.entry.run();
        let size = local.config.compute.as_ref().map_or(1, |c| c.swarm_size);
        let device =
            if size > 1 { format!("{size} Colab GPUs (leader: {})", w.device) } else { w.device.clone() };
        let spe = if w.steps_per_epoch > 0 { w.steps_per_epoch } else { local.steps_per_epoch };
        if (local.device != device || local.steps_per_epoch != spe || local.resolved != w.resolved)
            && w.resolved.is_some()
        {
            self.entry.update(|r| {
                (r.device, r.steps_per_epoch, r.resolved) = (device, spe, w.resolved.clone());
            });
        }
        if local.status == RunStatus::Queued {
            self.entry.on_event(&RunEvent::Status(
                StatusEvent::new(RunStatus::Running, None).with_length(w.epochs, spe),
            ));
        }
    }

    fn copy_samples(&self, client: &Client, id: &str, epoch: u32) -> folo_client::Result<()> {
        let samples = match client.get::<RunSamples>(&format!("/runs/{id}/samples?epoch={epoch}")) {
            Ok(s) => s,
            Err(e) if e.code() == "epoch_not_available" => return Ok(()),
            Err(e) => return Err(e),
        };
        let file = worker::samples_file(&samples, &self.private.classes, self.entry.val_offset());
        let path = self.dir.join("samples").join(format!("epoch_{epoch:03}.json"));
        if let Err(e) = crate::index::write_atomic(&path, file.to_string().as_bytes()) {
            tracing::warn!("writing {}: {e}", path.display());
        }
        Ok(())
    }

    fn copy(
        &mut self,
        client: &Client,
        run_id: &str,
        last: bool,
    ) -> std::result::Result<bool, TransferError> {
        let (file, weights) = (if last { "last.folo" } else { "best.folo" }, self.dir.join("weights"));
        std::fs::create_dir_all(&weights).map_err(TransferError::Io)?;
        let path = format!("/models/{}/weights", encode(&run_model_id(run_id, last)));
        let mut shown = None::<Instant>;
        let mut progress = |p: TransferProgress| self.emit_progress(&mut shown, p, p.total_bytes);
        // Bound all chunks, retries and backoff for this file together. The other
        // checkpoint gets its own full window even if this one cannot be read.
        let deadline =
            (self.swarm_size() > 1).then(|| Instant::now() + self.core.tuning.swarm_checkpoint_timeout);
        let bounded = deadline.map(|limit| client.until(limit));
        let timed_out = || deadline.is_some_and(|limit| Instant::now() >= limit);
        let stop = || self.core.halt.is_on() || timed_out();
        let backoff = transfer::FIRST_BACKOFF.min(self.core.tuning.poll);
        let mut ctl = Control { progress: &mut progress, stop: &stop, backoff };
        let (staged, dest) = (weights.join(format!(".{file}.final.download")), weights.join(file));
        match transfer::download(bounded.as_ref().unwrap_or(client), &path, &staged, &mut ctl)
            .and_then(|_| check_copy(&staged, last))
            .and_then(|()| publish(&staged, &dest, &mut || {}).map_err(TransferError::Io))
        {
            Ok(()) => {}
            // Not fetched again: the instance is paid for until both files are here.
            Err(e) if is_damaged(&e) => {
                let _ = std::fs::remove_file(&staged);
                return Err(e);
            }
            Err(TransferError::Failed(e)) if e.code() == "model_not_found" => return Ok(false),
            Err(_) if timed_out() && !self.core.halt.is_on() => {
                return Err(TransferError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "checkpoint download timed out",
                )));
            }
            Err(e) => return Err(e),
        }
        if last {
            self.synced_now();
        } else {
            self.info(format!("copied weights/{file}"));
        }
        Ok(true)
    }

    pub(super) fn collect(
        &mut self,
        client: &Client,
        run_id: &str,
        end: Option<Run>,
        time_up: bool,
    ) -> std::result::Result<Outcome, Halt> {
        self.reap_copy();
        self.copying = None;
        self.phase(CloudPhase::Collecting, "the run ended on the worker; copying its weights");
        // Followers have no more work. Detach them before marking the ledger so a
        // restarted controller won't mistake an intentional release for manual loss.
        // The reaper can delete them during a slow download. Release also sweeps any
        // pending deletions as soon as collection finishes.
        let followers = std::mem::take(&mut self.private.swarm_instances);
        if !followers.is_empty() {
            self.save();
            for id in followers {
                let _ = self.core.ledger.begin_release(&id);
            }
        }
        // This is our last chance to recover each checkpoint before releasing the
        // runtime. A failed transfer or local rename must not skip the other file.
        let (mut errors, mut copied_last) = (Vec::new(), false);
        // The worker's run names its best model if it has one. After a resume without a better epoch it has none, and
        // then a missing best.folo is no loss.
        let model = end.as_ref().and_then(|r| r.model_id.as_deref());
        for last in [true, false] {
            let file = if last { "last.folo" } else { "best.folo" };
            let had = model.is_some_and(|m| last || m == run_model_id(run_id, false));
            match self.copy(client, run_id, last) {
                Ok(true) => copied_last |= last,
                Ok(false) if had => {
                    errors.push(format!("copying weights/{file}: the worker no longer offers it"));
                }
                Ok(false) => {}
                Err(TransferError::Stopped) => return Err(Halt::LetGo),
                Err(e) => errors.push(format!("copying weights/{file}: {e}")),
            }
        }
        let completed = end.as_ref().filter(|r| r.status == RunStatus::Completed);
        if completed.is_some() && copied_last {
            // A swarm is collected even if its last metrics did not arrive. Without this, the run and its last weights
            // would show the epoch and the metrics that came before.
            self.entry.recover_completed_checkpoint();
        }
        if !errors.is_empty() {
            let message = errors.join("; ");
            // Before asking for the instance's state: the training is complete, so a lost instance changes nothing.
            let instead = completed
                .filter(|_| copied_last)
                .and_then(|r| last_instead_of_best(&self.dir.join("weights"), r.epoch));
            if let Some(instead) = instead {
                self.warn(format!("{message}. {instead}"));
            } else if self.instance_state().is_some_and(|s| s.is_lost()) {
                return Err(self.preempt_or_lost(
                    !time_up && completed.is_some(),
                    format!("{message}; its instance disappeared before final weights were collected"),
                    format!("{message}; its instance is gone, so the weights copied so far stay (resume the run to continue from them)"),
                ));
            } else {
                return Err(failed("cloud_sync_failed", message));
            }
        }
        let outcome = match end {
            Some(r) => Outcome { status: r.status, error: r.error, error_code: r.error_code },
            None => Outcome::plain(RunStatus::Stopped),
        };
        if time_up && outcome.status == RunStatus::Stopped {
            self.info(format!("the time limit of {} ended the run", self.hours()));
        }
        Ok(outcome)
    }
}

/// What the log of a completed run says when only `best.folo` was lost and `last.folo` becomes its model. `None` if
/// `last.folo` is not from `epoch`, the run's last one, or if a `best.folo` from before a resume is there: that one
/// would be the model, although it can be older than the lost one.
fn last_instead_of_best(weights: &Path, epoch: u32) -> Option<String> {
    if weights.join("best.folo").is_file() {
        return None;
    }
    let file = folo_vision::train::open_checkpoint(&weights.join("last.folo")).ok()?;
    let state = file.checkpoint().filter(|c| c.epoch == u64::from(epoch))?;
    let best = match best_from_ckpt(state.best, Some(epoch)) {
        Some(best) if best.epoch == epoch => ", which was also the best one".into(),
        Some(best) => {
            format!(". The best epoch was {}, so the lost weights may have been better", best.epoch)
        }
        None => String::new(),
    };
    Some(format!(
        "The run has no best.folo, so its model is weights/last.folo from its last epoch, {epoch}{best}"
    ))
}

/// Opens a weights file copied from a worker, so that a damaged one never replaces an earlier good copy, and nothing but
/// a checkpoint replaces `last.folo`. An intact file that only this version cannot read passes. It is closed again on
/// return, because Windows does not rename an open file.
fn check_copy(staged: &Path, last: bool) -> std::result::Result<(), TransferError> {
    use std::io::{Error, ErrorKind};
    let what = match folo_vision::train::open_checkpoint(staged) {
        Ok(file) if last && file.checkpoint().is_none() => "the copy has no training state",
        Ok(_) => return Ok(()),
        Err(folo_vision::Error::Nn(folo_nn::Error::Metadata(_))) if is_intact(staged, last) => return Ok(()),
        Err(e) => {
            tracing::debug!("a weights file copied from a worker is damaged: {e}");
            "the copy arrived damaged"
        }
    };
    let why = format!("{what} and was thrown away; an earlier copy, if there is one, stays");
    Err(TransferError::Io(Error::new(ErrorKind::InvalidData, why)))
}

/// Whether a file with metadata that this version refuses is what the worker wrote. Zeros in the step counters, the
/// first tensors, are refused in the same way as a setting of a newer FOLO, so the checksum decides. A file without one
/// counts as intact only if it has a newer format. For `last.folo` it must also say that it is a checkpoint and have
/// its training config.
fn is_intact(path: &Path, last: bool) -> bool {
    let intact = || {
        let header = Container::read_header(path).ok()?;
        let meta = header.metadata.as_ref()?;
        let train = meta.get("folo.train").and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok());
        let train = train.as_ref().and_then(|t| t.as_object());
        if last && (train.is_none() || meta.get("folo.kind")? != FileKind::Checkpoint.as_str()) {
            return None;
        }
        match train.and_then(|t| t.get("data_crc32")?.as_u64()) {
            Some(written) => Some(written == u64::from(header.read_data_crc32(path).ok()?)),
            None => {
                let major = |format: &str| format.split('.').next()?.parse::<u32>().ok();
                Some(major(meta.get("folo.format")?)? > major(FORMAT_VERSION)?)
            }
        }
    };
    intact().unwrap_or(false)
}

fn is_damaged(e: &TransferError) -> bool {
    matches!(e, TransferError::Io(e) if e.kind() == std::io::ErrorKind::InvalidData)
}

/// How long a failed checkpoint copy waits. One that stays damaged is soon fetched no more often than a good one.
fn retry_after(damaged_copies: u32, every: Duration) -> Duration {
    if damaged_copies > DAMAGED_COPY_RETRIES { every } else { COPY_RETRY_EVERY.min(every) }
}

/// Publish a staged mirror file and report retries to the caller.
pub(crate) fn publish(staged: &Path, dest: &Path, retrying: &mut dyn FnMut()) -> std::io::Result<()> {
    let placed = folo_nn::io::rename_over_observed(staged, dest, folo_nn::io::RenameRetry::DEFAULT, retrying);
    if placed.is_err() {
        let _ = std::fs::remove_file(staged);
    }
    placed.map(drop)
}

#[cfg(test)]
mod tests {
    use folo_nn::io::safetensors::Container;
    use folo_test_support::TestDir;
    use serde_json::{Map, Value, json};
    use std::path::PathBuf;
    use std::time::Duration;

    use super::{check_copy, is_damaged, last_instead_of_best, publish, retry_after};
    use crate::runs::tests::write_valid_checkpoint;

    fn staged_pair(name: &str) -> (TestDir, PathBuf, PathBuf) {
        let dir = TestDir::new(name);
        let (staged, dest) = (dir.join(".last.folo.final.download"), dir.join("last.folo"));
        std::fs::write(&staged, b"new").unwrap();
        (dir, staged, dest)
    }

    fn names(dir: &TestDir) -> Vec<String> {
        let mut n: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        n.sort();
        n
    }

    #[test]
    fn a_staged_copy_replaces_the_checkpoint_and_leaves_nothing_behind() {
        let (dir, staged, dest) = staged_pair("cloud-publish");
        std::fs::write(&dest, b"old").unwrap();
        publish(&staged, &dest, &mut || {}).unwrap();
        assert_eq!((std::fs::read(&dest).unwrap(), names(&dir)), (b"new".to_vec(), vec!["last.folo".into()]));
    }

    #[test]
    fn a_staged_copy_that_cannot_be_put_in_place_is_removed() {
        let (dir, staged, dest) = staged_pair("cloud-publish-fail");
        std::fs::create_dir(&dest).unwrap();
        assert!(publish(&staged, &dest, &mut || {}).is_err());
        assert!(dest.is_dir() && names(&dir) == ["last.folo"]);
    }

    fn data_start(file: &[u8]) -> usize {
        8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize
    }

    /// `file` with other metadata and the same tensors.
    fn edited(file: &[u8], edit: impl FnOnce(&mut Map<String, Value>)) -> Vec<u8> {
        let mut header: Value = serde_json::from_slice(&file[8..data_start(file)]).unwrap();
        edit(header["__metadata__"].as_object_mut().unwrap());
        let header = header.to_string();
        [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &file[data_start(file)..]].concat()
    }

    /// `file` with another value in a step counter, its first tensor.
    fn with_another_step(file: &[u8]) -> Vec<u8> {
        let mut file = file.to_vec();
        let start = data_start(&file);
        file[start] ^= 1;
        file
    }

    #[test]
    fn a_damaged_copy_is_refused_and_an_intact_one_of_a_newer_folo_is_not() {
        let (_dir, staged, dest) = staged_pair("cloud-check-copy");
        write_valid_checkpoint(&staged, 2, 1, 0.4);
        let sum = Container::read_header(&staged).unwrap().read_data_crc32(&staged).unwrap();
        let file = std::fs::read(&staged).unwrap();
        let train = |t: Value| edited(&file, |m| m["folo.train"] = t.to_string().into());
        let (bare, good) = (train(json!({ "epochs": 5 })), train(json!({ "epochs": 5, "data_crc32": sum })));
        let setting = edited(&good, |m| {
            let mut config: Value = serde_json::from_str(m["folo.config"].as_str().unwrap()).unwrap();
            config["from_the_future"] = 1.into();
            m["folo.config"] = config.to_string().into();
        });
        let format = |file, format: &str| edited(file, |m| m["folo.format"] = format.into());

        let newer = [format(&good, "99"), format(&bare, "99.1"), setting];
        for (i, whole) in [&good, &bare].into_iter().chain(&newer).enumerate() {
            std::fs::write(&staged, whole).unwrap();
            assert_eq!(folo_nn::io::ModelFile::open(&staged).is_ok(), i < 2);
            check_copy(&staged, true).unwrap();
            publish(&staged, &dest, &mut || panic!("the check still holds the file open")).unwrap();
            assert!(std::fs::read(&dest).unwrap() == *whole);
        }
        let mut refused = Vec::from([&good, &bare, &newer[0], &newer[2]].map(|f| with_another_step(f)));
        refused.extend(["", "x", "0", ".99"].map(|f| format(&bare, f)));
        refused.extend([good[..good.len() / 2].to_vec(), Vec::new()]);
        for damaged in &refused {
            std::fs::write(&staged, damaged).unwrap();
            assert!(is_damaged(&check_copy(&staged, true).unwrap_err()));
        }
    }

    #[test]
    fn weights_without_a_training_state_never_become_last_folo() {
        use folo_nn::io::{FileKind, Metadata, ModelConfig, save_weights};
        let (_dir, staged, _) = staged_pair("cloud-check-kind");
        let config = ModelConfig::new("n", 1).unwrap();
        let meta = Metadata::new(FileKind::Weights, config, vec!["box".into()], 64).unwrap();
        let model = folo_nn::Linear::new(2, 2, true, &mut folo_core::rng::Rng::seed(0));
        save_weights(&staged, &meta, &model).unwrap();
        check_copy(&staged, false).unwrap();
        let refused = check_copy(&staged, true).unwrap_err();
        assert!(is_damaged(&refused) && refused.to_string().contains("no training state"), "{refused}");

        // This version cannot open the same weights in a newer format, nor a file that only calls itself a checkpoint.
        let newer = edited(&std::fs::read(&staged).unwrap(), |m| m["folo.format"] = "99".into());
        let named = edited(&newer, |m| m["folo.kind"] = "checkpoint".into());
        let trained = edited(&newer, |m| m.extend([("folo.train".into(), "{}".into())]));
        for file in [&newer, &named, &trained] {
            std::fs::write(&staged, file).unwrap();
            check_copy(&staged, false).unwrap();
            assert!(is_damaged(&check_copy(&staged, true).unwrap_err()));
        }
    }

    #[test]
    fn last_replaces_a_lost_best_only_from_the_last_epoch_and_without_an_older_best() {
        let dir = TestDir::new("cloud-without-best");
        let (last, best) = (dir.join("last.folo"), dir.join("best.folo"));
        let said = |epoch| last_instead_of_best(dir.path(), epoch);
        assert_eq!(said(3), None);
        write_valid_checkpoint(&last, 3, 0, 0.4);
        let text = said(3).unwrap();
        assert!(text.contains("last epoch, 3. The best epoch was 1, so the lost weights may"), "{text}");
        assert_eq!((said(2), said(4)), (None, None));
        std::fs::write(&best, b"older").unwrap();
        assert_eq!(said(3), None);
        std::fs::remove_file(&best).unwrap();
        write_valid_checkpoint(&last, 3, 2, 0.4);
        assert!(said(3).unwrap().ends_with("last epoch, 3, which was also the best one"));
        write_valid_checkpoint(&last, 3, 2, f64::NAN);
        assert!(said(3).unwrap().ends_with("last epoch, 3"));
    }

    #[test]
    fn a_checkpoint_that_stays_damaged_is_not_fetched_every_minute() {
        let s = Duration::from_secs;
        for (damaged, every, wait) in [(0, 600, 60), (3, 600, 60), (4, 600, 600), (0, 10, 10), (4, 10, 10)] {
            assert_eq!(retry_after(damaged, s(every)), s(wait));
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_staged_copy_waits_for_a_program_reading_the_checkpoint() {
        use std::os::windows::fs::OpenOptionsExt;
        let (dir, staged, dest) = staged_pair("cloud-publish-held");
        std::fs::write(&dest, b"old").unwrap();
        let mut held = Some(std::fs::OpenOptions::new().read(true).share_mode(1 | 2).open(&dest).unwrap());
        let mut retries = 0;
        publish(&staged, &dest, &mut || {
            retries += 1;
            held = None;
        })
        .unwrap();
        assert!(
            retries >= 1
                && held.is_none()
                && std::fs::read(&dest).unwrap() == b"new"
                && names(&dir) == ["last.folo"]
        );
    }
}
