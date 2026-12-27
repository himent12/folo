//! Uploading dataset and starting weights/checkpoint to the worker, and starting the remote run.

use std::io::Write;
use std::time::Instant;

use folo_api::{
    CloudPhase, CreateUpload, DatasetFormat, Run, RunList, TransferProgress, UploadKind, Uploaded,
};
use folo_client::Client;
use folo_client::transfer::{self, Control, TransferError};
use folo_data::{Dataset as _, LoadedDataset};

use super::{ATTEMPTS, CloudHost, Exec, Halt, Synced, TRANSFER_LOG_EVERY, failed, file_fingerprint, size};

impl Exec {
    pub(super) fn sync(&mut self, client: &Client, ds: &LoadedDataset) -> std::result::Result<Synced, Halt> {
        let d = self.entry.dataset();
        let total = folo_data::pack::packed_len(ds)
            .map_err(|e| failed("data_error", format!("measuring the dataset: {e}")))?;
        let images = ds.train.len() + ds.val.len() + ds.test.len();
        self.phase(
            CloudPhase::Syncing,
            format!("uploading the dataset {} ({images} images, {})", d.name, size(total)),
        );
        let hybrid = self.hybrid();
        let mut hybrid_digest = None;
        let req = CreateUpload {
            kind: UploadKind::Dataset,
            name: d.name.clone(),
            format: DatasetFormat::Yolo,
            // Hybrid runs verify the exact uploaded bytes, not a metadata cache hit.
            fingerprint: if hybrid { None } else { self.fingerprint.clone() },
            bytes: Some(total),
        };
        let (uploaded, sent) = self.upload("the dataset", client, &req, |w| {
            if hybrid {
                hybrid_digest = Some(crate::runs::train::pack_digest(ds, w, || false)?);
                Ok(())
            } else {
                folo_data::pack::pack(ds, w).map(drop).map_err(|e| std::io::Error::other(e.to_string()))
            }
        })?;
        let dataset = uploaded.dataset.ok_or_else(|| {
            failed("cloud_sync_failed", "the worker's answer to the dataset upload has no dataset")
        })?;
        if sent == 0 {
            self.info("the worker already has this dataset; nothing to send");
        }
        let last = self.dir.join("weights").join("last.folo");
        let start = if last.is_file() {
            Some((last, format!("{}-last", self.entry.run().name), true))
        } else {
            self.entry.weights().map(|w| {
                let name = w.file_stem().map_or("weights".into(), |s| s.to_string_lossy().into_owned());
                (w, name, false)
            })
        };
        let model = match start {
            None => None,
            Some((path, name, checkpoint)) => {
                let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let what =
                    if checkpoint { "the checkpoint weights/last.folo" } else { "the weights to start from" };
                self.info(format!("uploading {what} ({})", size(bytes)));
                let req = CreateUpload {
                    kind: UploadKind::Model,
                    name,
                    format: DatasetFormat::Auto,
                    fingerprint: file_fingerprint(&path),
                    bytes: Some(bytes),
                };
                let (uploaded, _) = self.upload(what, client, &req, |w| {
                    std::fs::File::open(&path).and_then(|mut f| std::io::copy(&mut f, w)).map(drop)
                })?;
                let m = uploaded.model.ok_or_else(|| {
                    failed("cloud_sync_failed", "the worker's answer to the weights upload has no model")
                })?;
                Some((m.id, checkpoint))
            }
        };
        self.save();
        Ok(Synced { dataset_id: dataset.id, hybrid_digest, model })
    }

    fn upload(
        &self,
        what: &str,
        client: &Client,
        req: &CreateUpload,
        write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
    ) -> std::result::Result<(Uploaded, u64), Halt> {
        let (total, mut sent, mut shown, mut logged) =
            (req.bytes.unwrap_or(0), 0, None::<Instant>, Instant::now());
        let mut progress = |p: TransferProgress| {
            sent = p.done_bytes;
            self.emit_progress(&mut shown, p, total);
            if logged.elapsed() >= TRANSFER_LOG_EVERY {
                self.info(format!("uploading {what}: {} of {}", size(p.done_bytes), size(total)));
                logged = Instant::now();
            }
        };
        let stop = || self.interrupted().is_err();
        let mut ctl = Control {
            progress: &mut progress,
            stop: &stop,
            backoff: transfer::FIRST_BACKOFF.min(self.core.tuning.poll),
        };
        match transfer::upload(client, req, write, &mut ctl) {
            Ok(u) => Ok((u, sent)),
            Err(TransferError::Stopped) => Err(self.interrupted().err().unwrap_or(Halt::LetGo)),
            Err(e) => Err(self.sync_or_preempted(format!("uploading {what}: {e}"))),
        }
    }

    fn sync_or_preempted(&self, why: String) -> Halt {
        if let Err(halt) = self.interrupted() {
            return halt;
        }
        let state = self.instance_state();
        if let Err(halt) = self.interrupted() {
            return halt;
        }
        if state.is_some_and(|s| s.is_lost()) {
            return if self.c.provider.info().provisions {
                Halt::Preempted(format!("{why}; its instance disappeared before training started"))
            } else {
                failed("cloud_instance_lost", format!("{why}; its instance is gone before training started"))
            };
        }
        failed("cloud_sync_failed", why)
    }

    pub(super) fn start_worker_run(
        &mut self,
        client: &Client,
        synced: Synced,
    ) -> std::result::Result<(), Halt> {
        let run = self.entry.run();
        let name = worker_run_name(&run.name, &run.id);
        let mut body = serde_json::to_value(&run.config).expect("configs serialize");
        let fields = body.as_object_mut().expect("a config is an object");
        fields.remove("compute");
        fields.insert("name".into(), name.clone().into());
        fields.insert("device".into(), "auto".into());
        fields.insert("dataset_id".into(), synced.dataset_id.into());
        fields.insert("weights".into(), serde_json::Value::Null);
        if let Some(arch) = self.entry.arch_override() {
            fields.insert("arch".into(), arch.into());
        }
        if let Some((id, ckpt)) = synced.model {
            fields.insert(if ckpt { "checkpoint" } else { "weights" }.into(), id.into());
        }
        let created = start_dedup_run(
            self,
            &name,
            "listing the worker's runs",
            "starting the run on the worker",
            |msg| self.sync_or_preempted(msg),
            || client.get::<RunList>("/runs").map(|l| l.runs),
            || client.post::<_, Run>("/runs", &body),
            |r| &r.id,
            |r| &r.name,
        )?;
        self.private.run_id = Some(created.id.clone());
        (self.private.after_step, self.private.after_epoch, self.private.after_log) = (0, 0, 0);
        self.save();
        self.phase(CloudPhase::Training, format!("the worker took the run as {}", created.id));
        Ok(())
    }

    pub(super) fn retry_worker<T>(
        &self,
        what: &str,
        check_interrupted: bool,
        call: impl FnMut() -> folo_client::Result<T>,
        recover: impl FnMut() -> std::result::Result<Option<T>, Halt>,
    ) -> std::result::Result<T, Halt> {
        retry_worker_call(self, what, check_interrupted, |msg| self.sync_or_preempted(msg), call, recover)
    }
}

/// Retry a transient worker request within the executor's interruption policy.
pub(crate) fn retry_worker_call<H: CloudHost, T>(
    host: &H,
    what: &str,
    check_interrupted: bool,
    on_exhausted: impl Fn(String) -> H::Halt,
    mut call: impl FnMut() -> folo_client::Result<T>,
    mut recover: impl FnMut() -> std::result::Result<Option<T>, H::Halt>,
) -> std::result::Result<T, H::Halt> {
    let mut attempt = 1;
    loop {
        if check_interrupted {
            host.interrupted()?;
        }
        match call() {
            Ok(v) => return Ok(v),
            Err(e) if e.is_transient() => {
                if let Some(v) = recover()? {
                    return Ok(v);
                }
                if attempt >= ATTEMPTS {
                    return Err(on_exhausted(format!("{what}: {e}")));
                }
                if check_interrupted {
                    host.interrupted()?;
                }
                attempt += 1;
                host.wait(host.core().tuning.poll)?;
            }
            Err(e) => return Err(host.fail(e.code(), format!("{what}: {e}"))),
        }
    }
}

/// Lists existing runs matching `name`, creates a new remote run, and recovers from transient
/// failures by finding a newly created run with `name`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_dedup_run<H: CloudHost, R>(
    host: &H,
    name: &str,
    list_what: &str,
    create_what: &str,
    on_exhausted: impl Fn(String) -> H::Halt,
    mut list_runs: impl FnMut() -> folo_client::Result<Vec<R>>,
    mut create_run: impl FnMut() -> folo_client::Result<R>,
    run_id: impl Fn(&R) -> &str,
    run_name: impl Fn(&R) -> &str,
) -> std::result::Result<R, H::Halt> {
    host.interrupted()?;
    let mut named = || retry_worker_call(host, list_what, false, &on_exhausted, &mut list_runs, || Ok(None));
    let earlier: Vec<String> =
        named()?.into_iter().filter(|r| run_name(r) == name).map(|r| run_id(&r).to_string()).collect();
    retry_worker_call(host, create_what, true, &on_exhausted, &mut create_run, || {
        Ok(named()?.into_iter().find(|r| run_name(r) == name && !earlier.iter().any(|id| id == run_id(r))))
    })
}

pub(crate) fn worker_run_name(run_name: &str, run_id: &str) -> String {
    let max = crate::store::MAX_RUN_NAME_CHARS;
    let suffix = format!(" ({run_id})");
    let suffix_chars = suffix.chars().count();
    if suffix_chars >= max {
        return run_id.chars().take(max).collect();
    }
    let prefix: String = run_name.chars().take(max - suffix_chars).collect();
    let trimmed = prefix.trim_end();
    if trimmed.is_empty() { run_id.chars().take(max).collect() } else { format!("{trimmed}{suffix}") }
}

#[cfg(test)]
mod tests {
    use super::worker_run_name;
    use crate::store::MAX_RUN_NAME_CHARS;

    #[test]
    fn worker_run_name_respects_limit_and_preserves_run_id() {
        assert_eq!(worker_run_name("shapes-n", "run_123456"), "shapes-n (run_123456)");
        for name in ["x".repeat(53), "x".repeat(54), "x".repeat(64), "é".repeat(64)] {
            let out = worker_run_name(&name, "run_12345678");
            assert!(out.chars().count() <= MAX_RUN_NAME_CHARS && out.ends_with(" (run_12345678)"), "{out}");
        }
        let out = worker_run_name(&format!("{} {}", "a".repeat(48), "b".repeat(15)), "run_12345678");
        assert!(
            out.chars().count() <= MAX_RUN_NAME_CHARS
                && !out.contains("  (")
                && out.ends_with(" (run_12345678)")
        );
        assert_eq!(
            worker_run_name("run", &"r".repeat(MAX_RUN_NAME_CHARS + 10)).chars().count(),
            MAX_RUN_NAME_CHARS
        );
    }
}
